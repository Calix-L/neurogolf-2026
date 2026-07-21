"""MatMul experiments for task029 and task340 (3-input Einsum, output is graph output).

task029: bcrs,ir,js->bcij  (input, row_selector, col_selector -> output)
  out[b,c,i,j] = sum_{r,s} input[b,c,r,s] * row_selector[i,r] * col_selector[j,s]
  = (row_selector @ input @ col_selector.T) for each (b, c)
  Path: reshape input [b, c, r, s] -> [b*c, r, s]
        MatMul row_selector [i, r] @ input [b*c, r, s] -> [b*c, i, s]
        MatMul result [b*c, i, s] @ col_selector.T [s, j] -> [b*c, i, j]
        reshape -> [b, c, i, j]
  Intermediates: [b*c, i, s] = [10, 30, 30] = 9000B (vs 0 for Einsum which outputs graph_output)

task340: bkc,kr,kw->bcrw  (channel_factors, row_factors, col_factors -> output)
  out[b,c,r,w] = sum_k channel_factors[b,k,c] * row_factors[k,r] * col_factors[k,w]
  Path: tmp[b,c,k,r] = channel_factors[b,k,c] * row_factors[k,r] (broadcast Mul) -> [1, 10, 9, 30] = 5400B
        out[b,c,r,w] = sum_k tmp[b,c,k,r] * col_factors[k,w] = MatMul tmp[b,c,r,k] @ col_factors[k,w]
  Intermediates: 5400B (vs 0 for Einsum)
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from opt_common import load_and_infer, fast_cost, reinfer
import onnx
from onnx import helper, TensorProto, numpy_helper
import numpy as np

BUNDLE_DIR = '/home/share/user/lzx/kaggle/neurogolf-2026/bundles/kokinn_7117_01/extracted'


def get_equation(node):
    for a in node.attribute:
        if a.name == 'equation':
            return a.s.decode() if isinstance(a.s, bytes) else a.s
    return ''


def set_init(m, name, arr):
    kept = [i for i in m.graph.initializer if i.name != name]
    del m.graph.initializer[:]
    m.graph.initializer.extend(kept)
    m.graph.initializer.append(numpy_helper.from_array(arr, name))
    return name


def get_shape(m, name):
    for vi in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
        if vi.name == name and vi.type.HasField('tensor_type'):
            return [d.dim_value for d in vi.type.tensor_type.shape.dim], vi.type.tensor_type.elem_type
    return None, None


def try_task029(m, einsum_node, suffix):
    """out[b,c,i,j] = sum_{r,s} input[b,c,r,s] * row_selector[i,r] * col_selector[j,s]
    = row_selector[i,r] @ input[b,c,r,s] @ col_selector.T[s,j]  (for each b,c)
    """
    in_name, rs_name, cs_name = list(einsum_node.input)
    out_name = einsum_node.output[0]
    in_shape, in_dt = get_shape(m, in_name)
    rs_shape, _ = get_shape(m, rs_name)
    cs_shape, _ = get_shape(m, cs_name)
    b, c, r, s = in_shape
    i, _ = rs_shape  # rs_shape = [i, r]
    j, _ = cs_shape  # cs_shape = [j, s]
    # Reshape input [b, c, r, s] -> [b*c, r, s]
    in_flat = f'{suffix}_inflat'
    s1 = set_init(m, f'{suffix}_s1', np.array([b * c, r, s], dtype=np.int64))
    r1 = helper.make_node('Reshape', [in_name, s1], [in_flat], name=f'{suffix}_r1')
    # MatMul: row_selector [i, r] broadcast-batched with input [b*c, r, s]
    # ONNX MatMul: A [i, r] @ B [b*c, r, s] -> need A as [1, i, r] broadcast to [b*c, i, s]
    # Reshape row_selector [i, r] -> [1, i, r]
    rs_3d = f'{suffix}_rs3d'
    s2 = set_init(m, f'{suffix}_s2', np.array([1, i, r], dtype=np.int64))
    r2 = helper.make_node('Reshape', [rs_name, s2], [rs_3d], name=f'{suffix}_r2')
    mm1_out = f'{suffix}_mm1'  # [b*c, i, s]
    mm1 = helper.make_node('MatMul', [rs_3d, in_flat], [mm1_out], name=f'{suffix}_mm1')
    # col_selector.T [s, j]
    cs_arr = None
    for init in m.graph.initializer:
        if init.name == cs_name:
            cs_arr = numpy_helper.to_array(init)
            break
    if cs_arr is None:
        # cs is tensor, use Transpose
        cs_T = f'{suffix}_csT'
        tr = helper.make_node('Transpose', [cs_name], [cs_T], name=f'{suffix}_tr', perm=[1, 0])
        cs_T_input = cs_T
        extra = [tr]
    else:
        cs_T_arr = cs_arr.T.copy().astype(np.float32)
        cs_T_input = set_init(m, f'{suffix}_csT', cs_T_arr)
        extra = []
    # MatMul: mm1_out [b*c, i, s] @ cs_T [s, j] -> [b*c, i, j]
    mm2_out = f'{suffix}_mm2'
    mm2 = helper.make_node('MatMul', [mm1_out, cs_T_input], [mm2_out], name=f'{suffix}_mm2')
    # Reshape [b*c, i, j] -> [b, c, i, j]
    s3 = set_init(m, f'{suffix}_s3', np.array([b, c, i, j], dtype=np.int64))
    r3 = helper.make_node('Reshape', [mm2_out, s3], [out_name], name=f'{suffix}_r3')
    return [r1, r2, mm1] + extra + [mm2, r3]


def try_task340(m, einsum_node, suffix):
    """out[b,c,r,w] = sum_k channel_factors[b,k,c] * row_factors[k,r] * col_factors[k,w]
    Step 1: tmp[b,c,k,r] = channel_factors[b,k,c] * row_factors[k,r] (broadcast Mul)
      channel_factors [b, k, c] -> reshape [b, k, c, 1]
      row_factors [k, r] -> reshape [1, k, 1, r]
      Mul -> [b, k, c, r] -> transpose to [b, c, k, r]
    Step 2: out[b,c,r,w] = sum_k tmp[b,c,k,r] * col_factors[k,w] = MatMul tmp[b,c,r,k] @ col_factors[k,w]
    """
    cf_name, rf_name, kf_name = list(einsum_node.input)
    out_name = einsum_node.output[0]
    cf_shape, _ = get_shape(m, cf_name)
    rf_shape, _ = get_shape(m, rf_name)
    kf_shape, _ = get_shape(m, kf_name)
    b, k, c = cf_shape
    _, r = rf_shape
    _, w = kf_shape
    # reshape channel_factors [b, k, c] -> [b, k, c, 1]
    cf_4d = f'{suffix}_cf4d'
    s1 = set_init(m, f'{suffix}_s1', np.array([b, k, c, 1], dtype=np.int64))
    r1 = helper.make_node('Reshape', [cf_name, s1], [cf_4d], name=f'{suffix}_r1')
    # reshape row_factors [k, r] -> [1, k, 1, r]
    rf_4d = f'{suffix}_rf4d'
    s2 = set_init(m, f'{suffix}_s2', np.array([1, k, 1, r], dtype=np.int64))
    r2 = helper.make_node('Reshape', [rf_name, s2], [rf_4d], name=f'{suffix}_r2')
    # Mul -> [b, k, c, r]
    mul_out = f'{suffix}_mul'
    mul = helper.make_node('Mul', [cf_4d, rf_4d], [mul_out], name=f'{suffix}_mul')
    # Transpose [b, k, c, r] -> [b, c, r, k]
    mul_T = f'{suffix}_mulT'
    tr = helper.make_node('Transpose', [mul_out], [mul_T], name=f'{suffix}_tr', perm=[0, 2, 3, 1])
    # MatMul: mul_T [b, c, r, k] @ col_factors [k, w] -> [b, c, r, w]
    mm = helper.make_node('MatMul', [mul_T, kf_name], [out_name], name=f'{suffix}_mm')
    return [r1, r2, mul, tr, mm]


def apply_replacement(m, target_node, new_nodes):
    new_list = []
    replaced = False
    for n in m.graph.node:
        if n is target_node and not replaced:
            new_list.extend(new_nodes)
            replaced = True
        else:
            new_list.append(n)
    del m.graph.node[:]
    m.graph.node.extend(new_list)
    return reinfer(m)


def experiment(task_num, replace_fn, suffix_prefix):
    in_path = f'{BUNDLE_DIR}/task{task_num:03d}.onnx'
    m = load_and_infer(in_path)
    before = fast_cost(open(in_path, 'rb').read())
    target = None
    for n in m.graph.node:
        if n.op_type == 'Einsum':
            target = n
            break
    eq = get_equation(target)
    print(f'task{task_num:03d}: replacing Einsum \"{eq}\" (out={target.output[0]}) with MatMul path')
    new_nodes = replace_fn(m, target, f'{suffix_prefix}_{task_num}')
    m2 = apply_replacement(m, target, new_nodes)
    try:
        onnx.checker.check_model(m2)
    except Exception as e:
        print(f'  checker FAIL: {e}')
        return
    after = fast_cost(m2.SerializeToString())
    print(f'  before={before}  after={after}  delta={after-before:+}')
    exp_path = f'/tmp/task{task_num:03d}_matmul_exp.onnx'
    onnx.save(m2, exp_path)


if __name__ == '__main__':
    experiment(29, try_task029, 't029')
    experiment(340, try_task340, 't340')
