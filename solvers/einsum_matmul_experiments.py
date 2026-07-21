"""Experimentally test MatMul substitution for each Einsum in target tasks.

For each task, pick the simplest Einsum and try Reshape+MatMul+Reshape.
Report cost change. Do NOT adopt if cost increases (keep original).
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from opt_common import load_and_infer, fast_cost, reinfer
import onnx
from onnx import helper, TensorProto, numpy_helper, shape_inference
import numpy as np
import shutil

BUNDLE_DIR = '/home/share/user/lzx/kaggle/neurogolf-2026/bundles/kokinn_7117_01/extracted'
TARGETS = [118, 25, 340, 29, 370]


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


def try_matmul_replace_task370(m, einsum_node, suffix):
    """Replace einsum('nchw,h->n', X, w) where c=1.
    out[n] = sum_{c,h,w} X[n,c,h,w] * w[h]  (c=1)
         = sum_{h,w} X[n, 0, h, w] * w[h]

    Path: Reshape X [n,1,h,w] -> [n, h*w]; build W[h,w]=w[h] outer; MatMul -> [n,1]; Reshape -> [n]
    """
    x_name = einsum_node.input[0]
    w_name = einsum_node.input[1]
    out_name = einsum_node.output[0]
    x_shape, x_dt = get_shape(m, x_name)
    w_arr = None
    for i in m.graph.initializer:
        if i.name == w_name:
            w_arr = numpy_helper.to_array(i)
            break
    n, c, h, w = x_shape
    assert c == 1
    W_matrix = np.broadcast_to(w_arr.reshape(h, 1), (h, w)).copy().astype(np.float32)
    W_init = set_init(m, f'{suffix}_W', W_matrix.reshape(h * w, 1))
    x_flat = f'{suffix}_xflat'
    shape1 = set_init(m, f'{suffix}_s1', np.array([n, h * w], dtype=np.int64))
    r1 = helper.make_node('Reshape', [x_name, shape1], [x_flat], name=f'{suffix}_r1')
    mm_out = f'{suffix}_mm'
    mm = helper.make_node('MatMul', [x_flat, W_init], [mm_out], name=f'{suffix}_mm')
    shape2 = set_init(m, f'{suffix}_s2', np.array([n], dtype=np.int64))
    r2 = helper.make_node('Reshape', [mm_out, shape2], [out_name], name=f'{suffix}_r2')
    return [r1, mm, r2]


def try_matmul_replace_task025_colbg(m, einsum_node, suffix):
    """Replace einsum('bcrw,c->bw', input, color0_selector).
    color0_selector = [1,0,0,...,0] onehot.

    out[b,w] = sum_{c,r} input[b,c,r,w] * sel[c]
            = sum_r input[b, 0, r, w]  (sel is onehot at 0)

    Path: MatMul on flattened (b,c,r*w) @ sel[c,1] -> but need to sum over c and r.
    Use: input_flat[b, c, r*w] @ sel[c, 1] = sum_c sel[c] * input[b, c, :, :] flat = [b, r*w, 1]
    Wait: out[b, w] = sum_{c, r} input[b, c, r, w] * sel[c]
                     = sum_c sel[c] * (sum_r input[b, c, r, w])
    Let M[b, c, w] = sum_r input[b, c, r, w] = ReduceSum(input, axis=2). shape [b, c, w]
    Then out[b, w] = sum_c sel[c] * M[b, c, w] = M[b, w, c] @ sel[c, 1] (MatMul over c)
    """
    x_name = einsum_node.input[0]
    sel_name = einsum_node.input[1]
    out_name = einsum_node.output[0]
    x_shape, _ = get_shape(m, x_name)
    sel_arr = None
    for i in m.graph.initializer:
        if i.name == sel_name:
            sel_arr = numpy_helper.to_array(i)
            break
    b, c, r, w = x_shape
    # M = ReduceSum(input, axis=2) -> [b, c, w]  (opset 10: use 'axes' attribute)
    M = f'{suffix}_M'
    rs1 = helper.make_node('ReduceSum', [x_name], [M], name=f'{suffix}_rs', axes=[2], keepdims=0)
    # Transpose M [b, c, w] -> [b, w, c]
    M_T = f'{suffix}_M_T'
    tr = helper.make_node('Transpose', [M], [M_T], name=f'{suffix}_tr', perm=[0, 2, 1])
    # MatMul: [b, w, c] @ [c, 1] = [b, w, 1]
    sel_col = set_init(m, f'{suffix}_selcol', sel_arr.reshape(c, 1).astype(np.float32))
    mm_out = f'{suffix}_mm'
    mm = helper.make_node('MatMul', [M_T, sel_col], [mm_out], name=f'{suffix}_mm')
    # Reshape [b, w, 1] -> [b, w]
    shape_out = set_init(m, f'{suffix}_so', np.array([b, w], dtype=np.int64))
    r2 = helper.make_node('Reshape', [mm_out, shape_out], [out_name], name=f'{suffix}_r2')
    return [rs1, tr, mm, r2]


def try_matmul_replace_task118_fillkernel(m, einsum_node, suffix):
    """Replace einsum('nc,cohw->nohw', gates, fill_kernels).
    out[n,o,h,w] = sum_c gates[n,c] * fill_kernels[c,o,h,w]
    = MatMul gates[n, c] @ fill_kernels[c, o*h*w]
    Need to flatten fill_kernels [c, o, h, w] -> [c, o*h*w], then MatMul gates [n, c] @ [c, o*h*w] = [n, o*h*w]
    then Reshape -> [n, o, h, w].
    """
    g_name = einsum_node.input[0]
    fk_name = einsum_node.input[1]
    out_name = einsum_node.output[0]
    g_shape, _ = get_shape(m, g_name)
    fk_arr = None
    for i in m.graph.initializer:
        if i.name == fk_name:
            fk_arr = numpy_helper.to_array(i)
            break
    n, c = g_shape
    cf, o, h, w = fk_arr.shape
    assert c == cf
    fk_flat = set_init(m, f'{suffix}_fkflat', fk_arr.reshape(c, o * h * w).astype(np.float16))
    mm_out = f'{suffix}_mm'
    mm = helper.make_node('MatMul', [g_name, fk_flat], [mm_out], name=f'{suffix}_mm')
    shape_out = set_init(m, f'{suffix}_so', np.array([n, o, h, w], dtype=np.int64))
    r2 = helper.make_node('Reshape', [mm_out, shape_out], [out_name], name=f'{suffix}_r2')
    return [mm, r2]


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


def experiment(task_num, einsum_filter, replace_fn, suffix_prefix):
    in_path = f'{BUNDLE_DIR}/task{task_num:03d}.onnx'
    m = load_and_infer(in_path)
    before = fast_cost(open(in_path, 'rb').read())
    target = None
    for n in m.graph.node:
        if n.op_type == 'Einsum' and einsum_filter(get_equation(n)):
            target = n
            break
    if target is None:
        print(f'task{task_num:03d}: no matching Einsum for experiment')
        return None
    eq = get_equation(target)
    print(f'task{task_num:03d}: replacing Einsum \"{eq}\" (out={target.output[0]}) with MatMul path')
    new_nodes = replace_fn(m, target, f'{suffix_prefix}_{task_num}')
    m2 = apply_replacement(m, target, new_nodes)
    try:
        onnx.checker.check_model(m2)
    except Exception as e:
        print(f'  checker FAIL: {e}')
        return None
    after = fast_cost(m2.SerializeToString())
    delta = after - before
    print(f'  before={before}  after={after}  delta={delta:+}')
    # save experimental version to /tmp for verify
    exp_path = f'/tmp/task{task_num:03d}_matmul_exp.onnx'
    onnx.save(m2, exp_path)
    return exp_path, before, after, delta


def main():
    # task370: nchw,h->n
    r370 = experiment(370, lambda eq: eq == 'nchw,h->n', try_matmul_replace_task370, 't370')
    # task025: bcrw,c->bw (onehot selector)
    r025 = experiment(25, lambda eq: eq == 'bcrw,c->bw', try_matmul_replace_task025_colbg, 't025')
    # task118: nc,cohw->nohw (fill_kernel, init weight)
    r118 = experiment(118, lambda eq: eq == 'nc,cohw->nohw', try_matmul_replace_task118_fillkernel, 't118')
    print()
    print('Note: task029 (bcrs,ir,js->bcij) and task340 (bkc,kr,kw->bcrw) are 3-input Einsums')
    print('with output as graph output (0B cost). MatMul replacement would add intermediate')
    print('tensors larger than current Einsum; skipped.')


if __name__ == '__main__':
    main()
