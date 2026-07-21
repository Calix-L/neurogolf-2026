"""Local verification tool for task158 ONNX.

The original model uses Equal(uint8,uint8), Greater(uint8,uint8), Max(uint8,...)
which are NOT supported by local ORT 1.19.2 (but supported by Kaggle's ORT 1.20+).

This tool rewrites those ops to use int32 (via Casts) ONLY for local execution,
so we can verify the model's numerical correctness on the local ORT. The original
model bytes (without these casts) is what gets shipped.

Usage:
    from verify_task158 import verify_model, make_local_runnable
    verify_model(onnx_path_or_bytes)  # returns (right, wrong, total)
"""
import json
import onnx
from onnx import helper, TensorProto, shape_inference
import numpy as np
import onnxruntime as ort

NEUROGOLF_DIR = '/home/share/user/lzx/kaggle/neurogolf-2026/input'

# Ops that need u8 -> i32 rewrite for local ORT 1.19.2
PROBLEM_OPS = {'Equal', 'Greater', 'Max', 'Min', 'Add', 'Sub', 'Mul', 'Sum', 'Less', 'LessOrEqual', 'GreaterOrEqual'}


def make_local_runnable(model_bytes):
    """Rewrite u8 Equal/Greater/Max to use int32 (via Cast) for local ORT 1.19.2.

    Pure local-verification aid; never modifies the shipped model.
    """
    m = onnx.load_model_from_string(bytes(model_bytes))
    m = shape_inference.infer_shapes(m, strict_mode=False)
    types = {}
    for vi in m.graph.value_info:
        if vi.type.HasField('tensor_type'):
            types[vi.name] = vi.type.tensor_type.elem_type
    for i in m.graph.input:
        types[i.name] = i.type.tensor_type.elem_type
    for o in m.graph.output:
        types[o.name] = o.type.tensor_type.elem_type
    for init in m.graph.initializer:
        types[init.name] = init.data_type

    new_nodes = []
    counter = [0]

    def fresh(prefix):
        counter[0] += 1
        return f'{prefix}_{counter[0]}'

    for n in m.graph.node:
        if n.op_type in PROBLEM_OPS and any(types.get(i) == 2 for i in n.input):
            new_inputs = []
            for inp in n.input:
                if types.get(inp) == 2:
                    cast_out = fresh('u8toi32')
                    cn = helper.make_node('Cast', [inp], [cast_out], to=TensorProto.INT32, name=cast_out)
                    new_nodes.append(cn)
                    new_inputs.append(cast_out)
                else:
                    new_inputs.append(inp)
            out_name = n.output[0]
            out_type = types.get(out_name)
            if out_type == 2:
                tmp_out = fresh('i32out')
                nn = helper.make_node(n.op_type, new_inputs, [tmp_out], name=f'{n.name}_i32_{counter[0]}')
                for a in n.attribute:
                    nn.attribute.append(a)
                new_nodes.append(nn)
                cb = helper.make_node('Cast', [tmp_out], [out_name], to=TensorProto.UINT8, name=f'{out_name}_cb_{counter[0]}')
                new_nodes.append(cb)
            else:
                nn = helper.make_node(n.op_type, new_inputs, [out_name], name=f'{n.name}_i32_{counter[0]}')
                for a in n.attribute:
                    nn.attribute.append(a)
                new_nodes.append(nn)
        else:
            new_nodes.append(n)

    del m.graph.node[:]
    m.graph.node.extend(new_nodes)
    del m.graph.value_info[:]
    m = shape_inference.infer_shapes(m, strict_mode=False)
    return m


def convert_to_numpy(example):
    benchmark = {}
    example_shape = (1, 10, 30, 30)
    for mode in ['input', 'output']:
        benchmark[mode] = np.zeros(example_shape, dtype=np.float32)
        grid = example[mode]
        for r, _ in enumerate(grid):
            for c, color in enumerate(grid[r]):
                if 0 <= color < 10:
                    benchmark[mode][0][color][r][c] = 1.0
    return benchmark


def verify_model(model_bytes_or_path, subset='all'):
    """Returns (right, wrong, total)."""
    if isinstance(model_bytes_or_path, (bytes, bytearray)):
        raw = bytes(model_bytes_or_path)
    else:
        raw = open(model_bytes_or_path, 'rb').read()
    m = make_local_runnable(raw)
    s = ort.InferenceSession(m.SerializeToString())
    with open(f'{NEUROGOLF_DIR}/task158.json') as f:
        d = json.load(f)
    if subset == 'train':
        examples = d['train']
    elif subset == 'test':
        examples = d['test']
    elif subset == 'arc-gen':
        examples = d.get('arc-gen', [])
    else:
        examples = d['train'] + d['test'] + d.get('arc-gen', [])
    right, wrong = 0, 0
    for ex in examples:
        b = convert_to_numpy(ex)
        result = s.run(['output'], {'input': b['input']})
        out = (result[0] > 0.0).astype(float)
        if np.array_equal(out, b['output']):
            right += 1
        else:
            wrong += 1
    return right, wrong, len(examples)


if __name__ == '__main__':
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else '/tmp/task158_work_orig.onnx'
    r, w, total = verify_model(path)
    print(f'{path}: right={r}, wrong={w}, total={total}')
