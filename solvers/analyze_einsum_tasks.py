"""Inspect Einsum nodes in target tasks."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from opt_common import load_and_infer, build_type_map, build_shape_map, find_node_by_output, fast_cost, DT
import onnx
from onnx import shape_inference, helper, TensorProto, numpy_helper
import numpy as np

TARGETS = ['task025', 'task029', 'task118', 'task340', 'task370']
BUNDLE_DIR = '/home/share/user/lzx/kaggle/neurogolf-2026/bundles/kokinn_7117_01/extracted'

for tname in TARGETS:
    path = f'{BUNDLE_DIR}/{tname}.onnx'
    print('=' * 70)
    print(f'### {tname}  ({path})')
    raw = open(path, 'rb').read()
    cost = fast_cost(raw)
    print(f'fast_cost={cost}')
    m = load_and_infer(path)
    types = build_type_map(m)
    shapes = build_shape_map(m)
    inits = {i.name: i for i in m.graph.initializer}

    einsum_count = 0
    for n in m.graph.node:
        if n.op_type != 'Einsum':
            continue
        einsum_count += 1
        eq = ''
        for a in n.attribute:
            if a.name == 'equation':
                eq = a.s.decode() if isinstance(a.s, bytes) else a.s
        print(f'  Einsum node: name={n.name!r} inputs={list(n.input)} output={list(n.output)} eq={eq!r}')
        for inp in n.input:
            if not inp:
                continue
            t = types.get(inp, '?')
            s = shapes.get(inp, '?')
            print(f'     input {inp!r}: dtype={DT.get(t, t)} shape={s}')
            if inp in inits:
                arr = numpy_helper.to_array(inits[inp])
                if arr.size <= 8:
                    print(f'         init value={arr.tolist()}')
                else:
                    is_one = np.all(arr == 1)
                    print(f'         init shape={arr.shape} dtype={arr.dtype} all_ones={is_one} min={arr.min():.6f} max={arr.max():.6f} mean={arr.mean():.6f}')
        out = n.output[0] if n.output else ''
        if out:
            ot = types.get(out, '?')
            os_ = shapes.get(out, '?')
            print(f'     output {out!r}: dtype={DT.get(ot, ot)} shape={os_}')
        # show consumers
        for cn in m.graph.node:
            for inp in cn.input:
                if inp and inp in list(n.output):
                    print(f'     consumer: {cn.op_type}/{cn.name!r} (uses {inp})')
    print(f'  total Einsum nodes: {einsum_count}')
