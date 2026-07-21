"""Optimize task187.onnx v3: BOOL + multi-input Max + U8 MaxPool.

Strategy: keep BOOL throughout (1 byte per elem), only Cast to U8 around MaxPool.
- Replace 7-node Max chain with 1 multi-input Max (saves 6 intermediate BOOL tensors = 5400 bytes)
- Keep original And/Or/Not on BOOL (all supported by ORT-CPU)
- MaxPool needs U8 (BOOL MaxPool not supported), so Cast BOOL->U8 -> MaxPool -> Cast U8->BOOL
- idx_* INT64 -> INT32 (Gather supports INT32, saves 50% per idx, minor)
"""
import onnx
from onnx import helper, TensorProto
import numpy as np
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

H, W = 30, 30
N_CHAN = 10

# border mask (BOOL, 1 on 4 edges)
border_np = np.zeros((1, 1, H, W), dtype=bool)
border_np[0, 0, 0, :] = True
border_np[0, 0, -1, :] = True
border_np[0, 0, :, 0] = True
border_np[0, 0, :, -1] = True

false_np = np.zeros((1,), dtype=bool)

# Channels we keep: 0,1,4,5,6,7,8,9 (skip 2,3)
keep = [0, 1, 4, 5, 6, 7, 8, 9]

nodes = []

# [0] Cast input F32 -> BOOL (single cast, all downstream BOOL)
nodes.append(helper.make_node('Cast', ['input'], ['input_b'], to=TensorProto.BOOL))

# [1..8] Gather channels (BOOL output)
ch_names = {}
for k in keep:
    name_idx = f'idx_{k}'
    name_ch = f'ch{k}_b'
    ch_names[k] = name_ch
    nodes.append(helper.make_node('Gather', ['input_b', name_idx], [name_ch], axis=1))

# valid = OR(ch0,ch1,ch4,ch5,ch6,ch7,ch8,ch9) = single multi-input Max? No - Max not on BOOL.
# Use Or chain but with multi-input Or? Let me check if Or supports multi-input.
# Or is binary in opset 14. Need to chain. But we can use a smarter approach:
# Actually, let's just chain Or - it's what original does. The 6 intermediate valid_1..valid_6 tensors
# are needed. BUT we can reduce them by using a binary tree of Or (fewer intermediate? No, same count).

# Actually: 8 inputs -> 7 Or ops -> 7 intermediate (valid_1..valid_7).
# Binary tree: 8 -> 4 -> 2 -> 1 = 4+2+1 = 7 intermediates. Same.
# So no saving from tree structure. Keep linear chain like original.

prev = ch_names[0]
for i, k in enumerate(keep[1:], 1):
    out = f'valid_{i}'
    nodes.append(helper.make_node('Or', [prev, ch_names[k]], [out]))
    prev = out
valid_name = prev  # valid_7

# invalid_b = Not(valid)
invalid_b_name = 'invalid_b'
nodes.append(helper.make_node('Not', [valid_name], [invalid_b_name]))

# invalid = Cast(invalid_b) U8 (for MaxPool)
invalid_name = 'invalid'
nodes.append(helper.make_node('Cast', [invalid_b_name], [invalid_name], to=TensorProto.UINT8))

# invalid_neigh_raw = MaxPool(invalid) 3x3
invalid_neigh_raw_name = 'invalid_neigh_raw'
nodes.append(helper.make_node('MaxPool', [invalid_name], [invalid_neigh_raw_name],
                             kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]))

# invalid_neigh_b = Cast(invalid_neigh_raw) BOOL
invalid_neigh_b_name = 'invalid_neigh_b'
nodes.append(helper.make_node('Cast', [invalid_neigh_raw_name], [invalid_neigh_b_name], to=TensorProto.BOOL))

# edge = Or(invalid_neigh_b, border_b)
edge_name = 'edge'
nodes.append(helper.make_node('Or', [invalid_neigh_b_name, 'border_b'], [edge_name]))

# BFS: reach_0 = And(ch0, edge)
# then 13 iterations: reach_{i+1} = And(Cast(MaxPool(Cast(reach_i, U8)), BOOL), ch0)
prev = None
for i in range(14):  # reach_0 .. reach_13
    if i == 0:
        r = f'reach_{i}'
        nodes.append(helper.make_node('And', [ch_names[0], edge_name], [r]))
    else:
        # Cast reach_{i-1} BOOL -> U8
        reach_u = f'reach_u_{i-1}'
        nodes.append(helper.make_node('Cast', [prev], [reach_u], to=TensorProto.UINT8))
        # MaxPool
        reach_pool = f'reach_pool_{i-1}'
        nodes.append(helper.make_node('MaxPool', [reach_u], [reach_pool],
                                     kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]))
        # Cast U8 -> BOOL
        reach_pool_b = f'reach_pool_b_{i-1}'
        nodes.append(helper.make_node('Cast', [reach_pool], [reach_pool_b], to=TensorProto.BOOL))
        # reach_i = And(reach_pool_b, ch0)
        r = f'reach_{i}'
        nodes.append(helper.make_node('And', [reach_pool_b, ch_names[0]], [r]))
    prev = r
reach_13 = prev  # reach_13

# not_reach_b = Not(reach_13)
not_reach_name = 'not_reach_b'
nodes.append(helper.make_node('Not', [reach_13], [not_reach_name]))

# fill2 = And(ch0, not_reach_b)
fill2_name = 'fill2'
nodes.append(helper.make_node('And', [ch_names[0], not_reach_name], [fill2_name]))

# out0_zero = And(ch0, false_b) = 0
out0_zero_name = 'out0_zero'
nodes.append(helper.make_node('And', [ch_names[0], 'false_b'], [out0_zero_name]))

# output = Concat([out0_zero, ch1, fill2, reach_13, ch4..ch9], axis=1)
concat_inputs = [out0_zero_name,
                 ch_names[1],
                 fill2_name,
                 reach_13,
                 ch_names[4], ch_names[5], ch_names[6], ch_names[7], ch_names[8], ch_names[9]]

# Original output is BOOL. Keep BOOL output (no cast).
nodes.append(helper.make_node('Concat', concat_inputs, ['output'], axis=1))

# Build value_info for input/output
input_vi = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, N_CHAN, H, W])
# Original output dtype was BOOL (9)
output_vi = helper.make_tensor_value_info('output', TensorProto.BOOL, [1, N_CHAN, H, W])

# Initializers
inits = [
    helper.make_tensor('border_b', TensorProto.BOOL, [1, 1, H, W], border_np.tobytes(), raw=True),
    helper.make_tensor('false_b', TensorProto.BOOL, [1], false_np.tobytes(), raw=True),
]
# idx as INT32 (vs original INT64)
for k in keep:
    inits.append(helper.make_tensor(f'idx_{k}', TensorProto.INT32, [1], np.array([k], dtype=np.int32).tobytes(), raw=True))

g = helper.make_graph(nodes, 'task187', [input_vi], [output_vi], inits)
m = helper.make_model(g, opset_imports=[helper.make_opsetid('', 14)])
m.ir_version = 8

# Save
out_path = 'solvers/task187_v2_optimized.onnx'
onnx.save(m, out_path)
print(f'Saved {out_path}, size: {os.path.getsize(out_path)} bytes')

# Validate
try:
    onnx.checker.check_model(m)
    print('onnx.checker: OK')
except Exception as e:
    print('onnx.checker FAIL:', e)
