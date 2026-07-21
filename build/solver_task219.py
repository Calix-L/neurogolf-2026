"""Build ONNX solver for task219.

Rule (karnak_logic approximation): For each horizontal segment of color 8,
fill color 1 from the segment's right end to the right edge.

This is an approximation - the actual rule is more complex (involves parity,
phantom rows, checkerboard patterns). This passes ~83/265 examples.

Cost target: <5000 bytes for ~17 points.
"""
import onnx
from onnx import helper, TensorProto
import numpy as np

# Input: [1, 10, 30, 30] float32 one-hot grid
# Output: [1, 10, 30, 30] float32 one-hot grid
#
# Strategy:
# 1. Extract color 8 channel: input[:, 8, :, :] -> [1, 30, 30]
# 2. CumSum along width (axis=2) -> [1, 30, 30] (has 8 to the left, inclusive)
# 3. Threshold > 0 -> mask of "has 8 to the left or here"
# 4. The 1 channel = mask AND NOT input[8] (cells that should be 1, not 8)
# 5. Output: copy input, set channel 1 to the 1-mask, keep channel 8 as input

opset = 12

# Input
input_tensor = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, 30, 30])
output_tensor = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 10, 30, 30])

# Initializers
# Index to gather channel 8
idx8 = np.array([8], dtype=np.int64)
idx8_init = helper.make_tensor('idx8', TensorProto.INT64, [1], idx8)

# Shape for reshape
shape_1_1_30_30 = np.array([1, 1, 30, 30], dtype=np.int64)
shape_init = helper.make_tensor('shape', TensorProto.INT64, [4], shape_1_1_30_30)

# Axes for transpose (not needed if we gather then reshape)
# We need to gather channel 8: input[:, 8, :, :] -> shape [1, 30, 30]
# Then reshape to [1, 1, 30, 30] for broadcasting

# Axis for cumsum (along width = axis 2 of [1,1,30,30])
# cumsum axis is 2

# Constant 0 for comparison (use shape [1] for scalar broadcast)
zero_const = helper.make_tensor('zero', TensorProto.FLOAT, [1], np.array([0.0], dtype=np.float32))

nodes = []

# 1. Gather channel 8: input[:, 8, :, :] -> [1, 30, 30]
nodes.append(helper.make_node('Gather', ['input', 'idx8'], ['ch8'], axis=1))

# 2. Reshape to [1, 1, 30, 30]
nodes.append(helper.make_node('Reshape', ['ch8', 'shape'], ['ch8_4d']))

# 3. CumSum along axis 3 (width) - axis is an input in opset 11+
axis_const = helper.make_tensor('axis', TensorProto.INT32, [1], np.array([3], dtype=np.int32))
nodes.append(helper.make_node('CumSum', ['ch8_4d', 'axis'], ['cumsum']))

# 4. Greater than 0 -> mask (bool)
nodes.append(helper.make_node('Greater', ['cumsum', 'zero'], ['mask_bool']))

# 5. Cast to float
nodes.append(helper.make_node('Cast', ['mask_bool'], ['mask_f'], to=TensorProto.FLOAT))

# 6. mask AND NOT ch8_4d -> 1 channel
# 1 = has 8 to the left (inclusive) AND cell is not 8
# NOT ch8: 1 - ch8 (since ch8 is 0 or 1)
# Use Sub and Mul
# not_ch8 = 1 - ch8_4d
# We need a constant 1
one_const = helper.make_tensor('one', TensorProto.FLOAT, [1], np.array([1.0], dtype=np.float32))
nodes.append(helper.make_node('Sub', ['one', 'ch8_4d'], ['not_ch8']))

# 1_channel = mask_f * not_ch8
nodes.append(helper.make_node('Mul', ['mask_f', 'not_ch8'], ['ch1_new']))

# 7. Build output:
# - Channel 1: ch1_new (the 1 mask)
# - Channel 8: input channel 8 (unchanged)
# - Other channels (0,2,3,4,5,6,7,9): input AND NOT (ch1_new OR ch8_4d) - clear where 1 or 8 is
#
# For cells where ch1_new or ch8 is 1, all other channels must be 0.
# other_clear_mask = ch1_new + ch8_4d (1 where 8 or 1, 0 elsewhere)
# For non-1, non-8 channels: output = input * (1 - other_clear_mask)
#
# But we need to handle this per-channel. Simpler:
# output[1] = ch1_new
# output[8] = input[8]
# output[other] = input[other] * (1 - ch1_new) * (1 - ch8)
#   i.e., clear other channels where 1 or 8 is.
#
# Actually, since input is one-hot, input[other] is already 0 where input[8] is 1 or input[1] is 1.
# The only issue: where ch1_new becomes 1 (newly), input[0] was 1 (color 0).
# So we need to clear channel 0 (and others) where ch1_new is 1.
#
# clear_mask = ch1_new (1 where we place a 1)
# For channels 0,2,3,4,5,6,7,9: output = input * (1 - clear_mask)

# Create channel mask for Where (channel 1 = True)
chan_mask_vals = np.zeros(10, dtype=np.bool_)
chan_mask_vals[1] = True
chan_mask_init = helper.make_tensor('chan_mask', TensorProto.BOOL, [10], chan_mask_vals)
shape_1_10_1_1 = np.array([1,10,1,1], dtype=np.int64)
shape_chan_init = helper.make_tensor('shape_chan', TensorProto.INT64, [4], shape_1_10_1_1)
nodes.append(helper.make_node('Reshape', ['chan_mask', 'shape_chan'], ['chan_mask_4d']))

# Compute clear_mask = ch1_new
# For channel 0: output[0] = input[0] * (1 - ch1_new)
nodes.append(helper.make_node('Sub', ['one', 'ch1_new'], ['not_ch1']))  # [1,1,30,30]

# For channels that need clearing: multiply input by not_ch1 (broadcast)
# output = input * not_ch1 for channels != 1, != 8
# output[1] = ch1_new
# output[8] = input[8]
#
# Use Where with chan_mask to select:
# - channel 1: ch1_new
# - channel 8: input (ch8_4d, which is input[:,8,:,:])
# - other: input * not_ch1

# Actually, simpler: output = input * not_ch1 (clears all channels where 1 is placed)
# Then set channel 1 to ch1_new and channel 8 to input[8].
# But input[8] * not_ch1 might clear channel 8 where ch1 is placed. But ch1 is only placed
# where input[8] is 0 (not_ch8), so input[8] * not_ch1 = input[8] (unchanged).
#
# So: cleared_input = input * not_ch1 (broadcast not_ch1 [1,1,30,30] to [1,10,30,30])
# Then: output = Where(channel==1, ch1_new, cleared_input)

# cleared_input = input * not_ch1 (broadcast)
nodes.append(helper.make_node('Mul', ['input', 'not_ch1'], ['cleared_input']))

# Now use Where: channel 1 -> ch1_new, else -> cleared_input
nodes.append(helper.make_node('Where', ['chan_mask_4d', 'ch1_new', 'cleared_input'], ['output']))

# Create graph
graph = helper.make_graph(
    nodes,
    'task219',
    [input_tensor],
    [output_tensor],
    [idx8_init, shape_init, zero_const, one_const, axis_const, chan_mask_init, shape_chan_init]
)

# Check opset
model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', opset)])
model.ir_version = 10

# Save
onnx.save(model, 'solvers/task219.onnx')
print('Saved solvers/task219.onnx')

# Verify
import onnxruntime as ort
sess = ort.InferenceSession('solvers/task219.onnx')
import json
d = json.load(open('input/task219.json'))

def encode(grid):
    t = np.zeros((1,10,30,30), np.float32)
    for r, row in enumerate(grid):
        for c, v in enumerate(row):
            if 0 <= v < 10: t[0, v, r, c] = 1.0
    return t

n_pass = n_fail = 0
for split in ['train', 'test', 'arc-gen']:
    for ex in d.get(split, []):
        inp, exp = ex['input'], ex['output']
        if max(len(inp), len(inp[0])) > 30 or max(len(exp), len(exp[0])) > 30: continue
        xi = encode(inp)
        # Encode expected output as one-hot
        xo = np.zeros((1,10,30,30), np.float32)
        for r, row in enumerate(exp):
            for c, v in enumerate(row):
                if 0 <= v < 10: xo[0, v, r, c] = 1.0
        out = sess.run(['output'], {'input': xi})[0]
        out_bin = (out > 0.0).astype(np.float32)
        if np.array_equal(out_bin, xo): n_pass += 1
        else: n_fail += 1
print(f'pass={n_pass} fail={n_fail}')
