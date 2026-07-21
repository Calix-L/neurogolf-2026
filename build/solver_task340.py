"""Custom solver for task340: move non-zero pixels one step diagonally down-right.
Border rows (top and bottom) remain unchanged.
"""
import onnx
from onnx import helper, TensorProto, numpy_helper
import numpy as np
import json, sys
sys.path.insert(0, '.')

def build_task340_solver():
    """Build ONNX that:
    1. Shifts input down-right by 1 (output[r][c] = input[r-1][c-1])
    2. Keeps border rows (0 and 29) unchanged
    3. Output = Where(border_mask, input, shifted)
    """
    # Input/output: [1, 10, 30, 30] float32
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])

    nodes = []

    # Step 1: Shift input down-right by 1 using Pad (opset 11 style) + Slice
    # Pad: add 1 row at top, 1 col at left → [1, 10, 31, 31]
    pad_pads = numpy_helper.from_array(np.array([0, 0, 1, 1, 0, 0, 0, 0], dtype=np.int64), "pad_pads")
    pad_val = numpy_helper.from_array(np.array(0.0, dtype=np.float32), "pad_val")
    nodes.append(helper.make_node("Pad", ["input", "pad_pads", "pad_val"], ["padded"], mode="constant"))

    # Slice: crop to [1, 10, 30, 30] starting at [0, 0, 0, 0]... wait
    # padded is [1, 10, 31, 31]. We want shifted[r][c] = padded[r][c] = input[r-1][c-1]
    # So shifted = padded[0:1, 0:10, 0:30, 0:30]... no
    # Actually padded[r][c] = input[r-1][c-1] for r>=1, c>=1
    # We want shifted[r][c] = padded[r+0][c+0] for the output
    # shifted[0][0] = padded[0][0] = 0 (padded)
    # shifted[1][1] = padded[1][1] = input[0][0]
    # So shifted = padded[0:1, 0:10, 0:30, 0:30]
    slice_starts = numpy_helper.from_array(np.array([0, 0, 0, 0], dtype=np.int64), "slice_starts")
    slice_end = numpy_helper.from_array(np.array([1, 10, 30, 30], dtype=np.int64), "slice_end")
    slice_axes = numpy_helper.from_array(np.array([0, 1, 2, 3], dtype=np.int64), "slice_axes")
    # Wait, this just returns padded[0:1, 0:10, 0:30, 0:30] which is wrong
    # padded is [1, 10, 31, 31]
    # We want shifted = padded[:, :, 0:30, 0:30] → [1, 10, 30, 30]
    # But that's shifted[r][c] = padded[r][c] = (r=0: 0, r>0: input[r-1][c-1] if c>0 else 0)
    # Hmm, that's not right either.

    # Let me reconsider. We want:
    # output[r][c] = input[r-1][c-1] for non-border
    # output[0][c] = input[0][c] (border)
    # output[29][c] = input[29][c] (border)

    # Shift: padded = Pad(input, top=1, left=1) → padded[r][c] = input[r-1][c-1]
    # padded shape: [1, 10, 31, 31]
    # shifted = padded[:, :, 0:30, 0:30] → [1, 10, 30, 30]
    # shifted[r][c] = padded[r][c] = input[r-1][c-1] (for r,c >= 0, with input[-1] = 0)

    # Actually, Pad adds rows AT THE END too? No, pads=[0,0,1,1,0,0] means:
    # begin: [C=0, H=0, W=0, ...] no wait
    # pads format: [x1_begin, x2_begin, x3_begin, x4_begin, x1_end, x2_end, x3_end, x4_end]
    # For [1, 10, 30, 30] (NCHW), pads = [0, 0, 1, 1, 0, 0] means:
    # N: begin=0, end=0
    # C: begin=0, end=0
    # H: begin=1, end=0 → add 1 row at top
    # W: begin=1, end=0 → add 1 col at left
    # Result: [1, 10, 31, 31]

    # Then Slice padded[:, :, 0:30, 0:30] → [1, 10, 30, 30]
    # shifted[r][c] = padded[r][c] (c<30, r<30)
    # = input[r-1][c-1] if r>=1 and c>=1, else 0

    # This is correct! output[r][c] = input[r-1][c-1] for r,c >= 1
    # output[0][c] = 0 (padded), output[r][0] = 0 (padded)

    # But we want output[0][c] = input[0][c] (border), not 0
    # So we use Where(border_mask, input, shifted)

    slice_start = numpy_helper.from_array(np.array([0, 0, 0, 0], dtype=np.int64), "slice_start")
    slice_end = numpy_helper.from_array(np.array([1, 10, 30, 30], dtype=np.int64), "slice_end")
    slice_axes = numpy_helper.from_array(np.array([0, 1, 2, 3], dtype=np.int64), "slice_axes")
    nodes.append(helper.make_node("Slice", ["padded", "slice_start", "slice_end", "slice_axes"], ["shifted"]))

    # Step 2: Create border mask (1 for row 0 and row 29, 0 otherwise)
    # border_mask shape: [1, 1, 30, 30] broadcastable
    # Row 0 = 1, rows 1-28 = 0, row 29 = 1
    border_arr = np.zeros((1, 1, 30, 30), dtype=np.bool_)
    border_arr[0, 0, 0, :] = True   # row 0
    border_arr[0, 0, 29, :] = True  # row 29
    border_mask = numpy_helper.from_array(border_arr, "border_mask")

    # Step 3: Where(border_mask, input, shifted)
    # But Where takes (condition, X, Y) and output = X if condition else Y
    # We want: output = input if border, else shifted
    nodes.append(helper.make_node("Where", ["border_mask", "input", "shifted"], ["output"]))

    graph = helper.make_graph(nodes, "task340", [x], [y],
                              [pad_pads, pad_val, slice_start, slice_end, slice_axes, border_mask])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], ir_version=10)
    return model

if __name__ == "__main__":
    import onnxruntime as ort

    m = build_task340_solver()
    onnx.save(m, '/tmp/task340_custom.onnx')

    # Verify on all examples
    d = json.load(open('input/task340.json'))
    sess = ort.InferenceSession('/tmp/task340_custom.onnx')
    n_pass, n_fail = 0, 0
    for split in ['train', 'test', 'arc-gen']:
        for ex in d.get(split, []):
            inp = ex['input']
            exp = ex['output']
            if max(len(inp), len(inp[0])) > 30 or max(len(exp), len(exp[0])) > 30:
                continue
            xi = np.zeros((1, 10, 30, 30), np.float32)
            for r, row in enumerate(inp):
                for c, v in enumerate(row):
                    if 0 <= v < 10: xi[0, v, r, c] = 1.0
            xo = np.zeros((1, 10, 30, 30), np.float32)
            for r, row in enumerate(exp):
                for c, v in enumerate(row):
                    if 0 <= v < 10: xo[0, v, r, c] = 1.0
            out = sess.run(['output'], {'input': xi})[0]
            out_bin = (out > 0.0).astype(np.float32)
            if np.array_equal(out_bin, xo):
                n_pass += 1
            else:
                n_fail += 1
    print(f"task340 custom: pass={n_pass} fail={n_fail}")

    # Score it
    from local_scorer import score_onnx
    x = np.zeros((1, 10, 30, 30), np.float32)
    x[0, 0, 0, 0] = 1.0
    r = score_onnx('/tmp/task340_custom.onnx', x)
    print(f"Score: {r}")
