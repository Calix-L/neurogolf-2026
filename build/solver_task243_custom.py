"""Custom ONNX solver for ARC task243.
Rule: Replace all 0s with 1s, EXCEPT 0s in enclosed regions (not reachable from border via 4-connectivity through 0s).

Strategy: Flood fill from borders using iterative dilation.
- Start with border 0-cells as "outside" mask
- Dilate 29 times (max grid size): any 0-cell adjacent to "outside" becomes "outside"
- Final: 0-cells that are NOT "outside" = enclosed (stay 0)
- 0-cells that ARE "outside" = become 1
- Non-0 cells: unchanged

Input/output: [1, 10, 30, 30] float32 one-hot.
"""
import onnx
from onnx import helper, TensorProto, numpy_helper
import numpy as np
import json, os, sys

def build():
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])

    nodes = []
    inits = []

    # Step 1: Get channel 0 (background) as bool mask [1, 1, 30, 30]
    starts0 = numpy_helper.from_array(np.array([0, 0, 0, 0], dtype=np.int64), "starts0")
    ends0 = numpy_helper.from_array(np.array([1, 1, 30, 30], dtype=np.int64), "ends0")
    axes0 = numpy_helper.from_array(np.array([0, 1, 2, 3], dtype=np.int64), "axes0")
    inits.extend([starts0, ends0, axes0])
    nodes.append(helper.make_node("Slice", ["input", "starts0", "ends0", "axes0"], ["ch0"]))
    nodes.append(helper.make_node("Cast", ["ch0"], ["ch0_bool"], to=TensorProto.BOOL))

    # Step 2: Create border mask [1, 1, 30, 30] - True where on border AND is 0
    # Border = row 0, row 29, col 0, col 29
    # Use MaxPool to detect border: pool over entire grid gives "any True" but we need border cells only
    # Simpler: create a [1,1,30,30] border mask manually
    border_mask = np.zeros((1, 1, 30, 30), dtype=np.bool_)
    border_mask[0, 0, 0, :] = True   # row 0
    border_mask[0, 0, 29, :] = True  # row 29
    border_mask[0, 0, :, 0] = True   # col 0
    border_mask[0, 0, :, 29] = True   # col 29
    border_init = numpy_helper.from_array(border_mask, "border_mask")
    inits.append(border_init)

    # outside = border AND is_0
    nodes.append(helper.make_node("And", ["border_mask", "ch0_bool"], ["outside"]))

    # Step 3: Iterative dilation - 29 iterations
    # Each iteration: outside = outside OR (is_0 AND neighbor_of_outside)
    # neighbor: use MaxPool with kernel [1,3,3] pads [0,1,1,0,1,1] to get "any outside in 3x3 neighborhood"
    # But MaxPool on bool: need to cast to float first, MaxPool, then back to bool
    # Actually MaxPool works on float. Cast outside to float, MaxPool, compare >0.

    # MaxPool pads: [1,1,1,1] (top, bottom, left, right) for 2D
    # Actually pads format for MaxPool with kernel_shape=[1,3,3] is [1,1,1,1] (x1_begin, x2_begin, x3_begin, x4_begin? No)
    # pads = [x1_begin, x2_begin, x3_begin, x4_begin, x1_end, x2_end, x3_end, x4_end]
    # For [1,1,30,30] with 3x3 kernel, pads = [0,0,1,1,0,0,1,1]
    pads_arr = numpy_helper.from_array(np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64), "pads")
    inits.append(pads_arr)

    for i in range(29):
        # Cast outside to float for MaxPool
        nodes.append(helper.make_node("Cast", [f"outside" if i == 0 else f"outside_{i}"], [f"outside_f_{i}"], to=TensorProto.FLOAT))
        # MaxPool to dilate
        nodes.append(helper.make_node("MaxPool", [f"outside_f_{i}"], [f"dilated_{i}"],
                                      kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]))
        # Cast back to bool
        nodes.append(helper.make_node("Cast", [f"dilated_{i}"], [f"dilated_b_{i}"], to=TensorProto.BOOL))
        # New outside = dilated OR (border AND is_0) OR (is_0 AND dilated)
        # Actually: outside = (is_0 AND (outside OR dilated))
        nodes.append(helper.make_node("Or", [f"outside" if i == 0 else f"outside_{i}", f"dilated_b_{i}"], [f"expanded_{i}"]))
        nodes.append(helper.make_node("And", ["ch0_bool", f"expanded_{i}"], [f"outside_{i+1}"]))

    # Step 4: outside_29 is the final "reachable from border" mask
    # Cells that are 0 AND outside → become 1
    # Cells that are 0 AND NOT outside → stay 0 (enclosed)
    # Cells that are non-0 → unchanged

    # New channel 0 = 0 AND NOT outside (enclosed 0s stay as 0)
    nodes.append(helper.make_node("Not", ["outside_29"], ["not_outside"]))
    nodes.append(helper.make_node("And", ["ch0_bool", "not_outside"], ["new_ch0_bool"]))
    nodes.append(helper.make_node("Cast", ["new_ch0_bool"], ["new_ch0"], to=TensorProto.FLOAT))

    # New channel 1 = original 1 OR (0 AND outside) = original 1 OR (NOT original_nonzero AND outside)
    # Actually: new ch1 = original ch1 OR (original ch0 AND outside)
    # = (original nonzero → keep) OR (was 0 and outside → 1)
    starts1 = numpy_helper.from_array(np.array([0, 1, 0, 0], dtype=np.int64), "starts1")
    ends1 = numpy_helper.from_array(np.array([1, 2, 30, 30], dtype=np.int64), "ends1")
    inits.extend([starts1, ends1])
    nodes.append(helper.make_node("Slice", ["input", "starts1", "ends1", "axes0"], ["ch1"]))
    nodes.append(helper.make_node("Cast", ["ch1"], ["ch1_bool"], to=TensorProto.BOOL))
    nodes.append(helper.make_node("And", ["ch0_bool", "outside_29"], ["filled_bool"]))
    nodes.append(helper.make_node("Or", ["ch1_bool", "filled_bool"], ["new_ch1_bool"]))
    nodes.append(helper.make_node("Cast", ["new_ch1_bool"], ["new_ch1"], to=TensorProto.FLOAT))

    # Get channels 2-9
    starts_hi = numpy_helper.from_array(np.array([0, 2, 0, 0], dtype=np.int64), "starts_hi")
    ends_hi = numpy_helper.from_array(np.array([1, 10, 30, 30], dtype=np.int64), "ends_hi")
    inits.extend([starts_hi, ends_hi])
    nodes.append(helper.make_node("Slice", ["input", "starts_hi", "ends_hi", "axes0"], ["ch_hi"]))

    # Concat: new_ch0 (1) + new_ch1 (1) + ch_hi (8) = 10
    nodes.append(helper.make_node("Concat", ["new_ch0", "new_ch1", "ch_hi"], ["output"], axis=1))

    graph = helper.make_graph(nodes, "task243", [x], [y], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], ir_version=10)
    return model

if __name__ == "__main__":
    import onnxruntime as ort
    sys.path.insert(0, '.')
    from local_scorer import score_onnx

    m = build()
    os.makedirs('solvers', exist_ok=True)
    onnx.save(m, 'solvers/task243_custom.onnx')

    def encode(grid):
        t = np.zeros((1, 10, 30, 30), np.float32)
        for r, row in enumerate(grid):
            for c, v in enumerate(row):
                if 0 <= v < 10: t[0, v, r, c] = 1.0
        return t
    def encode_out(grid):
        t = np.zeros((1, 10, 30, 30), np.float32)
        for r, row in enumerate(grid):
            for c, v in enumerate(row):
                if 0 <= v < 10: t[0, v, r, c] = 1.0
        return t

    d = json.load(open('input/task243.json'))
    sess = ort.InferenceSession('solvers/task243_custom.onnx')
    n_pass, n_fail = 0, 0
    for split in ['train', 'test', 'arc-gen']:
        for ex in d.get(split, []):
            inp, exp = ex['input'], ex['output']
            if max(len(inp), len(inp[0])) > 30 or max(len(exp), len(exp[0])) > 30: continue
            xi, xo = encode(inp), encode_out(exp)
            out = sess.run(['output'], {'input': xi})[0]
            out_bin = (out > 0.0).astype(np.float32)
            if np.array_equal(out_bin, xo): n_pass += 1
            else: n_fail += 1
    print(f"task243 custom: pass={n_pass} fail={n_fail}")

    r = score_onnx('solvers/task243_custom.onnx', encode(d['train'][0]['input']))
    print(f"cost={r['cost']} points={r['points']:.3f} status={r['status']}")
