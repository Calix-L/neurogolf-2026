"""Custom ONNX solver for ARC task255.
Rule: For each row, if ANY non-zero pixel in cols 0-8, fill ALL zeros in cols 9-29 with color 3.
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

    # 1. Slice cols 0-8: input[:, :, :, 0:9] -> [1, 10, 30, 9]
    starts = numpy_helper.from_array(np.array([0, 0, 0, 0], dtype=np.int64), "starts_left")
    ends = numpy_helper.from_array(np.array([1, 10, 30, 9], dtype=np.int64), "ends_left")
    axes = numpy_helper.from_array(np.array([0, 1, 2, 3], dtype=np.int64), "axes_left")
    inits.extend([starts, ends, axes])
    nodes.append(helper.make_node("Slice", ["input", "starts_left", "ends_left", "axes_left"], ["left_part"]))

    # 2. ReduceMax over axis 3 (width) -> [1, 10, 30, 1] = has non-zero in left cols
    nodes.append(helper.make_node("ReduceMax", ["left_part"], ["has_left_ch"], axes=[3], keepdims=1))

    # 3. ReduceMax over axis 1 (channels) -> [1, 1, 30, 1] = row has non-zero left
    nodes.append(helper.make_node("ReduceMax", ["has_left_ch"], ["row_has_left"], axes=[1], keepdims=1))

    # 4. Cast to bool
    nodes.append(helper.make_node("Cast", ["row_has_left"], ["row_has_left_bool"], to=TensorProto.BOOL))

    # 5. Build mask: cols >= 9
    # Create a [1, 1, 1, 30] array with 1 where col >= 9
    col_mask = np.zeros((1, 1, 1, 30), dtype=np.bool_)
    col_mask[0, 0, 0, 9:] = True
    col_mask_init = numpy_helper.from_array(col_mask, "col_mask")
    inits.append(col_mask_init)

    # 6. And row_has_left (broadcast [1,1,30,1]) with col_mask [1,1,1,30] -> [1,1,30,30]
    nodes.append(helper.make_node("And", ["row_has_left_bool", "col_mask"], ["fill_mask"]))

    # 7. Cast fill_mask to float32 and multiply by 3 for color 3 channel contribution
    # output[3] = input[3] OR fill_mask
    # output[c!=3] = input[c]

    # Get channel 3 from input
    starts3 = numpy_helper.from_array(np.array([0, 3, 0, 0], dtype=np.int64), "starts3")
    ends3 = numpy_helper.from_array(np.array([1, 4, 30, 30], dtype=np.int64), "ends3")
    axes3 = numpy_helper.from_array(np.array([0, 1, 2, 3], dtype=np.int64), "axes3")
    inits.extend([starts3, ends3, axes3])
    nodes.append(helper.make_node("Slice", ["input", "starts3", "ends3", "axes3"], ["ch3"]))

    # Cast ch3 to bool
    nodes.append(helper.make_node("Cast", ["ch3"], ["ch3_bool"], to=TensorProto.BOOL))

    # Or ch3_bool with fill_mask
    nodes.append(helper.make_node("Or", ["ch3_bool", "fill_mask"], ["ch3_new_bool"]))

    # Cast back to float32
    nodes.append(helper.make_node("Cast", ["ch3_new_bool"], ["ch3_new"], to=TensorProto.FLOAT))

    # Get channels 0-2 and 4-9
    # Channels 0-2: [1, 3, 30, 30]
    starts_lo = numpy_helper.from_array(np.array([0, 0, 0, 0], dtype=np.int64), "starts_lo")
    ends_lo = numpy_helper.from_array(np.array([1, 3, 30, 30], dtype=np.int64), "ends_lo")
    inits.extend([starts_lo, ends_lo])
    nodes.append(helper.make_node("Slice", ["input", "starts_lo", "ends_lo", "axes3"], ["ch_lo"]))

    # Channels 4-9: [1, 6, 30, 30]
    starts_hi = numpy_helper.from_array(np.array([0, 4, 0, 0], dtype=np.int64), "starts_hi")
    ends_hi = numpy_helper.from_array(np.array([1, 10, 30, 30], dtype=np.int64), "ends_hi")
    inits.extend([starts_hi, ends_hi])
    nodes.append(helper.make_node("Slice", ["input", "starts_hi", "ends_hi", "axes3"], ["ch_hi"]))

    # Concat: ch_lo (3) + ch3_new (1) + ch_hi (6) = 10 channels
    nodes.append(helper.make_node("Concat", ["ch_lo", "ch3_new", "ch_hi"], ["output"], axis=1))

    graph = helper.make_graph(nodes, "task255", [x], [y], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], ir_version=10)
    return model

if __name__ == "__main__":
    import onnxruntime as ort
    sys.path.insert(0, '.')
    from local_scorer import score_onnx

    m = build()
    os.makedirs('solvers', exist_ok=True)
    onnx.save(m, 'solvers/task255_custom.onnx')

    # Verify
    def encode(grid):
        t = np.zeros((1,10,30,30), np.float32)
        for r, row in enumerate(grid):
            for c, v in enumerate(row):
                if 0 <= v < 10: t[0, v, r, c] = 1.0
        return t
    def encode_out(grid):
        t = np.zeros((1,10,30,30), np.float32)
        for r, row in enumerate(grid):
            for c, v in enumerate(row):
                if 0 <= v < 10: t[0, v, r, c] = 1.0
        return t

    d = json.load(open('input/task255.json'))
    sess = ort.InferenceSession('solvers/task255_custom.onnx')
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
    print(f"task255 custom: pass={n_pass} fail={n_fail}")

    r = score_onnx('solvers/task255_custom.onnx', encode(d['train'][0]['input']))
    print(f"cost={r['cost']} points={r['points']:.3f} status={r['status']}")
