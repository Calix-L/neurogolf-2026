"""Custom solvers for simple transformation tasks using cost=0 ops."""
import onnx
from onnx import helper, TensorProto
import numpy as np
import json, os, sys

def build_identity():
    """Single Identity node. cost=0, points=25."""
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])
    nodes = [helper.make_node("Identity", ["input"], ["output"])]
    g = helper.make_graph(nodes, "identity", [x], [y])
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 11)], ir_version=10)

def build_transpose():
    """Transpose perm=[0,1,3,2]. cost=0, points=25."""
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])
    nodes = [helper.make_node("Transpose", ["input"], ["output"], perm=[0, 1, 3, 2])]
    g = helper.make_graph(nodes, "transpose", [x], [y])
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 11)], ir_version=10)

if __name__ == "__main__":
    import onnxruntime as ort
    sys.path.insert(0, '.')
    from local_scorer import score_onnx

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

    os.makedirs('solvers', exist_ok=True)

    # Test identity solver on task045 and task112
    for t in [45, 112]:
        d = json.load(open(f'input/task{t:03d}.json'))
        # Verify identity on ALL examples
        all_identity = True
        for split in ['train', 'test', 'arc-gen']:
            for ex in d.get(split, []):
                if ex['input'] != ex['output']:
                    all_identity = False
                    break
            if not all_identity: break
        print(f"task{t:03d}: all_identity={all_identity}")
        if all_identity:
            onnx.save(build_identity(), f'solvers/task{t:03d}_identity.onnx')
            sess = ort.InferenceSession(f'solvers/task{t:03d}_identity.onnx')
            n_pass, n_fail = 0, 0
            for split in ['train', 'test', 'arc-gen']:
                for ex in d.get(split, []):
                    inp, exp = ex['input'], ex['output']
                    if max(len(inp), len(inp[0])) > 30: continue
                    xi = encode(inp)
                    out = sess.run(['output'], {'input': xi})[0]
                    out_bin = (out > 0.0).astype(np.float32)
                    xo = encode_out(exp)
                    if np.array_equal(out_bin, xo): n_pass += 1
                    else: n_fail += 1
            r = score_onnx(f'solvers/task{t:03d}_identity.onnx', encode(d['train'][0]['input']))
            print(f"  pass={n_pass} fail={n_fail} cost={r['cost']} points={r['points']:.3f}")
