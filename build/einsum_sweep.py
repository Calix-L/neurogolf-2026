"""GPU sweep Einsum equations for all 400 tasks.
Find equations that produce exact match using only Einsum(input, input) or Einsum(input) - cost=0.
"""
import os, sys, json, itertools, glob
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
import onnxruntime as ort

def load_all_examples(task_num):
    d = json.load(open(f'input/task{task_num:03d}.json'))
    ins, outs = [], []
    for ex in d.get('train', []) + d.get('test', []) + d.get('arc-gen', []):
        gi, go = ex['input'], ex['output']
        if max(len(gi), len(gi[0]), len(go), len(go[0])) > 30: continue
        ti = np.zeros((1, 10, 30, 30), np.float32)
        to = np.zeros((1, 10, 30, 30), np.float32)
        for r, row in enumerate(gi):
            for c, v in enumerate(row): ti[0, v, r, c] = 1.0
        for r, row in enumerate(go):
            for c, v in enumerate(row): to[0, v, r, c] = 1.0
        ins.append(ti); outs.append(to)
    return ins, outs

def make_einsum_model(equation, num_inputs=2):
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])
    if num_inputs == 2:
        node = helper.make_node("Einsum", ["input", "input"], ["output"], equation=equation)
    else:
        node = helper.make_node("Einsum", ["input"], ["output"], equation=equation)
    g = helper.make_graph([node], "e", [x], [y])
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 12)], ir_version=10)

def test_equation(equation, ins, outs, num_inputs=2):
    """Test if equation produces exact match on all examples."""
    try:
        m = make_einsum_model(equation, num_inputs)
        sess = ort.InferenceSession(m.SerializeToString())
        for xi, xo in zip(ins, outs):
            out = sess.run(['output'], {'input': xi})[0]
            out_bin = (out > 0).astype(np.float32)
            if not np.array_equal(out_bin, xo):
                return False
        return True
    except Exception:
        return False

# Generate equation candidates: 4 dims n,c,h,w
# Format: "abcd,abcd->abcd" type permutations
# Self-gating: two copies of input with different index orderings
dims = 'nchw'
# Generate all 2-input equations of form "X1,X2->X3" where X1,X2 are permutations of nchw
perms = list(itertools.permutations(dims))
equations = set()
for p1 in perms:
    for p2 in perms:
        for p3 in perms:
            eq = f"{''.join(p1)},{''.join(p2)}->{''.join(p3)}"
            equations.add(eq)
# Also single input equations
single_eqs = set()
for p in perms:
    single_eqs.add(f"{''.join(p)}->{''.join(p)}")

print(f"Testing {len(equations)} 2-input + {len(single_eqs)} 1-input equations per task", flush=True)

# Test on all tasks
results = []
for t in range(1, 401):
    ins, outs = load_all_examples(t)
    if not ins: continue
    # Quick test on first example to filter
    found = False
    for eq in equations:
        if test_equation(eq, ins[:1], outs[:1], num_inputs=2):
            # Verify on all
            if test_equation(eq, ins, outs, num_inputs=2):
                results.append((t, eq, 2))
                print(f"task{t:03d}: 2-input '{eq}'", flush=True)
                found = True
                break
    if found: continue
    for eq in single_eqs:
        if test_equation(eq, ins[:1], outs[:1], num_inputs=1):
            if test_equation(eq, ins, outs, num_inputs=1):
                results.append((t, eq, 1))
                print(f"task{t:03d}: 1-input '{eq}'", flush=True)
                break

print(f"\n=== {len(results)} tasks with Einsum solution ===")
for t, eq, ni in results:
    print(f"  task{t:03d}: {eq} ({ni} inputs)")
