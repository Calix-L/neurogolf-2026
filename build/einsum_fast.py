"""Fast Einsum sweep using numpy - no ONNX session creation.
Only test equations where output shape matches [1,10,30,30].
"""
import os, sys, json, itertools
import numpy as np

def load_examples(task_num, max_ex=5):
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
        if len(ins) >= max_ex: break
    return ins, outs

# Generate valid 2-input equations
# Input shape [1,10,30,30], dims labeled n,c,h,w
# For Einsum(input, input), both inputs have same shape
# Output must be [1,10,30,30] to match
# Equation format: "ij kl, mn op -> ijklmnop" but with 4 indices each
# Valid: each input uses 4 letters from {n,c,h,w}, output uses 4 letters
# Constraint: output shape [1,10,30,30] means output letters map to (n,c,h,w) in order
letters = 'nchw'
perms = list(itertools.permutations(letters))

# 2-input: sum over shared indices
# For self-gating: input1 and input2 are same tensor
# output = einsum(eq, x, x)
# Key insight: for one-hot input, x*x = x (elementwise)
# So any equation that computes elementwise product works as identity
# But some equations do channel mixing

results = []
for t in range(1, 401):
    ins, outs = load_examples(t, max_ex=3)
    if not ins: continue
    x = ins[0]
    xo = outs[0]
    found = False
    # Test 2-input equations
    for p1 in perms:
        if found: break
        eq1 = ''.join(p1)
        for p2 in perms:
            eq2 = ''.join(p2)
            # Output must preserve nchw order
            eq_out = 'nchw'
            eq = f"{eq1},{eq2}->{eq_out}"
            try:
                result = np.einsum(eq, x, x)
                if result.shape != (1, 10, 30, 30): continue
                # Check binarized match
                result_bin = (result > 0).astype(np.float32)
                if np.array_equal(result_bin, xo):
                    # Verify on all examples
                    all_match = True
                    for xi, xoi in zip(ins[1:], outs[1:]):
                        r = np.einsum(eq, xi, xi)
                        if not np.array_equal((r > 0).astype(np.float32), xoi):
                            all_match = False; break
                    if all_match:
                        results.append((t, eq))
                        print(f"task{t:03d}: {eq}", flush=True)
                        found = True
                        break
            except Exception:
                continue
    if found: continue
    # Test 1-input equations
    for p in perms:
        eq = f"{''.join(p)}->nchw"
        try:
            result = np.einsum(eq, x)
            if result.shape != (1, 10, 30, 30): continue
            result_bin = (result > 0).astype(np.float32)
            if np.array_equal(result_bin, xo):
                all_match = True
                for xi, xoi in zip(ins[1:], outs[1:]):
                    r = np.einsum(eq, xi)
                    if not np.array_equal((r > 0).astype(np.float32), xoi):
                        all_match = False; break
                if all_match:
                    results.append((t, eq))
                    print(f"task{t:03d}: {eq} (1-input)", flush=True)
                    break
        except Exception:
            continue

print(f"\n=== {len(results)} tasks with Einsum solution ===")
for t, eq in results:
    print(f"  task{t:03d}: {eq}")
