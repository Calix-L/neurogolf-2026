"""Extended Einsum sweep with contraction indices.
Test equations like nchw,nkwh->nchw where k is a contracting index.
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

# Base dims: n,c,h,w for input [1,10,30,30]
# Extra contraction indices: k, l, m (each maps to one of the 4 dims)
# Equation: P1, P2 -> nchw where P1, P2 are 4-letter words from {n,c,h,w,k,l,m}
# k must appear in both inputs to contract

base = 'nchw'
extra = 'klm'  # contraction indices
all_letters = base + extra  # 7 letters

# Generate equations: 2 inputs of 4 letters each, output nchw
# Each input is a permutation of 4 letters chosen from all_letters
# At least one extra letter must appear in both inputs (contracted)
# Output is always 'nchw'

from itertools import permutations, combinations

results = []
for t in range(1, 401):
    ins, outs = load_examples(t, max_ex=3)
    if not ins: continue
    x = ins[0]
    xo = outs[0]
    found = False

    # Generate candidate input specs: 4 letters from 7, with repetition allowed
    # But must be valid einsum (each letter in one input maps to one dim)
    # Actually for same-shape inputs, each input spec is a permutation of 4 letters
    # where letters can be from {n,c,h,w,k,l,m} but dim sizes must match

    # Simplify: input shape [1,10,30,30], so:
    # dim 0 (n) = 1, dim 1 (c) = 10, dim 2 (h) = 30, dim 3 (w) = 30
    # h and w have same size (30), so can swap freely
    # n (size 1) can map to any dim of size 1 (only n)
    # c (size 10) can map to any dim of size 10 (only c)
    # So valid mappings: dim 0->n, dim 1->c, dim 2->h or w, dim 3->h or w

    # For contracting index k: must appear in both inputs, maps to same dim size
    # k can map to c (size 10) or h/w (size 30)

    # Let's generate: each input is permutation of [n, c, X, Y] where X,Y in {h,w,k}
    # and k must be in both inputs, contracting
    # Actually, let's just enumerate all 4-letter words from {n,c,h,w,k} with
    # constraint that n->dim0, c->dim1, h/w->dim2/3, and k can replace h or w

    input_specs = []
    # Base: n,c,h,w permutations (24)
    for p in permutations('nchw'):
        input_specs.append(''.join(p))
    # With k replacing h or w (contracting)
    for p in permutations('nckw'):
        input_specs.append(''.join(p))
    for p in permutations('nchk'):
        input_specs.append(''.join(p))
    # With k replacing c (contracting over channels)
    for p in permutations('nkhw'):
        input_specs.append(''.join(p))
    # With two extra indices
    for p in permutations('klhw'):
        input_specs.append(''.join(p))
    for p in permutations('klcw'):
        input_specs.append(''.join(p))

    input_specs = list(set(input_specs))

    for p1 in input_specs:
        if found: break
        for p2 in input_specs:
            eq = f"{p1},{p2}->nchw"
            try:
                result = np.einsum(eq, x, x)
                if result.shape != (1, 10, 30, 30): continue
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

print(f"\n=== {len(results)} tasks with Einsum solution ===")
for t, eq in results:
    print(f"  task{t:03d}: {eq}")
