"""Find cheapest valid task across ALL bundles using ORT 1.26.
Compare to current best (franksunp 7240 v2 + task270) and find improvements.
"""
import os, sys, json, glob, zipfile, shutil
sys.path.insert(0, '.')
from local_scorer import score_onnx
import numpy as np
import multiprocessing as mp

BUNDLES = [
    'bundles/franksunp_7240/extracted',
    'bundles/franksunp_7240_v2/extracted',
    'bundles/lucifer_chimera/extracted',
    'bundles/uditjain_7239/extracted',
    'bundles/uditjain_7238/extracted',
    'bundles/waterxiao_v130/extracted',
    'bundles/waterxiao_v129/extracted',
    'bundles/waterxiao_7237/extracted',
    'bundles/velvetcrystal_7237/extracted',
    'bundles/franksunp_7237/extracted',
    'bundles/biohack_best_7237/_src_A',
    'bundles/biohack_best_7237/_src_B',
    'bundles/biohack_best_7237/_stage',
    'bundles/biohack_v20/_src_A',
    'bundles/biohack_v20/_src_B',
    'bundles/biohack_v20/_stage',
    'bundles/biohack_best_blend_latest/_src_A',
    'bundles/biohack_best_blend_latest/_src_B',
    'bundles/biohack_best_blend_latest/_stage',
    'bundles/biohack_0805/_src_A',
    'bundles/biohack_0805/_src_B',
    'bundles/biohack_0805/_stage',
    'bundles/kojimar_latest/extracted',
    'bundles/kokinn_7151_84/extracted',
    'bundles/kokinn_7148_89/extracted',
    'bundles/kokinn_v32_out/extracted',
    'bundles/kokinn_v30_out/extracted',
    'bundles/franksunp_7150_64/extracted',
    'bundles/franksunp_7150_58/extracted',
    'bundles/franksunp_7150/extracted',
    'bundles/franksunp_7145/extracted',
    'bundles/franksunp_7141_mark_b/extracted',
    'bundles/borealis27_7146_out/extracted',
    'bundles/nctuan/extracted',
    'bundles/qinghchen_7144_out/extracted',
    'bundles/qinghchen_overlay/extracted',
    'bundles/seddik_latest/extracted/submission',
]

# Also add solvers
SOLVERS = sorted(glob.glob('solvers/task*.onnx'))

def load_input(t):
    d = json.load(open(f'input/task{t:03d}.json'))
    grid = d['train'][0]['input']
    x = np.zeros((1,10,30,30), np.float32)
    for r, row in enumerate(grid):
        for c, v in enumerate(row):
            if 0 <= v < 10: x[0, v, r, c] = 1.0
    return x

def score_one(args):
    t, path = args
    try:
        r = score_onnx(path, load_input(t))
        if r['status'] == 'ok':
            return (t, path, r['cost'], r['points'])
    except:
        pass
    return None

print("Gathering all candidates...", flush=True)
all_candidates = []
for t in range(1, 401):
    for b in BUNDLES:
        p = os.path.join(b, f'task{t:03d}.onnx')
        if os.path.exists(p):
            all_candidates.append((t, p))
    for p in SOLVERS:
        name = os.path.basename(p)
        digits = ''.join(ch for ch in name if ch.isdigit())
        if len(digits) >= 3:
            t = int(digits[:3])
            if t == 1 or t <= 400:
                all_candidates.append((t, p))

print(f"Total candidates: {len(all_candidates)}", flush=True)

# Score in parallel
with mp.Pool(min(mp.cpu_count(), 32)) as pool:
    results = pool.map(score_one, all_candidates, chunksize=10)

# Find best per task
best = {}
for r in results:
    if r is None: continue
    t, path, cost, pts = r
    if t not in best or cost < best[t][2]:
        best[t] = (path, cost, cost, pts)

# Current baseline
current = {}
for t in range(1, 401):
    p = f'bundles/franksunp_7240_v2/extracted/task{t:03d}.onnx'
    if t == 270: p = 'solvers/task270_scratch.onnx'
    if os.path.exists(p):
        r = score_onnx(p, load_input(t))
        if r['status'] == 'ok':
            current[t] = (r['cost'], r['points'])

# Find improvements
improvements = []
for t in range(1, 401):
    if t not in best or t not in current: continue
    b_path, _, b_cost, b_pts = best[t]
    c_cost, c_pts = current[t]
    if b_cost < c_cost:
        import math
        gain = b_pts - c_pts
        if gain > 0.001:
            improvements.append((t, c_cost, b_cost, gain, b_path))

improvements.sort(key=lambda x: -x[3])
total = sum(x[3] for x in improvements)
print(f"\nImprovements: {len(improvements)}, total gain: {total:.3f}")
print(f"Projected: {7240.31 + total:.2f}")
for t, cc, bc, g, p in improvements[:30]:
    print(f"  task{t:03d}: cur={cc} -> {bc} (+{g:.3f}) {p}")
