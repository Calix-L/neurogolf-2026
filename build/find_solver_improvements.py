"""For each task with a passing solver, compare solver cost vs franksunp 7150 baseline cost.
Find improvements.
"""
import os, sys, json, glob, csv
sys.path.insert(0, '.')
from local_scorer import score_onnx
import numpy as np

def load_input(task_num):
    d = json.load(open(f'input/task{task_num:03d}.json'))
    grid = d['train'][0]['input']
    x = np.zeros((1,10,30,30), np.float32)
    for r, row in enumerate(grid):
        for c, v in enumerate(row):
            if 0 <= v < 10: x[0, v, r, c] = 1.0
    return x

# Read franksunp 7150 audit
baseline = {}
for r in csv.DictReader(open('audit_franksunp_7150.csv')):
    baseline[int(r['task'])] = (int(r['cost']), float(r['points']))

# List of passing solvers (from validate_solvers output)
passing_solvers = [
    (88, 'solvers/task088_f16auto.onnx'),
    (90, 'solvers/task090_scratch.onnx'),
    (90, 'solvers/task090_v2_optimized.onnx'),
    (91, 'solvers/task091_f16auto.onnx'),
    (101, 'solvers/task101_v2_optimized.onnx'),
    (118, 'solvers/task118.onnx'),
    (118, 'solvers/task118_einsum_optimized.onnx'),
    (118, 'solvers/task118_optimized.onnx'),
    (127, 'solvers/task127_fixed.onnx'),
    (133, 'solvers/task133_optimized.onnx'),
    (135, 'solvers/task135_fixed.onnx'),
    (146, 'solvers/task146_fixed.onnx'),
    (149, 'solvers/task149_fixed.onnx'),
    (150, 'solvers/task150_tony.onnx'),
    (155, 'solvers/task155_tony.onnx'),
    (158, 'solvers/task158_optimized.onnx'),
    (173, 'solvers/task173_optimized.onnx'),
    (187, 'solvers/task187_optimized.onnx'),
    (187, 'solvers/task187_tony.onnx'),
    (187, 'solvers/task187_v2_optimized.onnx'),
    (198, 'solvers/task198_v2_optimized.onnx'),
    (202, 'solvers/task202_optimized.onnx'),
    (204, 'solvers/task204_scratch_v2.onnx'),
    (205, 'solvers/task205_koj_f16.onnx'),
    (205, 'solvers/task205_optimized.onnx'),
    (209, 'solvers/task209_koj_f16.onnx'),
    (209, 'solvers/task209_optimized.onnx'),
    (209, 'solvers/task209_tony.onnx'),
    (219, 'solvers/task219_optimized.onnx'),
    (233, 'solvers/task233_optimized.onnx'),
    (240, 'solvers/task240_fixed.onnx'),
    (240, 'solvers/task240_tony.onnx'),
    (243, 'solvers/task243_optimized.onnx'),
    (255, 'solvers/task255_optimized.onnx'),
    (258, 'solvers/task258_tony.onnx'),
    (270, 'solvers/task270_scratch.onnx'),
    (270, 'solvers/task270_v2_optimized.onnx'),
    (285, 'solvers/task285.onnx'),
    (286, 'solvers/task286_optimized.onnx'),
    (310, 'solvers/task310_v2_optimized.onnx'),
    (319, 'solvers/task319_optimized.onnx'),
    (333, 'solvers/task333_v2_optimized.onnx'),
    (338, 'solvers/task338_v2_optimized.onnx'),
    (340, 'solvers/task340_einsum_optimized.onnx'),
    (346, 'solvers/task346_f16auto.onnx'),
    (366, 'solvers/task366_optimized.onnx'),
    (367, 'solvers/task367_v2.onnx'),
    (370, 'solvers/task370_einsum_optimized.onnx'),
    (391, 'solvers/task391_tony.onnx'),
    (396, 'solvers/task396_optimized.onnx'),
]

# Score each solver, find cheapest per task
best_per_task = {}  # task -> (cost, points, path)
for task_num, path in passing_solvers:
    if not os.path.exists(path): continue
    x = load_input(task_num)
    r = score_onnx(path, x)
    if r['status'] == 'ok':
        if task_num not in best_per_task or r['cost'] < best_per_task[task_num][0]:
            best_per_task[task_num] = (r['cost'], r['points'], path)

# Compare to baseline
improvements = []
for task_num, (sol_cost, sol_pts, sol_path) in best_per_task.items():
    base_cost, base_pts = baseline.get(task_num, (float('inf'), 0))
    if sol_cost < base_cost:
        gain = sol_pts - base_pts
        improvements.append((task_num, base_cost, sol_cost, gain, sol_path))

improvements.sort(key=lambda x: -x[3])
print(f"{'task':>4} {'base_cost':>10} {'sol_cost':>10} {'gain':>7} {'path'}")
total = 0
for t, bc, sc, g, p in improvements:
    print(f"{t:>4} {bc:>10} {sc:>10} {g:>7.3f} {p}")
    total += g
print(f"\nTotal potential gain: {total:.3f} points")
print(f"Projected LB: {7150.21 + total:.2f}")
