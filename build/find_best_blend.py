"""For each task, find the cheapest valid onnx across all bundles.
Uses multiprocessing for speed. Only checks tasks where current cost > threshold.
"""
import os, sys, json, glob, multiprocessing as mp
from functools import partial
sys.path.insert(0, '.')
from local_scorer import score_onnx, real_grids_for
import numpy as np

BUNDLES = [
    "bundles/biohack44_neurogolf-current-public-mixes",
    "bundles/biohack44_neurogolf-super-blend-best-public-score",
    "bundles/biohack_best_blend",
    "bundles/franksunp_7116_79",
    "bundles/franksunp_7117",
    "bundles/kokinn_7117_01",
    "bundles/seddiktrk_surgical-onnx-precision-parameter-reduction",
    "bundles/jonathan_ngc26",
    "datasets/afr1ste_neurogolf-5544-22-open-submission-artifact",
    "datasets/afr1ste_neurogolf-6323-15-controlled-public-artifact",
    "datasets/biohack44_neurogolf-6113-bundle",
    "datasets/jsrdcht_neurogolf-6029-submission-bundle",
    "datasets/konbu17_neurogolf-2026-blended-401-v117",
    "datasets/massimilianoghiotto_neurogolf-6425",
    "datasets/octaviograu_neurogolf-manual-rewrites-v205",
    "datasets/tonylica_google-neurogolf-2026-public",
]
TASK_DIR = "input"

def find_onnx_for_task(task_num):
    """Find all taskNNN.onnx files across bundles."""
    pattern = f"task{task_num:03d}.onnx"
    results = []
    for bundle in BUNDLES:
        for root, _, files in os.walk(bundle):
            if pattern in files:
                results.append(os.path.join(root, pattern))
    return results

def score_one(args):
    task_num, path = args
    rg = real_grids_for(task_num, TASK_DIR)
    use = rg[0] if rg else np.zeros((1,10,30,30), np.float32)
    if not rg:
        use[0,0,0,0] = 1.0
    r = score_onnx(path, use)
    return (task_num, path, r.get("status"), r.get("cost"), r.get("points"))

def main():
    # Read current audit
    import csv
    current = {}
    for r in csv.DictReader(open("audit_cost.csv")):
        current[int(r["task"])] = int(r["cost"])

    # For each task, gather all candidates
    all_candidates = []
    for task_num in range(1, 401):
        paths = find_onnx_for_task(task_num)
        all_candidates.extend([(task_num, p) for p in paths])

    print(f"Total candidates to score: {len(all_candidates)}", flush=True)

    # Score in parallel
    with mp.Pool(mp.cpu_count()) as pool:
        results = pool.map(score_one, all_candidates, chunksize=20)

    # Organize by task
    best_per_task = {}  # task -> (path, cost, points)
    for task_num, path, status, cost, points in results:
        if status != "ok" or cost is None:
            continue
        if task_num not in best_per_task or cost < best_per_task[task_num][2]:
            best_per_task[task_num] = (path, status, cost, points)

    # Compare to current
    improvements = []
    for task_num in range(1, 401):
        cur_cost = current.get(task_num, 0)
        if task_num in best_per_task:
            best_path, _, best_cost, best_pts = best_per_task[task_num]
            if best_cost < cur_cost:
                import math
                cur_pts = max(1.0, 25.0 - math.log(max(1.0, cur_cost)))
                gain = best_pts - cur_pts
                improvements.append((task_num, cur_cost, best_cost, gain, best_path))

    improvements.sort(key=lambda x: -x[3])
    print(f"\n{'task':>4} {'cur_cost':>10} {'new_cost':>10} {'gain':>7} {'new_path'}")
    total_gain = 0
    for task_num, cur, new, gain, path in improvements[:50]:
        print(f"{task_num:>4} {cur:>10} {new:>10} {gain:>7.3f} {path}")
        total_gain += gain
    print(f"\nTotal potential gain (all improvements): {total_gain:.2f} points")
    print(f"Improvements found: {len(improvements)}")

    # Save best per task to json for next step
    best_map = {}
    for task_num, (path, _, cost, pts) in best_per_task.items():
        best_map[task_num] = {"path": path, "cost": cost, "points": pts}
    with open("best_per_task.json", "w") as f:
        json.dump(best_map, f, indent=2)
    print("Saved best_per_task.json")

if __name__ == "__main__":
    main()
