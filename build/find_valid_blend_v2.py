"""Compare current submission vs new bundles (kokinn v30, qinghchen, franksunp 7141).
For each task, find the cheapest VALID version and compute potential gain.
"""
import os, sys, json, glob, multiprocessing as mp
sys.path.insert(0, '.')
import onnxruntime as ort
import numpy as np

NEW_BUNDLES = [
    "bundles/kokinn_v30_out/extracted",
    "bundles/qinghchen_7144_out/extracted",
    "bundles/franksunp_7141_mark_b/extracted",
    "bundles/franksunp_7147",  # if exists
]

# Also include existing bundles for completeness
EXISTING_BUNDLES = [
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
ALL_BUNDLES = NEW_BUNDLES + EXISTING_BUNDLES

TASK_EXAMPLES = {}
def load_examples(task_num):
    if task_num in TASK_EXAMPLES: return TASK_EXAMPLES[task_num]
    p = f"input/task{task_num:03d}.json"
    d = json.load(open(p))
    exs = []
    for split in ['train', 'test', 'arc-gen']:
        for ex in d.get(split, []):
            inp = ex['input']
            exp = ex['output']
            if max(len(inp), len(inp[0])) > 30 or max(len(exp), len(exp[0])) > 30:
                continue
            xi = np.zeros((1,10,30,30), np.float32)
            for r, row in enumerate(inp):
                for c, v in enumerate(row):
                    if 0 <= v < 10: xi[0, v, r, c] = 1.0
            xo = np.zeros((1,10,30,30), np.float32)
            for r, row in enumerate(exp):
                for c, v in enumerate(row):
                    if 0 <= v < 10: xo[0, v, r, c] = 1.0
            exs.append((xi, xo))
    TASK_EXAMPLES[task_num] = exs
    return exs

def find_onnx_for_task(task_num):
    pattern = f"task{task_num:03d}.onnx"
    results = []
    for bundle in ALL_BUNDLES:
        if not os.path.exists(bundle): continue
        for root, _, files in os.walk(bundle):
            if pattern in files:
                results.append(os.path.join(root, pattern))
    return results

def verify_and_score(args):
    task_num, path = args
    from local_scorer import score_onnx
    examples = load_examples(task_num)
    try:
        sess = ort.InferenceSession(path)
        for xi, xo in examples[:5]:
            out = sess.run(['output'], {'input': xi})[0]
            out_bin = (out > 0.0).astype(np.float32)
            if not np.array_equal(out_bin, xo):
                return (task_num, path, "FAIL_QUICK", None, None)
        for xi, xo in examples:
            out = sess.run(['output'], {'input': xi})[0]
            out_bin = (out > 0.0).astype(np.float32)
            if not np.array_equal(out_bin, xo):
                return (task_num, path, "FAIL_FULL", None, None)
    except Exception as e:
        return (task_num, path, f"ERR:{type(e).__name__}", None, None)
    r = score_onnx(path, examples[0][0])
    return (task_num, path, r.get("status"), r.get("cost"), r.get("points"))

def main():
    import csv
    current = {}
    for r in csv.DictReader(open("audit_cost.csv")):
        current[int(r["task"])] = int(r["cost"])

    # Check ALL tasks
    all_candidates = []
    for task_num in range(1, 401):
        paths = find_onnx_for_task(task_num)
        all_candidates.extend([(task_num, p) for p in paths])

    print(f"Total candidates: {len(all_candidates)}", flush=True)
    print(f"Bundles: {[b for b in ALL_BUNDLES if os.path.exists(b)]}", flush=True)

    with mp.Pool(min(mp.cpu_count(), 64)) as pool:
        results = pool.map(verify_and_score, all_candidates, chunksize=10)

    best_per_task = {}
    for task_num, path, status, cost, points in results:
        if status != "ok" or cost is None:
            continue
        if task_num not in best_per_task or cost < best_per_task[task_num][3]:
            best_per_task[task_num] = (path, status, cost, cost, points)

    improvements = []
    for task_num in range(1, 401):
        cur_cost = current.get(task_num, 0)
        if task_num in best_per_task:
            best_path, _, _, best_cost, best_pts = best_per_task[task_num]
            if best_cost < cur_cost:
                import math
                cur_pts = max(1.0, 25.0 - math.log(max(1.0, cur_cost)))
                gain = best_pts - cur_pts
                improvements.append((task_num, cur_cost, best_cost, gain, best_path))

    improvements.sort(key=lambda x: -x[3])
    print(f"\n{'task':>4} {'cur':>8} {'new':>8} {'gain':>7} {'path'}")
    total = 0
    for t, cur, new, gain, path in improvements[:60]:
        print(f"{t:>4} {cur:>8} {new:>8} {gain:>7.3f} {path}")
        total += gain
    print(f"\nTotal safe gain: {total:.3f} points across {len(improvements)} tasks")

    # Save improvements
    safe = {}
    for t, cur, new, gain, path in improvements:
        safe[t] = {"path": path, "new_cost": new, "cur_cost": cur, "gain": gain}
    with open("safe_improvements_v2.json", "w") as f:
        json.dump(safe, f, indent=2)
    print("Saved safe_improvements_v2.json")

if __name__ == "__main__":
    main()
