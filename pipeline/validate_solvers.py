"""Validate all solvers/*.onnx against ALL examples. Find ones that pass all AND are cheaper than franksunp 7150 baseline."""
import os, sys, json, glob, multiprocessing as mp
sys.path.insert(0, '.')
import onnxruntime as ort
import numpy as np

BASELINE_DIR = 'bundles/franksunp_7150/extracted'

def load_examples(task_num):
    p = f'input/task{task_num:03d}.json'
    d = json.load(open(p))
    exs = []
    for split in ['train', 'test', 'arc-gen']:
        for ex in d.get(split, []):
            inp, exp = ex['input'], ex['output']
            if max(len(inp), len(inp[0])) > 30 or max(len(exp), len(exp[0])) > 30: continue
            xi = np.zeros((1,10,30,30), np.float32)
            for r, row in enumerate(inp):
                for c, v in enumerate(row):
                    if 0 <= v < 10: xi[0, v, r, c] = 1.0
            xo = np.zeros((1,10,30,30), np.float32)
            for r, row in enumerate(exp):
                for c, v in enumerate(row):
                    if 0 <= v < 10: xo[0, v, r, c] = 1.0
            exs.append((xi, xo))
    return exs

def check_solver(args):
    path = args
    # Extract task number
    name = os.path.basename(path)
    digits = ''.join(ch for ch in name if ch.isdigit())
    if len(digits) < 3: return None
    task_num = int(digits[:3])
    examples = load_examples(task_num)
    try:
        sess = ort.InferenceSession(path)
        n_pass, n_fail = 0, 0
        for xi, xo in examples:
            out = sess.run(['output'], {'input': xi})[0]
            out_bin = (out > 0.0).astype(np.float32)
            if np.array_equal(out_bin, xo): n_pass += 1
            else: n_fail += 1
        if n_fail == 0 and n_pass > 0:
            return (task_num, path, n_pass, "ALL_PASS")
        elif n_fail > 0:
            return (task_num, path, n_pass, f"FAIL_{n_fail}")
    except Exception as e:
        return (task_num, path, 0, f"ERR:{type(e).__name__}")
    return None

def main():
    solvers = sorted(glob.glob('solvers/task*.onnx'))
    print(f"Checking {len(solvers)} solvers...", flush=True)
    with mp.Pool(min(mp.cpu_count(), 32)) as pool:
        results = pool.map(check_solver, solvers, chunksize=5)
    # Filter to passing solvers
    passing = [r for r in results if r and r[3] == "ALL_PASS"]
    print(f"\n=== {len(passing)} solvers pass ALL examples ===")
    for task_num, path, n, status in sorted(passing):
        print(f"  task{task_num:03d}: {path} ({n} examples)")

if __name__ == "__main__":
    main()
