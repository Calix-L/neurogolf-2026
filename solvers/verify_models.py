"""Verify two ONNX models produce identical outputs on task data."""
import sys, os, json, argparse
import numpy as np
import onnx
import onnxruntime as ort
sys.path.insert(0, os.path.dirname(__file__))


NEUROGOLF_DIR = '/home/share/user/lzx/kaggle/neurogolf-2026/input'


def convert_to_numpy(example):
    benchmark = {}
    shape = (1, 10, 30, 30)
    for mode in ['input', 'output']:
        benchmark[mode] = np.zeros(shape, dtype=np.float32)
        grid = example[mode]
        if max(len(grid), len(grid[0])) > 30:
            return None
        for r, row in enumerate(grid):
            for c, color in enumerate(row):
                if 0 <= color < 10:
                    benchmark[mode][0][color][r][c] = 1.0
    return benchmark


def load_examples(task_num):
    with open(f'{NEUROGOLF_DIR}/task{task_num:03d}.json') as f:
        return json.load(f)


def make_session(path):
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(path, sess_options=opts,
                                providers=['CPUExecutionProvider'])


def run_one(session, inp):
    out = session.run(['output'], {'input': inp})[0]
    return (out > 0.0).astype(np.float32)


def verify(task_num, ref_path, new_path, max_examples=None):
    examples = load_examples(task_num)
    ref_sess = make_session(ref_path)
    new_sess = make_session(new_path)
    n_checked = 0
    n_mismatch = 0
    for split in ['train', 'test', 'arc-gen']:
        for ex in examples.get(split, []):
            b = convert_to_numpy(ex)
            if b is None:
                continue
            r1 = run_one(ref_sess, b['input'])
            r2 = run_one(new_sess, b['input'])
            n_checked += 1
            if not np.array_equal(r1, r2):
                n_mismatch += 1
                if n_mismatch <= 3:
                    diff = np.argwhere(r1 != r2)
                    print(f'  mismatch in {split}: {len(diff)} cells differ')
            if max_examples and n_checked >= max_examples:
                break
        if max_examples and n_checked >= max_examples:
            break
    return n_checked, n_mismatch


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', type=int, required=True)
    ap.add_argument('--ref', required=True)
    ap.add_argument('--new', required=True)
    ap.add_argument('--max', type=int, default=None)
    args = ap.parse_args()
    n, mm = verify(args.task, args.ref, args.new, args.max)
    print(f'task{args.task:03d}: checked={n} mismatches={mm} -> {"PASS" if mm==0 else "FAIL"}')
