"""Faster local verified blend:
- For tasks where biohackA wins (or any trusted upstream): just use it
- For tasks where a non-biohackA source wins: verify; if fails, fall back to biohackA
"""
import json
import math
import os
import re
import sys
import time
import zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).parent))
from score import (load_bundle, fast_cost, score_task, NEUROGOLF_DIR)


SOURCES = [
    ("seddiktrk", "bundles/seddiktrk_neurogolf-2026-graph-surgeon/submission.zip"),
    ("biohackA", "bundles/biohack44_neurogolf-super-blend-best-public-score/_src_A/submission"),
    ("biohackB", "bundles/biohack44_neurogolf-super-blend-best-public-score/_src_B"),
    ("kokinn_audit", "bundles/kokinnwakashuu_audit/submission.zip"),
    ("kokinn_v8", "bundles/kokinnwakashuu_version-8-update-neurogolf-7116-66-self-compact/submission.zip"),
    ("kokinn_task149", "bundles/kokinnwakashuu_neurogolf-6503-44-task149-cost136/submission.zip"),
    ("kokinn_task286", "bundles/kokinnwakashuu_neurogolf-6425-11-self-task286-reach38/submission.zip"),
    ("seddiktrk_prec", "bundles/seddiktrk_surgical-onnx-precision-parameter-reduction/submission.zip"),
    ("afr1ste_6335", "datasets/afr1ste_neurogolf-6335-19-controlled-public-artifact"),
    ("afr1ste_6323", "datasets/afr1ste_neurogolf-6323-15-controlled-public-artifact"),
    ("afr1ste_5544", "datasets/afr1ste_neurogolf-5544-22-open-submission-artifact"),
    ("octaviograu_v205", "datasets/octaviograu_neurogolf-manual-rewrites-v205/submission"),
    ("massimiliano_6425", "datasets/massimilianoghiotto_neurogolf-6425/submission"),
    ("biohack_6113", "datasets/biohack44_neurogolf-6113-bundle"),
    ("jsrdcht_6029", "datasets/jsrdcht_neurogolf-6029-submission-bundle"),
    ("konbu17_v117", "datasets/konbu17_neurogolf-2026-blended-401-v117"),
    ("tonylica", "datasets/tonylica_google-neurogolf-2026-public"),
]


def verify_one(task_id, raw_bytes):
    """Verify a single ONNX against task_id's examples. Returns (n_fail, cost) or (fail, None)."""
    examples = json.loads((NEUROGOLF_DIR / f"task{task_id:03d}.json").read_text())
    all_ex = examples["train"] + examples["test"] + examples.get("arc-gen", [])
    # Use the score_task function which already does sanitize + verify + score
    r = score_task(task_id, raw_bytes, verify_on_data=True)
    if r is None:
        return 10**9, None
    pts, mem, par = r
    return 0, mem + par


def main():
    out_path = Path(__file__).parent / "submissions" / "sub_v5_verified.zip"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bundles = []
    for name, path in SOURCES:
        if not Path(path).exists():
            print(f"  [skip] {name}")
            continue
        b = load_bundle(path)
        if not b:
            continue
        print(f"  {name}: {len(b)} tasks from {path}")
        bundles.append((name, b))

    # Pre-compute fast_cost for every (source, task) pair
    print("Computing fast_cost for all sources...")
    cost_table = {}  # (task_id, source_name) -> cost
    for name, b in bundles:
        for tid_str, raw in b.items():
            tid = int(tid_str.replace("task", ""))
            if tid == 0:
                continue
            c = fast_cost(raw)
            if c == 0:
                # Could be valid (Transpose-only) or error. Verify to disambiguate.
                r = score_task(tid, raw, verify_on_data=False)
                if r is not None:
                    pts, mem, par = r
                    c = mem + par
                else:
                    continue
            if c >= 0:
                cost_table[(tid, name)] = (c, raw)

    # For each task, get candidates sorted by cost
    final = {}
    wins = {n: 0 for n, _ in bundles}
    fallback_count = 0
    total_pts = 0.0
    needs_verify = []

    for tid in range(1, 401):
        candidates = []
        for name, b in bundles:
            key = (tid, name)
            if key in cost_table:
                c, raw = cost_table[key]
                candidates.append((c, name, raw))
        if not candidates:
            print(f"  WARN task{tid:03d}: no candidates")
            continue
        candidates.sort()
        # If cheapest is biohackA (or seddiktrk which is same upstream), trust it
        cheapest_cost, cheapest_name, cheapest_raw = candidates[0]
        if cheapest_name in ("biohackA", "seddiktrk", "kokinn_v8", "kokinn_audit",
                              "kokinn_task149", "kokinn_task286", "seddiktrk_prec"):
            # Trusted upstream (public LB > 6000), use directly
            final[tid] = (cheapest_name, cheapest_raw, cheapest_cost)
            wins[cheapest_name] += 1
            total_pts += max(1.0, 25.0 - math.log(max(1.0, cheapest_cost)))
        else:
            # Non-trusted source won — need to verify
            needs_verify.append((tid, candidates))

    print(f"\n{len(needs_verify)} tasks need verification (non-trusted source won)")
    print(f"Trusted auto-picked: {len(final)} tasks, est total so far: {total_pts:.2f}")

    # Verify non-trusted winners in parallel
    if needs_verify:
        print(f"Verifying {len(needs_verify)} tasks in parallel...")
        with ProcessPoolExecutor(max_workers=8) as ex:
            futures = {}
            for tid, candidates in needs_verify:
                cheapest_cost, cheapest_name, cheapest_raw = candidates[0]
                # Also prepare fallback (next biohackA or trusted)
                fallback = None
                for c, n, r in candidates:
                    if n in ("biohackA", "seddiktrk"):
                        fallback = (n, r, c)
                        break
                futures[ex.submit(verify_one, tid, cheapest_raw)] = (tid, candidates, fallback)

            for fut in as_completed(futures):
                tid, candidates, fallback = futures[fut]
                n_fail, cost = fut.result()
                cheapest_cost, cheapest_name, cheapest_raw = candidates[0]
                if n_fail == 0 and cost is not None:
                    final[tid] = (cheapest_name, cheapest_raw, cost)
                    wins[cheapest_name] += 1
                    total_pts += max(1.0, 25.0 - math.log(max(1.0, cost)))
                elif fallback is not None:
                    fn, fr, fc = fallback
                    final[tid] = (fn, fr, fc)
                    wins[fn] += 1
                    total_pts += max(1.0, 25.0 - math.log(max(1.0, fc)))
                    fallback_count += 1
                    print(f"  task{tid:03d}: {cheapest_name} failed verify, fallback to {fn}")
                else:
                    # No fallback — use cheapest anyway (will likely fail on LB)
                    final[tid] = (cheapest_name, cheapest_raw, cheapest_cost)
                    wins[cheapest_name] += 1
                    total_pts += max(1.0, 25.0 - math.log(max(1.0, cheapest_cost)))
                    print(f"  task{tid:03d}: {cheapest_name} failed verify, no fallback")

    print(f"\nDone. Fallback count: {fallback_count}")
    print(f"Source wins: {wins}")
    print(f"Total estimate: {total_pts:.2f}")

    with zipfile.ZipFile(out_path, 'w', zipfile.ZIP_DEFLATED) as z:
        for tid in range(1, 401):
            if tid in final:
                name, raw, cost = final[tid]
                z.writestr(f"task{tid:03d}.onnx", raw)
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.0f} KB)")


if __name__ == '__main__':
    main()
