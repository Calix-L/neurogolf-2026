"""Build a verified blend: per-task cheapest, but only pick a source if it
verifies on the public task JSON. Fall back to next-cheapest if it fails.
"""
import json
import math
import os
import re
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from score import (load_bundle, fast_cost, score_task, NEUROGOLF_DIR)


SOURCES = [
    ("seddiktrk", "bundles/seddiktrk_neurogolf-2026-graph-surgeon/submission.zip"),
    ("biohackA", "bundles/biohack44_neurogolf-super-blend-best-public-score/_src_A/submission"),
    ("biohackB", "bundles/biohack44_neurogolf-super-blend-best-public-score/_src_B"),
    ("afr1ste_6335", "datasets/afr1ste_neurogolf-6335-19-controlled-public-artifact"),
    ("afr1ste_6323", "datasets/afr1ste_neurogolf-6323-15-controlled-public-artifact"),
    ("afr1ste_5544", "datasets/afr1ste_neurogolf-5544-22-open-submission-artifact"),
    ("octaviograu_v205", "datasets/octaviograu_neurogolf-manual-rewrites-v205"),
    ("massimiliano_6425", "datasets/massimilianoghiotto_neurogolf-6425"),
    ("biohack_6113", "datasets/biohack44_neurogolf-6113-bundle"),
    ("jsrdcht_6029", "datasets/jsrdcht_neurogolf-6029-submission-bundle"),
    ("konbu17_v117", "datasets/konbu17_neurogolf-2026-blended-401-v117"),
    ("tonylica", "datasets/tonylica_google-neurogolf-2026-public"),
]


def main():
    out_path = Path(__file__).parent / "submissions" / "sub_v2_verified.zip"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load all sources that exist
    bundles = []
    for name, path in SOURCES:
        if not Path(path).exists():
            print(f"  [skip] {name}: {path} not found")
            continue
        b = load_bundle(path)
        if not b:
            print(f"  [skip] {name}: empty")
            continue
        print(f"  {name}: {len(b)} tasks from {path}")
        bundles.append((name, b))

    wins = {n: 0 for n, _ in bundles}
    final = {}
    total_estimate = 0.0

    for tid in range(1, 401):
        key = f"task{tid:03d}"
        candidates = []
        for name, pool in bundles:
            if key in pool:
                c = fast_cost(pool[key])
                if c > 0:
                    candidates.append((c, name, pool[key]))
        if not candidates:
            print(f"  WARN: {key} no candidates")
            continue
        candidates.sort()

        # Pick cheapest that verifies
        chosen = None
        for c, name, raw in candidates:
            r = score_task(tid, raw, verify_on_data=True)
            if r is not None:
                pts, mem, par = r
                chosen = (name, raw, pts)
                break

        if chosen is None:
            # Fall back to cheapest (will likely fail on LB but at least fills slot)
            c, name, raw = candidates[0]
            chosen = (name, raw, max(1.0, 25.0 - math.log(max(1.0, c))))
            print(f"  WARN: {key} no source verifies; using {name} (cost~{c}, est pts~{chosen[2]:.2f})")

        name, raw, pts = chosen
        final[key] = raw
        wins[name] += 1
        total_estimate += pts

    print(f"\nSource wins: {wins}")
    print(f"Total tasks: {len(final)}")
    print(f"Estimated total: {total_estimate:.2f}")

    with zipfile.ZipFile(out_path, 'w', zipfile.ZIP_DEFLATED) as z:
        for tid in range(1, 401):
            key = f"task{tid:03d}"
            if key in final:
                z.writestr(f"task{tid:03d}.onnx", final[key])
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.0f} KB)")


if __name__ == '__main__':
    main()
