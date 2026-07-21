#!/usr/bin/env python3
"""Re-run exact generic rewrites against a new rolling baseline."""

import argparse
import shutil
import tempfile
from pathlib import Path

import onnx

from broadcast_constant_initializers import rewrite as broadcast_constants
from compact_static_pads import compact
from deduplicate_initializers import rewrite as deduplicate
from manual_opset12 import convert as convert_opset
from narrow_int32_domains import rewrite as narrow_int32
from opt_common import fast_cost
from remove_default_inputs import rewrite as remove_defaults


def manual_opset12(source: Path, output: Path) -> int:
    model = onnx.load(source)
    version = next(op.version for op in model.opset_import if op.domain in ("", "ai.onnx"))
    if version <= 12:
        return 0
    candidate = convert_opset(model, 12)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(candidate, output)
    return 1


def remove_unused(source: Path, output: Path) -> int:
    model = onnx.load(source)
    used = {name for node in model.graph.node for name in node.input}
    used.update(item.name for item in model.graph.output)
    retained = [item for item in model.graph.initializer if item.name in used]
    changed = len(model.graph.initializer) - len(retained)
    if not changed:
        return 0
    del model.graph.initializer[:]
    model.graph.initializer.extend(retained)
    onnx.checker.check_model(model, full_check=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output)
    return changed


def narrow_int32_file(source: Path, output: Path) -> int:
    candidate = narrow_int32(onnx.load(source))
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(candidate, output)
    return 1


REWRITES = (
    ("defaults", remove_defaults),
    ("dedup", deduplicate),
    ("broadcast", broadcast_constants),
    ("unused", remove_unused),
    ("pads", compact),
    ("opset12", manual_opset12),
    ("int16", narrow_int32_file),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    saved = []
    with tempfile.TemporaryDirectory(prefix="generic_rewrite_") as temporary:
        scratch = Path(temporary)
        for source in sorted(args.source.glob("task*.onnx")):
            baseline_cost = fast_cost(source.read_bytes())
            candidates = []
            for label, rewrite in REWRITES:
                target = scratch / f"{source.stem}_{label}.onnx"
                try:
                    if rewrite(source, target) and target.is_file():
                        candidates.append((label, target))
                except Exception:
                    continue
            chain_source = source
            labels = []
            for label, rewrite in REWRITES:
                target = scratch / f"{source.stem}_chain_{label}.onnx"
                try:
                    if rewrite(chain_source, target) and target.is_file():
                        chain_source = target
                        labels.append(label)
                except Exception:
                    continue
            if labels:
                candidates.append(("+".join(labels), chain_source))
            winning = []
            for label, target in candidates:
                cost = fast_cost(target.read_bytes())
                if cost < baseline_cost:
                    winning.append((cost, label, target))
            if not winning:
                continue
            cost, label, target = min(winning)
            output = args.output / source.name
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, output)
            saved.append((source.stem, baseline_cost, cost, label))
    print(f"saved={len(saved)}")
    for row in sorted(saved, key=lambda item: item[2] - item[1]):
        print(*row)


if __name__ == "__main__":
    main()
