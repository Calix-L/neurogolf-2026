#!/usr/bin/env python3
"""Prune task076's padded-visible branch: the legal source has exactly 6 visible cells."""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v307_safe009" / "task076.onnx"
OUTPUT = Path(__file__).with_name("task076_topk_visible_exact.onnx")


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = []
    for node in model.graph.node:
        out = node.output[0] if node.output else ""
        if out in {"source_visible_active", "cand_inactive", "cand_cell_ok"}:
            continue
        replacement = onnx.NodeProto()
        replacement.CopyFrom(node)
        if out == "cand_cell_ok_u8":
            replacement.input[0] = "cand_good"
        nodes.append(replacement)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    used = {name for node in nodes for name in node.input if name}
    kept = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
