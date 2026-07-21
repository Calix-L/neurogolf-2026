#!/usr/bin/env python3
"""Exact generator-generic compaction of the task054 flag renderer."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v141_generic/task054.onnx"
OUT = Path(__file__).resolve().parent / "task054_generic_compact.onnx"


def build():
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)

    # safe_name_93 is a full-grid reference-star mask.  The generator rejects
    # every box within the selected 7x7 reference region, so metadata probes
    # may use the already-existing rare-pixel mask (safe_name_59), while output
    # cleanup may erase the whole selected region (safe_name_91).
    compact_ref = []
    for node in nodes:
        if "safe_name_93" in node.output:
            continue
        if "safe_name_93" not in node.input:
            compact_ref.append(node)
            continue
        if "safe_name_320" in node.output:
            node.input[:] = ["safe_name_91" if x == "safe_name_93" else x for x in node.input]
            compact_ref.append(node)
            continue
        # The old mask was bool while safe_name_59 is uint8.  Cast only the
        # tiny gathered row/column/scalar, never another 30x30 tensor.
        node.input[:] = ["safe_name_59" if x == "safe_name_93" else x for x in node.input]
        original = node.output[0]
        node.output[0] = original + "_u8"
        compact_ref.extend([
            node,
            helper.make_node("Greater", [original + "_u8", "safe_name_2"], [original]),
        ])
    nodes = compact_ref

    replaced = nodes

    del model.graph.node[:]
    model.graph.node.extend(replaced)
    used = {name for node in replaced for name in node.input}
    kept = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(build(), OUT)
    print(OUT)


if __name__ == "__main__":
    main()
