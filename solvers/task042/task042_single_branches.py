#!/usr/bin/env python3
"""Build task042 candidates retaining one detector branch at a time."""

from copy import deepcopy
from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v297_safe174" / "task042.onnx"


def main() -> None:
    HERE.mkdir(exist_ok=True)
    source = onnx.load(SOURCE)
    choices = [
        ("m1_score",), ("m2_score",), ("m3_score",),
        ("m1_score", "m2_score"),
        ("m1_score", "m3_score"),
        ("m2_score", "m3_score"),
    ]
    for selected in choices:
        model = deepcopy(source)
        max_node = next(n for n in model.graph.node if n.output and n.output[0] == "cyan_score")
        max_node.input[:] = list(selected)
        if len(selected) == 1:
            replacement = selected[0]
            for node in model.graph.node:
                node.input[:] = [replacement if x == "cyan_score" else x for x in node.input]
            model.graph.node.remove(max_node)
        used = {"output"}
        kept = []
        for node in reversed(model.graph.node):
            if any(out in used for out in node.output):
                kept.append(node)
                used.update(x for x in node.input if x)
        kept.reverse()
        del model.graph.node[:]
        model.graph.node.extend(kept)
        inits = [x for x in model.graph.initializer if x.name in used]
        del model.graph.initializer[:]
        model.graph.initializer.extend(inits)
        del model.graph.value_info[:]
        model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
        onnx.checker.check_model(model, full_check=True)
        suffix = "_".join(x.removesuffix("_score") for x in selected)
        target = HERE / f"task042_{suffix}.onnx"
        onnx.save(model, target)
        print(target)


if __name__ == "__main__":
    main()
