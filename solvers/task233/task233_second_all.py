#!/usr/bin/env python3
"""Use every residual task233 hit in the second pass (exactness probe)."""

from copy import deepcopy
from pathlib import Path
import onnx

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v250_exact_rolling" / "task233.onnx"
OUTPUT = Path(__file__).with_name("task233_second_all.onnx")


def main() -> None:
    model = onnx.load(SOURCE)
    removed = {"local_max_rank2", "is_peak2", "peak_rank2"}
    nodes = []
    for old in model.graph.node:
        if any(x in removed for x in old.output):
            continue
        node = deepcopy(old)
        node.input[:] = ["remaining_rank" if x == "peak_rank2" else x
                         for x in node.input]
        nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
