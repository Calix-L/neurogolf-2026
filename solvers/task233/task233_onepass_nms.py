#!/usr/bin/env python3
"""Remove task233's second dense NMS pass for a high-ROI exactness probe."""

from copy import deepcopy
from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v250_exact_rolling" / "task233.onnx"
OUTPUT = Path(__file__).with_name("task233_onepass_nms.onnx")


def main() -> None:
    model = onnx.load(SOURCE)
    removed = {
        "nearby_peak_rank", "suppressed_by_peak", "remaining_rank",
        "local_max_rank2", "is_peak2", "peak_rank2", "selected_rank",
    }
    nodes = []
    for old in model.graph.node:
        if any(name in removed for name in old.output):
            continue
        node = deepcopy(old)
        node.input[:] = ["peak_rank" if name == "selected_rank" else name
                         for name in node.input]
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
