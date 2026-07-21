#!/usr/bin/env python3
"""Generate compact task100 score=count-k*four candidates."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "external" / "neurogolf7300" / "submission7300+" / "task100.onnx"
OUT = ROOT / "solvers_agent_task100_scalar"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    values = np.unique(np.r_[
        np.linspace(0.1, 3.0, 30),
        np.linspace(3.25, 12.0, 36),
        [1 / 6, 1 / 4, 1 / 3, 1 / 2, 2 / 3, 3 / 2, 2, 3, 4, 6],
    ])
    for k in values:
        model = onnx.load(SOURCE)
        nodes = []
        for node in model.graph.node:
            if node.op_type == "Sub" and list(node.input) == ["count", "four"]:
                nodes.append(helper.make_node("Mul", ["four", "k"], ["weighted_four"]))
                nodes.append(helper.make_node("Sub", ["count", "weighted_four"], ["score"]))
            else:
                nodes.append(node)
        del model.graph.node[:]
        model.graph.node.extend(nodes)
        model.graph.initializer.append(
            numpy_helper.from_array(np.array(float(k), dtype=np.float32), "k")
        )
        del model.graph.value_info[:]
        model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
        onnx.checker.check_model(model, full_check=True)
        name = f"task100_k_{float(k):.8g}".replace(".", "p") + ".onnx"
        onnx.save(model, OUT / name)
    print(len(values), OUT)


if __name__ == "__main__":
    main()
