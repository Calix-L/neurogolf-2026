"""Exact task364 tail fusion: compare propagated labels directly."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

from solvers.opt_common import fast_cost

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v90" / "task364.onnx"
OUTPUT = Path(__file__).resolve().parent / "task364_fused_tail.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    add_i = next(i for i, node in enumerate(nodes) if node.output == ["v1"])
    nodes.pop(add_i)
    pad = next(node for node in nodes if node.op_type == "Pad")
    pad.input[0] = "SE5"
    pad.input[2] = "outside"
    model.graph.initializer.append(
        numpy_helper.from_array(np.array(255, np.uint8), "outside")
    )
    keys = next(item for item in model.graph.initializer if item.name == "K")
    values = numpy_helper.to_array(keys).copy()
    values[[0, 1, 2, 6], 0, 0] = [0, 4, 16, 8]
    keys.CopyFrom(numpy_helper.from_array(values, "K"))
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(f"{fast_cost(SOURCE.read_bytes())} -> {fast_cost(OUTPUT.read_bytes())}")


if __name__ == "__main__":
    main()
