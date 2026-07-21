"""Select the better-observed of the first two columns before period checks."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


HERE = Path(__file__).resolve().parent
SRC = HERE / "task110_compact_safe.onnx"
OUT = HERE / "task110_adaptive_strip_probe.onnx"


def main():
    model = onnx.load(SRC)
    nodes = []
    for node in model.graph.node:
        if node.output and node.output[0] == "strip":
            node.output[0] = "strip_pair"
            nodes.extend(
                [
                    node,
                    helper.make_node("Min", ["strip_pair", "one_u8"], ["strip_presence"]),
                    helper.make_node(
                        "ConvInteger", ["strip_presence", "count_kernel"], ["column_counts"]
                    ),
                    helper.make_node(
                        "ArgMax", ["column_counts"], ["best_column_111"], axis=3, keepdims=0
                    ),
                    helper.make_node(
                        "Squeeze", ["best_column_111", "axes012"], ["best_column"]
                    ),
                    helper.make_node(
                        "Gather", ["strip_pair", "best_column"], ["strip_3d"], axis=3
                    ),
                    helper.make_node("Unsqueeze", ["strip_3d", "axis3"], ["strip"]),
                ]
            )
        else:
            nodes.append(node)

    model.graph.initializer.extend(
        [
            numpy_helper.from_array(np.array(1, dtype=np.uint8), "one_u8"),
            numpy_helper.from_array(np.ones((1, 1, 30, 1), dtype=np.uint8), "count_kernel"),
            numpy_helper.from_array(np.array([0, 1, 2], dtype=np.int64), "axes012"),
            numpy_helper.from_array(np.array([3], dtype=np.int64), "axis3"),
        ]
    )
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
