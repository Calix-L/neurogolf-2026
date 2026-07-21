"""Render task023's three compact color planes directly into the 30x30 output.

The rolling graph materializes ten 9x11 channels (seven of them constant zero)
and then pads that 990-byte tensor.  A 1x1 QLinearConv can both route the three
live planes to colors 0/2/8 and spatially pad its graph output, whose memory is
excluded by the official scorer.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v252_exact_rolling" / "task023.onnx"
OUTPUT = Path(__file__).resolve().parent / "task023_direct_qconv.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    assert nodes[-2].op_type == "Concat" and nodes[-1].op_type == "Pad"

    compact = helper.make_node(
        "Concat",
        ["safe_name_17", "safe_name_133", "safe_name_132"],
        ["direct_color3"],
        axis=1,
    )
    route = np.zeros((10, 3, 1, 1), np.uint8)
    route[0, 0, 0, 0] = 1
    route[2, 1, 0, 0] = 1
    route[8, 2, 0, 0] = 1
    render = helper.make_node(
        "QLinearConv",
        [
            "direct_color3",
            "safe_name_0",
            "safe_name_1",
            "direct_route_w",
            "safe_name_0",
            "safe_name_1",
            "safe_name_0",
            "safe_name_1",
        ],
        ["output"],
        kernel_shape=[1, 1],
        pads=[0, 0, 21, 19],
    )
    nodes[-2:] = [compact, render]
    model.graph.initializer.append(numpy_helper.from_array(route, "direct_route_w"))

    used = {name for node in nodes for name in node.input}
    initializers = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
