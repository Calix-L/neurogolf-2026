#!/usr/bin/env python3
"""Task192: fuse 2x2 core, background, and validity classification in Conv."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v165_task191_saturated" / "task192.onnx"
OUTPUT = Path(__file__).with_name("task192_conv2_count.onnx")


def build():
    model = onnx.load(SOURCE)
    graph = model.graph
    old = {node.output[0]: node for node in graph.node}

    # Each actual nonblack cell contributes 10 and each actual black cell 11.
    # With bias -40, a complete 2x2 window evaluates to its black-cell count:
    #   0       => all four cells are colored (box core)
    #   1..4    => valid real background
    # Any window containing absent padded cells is <= -7, because at most three
    # actual cells remain.  Thus Equal/Greater classify all three cases exactly.
    weights = np.full((1, 10, 2, 2), 10.0, dtype=np.float32)
    weights[:, 0] = 11.0
    w = next(x for x in graph.initializer if x.name == "w")
    b = next(x for x in graph.initializer if x.name == "b")
    w.CopyFrom(numpy_helper.from_array(weights, "w"))
    b.CopyFrom(numpy_helper.from_array(np.asarray([-40.0], dtype=np.float32), "b"))
    graph.initializer.extend(
        [numpy_helper.from_array(np.asarray(0.0, dtype=np.float32), "zero_f")]
    )

    conv = old["s"]
    del conv.attribute[:]
    conv.attribute.extend(
        [
            helper.make_attribute("kernel_shape", [2, 2]),
            helper.make_attribute("pads", [0, 0, -10, -10]),
            helper.make_attribute("strides", [1, 1]),
        ]
    )

    nodes = [
        conv,
        helper.make_node("Equal", ["s", "zero_f"], ["erodeb"]),
        helper.make_node("Greater", ["s", "zero_f"], ["realb"]),
        helper.make_node("Cast", ["realb"], ["realu"], to=TensorProto.UINT8),
        old["cntm"],
        old["domi"],
        old["domu"],
        old["domcode"],
        old["em"],
        old["idx20"],
        old["idx30"],
        old["output"],
    ]
    del graph.node[:]
    graph.node.extend(nodes)

    used = {name for node in graph.node for name in node.input if name}
    kept = [item for item in graph.initializer if item.name in used]
    del graph.initializer[:]
    graph.initializer.extend(kept)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    onnx.save(build(), OUTPUT)
    print(OUTPUT)
