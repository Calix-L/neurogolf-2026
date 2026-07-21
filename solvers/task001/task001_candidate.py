#!/usr/bin/env python3
"""Exact task001 direct-write model.

GatherElements with a compact [1,1,3,3] zero index tensor selects the
background channel while its output coordinates crop the live 3x3 region.
The complement is the foreground occupancy mask.  ConvTranspose then uses
the original graph input directly as its dynamic [1,10,30,30] kernel and the
occupancy mask as its 3x3 data tensor.  Since argmax breaks all-zero ties in
favour of channel zero, only foreground/foreground products need to be
written explicitly.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent


def build() -> onnx.ModelProto:
    indices = numpy_helper.from_array(
        np.zeros((1, 1, 3, 3), dtype=np.int64), name="indices"
    )
    one = numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name="one")

    nodes = [
        helper.make_node(
            "GatherElements",
            ["input", "indices"],
            ["background"],
            name="background",
            axis=1,
        ),
        helper.make_node(
            "Sub", ["one", "background"], ["occupancy"], name="occupancy"
        ),
        helper.make_node(
            "ConvTranspose",
            ["occupancy", "input"],
            ["output"],
            name="output",
            strides=[3, 3],
            pads=[0, 0, 6, 6],
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "task001_gatherelements_convtranspose",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
        [indices, one],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10
    )
    onnx.checker.check_model(model, full_check=True)
    return onnx.shape_inference.infer_shapes(model, strict_mode=True)


if __name__ == "__main__":
    HERE.mkdir(parents=True, exist_ok=True)
    target = HERE / "task001_gather_convtranspose.onnx"
    onnx.save(build(), target)
    print(target)
