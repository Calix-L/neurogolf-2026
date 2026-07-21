#!/usr/bin/env python3
"""Replace task338's exact 0..3 float Conv count with UINT8 QLinearConv."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v89" / "task338.onnx"
OUTPUT = ROOT / "solvers_agent_task338_qconv" / "task338.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    conv = model.graph.node[0]
    assert conv.op_type == "Conv" and conv.output == ["ve_sum"]
    weight = next(item for item in model.graph.initializer if item.name == "conv_w")
    weight_u8 = numpy_helper.to_array(weight).astype(np.uint8)
    weight.CopyFrom(numpy_helper.from_array(weight_u8, "conv_w"))

    qconv = helper.make_node(
        "QLinearConv",
        ["input", "q_x_scale", "q_x_zero", "conv_w", "q_w_scale", "q_w_zero",
         "q_y_scale", "q_y_zero"],
        ["ve_sum"],
        kernel_shape=[3, 1],
        pads=[0, 0, -5, -6],
    )
    model.graph.node[0].CopyFrom(qconv)
    model.graph.initializer.extend([
        numpy_helper.from_array(np.asarray(1.0, np.float32), "q_x_scale"),
        numpy_helper.from_array(np.asarray(0, np.uint8), "q_x_zero"),
        numpy_helper.from_array(np.asarray(1.0, np.float32), "q_w_scale"),
        numpy_helper.from_array(np.asarray(0, np.uint8), "q_w_zero"),
        numpy_helper.from_array(np.asarray(1.0, np.float32), "q_y_scale"),
        numpy_helper.from_array(np.asarray(0, np.uint8), "q_y_zero"),
    ])
    three = next(item for item in model.graph.initializer if item.name == "three_f32")
    three.CopyFrom(numpy_helper.from_array(np.asarray(3, np.uint8), "three_f32"))

    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
