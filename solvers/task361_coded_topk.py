#!/usr/bin/env python3
"""Use one coded color plane for task361 locator, TopK and palette lookup."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v282_exact_rolling" / "task361.onnx"
OUTPUT = HERE / "task361_coded_topk.onnx"

model = onnx.load(SOURCE)
nodes = list(model.graph.node)
by_output = {output: node for node in nodes for output in node.output}

# Encode background (and absent padded input) as 255 and real colors as 1..9.
# The 16 smallest values are therefore exactly the colored cells, and TopK's
# values are already the palette colors that the old GridSample chain fetched.
label = by_output["bg10_f"]
label.op_type = "Conv"
label.input[:] = ["input", "coded_w", "coded_b"]
del label.attribute[:]
label.attribute.extend([
    helper.make_attribute("kernel_shape", [1, 1]),
    helper.make_attribute("pads", [0, 0, -20, -20]),
])

# On coded input, a complete 3x3 foreground square scores at most 41, a
# complete top-left 2x2 square scores at least 132, and a window missing any
# top-left 2x2 cell saturates at 255.  This preserves the locator ordering and
# makes a threshold distinguish the two sprite sizes.
locator = by_output["locator_cost"]
locator.input[6] = "locator_out_scale"
any3 = by_output["any3"]
any3.op_type = "Less"
any3.input[:] = ["locator_min", "locator_threshold"]
del any3.attribute[:]

# Replace the coordinate sampling/color projection tail with the TopK values.
first = next(i for i, node in enumerate(nodes) if node.output == ["grid0"])
last = next(i for i, node in enumerate(nodes) if node.output == ["colors_u8"])
nodes[first:last + 1] = [
    helper.make_node("Cast", ["tk_vals"], ["topk_codes_u8"], to=TensorProto.UINT8),
    helper.make_node("Equal", ["topk_codes_u8", "sent255"], ["topk_is_pad"]),
    helper.make_node("Where", ["topk_is_pad", "zero_u8", "topk_codes_u8"],
                     ["colors_u8"]),
]
del model.graph.node[:]
model.graph.node.extend(nodes)

weights = np.asarray([0] + [color - 255 for color in range(1, 10)],
                     dtype=np.float32).reshape(1, 10, 1, 1)
model.graph.initializer.extend([
    numpy_helper.from_array(weights, "coded_w"),
    numpy_helper.from_array(np.asarray([255.0], dtype=np.float32), "coded_b"),
    numpy_helper.from_array(
        np.asarray([[[[10, 10, 1], [10, 10, 1], [1, 1, 1]]]], dtype=np.uint8),
        "coded_locator_w",
    ),
    numpy_helper.from_array(np.asarray(10.0, dtype=np.float32), "locator_out_scale"),
    numpy_helper.from_array(np.asarray(50, dtype=np.uint8), "locator_threshold"),
])
locator.input[3] = "coded_locator_w"

used = {name for node in model.graph.node for name in node.input if name}
kept = [value for value in model.graph.initializer if value.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
HERE.mkdir(exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
