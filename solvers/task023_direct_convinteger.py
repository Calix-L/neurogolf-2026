"""Further fuse task023's red plane into the final direct color renderer."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v252_exact_rolling" / "task023.onnx"
OUTPUT = Path(__file__).resolve().parent / "task023_direct_convinteger.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    # Drop red = foreground - cyan.  The signed final projection performs this
    # subtraction without materializing the 8x8 red plane.
    assert nodes[45].op_type == "Sub" and nodes[45].output == ["safe_name_131"]
    del nodes[45]
    red_pad = next(node for node in nodes if node.output == ["safe_name_133"])
    red_pad.input[0] = "safe_name_19"

    assert nodes[-2].op_type == "Concat" and nodes[-1].op_type == "Pad"
    nodes[-2] = helper.make_node(
        "Concat",
        ["safe_name_17", "safe_name_133", "safe_name_132"],
        ["direct_bg_fg_cyan"],
        axis=1,
    )
    # Planes are [background, original foreground, cyan].
    route = np.zeros((10, 3, 1, 1), np.int8)
    route[0, 0, 0, 0] = 1
    route[2, 1, 0, 0] = 1
    route[2, 2, 0, 0] = -1
    route[8, 2, 0, 0] = 1
    nodes[-1] = helper.make_node(
        "ConvInteger",
        ["direct_bg_fg_cyan", "direct_signed_route_w"],
        ["output"],
        kernel_shape=[1, 1],
        pads=[0, 0, 21, 19],
    )
    model.graph.initializer.append(
        numpy_helper.from_array(route, "direct_signed_route_w")
    )

    used = {name for node in nodes for name in node.input}
    initializers = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    # The graph output changes from UINT8 to INT32.
    model.graph.output[0].type.tensor_type.elem_type = onnx.TensorProto.INT32
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
