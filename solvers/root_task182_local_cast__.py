"""Shrink task182's FLOAT-to-UINT8 cast from 20x20 to the selected 5x5 window."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v208_pool" / "task182.onnx"
OUTPUT = ROOT / "solvers_root_task182_local_cast" / "task182.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)

    window = next(node for node in nodes if "win" in node.output)
    assert window.op_type == "Slice" and window.input[0] == "cid"
    window.input[0] = "cidf32"
    window.output[0] = "win_f32"

    window_index = nodes.index(window)
    nodes.insert(
        window_index + 1,
        helper.make_node("Cast", ["win_f32"], ["win"], to=TensorProto.UINT8),
    )

    color_one = next(node for node in nodes if "c1_b" in node.output)
    assert color_one.op_type == "Equal" and list(color_one.input) == ["cid", "one_u8"]
    # cidf32 is an exact integer-valued 1x1 Conv of one-hot input.  xsc is the
    # model's existing scalar FLOAT 1.0 initializer.
    color_one.input[:] = ["cidf32", "xsc"]

    full_cast = next(node for node in nodes if "cid" in node.output)
    assert full_cast.op_type == "Cast" and full_cast.input[0] == "cidf32"
    nodes.remove(full_cast)

    model.graph.ClearField("node")
    model.graph.node.extend(nodes)
    kept_value_info = [item for item in model.graph.value_info if item.name != "cid"]
    model.graph.ClearField("value_info")
    model.graph.value_info.extend(kept_value_info)
    model.graph.value_info.extend(
        [helper.make_tensor_value_info("win_f32", TensorProto.FLOAT, [1, 1, 5, 5])]
    )
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
