"""Try a sanitizer-name-aligned sparse all-zero base for task074."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "tmp_v172_shrink_conv_borders" / "task074.onnx"
OUT = HERE / "task074_sparse_base_aligned.onnx"


def main() -> None:
    model = onnx.load(SRC)
    dense = {item.name: item for item in model.graph.initializer}

    # sanitize_model assigns safe_name_0..2 to these three dense initializers,
    # safe_name_3..4 to Conv/Cast outputs, then encounters ScatterND's data.
    # Naming the sparse initializer safe_name_5 keeps it aligned even though
    # the scorer currently does not rename sparse initializers themselves.
    del model.graph.initializer[:]
    model.graph.initializer.extend([dense["color_w"], dense["orbit_indices"], dense["chan"]])
    model.graph.node[2].input[0] = "safe_name_5"

    values = helper.make_tensor("safe_name_5", TensorProto.UINT8, [1], [0])
    indices = helper.make_tensor("", TensorProto.INT64, [1], [0])
    sparse = helper.make_sparse_tensor(values, indices, [136])
    model.graph.sparse_initializer.append(sparse)
    del model.graph.value_info[:]
    model.graph.value_info.append(
        helper.make_tensor_value_info("orbit_colors", TensorProto.UINT8, [136])
    )

    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
