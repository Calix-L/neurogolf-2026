"""Compact task014 non-background minimum and dynamic one-hot construction."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "tmp_v175_fastbatch" / "task014.onnx"
OUTPUT = HERE / "task014_nonbg_onehot.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    old = list(model.graph.node)

    # Retain the Equal-based one-hot construction: ORT 1.24 has no BOOL
    # OneHot kernel, while this path is fully supported.
    nodes = [deepcopy(node) for node in old[:6]]
    nodes.extend(deepcopy(node) for node in old[6:17])

    # Every color/row/column index is in 0..29. Keep the five scalar indices,
    # their +1 endpoints, and the pad arithmetic in INT8; Slice inputs are
    # still converted to INT32 and Pad's vector is converted to INT64 once.
    for node in old[17:22]:
        narrowed = deepcopy(node)
        del narrowed.attribute[:]
        narrowed.attribute.extend([helper.make_attribute("to", onnx.TensorProto.INT8)])
        nodes.append(narrowed)
    nodes.extend(deepcopy(node) for node in old[22:32])
    nodes.extend(
        [
            helper.make_node("Sub", ["const29_i8", "max_row_i32"], ["t1"]),
            helper.make_node("Add", ["t1", "min_row_i32"], ["pad_end_h"]),
            helper.make_node("Sub", ["const29_i8", "max_col_i32"], ["t2"]),
            helper.make_node("Add", ["t2", "min_col_i32"], ["pad_end_w"]),
            helper.make_node(
                "Concat", ["zero_i8_6", "pad_end_h", "pad_end_w"], ["pads_i8"], axis=0
            ),
            helper.make_node("Cast", ["pads_i8"], ["pads"], to=onnx.TensorProto.INT64),
        ]
    )
    nodes.extend(deepcopy(node) for node in old[37:])
    del model.graph.node[:]
    model.graph.node.extend(nodes)

    used = {name for node in nodes for name in node.input if name}
    replaced = {"one_i32__narrow_i16"}
    initializers = [
        deepcopy(item)
        for item in model.graph.initializer
        if item.name in used and item.name not in replaced
    ]
    initializers.extend(
        [
            numpy_helper.from_array(
                np.array([1], dtype=np.int8), name="one_i32__narrow_i16"
            ),
            numpy_helper.from_array(np.array([29], dtype=np.int8), name="const29_i8"),
            numpy_helper.from_array(np.zeros(6, dtype=np.int8), name="zero_i8_6"),
        ]
    )
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)

    produced = {name for node in nodes for name in node.output if name}
    int8_shapes = {
        "rarest_idx_i32": [1, 1, 1, 1],
        "min_row_i32": [1],
        "max_row_i32": [1],
        "min_col_i32": [1],
        "max_col_i32": [1],
        "rarest_flat": [1],
        "rarest_end": [1],
        "max_row_end": [1],
        "max_col_end": [1],
        "starts": [3],
        "ends": [3],
        "t1": [1],
        "pad_end_h": [1],
        "t2": [1],
        "pad_end_w": [1],
        "pads_i8": [8],
    }
    retained_vi = [
        deepcopy(item)
        for item in model.graph.value_info
        if item.name in produced and item.name not in int8_shapes
    ]
    del model.graph.value_info[:]
    model.graph.value_info.extend(retained_vi)
    model.graph.value_info.extend(
        helper.make_tensor_value_info(name, onnx.TensorProto.INT8, shape)
        for name, shape in int8_shapes.items()
    )

    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
