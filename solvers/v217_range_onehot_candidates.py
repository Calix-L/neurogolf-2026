#!/usr/bin/env python3
"""Replace v217 range Equal/Cast encodings with INT64-index OneHot."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "tmp_v217_pool"
OUT = Path(__file__).resolve().parent


def replace_value_info(
    model: onnx.ModelProto, name: str, elem_type: int, shape: list[int]
) -> None:
    kept = [value for value in model.graph.value_info if value.name != name]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept)
    model.graph.value_info.append(helper.make_tensor_value_info(name, elem_type, shape))


def depth_and_values() -> tuple[onnx.TensorProto, onnx.TensorProto]:
    depth = numpy_helper.from_array(np.asarray(10, dtype=np.int64), "onehot_depth10")
    values = numpy_helper.from_array(
        np.asarray([0.0, 1.0], dtype=np.float32), "onehot_values_f32"
    )
    return depth, values


def build_task014() -> Path:
    model = onnx.load(BASE / "task014.onnx")
    nodes = list(model.graph.node)
    argmin = next(node for node in nodes if "rarest_idx" in node.output)
    equal = next(node for node in nodes if "onehot_bool" in node.output)
    cast = next(node for node in nodes if "onehot_f" in node.output)
    assert argmin.op_type == "ArgMin"
    assert list(argmin.input) == ["counts_adj"]
    assert list(equal.input) == ["colorrange", "rarest_idx"]
    assert equal.op_type == "Equal" and cast.op_type == "Cast"
    assert list(cast.input) == ["onehot_bool"]

    keepdims = next(attr for attr in argmin.attribute if attr.name == "keepdims")
    assert keepdims.i == 1
    keepdims.i = 0

    depth, values = depth_and_values()
    onehot = helper.make_node(
        "OneHot",
        ["rarest_idx", depth.name, values.name],
        ["onehot_f"],
        axis=1,
    )
    equal_index = nodes.index(equal)
    nodes[equal_index].CopyFrom(onehot)

    # The FLOAT one-hot is used by two Einsums.  Restore its boolean view only
    # for the later Where condition, reversing the old Equal->Cast direction.
    cast.input[0] = "onehot_f"
    cast.output[0] = "onehot_bool"
    to_attr = next(attr for attr in cast.attribute if attr.name == "to")
    assert to_attr.i == TensorProto.FLOAT
    to_attr.i = TensorProto.BOOL

    kept = [init for init in model.graph.initializer if init.name != "colorrange"]
    assert len(kept) + 1 == len(model.graph.initializer)
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept + [depth, values])
    replace_value_info(model, "rarest_idx", TensorProto.INT64, [1, 1, 1])
    replace_value_info(model, "rarest_idx_i32", TensorProto.UINT8, [1, 1, 1])
    replace_value_info(model, "onehot_f", TensorProto.FLOAT, [1, 10, 1, 1])
    replace_value_info(model, "onehot_bool", TensorProto.BOOL, [1, 10, 1, 1])

    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    target = OUT / "task014_range_onehot.onnx"
    onnx.save(model, target)
    return target


def build_task300() -> Path:
    model = onnx.load(BASE / "task300.onnx")
    nodes = list(model.graph.node)
    equal = next(node for node in nodes if "selector" in node.output)
    cast = next(node for node in nodes if "selector_f" in node.output)
    assert equal.op_type == "Equal" and cast.op_type == "Cast"
    assert list(equal.input) == ["winner_f16", "channel_ids_f16"]
    assert list(cast.input) == ["selector"]

    depth, values = depth_and_values()
    onehot = helper.make_node(
        "OneHot",
        ["winner_channel", depth.name, values.name],
        ["selector_f"],
        axis=1,
    )
    equal_index = nodes.index(equal)
    nodes[equal_index].CopyFrom(onehot)
    nodes.remove(cast)

    equations = {
        "row_code": (b"bchw,bcxy,h->b", b"bchw,bc,h->b"),
        "col_code": (b"bchw,bcxy,w->b", b"bchw,bc,w->b"),
    }
    seen = set()
    for node in nodes:
        if not node.output or node.output[0] not in equations:
            continue
        assert node.op_type == "Einsum"
        equation = next(attr for attr in node.attribute if attr.name == "equation")
        old, new = equations[node.output[0]]
        assert equation.s == old
        equation.s = new
        seen.add(node.output[0])
    assert seen == set(equations)

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.extend([depth, values])
    kept = [value for value in model.graph.value_info if value.name != "selector"]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept)
    replace_value_info(model, "selector_f", TensorProto.FLOAT, [1, 10])

    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    target = OUT / "task300_range_onehot.onnx"
    onnx.save(model, target)
    return target


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for target in (build_task014(), build_task300()):
        print(target)


if __name__ == "__main__":
    main()
