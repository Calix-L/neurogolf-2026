#!/usr/bin/env python3
"""Build exact point-operation/selection pushdowns from the v215 pool."""

from copy import deepcopy
from pathlib import Path

import onnx
from onnx import helper, shape_inference


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "tmp_v215_pool"
OUT = Path(__file__).resolve().parent


def type_and_shape(model: onnx.ModelProto, name: str) -> tuple[int, list[int]]:
    inferred = shape_inference.infer_shapes(model, strict_mode=False)
    values = list(inferred.graph.input) + list(inferred.graph.value_info) + list(
        inferred.graph.output
    )
    for value in values:
        if value.name != name or not value.type.HasField("tensor_type"):
            continue
        tensor_type = value.type.tensor_type
        shape = []
        for dim in tensor_type.shape.dim:
            assert dim.HasField("dim_value") and dim.dim_value > 0
            shape.append(dim.dim_value)
        return tensor_type.elem_type, shape
    for initializer in inferred.graph.initializer:
        if initializer.name == name:
            return initializer.data_type, list(initializer.dims)
    raise AssertionError(f"missing inferred type/shape for {name}")


def replace_value_info(
    model: onnx.ModelProto, name: str, elem_type: int, shape: list[int]
) -> None:
    kept = [value for value in model.graph.value_info if value.name != name]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept)
    model.graph.value_info.append(helper.make_tensor_value_info(name, elem_type, shape))


def consumers(model: onnx.ModelProto, name: str) -> list[onnx.NodeProto]:
    return [node for node in model.graph.node if name in node.input]


def push_unary_after_selection(
    task: int,
    point_type: str,
    selection_type: str,
    point_output: str,
    selection_output: str,
    filename: str,
) -> Path:
    model = onnx.load(BASE / f"task{task:03d}.onnx")
    nodes = list(model.graph.node)
    point_index = next(i for i, node in enumerate(nodes) if point_output in node.output)
    selection_index = next(
        i for i, node in enumerate(nodes) if selection_output in node.output
    )
    point, selection = nodes[point_index], nodes[selection_index]
    assert point.op_type == point_type and selection.op_type == selection_type
    assert len(point.input) == 1 and list(point.output) == [point_output]
    assert selection.input[0] == point_output
    assert list(selection.output) == [selection_output]
    assert consumers(model, point_output) == [selection]
    assert point_index < selection_index

    source = point.input[0]
    source_type, _ = type_and_shape(model, source)
    _, selected_shape = type_and_shape(model, selection_output)

    selection.input[0] = source
    selection.output[0] = point_output
    point.input[0] = point_output
    point.output[0] = selection_output

    reordered = (
        nodes[:point_index]
        + nodes[point_index + 1 : selection_index]
        + [selection, point]
        + nodes[selection_index + 1 :]
    )
    del model.graph.node[:]
    model.graph.node.extend(reordered)
    replace_value_info(model, point_output, source_type, selected_shape)

    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    target = OUT / filename
    onnx.save(model, target)
    return target


def build_task173() -> Path:
    model = onnx.load(BASE / "task173.onnx")
    nodes = list(model.graph.node)
    max_index = next(i for i, node in enumerate(nodes) if "outer" in node.output)
    gather_index = next(i for i, node in enumerate(nodes) if "so" in node.output)
    maximum, gather = nodes[max_index], nodes[gather_index]
    assert maximum.op_type == "Max"
    assert list(maximum.input) == ["c_ul", "c_u", "c_l"]
    assert list(maximum.output) == ["outer"]
    assert gather.op_type == "Gather"
    assert list(gather.input) == ["outer", "sp"]
    assert list(gather.output) == ["so"]
    assert consumers(model, "outer") == [gather]
    assert max_index < gather_index

    _, selected_shape = type_and_shape(model, "so")
    selected_names = [f"outer_source_{index}" for index in range(3)]
    gathers = []
    for source, output in zip(maximum.input, selected_names):
        clone = deepcopy(gather)
        clone.input[0] = source
        clone.output[0] = output
        clone.name = ""
        gathers.append(clone)
        source_type, _ = type_and_shape(model, source)
        replace_value_info(model, output, source_type, selected_shape)

    del maximum.input[:]
    maximum.input.extend(selected_names)
    maximum.output[0] = "so"
    reordered = (
        nodes[:max_index]
        + nodes[max_index + 1 : gather_index]
        + gathers
        + [maximum]
        + nodes[gather_index + 1 :]
    )
    del model.graph.node[:]
    model.graph.node.extend(reordered)
    kept = [value for value in model.graph.value_info if value.name != "outer"]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept)

    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    target = OUT / "task173_gather_before_max.onnx"
    onnx.save(model, target)
    return target


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    targets = [
        build_task173(),
        push_unary_after_selection(
            219,
            "Cast",
            "Slice",
            "squ_12",
            "sli_15",
            "task219_slice_before_cast.onnx",
        ),
        push_unary_after_selection(
            377,
            "Not",
            "Slice",
            "rchg_full",
            "rchg",
            "task377_slice_before_not.onnx",
        ),
        push_unary_after_selection(
            398,
            "Cast",
            "Slice",
            "colrow8",
            "c5",
            "task398_slice_before_cast.onnx",
        ),
    ]
    for target in targets:
        print(target)


if __name__ == "__main__":
    main()
