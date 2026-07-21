#!/usr/bin/env python3
"""Build runtime-supported Cast/Reduce rewrites from tmp_v216_pool."""

from collections import defaultdict
from pathlib import Path

import onnx
from onnx import TensorProto, helper, shape_inference


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "tmp_v216_pool"
OUT = Path(__file__).resolve().parent
TOPK_TASKS = (18, 25, 76, 101, 133, 173, 285, 361, 366, 397)


def inferred_maps(model: onnx.ModelProto) -> tuple[dict[str, list[int]], dict[str, int]]:
    inferred = shape_inference.infer_shapes(model, strict_mode=False)
    shapes: dict[str, list[int]] = {}
    dtypes: dict[str, int] = {}
    for value in (
        list(inferred.graph.input)
        + list(inferred.graph.value_info)
        + list(inferred.graph.output)
    ):
        if not value.type.HasField("tensor_type"):
            continue
        tensor_type = value.type.tensor_type
        shape = []
        for dim in tensor_type.shape.dim:
            assert dim.HasField("dim_value") and dim.dim_value > 0
            shape.append(dim.dim_value)
        shapes[value.name] = shape
        dtypes[value.name] = tensor_type.elem_type
    for initializer in inferred.graph.initializer:
        shapes[initializer.name] = list(initializer.dims)
        dtypes[initializer.name] = initializer.data_type
    return shapes, dtypes


def replace_value_info(
    model: onnx.ModelProto, name: str, elem_type: int, shape: list[int]
) -> None:
    kept = [value for value in model.graph.value_info if value.name != name]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept)
    model.graph.value_info.append(helper.make_tensor_value_info(name, elem_type, shape))


def remove_value_info(model: onnx.ModelProto, name: str) -> None:
    kept = [value for value in model.graph.value_info if value.name != name]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept)


def find_topk_chains(
    model: onnx.ModelProto, dtypes: dict[str, int]
) -> list[tuple[str, str, str, str, int]]:
    consumers: dict[str, list[onnx.NodeProto]] = defaultdict(list)
    for node in model.graph.node:
        for name in node.input:
            if name:
                consumers[name].append(node)
    chains = []
    for cast in model.graph.node:
        if cast.op_type != "Cast" or len(cast.input) != 1 or len(cast.output) != 1:
            continue
        cast_output = cast.output[0]
        if len(consumers[cast_output]) != 1:
            continue
        topk = consumers[cast_output][0]
        if topk.op_type != "TopK" or topk.input[0] != cast_output:
            continue
        source = cast.input[0]
        if dtypes[source] not in (TensorProto.BOOL, TensorProto.UINT8, TensorProto.INT8):
            continue
        assert dtypes[cast_output] == TensorProto.FLOAT16
        chains.append(
            (cast_output, topk.output[0], topk.output[1], source, dtypes[cast_output])
        )
    return chains


def build_topk_task(task: int) -> Path:
    model = onnx.load(BASE / f"task{task:03d}.onnx")
    shapes, dtypes = inferred_maps(model)
    chains = find_topk_chains(model, dtypes)
    assert chains

    for cast_output, values, indices, source, original_values_type in chains:
        nodes = list(model.graph.node)
        cast = next(node for node in nodes if cast_output in node.output)
        topk = next(
            node
            for node in nodes
            if len(node.output) == 2
            and list(node.output) == [values, indices]
            and node.input[0] == cast_output
        )
        values_used = any(values in node.input for node in nodes) or any(
            output.name == values for output in model.graph.output
        )

        if dtypes[source] == TensorProto.BOOL:
            # TopK does not accept BOOL in opset 12.  Preserve its exact 0/1
            # ordering through a one-byte UINT8 key instead of FLOAT16.
            to_attr = next(attr for attr in cast.attribute if attr.name == "to")
            assert to_attr.i == TensorProto.FLOAT16
            to_attr.i = TensorProto.UINT8
            replace_value_info(model, cast_output, TensorProto.UINT8, shapes[cast_output])
            topk_input = cast_output
            topk_type = TensorProto.UINT8
        else:
            # UINT8 and INT8 are native TopK input types and map exactly to
            # FLOAT16, so no pre-TopK conversion is needed.
            topk_input = source
            topk_type = dtypes[source]
            nodes.remove(cast)
            del model.graph.node[:]
            model.graph.node.extend(nodes)
            remove_value_info(model, cast_output)

        nodes = list(model.graph.node)
        topk = next(
            node
            for node in nodes
            if len(node.output) == 2 and node.output[0] == values and node.output[1] == indices
        )
        topk.input[0] = topk_input
        if values_used:
            raw_values = values + "__original_dtype"
            topk.output[0] = raw_values
            post_cast = helper.make_node(
                "Cast", [raw_values], [values], to=original_values_type
            )
            topk_index = nodes.index(topk)
            nodes.insert(topk_index + 1, post_cast)
            del model.graph.node[:]
            model.graph.node.extend(nodes)
            replace_value_info(model, raw_values, topk_type, shapes[values])
        else:
            # An unused TopK values output needs no restoration Cast.
            replace_value_info(model, values, topk_type, shapes[values])

    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    target = OUT / f"task{task:03d}_topk_original_dtype.onnx"
    onnx.save(model, target)
    return target


def move_reduce_before_cast(
    model: onnx.ModelProto,
    shapes: dict[str, list[int]],
    dtypes: dict[str, int],
    cast_output: str,
    reduction_output: str,
) -> None:
    nodes = list(model.graph.node)
    cast = next(node for node in nodes if cast_output in node.output)
    reduction = next(node for node in nodes if reduction_output in node.output)
    assert cast.op_type == "Cast" and reduction.op_type == "ReduceMax"
    assert list(cast.output) == [cast_output]
    assert reduction.input[0] == cast_output
    assert dtypes[cast.input[0]] == TensorProto.FLOAT
    assert dtypes[cast_output] == TensorProto.FLOAT16

    source = cast.input[0]
    raw_output = reduction_output + "__float32"
    reduction.input[0] = source
    reduction.output[0] = raw_output
    cast.input[0] = raw_output
    cast.output[0] = reduction_output

    nodes.remove(cast)
    reduction_index = nodes.index(reduction)
    nodes.insert(reduction_index + 1, cast)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    remove_value_info(model, cast_output)
    replace_value_info(model, raw_output, TensorProto.FLOAT, shapes[reduction_output])


def build_task213() -> Path:
    model = onnx.load(BASE / "task213.onnx")
    shapes, dtypes = inferred_maps(model)
    # row_cnt/col_cnt are nonnegative integer-valued F32 counts, hence contain
    # no NaNs and are exactly representable in FLOAT16 on the generator domain.
    move_reduce_before_cast(model, shapes, dtypes, "row_cnt_h", "max_row")
    move_reduce_before_cast(model, shapes, dtypes, "col_cnt_h", "max_col")
    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    target = OUT / "task213_reduce_max_before_cast.onnx"
    onnx.save(model, target)
    return target


def build_task017() -> Path:
    model = onnx.load(BASE / "task017.onnx")
    shapes, dtypes = inferred_maps(model)
    nodes = list(model.graph.node)
    cast = next(node for node in nodes if "colors_present_i32" in node.output)
    reduction = next(node for node in nodes if "color_count_1d" in node.output)
    assert cast.op_type == "Cast" and reduction.op_type == "ReduceSum"
    assert list(cast.input) == ["colors_present"]
    assert dtypes["colors_present"] == TensorProto.BOOL
    assert list(reduction.input) == ["colors_present_i32", "last_axis"]
    assert shapes["colors_present"] == [1, 9]

    # The sum is a count of nine booleans, so FLOAT16 accumulation is exact.
    to_attr = next(attr for attr in cast.attribute if attr.name == "to")
    assert to_attr.i == TensorProto.INT32
    to_attr.i = TensorProto.FLOAT16
    replace_value_info(
        model, "colors_present_i32", TensorProto.FLOAT16, shapes["colors_present_i32"]
    )

    raw_output = "color_count_1d_f16"
    reduction.output[0] = raw_output
    post_cast = helper.make_node(
        "Cast", [raw_output], ["color_count_1d"], to=TensorProto.INT32
    )
    reduction_index = nodes.index(reduction)
    nodes.insert(reduction_index + 1, post_cast)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    replace_value_info(model, raw_output, TensorProto.FLOAT16, shapes["color_count_1d"])

    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    target = OUT / "task017_reduce_sum_f16_count.onnx"
    onnx.save(model, target)
    return target


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # ORT 1.24.4 CPU has no TopK kernel for the schema-legal U8/I8 types,
    # therefore the tempting TOPK_TASKS rewrites are deliberately not emitted.
    targets = [build_task017(), build_task213()]
    for target in targets:
        print(target)


if __name__ == "__main__":
    main()
