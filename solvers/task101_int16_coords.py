#!/usr/bin/env python3
"""Narrow task101 object-coordinate/state subgraph to INT16."""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v168_task148_concat_cast" / "task101.onnx"
OUTPUT = Path(__file__).resolve().parent / "task101_int16_coords.onnx"


def set_cast(node, dtype: int) -> None:
    for attr in node.attribute:
        if attr.name == "to":
            attr.i = dtype
            return


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    rebuilt = []
    small_constants = {name: f"{name}16" for name in "cdefghv"}

    # Inputs whose value role is coordinate arithmetic rather than Gather
    # indexing. Gather's index operands remain INT32.
    replacements = {
        # compact sprite-coordinate arithmetic
        "a1": {}, "a2": {"v": "v16"}, "a3": {"v": "v16"},
        "a7": {}, "a8": {"v": "v16"}, "a9": {"v": "v16"},
        # 21 candidate positions and the three exclusion passes
        "bh": {"g": "g16"}, "bi": {"g": "g16"},
        "bl": {"aF": "aF16"}, "bm": {"src_r1": "src_r1_16"},
        "bn": {"aG": "aG16"}, "bo": {"src_c1": "src_c1_16"},
        "bL": {"e": "e16", "d": "d16"},
        "bM": {"f": "f16"},
        "ct": {"e": "e16", "d": "d16"},
        "cu": {"f": "f16"},
        "de": {"e": "e16", "d": "d16"},
        "df": {"f": "f16"},
        "dw": {"d": "d16"}, "dx": {"f": "f16"},
    }

    narrow_cast_outputs = {"a1", "a7", "bg"}
    flat_operand_points = {
        "flat_base_r1": ("bw", "bw32"),
        "flat_base1": ("bx", "bx32"),
        "flat_base_r2": ("ce", "ce32"),
        "flat_base2": ("cf", "cf32"),
    }

    for node in graph.node:
        out = node.output[0] if node.output else ""
        if out in narrow_cast_outputs:
            set_cast(node, TensorProto.INT16)

        for old, new in replacements.get(out, {}).items():
            node.input[:] = [new if x == old else x for x in node.input]

        # ORT 1.24 has no INT16 Where kernel. These tiny selections are exact
        # integer arithmetic equivalents. The first form selects 2 vs 1; the
        # second selects 3 vs the preceding 1/2 state.
        if out in {"bL", "ct", "de"}:
            cond = {"bL": "bK", "ct": "cs", "de": "dd"}[out]
            rebuilt.extend([
                helper.make_node("Cast", [cond], [f"{out}_cond16"], to=TensorProto.INT16),
                helper.make_node("Add", [f"{out}_cond16", "d16"], [out]),
            ])
            continue
        if out in {"bM", "cu", "df"}:
            cond, base = {
                "bM": ("bJ", "bL"), "cu": ("cr", "ct"), "df": ("dc", "de")
            }[out]
            # A full 3x3 match necessarily contains the masked 2x2 match, so
            # base is exactly 2 whenever cond is true. Size is therefore just
            # base + bool(cond), yielding 1/2/3 without a select.
            rebuilt.extend([
                helper.make_node("Cast", [cond], [f"{out}_cond16"], to=TensorProto.INT16),
                helper.make_node("Add", [base, f"{out}_cond16"], [out]),
            ])
            continue
        if out in {"cY", "cZ"}:
            old = "cW" if out == "cY" else "cX"
            new = f"{old}32"
            rebuilt.append(helper.make_node("Cast", [old], [new], to=TensorProto.INT32))
            node.input[:] = [new if x == old else x for x in node.input]

        # Once the source bounds are known, make narrow copies used by all
        # later coordinate comparisons. The original INT32 values remain for
        # dynamic Slice/Gather operands.
        if out == "aT":
            rebuilt.extend([
                helper.make_node("Cast", ["aF"], ["aF16"], to=TensorProto.INT16),
                helper.make_node("Cast", ["src_r1"], ["src_r1_16"], to=TensorProto.INT16),
                helper.make_node("Cast", ["aG"], ["aG16"], to=TensorProto.INT16),
                helper.make_node("Cast", ["src_c1"], ["src_c1_16"], to=TensorProto.INT16),
            ])

        if out in flat_operand_points:
            old, new = flat_operand_points[out]
            rebuilt.append(helper.make_node("Cast", [old], [new], to=TensorProto.INT32))
            node.input[:] = [new if x == old else x for x in node.input]

        rebuilt.append(node)

    del graph.node[:]
    graph.node.extend(rebuilt)

    init_by_name = {x.name: x for x in graph.initializer}
    additions = []
    for name in "cdefghv":
        value = numpy_helper.to_array(init_by_name[name]).astype(np.int16)
        additions.append(numpy_helper.from_array(value, f"{name}16"))
    graph.initializer.extend(additions)

    used = {x for node in graph.node for x in node.input if x}
    kept = [x for x in graph.initializer if x.name in used]
    del graph.initializer[:]
    graph.initializer.extend(kept)
    del graph.value_info[:]
    graph.value_info.extend([
        helper.make_tensor_value_info("src_blue_f", TensorProto.FLOAT, [1, 1, 4, 4]),
        helper.make_tensor_value_info("src_blue_b", TensorProto.BOOL, [1, 1, 4, 4]),
    ])
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
