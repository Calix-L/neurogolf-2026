#!/usr/bin/env python3
"""Narrow task017 scalar length and color-presence control paths."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "solvers_agent_task017_semantic_phase_int32" / "task017_phase_merged_int32.onnx"
OUTPUT = Path(__file__).resolve().parent / "task017_phase_narrow_controls.onnx"


def n(op, inputs, output, **attrs):
    return helper.make_node(op, inputs, [output], name=output, **attrs)


def main() -> None:
    model = onnx.load(SOURCE)
    out = []
    for node in model.graph.node:
        name = node.output[0] if node.output else ""
        if name == "length_id":
            out.append(n("Cast", ["length_id_2d"], "length_id_i8_2d", to=TensorProto.INT8))
            continue
        if name == "length_id_i8":
            out.append(n("Squeeze", ["length_id_i8_2d"], "length_id_i8"))
            continue
        if name == "color_counts":
            out.extend([
                n("Greater", ["all_counts", "zero_f"], "all_present"),
                n("Slice", ["all_present", "color_start", "color_end", "color_start"],
                  "colors_present"),
                n("Cast", ["all_counts"], "all_counts_u8", to=TensorProto.UINT8),
                n("Slice", ["all_counts_u8", "color_start", "color_end", "color_start"],
                  "color_counts_u8"),
            ])
            continue
        if name == "color_counts_u8":
            continue
        if name == "amb_length_id":
            out.extend([
                n("Min", ["length_id_i8", "one_i8"], "amb_length_id_i8"),
                n("Cast", ["amb_length_id_i8"], "amb_length_id", to=TensorProto.INT32),
            ])
            continue
        if name == "colors_present":
            continue
        if name == "length_is_six":
            out.append(n("Equal", ["length_id_i8", "two_i8"], "length_is_six"))
            continue
        out.append(node)

    for node in out:
        node.input[:] = [
            "length_id_i8" if value == "length_id" else
            "one_i8" if value == "one_i64_scalar" else
            "two_i8" if value == "two_i64_scalar" else value
            for value in node.input
        ]

    used = {x for node in out for x in node.input if x}
    inits = [init for init in model.graph.initializer if init.name in used]
    inits.extend([
        numpy_helper.from_array(np.array(1, dtype=np.int8), "one_i8"),
        numpy_helper.from_array(np.array(2, dtype=np.int8), "two_i8"),
    ])
    graph = helper.make_graph(out, "task017_phase_narrow_controls",
                              list(model.graph.input), list(model.graph.output), inits)
    candidate = helper.make_model(graph, producer_name="task017_phase_narrow_controls",
                                  opset_imports=list(model.opset_import))
    candidate.ir_version = model.ir_version
    candidate = onnx.shape_inference.infer_shapes(candidate, strict_mode=True)
    onnx.checker.check_model(candidate, full_check=True)
    onnx.save(candidate, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
