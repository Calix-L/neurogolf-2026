#!/usr/bin/env python3
"""Run task349's generator-bounded core on 16x16, then pad to 30x30."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v219_pool" / "task349.onnx"
OUT_DIR = ROOT / "solvers_root_task349_core16"
OUTPUT = OUT_DIR / "task349.onnx"


def tensor(name: str, values: list[int]) -> onnx.TensorProto:
    return numpy_helper.from_array(np.asarray(values, dtype=np.int64), name)


def build() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    nodes = list(graph.node)

    # Slice channel 9 and the legal generator frame in one operation.  This
    # avoids ever materializing the original 30x30 FLOAT Gather output.
    nodes[0] = helper.make_node(
        "Slice",
        ["input", "task349_core_starts", "task349_core_ends",
         "task349_core_axes", "task349_core_steps"],
        ["ch9"],
        name="task349_channel9_core16",
    )

    # ReduceMax still sees every input colour, but narrow its cheap row summary
    # to the same 16-row frame before constructing row/column sentinels.
    row_slice = helper.make_node(
        "Slice",
        ["valid_row_f_full", "task349_row_starts", "task349_row_ends",
         "task349_row_axes", "task349_row_steps"],
        ["valid_row_f"],
        name="task349_valid_rows16",
    )
    nodes[2].output[0] = "valid_row_f_full"
    nodes.insert(3, row_slice)

    # On rows 0..15 the original 30-tap causal max is exactly a 16-tap
    # causal max; the other axis is unchanged.
    beam = next(node for node in nodes if node.output and node.output[0] == "beam_u8")
    for attr in beam.attribute:
        if attr.name == "kernel_shape":
            attr.ints[:] = [16, 1]
        elif attr.name == "pads":
            attr.ints[:] = [15, 0, 0, 0]

    equal = nodes[-1]
    if equal.op_type != "Equal" or list(equal.output) != ["output"]:
        raise RuntimeError("unexpected task349 tail")
    equal.output[0] = "output_core16"
    nodes.append(
        helper.make_node(
            "Pad", ["output_core16", "task349_output_pads"], ["output"],
            mode="constant", name="task349_pad_output30",
        )
    )

    del graph.node[:]
    graph.node.extend(nodes)

    unused = {"ch9_gidx"}
    retained = [item for item in graph.initializer if item.name not in unused]
    retained.extend(
        [
            tensor("task349_core_starts", [0, 9, 0, 0]),
            tensor("task349_core_ends", [1, 10, 16, 16]),
            tensor("task349_core_axes", [0, 1, 2, 3]),
            tensor("task349_core_steps", [1, 1, 1, 1]),
            tensor("task349_row_starts", [0]),
            tensor("task349_row_ends", [16]),
            tensor("task349_row_axes", [2]),
            tensor("task349_row_steps", [1]),
            tensor("task349_output_pads", [0, 0, 0, 0, 0, 0, 14, 14]),
        ]
    )
    del graph.initializer[:]
    graph.initializer.extend(retained)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUT_DIR.mkdir(exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build()
