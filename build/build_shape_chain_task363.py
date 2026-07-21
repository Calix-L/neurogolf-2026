#!/usr/bin/env python3
"""Localize task363's bottom/right padding to its gathered 4x4 kernel."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference

from solvers.opt_common import fast_cost


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v215_pool" / "task363.onnx"
OUTDIR = ROOT / "tmp_shape_chain_v215_task363"
OUTPUT = OUTDIR / "task363.onnx"


def n(op: str, inputs: list[str], outputs: list[str], **attrs):
    return helper.make_node(op, inputs, outputs, **attrs)


def main() -> None:
    model = onnx.load(SOURCE)
    old = list(model.graph.node)
    old_types = {vi.name: vi.type for vi in model.graph.value_info}
    assert old[14].op_type == "Pad" and old[15].op_type == old[16].op_type == "Gather"

    new = list(old[:14])
    new.extend(
        [
            n("Min", ["ridx", "kernel_max_i64"], ["ridx_clipped"]),
            n("Min", ["cidx", "kernel_max_i64"], ["cidx_clipped"]),
            n("Gather", ["blue_u8", "ridx_clipped"], ["kernel_rows_compact"], axis=2),
            n("Gather", ["kernel_rows_compact", "cidx_clipped"], ["kernel_compact"], axis=3),
            n("Less", ["ridx", "kernel_limit_i64"], ["ridx_valid"]),
            n("Less", ["cidx", "kernel_limit_i64"], ["cidx_valid"]),
            n("Unsqueeze", ["ridx_valid", "kernel_unsqueeze_axis_i64"], ["ridx_valid_col"]),
            n("And", ["ridx_valid_col", "cidx_valid"], ["kernel_valid"]),
            n("Where", ["kernel_valid", "kernel_compact", "qpaint_zero"], ["ker_u8"]),
        ]
    )
    new.extend(old[17:])
    del model.graph.node[:]
    model.graph.node.extend(new)

    model.graph.initializer.extend(
        [
            numpy_helper.from_array(np.asarray(9, dtype=np.int64), "kernel_max_i64"),
            numpy_helper.from_array(np.asarray(10, dtype=np.int64), "kernel_limit_i64"),
            numpy_helper.from_array(np.asarray([1], dtype=np.int64), "kernel_unsqueeze_axis_i64"),
        ]
    )
    used = {name for nd in model.graph.node for name in nd.input if name}
    kept = [init for init in model.graph.initializer if init.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)

    del model.graph.value_info[:]
    model = shape_inference.infer_shapes(model, strict_mode=False)
    produced = {name for nd in model.graph.node for name in nd.output if name}
    for vi in model.graph.value_info:
        if vi.name in produced and vi.name in old_types:
            vi.type.CopyFrom(old_types[vi.name])
    onnx.checker.check_model(model)

    OUTDIR.mkdir(exist_ok=True)
    onnx.save(model, OUTPUT)
    print(f"{SOURCE}: {fast_cost(SOURCE.read_bytes())}")
    print(f"{OUTPUT}: {fast_cost(OUTPUT.read_bytes())}")


if __name__ == "__main__":
    main()
