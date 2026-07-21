#!/usr/bin/env python3
"""Localize task069's bottom/right padding to its gathered 3x4 patch."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference

from solvers.opt_common import fast_cost


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v215_pool" / "task069.onnx"
OUTDIR = ROOT / "tmp_shape_chain_v215_task069"
OUTPUT = OUTDIR / "task069.onnx"


def n(op: str, inputs: list[str], outputs: list[str], **attrs):
    return helper.make_node(op, inputs, outputs, **attrs)


def main() -> None:
    model = onnx.load(SOURCE)
    old = list(model.graph.node)
    old_types = {vi.name: vi.type for vi in model.graph.value_info}
    assert old[12].op_type == "Pad" and old[13].op_type == old[14].op_type == "Gather"

    new = list(old[:12])
    new.extend(
        [
            n("Min", ["rowsel", "patch_max_i64"], ["rowsel_clipped"]),
            n("Min", ["colsel", "patch_max_i64"], ["colsel_clipped"]),
            n("Gather", ["Kcol", "rowsel_clipped"], ["compact_rows"], axis=2),
            n("Gather", ["compact_rows", "colsel_clipped"], ["compact_patch"], axis=3),
            n("Less", ["rowsel", "patch_limit_i64"], ["rowsel_valid"]),
            n("Less", ["colsel", "patch_limit_i64"], ["colsel_valid"]),
            n("Unsqueeze", ["rowsel_valid", "unsqueeze_axis1_i64"], ["rowsel_valid_col"]),
            n("And", ["rowsel_valid_col", "colsel_valid"], ["patch_valid"]),
            n("Where", ["patch_valid", "compact_patch", "c0u8"], ["Corigin"]),
        ]
    )
    new.extend(old[15:])
    del model.graph.node[:]
    model.graph.node.extend(new)

    model.graph.initializer.extend(
        [
            numpy_helper.from_array(np.asarray(9, dtype=np.int64), "patch_max_i64"),
            numpy_helper.from_array(np.asarray(10, dtype=np.int64), "patch_limit_i64"),
            numpy_helper.from_array(np.asarray([1], dtype=np.int64), "unsqueeze_axis1_i64"),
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
