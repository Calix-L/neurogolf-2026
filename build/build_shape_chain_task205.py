#!/usr/bin/env python3
"""Localize task205's right padding after its dynamic shift slices.

For 0 <= s <= 4 and a length-10 vector x::

    Slice(PadRight(x, 4), s, s + 10) == PadRight(Slice(x, s, 10), s)

The rewritten form never materializes the old length-14 tensors.  The same
identity is applied to both the row and column masks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference

from solvers.opt_common import fast_cost


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v215_pool" / "task205.onnx"
OUTDIR = ROOT / "tmp_shape_chain_v215_task205"
OUTPUT = OUTDIR / "task205.onnx"


def n(op: str, inputs: list[str], outputs: list[str], **attrs):
    return helper.make_node(op, inputs, outputs, **attrs)


def main() -> None:
    model = onnx.load(SOURCE)
    old = list(model.graph.node)
    old_types = {vi.name: vi.type for vi in model.graph.value_info}

    new = list(old[:41])
    new.extend(
        [
            n("Slice", ["RiF", "rf", "ten", "axSl"], ["RiTail"]),
            n("Concat", ["pad_zero_i64", "rf64"], ["rf_tail_pads"], axis=0),
            n("Pad", ["RiTail", "rf_tail_pads", "", "one"], ["RiS"]),
        ]
    )
    new.extend(old[44:47])
    new.extend(
        [
            n("Slice", ["CjF", "cf", "ten", "axCsl"], ["CjTail"]),
            n("Concat", ["pad_zero_i64", "cf64"], ["cf_tail_pads"], axis=0),
            n("Pad", ["CjTail", "cf_tail_pads", "", "axCpad"], ["CjS"]),
        ]
    )
    new.extend(old[50:])
    del model.graph.node[:]
    model.graph.node.extend(new)

    model.graph.initializer.append(
        numpy_helper.from_array(np.asarray([0], dtype=np.int64), "pad_zero_i64")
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

    # Charge dynamic Slice outputs at their full possible extents.  This keeps
    # fast_cost conservative and includes all newly introduced intermediates.
    present = {vi.name for vi in model.graph.value_info}
    if "RiTail" not in present:
        model.graph.value_info.append(
            helper.make_tensor_value_info("RiTail", TensorProto.BOOL, [2, 10])
        )
    if "CjTail" not in present:
        model.graph.value_info.append(
            helper.make_tensor_value_info("CjTail", TensorProto.BOOL, [2, 1, 10])
        )
    for vi in model.graph.value_info:
        if vi.name == "RiTail":
            vi.type.CopyFrom(helper.make_tensor_value_info(
                "RiTail", TensorProto.BOOL, [2, 10]).type)
        elif vi.name == "CjTail":
            vi.type.CopyFrom(helper.make_tensor_value_info(
                "CjTail", TensorProto.BOOL, [2, 1, 10]).type)

    onnx.checker.check_model(model)
    OUTDIR.mkdir(exist_ok=True)
    onnx.save(model, OUTPUT)
    print(f"{SOURCE}: {fast_cost(SOURCE.read_bytes())}")
    print(f"{OUTPUT}: {fast_cost(OUTPUT.read_bytes())}")


if __name__ == "__main__":
    main()
