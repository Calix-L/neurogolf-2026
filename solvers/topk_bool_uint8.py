#!/usr/bin/env python3
"""Lower BOOL->FP16 TopK ranking paths to UINT8.

TopK preserves the 0/1 ordering of boolean masks.  When its values are only
cast back to BOOL, compared with a threshold in [0, 1), or unused, FP16 adds
no information and doubles both the ranking input and value-output memory.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper


def lower(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    model = onnx.ModelProto.FromString(model.SerializeToString())
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    types = {
        vi.name: vi.type.tensor_type.elem_type
        for vi in list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output)
    }
    consumers = defaultdict(list)
    for node in model.graph.node:
        for name in node.input:
            consumers[name].append(node)
    init = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    changed = 0
    zero_num = 0
    for cast in model.graph.node:
        if cast.op_type != "Cast" or len(cast.output) != 1:
            continue
        to = next((a for a in cast.attribute if a.name == "to"), None)
        if not to or to.i != TensorProto.FLOAT16 or types.get(cast.input[0]) != TensorProto.BOOL:
            continue
        uses = consumers[cast.output[0]]
        if len(uses) != 1 or uses[0].op_type != "TopK":
            continue
        topk = uses[0]
        value_uses = consumers[topk.output[0]]
        replacements = []
        safe = True
        for node in value_uses:
            if node.op_type == "Cast":
                out_to = next((a for a in node.attribute if a.name == "to"), None)
                safe &= bool(out_to and out_to.i == TensorProto.BOOL)
            elif node.op_type == "Greater" and node.input[0] == topk.output[0]:
                threshold = init.get(node.input[1])
                if threshold is None or threshold.size != 1 or not (0 <= float(threshold) < 1):
                    safe = False
                else:
                    replacements.append(node)
            else:
                safe = False
        if not safe:
            continue
        to.i = TensorProto.UINT8
        for node in replacements:
            name = f"topk_u8_zero_{zero_num}"
            zero_num += 1
            model.graph.initializer.append(numpy_helper.from_array(np.array(0, np.uint8), name))
            node.input[1] = name
        changed += 1
    if changed:
        onnx.checker.check_model(model, full_check=True)
        onnx.shape_inference.infer_shapes(model, strict_mode=True)
    return model, changed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, default=Path("tmp_restore"))
    ap.add_argument("--output-dir", type=Path, default=Path("solvers_topk_bool_u8"))
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(args.input_dir.glob("task*.onnx")):
        try:
            model, count = lower(onnx.load(p))
        except Exception as exc:
            print(f"{p.stem}: skipped {type(exc).__name__}: {exc}")
            continue
        if count:
            onnx.save(model, args.output_dir / p.name)
            print(f"{p.stem}: lowered {count}")


if __name__ == "__main__":
    main()
