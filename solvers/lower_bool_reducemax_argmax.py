#!/usr/bin/env python3
"""Lower BOOL->FP16 masks shared by ReduceMax and ArgMax to UINT8."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import onnx
from onnx import TensorProto, helper

from opt_common import topological_sort


def lower(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    model = onnx.ModelProto.FromString(model.SerializeToString())
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    types = {x.name: x.type.tensor_type.elem_type for x in list(inferred.graph.input) + list(inferred.graph.value_info)}
    consumers = defaultdict(list)
    for node in model.graph.node:
        for name in node.input:
            consumers[name].append(node)
    removed = set()
    added = []
    aliases = {}
    changed = 0
    for cast in model.graph.node:
        if cast.op_type != "Cast" or types.get(cast.input[0]) != TensorProto.BOOL:
            continue
        attr = next((a for a in cast.attribute if a.name == "to"), None)
        uses = consumers[cast.output[0]]
        if not attr or attr.i != TensorProto.FLOAT16 or sorted(x.op_type for x in uses) != ["ArgMax", "ReduceMax"]:
            continue
        reduce = next(x for x in uses if x.op_type == "ReduceMax")
        reduce_uses = consumers[reduce.output[0]]
        u8_casts = [x for x in reduce_uses if x.op_type == "Cast" and
                    next((a.i for a in x.attribute if a.name == "to"), None) == TensorProto.UINT8]
        if len(u8_casts) != 1:
            continue
        attr.i = TensorProto.UINT8
        identity = u8_casts[0]
        aliases[identity.output[0]] = reduce.output[0]
        removed.add(id(identity))
        # Preserve any FP16-only consumers with a tiny boundary cast.
        fp_uses = [x for x in reduce_uses if x is not identity]
        if fp_uses:
            fp_name = reduce.output[0] + "_fp16_boundary"
            added.append(helper.make_node("Cast", [reduce.output[0]], [fp_name], to=TensorProto.FLOAT16))
            for node in fp_uses:
                node.input[:] = [fp_name if x == reduce.output[0] else x for x in node.input]
        changed += 1
    if not changed:
        return model, 0
    kept = [n for n in model.graph.node if id(n) not in removed]
    for node in kept + added:
        node.input[:] = [aliases.get(x, x) for x in node.input]
    del model.graph.node[:]
    model.graph.node.extend(kept + added)
    model = topological_sort(model)
    del model.graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    return model, changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    model, count = lower(onnx.load(args.input))
    if not count:
        raise SystemExit("no matching paths")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, args.output)
    print(f"{args.output}: lowered {count}")


if __name__ == "__main__":
    main()
