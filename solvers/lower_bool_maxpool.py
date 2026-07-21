#!/usr/bin/env python3
"""Lower BOOL->FP16->MaxPool->Greater(0.5) paths to UINT8."""

from pathlib import Path
import argparse
from collections import defaultdict

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper


def lower(model):
    model = onnx.ModelProto.FromString(model.SerializeToString())
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    types = {x.name: x.type.tensor_type.elem_type for x in list(inferred.graph.input) + list(inferred.graph.value_info)}
    consumers = defaultdict(list)
    for n in model.graph.node:
        for x in n.input: consumers[x].append(n)
    values = {x.name: numpy_helper.to_array(x) for x in model.graph.initializer}
    changed = 0
    for cast in model.graph.node:
        if cast.op_type != "Cast" or types.get(cast.input[0]) != TensorProto.BOOL:
            continue
        attr = next((a for a in cast.attribute if a.name == "to"), None)
        uses = consumers[cast.output[0]]
        if not attr or attr.i != TensorProto.FLOAT16 or len(uses) != 1 or uses[0].op_type != "MaxPool":
            continue
        pool = uses[0]
        pool_uses = consumers[pool.output[0]]
        if not pool_uses or any(n.op_type != "Greater" or n.input[0] != pool.output[0] for n in pool_uses):
            continue
        if any(n.input[1] not in values or values[n.input[1]].size != 1 or
               not (0 <= float(values[n.input[1]].reshape(-1)[0]) < 1) for n in pool_uses):
            continue
        attr.i = TensorProto.UINT8
        for n in pool_uses:
            name = f"maxpool_u8_zero_{changed}"
            model.graph.initializer.append(numpy_helper.from_array(np.array(0, np.uint8), name))
            n.input[1] = name
        changed += 1
    if changed:
        del model.graph.value_info[:]
        onnx.checker.check_model(model, full_check=True)
        model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    return model, changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args(); model, count = lower(onnx.load(a.input))
    if not count: raise SystemExit("no matching paths")
    a.output.parent.mkdir(parents=True, exist_ok=True); onnx.save(model, a.output)
    print(f"{a.output}: lowered {count}")


if __name__ == "__main__": main()
