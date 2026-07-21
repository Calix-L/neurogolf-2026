#!/usr/bin/env python3
"""Keep boolean TopK inputs and values as UINT8 instead of FLOAT16."""

from pathlib import Path
import zipfile

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper


SOURCE = Path("submissions/submission_candidate_20260711_v20.zip")
OUTPUT = Path("solvers_topk_bool_u8")
TASKS = (37, 76, 92, 233, 308, 316, 366)


def rewrite(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    types = {}
    for value in list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output):
        types[value.name] = value.type.tensor_type.elem_type
    consumers = {}
    for node in model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)

    topk_values = []
    changed = 0
    for node in model.graph.node:
        if (
            node.op_type != "Cast"
            or types.get(node.input[0]) != TensorProto.BOOL
            or types.get(node.output[0]) != TensorProto.FLOAT16
        ):
            continue
        uses = consumers.get(node.output[0], [])
        if len(uses) != 1 or uses[0].op_type != "TopK":
            continue
        next(a for a in node.attribute if a.name == "to").i = TensorProto.UINT8
        topk_values.append(uses[0].output[0])
        changed += 1
    if not changed:
        raise RuntimeError("no matching TopK chains")

    # For binary {0,1} TopK values, Greater(value, threshold) with any original
    # threshold in [0,1) is exactly Greater(value, uint8(0)).
    zero_name = None
    for init in model.graph.initializer:
        array = numpy_helper.to_array(init)
        if init.data_type == TensorProto.UINT8 and array.size == 1 and int(array.reshape(-1)[0]) == 0:
            zero_name = init.name
            break
    if zero_name is None:
        zero_name = "topk_bool_zero_u8"
        model.graph.initializer.append(numpy_helper.from_array(np.asarray(0, np.uint8), zero_name))
    for value in topk_values:
        for node in consumers.get(value, []):
            if node.op_type == "Greater":
                if node.input[0] != value:
                    raise RuntimeError("unexpected reversed Greater")
                node.input[1] = zero_name
            elif node.op_type != "Cast":
                raise RuntimeError(f"unsupported TopK value consumer {node.op_type}")

    used = {name for node in model.graph.node for name in node.input if name}
    kept = [value for value in model.graph.initializer if value.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model, changed


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(SOURCE) as archive:
        for task in TASKS:
            name = f"task{task:03d}.onnx"
            model = onnx.load_model_from_string(archive.read(name))
            model, count = rewrite(model)
            onnx.save(model, OUTPUT / name)
            print(OUTPUT / name, count)
