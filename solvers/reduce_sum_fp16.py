#!/usr/bin/env python3
"""Demote exact boolean counts from FLOAT/INT32 to FLOAT16."""

from pathlib import Path
import zipfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


SOURCE = Path("submissions/submission_candidate_20260711_v19.zip")
OUTPUT = Path("solvers_reduce_sum_fp16")

# Cast output names immediately feeding ReduceSum.
SOURCES = {
    107: ("ceqi",),
    260: ("safe_name_36", "safe_name_37"),
    382: ("x8_rows_i32",),
}


def cast_to(node: onnx.NodeProto, dtype: int) -> None:
    next(a for a in node.attribute if a.name == "to").i = dtype


def rewrite(task: int, model: onnx.ModelProto) -> onnx.ModelProto:
    producer = {output: node for node in model.graph.node for output in node.output}
    consumers = {}
    for node in model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)

    reductions = []
    for name in SOURCES[task]:
        cast = producer[name]
        uses = consumers.get(name, [])
        if cast.op_type != "Cast" or len(uses) != 1 or uses[0].op_type != "ReduceSum":
            raise RuntimeError(f"unexpected chain for task{task:03d} {name}")
        cast_to(cast, TensorProto.FLOAT16)
        reductions.append(uses[0].output[0])

    extra_initializers = []
    post_aliases = {}
    if task == 107:
        # The count participates in integer coordinate arithmetic.  Restore
        # INT32 only after reducing four FP16 booleans to a scalar.
        post_aliases[reductions[0]] = reductions[0] + "__i32"
    elif task == 234:
        # Greater(count, 0) requires matching types.
        zero = next(x for x in model.graph.initializer if x.name == "ZEROf")
        if sum("ZEROf" in node.input for node in model.graph.node) != 1:
            raise RuntimeError("ZEROf unexpectedly shared")
        zero.CopyFrom(numpy_helper.from_array(np.asarray(0, np.float16), "ZEROf"))
    elif task == 382:
        # Preserve the original INT32 constant for any unrelated users.
        one_name = "one_i32__f16"
        extra_initializers.append(numpy_helper.from_array(np.asarray(1, np.float16), one_name))
        reduction = reductions[0]
        uses = consumers.get(reduction, [])
        if len(uses) != 1 or uses[0].op_type != "Equal":
            raise RuntimeError("unexpected task382 count consumer")
        uses[0].input[:] = [one_name if x == "one_i32" else x for x in uses[0].input]
    model.graph.initializer.extend(extra_initializers)

    nodes = []
    for node in model.graph.node:
        node.input[:] = [post_aliases.get(name, name) for name in node.input]
        nodes.append(node)
        for output in node.output:
            if output in post_aliases:
                nodes.append(helper.make_node(
                    "Cast", [output], [post_aliases[output]], to=TensorProto.INT32,
                    name=post_aliases[output],
                ))
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(SOURCE) as archive:
        for task in SOURCES:
            name = f"task{task:03d}.onnx"
            model = onnx.load_model_from_string(archive.read(name))
            onnx.save(rewrite(task, model), OUTPUT / name)
            print(OUTPUT / name)
