#!/usr/bin/env python3
"""Move/remove two exact BOOL casts around shape-only operators."""

from pathlib import Path
import zipfile

import onnx
from onnx import TensorProto, helper


SOURCE = Path("submissions/submission_candidate_20260711_v20.zip")
OUTPUT = Path("solvers_move_bool_cast")


def task036(model: onnx.ModelProto) -> onnx.ModelProto:
    cast = next(n for n in model.graph.node if "sel_f" in n.output)
    reshape = next(n for n in model.graph.node if "sel10" in n.output)
    if cast.op_type != "Cast" or reshape.op_type != "Reshape" or reshape.input[0] != "sel_f":
        raise RuntimeError("task036 pattern changed")
    source = cast.input[0]
    reshape.input[0] = source
    reshape.output[0] = "sel10_bool"
    cast.input[0] = "sel10_bool"
    cast.output[0] = "sel10"
    kept_info = [value for value in model.graph.value_info if value.name != "sel_f"]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_info)
    # Put the moved Cast immediately after the Reshape.
    nodes = [n for n in model.graph.node if n is not cast]
    index = nodes.index(reshape)
    nodes.insert(index + 1, cast)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    return model


def task056(model: onnx.ModelProto) -> onnx.ModelProto:
    cast = next(n for n in model.graph.node if "active_channels" in n.output)
    pad = next(n for n in model.graph.node if "output" in n.output)
    if cast.op_type != "Cast" or pad.op_type != "Pad" or pad.input[0] != "active_channels":
        raise RuntimeError("task056 pattern changed")
    # ONNX Pad does not admit BOOL, but UINT8 preserves {0,1} exactly and
    # halves the charged pre-Pad tensor relative to FLOAT16.
    next(a for a in cast.attribute if a.name == "to").i = TensorProto.UINT8
    model.graph.output[0].type.tensor_type.elem_type = TensorProto.UINT8
    return model


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(SOURCE) as archive:
        for task, fn in ((36, task036),):
            name = f"task{task:03d}.onnx"
            model = fn(onnx.load_model_from_string(archive.read(name)))
            onnx.checker.check_model(model, full_check=True)
            model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
            onnx.checker.check_model(model, full_check=True)
            onnx.save(model, OUTPUT / name)
            print(OUTPUT / name)
