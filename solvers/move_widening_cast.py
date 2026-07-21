#!/usr/bin/env python3
"""Commute widening Cast nodes past shape-only operators."""

from pathlib import Path
import zipfile

import onnx


SOURCE = Path("submissions/submission_candidate_20260711_v21.zip")
OUTPUT = Path("solvers_move_widening_cast")
TASK_OUTPUTS = {
    80: ("safe_name_89",),
    91: ("pad_h64", "pad_w64"),
    165: ("srow_i64",),
    368: ("patchf",),
}


def rewrite(model: onnx.ModelProto, cast_outputs: tuple[str, ...]) -> onnx.ModelProto:
    for mid in cast_outputs:
        cast = next(n for n in model.graph.node if mid in n.output)
        uses = [n for n in model.graph.node if mid in n.input]
        if cast.op_type != "Cast" or len(uses) != 1 or uses[0].op_type not in {
            "Reshape", "Transpose", "Squeeze", "Unsqueeze", "Flatten", "Gather"
        }:
            raise RuntimeError(f"unexpected pattern for {mid}")
        shape = uses[0]
        if shape.input[0] != mid:
            raise RuntimeError(f"{mid} is not the data input of {shape.op_type}")
        final = shape.output[0]
        narrow_final = final + "__narrow"
        shape.input[0] = cast.input[0]
        shape.output[0] = narrow_final
        cast.input[0] = narrow_final
        cast.output[0] = final
        nodes = [n for n in model.graph.node if n is not cast]
        index = nodes.index(shape)
        nodes.insert(index + 1, cast)
        del model.graph.node[:]
        model.graph.node.extend(nodes)

    stale = set(cast_outputs)
    kept = [value for value in model.graph.value_info if value.name not in stale]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept)
    onnx.checker.check_model(model, full_check=True)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(SOURCE) as archive:
        for task, outputs in TASK_OUTPUTS.items():
            name = f"task{task:03d}.onnx"
            model = onnx.load_model_from_string(archive.read(name))
            onnx.save(rewrite(model, outputs), OUTPUT / name)
            print(OUTPUT / name)
