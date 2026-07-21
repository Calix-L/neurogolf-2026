#!/usr/bin/env python3
"""Evaluate task017 trig features on the 9-entry phase palette before Gather."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "solvers_agent_task017_shared_phase" / "task017_shared_spatial_phase.onnx"
OUTPUT = Path(__file__).resolve().parent / "task017_palette_trig.onnx"


def n(op, inputs, output, **attrs):
    return helper.make_node(op, inputs, [output], name=output, **attrs)


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)

    # Preserve inference through length_i8, then make the Mod itself INT32 so
    # Scatter/Gather no longer need a 21-element Cast output.
    prefix = nodes[:17]
    phase = [
        n("Cast", ["length_i8"], "length_i32", to=TensorProto.INT32),
        n("Mod", ["positions", "length_i32"], "phases_i64"),
        nodes[19],  # phase_updates
        nodes[20],  # phase_palette
    ]
    middle = nodes[22:56]

    trig = [
        nodes[56],  # selected modulus -> FLOAT16
        n("Cast", ["phase_palette"], "trig_palette", to=TensorProto.FLOAT16),
        n("Gather", ["phase_palette", "trig_idx0"], "trig_b0_u8", axis=0),
        n("Cast", ["trig_b0_u8"], "trig_b0", to=TensorProto.FLOAT16),
        n("Add", ["trig_b0", "trig_one"], "trig_b0_plus_one"),
        n("Div", ["trig_tau", "trig_mod"], "trig_scale"),
        n("Mul", ["trig_palette", "trig_scale"], "trig_palette_angle"),
        n("Unsqueeze", ["trig_palette_angle", "trig_unsqueeze_axes"],
          "trig_palette_angle_3d"),
        n("Cos", ["trig_palette_angle_3d"], "trig_palette_cos"),
        n("Sin", ["trig_palette_angle_3d"], "trig_palette_sin"),
        n("Concat", ["trig_ones9", "trig_palette_cos", "trig_palette_sin"],
          "trig_palette_features", axis=2),
        n("Gather", ["trig_palette_features", "phases_i64"], "trig_col21", axis=1),
        n("Pad", ["trig_col21", "trig_pad_21_to_30", "trig_zero", "color_start"],
          "trig_col30"),
    ]
    suffix = nodes[67:]
    rebuilt = prefix + phase + middle + trig + suffix

    inits = []
    for init in model.graph.initializer:
        if init.name == "positions":
            inits.append(numpy_helper.from_array(np.arange(21, dtype=np.int32), "positions"))
        elif init.name == "trig_ones21":
            inits.append(numpy_helper.from_array(
                np.ones((1, 9, 1), dtype=np.float16), "trig_ones9"))
        else:
            inits.append(init)
    used = {value for node in rebuilt for value in node.input if value}
    inits = [init for init in inits if init.name in used]

    graph = helper.make_graph(rebuilt, "task017_palette_trig",
                              list(model.graph.input), list(model.graph.output), inits)
    candidate = helper.make_model(graph, producer_name="task017_palette_trig",
                                  opset_imports=list(model.opset_import))
    candidate.ir_version = model.ir_version
    candidate = onnx.shape_inference.infer_shapes(candidate, strict_mode=True)
    onnx.checker.check_model(candidate, full_check=True)
    onnx.save(candidate, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
