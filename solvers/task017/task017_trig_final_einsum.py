#!/usr/bin/env python3
"""Replace task017's 21x21 Add/Mod + 30x30 Pad renderer.

For integer residues, cos(2*pi*d/m) is 1 exactly at d == 0 (mod m),
and at most cos(2*pi/9) < 0.767 otherwise.  Therefore

    cos(row_phase + col_phase - channel_phase) - 0.875

has the same positive/non-positive one-hot decision as the original
Add -> Mod -> Pad -> Equal tail.  A final Einsum evaluates this trilinear
identity directly into the uncharged model output.  Zero-padded row/column
features keep the 21x21 support without materializing a 30x30 label tensor.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v267_exact_rolling" / "task017.onnx"
OUTDIR = ROOT / "solvers_agent_task017_semantic"
OUTPUT = OUTDIR / "task017_trig_final_einsum.onnx"


def tensor(name: str, value: np.ndarray) -> onnx.TensorProto:
    return numpy_helper.from_array(value, name=name)


def main() -> None:
    model = onnx.load(SOURCE)
    # Nodes 0..54 infer the repaired border and the modulus.  Replace only the
    # renderer beginning at the Cast of selected_mod_u8.
    kept = list(model.graph.node[:55])
    assert kept[-1].output[0] == "selected_mod_u8"
    assert any(n.output and n.output[0] == "filled_border" for n in kept)

    used_initializers = {
        name
        for node in kept
        for name in node.input
        if name
    }
    initializers = [
        init for init in model.graph.initializer if init.name in used_initializers
    ]

    f16 = np.float16
    initializers.extend([
        tensor("trig_one", np.array(1.0, dtype=f16)),
        tensor("trig_tau", np.array(2.0 * np.pi, dtype=f16)),
        tensor("trig_idx0", np.array(0, dtype=np.int64)),
        tensor("trig_unsqueeze_axes", np.array([0, 2], dtype=np.int64)),
        tensor("trig_ones21", np.ones((1, 21, 1), dtype=f16)),
        tensor("trig_pad_21_to_30", np.array([0, 9], dtype=np.int64)),
        tensor("trig_zero", np.array(0.0, dtype=f16)),
        # Output channel c represents residue c-1.  Channel zero is invalid and
        # is masked to exactly zero before the final contraction.
        # Channel zero uses sentinel residue 9, so the same k < modulus test
        # rejects it and all unavailable high colors.
        tensor("trig_channel_k", np.array([9, 0, 1, 2, 3, 4, 5, 6, 7, 8], dtype=f16)),
    ])

    # Feature order is [constant, cos(angle), sin(angle)].
    core = np.zeros((3, 3, 3), dtype=f16)
    core[0, 0, 0] = f16(-0.875)
    core[1, 1, 1] = f16(1.0)
    core[2, 2, 1] = f16(-1.0)
    core[2, 1, 2] = f16(1.0)
    core[1, 2, 2] = f16(1.0)
    initializers.append(tensor("trig_core", core))

    def node(op: str, inputs: list[str], output: str, **attrs):
        return helper.make_node(op, inputs, [output], name=output, **attrs)

    tail = [
        node("Cast", ["selected_mod_u8"], "trig_mod", to=TensorProto.FLOAT16),
        node("Cast", ["filled_border"], "trig_border", to=TensorProto.FLOAT16),
        node("Gather", ["trig_border", "trig_idx0"], "trig_b0", axis=0),
        # The old correction is 2*m-b0-1.  Trigonometric phase is periodic in
        # m, so drop the 2*m term before scaling; this is both smaller and more
        # numerically stable in FLOAT16.
        node("Add", ["trig_b0", "trig_one"], "trig_b0_plus_one"),
        node("Sub", ["trig_border", "trig_b0_plus_one"], "trig_row_values"),
        node("Div", ["trig_tau", "trig_mod"], "trig_scale"),
        node("Mul", ["trig_row_values", "trig_scale"], "trig_row_angle"),
        node("Mul", ["trig_border", "trig_scale"], "trig_col_angle"),
        node("Unsqueeze", ["trig_row_angle", "trig_unsqueeze_axes"], "trig_row_angle_3d"),
        node("Unsqueeze", ["trig_col_angle", "trig_unsqueeze_axes"], "trig_col_angle_3d"),
        node("Cos", ["trig_row_angle_3d"], "trig_row_cos"),
        node("Sin", ["trig_row_angle_3d"], "trig_row_sin"),
        node("Cos", ["trig_col_angle_3d"], "trig_col_cos"),
        node("Sin", ["trig_col_angle_3d"], "trig_col_sin"),
        node("Concat", ["trig_ones21", "trig_row_cos", "trig_row_sin"], "trig_row21", axis=2),
        node("Concat", ["trig_ones21", "trig_col_cos", "trig_col_sin"], "trig_col21", axis=2),
        node("Pad", ["trig_row21", "trig_pad_21_to_30", "trig_zero", "color_start"], "trig_row30"),
        node("Pad", ["trig_col21", "trig_pad_21_to_30", "trig_zero", "color_start"], "trig_col30"),
        node("Mul", ["trig_channel_k", "trig_scale"], "trig_channel_angle"),
        node("Unsqueeze", ["trig_channel_angle", "last_axis"], "trig_channel_angle_2d"),
        node("Cos", ["trig_channel_angle_2d"], "trig_channel_cos"),
        node("Sin", ["trig_channel_angle_2d"], "trig_channel_sin"),
        node("Less", ["trig_channel_k", "trig_mod"], "trig_channel_valid_bool"),
        node("Unsqueeze", ["trig_channel_valid_bool", "last_axis"], "trig_channel_valid_bool_2d"),
        node("Cast", ["trig_channel_valid_bool_2d"], "trig_channel_valid", to=TensorProto.FLOAT16),
        node("Mul", ["trig_channel_cos", "trig_channel_valid"], "trig_channel_cos_valid"),
        node("Mul", ["trig_channel_sin", "trig_channel_valid"], "trig_channel_sin_valid"),
        node("Concat", ["trig_channel_valid", "trig_channel_cos_valid", "trig_channel_sin_valid"], "trig_channel", axis=1),
        node("Einsum", ["trig_row30", "trig_col30", "trig_channel", "trig_core"],
             "output", equation="nra,ncb,kd,abd->nkrc"),
    ]

    graph = helper.make_graph(
        kept + tail,
        "task017_trig_final_einsum",
        list(model.graph.input),
        [helper.make_tensor_value_info("output", TensorProto.FLOAT16, [1, 10, 30, 30])],
        initializers,
    )
    candidate = helper.make_model(
        graph,
        producer_name="task017_semantic_recompile",
        opset_imports=[helper.make_opsetid("", 18)],
    )
    candidate.ir_version = 10
    candidate = onnx.shape_inference.infer_shapes(candidate, strict_mode=True)
    onnx.checker.check_model(candidate, full_check=True)
    onnx.save(candidate, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
