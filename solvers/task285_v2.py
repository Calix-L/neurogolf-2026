#!/usr/bin/env python3
"""Push task285's E Cast through Split and factor its beta branch."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "solvers_agent_task285_exact_post_v227" / "task285_small_integer_contractions.onnx"
OUT = Path(__file__).resolve().parent / "task285_split_cast_beta.onnx"


def main() -> None:
    model = onnx.load(SRC)
    rebuilt = []
    for node in model.graph.node:
        output = node.output[0] if node.output else ""

        if output == "E":
            # The four Split outputs below restore the original FLOAT16 names.
            continue

        if node.op_type == "Split" and node.input[0] == "E":
            clone = onnx.NodeProto()
            clone.CopyFrom(node)
            clone.input[0] = "task285_E_i8"
            narrow = ["task285_e0_i8", "task285_f0v_i8",
                      "task285_dxv_i8", "task285_dyv_i8"]
            wide = ["e0", "f0v", "dxv", "dyv"]
            clone.output[:] = narrow
            rebuilt.append(clone)
            for source, target in zip(narrow, wide):
                rebuilt.append(helper.make_node(
                    "Cast", [source], [target], to=TensorProto.FLOAT16,
                    name=f"task285_restore_{target}_f16",
                ))
            continue

        if output in ("bH", "bV"):
            continue

        if output == "beta":
            rebuilt.extend([
                helper.make_node(
                    "Where", ["ht3", "e3", "f3"], ["task285_beta_displacement"],
                    name="task285_select_beta_displacement",
                ),
                helper.make_node(
                    "Where", ["ht3", "B_H", "B_V"], ["task285_beta_coefficient"],
                    name="task285_select_beta_coefficient",
                ),
                helper.make_node(
                    "Mul", ["task285_beta_displacement", "task285_beta_coefficient"],
                    ["beta"], name="task285_exact_beta_product",
                ),
            ])
            continue

        rebuilt.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rebuilt)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
