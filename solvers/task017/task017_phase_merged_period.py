#!/usr/bin/env python3
"""Shrink task017 period detection by merging symmetric borders first.

The generated pattern is symmetric under row/column exchange, so its top and
left borders have the same phase sequence.  Cutouts only replace cells by zero.
Their elementwise Max is therefore a lossless repaired phase observation for
the existing mismatch test.  Testing that one 21-vector halves all six
candidate pair tensors and removes the concatenated 42-vector.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "solvers_agent_task017_semantic" / "task017_trig_final_einsum.onnx"
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "task017_phase_merged_period.onnx")
    args = parser.parse_args()
    if not 1 <= args.pairs <= 10:
        raise SystemExit("--pairs must be in [1, 10]")
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    assert [n.op_type for n in nodes[6:18]] == [
        "Concat", "Gather", "Gather", "Equal", "Mul", "Where",
        "ReduceMax", "ArgMin", "Squeeze", "Cast", "Add", "Max",
    ]

    replacement = [
        helper.make_node("Max", ["top_flat", "left_flat"], ["phase_observed"],
                         name="phase_observed"),
        helper.make_node("Gather", ["phase_observed", "pair_left"], ["pair_a"],
                         name="pair_a", axis=2),
        helper.make_node("Gather", ["phase_observed", "pair_right"], ["pair_b"],
                         name="pair_b", axis=2),
        helper.make_node("Equal", ["pair_a", "pair_b"], ["pair_eq"], name="pair_eq"),
        helper.make_node("Mul", ["pair_a", "pair_b"], ["pair_product"], name="pair_product"),
        helper.make_node("Where", ["pair_eq", "zero_u8", "pair_product"],
                         ["mismatch_values"], name="mismatch_values"),
        helper.make_node("ReduceMax", ["mismatch_values", "last_axis"],
                         ["period_mismatch"], name="period_mismatch", keepdims=0),
        helper.make_node("ArgMin", ["period_mismatch"], ["length_id_2d"],
                         name="length_id_2d", axis=2, keepdims=0),
        helper.make_node("Squeeze", ["length_id_2d"], ["length_id"], name="length_id"),
        helper.make_node("Cast", ["length_id"], ["length_id_i8"],
                         name="length_id_i8", to=onnx.TensorProto.INT8),
        helper.make_node("Add", ["length_id_i8", "four_i8"], ["length_i8"],
                         name="length_i8"),
    ]

    inits = []
    for init in model.graph.initializer:
        if init.name == "pair_left":
            inits.append(numpy_helper.from_array(np.arange(args.pairs, dtype=np.int64), "pair_left"))
        elif init.name == "pair_right":
            right = np.stack([np.arange(args.pairs, dtype=np.int64) + shift
                              for shift in range(4, 10)])
            inits.append(numpy_helper.from_array(right, "pair_right"))
        else:
            inits.append(init)

    graph = helper.make_graph(nodes[:6] + replacement + nodes[18:],
                              "task017_phase_merged_period",
                              list(model.graph.input), list(model.graph.output), inits)
    candidate = helper.make_model(graph, producer_name="task017_phase_merged_period",
                                  opset_imports=list(model.opset_import))
    candidate.ir_version = model.ir_version
    candidate = onnx.shape_inference.infer_shapes(candidate, strict_mode=True)
    onnx.checker.check_model(candidate, full_check=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(candidate, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
