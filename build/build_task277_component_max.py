#!/usr/bin/env python3
"""Repair task277 by coloring every non-maximum component red."""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "external" / "neurogolf7300" / "submission7300+" / "task277.onnx"
OUT_DIR = ROOT / "solvers_agent_task277_repair"
OUT = OUT_DIR / "task277.onnx"


def main():
    model = onnx.load(SOURCE)
    nodes = model.graph.node
    assert nodes[17].op_type == "ReduceMin"
    assert nodes[18].op_type == "Equal"
    assert nodes[21].op_type == "Xor"

    # Two intact copies have the same maximum size.  Removing a used column
    # makes every connected fragment of the shortened copy strictly smaller.
    nodes[17].op_type = "ReduceMax"
    nodes[17].input[0] = "fg_sizes"
    nodes[17].output[0] = "max_size"
    nodes[18].input[1] = "max_size"
    nodes[18].output[0] = "blue_flat"
    nodes[19].input[0] = "blue_flat"
    nodes[19].output[0] = "blue_b"
    nodes[21].input[:] = ["fg", "blue_b"]
    nodes[21].output[0] = "red_b"
    nodes[22].input[:] = ["bg_b", "blue_b", "red_b"]

    # The source deliberately makes background label 0 very large so that a
    # ReduceMin ignores it.  Slice that entry away before taking the maximum.
    nodes.insert(17, onnx.helper.make_node(
        "Slice", ["counts", "count_start", "count_end", "axis0"], ["fg_sizes"]
    ))
    model.graph.initializer.extend([
        onnx.helper.make_tensor("count_start", onnx.TensorProto.INT64, [1], [1]),
        onnx.helper.make_tensor("count_end", onnx.TensorProto.INT64, [1], [101]),
    ])

    del model.graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
