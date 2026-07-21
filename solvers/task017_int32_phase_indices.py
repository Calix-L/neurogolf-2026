#!/usr/bin/env python3
"""Use legal INT32 indices for task017's phase Scatter/Gather."""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "solvers_agent_task017_semantic_phase" / "task017_phase_merged_period.onnx"
OUTPUT = Path(__file__).resolve().parent / "task017_phase_merged_int32.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    found = 0
    for node in model.graph.node:
        if node.output and node.output[0] == "phases_i64":
            assert node.op_type == "Cast"
            attr = next(attr for attr in node.attribute if attr.name == "to")
            assert attr.i == onnx.TensorProto.INT64
            attr.i = onnx.TensorProto.INT32
            found += 1
    assert found == 1
    model.graph.name = "task017_phase_merged_int32"
    model.producer_name = "task017_phase_merged_int32"
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
