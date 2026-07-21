#!/usr/bin/env python3
"""Narrow task131's ScatterND coordinates from int64 to int32."""

from pathlib import Path

import onnx
from onnx import TensorProto, shape_inference


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "tmp_v205_pool" / "task131.onnx"
OUT = Path(__file__).resolve().parent / "task131_i32_scatter.onnx"


def main() -> None:
    model = onnx.load(BASE)
    found = False
    for node in model.graph.node:
        if node.op_type == "Cast" and list(node.output) == ["sidx"]:
            for attr in node.attribute:
                if attr.name == "to":
                    attr.i = TensorProto.INT32
                    found = True
    if not found:
        raise RuntimeError("sidx Cast not found")
    for index in range(len(model.graph.value_info) - 1, -1, -1):
        if model.graph.value_info[index].name == "sidx":
            del model.graph.value_info[index]
    model = shape_inference.infer_shapes(model)
    model.producer_name = "codex-task131-i32-scatter"
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
