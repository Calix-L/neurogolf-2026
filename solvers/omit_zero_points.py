#!/usr/bin/env python3
"""Omit optional quantization zero-points that equal exact defaults."""

from pathlib import Path
import zipfile

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

from opt_common import fast_cost
from downgrade_opset12 import prune


SOURCE = Path("submissions/submission_candidate_20260711_v29.zip")
OUTPUT = Path("solvers_omit_zero_points")


def trim(inputs) -> None:
    while inputs and not inputs[-1]:
        del inputs[-1]


def rewrite(model: onnx.ModelProto) -> tuple[onnx.ModelProto, list[str]]:
    values = {x.name: numpy_helper.to_array(x) for x in model.graph.initializer}
    changes = []
    for node in model.graph.node:
        positions = []
        if node.op_type in ("QuantizeLinear", "DequantizeLinear"):
            positions = [2]
        elif node.op_type in ("MatMulInteger", "ConvInteger"):
            positions = [2, 3]
        for i in positions:
            if i >= len(node.input) or not node.input[i]:
                continue
            value = values.get(node.input[i])
            if value is None or value.size != 1 or value.reshape(-1)[0] != 0:
                continue
            # QuantizeLinear without y_zero_point defaults specifically to
            # UINT8.  Preserve signed-output cases by retaining their zero.
            if node.op_type == "QuantizeLinear" and value.dtype != np.uint8:
                continue
            node.input[i] = ""
            changes.append(f"{node.op_type}.zero_point")
        trim(node.input)
    model = prune(model)
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    return model, changes


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    wins = failed = 0
    with zipfile.ZipFile(SOURCE) as archive:
        for name in archive.namelist():
            raw = archive.read(name)
            try:
                model, changes = rewrite(onnx.load_model_from_string(raw))
                if not changes:
                    continue
                data = model.SerializeToString()
                if fast_cost(data) >= fast_cost(raw):
                    continue
                onnx.save(model, OUTPUT / name)
                wins += 1
                print(name, fast_cost(raw), "->", fast_cost(data), sorted(set(changes)))
            except Exception:
                failed += 1
    print({"wins": wins, "failed": failed})
