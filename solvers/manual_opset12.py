#!/usr/bin/env python3
"""Conservatively move constant axes/split inputs back to opset-12 attrs."""

from pathlib import Path
import argparse
import zipfile

import onnx
from onnx import helper, numpy_helper

from opt_common import fast_cost
from downgrade_opset12 import prune


SOURCE = Path("submissions/submission_candidate_20260711_v26.zip")
OUTPUT = Path("solvers_manual_opset12")
TARGET = 12
AXES_OPS = {
    "ReduceL1", "ReduceL2", "ReduceLogSum", "ReduceLogSumExp",
    "ReduceMax", "ReduceMean", "ReduceMin", "ReduceProd", "ReduceSum",
    "ReduceSumSquare", "Squeeze", "Unsqueeze",
}
RISKY = {"Softmax", "LogSoftmax", "Resize"}


def convert(model: onnx.ModelProto, target: int) -> onnx.ModelProto:
    values = {x.name: numpy_helper.to_array(x) for x in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type in RISKY:
            raise RuntimeError("semantic-risk op")
        # Prove that an ONNX schema exists at the target version.
        onnx.defs.get_schema(node.op_type, target, node.domain or "")
        if node.op_type in AXES_OPS and len(node.input) >= 2 and node.input[1]:
            axes = values.get(node.input[1])
            if axes is None:
                raise RuntimeError("dynamic axes")
            node.input[:] = [node.input[0]]
            node.attribute.append(helper.make_attribute("axes", [int(x) for x in axes.reshape(-1)]))
        elif node.op_type == "Split" and len(node.input) >= 2 and node.input[1]:
            split = values.get(node.input[1])
            if split is None:
                raise RuntimeError("dynamic split")
            node.input[:] = [node.input[0]]
            node.attribute.append(helper.make_attribute("split", [int(x) for x in split.reshape(-1)]))
        elif node.op_type == "Pad":
            if len(node.input) > 3 and node.input[3]:
                raise RuntimeError("opset18 Pad axes input")
            if target <= 10 and len(node.input) >= 2:
                pads = values.get(node.input[1])
                if pads is None:
                    raise RuntimeError("dynamic pads")
                node.attribute.append(helper.make_attribute("pads", [int(x) for x in pads.reshape(-1)]))
                if len(node.input) >= 3 and node.input[2]:
                    value = values.get(node.input[2])
                    if value is None or value.size != 1:
                        raise RuntimeError("dynamic/non-scalar pad value")
                    node.attribute.append(helper.make_attribute("value", float(value.reshape(-1)[0])))
                node.input[:] = [node.input[0]]
        elif node.op_type == "Clip" and target <= 10 and len(node.input) >= 2:
            for i, attr_name in ((1, "min"), (2, "max")):
                if i >= len(node.input) or not node.input[i]:
                    continue
                value = values.get(node.input[i])
                if value is None or value.size != 1:
                    raise RuntimeError("dynamic/non-scalar Clip bound")
                node.attribute.append(helper.make_attribute(attr_name, float(value.reshape(-1)[0])))
            node.input[:] = [node.input[0]]
    default = next(op for op in model.opset_import if op.domain in ("", "ai.onnx"))
    default.version = target
    model = prune(model)
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=TARGET)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    kept = failed = nonwinning = 0
    with zipfile.ZipFile(SOURCE) as archive:
        for name in archive.namelist():
            raw = archive.read(name)
            model = onnx.load_model_from_string(raw)
            version = next(op.version for op in model.opset_import if op.domain in ("", "ai.onnx"))
            if version <= args.target:
                continue
            try:
                candidate = convert(model, args.target)
                data = candidate.SerializeToString()
                if fast_cost(data) >= fast_cost(raw):
                    nonwinning += 1
                    continue
                onnx.save(candidate, args.output / name)
                kept += 1
                print(name, version, "->", args.target, fast_cost(raw), "->", fast_cost(data))
            except Exception:
                failed += 1
    print({"kept": kept, "failed": failed, "nonwinning": nonwinning})
