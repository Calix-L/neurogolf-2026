#!/usr/bin/env python3
"""Compile a packed task015 artifact to one tied-operand Einsum."""

import argparse
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("artifact", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    a = torch.load(args.artifact, map_location="cpu", weights_only=True)
    p = np.zeros((10, 30), np.float32)
    p[:, :9] = a["p"].numpy()
    variant = a["variant"]
    operands = ["input", "packed", "packed", "packed", "packed", "packed"]
    equation = "nirc,ur,vc,it,ut,vt"
    if variant == "rowsum":
        operands += ["packed", "packed"]
        equation += ",ot,os"
    elif variant == "rowcube":
        operands += ["packed", "packed", "packed"]
        equation += ",ot,ot,ot"
    elif variant == "rowsquare":
        operands += ["packed", "packed"]
        equation += ",ot,ot"
    else:
        operands += ["packed"]
        equation += ",ot"
    operands += ["packed", "packed"]
    equation += ",uR,vC->noRC"
    node = helper.make_node("Einsum", operands, ["output"], equation=equation)
    graph = helper.make_graph(
        [node], "task015_packed300",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
        [numpy_helper.from_array(p, "packed")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    args.output.parent.mkdir(exist_ok=True)
    onnx.save(model, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
