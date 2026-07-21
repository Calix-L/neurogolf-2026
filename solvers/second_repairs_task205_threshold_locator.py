#!/usr/bin/env python3
"""Repair task205's rectangle locator by thresholding dominant-color counts."""
from pathlib import Path
import argparse
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets/zealous9230_neurogolf7300/submission7300+/task205.onnx"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=4.5)
    parser.add_argument("--boost", type=float, default=10.0)
    parser.add_argument("--output", default="task205_threshold_locator.onnx")
    args = parser.parse_args()
    out = Path(__file__).resolve().parent / args.output
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    assert nodes[5].op_type == "Einsum" and nodes[6].op_type == "AveragePool"
    assert nodes[10].op_type == "Einsum" and nodes[11].op_type == "AveragePool"
    nodes[6].input[0] = "rboosted"
    nodes[11].input[0] = "cboosted"
    nodes.insert(6, helper.make_node("Greater", ["rproj", "count_threshold"], ["rhit"]))
    nodes.insert(7, helper.make_node("Cast", ["rhit"], ["rstrong"], to=onnx.TensorProto.FLOAT))
    nodes.insert(8, helper.make_node("Mul", ["rstrong", "boost"], ["rbonus"]))
    nodes.insert(9, helper.make_node("Add", ["rproj", "rbonus"], ["rboosted"]))
    # Original col nodes moved by two positions.
    col_einsum_index = next(i for i, node in enumerate(nodes) if "cproj" in node.output)
    nodes.insert(col_einsum_index + 1,
                 helper.make_node("Greater", ["cproj", "count_threshold"], ["chit"]))
    nodes.insert(col_einsum_index + 2,
                 helper.make_node("Cast", ["chit"], ["cstrong"], to=onnx.TensorProto.FLOAT))
    nodes.insert(col_einsum_index + 3,
                 helper.make_node("Mul", ["cstrong", "boost"], ["cbonus"]))
    nodes.insert(col_einsum_index + 4,
                 helper.make_node("Add", ["cproj", "cbonus"], ["cboosted"]))
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.append(numpy_helper.from_array(
        np.asarray(args.threshold, np.float32), name="count_threshold"))
    model.graph.initializer.append(numpy_helper.from_array(
        np.asarray(args.boost, np.float32), name="boost"))
    onnx.checker.check_model(model)
    onnx.save(model, out)
    print(out)


if __name__ == "__main__":
    main()
