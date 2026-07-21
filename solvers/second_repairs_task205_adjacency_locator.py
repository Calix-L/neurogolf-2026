#!/usr/bin/env python3
"""Repair task205 using dominant-color adjacency to locate the solid box."""
from pathlib import Path
import argparse
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets/zealous9230_neurogolf7300/submission7300+/task205.onnx"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, default=10)
    parser.add_argument("--output", default="task205_adjacency_locator.onnx")
    args = parser.parse_args()
    out = Path(__file__).resolve().parent / args.output
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    coords = np.asarray([[i, i + 1] for i in range(29)], np.int64)
    sparse_adj = helper.make_sparse_tensor(
        numpy_helper.from_array(np.ones(29, np.float32), name="adj_values"),
        numpy_helper.from_array(coords), [30, 30])
    assert nodes[0].op_type == "Einsum" and "counts" in nodes[0].output
    nodes[0:1] = [
        helper.make_node("Einsum", ["input", "input", "adj"], ["hpair"],
                         equation="bkrc,bkrd,cd->bk"),
        helper.make_node("Einsum", ["input", "input", "adj"], ["vpair"],
                         equation="bkrc,bksc,rs->bk"),
        helper.make_node("Sum", ["hpair", "vpair"], ["counts"]),
    ]
    nodes.insert(0, helper.make_node("Constant", [], ["adj"], sparse_value=sparse_adj))
    poolr = next(node for node in nodes if "poolr" in node.output)
    poolc = next(node for node in nodes if "poolc" in node.output)
    poolr.input[0] = "rfeature"
    poolc.input[0] = "cfeature"
    r_index = nodes.index(poolr)
    nodes[r_index:r_index] = [
        helper.make_node("Einsum", ["input", "input", "bF", "adj"], ["radj"],
                         equation="bkrc,bkrd,bxk,cd->bxr"),
        helper.make_node("Mul", ["radj", "alpha"], ["radj_scaled"]),
        helper.make_node("Add", ["rproj", "radj_scaled"], ["rfeature"]),
    ]
    c_index = nodes.index(poolc)
    nodes[c_index:c_index] = [
        helper.make_node("Einsum", ["input", "input", "bF", "adj"], ["cadj"],
                         equation="bkrc,bksc,bxk,rs->bxc"),
        helper.make_node("Mul", ["cadj", "alpha"], ["cadj_scaled"]),
        helper.make_node("Add", ["cproj", "cadj_scaled"], ["cfeature"]),
    ]
    col_hit = next(node for node in nodes if "colHit" in node.output)
    hit_index = nodes.index(col_hit)
    nodes[hit_index:hit_index + 1] = [
        helper.make_node("ReduceMax", ["colCnt"], ["colMax"], keepdims=0),
        helper.make_node("Sub", ["colMax", "half"], ["colThreshold"]),
        helper.make_node("Greater", ["colCnt", "colThreshold"], ["colHit"]),
    ]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.extend([
        numpy_helper.from_array(np.asarray(args.alpha, np.float32), name="alpha"),
        numpy_helper.from_array(np.asarray(0.5, np.float32), name="half"),
    ])
    onnx.checker.check_model(model)
    onnx.save(model, out)
    print(out)


if __name__ == "__main__":
    main()
