#!/usr/bin/env python3
"""Fuse exclusive two-input floating Add followed by division by two into Mean."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]


def rewrite(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    nodes = list(model.graph.node)
    producer = {o: n for n in nodes for o in n.output if o}
    consumers = {}
    for node in nodes:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    initializers = {x.name: numpy_helper.to_array(x) for x in model.graph.initializer}
    fused = 0
    for node in list(nodes):
        if node.op_type != "Div" or node.input[1] not in initializers:
            continue
        divisor = initializers[node.input[1]]
        add = producer.get(node.input[0])
        if (divisor.size != 1 or float(divisor.reshape(-1)[0]) != 2.0 or
                add is None or add.op_type != "Add" or
                len(consumers.get(node.input[0], [])) != 1):
            continue
        nodes[nodes.index(node)] = helper.make_node(
            "Mean", list(add.input), list(node.output), name=node.name
        )
        fused += 1

    needed = {x.name for x in model.graph.output}
    live = []
    for node in reversed(nodes):
        if any(o in needed for o in node.output if o):
            live.append(node)
            needed.update(i for i in node.input if i)
    live.reverse()
    del model.graph.node[:]
    model.graph.node.extend(live)
    kept = [x for x in model.graph.initializer if x.name in needed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    produced = {o for node in live for o in node.output if o}
    kept_vi = [x for x in model.graph.value_info if x.name in produced]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)
    onnx.checker.check_model(model, full_check=True)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model, fused


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", type=int)
    args = parser.parse_args()
    source = ROOT / "tmp_v58" / f"task{args.task:03d}.onnx"
    outdir = ROOT / f"solvers_task{args.task:03d}_mean_fusion"
    outdir.mkdir(parents=True, exist_ok=True)
    model, count = rewrite(onnx.load(source))
    output = outdir / f"task{args.task:03d}.onnx"
    onnx.save(model, output)
    print(output, "fused", count)
