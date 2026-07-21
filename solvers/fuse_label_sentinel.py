#!/usr/bin/env python3
"""Encode outside-canvas sentinel 10 directly in a one-hot label Conv."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

from opt_common import fast_cost, topological_sort


ROOT = Path(__file__).resolve().parents[1]
CONFIG = {
    173: {
        "conv_output": "labf", "max_output": "oidx", "label_4d": "out4",
        "flat": "gf", "scatter_output": "outflat", "ten": "u10",
    },
    285: {
        "conv_output": "cf", "max_output": "fin", "label_4d": "out2d",
        "flat": "g", "scatter_output": "newg", "ten": "u810",
    },
}


def rewrite(model: onnx.ModelProto, task: int) -> onnx.ModelProto:
    cfg = CONFIG[task]
    conv = next(node for node in model.graph.node if cfg["conv_output"] in node.output)
    weight = next(item for item in model.graph.initializer if item.name == conv.input[1])
    values = numpy_helper.to_array(weight).astype(np.float32)
    values -= np.float32(10.0)
    weight.CopyFrom(numpy_helper.from_array(values, weight.name))
    bias_name = f"sentinel_bias_{task:03d}"
    model.graph.initializer.append(numpy_helper.from_array(np.array([10.0], np.float32), bias_name))
    conv.input.append(bias_name)

    max_node = next(node for node in model.graph.node if cfg["max_output"] in node.output)
    max_output = max_node.output[0]
    for node in model.graph.node:
        node.input[:] = [cfg["label_4d"] if name == max_output else name for name in node.input]

    normal_flat = f'{cfg["flat"]}_normal'
    for node in model.graph.node:
        for index, name in enumerate(node.input):
            keep_sentinel = (
                node.op_type == "ScatterElements" and index == 0 and
                cfg["scatter_output"] in node.output
            )
            if name == cfg["flat"] and not keep_sentinel:
                node.input[index] = normal_flat
    model.graph.node.append(
        onnx.helper.make_node("Mod", [cfg["flat"], cfg["ten"]], [normal_flat])
    )

    model = topological_sort(model)
    needed = {output.name for output in model.graph.output}
    live = []
    for node in reversed(model.graph.node):
        if any(output in needed for output in node.output if output):
            live.append(node)
            needed.update(name for name in node.input if name)
    live.reverse()
    del model.graph.node[:]
    model.graph.node.extend(live)
    retained = [item for item in model.graph.initializer if item.name in needed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(retained)
    produced = {output for node in live for output in node.output if output}
    retained_vi = [value for value in model.graph.value_info if value.name in produced]
    del model.graph.value_info[:]
    model.graph.value_info.extend(retained_vi)
    onnx.checker.check_model(model, full_check=True)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", type=int, choices=sorted(CONFIG))
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    source = args.source or ROOT / "tmp_v58" / f"task{args.task:03d}.onnx"
    outdir = ROOT / f"solvers_task{args.task:03d}_fused_label_sentinel"
    outdir.mkdir(exist_ok=True)
    output = outdir / f"task{args.task:03d}.onnx"
    onnx.save(rewrite(onnx.load(source), args.task), output)
    baseline = ROOT / "tmp_v58" / f"task{args.task:03d}.onnx"
    print(f"task{args.task:03d} {fast_cost(baseline.read_bytes())} -> {fast_cost(output.read_bytes())}")
