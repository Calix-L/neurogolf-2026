#!/usr/bin/env python3
"""Fuse single-use And(mask, Not(x)) into Where(x, false, mask)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

from opt_common import fast_cost


def rewrite(model: onnx.ModelProto):
    nodes = list(model.graph.node)
    consumers = {}
    for node in nodes:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    replacements, removed, changed = {}, set(), 0
    false_name = "fused_not_and_false"
    for index, node in enumerate(nodes):
        if node.op_type != "Not" or len(node.input) != 1 or len(node.output) != 1:
            continue
        users = consumers.get(node.output[0], [])
        if len(users) != 1 or users[0].op_type != "And" or len(users[0].input) != 2:
            continue
        and_node = users[0]
        and_index = nodes.index(and_node)
        other = and_node.input[1] if and_node.input[0] == node.output[0] else and_node.input[0]
        replacements[and_index] = [
            helper.make_node("Where", [node.input[0], false_name, other],
                             list(and_node.output), name=f"fused_not_and_{changed}")
        ]
        removed.update({index, and_index})
        changed += 1
    if not changed:
        return model, 0
    rebuilt = []
    for index, node in enumerate(nodes):
        rebuilt.extend(replacements.get(index, []))
        if index not in removed:
            rebuilt.append(node)
    del model.graph.node[:]
    model.graph.node.extend(rebuilt)
    model.graph.initializer.append(numpy_helper.from_array(np.asarray(False, np.bool_), false_name))
    dead = {nodes[index].output[0] for index in removed if nodes[index].output}
    kept_vi = [item for item in model.graph.value_info if item.name not in dead]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model, changed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for source in sorted(args.source.glob("task*.onnx")):
        raw = source.read_bytes()
        try:
            model, changed = rewrite(onnx.load_model_from_string(raw))
        except Exception as error:
            print("FAIL", source.name, type(error).__name__, error)
            continue
        if not changed:
            continue
        updated = model.SerializeToString()
        before, after = fast_cost(raw), fast_cost(updated)
        print(source.name, before, after, changed)
        if after < before:
            onnx.save(model, args.output / source.name)


if __name__ == "__main__":
    main()
