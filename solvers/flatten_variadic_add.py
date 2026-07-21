#!/usr/bin/env python3
"""Flatten exclusive integer Add trees into variadic Sum nodes."""

import argparse
from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]


def rewrite(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    value_type = {
        x.name: x.type.tensor_type.elem_type
        for x in list(inferred.graph.input) + list(inferred.graph.value_info) +
        list(inferred.graph.output)
    }
    float_types = {
        onnx.TensorProto.FLOAT16, onnx.TensorProto.FLOAT,
        onnx.TensorProto.DOUBLE, onnx.TensorProto.BFLOAT16,
    }
    nodes = list(model.graph.node)
    producer = {o: n for n in nodes for o in n.output if o}
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in nodes:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    flattened = 0

    for node in list(nodes):
        if node.op_type != "Add" or value_type.get(node.output[0]) not in float_types:
            continue

        def leaves(name: str) -> list[str]:
            nonlocal flattened
            parent = producer.get(name)
            if (parent is None or parent.op_type != "Add" or
                    value_type.get(parent.output[0]) not in float_types or
                    len(consumers.get(name, [])) != 1):
                return [name]
            flattened += 1
            result = []
            for item in parent.input:
                result.extend(leaves(item))
            return result

        inputs = []
        before = flattened
        for name in node.input:
            inputs.extend(leaves(name))
        if flattened > before:
            nodes[nodes.index(node)] = helper.make_node(
                "Sum", inputs, list(node.output), name=node.name
            )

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
    return model, flattened


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", type=int)
    args = parser.parse_args()
    source = ROOT / "tmp_v58" / f"task{args.task:03d}.onnx"
    outdir = ROOT / f"solvers_task{args.task:03d}_variadic_add"
    outdir.mkdir(parents=True, exist_ok=True)
    model, count = rewrite(onnx.load(source))
    output = outdir / f"task{args.task:03d}.onnx"
    onnx.save(model, output)
    print(output, "flattened", count)
