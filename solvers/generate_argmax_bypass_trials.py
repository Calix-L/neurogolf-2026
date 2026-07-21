#!/usr/bin/env python3
"""Generate isolated trials bypassing exclusive compare->Cast->ArgMax chains."""

from pathlib import Path

import onnx

from opt_common import topological_sort


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "solvers_argmax_bypass_trials"
COMPARISONS = {"Equal", "Greater", "GreaterOrEqual", "Less", "LessOrEqual"}


def prune(model: onnx.ModelProto) -> onnx.ModelProto:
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


def trials(source: Path):
    base = onnx.load(source)
    producer = {output: node for node in base.graph.node for output in node.output if output}
    consumers = {}
    for node in base.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    found = []
    for index, argmax in enumerate(base.graph.node):
        if argmax.op_type != "ArgMax":
            continue
        cast = producer.get(argmax.input[0])
        if cast is None or cast.op_type != "Cast" or len(consumers.get(cast.output[0], [])) != 1:
            continue
        comparison = producer.get(cast.input[0])
        if (comparison is None or comparison.op_type not in COMPARISONS or
                len(consumers.get(comparison.output[0], [])) != 1):
            continue
        model = onnx.ModelProto()
        model.CopyFrom(base)
        target = model.graph.node[index]
        target.input[0] = comparison.input[0]
        try:
            found.append((index, comparison.op_type, prune(model)))
        except (onnx.checker.ValidationError, onnx.shape_inference.InferenceError):
            continue
    return found


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(exist_ok=True)
    count = 0
    for source in sorted((ROOT / "tmp_v58").glob("task*.onnx")):
        task = int(source.stem[-3:])
        for trial, comparison, model in trials(source):
            output = OUTPUT_DIR / f"task{task:03d}_trial{trial:03d}_{comparison}.onnx"
            onnx.save(model, output)
            count += 1
    print("generated", count)
