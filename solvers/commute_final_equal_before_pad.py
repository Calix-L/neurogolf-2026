#!/usr/bin/env python3
"""Move a final palette Equal before an invalid-color spatial Pad.

Equal(Pad(colors, fill), palette) == Pad(Equal(colors, palette), false)
when ``fill`` is absent from ``palette``.  The rewritten Pad is the graph
output, so its activation is not charged by the competition scorer.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

from opt_common import fast_cost


def initializers(model: onnx.ModelProto) -> dict[str, np.ndarray]:
    return {item.name: numpy_helper.to_array(item) for item in model.graph.initializer}


def rewrite(model: onnx.ModelProto) -> onnx.ModelProto | None:
    if len(model.graph.output) != 1:
        return None
    output_name = model.graph.output[0].name
    producers = {name: node for node in model.graph.node for name in node.output if name}
    equal = producers.get(output_name)
    if equal is None or equal.op_type != "Equal" or len(equal.input) != 2:
        return None

    pad = None
    padded_input = None
    palette_input = None
    for index, name in enumerate(equal.input):
        candidate = producers.get(name)
        if candidate is not None and candidate.op_type == "Pad":
            pad = candidate
            padded_input = name
            palette_input = equal.input[1 - index]
            break
    if pad is None or padded_input is None or palette_input is None or len(pad.input) < 2:
        return None
    consumers = sum(name == padded_input for node in model.graph.node for name in node.input)
    if consumers != 1:
        return None

    values = initializers(model)
    palette = values.get(palette_input)
    if palette is None:
        return None
    fill = np.asarray(0, dtype=palette.dtype)
    if len(pad.input) >= 3 and pad.input[2]:
        fill_value = values.get(pad.input[2])
        if fill_value is None or fill_value.size != 1:
            return None
        fill = fill_value.reshape(())
    if np.any(palette == fill):
        return None

    core = pad.input[0]
    core_equal_name = output_name + "__core_onehot"
    new_equal = helper.make_node("Equal", [core, palette_input], [core_equal_name])
    new_pad = copy.deepcopy(pad)
    new_pad.input[0] = core_equal_name
    if len(new_pad.input) >= 3:
        new_pad.input[2] = ""
        while new_pad.input and not new_pad.input[-1]:
            del new_pad.input[-1]
    new_pad.output[:] = [output_name]

    nodes = list(model.graph.node)
    first = min(nodes.index(pad), nodes.index(equal))
    nodes = [node for node in nodes if node is not pad and node is not equal]
    nodes[first:first] = [new_equal, new_pad]
    del model.graph.node[:]
    model.graph.node.extend(nodes)

    used = {name for node in model.graph.node for name in node.input if name}
    kept = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    retained_vi = [item for item in model.graph.value_info if item.name != padded_input]
    del model.graph.value_info[:]
    model.graph.value_info.extend(retained_vi)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    wins: list[tuple[str, int, int]] = []
    failures: list[tuple[str, str]] = []
    for source in sorted(args.source.glob("task*.onnx")):
        try:
            original = source.read_bytes()
            candidate = rewrite(onnx.load_model_from_string(original))
            if candidate is None:
                continue
            updated = candidate.SerializeToString()
            before, after = fast_cost(original), fast_cost(updated)
            if before is None or after is None or after >= before:
                continue
            onnx.save(candidate, args.output / source.name)
            wins.append((source.name, before, after))
        except Exception as error:
            failures.append((source.name, f"{type(error).__name__}: {error}"))
    print(f"wins={len(wins)} failures={len(failures)}")
    for name, before, after in wins:
        print(f"{name} {before} -> {after}")
    for name, error in failures:
        print(f"FAIL {name} {error}")


if __name__ == "__main__":
    main()
