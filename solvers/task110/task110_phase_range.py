#!/usr/bin/env python3
"""Check task110 residue consistency directly on its nine phase outputs."""

from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v98/task110.onnx"
OUTPUT = HERE / "task110_phase_range.onnx"


def clone_pool(source, input_name, output_name, name):
    node = onnx.NodeProto()
    node.CopyFrom(source)
    node.input[0] = input_name
    node.output[0] = output_name
    node.name = name
    return node


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    pool_by_period = {
        period: next(node for node in graph.node
                     if node.output and node.output[0] == f"vts{period}")
        for period in (5, 6, 7, 8)
    }
    rebuilt = []
    for node in graph.node:
        out = node.output[0]
        if out == "scmp":
            rebuilt.append(node)
            # Background was mapped to 10 in scmp.  Therefore 10-scmp is zero
            # for background and 10-label for every live label 1..9.
            rebuilt.append(helper.make_node(
                "Sub", ["ten", "scmp"], ["strip_inverse"],
                name="phase_inverse_labels"))
            continue
        if out.startswith("ret") and out[3:] in {"5", "6", "7", "8"}:
            # The 30-row Gather is no longer needed.
            continue
        if out.startswith("bad") and out[3:] in {"5", "6", "7", "8"}:
            period = int(out[3:])
            inverse_max = f"invmax{period}"
            phase_span = f"phase_span{period}"
            rebuilt.extend([
                clone_pool(pool_by_period[period], "strip_inverse", inverse_max,
                           f"inverse_phase_pool_{period}"),
                helper.make_node("Add", [f"vts{period}", inverse_max],
                                 [phase_span], name=f"phase_span_{period}"),
                # max(label) + max(10-label) > 10 iff max(label)>min(label).
                helper.make_node("Greater", [phase_span, "ten"], [out],
                                 name=f"inconsistent_phase_{period}"),
            ])
            continue
        rebuilt.append(node)

    del graph.node[:]
    graph.node.extend(rebuilt)
    used = {name for node in graph.node for name in node.input}
    kept = [tensor for tensor in graph.initializer if tensor.name in used]
    del graph.initializer[:]
    graph.initializer.extend(kept)
    del graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    HERE.mkdir(exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
