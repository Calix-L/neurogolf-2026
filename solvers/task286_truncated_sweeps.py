#!/usr/bin/env python3
"""Build fixed-distribution task286 variants by truncating vertical sweeps.

The deployed graph keeps each maze row as a UINT32 bitset.  At selected
completed sweep boundaries, this script wires the latest state of each row
directly into the existing unpack/output tail and prunes the unused suffix.
"""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v125_probe" / "task286.onnx"
HERE = Path(__file__).resolve().parent

# Node indices immediately after completed alternating row sweeps.
CUTOFFS = (
    1035, 1503, 1900, 2264,
    2275, 2286, 2288, 2290, 2295, 2303, 2305, 2307, 2309, 2317, 2319,
    2321, 2322, 2324, 2326, 2337, 2339, 2341, 2343, 2357, 2365, 2379,
)


def latest_rows(nodes, cutoff):
    row_masks = {f"v{18 + row}": row for row in range(25)}
    latest = {}
    for index, node in enumerate(nodes):
        if index > cutoff or node.op_type != "BitwiseAnd" or not node.output:
            continue
        matched = [row_masks[name] for name in node.input if name in row_masks]
        if matched:
            latest[matched[0]] = node.output[0]
    if set(latest) != set(range(25)):
        raise RuntimeError(f"cutoff {cutoff}: missing rows {set(range(25)) - set(latest)}")
    return [latest[row] for row in range(25)]


def prune(model):
    producer = {out: node for node in model.graph.node for out in node.output if out}
    needed_values = {out.name for out in model.graph.output}
    needed_nodes = set()
    stack = list(needed_values)
    while stack:
        value = stack.pop()
        node = producer.get(value)
        if node is None or id(node) in needed_nodes:
            continue
        needed_nodes.add(id(node))
        stack.extend(name for name in node.input if name)
    kept = [node for node in model.graph.node if id(node) in needed_nodes]
    del model.graph.node[:]
    model.graph.node.extend(kept)
    used = {name for node in kept for name in node.input}
    inits = [tensor for tensor in model.graph.initializer if tensor.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(inits)
    del model.graph.value_info[:]


def main():
    HERE.mkdir(exist_ok=True)
    for cutoff in CUTOFFS:
        model = onnx.load(SOURCE)
        nodes = list(model.graph.node)
        final_concat = nodes[2380]
        assert final_concat.op_type == "Concat" and final_concat.output[0] == "v4676"
        final_concat.input[:] = latest_rows(nodes, cutoff)
        prune(model)
        onnx.checker.check_model(model, full_check=True)
        target = HERE / f"task286_sweep_cut{cutoff}.onnx"
        onnx.save(model, target)
        print(target, len(model.graph.node), len(model.graph.initializer))


if __name__ == "__main__":
    main()
