#!/usr/bin/env python3
"""Build task196 variants with custom MaxPool radii per propagation step."""

import argparse
from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v118/task196.onnx"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--radii", required=True,
                        help="Comma-separated MaxPool radii, e.g. 1,2,2")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    radii = [int(x) for x in args.radii.split(",")]
    if not 1 <= len(radii) <= 5 or min(radii) < 1:
        raise ValueError(radii)

    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    less_i = next(i for i, n in enumerate(nodes) if n.output == ["green"])
    chain = nodes[:less_i]
    pools = [n for n in chain if n.op_type == "MaxPool"]
    final_pool = pools[len(radii) - 1].output[0]
    for node, radius in zip(pools, radii):
        for attr in node.attribute:
            if attr.name == "kernel_shape":
                attr.ints[:] = [2 * radius + 1, 2 * radius + 1]
            elif attr.name == "pads":
                attr.ints[:] = [radius, radius, radius, radius]

    nodes[less_i].input[0] = final_pool
    kept = []
    for node in chain:
        kept.append(node)
        if final_pool in node.output:
            break
    kept.extend(nodes[less_i:])
    del model.graph.node[:]
    model.graph.node.extend(kept)
    del model.graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
