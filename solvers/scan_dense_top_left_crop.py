#!/usr/bin/env python3
"""Find first-node Einsum graphs resembling dense coordinate crops.

This is a read-only triage tool.  It reports small Einsum outputs whose
initializer inputs contain a 30-wide coordinate axis, the pattern shared by
the exact task106/task214/task327 dense-selector rewrites.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "tmp_v207_pool"


def shape_map(model: onnx.ModelProto) -> dict[str, list[int | str]]:
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    values = [*inferred.graph.input, *inferred.graph.value_info, *inferred.graph.output]
    result: dict[str, list[int | str]] = {}
    for value in values:
        dims: list[int | str] = []
        for dim in value.type.tensor_type.shape.dim:
            if dim.HasField("dim_value"):
                dims.append(dim.dim_value)
            elif dim.HasField("dim_param"):
                dims.append(dim.dim_param)
            else:
                dims.append("?")
        result[value.name] = dims
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--all-nodes",
        action="store_true",
        help="scan every Einsum rather than only the first graph node",
    )
    args = parser.parse_args()
    for task in range(1, 401):
        path = BASELINE / f"task{task:03d}.onnx"
        model = onnx.load(path, load_external_data=False)
        initializers = {item.name: list(item.dims) for item in model.graph.initializer}
        shapes = shape_map(model)
        nodes = model.graph.node if args.all_nodes else model.graph.node[:1]
        for index, node in enumerate(nodes):
            if node.op_type != "Einsum":
                continue
            init_shapes = {name: initializers[name] for name in node.input if name in initializers}
            if not any(30 in dims for dims in init_shapes.values()):
                continue
            output_shape = shapes.get(node.output[0], [])
            numeric = [dim for dim in output_shape if isinstance(dim, int)]
            if not numeric or max(numeric) > 10:
                continue
            equation = next(
                (attr.s.decode() for attr in node.attribute if attr.name == "equation"), ""
            )
            print(
                f"task{task:03d} node={index} output={node.output[0]} shape={output_shape} "
                f"equation={equation!r} init_shapes={init_shapes}"
            )


if __name__ == "__main__":
    main()
