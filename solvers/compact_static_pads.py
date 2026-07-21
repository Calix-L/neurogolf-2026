"""Use opset-18 Pad axes to omit zero-padded dimensions.

For a rank-r Pad whose full 2r-vector touches only a subset of axes, opset 18
accepts a compact 2k-vector plus k axes.  This is an exact graph rewrite and
reduces both constant parameters and, for non-initializer pads, tensor memory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


def compact(source: Path, output: Path) -> int:
    model = onnx.load(source)
    initializers = {item.name: item for item in model.graph.initializer}
    used = {name for node in model.graph.node for name in node.input}
    axes_names: dict[tuple[int, ...], str] = {}
    changed = 0

    for node in model.graph.node:
        if node.op_type != "Pad" or len(node.input) < 2 or len(node.input) >= 4:
            continue
        item = initializers.get(node.input[1])
        if item is None:
            continue
        pads = numpy_helper.to_array(item).astype(np.int64).reshape(-1)
        if len(pads) % 2:
            continue
        rank = len(pads) // 2
        axes = tuple(
            axis for axis in range(rank) if pads[axis] != 0 or pads[rank + axis] != 0
        )
        if not axes or len(axes) == rank:
            continue
        compact_pads = np.asarray(
            [pads[axis] for axis in axes] + [pads[rank + axis] for axis in axes],
            dtype=np.int64,
        )
        pad_name = f"compact_pads_{changed}"
        while pad_name in initializers:
            pad_name += "_"
        pad_item = numpy_helper.from_array(compact_pads, pad_name)
        model.graph.initializer.append(pad_item)
        initializers[pad_name] = pad_item

        axes_name = axes_names.get(axes)
        if axes_name is None:
            axes_name = "pad_axes_" + "_".join(map(str, axes))
            suffix = ""
            while axes_name + suffix in initializers:
                suffix += "_"
            axes_name += suffix
            axes_item = numpy_helper.from_array(np.asarray(axes, np.int64), axes_name)
            model.graph.initializer.append(axes_item)
            initializers[axes_name] = axes_item
            axes_names[axes] = axes_name

        while len(node.input) < 3:
            node.input.append("")
        node.input.append(axes_name)
        node.input[1] = pad_name
        changed += 1

    if not changed:
        return 0
    # Drop full pad vectors no longer referenced by any node.
    live = {name for node in model.graph.node for name in node.input}
    kept = [item for item in model.graph.initializer if item.name in live]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    for opset in model.opset_import:
        if opset.domain in ("", "ai.onnx"):
            opset.version = max(opset.version, 18)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output)
    return changed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(compact(args.source, args.output))


if __name__ == "__main__":
    main()
