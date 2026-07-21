#!/usr/bin/env python3
"""Replace task009's 9-way Equal+Cast with compact integer OneHot.

The sampled logical grid uses 0 for inactive/background after UINT8 casting and
1..9 for marker colours.  UINT8 subtraction maps colours to OneHot indices
0..8, while zero wraps to 255 and therefore produces an all-zero OneHot row.
Keeping the old singleton channel as an extra Einsum dimension avoids a
Squeeze output.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v181_pool" / "task009.onnx"
OUTPUT = Path(__file__).resolve().parent / "task009.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    by_output = {name: node for node in nodes for name in node.output}

    equal = by_output["eq_b"]
    onehot_cast = by_output["onehot16"]
    grid_cast = by_output["cgrid_u8"]
    if equal.op_type != "Equal" or list(equal.input) != ["cgridV", "colorids"]:
        raise RuntimeError("unexpected task009 colour equality prefix")
    if onehot_cast.op_type != "Cast" or list(onehot_cast.input) != ["eq_b"]:
        raise RuntimeError("unexpected task009 onehot Cast")
    if grid_cast.op_type != "Cast" or list(grid_cast.input) != ["cgridV"]:
        raise RuntimeError("unexpected task009 cgrid UINT8 Cast")

    compact_prefix = [
        grid_cast,
        helper.make_node("Sub", ["cgrid_u8", "one_u8"], ["color_index_u8"]),
        helper.make_node(
            "Cast", ["color_index_u8"], ["color_index_i32"], to=TensorProto.INT32
        ),
        helper.make_node(
            "OneHot",
            ["color_index_i32", "depth9", "onehot_values"],
            ["onehot16"],
            axis=2,
        ),
    ]

    rebuilt = []
    for node in nodes:
        if node is equal:
            rebuilt.extend(compact_prefix)
            continue
        if node is onehot_cast or node is grid_cast:
            continue
        if "h_between" in node.output:
            equation = next(a for a in node.attribute if a.name == "equation")
            equation.s = b"nkcya,nkcyb,c,ax,xb->nkyx"
        elif "v_between" in node.output:
            equation = next(a for a in node.attribute if a.name == "equation")
            equation.s = b"nkcax,nkcbx,c,ay,yb->nkyx"
        rebuilt.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rebuilt)

    old_colorids = next(x for x in model.graph.initializer if x.name == "colorids")
    model.graph.initializer.remove(old_colorids)
    model.graph.initializer.extend(
        [
            numpy_helper.from_array(np.array(1, dtype=np.uint8), "one_u8"),
            numpy_helper.from_array(np.array(9, dtype=np.int32), "depth9"),
            numpy_helper.from_array(
                np.array([0.0, 1.0], dtype=np.float16), "onehot_values"
            ),
        ]
    )

    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
