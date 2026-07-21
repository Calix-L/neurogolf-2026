#!/usr/bin/env python3
"""Exact task008 renderer: compact rank-7 factors, final FP16 Einsum output."""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v86/task008.onnx"
OUT = Path(__file__).resolve().parent / "task008_cp_rows.onnx"


def main():
    m = onnx.load(SRC)
    wanted = {
        "redcrop", "redrow", "redbot", "redcol", "redrt", "tr", "tc",
        "cyanrow", "cyancol", "Hm1", "Wm1",
    }
    nodes = []
    for node in reversed(m.graph.node):
        if any(out in wanted for out in node.output):
            nodes.append(node)
            wanted.update(node.input)
    nodes.reverse()

    n = helper.make_node
    nodes += [
        n("Sub", ["redbot", "redrow"], ["rhm1"]),
        n("Add", ["rhm1", "i1"], ["rh"]),
        n("Sub", ["redrt", "redcol"], ["rwm1"]),
        n("Add", ["rwm1", "i1"], ["rw"]),
        n("Sub", ["i5", "rh"], ["red_pad_b"]),
        n("Sub", ["i5", "rw"], ["red_pad_r"]),
        n("Concat", ["i0", "i0", "red_pad_b", "red_pad_r"], ["red5_pads8"], axis=0),
        n("Cast", ["red5_pads8"], ["red5_pads"], to=TensorProto.INT64),
        n("Pad", ["redcrop", "red5_pads", "f0", "axes23"], ["red5f"]),
        n("Cast", ["red5f"], ["red5h"], to=TensorProto.FLOAT16),
        n("Squeeze", ["red5h", "axes01"], ["red2h"]),

        # Five translated red rows as column factors.
        n("Sub", ["i25", "tc"], ["red_c_right"]),
        n("Concat", ["tc", "red_c_right"], ["red_c_pads8"], axis=0),
        n("Cast", ["red_c_pads8"], ["red_c_pads"], to=TensorProto.INT64),
        n("Pad", ["red2h", "red_c_pads", "h0", "axis1"], ["red_cols"], mode="constant"),
        # Five one-hot translated rows as row factors.
        n("Sub", ["i25", "tr"], ["red_r_right"]),
        n("Concat", ["tr", "red_r_right"], ["red_r_pads8"], axis=0),
        n("Cast", ["red_r_pads8"], ["red_r_pads"], to=TensorProto.INT64),
        n("Pad", ["eye5", "red_r_pads", "h0", "axis1"], ["red_rows"], mode="constant"),

        # Actual-grid row and column masks, including background but excluding
        # the zero-padded 30x30 exterior.
        n("Add", ["Hm1", "i1"], ["H8"]),
        n("Add", ["Wm1", "i1"], ["W8"]),
        n("Cast", ["H8"], ["H64"], to=TensorProto.INT64),
        n("Cast", ["W8"], ["W64"], to=TensorProto.INT64),
        n("Slice", ["ones30", "z64", "H64", "axis0"], ["grid_r_short"]),
        n("Slice", ["ones30", "z64", "W64", "axis0"], ["grid_c_short"]),
        n("Sub", ["i30", "H8"], ["grid_r_right"]),
        n("Sub", ["i30", "W8"], ["grid_c_right"]),
        n("Concat", ["i0", "grid_r_right"], ["grid_r_pads8"], axis=0),
        n("Concat", ["i0", "grid_c_right"], ["grid_c_pads8"], axis=0),
        n("Cast", ["grid_r_pads8"], ["grid_r_pads"], to=TensorProto.INT64),
        n("Cast", ["grid_c_pads8"], ["grid_c_pads"], to=TensorProto.INT64),
        n("Pad", ["grid_r_short", "grid_r_pads", "h0", "axis0"], ["grid_r"]),
        n("Pad", ["grid_c_short", "grid_c_pads", "h0", "axis0"], ["grid_c"]),
        n("Unsqueeze", ["grid_r", "axis0"], ["grid_r2"]),
        n("Unsqueeze", ["grid_c", "axis0"], ["grid_c2"]),

        # The cyan magnet is always a 2x2 rectangle.
        n("Sub", ["i28", "cyanrow"], ["cyan_r_right"]),
        n("Sub", ["i28", "cyancol"], ["cyan_c_right"]),
        n("Concat", ["cyanrow", "cyan_r_right"], ["cyan_r_pads8"], axis=0),
        n("Concat", ["cyancol", "cyan_c_right"], ["cyan_c_pads8"], axis=0),
        n("Cast", ["cyan_r_pads8"], ["cyan_r_pads"], to=TensorProto.INT64),
        n("Cast", ["cyan_c_pads8"], ["cyan_c_pads"], to=TensorProto.INT64),
        n("Pad", ["ones2", "cyan_r_pads", "h0", "axis0"], ["cyan_r"]),
        n("Pad", ["ones2", "cyan_c_pads", "h0", "axis0"], ["cyan_c"]),
        n("Unsqueeze", ["cyan_r", "axis0"], ["cyan_r2"]),
        n("Unsqueeze", ["cyan_c", "axis0"], ["cyan_c2"]),

        n("Concat", ["grid_r2", "red_rows", "cyan_r2"], ["row_factors"], axis=0),
        n("Concat", ["grid_c2", "red_cols", "cyan_c2"], ["col_factors"], axis=0),
        n("Einsum", ["channel_factors", "row_factors", "col_factors"], ["output"],
          equation="bck,kr,kw->bcrw"),
    ]

    used = {x for node in nodes for x in node.input}
    inits = [x for x in m.graph.initializer if x.name in used]
    A = np.zeros((1, 10, 7), np.float16)
    A[0, 0, 0] = 1
    A[0, 0, 1:6] = -1
    A[0, 2, 1:6] = 1
    A[0, 0, 6] = -1
    A[0, 8, 6] = 1
    extras = {
        "i5": np.array([5], np.int8), "i25": np.array([25], np.int8),
        "i28": np.array([28], np.int8), "i30": np.array([30], np.int8),
        "f0": np.array(0, np.float32), "h0": np.array(0, np.float16),
        "axes23": np.array([2, 3], np.int64), "axes01": np.array([0, 1], np.int64),
        "axis0": np.array([0], np.int64), "axis1": np.array([1], np.int64),
        "z64": np.array([0], np.int64),
        "ones30": np.ones(30, np.float16), "ones2": np.ones(2, np.float16),
        "eye5": np.eye(5, dtype=np.float16), "channel_factors": A,
    }
    inits += [numpy_helper.from_array(v, k) for k, v in extras.items() if k in used]

    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])
    out = helper.make_tensor_value_info("output", TensorProto.FLOAT16, [1, 10, 30, 30])
    model = helper.make_model(helper.make_graph(nodes, "task008_cp_rows", [inp], [out], inits),
                              opset_imports=[helper.make_opsetid("", 18)], ir_version=8)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    shapes = {
        "redcrop": [1, 1, 2, 4], "red5f": [1, 1, 5, 5], "red5h": [1, 1, 5, 5],
        "red2h": [5, 5], "red_cols": [5, 30], "red_rows": [5, 30],
        "grid_r_short": [14], "grid_c_short": [9], "grid_r": [30], "grid_c": [30],
        "grid_r2": [1, 30], "grid_c2": [1, 30], "cyan_r": [30], "cyan_c": [30],
        "cyan_r2": [1, 30], "cyan_c2": [1, 30], "row_factors": [7, 30],
        "col_factors": [7, 30],
    }
    for vi in model.graph.value_info:
        if vi.name in shapes:
            dims = vi.type.tensor_type.shape.dim
            dims.clear()
            for size in shapes[vi.name]:
                dims.add().dim_value = size
    onnx.checker.check_model(model, full_check=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
