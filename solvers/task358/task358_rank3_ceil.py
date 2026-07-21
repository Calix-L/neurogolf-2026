#!/usr/bin/env python3
"""Build a compact exact solver for ARC-GEN task e21d9049 (task358).

The cross arms contain either three or four colored cells.  A signed channel
projection maps an ordinary input row/column into (-1, 0), the long arm into
(0, 1), and padding into exactly zero.  Ceil therefore produces the long-arm
selector directly as FLOAT, avoiding a BOOL selector plus FLOAT cast.  Keeping
the two extracted color sequences rank-3 also lets the 1-D QLinearConv tilers
feed a batched QLinearMatMul without the four former Reshape tensors.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
OUT = HERE / "task358_rank3_ceil.onnx"


def init(name: str, value, dtype=None):
    arr = np.asarray(value, dtype=dtype)
    return numpy_helper.from_array(arr, name=name)


def main() -> None:
    nodes = [
        # [1,30,1] rows and [1,1,30] columns.  For generated widths 10..20
        # (height is width or width+1), the chosen weights give:
        #   background/short-arm: -0.84 .. -0.11
        #   long arm:              0.03 ..  0.76
        #   padded coordinate:     0 exactly.
        helper.make_node("Einsum", ["input", "wgrid"], ["crow"],
                         equation="nkrc,kq->nrq"),
        helper.make_node("Einsum", ["input", "wgrid"], ["ccol"],
                         equation="nkrc,kq->nqc"),
        helper.make_node("Equal", ["crow", "zero_f"], ["rowzero"]),
        helper.make_node("Equal", ["ccol", "zero_f"], ["colzero"]),
        helper.make_node("Ceil", ["crow"], ["rowsel_f"]),
        helper.make_node("Ceil", ["ccol"], ["colsel_f"]),
        # Non-selected real rows are precisely the negative row projections.
        helper.make_node("Less", ["crow", "zero_f"], ["ra_b"]),
        # max(crow)-min(crow) is p*(0.25-(-0.04)): 0.87 for p=3 and
        # 1.16 for p=4, independent of canvas width.
        helper.make_node("ReduceMax", ["crow"], ["pmax"], keepdims=0),
        helper.make_node("ReduceMin", ["crow"], ["pmin"], keepdims=0),
        helper.make_node("Sub", ["pmax", "pmin"], ["pspan"]),
        helper.make_node("Greater", ["pspan", "one_f"], ["p4"]),
        # The singleton leading dimension on kvec creates [1,1,30] directly,
        # which is already a valid N,C,W tensor for 1-D QLinearConv.
        helper.make_node("Einsum", ["input", "rowsel_f", "kvec"], ["seedrow"],
                         equation="nkrc,nrq,sk->nsc"),
        helper.make_node("Einsum", ["input", "colsel_f", "kvec"], ["seedcol"],
                         equation="nkrc,nqc,sk->nsr"),
        helper.make_node("Cast", ["seedrow"], ["srU"], to=TensorProto.UINT8),
        helper.make_node("Cast", ["seedcol"], ["scU"], to=TensorProto.UINT8),
        helper.make_node(
            "QLinearConv",
            ["srU", "qs", "qz", "ones", "qs", "qz", "qs", "qz"],
            ["tr3"], kernel_shape=[21], dilations=[3], pads=[30, 30],
        ),
        helper.make_node(
            "QLinearConv",
            ["srU", "qs", "qz", "ones", "qs", "qz", "qs", "qz"],
            ["tr4"], kernel_shape=[21], dilations=[4], pads=[40, 40],
        ),
        helper.make_node("Where", ["p4", "tr4", "tr3"], ["trow"]),
        helper.make_node(
            "QLinearConv",
            ["scU", "qs", "qz", "ones", "qs", "qz", "qs", "qz"],
            ["tc3"], kernel_shape=[21], dilations=[3], pads=[30, 30],
        ),
        helper.make_node(
            "QLinearConv",
            ["scU", "qs", "qz", "ones", "qs", "qz", "qs", "qz"],
            ["tc4"], kernel_shape=[21], dilations=[4], pads=[40, 40],
        ),
        helper.make_node("Where", ["p4", "tc4", "tc3"], ["tcol_ncw"]),
        helper.make_node("Transpose", ["tcol_ncw"], ["tcol"], perm=[0, 2, 1]),
        # Keep only the real canvas and the non-horizontal rows respectively.
        helper.make_node("Where", ["colzero", "qz", "trow"], ["rowval"]),
        helper.make_node("Where", ["ra_b", "tcol", "qz"], ["colval"]),
        helper.make_node("Cast", ["rowsel_f"], ["rowsel8"], to=TensorProto.UINT8),
        helper.make_node("Cast", ["colsel_f"], ["colsel8"], to=TensorProto.UINT8),
        helper.make_node("Where", ["rowzero", "qz", "one_u8"], ["rowin8"]),
        helper.make_node("Where", ["colzero", "qz", "one_u8"], ["colin8"]),
        helper.make_node("Concat", ["rowsel8", "colval", "rowin8"], ["Amm"], axis=2),
        helper.make_node("Concat", ["rowval", "colsel8", "colin8"], ["Bmm"], axis=1),
        helper.make_node(
            "QLinearMatMul",
            ["Amm", "qs", "qz", "Bmm", "qs", "qz", "qs", "qz"],
            ["label"],
        ),
        helper.make_node("Equal", ["label", "chans"], ["output"]),
    ]

    inits = [
        init("wgrid", [[-0.04], *([[0.25]] * 9)], np.float32),
        init("kvec", [[float(i) for i in range(10)]], np.float32),
        init("ones", np.ones((1, 1, 21), dtype=np.uint8)),
        init("qs", 1.0, np.float32),
        init("qz", 0, np.uint8),
        init("one_u8", 1, np.uint8),
        init("zero_f", 0.0, np.float32),
        init("one_f", 1.0, np.float32),
        init("chans", np.arange(1, 11, dtype=np.uint8).reshape(1, 10, 1, 1)),
    ]

    graph = helper.make_graph(
        nodes,
        "task358_rank3_ceil",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
        initializer=inits,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 13)],
        producer_name="codex-task358",
    )
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
