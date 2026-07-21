#!/usr/bin/env python3
"""Low-parameter task377 solver using the outer-color minimum column."""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

out = Path(__file__).resolve().parent / "task377_exact.onnx"

def n(op, ins, outs, **kw): return helper.make_node(op, ins, outs, **kw)
nodes = [
    n("Einsum", ["input", "input", "SH"], ["oc"], equation="nchw,ncvw,hv->nw"),
    n("Einsum", ["input"], ["cs"], equation="nchw->nw"),
    n("Greater", ["cs", "half"], ["csb"]),
    n("Where", ["csb", "oc", "big"], ["tmask"]),
    n("ArgMin", ["tmask"], ["chat"], axis=1, keepdims=0),
    n("Equal", ["iota30i", "chat"], ["ohcb"]),
    n("Cast", ["ohcb"], ["ohcf"], to=TensorProto.FLOAT),
    n("Einsum", ["input", "w10p1", "ohcf"], ["v"], equation="nchw,c,w->nh"),
    n("Einsum", ["v", "SH"], ["vs"], equation="nv,hv->nh"),
    n("Equal", ["v", "vs"], ["same"]),
    n("Not", ["same"], ["tb"]),
    n("Cast", ["tb"], ["t"], to=TensorProto.FLOAT),
    n("CumSum", ["t", "cax"], ["cum"]),
    n("ReduceMax", ["cum"], ["runs"], axes=[1], keepdims=0),
    # runs is 2L-1 when the grid reaches row 29, otherwise 2L due to the
    # final transition into zero padding.  runs-2+(runs mod 2) is 2L-2.
    n("Mod", ["runs", "two"], ["parity"], fmod=1),
    n("Sub", ["runs", "two"], ["rm2"]),
    n("Add", ["rm2", "parity"], ["km1"]),
    n("Equal", ["cum", "k1"], ["E"]),
    n("Cast", ["E"], ["Eu8"], to=TensorProto.UINT8),
    n("ArgMax", ["Eu8"], ["firsth"], axis=2, keepdims=0),
    n("Gather", ["v", "firsth"], ["seq3"], axis=1),
    n("Squeeze", ["seq3"], ["seq"], axes=[1]),
    n("Unsqueeze", ["seq"], ["sequ"], axes=[2]),
    n("Equal", ["colors1", "sequ"], ["OHb"]),
    n("Cast", ["OHb"], ["OHf"], to=TensorProto.FLOAT),
    n("Einsum", ["OHf", "SK"], ["Xs"], equation="nkc,kj->njc"),
    n("Sub", ["OHf", "Xs"], ["X"]),
    n("GreaterOrEqual", ["iota30f", "k0"], ["ge"]),
    n("Sub", ["km1", "k0"], ["rhs"]),
    n("LessOrEqual", ["iota30f", "rhs"], ["le"]),
    n("And", ["ge", "le"], ["ab"]),
    n("Cast", ["ab"], ["R"], to=TensorProto.FLOAT),
    n("Einsum", ["X", "R", "R"], ["output"], equation="nkc,nkh,nkw->nchw"),
]

def init(name, a): return numpy_helper.from_array(np.asarray(a), name=name)
inits = [
    init("SH", np.eye(30, k=-1, dtype=np.float32)),
    init("iota30i", np.arange(30, dtype=np.int64)),
    init("iota30f", np.arange(30, dtype=np.float32)),
    init("colors1", np.arange(1, 11, dtype=np.float32)),
    init("w10p1", np.arange(1, 11, dtype=np.float32)),
    init("k0", np.arange(5, dtype=np.float32).reshape(1, 5, 1)),
    init("k1", np.arange(1, 6, dtype=np.float32).reshape(1, 5, 1)),
    init("SK", np.eye(5, k=1, dtype=np.float32)),
    init("half", np.array(.5, np.float32)), init("two", np.array(2, np.float32)),
    init("big", np.array(1e9, np.float32)), init("cax", np.array(1, np.int32)),
]
g = helper.make_graph(nodes, "task377_corner", [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1,10,30,30])], [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1,10,30,30])], inits)
m = helper.make_model(g, opset_imports=[helper.make_opsetid("",12)]);m.ir_version=7
onnx.checker.check_model(m, full_check=True)
out.parent.mkdir(parents=True, exist_ok=True);onnx.save(m,out);print(out)
