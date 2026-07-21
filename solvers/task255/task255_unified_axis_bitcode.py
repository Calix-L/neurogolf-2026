#!/usr/bin/env python3
"""Share task255 artery localization across orientations and use bit-coded fill."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task255_v150.onnx"
OUTPUT = HERE / "task255_unified_axis_nestedbits.onnx"

m = onnx.load(SOURCE)
m.opset_import[0].version = 18
n = []
A = n.append

# Axis occupancy.  Only the vertical six-run is needed to decide orientation.
A(helper.make_node("Einsum", ["input", "nz"], ["vocc"], equation="nchw,oc->now"))
A(helper.make_node("Einsum", ["input", "nz"], ["hocc"], equation="nchw,oc->noh"))
A(helper.make_node("GreaterOrEqual", ["vocc", "thr5"], ["vnb"]))
A(helper.make_node("Cast", ["vnb"], ["vnbu"], to=TensorProto.UINT8))
A(helper.make_node("MaxPool", ["vnbu"], ["vrun"], kernel_shape=[6], strides=[1]))
A(helper.make_node("ArgMin", ["vrun"], ["vji"], axis=2, keepdims=1))
A(helper.make_node("Cast", ["vji"], ["hasv"], to=TensorProto.BOOL))

# Select the axis in compact 30-element form, then localize it once.
A(helper.make_node("GreaterOrEqual", ["hocc", "thr5"], ["hnb"]))
A(helper.make_node("Cast", ["hnb"], ["hnbu"], to=TensorProto.UINT8))
A(helper.make_node("Where", ["hasv", "vnbu", "hnbu"], ["snbu"]))
A(helper.make_node("MaxPool", ["snbu"], ["srun"], kernel_shape=[6], strides=[1]))
A(helper.make_node("ArgMin", ["srun"], ["sji"], axis=2, keepdims=1))
A(helper.make_node("Greater", ["idx", "sji"], ["sgtj"]))
A(helper.make_node("Where", ["sgtj", "snbu", "c0"], ["sfnb"]))
A(helper.make_node("ArgMax", ["sfnb"], ["sfi"], axis=2, keepdims=1))
A(helper.make_node("Sub", ["sfi", "one"], ["se"]))
A(helper.make_node("LessOrEqual", ["idx", "se"], ["slee"]))
A(helper.make_node("GreaterOrEqual", ["idx", "se"], ["sgee"]))
A(helper.make_node("And", ["sgtj", "slee"], ["sinner"]))
A(helper.make_node("Concat", ["sinner", "slee", "sgee"], ["sDb"], axis=1))
A(helper.make_node("Cast", ["sDb"], ["sD"], to=TensorProto.FLOAT))
A(helper.make_node("Where", ["sgtj", "c1", "c2"], ["stbit"]))
A(helper.make_node("Where", ["sgee", "c4", "stbit"], ["sbit"]))

# Count non-background pixels in the three selected-axis zones for both
# possible orientations.  These two contractions are the only dense-float
# orientation-specific work that remains.
A(helper.make_node("Einsum", ["input", "nz", "sD"], ["vct"],
                   equation="nchw,oc,nkw->nohk"))
A(helper.make_node("Einsum", ["input", "nz", "sD"], ["hct"],
                   equation="nchw,oc,nkh->nokw"))
A(helper.make_node("Cast", ["vct"], ["vctu"], to=TensorProto.UINT8))
A(helper.make_node("Cast", ["hct"], ["hctu"], to=TensorProto.UINT8))
A(helper.make_node("MaxPool", ["vctu"], ["vd"], kernel_shape=[3, 1],
                   pads=[1, 0, 1, 0], strides=[1, 1]))
A(helper.make_node("MaxPool", ["hctu"], ["hd"], kernel_shape=[1, 3],
                   pads=[0, 1, 0, 1], strides=[1, 1]))
A(helper.make_node("Less", ["vd", "c1"], ["ev"]))
A(helper.make_node("Less", ["hd", "c1"], ["eh"]))

# Encode the three boolean zone decisions as bits 1,2,4.
for prefix, source, axis in [("ev", "ev", 3), ("eh", "eh", 2)]:
    for k in range(3):
        A(helper.make_node("Gather", [source, f"i{k}"], [f"{prefix}{k}"], axis=axis))
    # Zone 1 is a superset of zone 0, so empty(zone1) implies empty(zone0).
    A(helper.make_node("Cast", [f"{prefix}0"], [f"{prefix}b0"],
                       to=TensorProto.UINT8))
    A(helper.make_node("Where", [f"{prefix}1", "c3", f"{prefix}b0"],
                       [f"{prefix}b01"]))
    A(helper.make_node("Where", [f"{prefix}2", "c4", "c0"],
                       [f"{prefix}b2"]))
    A(helper.make_node("BitwiseOr", [f"{prefix}b01", f"{prefix}b2"],
                       ["vcode" if prefix == "ev" else "hcode"]))
A(helper.make_node("Where", ["hasv", "vcode", "sbit"], ["row_code"]))
A(helper.make_node("Where", ["hasv", "sbit", "hcode"], ["col_code"]))
A(helper.make_node("Unsqueeze", ["row_code", "axes3"], ["row_code_4d"]))
A(helper.make_node("Unsqueeze", ["col_code", "axes2"], ["col_code_4d"]))
A(helper.make_node("BitwiseAnd", ["row_code_4d", "col_code_4d"], ["fill_u8"]))
A(helper.make_node("Cast", ["fill_u8"], ["fill"], to=TensorProto.BOOL))
A(helper.make_node("Where", ["fill", "oh3", "input"], ["output"]))

del m.graph.node[:]
m.graph.node.extend(n)
m.graph.initializer.extend([
    numpy_helper.from_array(np.array(4, np.uint8), "c4"),
    numpy_helper.from_array(np.array(3, np.uint8), "c3"),
    numpy_helper.from_array(np.array([3], np.int64), "axes3"),
    numpy_helper.from_array(np.array([2], np.int64), "axes2"),
    numpy_helper.from_array(np.array(0, np.int64), "i0"),
    numpy_helper.from_array(np.array(1, np.int64), "i1"),
    numpy_helper.from_array(np.array(2, np.int64), "i2"),
])
del m.graph.value_info[:]
used = {x for node in m.graph.node for x in node.input}
kept = [x for x in m.graph.initializer if x.name in used]
del m.graph.initializer[:]
m.graph.initializer.extend(kept)
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUTPUT)
print(OUTPUT)
