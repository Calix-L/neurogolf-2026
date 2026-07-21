#!/usr/bin/env python3
"""Task008: expand the compact union then use one final spatial Pad."""
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v86/task008.onnx"
OUT = Path(__file__).resolve().parent / "task008_onehot_finalpad.onnx"

def main():
    m = onnx.load(SRC)
    wanted = {"union_lab", "union_r0", "union_c0", "union_padb", "union_padr", "lp_b", "lp_r"}
    nodes=[]
    for n in reversed(m.graph.node):
        if any(o in wanted for o in n.output):
            nodes.append(n); wanted.update(n.input)
    nodes.reverse()
    nodes += [
      helper.make_node("Add", ["union_padb", "lp_b"], ["padb"]),
      helper.make_node("Add", ["union_padr", "lp_r"], ["padr"]),
      helper.make_node("Concat", ["union_r0", "union_c0", "padb", "padr"], ["pads32"], axis=0),
      helper.make_node("Cast", ["pads32"], ["pads"], to=TensorProto.INT64),
      helper.make_node("Cast", ["union_lab"], ["labels64"], to=TensorProto.INT64),
      helper.make_node("OneHot", ["labels64", "depth", "hotvals"], ["hot"], axis=-1),
      helper.make_node("Transpose", ["hot"], ["chw"], perm=[0,4,1,2,3]),
      helper.make_node("Squeeze", ["chw", "sq2"], ["small"]),
      helper.make_node("Pad", ["small", "pads", "f0", "spatial_pad_axes"], ["output"], mode="constant"),
    ]
    used={x for n in nodes for x in n.input}
    inits=[x for x in m.graph.initializer if x.name in used]
    inits += [
      numpy_helper.from_array(np.array(10,np.int64),"depth"),
      numpy_helper.from_array(np.array([0,1],np.float32),"hotvals"),
      numpy_helper.from_array(np.array([2],np.int64),"sq2"),
      numpy_helper.from_array(np.array(0,np.float32),"f0"),
    ]
    inp=helper.make_tensor_value_info("input",TensorProto.FLOAT,[1,10,30,30])
    out=helper.make_tensor_value_info("output",TensorProto.FLOAT,[1,10,30,30])
    g=helper.make_graph(nodes,"task008_onehot_finalpad",[inp],[out],inits)
    m=helper.make_model(g,opset_imports=[helper.make_opsetid("",18)],ir_version=8)
    m=onnx.shape_inference.infer_shapes(m,strict_mode=True)
    # Dynamic compact tensors get mutually consistent concrete placeholders;
    # ORT profiling replaces these with the larger real allocation where needed.
    placeholders={
      "cyan_union":[1,1,1,5], "redcrop":[1,1,1,1], "redval":[1,1,1,1],
      "red_union":[1,1,1,5], "union_lab":[1,1,1,5],
      "labels64":[1,1,1,5], "hot":[1,1,1,5,10],
      "chw":[1,10,1,1,5], "small":[1,10,1,5],
    }
    for vi in m.graph.value_info:
      if vi.name in placeholders:
        dims=vi.type.tensor_type.shape.dim; dims.clear()
        for size in placeholders[vi.name]: dims.add().dim_value=size
    onnx.checker.check_model(m,full_check=True)
    OUT.parent.mkdir(parents=True,exist_ok=True); onnx.save(m,OUT); print(OUT)
if __name__=='__main__': main()
