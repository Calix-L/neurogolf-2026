#!/usr/bin/env python3
"""Compile the color-basis-compressed task015 model (cost 352)."""

import argparse,math
from pathlib import Path
import numpy as np,onnx,torch
from onnx import TensorProto,helper,numpy_helper

def main():
 ap=argparse.ArgumentParser(); ap.add_argument("artifact",type=Path); ap.add_argument("output",type=Path); z=ap.parse_args()
 a=torch.load(z.artifact,map_location="cpu",weights_only=True); phase=np.zeros((9,30),np.float32)
 for k in range(9):
  for x in range(9): phase[k,x]=math.sqrt(.2)*math.sin(math.pi*(k+1)*(x+1)/10)
 response=np.stack([np.ones(9,np.float32),[2*math.cos(math.pi*(k+1)/10) for k in range(9)]]).astype(np.float32)
 arrays={"phase":phase,"response":response,"code":a["code"].numpy().astype(np.float32),
  "transform":a["transform"].numpy().astype(np.float32),"mix":a["mix"].numpy().astype(np.float32)}
 node=helper.make_node("Einsum",["input","phase","phase","code","mix","response","mix","response",
  "transform","code","phase","phase"],["output"],equation="nirc,ur,vc,ti,ta,au,tb,bv,ts,so,uR,vC->noRC")
 graph=helper.make_graph([node],"task015_transform",[helper.make_tensor_value_info("input",TensorProto.FLOAT,[1,10,30,30])],
  [helper.make_tensor_value_info("output",TensorProto.FLOAT,[1,10,30,30])],[numpy_helper.from_array(v,k) for k,v in arrays.items()])
 model=helper.make_model(graph,opset_imports=[helper.make_opsetid("",12)],ir_version=8); onnx.checker.check_model(model,full_check=True)
 z.output.parent.mkdir(exist_ok=True); onnx.save(model,z.output); print(z.output)
if __name__=="__main__": main()
