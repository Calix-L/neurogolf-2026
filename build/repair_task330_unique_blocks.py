#!/usr/bin/env python3
"""Eliminate task330 component collisions with 25 unique 2x2 block labels."""
from pathlib import Path
import numpy as np,onnx
from onnx import numpy_helper
R=Path(__file__).resolve().parent;m=onnx.load(R/'datasets/zealous9230_neurogolf7300/submission7300+/task330.onnx')
def replace(name,a):
 for z in m.graph.initializer:
  if z.name==name:z.CopyFrom(numpy_helper.from_array(a,name));return
blk=np.repeat(np.repeat(np.arange(25,dtype=np.uint8).reshape(5,5),2,0),2,1).reshape(1,1,10,10)
replace('blk',blk);replace('hist0',np.zeros((1,25),np.uint8));del m.graph.value_info[:];m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);o=R/'solvers_agent_task330_repair';o.mkdir(exist_ok=True);onnx.save(m,o/'task330_unique_blocks.onnx')
