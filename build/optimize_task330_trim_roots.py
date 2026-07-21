#!/usr/bin/env python3
"""Trim 13 impossible component-root histogram slots from exact task330."""
from pathlib import Path
import numpy as np,onnx
from onnx import numpy_helper
R=Path(__file__).resolve().parent;m=onnx.load(R/'tmp_v97/task330.onnx')
def replace(name,a):
 for z in m.graph.initializer:
  if z.name==name:z.CopyFrom(numpy_helper.from_array(a,name));return
inv=numpy_helper.to_array(next(z for z in m.graph.initializer if z.name=='inv_cell_idx')).astype(np.int16)
replace('inv_cell_idx',np.maximum(inv-12,1).astype(np.uint8));replace('zero_counts',np.zeros((1,88),np.uint8));del m.graph.value_info[:];m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);o=R/'solvers_agent_task330_repair';o.mkdir(exist_ok=True);onnx.save(m,o/'task330_trim12_roots.onnx')
