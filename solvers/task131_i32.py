#!/usr/bin/env python3
from pathlib import Path
import onnx
from onnx import TensorProto
HERE=Path(__file__).resolve().parent;SRC=HERE/'task131_drop_stat_unsqueeze.onnx';OUT=HERE/'task131_i32.onnx'
m=onnx.load(SRC)
for n in m.graph.node:
 if n.output==['sidx']:
  assert n.op_type=='Cast'
  for a in n.attribute:
   if a.name=='to':a.i=TensorProto.INT32
del m.graph.value_info[:];m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
