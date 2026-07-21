#!/usr/bin/env python3
"""Exact task361 coded-TopK solver with wrapping INT8 coordinate algebra."""
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto,numpy_helper

HERE=Path(__file__).resolve().parent
SRC=HERE/'task361_coded_topk.onnx';OUT=HERE/'task361_coded_topk_i8.onnx'
m=onnx.load(SRC);g=m.graph

# Every real transformed index is in 0..99.  INT8 modular arithmetic therefore
# preserves it exactly.  Background TopK padding may wrap, but the existing
# Mod(100) maps every wrapped value into ScatterElements' legal [-99,99] range;
# its update is zero and cannot affect the output.
coord_cast_outputs={'idx16','locator_row16','locator_col16','locator_is3_i16'}
for n in g.node:
 if n.op_type=='Cast' and n.output and n.output[0] in coord_cast_outputs:
  for a in n.attribute:
   if a.name=='to':a.i=TensorProto.INT8

for init in list(g.initializer):
 if init.name in {'ten','one','nine','eleven','mi_hundred'}:
  a=numpy_helper.to_array(init).astype(np.int8)
  init.CopyFrom(numpy_helper.from_array(a,init.name))

del g.value_info[:]
onnx.checker.check_model(m,full_check=True)
onnx.save(m,OUT);print(OUT)
