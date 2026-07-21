#!/usr/bin/env python3
"""Remove task076's redundant +8/-8 unsigned bias around candidate geometry."""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'tmp_v307_safe009'/'task076.onnx'
OUTPUT=Path(__file__).with_name('task076_signed_candidate_geometry.onnx')

def main():
 m=onnx.load(SOURCE);nodes=[]
 for node in m.graph.node:
  out=node.output[0] if node.output else ''
  if out in {'vrows_stack_bf','vrows_stack_u8','vcols_stack_bf','vcols_stack_u8'}:continue
  n=onnx.NodeProto();n.CopyFrom(node)
  if out=='target_rows_u8': n.input[0]='target_rows_abs'
  elif out=='candidate_rows_b': n.input[1]='visible_rows_stack'
  elif out=='candidate_rows_clip_b': n.input[1:]=['zero_i8_geom','fourteen_i8']
  elif out=='rows_clip_actual':
   n.op_type='Cast';del n.input[:];n.input.extend(['candidate_rows_clip_b']);del n.attribute[:]
   a=n.attribute.add();a.name='to';a.type=onnx.AttributeProto.INT;a.i=TensorProto.UINT8
  elif out=='target_cols_u8': n.input[0]='target_cols_abs'
  elif out=='candidate_cols_b': n.input[1]='visible_cols_stack'
  elif out=='candidate_cols_clip_b': n.input[1:]=['zero_i8_geom','fourteen_i8']
  elif out=='cols_clip_actual':
   n.op_type='Cast';del n.input[:];n.input.extend(['candidate_cols_clip_b']);del n.attribute[:]
   a=n.attribute.add();a.name='to';a.type=onnx.AttributeProto.INT;a.i=TensorProto.UINT8
  nodes.append(n)
 m.graph.initializer.append(numpy_helper.from_array(np.array(14,np.int8),'fourteen_i8'))
 del m.graph.node[:];m.graph.node.extend(nodes);used={x for n in nodes for x in n.input if x};keep=[x for x in m.graph.initializer if x.name in used]
 del m.graph.initializer[:];m.graph.initializer.extend(keep);del m.graph.value_info[:]
 m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True)
 OUTPUT.parent.mkdir(parents=True,exist_ok=True);onnx.save(m,OUTPUT);print(OUTPUT)
if __name__=='__main__':main()
