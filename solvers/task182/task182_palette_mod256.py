#!/usr/bin/env python3
"""Fuse task182's color-id canvas and binary color-1 mask modulo 256."""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'tmp_v307_safe009'/'task182.onnx'
OUTPUT=Path(__file__).with_name('task182_palette_mod256.onnx')

def main():
 m=onnx.load(SOURCE);nodes=[]
 for item in m.graph.initializer:
  if item.name=='cw__cropped_0':
   w=(np.arange(10,dtype=np.float32)*256).reshape(1,10,1,1);w[0,1,0,0]=257
   item.CopyFrom(numpy_helper.from_array(w,item.name))
 for node in m.graph.node:
  out=node.output[0] if node.output else ''
  if out in {'win','c1_b','dil_b','recolor_b'}:continue
  n=onnx.NodeProto();n.CopyFrom(node)
  if out=='tmask_b': n.input[:]=['win_f32','zero_f32']
  elif out=='enc':
   n.input[0]='win_f32';n.output[0]='enc_scaled'
   nodes.append(n)
   nodes.append(helper.make_node('Div',['enc_scaled','palette_scale'],['enc']))
   continue
  elif out=='c1_u8':
   n.input[:]=['cidf32'];n.op_type='Cast';del n.attribute[:]
   a=n.attribute.add();a.name='to';a.type=onnx.AttributeProto.INT;a.i=TensorProto.UINT8
  elif out=='score_dil':
   nodes.append(n)
   nodes.extend([
    helper.make_node('Mul',['score_dil','c1_u8'],['score_on_c1']),
    helper.make_node('Greater',['score_on_c1','thr_u8'],['recolor_b']),
   ])
   continue
  nodes.append(n)
 m.graph.initializer.extend([
  numpy_helper.from_array(np.array(0,np.float32),'zero_f32'),
  numpy_helper.from_array(np.array(256,np.float32),'palette_scale'),
 ])
 del m.graph.node[:];m.graph.node.extend(nodes);used={x for n in nodes for x in n.input if x};keep=[x for x in m.graph.initializer if x.name in used]
 del m.graph.initializer[:];m.graph.initializer.extend(keep)
 produced={x for n in nodes for x in n.output if x}
 vis=[x for x in m.graph.value_info if x.name in produced]
 del m.graph.value_info[:];m.graph.value_info.extend(vis)
 # Dynamic Slice/QLinearConv shape inference cannot recover these bounds even
 # though the starts/ends are exact.  Preserve the competition-required static
 # shapes explicitly, including the two new tensors.
 def set_vi(name,typ,shape):
  for old in list(m.graph.value_info):
   if old.name==name:m.graph.value_info.remove(old)
  m.graph.value_info.append(helper.make_tensor_value_info(name,typ,shape))
 set_vi('win_f32',TensorProto.FLOAT,[1,1,5,5])
 set_vi('tmask_b',TensorProto.BOOL,[1,1,5,5])
 set_vi('tmask_f16',TensorProto.FLOAT16,[1,1,5,5])
 set_vi('nshape_f16',TensorProto.FLOAT16,[1,1,1,1])
 set_vi('kern',TensorProto.UINT8,[1,1,5,5])
 set_vi('enc_scaled',TensorProto.FLOAT,[1,1,1,1])
 set_vi('enc',TensorProto.FLOAT,[1,1,1,1])
 set_vi('thr_u8',TensorProto.UINT8,[1,1,1,1])
 set_vi('score',TensorProto.UINT8,[1,1,20,20])
 set_vi('score_dil',TensorProto.UINT8,[1,1,20,20])
 set_vi('score_on_c1',TensorProto.UINT8,[1,1,20,20])
 set_vi('recolor_b',TensorProto.BOOL,[1,1,20,20])
 set_vi('recolor_pad',TensorProto.BOOL,[1,1,30,30])
 set_vi('onehot_exact_0_squeezed',TensorProto.FLOAT,[1,1,1])
 set_vi('onehot_exact_0_indices',TensorProto.INT32,[1,1,1])
 set_vi('encoded_onehot_f32',TensorProto.FLOAT,[1,10,1,1])
 m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True)
 OUTPUT.parent.mkdir(parents=True,exist_ok=True);onnx.save(m,OUTPUT);print(OUTPUT)
if __name__=='__main__':main()
