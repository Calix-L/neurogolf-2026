#!/usr/bin/env python3
"""Encode task192 validity/core class directly in the 2x2 Conv score."""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'tmp_v307_safe009'/'task192.onnx'
OUT=Path(__file__).with_name('task192_direct_u8.onnx')

def main():
 m=onnx.load(SRC);old=list(m.graph.node)
 # For complete 2x2 windows: all black -> 1; one isolated colored pixel ->
 # 1.25 (casts to 1); four box pixels -> 2.  Incomplete padded windows are
 # <= -18.5.  The generator guarantees isolated noise has no neighbours.
 # QuantizeLinear rounds rather than truncates.  With delta=.14, windows
 # containing 0..3 colored cells quantize to 1, while four box cells give
 # 1.56 and quantize to 2.
 w=np.full((1,10,2,2),10.14,np.float32);w[:,0,:,:]=10.0
 for x in m.graph.initializer:
  if x.name=='w':x.CopyFrom(numpy_helper.from_array(w,'w'))
  elif x.name=='b':x.CopyFrom(numpy_helper.from_array(np.array([-39.],np.float32),'b'))
 nodes=[old[0],
  helper.make_node('QuantizeLinear',['s','unit_scale','zero_u8'],['s_u8']),
  helper.make_node('Equal',['s_u8','two_u8'],['erodeb']),
  old[4],old[5],
  helper.make_node('Cast',['domi'],['domu'],to=TensorProto.UINT8),
  helper.make_node('Add',['domu','one_u8'],['domcode']),
  helper.make_node('Where',['erodeb','domcode','s_u8'],['em']),
  helper.make_node('MaxPool',['em'],['idx20'],kernel_shape=[2,2],pads=[1,1,1,1],strides=[1,1]),
  helper.make_node('Pad',['idx20','pad30_compact','zero_u8','ax23'],['idx30'],mode='constant'),
  helper.make_node('Equal',['idx30','colors'],['output']),
 ]
 m.graph.initializer.extend([
  numpy_helper.from_array(np.array(2,np.uint8),'two_u8'),
  numpy_helper.from_array(np.array(0,np.uint8),'zero_u8'),
  numpy_helper.from_array(np.array(1.,np.float32),'unit_scale'),
 ])
 del m.graph.node[:];m.graph.node.extend(nodes)
 used={x for n in nodes for x in n.input if x};keep=[x for x in m.graph.initializer if x.name in used]
 del m.graph.initializer[:];m.graph.initializer.extend(keep);del m.graph.value_info[:]
 m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True)
 OUT.parent.mkdir(exist_ok=True);onnx.save(m,OUT);print(OUT)

if __name__=='__main__':main()
