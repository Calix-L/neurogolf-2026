#!/usr/bin/env python3
"""Task008 direct update using fixed-14 TopK pixel enumeration."""
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'tmp_v86/task008.onnx'
OUT=Path(__file__).resolve().parent/'task008_topk_scatter.onnx'

def main():
 m=onnx.load(SRC)
 wanted={'redrow','redcol','redbot','redrt','dr','dc'}; nodes=[]
 for n in reversed(m.graph.node):
  if any(o in wanted for o in n.output): nodes.append(n); wanted.update(n.input)
 nodes.reverse()
 nodes += [
  helper.make_node('Concat',['i0','i2','redrow','redcol'],['starts32'],axis=0),
  helper.make_node('Add',['redbot','i1'],['redbot1']), helper.make_node('Add',['redrt','i1'],['redrt1']),
  helper.make_node('Concat',['i1','ch2e','redbot1','redrt1'],['ends32'],axis=0),
  helper.make_node('Cast',['starts32'],['starts'],to=TensorProto.INT64),
  helper.make_node('Cast',['ends32'],['ends'],to=TensorProto.INT64),
  helper.make_node('Slice',['input','starts','ends','ax0123'],['redcrop']),
  helper.make_node('Shape',['redcrop'],['cropshape']),
  helper.make_node('Gather',['cropshape','g3'],['width'],axis=0),
  helper.make_node('Flatten',['redcrop'],['flat'],axis=1),
  helper.make_node('Pad',['flat','flatpads','f0'],['flatpad']),
  helper.make_node('TopK',['flatpad','k14'],['vals2','idx2'],axis=1,largest=1,sorted=0),
  helper.make_node('Squeeze',['vals2','sq0'],['vals']), helper.make_node('Squeeze',['idx2','sq0'],['idx']),
  helper.make_node('Div',['idx','width'],['lr0']), helper.make_node('Mod',['idx','width'],['lc0']),
  # Padded dummy locations have value zero; map their coordinates safely to 0.
  helper.make_node('Cast',['vals'],['mask64'],to=TensorProto.INT64),
  helper.make_node('Mul',['lr0','mask64'],['lr']), helper.make_node('Mul',['lc0','mask64'],['lc']),
  helper.make_node('Cast',['redrow'],['redrow64'],to=TensorProto.INT64),
  helper.make_node('Cast',['redcol'],['redcol64'],to=TensorProto.INT64),
  helper.make_node('Add',['lr','redrow64'],['ar']), helper.make_node('Add',['lc','redcol64'],['ac']),
  helper.make_node('Sub',['idx','idx'],['z']), helper.make_node('Add',['z','i2_64'],['two']),
  helper.make_node('Unsqueeze',['z','unsq1'],['zc']), helper.make_node('Unsqueeze',['two','unsq1'],['twoc']),
  helper.make_node('Unsqueeze',['ar','unsq1'],['arc']), helper.make_node('Unsqueeze',['ac','unsq1'],['acc']),
  helper.make_node('Concat',['zc','twoc','arc','acc'],['oldred'],axis=1),
  helper.make_node('Concat',['i0','i0','dr','dc'],['delta32'],axis=0),
  helper.make_node('Cast',['delta32'],['delta'],to=TensorProto.INT64),
  helper.make_node('Add',['oldred','delta'],['newred']),
  helper.make_node('Add',['oldred','tobg'],['oldbg']), helper.make_node('Add',['newred','tobg'],['newbg']),
  helper.make_node('Concat',['oldred','newbg','oldbg','newred'],['indices'],axis=0),
  helper.make_node('Neg',['vals'],['negvals']),
  helper.make_node('Concat',['negvals','negvals','vals','vals'],['updates'],axis=0),
  helper.make_node('ScatterND',['input','indices','updates'],['output'],reduction='add'),
 ]
 used={x for n in nodes for x in n.input}; inits=[x for x in m.graph.initializer if x.name in used]
 inits += [
  numpy_helper.from_array(np.array([0,1,2,3],np.int64),'ax0123'),
  numpy_helper.from_array(np.array([3],np.int64),'g3'),
  numpy_helper.from_array(np.array([0,0,0,14],np.int64),'flatpads'),
  numpy_helper.from_array(np.array(0,np.float32),'f0'),
  numpy_helper.from_array(np.array([14],np.int64),'k14'),
  numpy_helper.from_array(np.array([0],np.int64),'sq0'),
  numpy_helper.from_array(np.array([1],np.int64),'unsq1'),
  numpy_helper.from_array(np.array(2,np.int64),'i2_64'),
  numpy_helper.from_array(np.array([0,-2,0,0],np.int64),'tobg'),
 ]
 inp=helper.make_tensor_value_info('input',TensorProto.FLOAT,[1,10,30,30]); out=helper.make_tensor_value_info('output',TensorProto.FLOAT,[1,10,30,30])
 g=helper.make_graph(nodes,'task008_topk_scatter',[inp],[out],inits)
 m=helper.make_model(g,opset_imports=[helper.make_opsetid('',18)],ir_version=8)
 m=onnx.shape_inference.infer_shapes(m,strict_mode=True)
 # Only Slice/Flatten/Pad remain dynamic; declare conservative consistent
 # placeholders. Runtime tracing replaces them by actual allocations.
 ph={'redcrop':[1,1,1,1],'flat':[1,1],'flatpad':[1,15]}
 for vi in m.graph.value_info:
  if vi.name in ph:
   ds=vi.type.tensor_type.shape.dim; ds.clear()
   for x in ph[vi.name]:ds.add().dim_value=x
 onnx.checker.check_model(m,full_check=True)
 OUT.parent.mkdir(parents=True,exist_ok=True);onnx.save(m,OUT);print(OUT)
if __name__=='__main__':main()
