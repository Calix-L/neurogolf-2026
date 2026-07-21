#!/usr/bin/env python3
"""Probe a sanitizer-stable sparse ConvInteger route for task003."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent


def make(name):
 m=onnx.load(ROOT/'tmp_v262_exact_rolling/task003.onnx')
 dense=next(x for x in m.graph.initializer if x.name=='route')
 m.graph.initializer.remove(dense)
 vals=numpy_helper.from_array(np.asarray([-1,1],np.int8),name)
 idx=numpy_helper.from_array(np.asarray([0,2],np.int64),name+'_indices')
 m.graph.sparse_initializer.append(helper.make_sparse_tensor(vals,idx,[10,1,1,1]))
 for n in m.graph.node:
  n.input[:]=[name if x=='route' else x for x in n.input]
 del m.graph.value_info[:]
 onnx.checker.check_model(m,full_check=True)
 return m

if __name__=='__main__':
 HERE.mkdir(exist_ok=True)
 for i in range(32):
  name=f't_{i}'
  try:
   m=make(name); p=HERE/f'task003_sparse_route_{i}.onnx';onnx.save(m,p);print(p)
  except Exception as e:
   if i==0: print(type(e).__name__,e)
   break
