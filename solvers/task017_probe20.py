#!/usr/bin/env python3
"""Build the 20-probe counterexample-covered task017 truth baseline."""

from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent/'task017_probe20.onnx'
COORDS=[(0,4),(20,15),(3,19),(10,2),(1,1),(2,7),(4,20),(3,3),(13,0),
        (18,18),(6,1),(1,17),(11,19),(2,2),(14,9),(1,9),(0,11),(0,12),
        (2,6),(0,2),(3,7),(10,10),(7,17),(17,17),(8,19)]

m=onnx.load(ROOT/'tmp_v98/task017.onnx')
a={x.name:numpy_helper.to_array(x) for x in m.graph.initializer}
params=a['candidate_params']; rr,cc=np.indices((21,21)); pats=[]
for mod,length,offset in params:
    r=(int(offset)+rr)%int(length)-int(length)//2
    c=(int(offset)+cc)%int(length)-int(length)//2
    pats.append((r*r+c*c)%int(mod)+1)
pats=np.asarray(pats,np.uint8)
samples=np.asarray([[pats[i,r,c] for r,c in COORDS] for i in range(106)],np.uint8)[None]
indices=np.empty((1,10,len(COORDS),2),np.int64)
for ch in range(10): indices[0,ch]=COORDS
repl={'candidate_samples':samples,'sample_nd_idx':indices,
      'ones9':np.ones((len(COORDS),1),np.uint8)}
for name,arr in repl.items():
    old=next(x for x in m.graph.initializer if x.name==name)
    old.CopyFrom(numpy_helper.from_array(arr,name))
del m.graph.value_info[:]
m=onnx.shape_inference.infer_shapes(m,strict_mode=True)
onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
