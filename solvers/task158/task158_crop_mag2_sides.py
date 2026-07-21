#!/usr/bin/env python3
"""Crop selected exclusion sides from the magnification-2 pair kernel."""
from pathlib import Path
import sys,onnx
from onnx import numpy_helper
ROOT=Path(__file__).resolve().parents[1];HERE=Path(__file__).resolve().parent
sides=sys.argv[1]
m=onnx.load(HERE/'task158_crop_pair_3.onnx');g=m.graph
x=next(x for x in g.initializer if x.name=='w_pair2');a=numpy_helper.to_array(x)
t,b,l,r=0,a.shape[2],0,a.shape[3];pads=[1,1,1,1]
if 'T' in sides:t+=1;pads[0]=0
if 'B' in sides:b-=1;pads[2]=0
if 'L' in sides:l+=1;pads[1]=0
if 'R' in sides:r-=1;pads[3]=0
a=a[:,:,t:b,l:r].copy();at=list(g.initializer).index(x);del g.initializer[at];g.initializer.insert(at,numpy_helper.from_array(a,'w_pair2'))
n=next(n for n in g.node if n.output and n.output[0]=='pair_u82')
for q in n.attribute:
 if q.name=='kernel_shape':q.ints[:]=list(a.shape[-2:])
 if q.name=='pads':q.ints[:]=pads
onnx.checker.check_model(m,full_check=True)
p=HERE/f'task158_mag2_crop_{sides}.onnx';onnx.save(m,p);print(p)
