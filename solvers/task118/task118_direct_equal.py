#!/usr/bin/env python3
"""Encode valid pixels/paint counts so the cyan mask is one Equal."""
from pathlib import Path
import numpy as np,onnx
from onnx import numpy_helper
ROOT=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent/'task118_direct_equal.onnx';OUT.parent.mkdir(exist_ok=True)
m=onnx.load(ROOT/'tmp_v98/task118.onnx')
for item in m.graph.initializer:
 if item.name=='W1':
  a=np.full((1,10,1,1),254,np.float32);a[0,2,0,0]=255;item.CopyFrom(numpy_helper.from_array(a,'W1'))
 elif item.name=='zp64':item.CopyFrom(numpy_helper.from_array(np.array(254,np.uint8),'zp64'))
 elif item.name=='sat_scale':item.CopyFrom(numpy_helper.from_array(np.array(1/253,np.float32),'sat_scale'))
m.graph.initializer.append(numpy_helper.from_array(np.array(1,np.uint8),'one_u8'))
nodes=[]
for n in m.graph.node:
 if n.output and n.output[0]=='packed_target':continue
 if n.output and n.output[0]=='pcount':n.input[7]='one_u8'
 if n.output and n.output[0]=='S':n.input[:]=['vc','pcount']
 nodes.append(n)
del m.graph.node[:];m.graph.node.extend(nodes);del m.graph.value_info[:]
used={x for n in m.graph.node for x in n.input};keep=[x for x in m.graph.initializer if x.name in used]
del m.graph.initializer[:];m.graph.initializer.extend(keep)
onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
