#!/usr/bin/env python3
from pathlib import Path
import onnx
from onnx import helper,TensorProto
ROOT=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent/'task366_reduce_u8.onnx'
m=onnx.load(ROOT/'tmp_v92/task366.onnx');nodes=[]
targets={'f_bgmAf68','f_hcI119','f_wrI122','f_ksi226','f_mcds_i32','f_pcds_i32'}
for n in m.graph.node:
 if n.op_type=='Cast' and n.output and n.output[0] in targets:
  for a in n.attribute:
   if a.name=='to':a.i=TensorProto.UINT8
 nodes.append(n)
 if n.output and n.output[0]=='f_bgcnt69':
  nodes.append(helper.make_node('Cast',['f_bgcnt69'],['bgcnt_fp16'],to=TensorProto.FLOAT16))
for n in nodes:
 for i,x in enumerate(n.input):
  if x=='f_bgcnt69' and n.op_type=='Sub':n.input[i]='bgcnt_fp16'
del m.graph.node[:];m.graph.node.extend(nodes);del m.graph.value_info[:]
onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
