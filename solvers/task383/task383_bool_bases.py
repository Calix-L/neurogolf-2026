#!/usr/bin/env python3
"""Exact task383 rewrite: concatenate binary spatial bases before fp16 cast."""
from pathlib import Path
import onnx
from onnx import TensorProto,helper

HERE=Path(__file__).resolve().parent
SRC=HERE/'task383_positive_counts.onnx';OUT=HERE/'task383_positive_counts_boolbases.onnx'
m=onnx.load(SRC);g=m.graph
drop={'br_f16','ebr_f16','rm_f16','gr2_f16','bc_f16','ebc_f16','cm_f16','gc2_f16'}
reb=[]
for n in list(g.node):
 if n.output and n.output[0] in drop:continue
 if n.output==['baseB']:
  reb += [
   helper.make_node('Cast',['rm'],['rm_bool'],to=TensorProto.BOOL),
   helper.make_node('Cast',['gr2'],['gr2_bool'],to=TensorProto.BOOL),
   helper.make_node('Concat',['br_bool','ebr_bool','rm_bool','gr2_bool'],['baseB_bool'],axis=0),
   helper.make_node('Cast',['baseB_bool'],['baseB'],to=TensorProto.FLOAT16),
  ];continue
 if n.output==['baseC']:
  reb += [
   helper.make_node('Cast',['cm'],['cm_bool'],to=TensorProto.BOOL),
   helper.make_node('Cast',['gc2'],['gc2_bool'],to=TensorProto.BOOL),
   helper.make_node('Concat',['bc_bool','ebc_bool','cm_bool','gc2_bool'],['baseC_bool'],axis=0),
   helper.make_node('Cast',['baseC_bool'],['baseC'],to=TensorProto.FLOAT16),
  ];continue
 reb.append(n)
del g.node[:];g.node.extend(reb);del g.value_info[:]
onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
