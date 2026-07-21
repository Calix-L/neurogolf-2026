#!/usr/bin/env python3
"""Exact task383 rewrite: bypass box-presence clamps in positive-only tests."""
from pathlib import Path
import onnx
from onnx import TensorProto, helper

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'tmp_v294_safe361_219'/'task383.onnx'
OUT=Path(__file__).with_name('task383_positive_counts.onnx')
m=onnx.load(SRC); g=m.graph
reb=[]
for n in list(g.node):
 if n.output==['br']:
  # br_c is a nonnegative count.  Its Boolean cast is exactly Min(br_c,1).
  continue
 if n.output==['bc']:
  continue
 if n.output==['br_f16']:
  # The binary final spatial basis is made from the narrow Boolean presence.
  continue
 if n.output==['br_bool']:
  n.input[0]='br_c'
  reb.append(n)
  reb.append(helper.make_node('Cast',['br_bool'],['br_f16'],to=TensorProto.FLOAT16))
  continue
 if n.output==['bc_f16']:
  continue
 if n.output==['bc_bool']:
  n.input[0]='bc_c'
  reb.append(n)
  reb.append(helper.make_node('Cast',['bc_bool'],['bc_f16'],to=TensorProto.FLOAT16))
  continue
 if n.output==['box_c']:
  # box_c is consumed only through Cast(..., BOOL), so multiplying by positive
  # row/column counts instead of their 0/1 clamps preserves its support.
  n.input[:]=['input','br_c','bc_c','notZ']
 reb.append(n)
del g.node[:];g.node.extend(reb);del g.value_info[:]
onnx.checker.check_model(m,full_check=True)
OUT.parent.mkdir(exist_ok=True);onnx.save(m,OUT);print(OUT)
