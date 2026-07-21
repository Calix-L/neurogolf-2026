#!/usr/bin/env python3
"""Vectorize task280's symmetric two-source mask branches before concat."""
from pathlib import Path
import onnx
from onnx import helper
R=Path(__file__).resolve().parent;m=onnx.load(R/'tmp_v97/task280.onnx');drop={'row_eq0','col_eq0','h_range0','v_range0','row_band0','col_band0','src0_red_rows','src0_red_cols','src1_red_rows','src1_red_cols','src0_any_rows','src0_any_cols','src1_any_rows','src1_any_cols'};ns=[];inserted=False
for n in m.graph.node:
 o=n.output[0] if n.output else ''
 if o in drop:continue
 if o=='row_terms20':
  if not inserted:
   ns += [helper.make_node('Or',['row_eq','v_range'],['src_red_rows2']),helper.make_node('Or',['h_range','col_eq'],['src_red_cols2']),helper.make_node('Or',['row_band','v_range'],['src_any_rows2']),helper.make_node('Or',['h_range','col_band'],['src_any_cols2'])];inserted=True
  nn=onnx.NodeProto();nn.CopyFrom(n);nn.input[:]=['ones_1x20_b','src_any_rows2','src_red_rows2'];ns.append(nn)
 elif o=='col_terms20':
  nn=onnx.NodeProto();nn.CopyFrom(n);nn.input[:]=['ones_1x20_b','src_any_cols2','src_red_cols2'];ns.append(nn)
 else:ns.append(n)
del m.graph.node[:];m.graph.node.extend(ns);del m.graph.value_info[:];m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);o=R/'solvers_agent_task280_fast';o.mkdir(exist_ok=True);onnx.save(m,o/'task280_vector_branches.onnx')
