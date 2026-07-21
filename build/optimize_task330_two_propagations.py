#!/usr/bin/env python3
"""Test whether two max-label propagations suffice for legal task330 sprites."""
from pathlib import Path
import onnx
R=Path(__file__).resolve().parent;m=onnx.load(R/'tmp_v97/task330.onnx');ns=[]
for n in m.graph.node:
 o=n.output[0] if n.output else ''
 if o in {'p2','root3'}:continue
 if o=='root_flat_u8':
  nn=onnx.NodeProto();nn.CopyFrom(n);nn.input[0]='root2';ns.append(nn)
 else:ns.append(n)
del m.graph.node[:];m.graph.node.extend(ns);del m.graph.value_info[:];m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);o=R/'solvers_agent_task330_repair';o.mkdir(exist_ok=True);onnx.save(m,o/'task330_two_propagations.onnx')
