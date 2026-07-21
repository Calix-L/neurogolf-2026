#!/usr/bin/env python3
"""Quantize task363's exact 0/1 dynamic-kernel matching convolution."""
from pathlib import Path
import onnx
from onnx import helper,TensorProto
R=Path(__file__).resolve().parent;m=onnx.load(R/'tmp_v98/task363.onnx');ns=[]
for n in m.graph.node:
 o=n.output[0] if n.output else ''
 if o=='black16':ns.append(helper.make_node('Cast',['black_b'],['black_u8'],to=TensorProto.UINT8))
 elif o=='score':ns.append(helper.make_node('QLinearConv',['black_u8','qpaint_scale','qpaint_zero','ker_u8','qpaint_scale','qpaint_zero','qpaint_scale','qpaint_zero'],['score_u8'],kernel_shape=[4,4],pads=[0,0,3,3]))
 elif o=='valid_b':
  ns.append(helper.make_node('Cast',['seed_count'],['seed_count_u8'],to=TensorProto.UINT8))
  ns.append(helper.make_node('Equal',['score_u8','seed_count_u8'],['valid_b']))
 elif o=='kerflip':ns.append(helper.make_node('Slice',['ker_u8','fs0','fs1','fs2','fs3'],['kerflip_u8']))
 elif o=='kerflip_u8':continue
 else:ns.append(n)
del m.graph.node[:];m.graph.node.extend(ns);del m.graph.value_info[:];m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);o=R/'solvers_agent_task363_fast';o.mkdir(exist_ok=True);onnx.save(m,o/'task363_qlinear_match.onnx')
