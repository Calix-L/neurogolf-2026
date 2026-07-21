#!/usr/bin/env python3
"""Replace task004's three 16-entry cyclic Gather indices with compact Pads."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper,numpy_helper

HERE=Path(__file__).resolve().parent;SRC=HERE/'task004_min_gate.onnx';OUT=HERE/'task004_pad_shifts.onnx'
m=onnx.load(SRC);g=m.graph
g.initializer.extend([
 numpy_helper.from_array(np.asarray([-1,1],np.int64),'shift_forward_pads'),
 numpy_helper.from_array(np.asarray([1,-1],np.int64),'shift_back_pads'),
 numpy_helper.from_array(np.asarray([2],np.int64),'row_axis'),
 numpy_helper.from_array(np.asarray([3],np.int64),'col_axis'),
])
reb=[]
for n in g.node:
 out=n.output[0] if n.output else ''
 if out=='below':reb.append(helper.make_node('Pad',['vals','shift_forward_pads','u0','row_axis'],['below'],mode='constant'))
 elif out=='right':reb.append(helper.make_node('Pad',['vals','shift_forward_pads','u0','col_axis'],['right'],mode='constant'))
 elif out=='shifted':reb.append(helper.make_node('Pad',['move_vals','shift_back_pads','u0','col_axis'],['shifted'],mode='constant'))
 else:reb.append(n)
del g.node[:];g.node.extend(reb);used={x for n in g.node for x in n.input}
for init in list(g.initializer):
 if init.name not in used:g.initializer.remove(init)
del g.value_info[:];m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
