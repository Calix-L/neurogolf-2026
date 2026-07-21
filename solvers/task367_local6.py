#!/usr/bin/env python3
from pathlib import Path
import onnx
from onnx import helper

ROOT=Path(__file__).resolve().parents[1]
m=onnx.load(ROOT/'solvers_task367_directional_enclosure/task367.onnx')
nodes=list(m.graph.node)
for index,pads in zip(range(4,8),([0,5,0,0],[0,0,0,5],[5,0,0,0],[0,0,5,0])):
 n=nodes[index];del n.attribute[:];n.attribute.extend([
  helper.make_attribute('kernel_shape',[1,6] if index<6 else [6,1]),
  helper.make_attribute('pads',pads)])
combined=helper.make_node('Min',['left','right','up','down','bg'],['fill_u8'])
del m.graph.node[:];m.graph.node.extend(nodes[:8]+[combined]+nodes[12:])
del m.graph.value_info[:];m=onnx.shape_inference.infer_shapes(m,strict_mode=True)
p=Path(__file__).with_name('task367_local6.onnx');p.parent.mkdir(exist_ok=True);onnx.save(m,p);print(p)
