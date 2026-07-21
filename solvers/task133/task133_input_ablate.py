#!/usr/bin/env python3
from pathlib import Path
import onnx

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent/'input_ablate';OUT.mkdir(parents=True,exist_ok=True)
BASE=ROOT/'tmp_v98/task133.onnx'
m0=onnx.load(BASE);mi=onnx.shape_inference.infer_shapes(m0,strict_mode=True)
items=list(mi.graph.input)+list(mi.graph.output)+list(mi.graph.value_info)
types={x.name:x.type.tensor_type.elem_type for x in items if x.type.HasField('tensor_type')}
shapes={x.name:tuple(d.dim_value for d in x.type.tensor_type.shape.dim) for x in items if x.type.HasField('tensor_type')}
for ni,orig in enumerate(m0.graph.node):
 if len(orig.output)!=1:continue
 old=orig.output[0]
 for ii,repl in enumerate(orig.input):
  if not repl or types.get(repl)!=types.get(old) or shapes.get(repl)!=shapes.get(old):continue
  m=onnx.load(BASE);nodes=[]
  for j,n in enumerate(m.graph.node):
   if j==ni:continue
   for k,x in enumerate(n.input):
    if x==old:n.input[k]=repl
   nodes.append(n)
  del m.graph.node[:];m.graph.node.extend(nodes);del m.graph.value_info[:]
  used={x for n in m.graph.node for x in n.input};keep=[x for x in m.graph.initializer if x.name in used]
  del m.graph.initializer[:];m.graph.initializer.extend(keep)
  p=OUT/f'n{ni:03}_{orig.op_type}_i{ii}.onnx'
  try:onnx.checker.check_model(m,full_check=True);onnx.save(m,p)
  except Exception:continue
  print(p)
