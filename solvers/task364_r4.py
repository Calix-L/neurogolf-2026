#!/usr/bin/env python3
from pathlib import Path
from copy import deepcopy
import numpy as np, onnx
from onnx import numpy_helper

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'tmp_v281_exact_rolling/task364.onnx'
OUT=Path(__file__).with_name('task364_reseed_r4.onnx')

def main():
 m=onnx.load(SRC); z=np.load(Path(__file__).with_name('best_r4.npz'))
 init=[]
 for t in m.graph.initializer:
  if t.name in ('tabA','tabB'): init.append(numpy_helper.from_array(z[t.name[-1].lower()].astype(np.uint8),t.name))
  else:init.append(deepcopy(t))
 nodes=[]
 for n in m.graph.node:
  if n.output and n.output[0] in ('SE4','PE5'):continue
  q=deepcopy(n);q.input[:]=['PE4' if x=='PE5' else x for x in q.input];nodes.append(q)
 del m.graph.initializer[:];m.graph.initializer.extend(init)
 del m.graph.node[:];m.graph.node.extend(nodes);del m.graph.value_info[:]
 m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True)
 onnx.save(m,OUT);print(OUT)
if __name__=='__main__':main()
