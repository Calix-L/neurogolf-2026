#!/usr/bin/env python3
"""Use INT32 for bounded flattened label Gather indices in task018."""
from pathlib import Path
import onnx
from onnx import TensorProto

HERE=Path(__file__).resolve().parent
SRC=HERE/'task018_compact_core.onnx';OUT=HERE/'task018_compact_i32.onnx'

def main():
 m=onnx.load(SRC)
 names={'vec1_a2_flat64','vec1_a3_flat64','vec2_a2_flat64','vec2_a3_flat64'}
 for n in m.graph.node:
  if n.output and n.output[0] in names:
   next(a for a in n.attribute if a.name=='to').i=TensorProto.INT32
 del m.graph.value_info[:];m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True)
 onnx.save(m,OUT);print(OUT)
if __name__=='__main__':main()
