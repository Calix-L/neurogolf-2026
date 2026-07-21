#!/usr/bin/env python3
"""Use compact int8 TopK masks if ORT supports the kernel."""
from pathlib import Path
import onnx
from onnx import TensorProto

HERE=Path(__file__).resolve().parent
m=onnx.load(HERE/'task076_remap.onnx')
for n in m.graph.node:
    if n.output and n.output[0] in {'target_red_flat','source_hidden_flat','source_visible_flat'}:
        assert n.op_type=='Cast'
        next(a for a in n.attribute if a.name=='to').i=TensorProto.INT8
onnx.checker.check_model(m,full_check=True)
p=HERE/'task076_topk_i8.onnx';onnx.save(m,p);print(p)
