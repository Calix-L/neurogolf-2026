#!/usr/bin/env python3
"""Apply the fixed-safe radius-3 seed / one-growth component extraction to v98."""
from pathlib import Path
import sys,onnx
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'solvers'))
from opt_common import topological_sort
OUT=Path(__file__).resolve().parent/'task018_seed7.onnx'
m=onnx.load(ROOT/'tmp_v98/task018.onnx');removed={'safe_name_120','safe_name_121','safe_name_435','safe_name_436'};nodes=[]
for x in m.graph.node:
    if any(o in removed for o in x.output):continue
    x.input[:]=['safe_name_119' if y=='safe_name_121' else 'safe_name_434' if y=='safe_name_436' else y for y in x.input]
    if x.output and x.output[0] in {'seed1_rows','seed2_rows'}:
        for a in x.attribute:
            if a.name=='kernel_shape':a.ints[:]=[7,1]
            if a.name=='pads':a.ints[:]=[3,0,3,0]
    if x.output and x.output[0] in {'seed1_cols','seed2_cols'}:
        for a in x.attribute:
            if a.name=='kernel_shape':a.ints[:]=[1,7]
            if a.name=='pads':a.ints[:]=[0,3,0,3]
    nodes.append(x)
del m.graph.node[:];m.graph.node.extend(nodes);keep=[v for v in m.graph.value_info if v.name not in removed]
del m.graph.value_info[:];m.graph.value_info.extend(keep);m=topological_sort(m);m=onnx.shape_inference.infer_shapes(m,strict_mode=False)
onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
