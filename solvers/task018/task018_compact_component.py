#!/usr/bin/env python3
"""Compact exact task018 component extraction on top of v98."""
from pathlib import Path
import sys,numpy as np,onnx
from onnx import helper,numpy_helper
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'solvers'))
from opt_common import topological_sort
OUT=Path(__file__).resolve().parent/'task018_compact_component.onnx'
m=onnx.load(ROOT/'tmp_v98/task018.onnx')
removed={'seed1_window','seed2_window','safe_name_120','safe_name_121','safe_name_435','safe_name_436',
         'safe_name_431','safe_name_122','safe_name_437'}
nodes=[]
for x in m.graph.node:
    if any(o in removed for o in x.output):continue
    # Radius-3 seed plus one constrained growth is exactly the fixed-safe v86 rewrite.
    x.input[:]=['safe_name_119' if y=='safe_name_121' else
                'safe_name_434' if y=='safe_name_436' else
                'safe_name_430' if y=='safe_name_431' else y for y in x.input]
    if x.output and x.output[0] in {'seed1_rows','seed2_rows'}:
        for a in x.attribute:
            if a.name=='kernel_shape':a.ints[:]=[7,1]
            if a.name=='pads':a.ints[:]=[3,0,3,0]
    if x.output and x.output[0] in {'seed1_cols','seed2_cols'}:
        for a in x.attribute:
            if a.name=='kernel_shape':a.ints[:]=[1,7]
            if a.name=='pads':a.ints[:]=[0,3,0,3]
    # Fuse rectangular seed intersection and occupancy mask.
    if x.output and x.output[0]=='safe_name_117':
        x.op_type='Min';x.input[:]=['seed1_rows','seed1_cols','safe_name_116']
    if x.output and x.output[0]=='safe_name_432':
        x.op_type='Min';x.input[:]=['seed2_rows','seed2_cols','safe_name_430']
    # Reduce the 4-D component directly; reshape only the 11-value projection.
    if x.output and x.output[0] in {'safe_name_123','safe_name_148','safe_name_438','safe_name_467'}:
        old=x.output[0];src='safe_name_119' if old in {'safe_name_123','safe_name_148'} else 'safe_name_434'
        axis=2 if old in {'safe_name_123','safe_name_438'} else 3
        tmp='ana_'+old
        x.input[:]=[src];x.output[:]=[tmp]
        for a in x.attribute:
            if a.name=='axes':a.ints[:]=[axis]
        nodes.append(x);nodes.append(helper.make_node('Reshape',[tmp,'ana_shape11'],[old]));continue
    nodes.append(x)
del m.graph.node[:];m.graph.node.extend(nodes)
m.graph.initializer.append(numpy_helper.from_array(np.asarray([11],np.int64),'ana_shape11'))
keep=[v for v in m.graph.value_info if v.name not in removed]
del m.graph.value_info[:];m.graph.value_info.extend(keep);m=topological_sort(m);m=onnx.shape_inference.infer_shapes(m,strict_mode=False)
onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
