#!/usr/bin/env python3
from pathlib import Path
import numpy as np,onnx
from onnx import helper,numpy_helper
ROOT=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent/'task366_bool_fuse.onnx'
m=onnx.load(ROOT/'tmp_v92/task366.onnx')
m.graph.initializer.extend([numpy_helper.from_array(np.array(False),'afalse'),numpy_helper.from_array(np.array(True),'atrue')])
drop={'f_nF82','f_nsne244','f_ndot134','f_nup148','f_nlf150','f_nam299','f_nam387','f_nam475','f_ncons438'}
replace={
 'f_BM83':helper.make_node('Where',['f_eqF81','afalse','f_GM32'],['f_BM83']),
 'f_nsdot245':helper.make_node('Where',['f_nseq243','afalse','f_rs113'],['f_nsdot245']),
 'f_dotmask135':helper.make_node('Where',['f_eqfc133','afalse','f_rs114'],['f_dotmask135']),
 'f_cor1149':helper.make_node('Where',['f_up142','afalse','f_rs114'],['f_cor1149']),
 'f_corners151':helper.make_node('Where',['f_lf147','afalse','f_cor1149'],['f_corners151']),
 'f_mm300':helper.make_node('Where',['f_rs298','f_vmeq297','atrue'],['f_mm300']),
 'f_mm388':helper.make_node('Where',['f_rs386','f_vmeq385','atrue'],['f_mm388']),
 'f_mm476':helper.make_node('Where',['f_rs474','f_vmeq473','atrue'],['f_mm476']),
 'f_unconsumed439':helper.make_node('Where',['f_cons1436','afalse','f_ncons350'],['f_unconsumed439']),
}
nodes=[]
for n in m.graph.node:
 if any(o in drop for o in n.output):continue
 hit=next((o for o in n.output if o in replace),None)
 nodes.append(replace[hit] if hit else n)
del m.graph.node[:];m.graph.node.extend(nodes);del m.graph.value_info[:]
used={x for n in m.graph.node for x in n.input};keep=[x for x in m.graph.initializer if x.name in used];del m.graph.initializer[:];m.graph.initializer.extend(keep)
onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
