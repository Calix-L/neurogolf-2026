#!/usr/bin/env python3
"""Task255: normalize horizontal counts and share the directional code branch."""

from pathlib import Path
import onnx

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'tmp_v165_task191_saturated/task255.onnx'
OUTPUT=Path(__file__).with_name('task255_shared_orientation.onnx')

def build():
    m=onnx.load(SOURCE);g=m.graph
    by={n.output[0]:n for n in g.node}
    # Emit horizontal segment counts as [N,O,W,K], matching vertical [N,O,H,K].
    hct=by['hct']
    next(a for a in hct.attribute if a.name=='equation').s=b'nchw,oc,nkh->nowk'

    # Keep everything through the two UINT8 count maps, normalize by orientation,
    # then retain only the former vertical dilation/code branch.
    keep=[]
    drop={'hd','eh','eh0','eh1','eh2','ehb0','ehb01','ehb2','hcode'}
    for n in g.node:
        if n.output and n.output[0] in drop:
            continue
        if n.output and n.output[0]=='vd':
            keep.append(onnx.helper.make_node('Where',['hasv','vctu','hctu'],['ctu']))
            n.input[0]='ctu'
        if n.output and n.output[0]=='col_code':
            n.input[2]='vcode'
        keep.append(n)
    del g.node[:];g.node.extend(keep)
    used={x for n in keep for x in n.input if x}
    retained=[x for x in g.initializer if x.name in used]
    del g.initializer[:];g.initializer.extend(retained)
    del g.value_info[:]
    m=onnx.shape_inference.infer_shapes(m,strict_mode=True)
    onnx.checker.check_model(m,full_check=True)
    return m

if __name__=='__main__':
    onnx.save(build(),OUTPUT);print(OUTPUT)
