#!/usr/bin/env python3
"""Build four-round task196 variants with one dilated 3x3 MaxPool."""

import argparse
from pathlib import Path
import onnx
from onnx import helper

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--index',type=int,choices=range(4),required=True); ap.add_argument('--output',type=Path,required=True); a=ap.parse_args()
    m=onnx.load(ROOT/'tmp_v118/task196.onnx'); ns=list(m.graph.node); li=next(i for i,n in enumerate(ns) if n.output==['green']); pools=[n for n in ns[:li] if n.op_type=='MaxPool']
    p=pools[a.index]; p.attribute.extend([helper.make_attribute('dilations',[2,2])])
    for x in p.attribute:
        if x.name=='pads': x.ints[:]=[2,2,2,2]
    final=pools[3].output[0]; ns[li].input[0]=final; kept=[]
    for n in ns[:li]:
        kept.append(n)
        if final in n.output: break
    kept.extend(ns[li:]); del m.graph.node[:];m.graph.node.extend(kept);del m.graph.value_info[:]
    onnx.checker.check_model(m,full_check=True);a.output.parent.mkdir(parents=True,exist_ok=True);onnx.save(m,a.output)

if __name__=='__main__':main()
