#!/usr/bin/env python3
"""Structural propagation variants for ARC task e509e548 / task364."""

from pathlib import Path
import sys
import onnx
from onnx import helper
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from solvers.opt_common import fast_cost

SRC = ROOT / "tmp_v98" / "task364.onnx"
OUT = Path(__file__).resolve().parent


def save(name, prop):
    m = onnx.load(SRC)
    nodes = list(m.graph.node)
    first = next(i for i,n in enumerate(nodes) if n.output == ["PE1"])
    last = next(i for i,n in enumerate(nodes) if n.output == ["SE5"])
    nodes = nodes[:first] + prop + nodes[last+1:]
    del m.graph.node[:]
    m.graph.node.extend(nodes)
    del m.graph.value_info[:]
    m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
    onnx.checker.check_model(m, full_check=True)
    p = OUT / f"task364_{name}.onnx"
    onnx.save(m,p)
    print(name, fast_cost(p.read_bytes()))


def rounds(n):
    ns=[]; x="e0"
    for i in range(n):
        p=f"z{i}p"; y="SE5" if i==n-1 else f"z{i}s"
        ns += [helper.make_node("MaxPool",[x],[p],kernel_shape=[3,3],pads=[1]*4),
               helper.make_node("Mul",[p,"Gu"],[y])]
        x=y
    return ns

def radii(rs):
    ns=[]; x="e0"
    for i,r in enumerate(rs):
        p=f"r{i}p"; y="SE5" if i==len(rs)-1 else f"r{i}s"
        ns += [helper.make_node("MaxPool",[x],[p],kernel_shape=[2*r+1]*2,pads=[r]*4),
               helper.make_node("Mul",[p,"Gu"],[y])]
        x=y
    return ns


def axes(order, radius=4):
    ns=[]; x="e0"
    for i,axis in enumerate(order):
        k=[1,2*radius+1] if axis=="h" else [2*radius+1,1]
        pads=[0,radius,0,radius] if axis=="h" else [radius,0,radius,0]
        p=f"a{i}p"; y="SE5" if i==len(order)-1 else f"a{i}s"
        ns += [helper.make_node("MaxPool",[x],[p],kernel_shape=k,pads=pads),
               helper.make_node("Mul",[p,"Gu"],[y])]
        x=y
    return ns


OUT.mkdir(exist_ok=True)
for n in (1,2,3,4): save(f"rounds{n}",rounds(n))
for rs in ((2,1,1,1),(1,2,1,1),(1,1,2,1),(1,1,1,2)):
    save("r"+"".join(map(str,rs)),radii(rs))
for order in ("hv","vh","hvh","vhv","hvhv","vhvh"):
    save(f"axis_{order}",axes(order))
