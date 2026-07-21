#!/usr/bin/env python3
"""Build task196 variants using long horizontal/vertical propagation pools."""

import argparse
from pathlib import Path
import onnx

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--directions", required=True, help="String like HVH")
    ap.add_argument("--radius", type=int, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    dirs = args.directions.upper()
    if not 1 <= len(dirs) <= 5 or set(dirs) - set("HV"):
        raise ValueError(dirs)
    m = onnx.load(ROOT / "tmp_v118/task196.onnx")
    nodes = list(m.graph.node)
    less_i = next(i for i,n in enumerate(nodes) if n.output == ["green"])
    pools = [n for n in nodes[:less_i] if n.op_type == "MaxPool"]
    r = args.radius
    for n,d in zip(pools,dirs):
        kernel = [1,2*r+1] if d == "H" else [2*r+1,1]
        pads = [0,r,0,r] if d == "H" else [r,0,r,0]
        for a in n.attribute:
            if a.name == "kernel_shape": a.ints[:] = kernel
            elif a.name == "pads": a.ints[:] = pads
    final = pools[len(dirs)-1].output[0]
    nodes[less_i].input[0] = final
    kept=[]
    for n in nodes[:less_i]:
        kept.append(n)
        if final in n.output: break
    kept.extend(nodes[less_i:])
    del m.graph.node[:]; m.graph.node.extend(kept)
    del m.graph.value_info[:]
    onnx.checker.check_model(m, full_check=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    onnx.save(m,args.output)

if __name__ == '__main__': main()
