#!/usr/bin/env python3
"""Compile shared row/column factors to a cost-376 single Einsum."""

import argparse
import math
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("artifact", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    a = torch.load(args.artifact, map_location="cpu", weights_only=True)
    phase = np.zeros((9,30), np.float32)
    for k in range(9):
        for x in range(9):
            phase[k,x] = math.sqrt(.2)*math.sin(math.pi*(k+1)*(x+1)/10)
    response = np.stack([np.ones(9,np.float32),
                         [2*math.cos(math.pi*(k+1)/10) for k in range(9)]]).astype(np.float32)
    arrays = {"phase":phase, "response":response,
              "left":a["left"].numpy().astype(np.float32),
              "right":a["right"].numpy().astype(np.float32),
              "mix":a["mix"].numpy().astype(np.float32)}
    node=helper.make_node("Einsum",["input","phase","phase","right","mix","response",
        "mix","response","left","phase","phase"],["output"],
        equation="nirc,ur,vc,ti,ts,su,tq,qv,to,uR,vC->noRC")
    graph=helper.make_graph([node],"task015_shared",
        [helper.make_tensor_value_info("input",TensorProto.FLOAT,[1,10,30,30])],
        [helper.make_tensor_value_info("output",TensorProto.FLOAT,[1,10,30,30])],
        [numpy_helper.from_array(v,k) for k,v in arrays.items()])
    model=helper.make_model(graph,opset_imports=[helper.make_opsetid("",12)],ir_version=8)
    onnx.checker.check_model(model,full_check=True)
    args.output.parent.mkdir(exist_ok=True); onnx.save(model,args.output); print(args.output)


if __name__ == "__main__": main()
