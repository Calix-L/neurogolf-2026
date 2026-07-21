#!/usr/bin/env python3
"""Lower small integer-label rendering subgraphs in tasks111 and 300 to UINT8."""

import argparse
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, numpy_helper


SPECS = {
    111: {"casts": {"k_h"}, "initializers": {"zero_h", "chan_h"}, "values": {"k_h", "cls"}},
    300: {"casts": {"winner_f16"}, "initializers": {"zero_f16", "outside_f16", "channel_ids_f16"},
          "values": {"winner_f16", "inside_idx", "class_idx"}},
}

def lower(task, model):
    spec = SPECS[task]
    for n in model.graph.node:
        if n.op_type == "Cast" and any(x in spec["casts"] for x in n.output):
            next(a for a in n.attribute if a.name == "to").i = TensorProto.UINT8
    repl = []
    for t in model.graph.initializer:
        if t.name in spec["initializers"]:
            a = numpy_helper.to_array(t)
            assert np.array_equal(a, a.astype(np.uint8))
            repl.append(numpy_helper.from_array(a.astype(np.uint8), t.name))
        else: repl.append(t)
    del model.graph.initializer[:]; model.graph.initializer.extend(repl)
    for vi in model.graph.value_info:
        if vi.name in spec["values"]:
            vi.type.tensor_type.elem_type = TensorProto.UINT8
    onnx.checker.check_model(model, full_check=True)
    return model

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--task",type=int,choices=SPECS,required=True);ap.add_argument("--output-dir",type=Path,default=Path("solvers_label_u8"));a=ap.parse_args()
    m=lower(a.task,onnx.load(f"tmp_restore/task{a.task:03d}.onnx"));a.output_dir.mkdir(parents=True,exist_ok=True);p=a.output_dir/f"task{a.task:03d}.onnx";onnx.save(m,p);print(p)

if __name__=="__main__":main()
