#!/usr/bin/env python3
"""Try a second detector-channel fusion after the safe 0+1 fusion."""

from itertools import combinations
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

HERE = Path(__file__).resolve().parent
SRC = HERE / "pair_fusions" / "task367_pair01_b+0.onnx"
OUT = HERE / "second_fusions"
OUT.mkdir(exist_ok=True)
base = onnx.load(SRC)
W = numpy_helper.to_array(next(x for x in base.graph.initializer if x.name == "Wm"))
B = numpy_helper.to_array(next(x for x in base.graph.initializer if x.name == "Bm"))
for pair in combinations(range(3), 2):
    other = next(x for x in range(3) if x not in pair)
    for bias in range(-8, 4):
        model = onnx.load(SRC)
        nw = np.concatenate([W[other:other+1], W[pair[0]:pair[0]+1] + W[pair[1]:pair[1]+1]])
        nb = np.asarray([B[other], bias], np.int32)
        for name, arr in (("Wm", nw), ("Bm", nb)):
            item = next(x for x in model.graph.initializer if x.name == name)
            item.CopyFrom(numpy_helper.from_array(arr, name))
        item = next(x for x in model.graph.initializer if x.name == "Wcol")
        item.CopyFrom(numpy_helper.from_array(np.ones((1, 2, 1, 1), np.int8), "Wcol"))
        del model.graph.value_info[:]
        model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
        path = OUT / f"task367_pair{pair[0]}{pair[1]}_b{bias:+d}.onnx"
        onnx.checker.check_model(model, full_check=True)
        onnx.save(model, path)
