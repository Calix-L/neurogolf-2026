#!/usr/bin/env python3
"""Probe whether symmetric task367 detector filters can share a channel."""

from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "pair_fusions"
OUT.mkdir(exist_ok=True)

base = onnx.load(ROOT / "tmp_v93" / "task367.onnx")
W = numpy_helper.to_array(next(x for x in base.graph.initializer if x.name == "Wm"))
B = numpy_helper.to_array(next(x for x in base.graph.initializer if x.name == "Bm"))

for pair in ((0, 1), (2, 3)):
    others = [x for x in range(4) if x not in pair]
    for bias in range(-4, 3):
        model = onnx.load(ROOT / "tmp_v93" / "task367.onnx")
        nw = np.concatenate([W[others], W[pair[0]:pair[0]+1] + W[pair[1]:pair[1]+1]], axis=0)
        nb = np.concatenate([B[others], np.asarray([bias], np.int32)])
        for name, arr in (("Wm", nw), ("Bm", nb)):
            item = next(x for x in model.graph.initializer if x.name == name)
            item.CopyFrom(numpy_helper.from_array(arr, name))
        item = next(x for x in model.graph.initializer if x.name == "Wcol")
        item.CopyFrom(numpy_helper.from_array(np.ones((1, 3, 1, 1), np.int8), "Wcol"))
        del model.graph.value_info[:]
        model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
        path = OUT / f"task367_pair{pair[0]}{pair[1]}_b{bias:+d}.onnx"
        onnx.checker.check_model(model, full_check=True)
        onnx.save(model, path)
