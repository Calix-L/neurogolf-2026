#!/usr/bin/env python3
"""Probe whether the two remaining corner detector channels can be fused."""
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v168_task148_concat_cast" / "task367.onnx"
HERE = Path(__file__).resolve().parent

for bias in (-6, -3, 0, 3):
    m = onnx.load(SRC); g = m.graph
    by = {x.name: x for x in g.initializer}
    w = numpy_helper.to_array(by["Wm"])
    b = numpy_helper.to_array(by["Bm"])
    nw = np.stack([w[0] + w[1], w[2]]).astype(np.int8)
    nb = np.asarray([bias, b[2]], np.int32)
    by["Wm"].CopyFrom(numpy_helper.from_array(nw, "Wm"))
    by["Bm"].CopyFrom(numpy_helper.from_array(nb, "Bm"))
    by["Wcol"].CopyFrom(numpy_helper.from_array(np.ones((1, 2, 1, 1), np.int8), "Wcol"))
    # Also retain the proven zero-input-channel removal in span detectors.
    for n in g.node:
        if n.output in (["v_s1h"], ["v_s1v"]): n.input[0] = "v_z"
    for name in ("Wh", "Wv"):
        arr = numpy_helper.to_array(by[name])[:, :1].copy()
        by[name].CopyFrom(numpy_helper.from_array(arr, name))
    del g.value_info[:]
    m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
    onnx.checker.check_model(m, full_check=True)
    out = HERE / f"task367_corner_fuse_b{bias}.onnx"
    onnx.save(m, out); print(out)
