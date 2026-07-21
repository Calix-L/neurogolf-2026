#!/usr/bin/env python3
"""Repair sampled task204 size9 and test one conservative even-size reduction."""
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
OUT.mkdir(exist_ok=True)

# Existing fixed-safe sampling for 5/7/10; size9 is strengthened to 16 probes.
base = {5: (5, 3, 1, 2, "perim"), 7: (4, 4, 2, 2, "perim"),
        9: (5, 5, 2, 2, "perim"), 10: (4, 4, 3, 3, "perim")}

for size in (4, 6, 8):
    for orient in ("tb", "lr"):
        spec = dict(base)
        spec[size] = ((2, size, size - 1, 1, "all") if orient == "tb"
                      else (size, 2, 1, size - 1, "all"))
        m = onnx.load(ROOT / "tmp_v98" / "task204.onnx")
        samples = {}
        for item in m.graph.initializer:
            if not item.name.startswith("dw_"):
                continue
            n = int(item.name.split("_")[1])
            if n not in spec:
                continue
            kh, kw, _, _, mode = spec[n]
            a = np.ones((1, 1, kh, kw), np.uint8)
            if mode == "perim":
                a[:, :, 1:-1, 1:-1] = 0
            samples[n] = int(a.sum())
            item.CopyFrom(numpy_helper.from_array(a, item.name))
        # Ensure a 16-sample scale remains available after pruning.
        if not any(x.name == "dws_5" for x in m.graph.initializer):
            m.graph.initializer.append(numpy_helper.from_array(
                np.asarray([1 / 31], np.float32), "dws_5"))
        for node in m.graph.node:
            if node.op_type != "QLinearConv" or not node.output or not node.output[0].startswith("anchor_"):
                continue
            n = int(node.output[0].split("_")[1])
            if n not in spec:
                continue
            kh, kw, dh, dw, _ = spec[n]
            next(a for a in node.attribute if a.name == "kernel_shape").ints[:] = [kh, kw]
            node.attribute.extend([onnx.helper.make_attribute("dilations", [dh, dw])])
            node.input[4] = {8: "dws_3", 12: "dws_4", 16: "dws_5"}[samples[n]]
        for node in m.graph.node:
            if node.op_type == "Pad":
                node.input[:] = node.input[:2]
        del m.graph.value_info[:]
        used = {x for node in m.graph.node for x in node.input}
        keep = [x for x in m.graph.initializer if x.name in used]
        del m.graph.initializer[:]
        m.graph.initializer.extend(keep)
        path = OUT / f"task204_k5_s{size}_{orient}.onnx"
        onnx.checker.check_model(m, full_check=True)
        onnx.save(m, path)
        print(path)
