#!/usr/bin/env python3
"""Tiny low-memory probes on the zero-regression task158 candidate."""

from pathlib import Path

import onnx
from onnx import helper, TensorProto, numpy_helper
import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task158_mag3_crop_b2r0.onnx"


def reinfer(model, target):
    graph = model.graph
    used = {name for node in graph.node for name in node.input if name}
    for initializer in list(graph.initializer):
        if initializer.name not in used:
            graph.initializer.remove(initializer)
    del graph.value_info[:]
    graph.value_info.append(
        helper.make_tensor_value_info("_fold_patch", TensorProto.UINT8, [1, 1, 3, 3])
    )
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, target)
    print(target)


def main():
    model = onnx.load(SOURCE)
    graph = model.graph
    for node in list(graph.node):
        if any(name in {"tmpl_hflip", "base_u8"} for name in node.output):
            graph.node.remove(node)
    for node in graph.node:
        for index, name in enumerate(node.input):
            if name == "base_u8":
                node.input[index] = "tmpl_u8"
    reinfer(model, HERE / "task158_no_base_normalize.onnx")

    for mags in ((1,), (2,), (1, 2)):
        model = onnx.load(SOURCE)
        graph = model.graph
        for mag in mags:
            name = f"w_pair{mag}"
            old = next(item for item in graph.initializer if item.name == name)
            values = numpy_helper.to_array(old)[:, :, :, 1:].copy()
            index = list(graph.initializer).index(old)
            del graph.initializer[index]
            graph.initializer.insert(index, numpy_helper.from_array(values, name))
            detector = next(node for node in graph.node if f"pair_u8{mag}" in node.output)
            for attr in detector.attribute:
                if attr.name == "kernel_shape":
                    attr.ints[:] = list(values.shape[-2:])
                if attr.name == "pads":
                    pads = list(attr.ints)
                    pads[1] = 0
                    attr.ints[:] = pads
        suffix = "".join(map(str, mags))
        reinfer(model, HERE / f"task158_crop_pair_left_{suffix}.onnx")


if __name__ == "__main__":
    main()
