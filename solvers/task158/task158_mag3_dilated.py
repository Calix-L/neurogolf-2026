#!/usr/bin/env python3
"""Use four representative pixels per 3x-magnified task158 detector."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper, TensorProto


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent


def main():
    source = HERE / "task158_tail_anchor_fold.onnx"
    model = onnx.load(source)
    graph = model.graph
    public = onnx.load(
        ROOT / "datasets/zealous9230_neurogolf7300/submission7300+" / "task158.onnx"
    )
    public_w = numpy_helper.to_array(
        next(item for item in public.graph.initializer if item.name == "detw3")
    ).astype(np.int8)
    # Align public orientation order to the safe model: identity, 180, H, V.
    public_w = public_w[[0, 3, 1, 2]]

    old_w = next(item for item in graph.initializer if item.name == "w_pair3")
    old_b = next(item for item in graph.initializer if item.name == "b_pair3")
    wi = list(graph.initializer).index(old_w)
    bi = list(graph.initializer).index(old_b)
    del graph.initializer[max(wi, bi)]
    del graph.initializer[min(wi, bi)]
    graph.initializer.extend([
        numpy_helper.from_array(public_w, "w_pair3"),
        numpy_helper.from_array(np.full(4, -3, np.int32), "b_pair3"),
    ])

    detector = next(node for node in graph.node if "pair_u83" in node.output)
    for attr in detector.attribute:
        if attr.name == "kernel_shape":
            attr.ints[:] = [5, 5]
    detector.attribute.append(onnx.helper.make_attribute("dilations", [2, 2]))

    del graph.value_info[:]
    graph.value_info.append(
        onnx.helper.make_tensor_value_info("_fold_patch", TensorProto.UINT8, [1, 1, 3, 3])
    )
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    target = HERE / "task158_mag3_dilated_exact_probe.onnx"
    onnx.save(model, target)
    print(target)

    # A stricter version samples every even-coordinate pixel in both 3x3
    # endpoint blocks (eight positive checks rather than four).
    model = onnx.load(source)
    graph = model.graph
    dense_w = numpy_helper.to_array(
        next(item for item in graph.initializer if item.name == "w_pair3")
    )
    sampled_w = dense_w[:, :, ::2, ::2].copy()
    sampled_w[sampled_w < 0] = 0
    old_w = next(item for item in graph.initializer if item.name == "w_pair3")
    old_b = next(item for item in graph.initializer if item.name == "b_pair3")
    wi = list(graph.initializer).index(old_w)
    bi = list(graph.initializer).index(old_b)
    del graph.initializer[max(wi, bi)]
    del graph.initializer[min(wi, bi)]
    graph.initializer.extend([
        numpy_helper.from_array(sampled_w.astype(np.int8), "w_pair3"),
        numpy_helper.from_array(np.full(4, -7, np.int32), "b_pair3"),
    ])
    detector = next(node for node in graph.node if "pair_u83" in node.output)
    for attr in detector.attribute:
        if attr.name == "kernel_shape":
            attr.ints[:] = [5, 5]
    detector.attribute.append(onnx.helper.make_attribute("dilations", [2, 2]))
    del graph.value_info[:]
    graph.value_info.append(
        onnx.helper.make_tensor_value_info("_fold_patch", TensorProto.UINT8, [1, 1, 3, 3])
    )
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    target = HERE / "task158_mag3_dilated8.onnx"
    onnx.save(model, target)
    print(target)

    # Dense boundary-aware probe: magnification-3 endpoint blocks are uniform,
    # so retain only their top-left representatives while preserving the
    # inward exclusion borders.  Negative end padding keeps detector indices
    # and output dimensions aligned with the 9x9 source kernel.
    model = onnx.load(source)
    graph = model.graph
    dense_w = numpy_helper.to_array(
        next(item for item in graph.initializer if item.name == "w_pair3")
    )
    cropped_w = dense_w[:, :, :-2, :-2].copy()
    cropped_b = (1 - np.count_nonzero(cropped_w == 1, axis=(1, 2, 3))).astype(np.int32)
    old_w = next(item for item in graph.initializer if item.name == "w_pair3")
    old_b = next(item for item in graph.initializer if item.name == "b_pair3")
    wi = list(graph.initializer).index(old_w)
    bi = list(graph.initializer).index(old_b)
    del graph.initializer[max(wi, bi)]
    del graph.initializer[min(wi, bi)]
    graph.initializer.extend([
        numpy_helper.from_array(cropped_w.astype(np.int8), "w_pair3"),
        numpy_helper.from_array(cropped_b, "b_pair3"),
    ])
    detector = next(node for node in graph.node if "pair_u83" in node.output)
    for attr in detector.attribute:
        if attr.name == "kernel_shape":
            attr.ints[:] = [7, 7]
        if attr.name == "pads":
            attr.ints[:] = [0, 0, -2, -2]
    del graph.value_info[:]
    graph.value_info.append(
        onnx.helper.make_tensor_value_info("_fold_patch", TensorProto.UINT8, [1, 1, 3, 3])
    )
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    target = HERE / "task158_mag3_crop_br2.onnx"
    onnx.save(model, target)
    print(target)

    for bottom, right in ((1, 1), (1, 2), (2, 0), (2, 1)):
        model = onnx.load(source)
        graph = model.graph
        dense_w = numpy_helper.to_array(
            next(item for item in graph.initializer if item.name == "w_pair3")
        )
        cropped_w = dense_w[:, :, : 9 - bottom, : 9 - right].copy()
        cropped_b = (1 - np.count_nonzero(cropped_w == 1, axis=(1, 2, 3))).astype(np.int32)
        old_w = next(item for item in graph.initializer if item.name == "w_pair3")
        old_b = next(item for item in graph.initializer if item.name == "b_pair3")
        wi = list(graph.initializer).index(old_w)
        bi = list(graph.initializer).index(old_b)
        del graph.initializer[max(wi, bi)]
        del graph.initializer[min(wi, bi)]
        graph.initializer.extend([
            numpy_helper.from_array(cropped_w.astype(np.int8), "w_pair3"),
            numpy_helper.from_array(cropped_b, "b_pair3"),
        ])
        detector = next(node for node in graph.node if "pair_u83" in node.output)
        for attr in detector.attribute:
            if attr.name == "kernel_shape":
                attr.ints[:] = [9 - bottom, 9 - right]
            if attr.name == "pads":
                attr.ints[:] = [0, 0, -bottom, -right]
        del graph.value_info[:]
        graph.value_info.append(
            onnx.helper.make_tensor_value_info("_fold_patch", TensorProto.UINT8,
                                               [1, 1, 3, 3])
        )
        model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
        onnx.checker.check_model(model, full_check=True)
        target = HERE / f"task158_mag3_crop_b{bottom}r{right}.onnx"
        onnx.save(model, target)
        print(target)


if __name__ == "__main__":
    main()
