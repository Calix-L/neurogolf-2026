#!/usr/bin/env python3
"""Independent structural probes for the v165 task158 model."""

from pathlib import Path
import sys

import onnx
from onnx import helper, numpy_helper, TensorProto
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v165_task191_saturated" / "task158.onnx"


def reinfer(model: onnx.ModelProto, target: Path) -> None:
    graph = model.graph
    used = {name for node in graph.node for name in node.input if name}
    for item in list(graph.initializer):
        if item.name not in used:
            graph.initializer.remove(item)
    del graph.value_info[:]
    # Slice has data-dependent starts/ends.  Supplying its exact shape lets
    # strict inference propagate through the small patch-normalization tail.
    graph.value_info.append(
        helper.make_tensor_value_info("patch", TensorProto.FLOAT, [1, 1, 3, 3])
    )
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, target)
    print(target)


def crop(side: str) -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    color = next(node for node in graph.node if "lab_f" in node.output)
    dilation = next(attr for attr in color.attribute if attr.name == "dilations")
    values = list(dilation.ints)
    if "H" in side:
        values[0] += 1
    if "W" in side:
        values[1] += 1
    dilation.ints[:] = values

    pad = next(item for item in graph.initializer if item.name == "pad_spatial")
    import numpy as np
    from onnx import numpy_helper
    values = numpy_helper.to_array(pad).copy()
    if "H" in side:
        values[2] += 1
    if "W" in side:
        values[3] += 1
    index = list(graph.initializer).index(pad)
    del graph.initializer[index]
    graph.initializer.insert(index, numpy_helper.from_array(values, "pad_spatial"))
    reinfer(model, HERE / f"task158_crop_{side}.onnx")


def no_solid_exclusion() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    for node in list(graph.node):
        if any(name in {"nbfull", "kcand"} for name in node.output):
            graph.node.remove(node)
    row_pool = next(node for node in graph.node if "krowmask" in node.output)
    row_pool.input[0] = "keyany"
    row_data = next(node for node in graph.node if "krowdata" in node.output)
    row_data.input[0] = "keyany"
    reinfer(model, HERE / "task158_no_solid_exclusion.onnx")


RANK_WEIGHTS = np.array([
    [-1.0558311512452285, -0.4059282354695364,  1.5569876404370010,
     -0.3444355161880037, -0.3754209530175364, -0.2368499257084656,
      1.4281819105566245, -0.3104508299325945, -1.1010099984557928],
    [-0.8844643394934085,  0.4346607652198365, -0.6650061549277668,
      0.9091383298939390, -0.2217794499628509, -1.0028783919928680,
     -1.4509298922212546,  0.6652239107737712,  0.7797135608803583],
    [-0.2871722728270212, -0.6717018965011189, -1.8365010619321145,
     -0.9958500525984272,  0.7158584960790577, -0.0855295097284672,
     -1.1725270362429727, -1.0361184283596110,  1.8237252437231561],
    [-0.8928327276168381,  0.5967121640314579, -1.4808546311442121,
     -1.1691434118656380, -0.5285922795228906,  2.0499527918046794,
     -0.7307657218836678,  0.6483077902396881, -0.7004355980010349],
], dtype=np.float64)
RANK_BIASES = np.array([
    -0.8064013094914763, 0.1299119834659810,
     0.8811889526564158, 0.0934440067865671,
], dtype=np.float64)


def direct_anchor_rank() -> None:
    """Replace five full anchor maps by one four-channel max-linear ranker.

    The four 3x3 filters were fitted only to official generator occupancy
    states.  They score each of the 20 legal complete-template shapes above
    every incomplete/magnified local occupancy state.  Direction reduction
    is delayed until after spatial row selection, avoiding a 23x22 union map.
    """
    model = onnx.load(SOURCE)
    graph = model.graph
    removed = {"keyo", "keyr", "keyany", "nbfull", "kcand"}
    old_nodes = [node for node in graph.node if any(x in removed for x in node.output)]
    insert_at = min(list(graph.node).index(node) for node in old_nodes)
    for node in old_nodes:
        graph.node.remove(node)

    scale = 32.0
    weights = np.rint(RANK_WEIGHTS * scale).astype(np.int8).reshape(4, 1, 3, 3)
    # A common offset keeps every legal/local score away from uint8 clipping;
    # it has no effect on ranking.
    biases = np.rint(RANK_BIASES * scale + 128.0).astype(np.int32)
    graph.initializer.extend([
        numpy_helper.from_array(weights, "anchor_rank_w"),
        numpy_helper.from_array(biases, "anchor_rank_b"),
        numpy_helper.from_array(np.array(0, np.int8), "anchor_wz"),
        numpy_helper.from_array(np.array([1, 3], np.int64), "anchor_axes13"),
        numpy_helper.from_array(np.array([1], np.int64), "anchor_axis1"),
    ])
    rank = helper.make_node(
        "QLinearConv",
        ["isbg", "s1", "z0", "anchor_rank_w", "s1", "anchor_wz",
         "s1", "z0", "anchor_rank_b"],
        ["anchor_rank4"],
        name="anchor_rank4",
    )
    graph.node.insert(insert_at, rank)

    row_pool = next(node for node in graph.node if "krowmask" in node.output)
    row_index = list(graph.node).index(row_pool)
    graph.node.remove(row_pool)
    graph.node.insert(
        row_index,
        helper.make_node(
            "ReduceMax", ["anchor_rank4", "anchor_axes13"], ["krowmask"],
            keepdims=1, name="anchor_row_max",
        ),
    )
    row_data = next(node for node in graph.node if "krowdata" in node.output)
    row_data.input[0] = "anchor_rank4"
    row_data.output[0] = "krowdata4"
    col_argmax = next(node for node in graph.node if "kcol2" in node.output)
    col_at = list(graph.node).index(col_argmax)
    graph.node.insert(
        col_at,
        helper.make_node(
            "ReduceMax", ["krowdata4", "anchor_axis1"], ["krowdata"],
            keepdims=1, name="anchor_col_max",
        ),
    )
    reinfer(model, HERE / "task158_anchor_rank4.onnx")


def sparsify(source: Path, target: Path) -> None:
    """Store zero-heavy constants as standards-compliant sparse tensors."""
    model = onnx.load(source)
    graph = model.graph
    for item in list(graph.initializer):
        values = numpy_helper.to_array(item)
        flat = values.reshape(-1)
        nz = np.flatnonzero(flat)
        if values.size <= 2 or not len(nz) or len(nz) >= values.size:
            continue
        sparse = helper.make_sparse_tensor(
            numpy_helper.from_array(flat[nz], item.name),
            numpy_helper.from_array(nz.astype(np.int64), item.name + "_indices"),
            list(values.shape),
        )
        graph.initializer.remove(item)
        graph.sparse_initializer.append(sparse)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, target)
    print(target)


def sample_detector(mags: str) -> None:
    """Use uniform-block representatives in magnified endpoint detectors."""
    source = HERE / "task158_anchor_rank4.onnx"
    model = onnx.load(source)
    graph = model.graph
    for mag in map(int, mags):
        weight = next(item for item in graph.initializer if item.name == f"detw{mag}")
        dense = numpy_helper.to_array(weight)
        sampled = dense[:, :, ::2, ::2].copy()
        index = list(graph.initializer).index(weight)
        del graph.initializer[index]
        graph.initializer.insert(index, numpy_helper.from_array(sampled, weight.name))
        detector = next(node for node in graph.node if f"valid{mag}" in node.output)
        saw_pads = False
        for attr in detector.attribute:
            if attr.name == "dilations":
                dilation = 2 * (mag - 1)
                attr.ints[:] = [dilation, dilation]
            elif attr.name == "pads":
                saw_pads = True
                attr.ints[:] = [0, 0, -1 if mag == 2 else 0, -1 if mag == 2 else 0]
        if mag == 2 and not saw_pads:
            detector.attribute.append(helper.make_attribute("pads", [0, 0, -1, -1]))
        bias = next(item for item in graph.initializer if item.name == f"bias{mag}")
        values = np.full(4, -3 if mag == 2 else -1, np.int32)
        index = list(graph.initializer).index(bias)
        del graph.initializer[index]
        graph.initializer.insert(index, numpy_helper.from_array(values, bias.name))
    reinfer(model, HERE / f"task158_anchor_rank4_sample{mags}.onnx")


def crop_detector2() -> None:
    """Trim only the redundant outer ring of the uniform 2x endpoints."""
    model = onnx.load(HERE / "task158_anchor_rank4.onnx")
    graph = model.graph
    weight = next(item for item in graph.initializer if item.name == "detw2")
    cropped = numpy_helper.to_array(weight)[:, :, 1:-1, 1:-1].copy()
    index = list(graph.initializer).index(weight)
    del graph.initializer[index]
    graph.initializer.insert(index, numpy_helper.from_array(cropped, weight.name))
    detector = next(node for node in graph.node if "valid2" in node.output)
    detector.attribute.append(helper.make_attribute("pads", [-1, -1, -1, -1]))
    bias = next(item for item in graph.initializer if item.name == "bias2")
    index = list(graph.initializer).index(bias)
    del graph.initializer[index]
    graph.initializer.insert(
        index, numpy_helper.from_array(np.full(4, -3, np.int32), bias.name)
    )
    reinfer(model, HERE / "task158_anchor_rank4_cropdet2.onnx")


def main() -> None:
    mode = sys.argv[1]
    if mode.startswith("crop_"):
        crop(mode.removeprefix("crop_").upper())
    elif mode == "no_solid":
        no_solid_exclusion()
    elif mode == "anchor4":
        direct_anchor_rank()
    elif mode == "sparse":
        sparsify(
            HERE / "task158_anchor_rank4.onnx",
            HERE / "task158_anchor_rank4_sparse.onnx",
        )
    elif mode.startswith("sample"):
        sample_detector(mode.removeprefix("sample"))
    elif mode == "cropdet2":
        crop_detector2()
    else:
        raise SystemExit(f"unknown mode: {mode}")


if __name__ == "__main__":
    main()
