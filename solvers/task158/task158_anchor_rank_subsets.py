#!/usr/bin/env python3
"""Rebase the safe anchor ranker on v179 and build channel subsets."""

from itertools import combinations
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v179_pool" / "task158.onnx"
HERE = Path(__file__).resolve().parent

RANK_WEIGHTS = np.array(
    [
        [-1.0558311512452285, -0.4059282354695364, 1.5569876404370010,
         -0.3444355161880037, -0.3754209530175364, -0.2368499257084656,
         1.4281819105566245, -0.3104508299325945, -1.1010099984557928],
        [-0.8844643394934085, 0.4346607652198365, -0.6650061549277668,
         0.9091383298939390, -0.2217794499628509, -1.0028783919928680,
         -1.4509298922212546, 0.6652239107737712, 0.7797135608803583],
        [-0.2871722728270212, -0.6717018965011189, -1.8365010619321145,
         -0.9958500525984272, 0.7158584960790577, -0.0855295097284672,
         -1.1725270362429727, -1.0361184283596110, 1.8237252437231561],
        [-0.8928327276168381, 0.5967121640314579, -1.4808546311442121,
         -1.1691434118656380, -0.5285922795228906, 2.0499527918046794,
         -0.7307657218836678, 0.6483077902396881, -0.7004355980010349],
    ],
    dtype=np.float64,
)
RANK_BIASES = np.array(
    [-0.8064013094914763, 0.1299119834659810, 0.8811889526564158,
     0.0934440067865671],
    dtype=np.float64,
)


def build(subset: tuple[int, ...]) -> Path:
    model = onnx.load(SOURCE)
    graph = model.graph
    removed = {"keyo", "keyr", "keyany", "nbfull", "kcand"}
    old = [node for node in graph.node if any(name in removed for name in node.output)]
    insert_at = min(list(graph.node).index(node) for node in old)
    for node in old:
        graph.node.remove(node)

    scale = 32.0
    weights = np.rint(RANK_WEIGHTS[list(subset)] * scale).astype(np.int8)
    weights = weights.reshape(len(subset), 1, 3, 3)
    biases = np.rint(RANK_BIASES[list(subset)] * scale + 128.0).astype(np.int32)
    graph.initializer.extend(
        [
            numpy_helper.from_array(weights, "anchor_rank_w"),
            numpy_helper.from_array(biases, "anchor_rank_b"),
            numpy_helper.from_array(np.asarray(0, np.int8), "anchor_wz"),
            numpy_helper.from_array(np.asarray([1, 3], np.int64), "anchor_axes13"),
            numpy_helper.from_array(np.asarray([1], np.int64), "anchor_axis1"),
        ]
    )
    graph.node.insert(
        insert_at,
        helper.make_node(
            "QLinearConv",
            ["isbg", "s1", "z0", "anchor_rank_w", "s1", "anchor_wz",
             "s1", "z0", "anchor_rank_b"],
            ["anchor_rank"],
        ),
    )

    row_pool = next(node for node in graph.node if "krowmask" in node.output)
    row_at = list(graph.node).index(row_pool)
    graph.node.remove(row_pool)
    graph.node.insert(
        row_at,
        helper.make_node(
            "ReduceMax", ["anchor_rank", "anchor_axes13"], ["krowmask"],
            keepdims=1,
        ),
    )
    row_data = next(node for node in graph.node if "krowdata" in node.output)
    row_data.input[0] = "anchor_rank"
    row_data.output[0] = "krowdata_rank"
    col_argmax = next(node for node in graph.node if "kcol2" in node.output)
    col_at = list(graph.node).index(col_argmax)
    graph.node.insert(
        col_at,
        helper.make_node(
            "ReduceMax", ["krowdata_rank", "anchor_axis1"], ["krowdata"],
            keepdims=1,
        ),
    )

    used = {name for node in graph.node for name in node.input if name}
    kept = [item for item in graph.initializer if item.name in used]
    del graph.initializer[:]
    graph.initializer.extend(kept)
    del graph.value_info[:]
    graph.value_info.append(
        helper.make_tensor_value_info("patch", TensorProto.FLOAT, [1, 1, 3, 3])
    )
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    tag = "".join(str(index) for index in subset)
    target = HERE / f"task158_anchor_rank_{tag}.onnx"
    onnx.save(model, target)
    return target


HERE.mkdir(parents=True, exist_ok=True)
for width in (1, 2, 3, 4):
    for subset in combinations(range(4), width):
        print(build(subset))
