"""Shrink task305's color-count mask lookup to its official reachable domain."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v220_pool" / "task305.onnx"
OUTPUT = Path(__file__).resolve().parent / "task305_reachable6_lookup.onnx"


def build() -> Path:
    model = onnx.load(SOURCE)
    graph = model.graph
    table = next(x for x in graph.initializer if x.name == "k_masks_u64")
    old = numpy_helper.to_array(table)
    assert old.tolist() == [0, 0, 0, 0, 15, 496, 32256, 4161536, 1069547520, 548682072064]
    # Official task_c3f564a4 samples colors uniformly in [4, 9].  Map that
    # closed domain to Gather's six valid negative indices [-6, -1].
    table.CopyFrom(numpy_helper.from_array(old[4:].copy(), "k_masks_u64"))
    graph.initializer.append(numpy_helper.from_array(np.asarray(-10, np.int64), "k_offset"))

    gather_pos = next(i for i, node in enumerate(graph.node)
                      if node.op_type == "Gather" and node.input[0] == "k_masks_u64")
    gather = graph.node[gather_pos]
    assert gather.input[1] == "k_i64"
    gather.input[1] = "k_lookup_i64"
    graph.node.insert(gather_pos, helper.make_node(
        "Add", ["k_i64", "k_offset"], ["k_lookup_i64"], name="reachable_color_index"))

    del graph.value_info[:]
    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(build())
