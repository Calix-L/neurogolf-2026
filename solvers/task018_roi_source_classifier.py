#!/usr/bin/env python3
"""Replace task018's four 7x7 anchor probes with one MaxRoiPool.

The pivot colour occurs once in every source sprite and once in every clone.
A source pivot has at least one mode-colour pixel within Chebyshev radius three;
a clone pivot cannot have one there because the generator separates all object
boxes by three blank cells.  MaxRoiPool can test all four pivot locations in a
single compact tensor directly from the graph input, avoiding four dynamic
Slice/Sign/QLinearConv branches.
"""

from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v155_task077_task286" / "task018.onnx"
OUT = Path(__file__).resolve().parent / "task018_roi_source_classifier.onnx"

sys.path.insert(0, str(ROOT / "solvers"))
from opt_common import topological_sort  # noqa: E402


def node(op, inputs, output, **attrs):
    return helper.make_node(op, inputs, [output], **attrs)


def prune(model: onnx.ModelProto) -> onnx.ModelProto:
    needed = {item.name for item in model.graph.output}
    live = []
    for current in reversed(model.graph.node):
        if any(name in needed for name in current.output if name):
            live.append(current)
            needed.update(name for name in current.input if name)
    live.reverse()
    del model.graph.node[:]
    model.graph.node.extend(live)
    kept = [item for item in model.graph.initializer if item.name in needed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    live_names = needed | {name for current in live for name in current.output if name}
    kept_vi = [item for item in model.graph.value_info if item.name in live_names]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)
    return topological_sort(model)


def build() -> onnx.ModelProto:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    start = next(i for i, current in enumerate(nodes)
                 if current.output and current.output[0] == "las0_r")
    stop = next(i for i, current in enumerate(nodes)
                if current.output and current.output[0] == "sparse_is_source")

    replacement = [
        node("Cast", ["sparse_c1_rows"], "roi_rows_f", to=TensorProto.FLOAT),
        node("Cast", ["sparse_c1_cols"], "roi_cols_f", to=TensorProto.FLOAT),
        node("Sub", ["roi_cols_f", "roi_three_f"], "roi_x1"),
        node("Sub", ["roi_rows_f", "roi_three_f"], "roi_y1"),
        node("Add", ["roi_cols_f", "roi_three_f"], "roi_x2"),
        node("Add", ["roi_rows_f", "roi_three_f"], "roi_y2"),
        node("Unsqueeze", ["roi_x1", "safe_name_9"], "roi_x1u"),
        node("Unsqueeze", ["roi_y1", "safe_name_9"], "roi_y1u"),
        node("Unsqueeze", ["roi_x2", "safe_name_9"], "roi_x2u"),
        node("Unsqueeze", ["roi_y2", "safe_name_9"], "roi_y2u"),
        node("Concat", ["roi_batch4", "roi_x1u", "roi_y1u", "roi_x2u", "roi_y2u"],
             "roi_boxes", axis=1),
        node("MaxRoiPool", ["input", "roi_boxes"], "roi_features",
             pooled_shape=[1, 1], spatial_scale=1.0),
        node("Expand", ["safe_name_59", "roi_shape41"], "roi_mode_ids"),
        node("Concat", ["roi_row_ids", "roi_mode_ids"], "roi_mode_indices", axis=1),
        node("GatherND", ["roi_features", "roi_mode_indices"], "roi_mode_411"),
        node("Reshape", ["roi_mode_411", "roi_shape4"], "roi_mode4"),
        node("Greater", ["roi_mode4", "safe_name_29"], "sparse_is_source"),
    ]
    nodes[start:stop + 1] = replacement
    del model.graph.node[:]
    model.graph.node.extend(nodes)

    additions = {
        "roi_three_f": np.array(3, np.float32),
        "roi_batch4": np.zeros((4, 1), np.float32),
        "roi_row_ids": np.arange(4, dtype=np.int64).reshape(4, 1),
        "roi_shape41": np.array([4, 1], np.int64),
        "roi_shape4": np.array([4], np.int64),
    }
    model.graph.initializer.extend(
        numpy_helper.from_array(value, name) for name, value in additions.items()
    )
    model = prune(model)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=False, data_prop=True)
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(build(), OUT)
    print(OUT)
