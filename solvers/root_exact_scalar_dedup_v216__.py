"""Deduplicate the remaining byte-identical scalar initializers."""
from pathlib import Path

import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v216_pool"
PAIRS = {
    85: ("ax1", "s1"),
    319: ("bm_slice_start", "direct_axis0"),
    358: ("qs", "one_f"),
}


for task, (keep, remove) in PAIRS.items():
    model = onnx.load(SOURCE / f"task{task:03d}.onnx")
    graph = model.graph
    kept = next(value for value in graph.initializer if value.name == keep)
    removed = next(value for value in graph.initializer if value.name == remove)
    assert kept.data_type == removed.data_type
    assert list(kept.dims) == list(removed.dims)
    assert numpy_helper.to_array(kept).tobytes() == numpy_helper.to_array(removed).tobytes()
    changes = 0
    for node in graph.node:
        for index, name in enumerate(node.input):
            if name == remove:
                node.input[index] = keep
                changes += 1
    assert changes > 0
    graph.initializer.remove(removed)
    onnx.checker.check_model(model)
    onnx.save(model, Path(__file__).with_name(f"task{task:03d}.onnx"))
