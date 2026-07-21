#!/usr/bin/env python3
"""Store task017's sparse trig core as an ONNX sparse initializer."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "solvers_agent_task017_palette_trig" / "task017_palette_trig.onnx"
OUTPUT = Path(__file__).resolve().parent / "task017_sparse_trig_core.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    dense = next(init for init in model.graph.initializer if init.name == "trig_core")
    array = numpy_helper.to_array(dense)
    flat = array.reshape(-1)
    indices = np.flatnonzero(flat).astype(np.int64)
    values = flat[indices]
    sparse = helper.make_sparse_tensor(
        numpy_helper.from_array(values, "trig_core"),
        numpy_helper.from_array(indices, "trig_core_indices"),
        list(array.shape),
    )
    kept = [init for init in model.graph.initializer if init.name != "trig_core"]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    model.graph.sparse_initializer.append(sparse)
    model.graph.name = "task017_sparse_trig_core"
    model.producer_name = "task017_sparse_trig_core"
    del model.graph.value_info[:]
    model.graph.value_info.append(helper.make_tensor_value_info(
        "trig_core", onnx.TensorProto.FLOAT16, list(array.shape)))
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT, "nonzero", len(indices))


if __name__ == "__main__":
    main()
