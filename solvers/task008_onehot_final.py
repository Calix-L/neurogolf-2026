#!/usr/bin/env python3
"""Use OneHot as task008's final relation operator."""

from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v185_pool" / "task008.onnx"
OUT = Path(__file__).resolve().parent / "task008_onehot_final.onnx"


def main():
    m = onnx.load(SRC)
    old = m.graph.node[-1]
    assert old.op_type == "Equal" and old.input[0] == "lab30"
    del m.graph.node[-1]
    m.graph.node.append(helper.make_node("OneHot", ["lab30", "u10", "oh_values"], ["output"], axis=1))
    m.graph.output[0].type.tensor_type.elem_type = onnx.TensorProto.FLOAT
    kept = [x for x in m.graph.initializer if x.name != "chans"]
    kept.append(numpy_helper.from_array(np.asarray([0.0, 1.0], np.float32), "oh_values"))
    del m.graph.initializer[:]
    m.graph.initializer.extend(kept)
    onnx.checker.check_model(m, full_check=True)
    onnx.save(m, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
