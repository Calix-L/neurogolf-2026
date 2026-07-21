#!/usr/bin/env python3
"""Decode task008 labels before the final spatial pad."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v185_pool" / "task008.onnx"
OUT = Path(__file__).resolve().parent / "task008_equal_before_pad.onnx"


def main():
    m = onnx.load(SRC)
    old_vi = [x for x in m.graph.value_info if x.name != "lab30"]
    nodes = list(m.graph.node[:-2])
    assert m.graph.node[-2].op_type == "Pad" and m.graph.node[-2].output == ["lab30"]
    assert m.graph.node[-1].op_type == "Equal" and m.graph.node[-1].output == ["output"]
    nodes += [
        helper.make_node("Equal", ["lab_HW", "chans"], ["lab_HW_onehot"]),
        helper.make_node(
            "Pad", ["lab_HW_onehot", "lab_pads", "", "spatial_pad_axes"], ["output"],
            mode="constant"),
    ]
    del m.graph.node[:]
    m.graph.node.extend(nodes)
    used = {name for n in nodes for name in n.input}
    kept = [x for x in m.graph.initializer if x.name in used]
    del m.graph.initializer[:]
    m.graph.initializer.extend(kept)
    del m.graph.value_info[:]
    m.graph.value_info.extend(old_vi)
    m.graph.value_info.append(
        helper.make_tensor_value_info("lab_HW_onehot", TensorProto.BOOL, [1, 10, 1, 11])
    )
    m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
    onnx.checker.check_model(m, full_check=True)
    onnx.save(m, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
