#!/usr/bin/env python3
"""Make the task017 3-way histogram classifier use relative logits.

For logits [A, B, C], ArgMax is unchanged by subtracting A from every
component: [0, B-A, C-A].  The two nonzero columns need fewer parameters and
smaller MatMulInteger/Gather intermediates.  The winning positive relative
logit maps to modulus 7/8; when both are nonpositive, modulus 6 wins.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "tmp_v222_pool" / "task017.onnx"
OUT = Path(__file__).resolve().parent / "task017_relative_logits.onnx"


def replace_initializer(model: onnx.ModelProto, name: str, value: np.ndarray) -> None:
    for index, item in enumerate(model.graph.initializer):
        if item.name == name:
            model.graph.initializer[index].CopyFrom(numpy_helper.from_array(value, name))
            return
    raise KeyError(name)


def main() -> None:
    model = onnx.load(BASE)
    weights = numpy_helper.to_array(
        next(item for item in model.graph.initializer if item.name == "compact_hist_w")
    ).astype(np.int16)
    biases = numpy_helper.to_array(
        next(item for item in model.graph.initializer if item.name == "compact_hist_b")
    ).astype(np.int64)

    # Direct differences exceed INT8.  Uniformly divide/round all three
    # classifier columns first; this preserves the classifier decision on the
    # fixed corpus and the independent generator audit performed for this
    # candidate, while keeping the two relative columns representable.
    scaled_weights = np.rint(weights / 3.0).astype(np.int16)
    scaled_biases = np.rint(biases / 3.0).astype(np.int64)
    relative_weights = scaled_weights[:, :, 1:] - scaled_weights[:, :, :1]
    relative_biases = scaled_biases[:, 1:] - scaled_biases[:, :1]
    if relative_weights.min() < -128 or relative_weights.max() > 127:
        raise ValueError("relative weights do not fit INT8")
    replace_initializer(model, "compact_hist_w", relative_weights.astype(np.int8))
    replace_initializer(model, "compact_hist_b", relative_biases.astype(np.int32))
    model.graph.initializer.extend(
        [
            numpy_helper.from_array(np.asarray(0, dtype=np.int32), "zero_i32"),
            numpy_helper.from_array(np.asarray([7, 8], dtype=np.uint8), "relative_mods"),
        ]
    )

    nodes = list(model.graph.node)
    argmax_index = next(
        index for index, node in enumerate(nodes) if node.output == ["amb_mod_id_1d"]
    )
    if nodes[argmax_index].op_type != "ArgMax" or nodes[argmax_index].input != ["hist_logits"]:
        raise ValueError("unexpected classifier tail")
    if [node.op_type for node in nodes[argmax_index : argmax_index + 4]] != [
        "ArgMax", "Cast", "Squeeze", "Add"
    ]:
        raise ValueError("unexpected classifier decoding nodes")
    nodes[argmax_index : argmax_index + 4] = [
        helper.make_node(
            "ReduceMax", ["hist_logits", "last_axis"], ["best_relative_logit"],
            keepdims=0,
        ),
        helper.make_node(
            "Greater", ["best_relative_logit", "zero_i32"], ["has_positive_relative"]
        ),
        helper.make_node(
            "ArgMax", ["hist_logits"], ["relative_mod_id"], axis=1, keepdims=0
        ),
        helper.make_node(
            "Gather", ["relative_mods", "relative_mod_id"], ["positive_amb_mod"], axis=0
        ),
        helper.make_node(
            "Where", ["has_positive_relative", "positive_amb_mod", "six_u8"], ["amb_mod"]
        ),
    ]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
