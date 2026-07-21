#!/usr/bin/env python3
"""Prune task343's verifier to the three non-default repeat modes.

The fourth mode is the fallback.  It still remains in CANDTAB for the final
column Gather, but it does not need a full 15-column equality check.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v198_pool" / "task343.onnx"
OUTPUT = Path(__file__).resolve().parent / "task343_pruned_candidate_check.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    candtab = next(i for i in graph.initializer if i.name == "CANDTAB")
    cand3 = onnx.numpy_helper.to_array(candtab)[:3].astype(np.int32)
    graph.initializer.extend([
        numpy_helper.from_array(cand3, "CAND3"),
        numpy_helper.from_array(np.asarray([1], dtype=np.int8), "default_match"),
    ])

    # Keep the compact signature construction, then replace the 4-way verifier.
    prefix_end = next(i for i, n in enumerate(graph.node) if "colsig" in n.output)
    suffix_start = next(i for i, n in enumerate(graph.node) if "source_idx0_14" in n.output)
    replacement = [
        helper.make_node("Gather", ["colsig", "CAND3"], ["recon3"], axis=1,
                         name="reconstruct_three"),
        helper.make_node("Equal", ["recon3", "colsig"], ["same3"],
                         name="three_equal"),
        helper.make_node("Equal", ["colsig", "zerof"], ["invisible"],
                         name="invisible_columns"),
        helper.make_node("Or", ["invisible", "same3"], ["good3"],
                         name="three_good"),
        helper.make_node("Cast", ["good3"], ["goodI3"], to=TensorProto.INT8,
                         name="three_good_i8"),
        helper.make_node("ReduceMin", ["goodI3"], ["matchI3"], axes=[2],
                         keepdims=0, name="three_matches"),
        helper.make_node("Squeeze", ["matchI3", "ax0"], ["match_sq3"],
                         name="three_matches_vector"),
        helper.make_node("Concat", ["match_sq3", "default_match"], ["match_sq4"],
                         axis=0, name="append_default_match"),
        helper.make_node("ArgMax", ["match_sq4"], ["which"], axis=0, keepdims=0,
                         name="choose_repeat_mode"),
    ]
    rebuilt = list(graph.node[: prefix_end + 1]) + replacement + list(graph.node[suffix_start:])
    del graph.node[:]
    graph.node.extend(rebuilt)

    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
