#!/usr/bin/env python3
"""Absorb task048's fixed 30-to-8 row Slice into its source Conv."""

from pathlib import Path

import onnx
from onnx import helper, shape_inference

from solvers.opt_common import fast_cost


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v215_pool" / "task048.onnx"
OUTDIR = ROOT / "tmp_fused_shrink_v215_task048"
OUTPUT = OUTDIR / "task048.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    assert nodes[0].op_type == "Conv" and nodes[1].op_type == "Slice"
    assert list(nodes[1].input) == ["safe_name_16", "safe_name_1", "safe_name_2", "safe_name_3"]

    nodes[0].output[0] = "safe_name_17"
    nodes[0].attribute.append(helper.make_attribute("pads", [0, 0, -22, 0]))
    del nodes[1]
    del model.graph.node[:]
    model.graph.node.extend(nodes)

    used = {name for nd in model.graph.node for name in nd.input if name}
    kept = [init for init in model.graph.initializer if init.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model = shape_inference.infer_shapes(model, strict_mode=False)
    onnx.checker.check_model(model, full_check=True)

    OUTDIR.mkdir(exist_ok=True)
    onnx.save(model, OUTPUT)
    print(f"{SOURCE}: {fast_cost(SOURCE.read_bytes())}")
    print(f"{OUTPUT}: {fast_cost(OUTPUT.read_bytes())}")


if __name__ == "__main__":
    main()
