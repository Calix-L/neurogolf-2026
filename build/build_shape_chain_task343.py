#!/usr/bin/env python3
"""Remove task343's shared prefix Slice by rebasing both consumers."""

from pathlib import Path

import onnx
from onnx import shape_inference

from solvers.opt_common import fast_cost


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v215_pool" / "task343.onnx"
OUTDIR = ROOT / "tmp_shape_chain_v215_task343"
OUTPUT = OUTDIR / "task343.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    assert nodes[1].op_type == "Slice" and list(nodes[1].output) == ["colsig"]
    assert nodes[2].op_type == "Slice" and nodes[2].input[0] == "colsig"
    assert nodes[3].op_type == "Gather" and nodes[3].input[0] == "colsig"

    # The removed Slice is colsig_full[:, 0:15].  The nested Slice therefore
    # becomes colsig_full[:, 3:15], while Gather indices 0..3 are unchanged.
    nodes[2].input[0] = "colsig_full"
    nodes[3].input[0] = "colsig_full"
    del nodes[1]
    del model.graph.node[:]
    model.graph.node.extend(nodes)

    used = {name for nd in model.graph.node for name in nd.input if name}
    kept = [init for init in model.graph.initializer if init.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model = shape_inference.infer_shapes(model, strict_mode=False)
    onnx.checker.check_model(model)

    OUTDIR.mkdir(exist_ok=True)
    onnx.save(model, OUTPUT)
    print(f"{SOURCE}: {fast_cost(SOURCE.read_bytes())}")
    print(f"{OUTPUT}: {fast_cost(OUTPUT.read_bytes())}")


if __name__ == "__main__":
    main()
