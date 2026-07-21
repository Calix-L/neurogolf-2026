#!/usr/bin/env python3
"""Remove task285's full-grid fp16 cast by running TopK on int8 labels."""

from pathlib import Path

import onnx
from onnx import helper, shape_inference


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "tmp_v201_pool" / "task285.onnx"
OUT = Path(__file__).resolve().parent / "task285_int8_topk.onnx"


def main() -> None:
    model = onnx.load(BASE)
    old = list(model.graph.node)
    nodes = list(old[:3])
    topk = helper.make_node(
        "TopK",
        ["g", "k32"],
        ["c", "ti"],
        axis=0,
        largest=1,
        sorted=1,
        name="int8_label_topk",
    )
    nodes.append(topk)
    nodes.append(old[5])
    nodes.extend(old[7:])

    stale = {"gf", "tv", "c", "ti"}
    vis = [vi for vi in model.graph.value_info if vi.name not in stale]
    graph = helper.make_graph(
        nodes,
        "task285_int8_topk",
        list(model.graph.input),
        list(model.graph.output),
        initializer=list(model.graph.initializer),
        value_info=vis,
    )
    out = helper.make_model(graph, producer_name="codex-task285-int8-topk")
    del out.opset_import[:]
    out.opset_import.extend(model.opset_import)
    out.ir_version = model.ir_version
    out = shape_inference.infer_shapes(out)
    onnx.checker.check_model(out, full_check=True)
    onnx.save(out, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
