"""Fuse task209's disjoint padded tiles and frame with variadic Max."""

from pathlib import Path

import onnx
from onnx import helper

from solvers.opt_common import fast_cost

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v91" / "task209.onnx"
OUTPUT = Path(__file__).resolve().parent / "task209_variadic_max.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    first = next(i for i, n in enumerate(nodes) if n.output == ["Tsum"])
    last = next(i for i, n in enumerate(nodes) if n.output == ["T"])
    nodes[first:last + 1] = [helper.make_node("Max", ["TP1", "TP2", "Tbase"], ["T"])]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    stale = {"Tsum"}
    kept_vi = [vi for vi in model.graph.value_info if vi.name not in stale]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(f"{fast_cost(SOURCE.read_bytes())} -> {fast_cost(OUTPUT.read_bytes())}")


if __name__ == "__main__":
    main()
