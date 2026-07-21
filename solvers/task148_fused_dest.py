"""Fuse task148 shifted destination-row coordinate masking."""

from pathlib import Path

import onnx
from onnx import helper

from solvers.opt_common import fast_cost

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(__file__).resolve().parent / "task148_marker_argmax.onnx"
OUTPUT = Path(__file__).resolve().parent / "task148_fused_dest.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    first = next(i for i, n in enumerate(nodes) if n.output == ["masked_coords"])
    last = next(i for i, n in enumerate(nodes) if n.output == ["dest_idx_i8"])
    nodes[first:last + 1] = [
        helper.make_node("Add", ["row_coords_top", "signed_shift"], ["shifted_coords"]),
        helper.make_node("Mul", ["shifted_coords", "row_has_8_i"], ["dest_idx_i8"]),
    ]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(f"{fast_cost(SOURCE.read_bytes())} -> {fast_cost(OUTPUT.read_bytes())}")


if __name__ == "__main__":
    main()
