#!/usr/bin/env python3
"""Trial: dilate task019's periodic tile before applying the final rectangle."""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v199_pool" / "task019.onnx"
OUT = Path(__file__).resolve().parent / "task019_unclipped_dilation.onnx"


def main() -> None:
    model = onnx.load(SRC)
    kept = []
    for node in model.graph.node:
        if list(node.output) == ["Mmask"]:
            continue
        for index, name in enumerate(node.input):
            if name == "Mmask":
                node.input[index] = "Mtile"
        kept.append(node)
    del model.graph.node[:]
    model.graph.node.extend(kept)
    values = [vi for vi in model.graph.value_info if vi.name != "Mmask"]
    del model.graph.value_info[:]
    model.graph.value_info.extend(values)
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
