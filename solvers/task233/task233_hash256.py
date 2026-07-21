#!/usr/bin/env python3
"""Fold task233's 512-entry dynamic sprite LUT by dropping signature bit 8."""

from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v98" / "task233.onnx"
OUTPUT = Path(__file__).resolve().parent / "task233_hash256.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    initializers = {x.name: x for x in model.graph.initializer}

    code_w = numpy_helper.to_array(initializers["code_w"]).copy()
    assert code_w.shape == (1, 1, 3, 3) and code_w[0, 0, 2, 2] == 256
    code_w[0, 0, 2, 2] = 0

    replacements = {
        "code_w": numpy_helper.from_array(code_w, "code_w"),
        "zero513": numpy_helper.from_array(np.zeros(256, np.uint8), "zero513"),
    }
    kept = [replacements.get(x.name, x) for x in model.graph.initializer]
    kept.append(numpy_helper.from_array(np.array(256, np.int32), "hash256_i32"))
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)

    rot_mod = next(n for n in model.graph.node if n.output and n.output[0] == "rot_codes_i32")
    assert rot_mod.op_type == "Mod" and rot_mod.input[1] == "radix_i32"
    rot_mod.input[1] = "hash256_i32"

    # Preserve the baseline's manually asserted 20x20 dynamic-Slice shape;
    # ordinary inference cannot recover it from the runtime crop endpoints.
    # Only the two ScatterElements outputs change their static extent.
    for value in model.graph.value_info:
        if value.name in {"color_lut", "rank_lut"}:
            dims = value.type.tensor_type.shape.dim
            assert len(dims) == 1 and dims[0].dim_value == 512
            dims[0].dim_value = 256
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
