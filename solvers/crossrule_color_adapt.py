#!/usr/bin/env python3
"""Build color/size-adapted ONNX candidates for equivalent ARC rules."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "tmp_v149_crossrule"
OUT = ROOT / "solvers_crossrule_color_adapt"
OUT.mkdir(exist_ok=True)


def replace(model: onnx.ModelProto, name: str, value: np.ndarray) -> None:
    old = next(item for item in model.graph.initializer if item.name == name)
    old.CopyFrom(numpy_helper.from_array(np.asarray(value, dtype=numpy_helper.to_array(old).dtype), name))


def array(task: int, name: str) -> np.ndarray:
    model = onnx.load(BASE / f"task{task:03d}.onnx")
    return numpy_helper.to_array(next(item for item in model.graph.initializer if item.name == name))


def save(model: onnx.ModelProto, path: Path, known_shapes: dict[str, tuple[int, list[int]]] | None = None) -> None:
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    if known_shapes:
        existing = {value.name: value for value in model.graph.value_info}
        for name, (dtype, shape) in known_shapes.items():
            value = onnx.helper.make_tensor_value_info(name, dtype, shape)
            if name in existing:
                existing[name].CopyFrom(value)
            else:
                model.graph.value_info.append(value)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)
    print(path)


# task090 and task208 implement the same largest-empty-square rule; only the
# fill color differs (6 versus 9).
m = onnx.load(BASE / "task090.onnx")
pink = np.zeros((1, 10, 1, 1), np.float32)
pink[0, 9, 0, 0] = 1.0
replace(m, "pink", pink)
save(m, OUT / "task208_from090_color9.onnx")


def task242_template(marker: int, pos: np.ndarray, delta: np.ndarray, pads: np.ndarray, suffix: str) -> None:
    """Adapt task242's compact reflection/crop graph to another marker/domain."""
    m = onnx.load(BASE / "task242.onnx")
    selector = np.zeros((10,), np.float32)
    selector[marker] = 1.0
    replace(m, "ch0", selector)
    replace(m, "pos", pos)
    replace(m, "delta", delta)
    replace(m, "pads", pads)
    side = int(-delta[-1]) if int(delta[-1]) > -30 else 5
    save(
        m,
        OUT / f"task{suffix}.onnx",
        {"patch9": (onnx.TensorProto.FLOAT, [1, 9, side, side])},
    )


# task351 is the same reflection/crop rule with marker 3 and a 5x5 domain.
task242_template(
    3,
    array(351, "coord5"),
    array(351, "crop_delta"),
    array(351, "pads"),
    "351_from242_marker3_size5",
)

# task400 is also the same rule with marker 1. Probe both the task351-style
# 5x5 coordinate encoding and task400's weighted-coordinate encoding.
task242_template(
    1,
    array(351, "coord5"),
    array(351, "crop_delta"),
    array(351, "pads"),
    "400_from242_marker1_coord5",
)
task242_template(
    1,
    array(400, "w") / np.asarray(25.0, np.float32),
    np.asarray([9, -35, -35], np.int32),
    array(351, "pads"),
    "400_from242_marker1_weighted",
)
