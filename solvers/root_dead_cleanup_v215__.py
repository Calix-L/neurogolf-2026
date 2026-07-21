"""Remove the final unreachable initializer left after task191 kernel reuse."""
from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
model = onnx.load(ROOT / "tmp_v215_pool" / "task191.onnx")
dead = [value for value in model.graph.initializer if value.name == "one_f16_bias"]
assert len(dead) == 1
model.graph.initializer.remove(dead[0])
onnx.checker.check_model(model)
onnx.save(model, Path(__file__).with_name("task191.onnx"))
