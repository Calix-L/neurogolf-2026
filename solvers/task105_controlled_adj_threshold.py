"""Build task105 controlled candidates with a lower vertical-line threshold."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets/zealous9230_neurogolf7300/submission7300+" / "task105.onnx"


parser = argparse.ArgumentParser()
parser.add_argument("threshold", type=float)
args = parser.parse_args()

model = onnx.load(SOURCE)
initializer = next(item for item in model.graph.initializer if item.name == "adj_thresh")
values = np.full((1, 1, 1, 9), args.threshold, dtype=np.float32)
values[..., 0] = 0.1
initializer.CopyFrom(numpy_helper.from_array(values, name="adj_thresh"))
onnx.checker.check_model(model, full_check=True)
output = Path(__file__).resolve().parent / f"task105_controlled_adj{args.threshold:g}.onnx"
onnx.save(model, output)
print(output)
