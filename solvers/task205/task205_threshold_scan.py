"""Scan zero-cost public task205 scalar thresholds."""
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "external/neurogolf7300/submission7300+" / "task205.onnx"
HERE = Path(__file__).resolve().parent
for thr in (2.5, 3.5, 4.5, 5.0, 5.5):
    for tail in (0.5, 1.0, 1.5, 2.0, 2.5):
        model = onnx.load(SOURCE)
        for init in model.graph.initializer:
            if init.name == "thr":
                init.CopyFrom(numpy_helper.from_array(np.asarray(thr, np.float32), "thr"))
            elif init.name == "c15":
                init.CopyFrom(numpy_helper.from_array(np.asarray(tail, np.float32), "c15"))
        onnx.checker.check_model(model, full_check=True)
        onnx.save(model, HERE / f"task205_thr{thr:.1f}_tail{tail:.1f}.onnx")
