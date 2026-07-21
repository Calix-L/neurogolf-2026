"""Use the safe solver's compact row-coherence color selector in public task205."""
from pathlib import Path
import onnx
from onnx import helper

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "external/neurogolf7300/submission7300+" / "task205.onnx"
OUT = Path(__file__).with_name("task205_row_coherence.onnx")
model = onnx.load(SOURCE)
old = list(model.graph.node)
assert old[0].output[0] == "counts"
old[0].CopyFrom(helper.make_node("Einsum", ["input", "input"], ["counts"],
                                 equation="nchw,ncha->nc"))
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUT)
print(OUT)
