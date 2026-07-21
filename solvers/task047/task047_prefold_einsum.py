#!/usr/bin/env python3
"""Pre-fold static factors in the public task047 renderer."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "prefold"
OUT.mkdir(exist_ok=True)
src = onnx.load(ROOT / "external/kernel_ryosuke_7281/models/task047.onnx")
init = {item.name: numpy_helper.to_array(item) for item in src.graph.initializer}
ku = init["ChanPart"][:, :, None] * init["Uw"][:, None, :]
rel = np.einsum("xe,ekl->xkl", init["ChSel"], init["Pattern"])


def save(name, equation, names, arrays):
    graph = helper.make_graph(
        [helper.make_node("Einsum", names, ["output"], equation=equation)],
        name,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
        [numpy_helper.from_array(np.asarray(array, np.float32), key)
         for key, array in arrays.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT / f"{name}.onnx")


save(
    "task047_prefold_ku_rel",
    "aprs,aqhc,kpz,zs,lqw,wh,xkl->axrc",
    ["input", "input", "KU", "Vw", "KU", "Vw", "Rel"],
    {"KU": ku, "Vw": init["Vw"], "Rel": rel},
)

save(
    "task047_reordered_public",
    "aprs,kp,kz,zs,aqhc,lq,lw,wh,xe,ekl->axrc",
    ["input", "ChanPart", "Uw", "Vw", "input", "ChanPart", "Uw", "Vw",
     "ChSel", "Pattern"],
    {"ChanPart": init["ChanPart"], "Uw": init["Uw"], "Vw": init["Vw"],
     "ChSel": init["ChSel"], "Pattern": init["Pattern"]},
)
save(
    "task047_reordered_prefold_ku_rel",
    "aprs,kpz,zs,aqhc,lqw,wh,xkl->axrc",
    ["input", "KU", "Vw", "input", "KU", "Vw", "Rel"],
    {"KU": ku, "Vw": init["Vw"], "Rel": rel},
)
save(
    "task047_reordered_prefold_ku",
    "aprs,kpz,zs,aqhc,lqw,wh,xe,ekl->axrc",
    ["input", "KU", "Vw", "input", "KU", "Vw", "ChSel", "Pattern"],
    {"KU": ku, "Vw": init["Vw"], "ChSel": init["ChSel"],
     "Pattern": init["Pattern"]},
)
save(
    "task047_optorder_prefold_ku_rel",
    "aprs,zs,kpz,aqhc,wh,lqw,xkl->axrc",
    ["input", "Vw", "KU", "input", "Vw", "KU", "Rel"],
    {"KU": ku, "Vw": init["Vw"], "Rel": rel},
)
save(
    "task047_optorder_prefold_ku",
    "aprs,zs,kpz,aqhc,wh,lqw,xe,ekl->axrc",
    ["input", "Vw", "KU", "input", "Vw", "KU", "ChSel", "Pattern"],
    {"KU": ku, "Vw": init["Vw"], "ChSel": init["ChSel"],
     "Pattern": init["Pattern"]},
)
save(
    "task047_optorder_public",
    "aprs,zs,kz,kp,aqhc,wh,lw,lq,xe,ekl->axrc",
    ["input", "Vw", "Uw", "ChanPart", "input", "Vw", "Uw", "ChanPart",
     "ChSel", "Pattern"],
    {"ChanPart": init["ChanPart"], "Uw": init["Uw"], "Vw": init["Vw"],
     "ChSel": init["ChSel"], "Pattern": init["Pattern"]},
)
save(
    "task047_prefold_ku",
    "aprs,aqhc,kpz,zs,lqw,wh,xe,ekl->axrc",
    ["input", "input", "KU", "Vw", "KU", "Vw", "ChSel", "Pattern"],
    {"KU": ku, "Vw": init["Vw"], "ChSel": init["ChSel"],
     "Pattern": init["Pattern"]},
)
save(
    "task047_prefold_rel",
    "aprs,aqhc,kp,kz,zs,lq,lw,wh,xkl->axrc",
    ["input", "input", "ChanPart", "Uw", "Vw", "ChanPart", "Uw", "Vw", "Rel"],
    {"ChanPart": init["ChanPart"], "Uw": init["Uw"], "Vw": init["Vw"],
     "Rel": rel},
)
