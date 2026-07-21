"""Exactly factor task215's two low-rank spatial routing tensors."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v212_pool" / "task215.onnx"
OUTPUT = ROOT / "solvers_root_task215_factor_vr_vh" / "task215.onnx"


def factor_routes(array: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Factor [a, spatial, p] as [a, p, rank] x [rank, spatial]."""
    matrix = array.transpose(0, 2, 1).reshape(6, 30)
    basis = matrix[:rank].copy()
    coeff = np.zeros((6, rank), dtype=array.dtype)
    coeff[:rank, :rank] = np.eye(rank, dtype=array.dtype)
    if rank == 3:
        coeff[3] = 1
    reconstructed = coeff @ basis
    assert np.array_equal(matrix, reconstructed)
    return coeff.reshape(2, 3, rank), basis


def main() -> None:
    model = onnx.load(SOURCE)
    values = {item.name: numpy_helper.to_array(item) for item in model.graph.initializer}
    vr_left, vr_right = factor_routes(values["Vr"], 3)
    vh_left, vh_right = factor_routes(values["Vh"], 4)

    kept = [item for item in model.graph.initializer if item.name not in {"Vr", "Vh"}]
    model.graph.ClearField("initializer")
    model.graph.initializer.extend(kept)
    model.graph.initializer.extend(
        [
            numpy_helper.from_array(vr_left, "Vr_apx"),
            numpy_helper.from_array(vr_right, "Vr_xr"),
            numpy_helper.from_array(vh_left, "Vh_apy"),
            numpy_helper.from_array(vh_right, "Vh_yh"),
        ]
    )

    node = next(item for item in model.graph.node if item.op_type == "Einsum")
    assert list(node.input) == ["Csel", "input", "Vr", "Cext", "Vh", "input"]
    node.input[:] = [
        "Csel",
        "input",
        "Vr_apx",
        "Vr_xr",
        "Cext",
        "Vh_apy",
        "Vh_yh",
        "input",
    ]
    equation = next(attr for attr in node.attribute if attr.name == "equation")
    equation.s = b"v,burv,apx,xr,afk,apy,yh,bkhc->bfrc"

    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
