#!/usr/bin/env python3
"""Build task255 public-solver variants that localize the artery in a core band."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "solvers_agent_task255_fast/task255_controlled_gap_axis.onnx"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--margin", type=int, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    model = onnx.load(SOURCE)
    core = np.zeros(30, dtype=np.float32)
    core[args.margin:30 - args.margin] = 1
    model.graph.initializer.append(numpy_helper.from_array(core, "core_band"))

    by_output = {output: node for node in model.graph.node for output in node.output}
    vocc = by_output["vocc"]
    del vocc.input[:]
    vocc.input.extend(["input", "nz", "core_band"])
    for attr in vocc.attribute:
        if attr.name == "equation":
            attr.s = b"nchw,oc,h->now"

    hocc = by_output["hocc"]
    del hocc.input[:]
    hocc.input.extend(["input", "nz", "core_band"])
    for attr in hocc.attribute:
        if attr.name == "equation":
            attr.s = b"nchw,oc,w->noh"

    threshold = next(x for x in model.graph.initializer if x.name == "thr5")
    threshold.CopyFrom(numpy_helper.from_array(
        np.array(args.threshold, dtype=np.float32), "thr5"))

    del model.graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
