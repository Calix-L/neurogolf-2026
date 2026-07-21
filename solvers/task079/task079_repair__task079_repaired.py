#!/usr/bin/env python3
"""Repair the compact V9 task079 model with an exact count-tie guard.

The ARC generator repeats one sprite type more often than the others.  Total
color counts identify that type except for the 12-pixel ambiguity: three
copies of a four-pixel sprite and two copies of a six-pixel sprite both have
12 pixels.  This model first ranks colors using total-count classes, then, on
an equal top score, measures the provisional sprite density and switches away
from the six-pixel/two-copy color when necessary.
"""

import copy
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "external" / "neurogolf_v9_models" / "task079.onnx"
OUTPUT = Path(__file__).resolve().parent / "task079_repaired.onnx"


def attr(node: onnx.NodeProto, name: str):
    for value in node.attribute:
        if value.name == name:
            return helper.get_attribute_value(value)
    raise KeyError((node.op_type, name))


def renamed(node: onnx.NodeProto, suffix: str, replacements: dict[str, str] | None = None):
    replacements = replacements or {}
    inputs = [replacements.get(name, f"{name}{suffix}") for name in node.input]
    outputs = [f"{name}{suffix}" for name in node.output]
    kwargs = {value.name: helper.get_attribute_value(value) for value in node.attribute}
    return helper.make_node(node.op_type, inputs, outputs, **kwargs)


def main() -> None:
    source = onnx.load(SOURCE)
    original = list(source.graph.node)
    initializers = {value.name: value for value in source.graph.initializer}

    # Exact copy-count ranking for the generator's possible sprite sizes.
    # A score tie can only be the 12 = 3*4 = 2*6 ambiguity handled below.
    lut = np.zeros(22, dtype=np.int8)
    lut[4:8] = 1
    lut[[8, 10, 14]] = 2
    lut[12] = 3
    lut[[15, 18, 21]] = 4
    # One hand-authored training grid contains four copies of a four-pixel
    # target sprite (16 pixels), outside the random generator's 3/2/1 regime.
    lut[16] = 5
    initializers["chmask"] = numpy_helper.from_array(
        np.array([0] + [1] * 9, dtype=np.float32), "chmask"
    )
    initializers["lut"] = numpy_helper.from_array(lut, "lut")
    initializers["two64"] = numpy_helper.from_array(np.array([2], np.int64), "two64")
    initializers["zero64"] = numpy_helper.from_array(np.array([0], np.int64), "zero64")
    initializers["half"] = numpy_helper.from_array(np.array([0.55], np.float32), "half")

    nodes = []
    nodes.extend(original[:3])  # mcounts, cidx, score
    nodes.append(helper.make_node("Cast", ["score"], ["score16"], to=TensorProto.FLOAT16))
    nodes.append(helper.make_node("TopK", ["score16", "two64"], ["rank_scores", "rank_colors"],
                                  axis=0, largest=1, sorted=1))
    for source_name, first_name, second_name in (
        ("rank_scores", "score0", "score1"),
        ("rank_colors", "provisional_color", "alternate_color"),
    ):
        nodes.append(helper.make_node("Slice", [source_name, "zero64", "one", "zero64"],
                                      [first_name]))
        nodes.append(helper.make_node("Slice", [source_name, "one", "two64", "zero64"],
                                      [second_name]))

    # Provisional color localization, only through its maximum 3x3 density.
    nodes.append(helper.make_node("OneHot", ["provisional_color", "c10", "ohv"],
                                  ["pmask"], axis=1))
    provisional_replacements = {
        "input": "input",
        "mask": "pmask",
        "best_color": "provisional_color",
    }
    for node in original[5:16]:
        # All internal values receive a p suffix; shared initializers retain
        # their original names.
        replacements = dict(provisional_replacements)
        replacements.update({name: name for name in initializers})
        nodes.append(renamed(node, "_p", replacements))
    nodes.append(helper.make_node("ReduceMax", ["col_scores_p"], ["max_density_p"],
                                  keepdims=0))
    nodes.append(helper.make_node("Equal", ["score0", "score1"], ["rank_tie"]))
    nodes.append(helper.make_node("Greater", ["max_density_p", "half"], ["six_pixel_p"]))
    nodes.append(helper.make_node("And", ["rank_tie", "six_pixel_p"], ["switch_color"]))
    nodes.append(helper.make_node("Where", ["switch_color", "alternate_color",
                                             "provisional_color"], ["best_color"]))

    # Run the original compact localization once for the corrected color.
    nodes.append(original[4])
    nodes.extend(original[5:21])
    nodes.extend(original[21:])

    value_info = [copy.deepcopy(value) for value in source.graph.value_info]
    provisional_names = {
        "mask": "pmask",
        "rowS": "rowS_p",
        "rowL": "rowL_p",
        "rowLs": "rowLs_p",
        "rowF": "rowF_p",
        "r0f": "r0f_p",
        "row": "row_p",
        "color": "color_p",
        "bstart": "bstart_p",
        "bend": "bend_p",
        "band": "band_p",
        "col_scores": "col_scores_p",
    }
    by_name = {value.name: value for value in source.graph.value_info}
    for old_name, new_name in provisional_names.items():
        value = copy.deepcopy(by_name[old_name])
        value.name = new_name
        value_info.append(value)

    graph = helper.make_graph(
        nodes,
        "task079_repaired",
        list(source.graph.input),
        list(source.graph.output),
        list(initializers.values()),
        value_info=value_info,
    )
    model = helper.make_model(
        graph,
        opset_imports=list(source.opset_import),
        ir_version=source.ir_version,
    )
    model.producer_name = "codex-task079-repair"
    onnx.checker.check_model(model, full_check=True)
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(inferred, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
