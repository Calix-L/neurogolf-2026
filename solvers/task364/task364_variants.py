"""Build low-memory structural variants for task364 in an isolated directory."""

from __future__ import annotations

from pathlib import Path

import onnx
from onnx import TensorProto, helper, numpy_helper

from solvers.opt_common import fast_cost


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v89" / "task364.onnx"
OUT = Path(__file__).resolve().parent


def build(name: str, radii: tuple[int, ...], direct_seed: bool) -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)

    first_prop = next(i for i, node in enumerate(nodes) if node.output == ["PE1"])
    last_prop = next(i for i, node in enumerate(nodes) if node.output == ["SE5"])

    if direct_seed:
        # Replace MaxPool(3)->mask->MaxPool(3) with a single radius-2 pool.
        a0 = next(i for i, node in enumerate(nodes) if node.output == ["PA1"])
        b1 = next(i for i, node in enumerate(nodes) if node.output == ["PB2"])
        seed_nodes = [
            helper.make_node("MaxPool", ["gA"], ["PA2"],
                             kernel_shape=[5, 5], pads=[2, 2, 2, 2]),
            helper.make_node("MaxPool", ["gB"], ["PB2"],
                             kernel_shape=[5, 5], pads=[2, 2, 2, 2]),
        ]
        nodes = nodes[:a0] + seed_nodes + nodes[b1 + 1:]
        first_prop = next(i for i, node in enumerate(nodes) if node.output == ["PE1"])
        last_prop = next(i for i, node in enumerate(nodes) if node.output == ["SE5"])

    prop = []
    source = "e0"
    for i, radius in enumerate(radii, 1):
        pooled = f"QP{i}"
        target = "SE5" if i == len(radii) else f"QS{i}"
        prop.append(helper.make_node("MaxPool", [source], [pooled],
                                    kernel_shape=[2 * radius + 1] * 2,
                                    pads=[radius] * 4))
        prop.append(helper.make_node("Mul", [pooled, "Gu"], [target]))
        source = target
    nodes = nodes[:first_prop] + prop + nodes[last_prop + 1:]

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    onnx.checker.check_model(model, full_check=True)
    path = OUT / f"task364_{name}.onnx"
    onnx.save(model, path)
    print(path.name, fast_cost(path.read_bytes()))


def main() -> None:
    variants = {
        "front_only": ((1, 1, 1, 1, 1), False),
        "r112": ((1, 1, 2), False),
        "r122": ((1, 2, 2), False),
        "r123": ((1, 2, 3), False),
        "r23": ((2, 3), False),
        "r14": ((1, 4), False),
        "r5": ((5,), False),
        "seed2_r11111": ((1, 1, 1, 1, 1), True),
        "seed2_r112": ((1, 1, 2), True),
        "seed2_r122": ((1, 2, 2), True),
    }
    for name, (radii, direct_seed) in variants.items():
        build(name, radii, direct_seed)


if __name__ == "__main__":
    main()
