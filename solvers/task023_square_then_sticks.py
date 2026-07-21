"""Keep task023's third square peel but skip its redundant stick branches."""

from pathlib import Path

import onnx

from solvers.opt_common import fast_cost

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v91" / "task023.onnx"
OUTPUT = Path(__file__).resolve().parent / "task023_square_then_sticks.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    first = next(i for i, n in enumerate(nodes) if n.output == ["safe_name_92"])
    last = next(i for i, n in enumerate(nodes) if n.output == ["safe_name_100"])
    del nodes[first:last + 1]
    cap = next(n for n in nodes if n.output == ["safe_name_101"])
    assert cap.op_type == "Min" and cap.input[0] == "safe_name_100"
    cap.input[0] = "safe_name_98"
    used = {name for n in nodes for name in n.input}
    kept = [x for x in model.graph.initializer if x.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    stale = {f"safe_name_{i}" for i in range(92, 101)}
    kept_vi = [vi for vi in model.graph.value_info if vi.name not in stale]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    onnx.checker.check_model(model, full_check=False)
    onnx.save(model, OUTPUT)
    print(f"{fast_cost(SOURCE.read_bytes())} -> {fast_cost(OUTPUT.read_bytes())}")


if __name__ == "__main__":
    main()
