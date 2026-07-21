"""Apply exact phase-range and opset-20 boolean reductions to current task110."""

from pathlib import Path
import onnx
from onnx import helper

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v147_task379" / "task110.onnx"
OUT = Path(__file__).resolve().parent / "task110_range_bool.onnx"


def clone(node, source, target):
    out = onnx.NodeProto(); out.CopyFrom(node)
    out.input[0] = source; out.output[0] = target
    return out


def main():
    m = onnx.load(SRC)
    pools = {p: next(n for n in m.graph.node if n.output == [f"vts{p}"]) for p in range(5,9)}
    nodes = []
    for n in m.graph.node:
        o = n.output[0] if n.output else ""
        if o == "scmp":
            nodes.append(n)
            nodes.append(helper.make_node("Sub", ["ten", "scmp"], ["strip_inverse"]))
        elif o.startswith("ret") and o[3:] in {"5","6","7","8"}:
            continue
        elif o.startswith("bad") and o[3:] in {"5","6","7","8"}:
            p = int(o[3:])
            nodes += [
                clone(pools[p], "strip_inverse", f"inv{p}"),
                helper.make_node("Add", [f"vts{p}", f"inv{p}"], [f"span{p}"]),
                helper.make_node("Greater", [f"span{p}", "ten"], [o]),
            ]
        elif o.startswith("badu") and o[4:] in {"5","6","7","8"}:
            continue
        elif o.startswith("mx") and o[2:] in {"5","6","7","8"}:
            n.input[0] = f"bad{o[2:]}"
            nodes.append(n)
        elif o.startswith("cons") and o[4:] in {"5","6","7","8"}:
            p=o[4:]
            nodes.append(helper.make_node("Not", [f"mx{p}"], [o]))
        elif o == "eqsqu":
            continue
        elif o == "alleq":
            n.input[0] = "eqsq"; nodes.append(n)
        elif o == "nonsq":
            nodes.append(helper.make_node("Not", ["alleq"], ["nonsq"]))
        else:
            nodes.append(n)
    del m.graph.node[:]; m.graph.node.extend(nodes)
    for op in m.opset_import:
        if op.domain in {"", "ai.onnx"}: op.version=20
    used={x for n in nodes for x in n.input}
    kept=[x for x in m.graph.initializer if x.name in used]
    del m.graph.initializer[:]; m.graph.initializer.extend(kept)
    del m.graph.value_info[:]
    m=onnx.shape_inference.infer_shapes(m,strict_mode=True)
    onnx.checker.check_model(m,full_check=True)
    onnx.save(m,OUT); print(OUT)


if __name__ == '__main__': main()
