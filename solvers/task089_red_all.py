import sys
import onnx


src, dst = sys.argv[1:]
m = onnx.load(src)
for n in m.graph.node:
    if n.op_type == "QLinearConv" and list(n.output) == ["s2"]:
        assert n.input[0] == "markers2"
        n.input[0] = "is2"

# Remove the now-dead Sub producing markers2.
kept = [n for n in m.graph.node if list(n.output) != ["markers2"]]
del m.graph.node[:]
m.graph.node.extend(kept)
onnx.checker.check_model(m)
onnx.save(m, dst)
