#!/usr/bin/env python3
"""Try one-op XOR forms for task366's A & ~B patterns."""
from pathlib import Path
import itertools
import onnx
from onnx import helper

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "xor_fuse"
OUT.mkdir(parents=True, exist_ok=True)

# tag: (Not output to drop, final output, A, B)
PAIRS = {
    "bm": ("f_nF82", "f_BM83", "f_GM32", "f_eqF81"),
    "nsdot": ("f_nsne244", "f_nsdot245", "f_rs113", "f_nseq243"),
    "dot": ("f_ndot134", "f_dotmask135", "f_rs114", "f_eqfc133"),
    "up": ("f_nup148", "f_cor1149", "f_rs114", "f_up142"),
    "left": ("f_nlf150", "f_corners151", "f_cor1149", "f_lf147"),
    "uncons": ("f_ncons438", "f_unconsumed439", "f_ncons350", "f_cons1436"),
}

def build(tags):
    m = onnx.load(ROOT / "tmp_v98" / "task366.onnx")
    chosen = {k: PAIRS[k] for k in tags}
    drops = {v[0] for v in chosen.values()}
    replacements = {v[1]: helper.make_node("Xor", [v[2], v[3]], [v[1]]) for v in chosen.values()}
    nodes=[]
    for n in m.graph.node:
        if any(o in drops for o in n.output):
            continue
        hit=next((o for o in n.output if o in replacements),None)
        nodes.append(replacements[hit] if hit else n)
    del m.graph.node[:];m.graph.node.extend(nodes);del m.graph.value_info[:]
    used={x for n in m.graph.node for x in n.input};keep=[x for x in m.graph.initializer if x.name in used]
    del m.graph.initializer[:];m.graph.initializer.extend(keep)
    p=OUT/("task366_xor_"+"_".join(tags)+".onnx")
    onnx.checker.check_model(m,full_check=True);onnx.save(m,p);print(p)

for tag in PAIRS: build((tag,))
for count in range(2, len(PAIRS)+1):
    for tags in itertools.combinations(PAIRS, count): build(tags)
