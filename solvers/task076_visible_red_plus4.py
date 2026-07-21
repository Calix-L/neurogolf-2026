#!/usr/bin/env python3
"""Validate task076 orientation with red plus four visible anchors."""

from pathlib import Path
import os
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v307_safe009" / "task076.onnx"
OMIT = int(os.environ.get("OMIT", "5"))
OUTPUT = Path(__file__).with_name(f"task076_visible_red_plus4_o{OMIT}.onnx")

def main():
    model = onnx.load(SOURCE)
    nodes=[]
    for node in model.graph.node:
        out=node.output[0] if node.output else ""
        if out in {"source_visible_active","cand_inactive","cand_cell_ok"}:
            continue
        repl=onnx.NodeProto();repl.CopyFrom(node)
        if out=="source_red_pos":
            nodes.append(repl)
            nodes.extend([
                helper.make_node("Equal",["source_red_pos","val_omit"],["val_red_would_be_omitted"]),
                helper.make_node("Where",["val_red_would_be_omitted","val_alt_positions","val_base_positions"],["val_positions"]),
                helper.make_node("Gather",["source_visible_topk_indices","val_positions"],["val_indices"],axis=0),
                helper.make_node("Cast",["val_indices"],["val_indices_u8"],to=TensorProto.UINT8),
                helper.make_node("Div",["val_indices_u8","geom_15_u8"],["val_rows_u8"]),
                helper.make_node("Cast",["val_rows_u8"],["val_rows_abs"],to=TensorProto.INT8),
                helper.make_node("Mod",["val_indices_u8","geom_15_u8"],["val_cols_u8"]),
                helper.make_node("Cast",["val_cols_u8"],["val_cols_abs"],to=TensorProto.INT8),
                helper.make_node("Gather",["board_code_flat","val_indices"],["val_colors"],axis=0),
            ])
            continue
        if out=="visible_dr": repl.input[0]="val_rows_abs"
        if out=="visible_dc": repl.input[0]="val_cols_abs"
        if out=="candidate_board_eq": repl.input[1]="val_colors"
        if out=="cand_cell_ok_u8": repl.input[0]="cand_good"
        nodes.append(repl)
    del model.graph.node[:];model.graph.node.extend(nodes)
    alt=(OMIT+1)%6
    for name,a in [
        ("val_omit",np.array(OMIT,np.int64)),
        ("val_base_positions",np.array([x for x in range(6) if x!=OMIT],np.int64)),
        ("val_alt_positions",np.array([x for x in range(6) if x!=alt],np.int64)),
    ]: model.graph.initializer.append(numpy_helper.from_array(a,name))
    used={x for n in nodes for x in n.input if x};keep=[x for x in model.graph.initializer if x.name in used]
    del model.graph.initializer[:];model.graph.initializer.extend(keep);del model.graph.value_info[:]
    model=onnx.shape_inference.infer_shapes(model,strict_mode=True);onnx.checker.check_model(model,full_check=True)
    OUTPUT.parent.mkdir(parents=True,exist_ok=True);onnx.save(model,OUTPUT);print(OUTPUT)

if __name__=="__main__":main()
