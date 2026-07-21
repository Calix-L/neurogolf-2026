#!/usr/bin/env python3
"""Move pair padding only for selected magnification branches."""
from pathlib import Path
import sys,onnx
ROOT=Path(__file__).resolve().parents[1];HERE=Path(__file__).resolve().parent
branches=[int(x) for x in sys.argv[1]]
m=onnx.load(HERE/'task158_diagonal_packed.onnx');g=m.graph
changed={f'{p}_u8{i}' for p in ('pair','fill') for i in branches}
for vi in list(g.value_info):
 if vi.name in changed:g.value_info.remove(vi)
for i in branches:
 pair=next(n for n in g.node if n.output and n.output[0]==f'pair_u8{i}')
 fill=next(n for n in g.node if n.output and n.output[0]==f'fill_u8{i}')
 for a in pair.attribute:
  if a.name=='pads':a.ints[:]=[0,0,0,0]
 for a in fill.attribute:
  if a.name=='pads':a.ints[:]=[i*3]*4
onnx.checker.check_model(m,full_check=True)
p=HERE/f"task158_padding_{''.join(map(str,branches))}.onnx";onnx.save(m,p);print(p)
