"""Scan fallback activation counts without changing model cost."""
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

HERE=Path(__file__).resolve().parent
SRC=HERE/'task105_singleton_fallback.onnx'
for threshold in (1,2,3,4,5):
 m=onnx.load(SRC)
 x=next(x for x in m.graph.initializer if x.name=='fb_one_h')
 x.CopyFrom(numpy_helper.from_array(np.array(threshold,np.float16),'fb_one_h'))
 onnx.save(m,HERE/f'task105_singleton_gt{threshold}.onnx')
