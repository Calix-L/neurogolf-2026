#!/usr/bin/env python3
"""Fit one large linear filter to replace task349's two-stage halo detector."""
from pathlib import Path
import json, numpy as np, onnx, onnxruntime as ort, torch
import torch.nn.functional as F
from onnx import helper,numpy_helper,TensorProto
R=Path(__file__).resolve().parent
def enc(g):
 a=np.zeros((1,10,30,30),np.float32)
 for i,row in enumerate(g):
  for j,v in enumerate(row):a[0,v,i,j]=1
 return a
m=onnx.load(R/'tmp_v93/task349.onnx');m.graph.output.append(helper.make_tensor_value_info('halo3',TensorProto.UINT8,[1,1,30,30]));s=ort.InferenceSession(m.SerializeToString(),providers=['CPUExecutionProvider'])
d=json.load(open(R/'input/task349.json'));xs=[];ys=[]
for e in d['train']+d['test']+d['arc-gen']:
 x=enc(e['input']);xs.append(x[:,9:10]);ys.append(s.run(['halo3'],{'input':x})[0]>0)
x=torch.tensor(np.concatenate(xs),device='cuda');y=torch.tensor(np.concatenate(ys),device='cuda');sg=y.float()*2-1
w=torch.nn.Parameter(torch.zeros(1,1,11,31,device='cuda'));b=torch.nn.Parameter(torch.tensor([-1.],device='cuda'));op=torch.optim.Adam([w,b],lr=.05)
for step in range(1501):
 z=F.conv2d(x,w,b,padding=(5,15));margin=sg*z;pos=margin[y];neg=margin[~y];hard=torch.topk(neg,min(200000,neg.numel()),largest=False).values;loss=F.relu(.5-pos).square().mean()+F.relu(.5-hard).square().mean();op.zero_grad();loss.backward();op.step()
 if step%25==0:
  bad=int(((z>0)!=y).sum());print(step,bad,float(loss),flush=True)
  if bad==0:break
if ((z>0)!=y).any():raise SystemExit('not linearly separable')
# Replace the two-stage detector with Conv->Greater->Cast->Mul(3).
base=onnx.load(R/'tmp_v93/task349.onnx');ns=[]
for n in base.graph.node:
 if n.output and n.output[0]=='h_pos_u8':
  ns += [helper.make_node('Conv',['ch9','haloW','haloB'],['haloF'],pads=[5,15,5,15]),helper.make_node('Greater',['haloF','zeroF'],['haloBool']),helper.make_node('Cast',['haloBool'],['halo01'],to=TensorProto.UINT8),helper.make_node('Mul',['halo01','three_u8'],['halo3'])]
 elif n.output and n.output[0] in {'halo_u8','halo3'}:continue
 else:ns.append(n)
del base.graph.node[:];base.graph.node.extend(ns)
for i in range(len(base.graph.initializer)-1,-1,-1):
 if base.graph.initializer[i].name in {'h_kernel_combined_i8','h_bias_combined_i32','halo_weight_i8'}:del base.graph.initializer[i]
base.graph.initializer.extend([numpy_helper.from_array(w.detach().cpu().numpy().astype(np.float32),'haloW'),numpy_helper.from_array(b.detach().cpu().numpy().astype(np.float32),'haloB'),numpy_helper.from_array(np.array(0,np.float32),'zeroF')]);del base.graph.value_info[:];base=onnx.shape_inference.infer_shapes(base,strict_mode=True);onnx.checker.check_model(base,full_check=True);o=R/'solvers_agent_task349_global';o.mkdir(exist_ok=True);onnx.save(base,o/'task349_direct_halo.onnx')
