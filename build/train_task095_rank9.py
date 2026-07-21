#!/usr/bin/env python3
"""Upgrade task095's rank-6 direct tensor program to rank 9 on GPU."""
from pathlib import Path
import sys,random,numpy as np,onnx,torch
from onnx import numpy_helper
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'external/ARC-GEN'));from tasks import task_4258a5f9 as gen
src=R/'datasets/zealous9230_neurogolf7300/submission7300+/task095.onnx';m=onnx.load(src)
def arr(n):return numpy_helper.to_array(next(z for z in m.graph.initializer if z.name==n))
random.seed(20262217);xs=[];ys=[]
for _ in range(12000):
 e=gen.generate();x=np.zeros((10,9,9),np.float32);y=np.zeros((10,9,9),np.bool_)
 for i,row in enumerate(e['input']):
  for j,v in enumerate(row):x[v,i,j]=1
 for i,row in enumerate(e['output']):
  for j,v in enumerate(row):y[v,i,j]=1
 xs.append(x);ys.append(y)
x=torch.tensor(np.stack(xs),device='cuda');y=torch.tensor(np.stack(ys),device='cuda');sg=y.float()*2-1
K0=np.eye(9,dtype=np.float32);K0[np.arange(8),np.arange(1,9)]=.25;K0[np.arange(1,9),np.arange(8)]=.25
V=torch.tensor(np.linalg.cholesky(K0),device='cuda');F=torch.tensor(arr('F'),device='cuda');C=torch.nn.Parameter(torch.tensor(arr('C'),device='cuda'));opt=torch.optim.Adam([C],lr=.03)
for step in range(3001):
 ids=torch.randint(len(x),(512,),device='cuda');xx=x[ids];tt=sg[ids];K=V@V.T
 A=torch.einsum('nkhw,rh,cw,ks->nsrc',xx,K,K,F);B=torch.einsum('nprc,pq->nqrc',xx,F);z=torch.einsum('nsrc,nqrc,oe,qes->norc',A,B,F,C)
 mar=tt*z;pos=mar[tt>0];neg=mar[tt<0];hard=torch.topk(neg,min(200000,neg.numel()),largest=False).values;loss=torch.relu(.5-pos).square().mean()+torch.relu(.5-hard).square().mean();opt.zero_grad();loss.backward();opt.step()
 if step%100==0:
  with torch.no_grad():bad=int(((z>0)!=(tt>0)).sum());print(step,bad,float(loss),flush=True)
# Export rank9 factors.
V30=np.zeros((30,9),np.float32);V30[:9]=V.detach().cpu().numpy()
for name,a in [('V',V30),('F',F.detach().cpu().numpy()),('C',C.detach().cpu().numpy())]:
 next(z for z in m.graph.initializer if z.name==name).CopyFrom(numpy_helper.from_array(a.astype(np.float32),name))
del m.graph.value_info[:];m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);o=R/'solvers_agent_task095_repair';o.mkdir(exist_ok=True);onnx.save(m,o/'task095_rank9.onnx')
