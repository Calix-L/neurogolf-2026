#!/usr/bin/env python3
"""Search exact single-Conv classifiers on unique local patches."""
from pathlib import Path
import csv, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
import onnx
from onnx import helper, numpy_helper, TensorProto

ROOT=Path(__file__).resolve().parent; OUT=ROOT/'solvers_sgd_single';OUT.mkdir(exist_ok=True)

def load(t):
 d=json.load(open(ROOT/f'input/task{t:03d}.json'));xs=[];ys=[]
 for e in d.get('train',[])+d.get('test',[])+d.get('arc-gen',[]):
  if max(len(e['input']),len(e['input'][0]),len(e['output']),len(e['output'][0]))>30:continue
  x=np.zeros((10,30,30),np.float32);y=np.zeros((10,30,30),np.bool_)
  for r,row in enumerate(e['input']):
   for c,v in enumerate(row):x[v,r,c]=1
  for r,row in enumerate(e['output']):
   for c,v in enumerate(row):y[v,r,c]=1
  xs.append(x);ys.append(y)
 return np.stack(xs),np.stack(ys)

def unique_patches(x,y,k):
 xt=torch.from_numpy(x);p=F.unfold(xt,kernel_size=k,padding=k//2).transpose(1,2).reshape(-1,10*k*k).numpy()
 yy=y.transpose(0,2,3,1).reshape(-1,10)
 u,idx,inv=np.unique(p,axis=0,return_index=True,return_inverse=True)
 uy=yy[idx]
 if not np.array_equal(yy,uy[inv]):return None,None,len(u)
 return u,uy,len(u)

def train(u,y,k,seeds=(0,1,2),steps=1500):
 x=torch.tensor(u,device='cuda');target=torch.tensor(np.where(y,1.,-1.),device='cuda')
 for seed in seeds:
  torch.manual_seed(seed);lin=torch.nn.Linear(10*k*k,10).cuda();opt=torch.optim.Adam(lin.parameters(),lr=.05)
  for step in range(steps):
   z=lin(x);loss=torch.relu(1-target*z).square().mean();opt.zero_grad();loss.backward();opt.step()
   if step%100==99 and torch.equal(z>0,target>0):return lin
  if torch.equal(lin(x)>0,target>0):return lin
 return None

def export(lin,k,path):
 w=lin.weight.detach().cpu().numpy().reshape(10,10,k,k).astype(np.float32);b=lin.bias.detach().cpu().numpy().astype(np.float32)
 g=helper.make_graph([helper.make_node('Conv',['input','W','B'],['output'],pads=[k//2]*4)],'singleconv',
 [helper.make_tensor_value_info('input',TensorProto.FLOAT,[1,10,30,30])],[helper.make_tensor_value_info('output',TensorProto.FLOAT,[1,10,30,30])],
 [numpy_helper.from_array(w,'W'),numpy_helper.from_array(b,'B')])
 m=helper.make_model(g,opset_imports=[helper.make_opsetid('',18)]);m.ir_version=8;onnx.checker.check_model(m);onnx.save(m,path)

def main():
 costs={int(r['task']):int(r['cost']) for r in csv.DictReader(open(ROOT/'full_audit_v93_verified.csv')) if r['status']=='ok'}
 tasks=sorted((t for t,c in costs.items() if c>910),key=lambda t:-costs[t])
 limit=int(os.environ.get('TASK_LIMIT','60'));tasks=tasks[:limit]
 for t in tasks:
  x,y=load(t)
  for k in (1,3):
   if costs[t] <= 10*10*k*k+10:continue
   u,uy,n=unique_patches(x,y,k)
   if u is None:
    print(f'task{t:03d} k{k} contradictory unique={n}',flush=True);continue
   lin=train(u,uy,k)
   if lin is None:
    print(f'task{t:03d} k{k} nonseparable unique={n}',flush=True);continue
   p=OUT/f'task{t:03d}_k{k}.onnx';export(lin,k,p)
   print(f'EXACT_PATCH task{t:03d} k{k} baseline={costs[t]} unique={n} path={p}',flush=True)

if __name__=='__main__':main()
