#!/usr/bin/env python3
"""Quantized one-hidden-channel local classifiers for tasks direct Conv misses.

Exports Conv(float)->QuantizeLinear(uint8)->ConvInteger(int32 output), whose
only charged activations are 3600h + 900h bytes.
"""
from pathlib import Path
import csv,json,os,glob
import numpy as np
import torch
import torch.nn.functional as F
import onnx
from onnx import helper,numpy_helper,TensorProto

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'solvers_sgd_qhidden';OUT.mkdir(exist_ok=True)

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

def patches(x,y,k=3):
 p=F.unfold(torch.from_numpy(x),k,padding=k//2).transpose(1,2).reshape(-1,10*k*k).numpy()
 yy=y.transpose(0,2,3,1).reshape(-1,10)
 # Fast necessary feasibility check without sorting large float patch matrices.
 seen={}
 for key,target in zip(map(bytes,np.packbits(p.astype(np.uint8),axis=1)),map(bytes,np.packbits(yy,axis=1))):
  if key in seen and seen[key]!=target:return None,None
  seen[key]=target
 return torch.tensor(p.reshape(-1,10,k,k),device='cuda'),torch.tensor(np.where(yy,1.,-1.),device='cuda')

def ste_quant_pos(x,scale):
 z=torch.clamp(x/scale,0,255);return z+(torch.round(z)-z).detach()
def ste_quant_w(w):
 s=torch.clamp(w.detach().abs().max()/127,min=1e-4);z=torch.clamp(w/s,-127,127);return z+(torch.round(z)-z).detach(),s

def ste_quant_w_batch(w):
 dims=tuple(range(1,w.ndim));s=torch.clamp(w.detach().abs().amax(dims,keepdim=True)/127,min=1e-4);z=torch.clamp(w/s,-127,127);return z+(torch.round(z)-z).detach()

def train(x,t,variant,h,seed,steps=2000):
 torch.manual_seed(seed)
 if variant=='k3k1':w1=torch.nn.Parameter(torch.randn(h,10,3,3,device='cuda')*.1);w2=torch.nn.Parameter(torch.randn(10,h,1,1,device='cuda')*.1)
 else:w1=torch.nn.Parameter(torch.randn(h,10,1,1,device='cuda')*.1);w2=torch.nn.Parameter(torch.randn(10,h,3,3,device='cuda')*.1)
 b1=torch.nn.Parameter(torch.full((h,),-.1,device='cuda'));opt=torch.optim.Adam([w1,b1,w2],lr=.03);hs=.02
 for step in range(steps):
  if variant=='k3k1':hidden=F.conv2d(x,w1,b1);hq=ste_quant_pos(hidden,hs);wq,ws=ste_quant_w(w2);z=F.conv2d(hq,wq).squeeze(-1).squeeze(-1)
  else:
   # Apply the 1x1 hidden transform independently at every patch location.
   hidden=F.conv2d(x,w1,b1);hq=ste_quant_pos(hidden,hs);wq,ws=ste_quant_w(w2);z=F.conv2d(hq,wq).squeeze(-1).squeeze(-1)
  loss=torch.relu(1-t*z).square().mean();opt.zero_grad();loss.backward();opt.step()
  with torch.no_grad():b1.clamp_(max=0)
  if step%100==99 and torch.equal(z>0,t>0):return w1.detach(),b1.detach(),w2.detach(),hs
 return (w1.detach(),b1.detach(),w2.detach(),hs) if torch.equal(z>0,t>0) else None

def train_batch(x,t,variant,h,seeds=8,steps=2000):
 """Train independent initializations in one fused GPU optimizer."""
 torch.manual_seed(1234+h);S=seeds;k=int(variant[1]);first_spatial=variant.endswith('k1')
 if first_spatial:
  w1=torch.nn.Parameter(torch.randn(S,h,10,k,k,device='cuda')*.1);w2=torch.nn.Parameter(torch.randn(S,10,h,device='cuda')*.1)
 else:
  w1=torch.nn.Parameter(torch.randn(S,h,10,device='cuda')*.1);w2=torch.nn.Parameter(torch.randn(S,10,h,k,k,device='cuda')*.1)
 b1=torch.nn.Parameter(torch.full((S,h),-.1,device='cuda'));opt=torch.optim.Adam([w1,b1,w2],lr=.03);hs=.02
 for step in range(steps):
  if first_spatial:
   hidden=torch.einsum('ncij,shcij->snh',x,w1)+b1[:,None,:];hq=ste_quant_pos(hidden,hs);wq=ste_quant_w_batch(w2);z=torch.einsum('snh,soh->sno',hq,wq)
  else:
   hidden=torch.einsum('ncij,shc->snhij',x,w1)+b1[:,None,:,None,None];hq=ste_quant_pos(hidden,hs);wq=ste_quant_w_batch(w2);z=torch.einsum('snhij,sohij->sno',hq,wq)
  loss=torch.relu(1-t[None]*z).square().mean();opt.zero_grad();loss.backward();opt.step()
  with torch.no_grad():b1.clamp_(max=0)
  if step%100==99:
   ok=((z>0)==(t[None]>0)).all((1,2));ids=torch.where(ok)[0]
   if len(ids):
    q=int(ids[0]);W1=w1[q].detach().reshape(h,10,k,k) if first_spatial else w1[q].detach().reshape(h,10,1,1);W2=w2[q].detach().reshape(10,h,1,1) if first_spatial else w2[q].detach();return W1,b1[q].detach(),W2,hs,q
 return None

def export(sol,variant,path):
 w1,b1,w2,hs=sol;w1=w1.cpu().numpy().astype(np.float32);b1=b1.cpu().numpy().astype(np.float32);wf=w2.cpu().numpy();ws=max(np.abs(wf).max()/127,1e-4);wq=np.clip(np.round(wf/ws),-127,127).astype(np.int8)
 k=int(variant[1]);pad=k//2;first_spatial=variant.endswith('k1');p1=[pad]*4 if first_spatial else [0]*4;p2=[0]*4 if first_spatial else [pad]*4
 nodes=[helper.make_node('Conv',['input','W1','B1'],['hf'],pads=p1),helper.make_node('QuantizeLinear',['hf','hs','hz'],['hq']),helper.make_node('ConvInteger',['hq','W2','hz','wz'],['output'],pads=p2)]
 ini=[numpy_helper.from_array(w1,'W1'),numpy_helper.from_array(b1,'B1'),numpy_helper.from_array(np.array(hs,np.float32),'hs'),numpy_helper.from_array(np.array(0,np.uint8),'hz'),numpy_helper.from_array(wq,'W2'),numpy_helper.from_array(np.array(0,np.int8),'wz')]
 g=helper.make_graph(nodes,'qhidden',[helper.make_tensor_value_info('input',TensorProto.FLOAT,[1,10,30,30])],[helper.make_tensor_value_info('output',TensorProto.INT32,[1,10,30,30])],ini);m=helper.make_model(g,opset_imports=[helper.make_opsetid('',18)]);m.ir_version=8;onnx.checker.check_model(m,full_check=True);onnx.save(m,path)

def main():
 costs={int(r['task']):int(r['cost']) for r in csv.DictReader(open(ROOT/'full_audit_v93_verified.csv')) if r['status']=='ok'}
 steps=int(os.environ.get('STEPS','2000'))
 explicit=os.environ.get('TASKS');tasks=[int(x) for x in explicit.split(',')] if explicit else sorted((t for t,c in costs.items() if c>4605),key=lambda t:-costs[t])[:int(os.environ.get('TASK_LIMIT','50'))]
 for tnum in tasks:
  x,y=load(tnum)
  for h in (1,2):
   if costs[tnum]<=4500*h+120*h:continue
   for variant in ('k3k1','k1k3','k5k1','k1k5','k7k1','k1k7'):
    k=int(variant[1]);p,t=patches(x,y,k)
    if p is None:continue
    sol=train_batch(p,t,variant,h,int(os.environ.get('SEEDS','8')),steps)
    if sol:
     *weights,seed=sol;path=OUT/f'task{tnum:03d}_{variant}_h{h}_s{seed}.onnx';export(tuple(weights),variant,path);print(f'EXACT task{tnum:03d} {variant} h{h} s{seed} baseline={costs[tnum]} path={path}',flush=True)

if __name__=='__main__':main()
