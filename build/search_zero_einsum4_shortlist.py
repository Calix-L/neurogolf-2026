#!/usr/bin/env python3
"""Four-copy relational Einsum search for ARC tasks.

Supports one or more canonical spatial reduction labels.  Operand ordering is
canonical because all four operands are the same graph input.
"""
import argparse,itertools,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent

def enc(g, side):
 a=np.zeros((1,10,side,side),np.float32)
 for i,r in enumerate(g):
  for j,v in enumerate(r):a[0,v,i,j]=1
 return a

def example_side(e):
 return max(len(e['input']),len(e['input'][0]),
            len(e['output']),len(e['output'][0]))

def equations(extra, allow_repeat=False):
 reductions='xyz'[:extra]
 spatial='hw'+reductions
 pairs=[''.join(q) for q in (itertools.product(spatial,repeat=2)
                              if allow_repeat else itertools.permutations(spatial,2))]
 out=[]
 for ss in itertools.product(pairs,repeat=4):
  z=''.join(ss)
  if not set('hw'+reductions)<=set(z):continue
  for cc in itertools.product('ck',repeat=4):
   if 'c' not in cc:continue
   operands=sorted('n'+cc[i]+ss[i] for i in range(4))
   out.append(','.join(operands)+'->nchw')
 return sorted(set(out))

def main():
 p=argparse.ArgumentParser();p.add_argument('--task',type=int,required=True);p.add_argument('--extra',type=int,default=1,choices=(1,2,3));p.add_argument('--allow-repeat',action='store_true');p.add_argument('--equations-file');p.add_argument('--output',required=True);a=p.parse_args();qs=json.loads((ROOT/a.equations_file).read_text()) if a.equations_file else equations(a.extra,a.allow_repeat);d=json.loads((ROOT/'input'/f'task{a.task:03d}.json').read_text());ex=sorted(sum((d.get(k,[]) for k in ('train','test','arc-gen')),[]),key=example_side);surv=qs;print('equations',len(qs),flush=True)
 for e in ex:
  side=example_side(e)
  x,y=enc(e['input'],side),enc(e['output'],side);ns=[]
  for q in surv:
   # A direct four-input contraction can materialize the full Cartesian
   # product of both reduction axes.  Greedy pairwise contraction is tens to
   # hundreds of times faster for the same exact positive semiring result.
   try:z=np.einsum(q,x,x,x,x,optimize='greedy')
   except (ValueError,MemoryError):continue
   if z.shape==y.shape and np.array_equal(z>0,y>0):ns.append(q)
  surv=ns
  if not surv:break
 r={'task':a.task,'fixed_examples':len(ex),'equations':surv};(ROOT/a.output).write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r),flush=True)
if __name__=='__main__':main()
