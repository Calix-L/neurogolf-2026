#!/usr/bin/env python3
"""Search three-copy conjunctive-query Einsums over all fixed examples."""
import argparse,itertools,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent

def enc(g, side):
 a=np.zeros((1,10,side,side),np.float32)
 for i,r in enumerate(g):
  for j,v in enumerate(r):a[0,v,i,j]=1
 return a

def eqs(extra):
 spatial='hw'+'xyz'[:extra]
 pairs=[''.join(q) for q in itertools.permutations(spatial,2)]
 ch=[q for q in itertools.product('ck',repeat=3) if 'c' in q]
 out=[]
 for ss in itertools.product(pairs,repeat=3):
  labels=''.join(ss)
  if not set('hw')<=set(labels):continue
  # every reduction label is canonical and actually appears
  if any(x not in labels for x in 'xyz'[:extra]):continue
  # Every operand is the same graph input.  Operand permutations are exactly
  # equivalent, so canonical ordering removes almost a 3! search multiplier.
  for cc in ch:
   operands=sorted('n'+cc[i]+ss[i] for i in range(3))
   out.append(','.join(operands)+'->nchw')
 return sorted(set(out))

def main():
 p=argparse.ArgumentParser();p.add_argument('--start',type=int,default=1);p.add_argument('--end',type=int,default=400);p.add_argument('--extra',type=int,default=1);p.add_argument('--output',required=True);a=p.parse_args();qs=eqs(a.extra);hits=[];print('equations',len(qs),flush=True)
 for t in range(a.start,a.end+1):
  d=json.loads((ROOT/'input'/f'task{t:03d}.json').read_text());ex=sum((d.get(k,[]) for k in ('train','test','arc-gen')),[])
  # With only c/k channel labels, a positive monomial cannot create a color
  # that is absent from its input relation.  This necessary condition cheaply
  # eliminates many tasks before running thousands of dense contractions.
  if any(not set(sum(e['output'],[])) <= set(sum(e['input'],[])) for e in ex):
   continue
  surv=qs
  for e in ex:
   side=max(len(e['input']),len(e['input'][0]),len(e['output']),len(e['output'][0]))
   x,y=enc(e['input'],side),enc(e['output'],side);ns=[]
   for q in surv:
    try:z=np.einsum(q,x,x,x,optimize=False)
    except (ValueError,MemoryError):continue
    if z.shape==y.shape and np.array_equal(z>0,y>0):ns.append(q)
   surv=ns
   if not surv:break
  if surv:r={'task':t,'fixed_examples':len(ex),'equations':surv};hits.append(r);print(json.dumps(r),flush=True)
 (ROOT/a.output).write_text(json.dumps(hits,indent=2)+'\n')
if __name__=='__main__':main()
