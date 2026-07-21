#!/usr/bin/env python3
"""Exhaustive canonical two-copy Einsum scan, including diagonal labels."""
import argparse, itertools, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent

def enc(g):
    a=np.zeros((1,10,30,30),np.float32)
    for i,row in enumerate(g):
        for j,v in enumerate(row): a[0,v,i,j]=1
    return a

def equations():
    spatial=set()
    for q in itertools.product("hwxy",repeat=4):
        if not set("hw") <= set(q): continue
        # Canonicalize anonymous/reduction labels by order of first occurrence.
        mp={}; out=[]
        for a in q:
            if a in "xy":
                if a not in mp: mp[a]="xy"[len(mp)]
                a=mp[a]
            out.append(a)
        spatial.add(tuple(out))
    batches=(("n","n"),("n","b"),("b","n"))
    channels=(("c","c"),("c","k"),("k","c"))
    out=[]
    for bs,cs,sp in itertools.product(batches,channels,spatial):
        a=bs[0]+cs[0]+sp[0]+sp[1]
        b=bs[1]+cs[1]+sp[2]+sp[3]
        out.append(f"{a},{b}->nchw")
    return sorted(set(out))

def main():
    p=argparse.ArgumentParser();p.add_argument('--start',type=int,default=1);p.add_argument('--end',type=int,default=400);p.add_argument('--output',required=True);a=p.parse_args()
    eqs=equations(); hits=[]
    print('equations',len(eqs),flush=True)
    for t in range(a.start,a.end+1):
        d=json.loads((ROOT/'input'/f'task{t:03d}.json').read_text())
        ex=sum((d.get(k,[]) for k in ('train','test','arc-gen')),[])
        surv=eqs
        for e in ex:
            x,y=enc(e['input']),enc(e['output']); ns=[]
            for q in surv:
                try:z=np.einsum(q,x,x,optimize=False)
                except (ValueError,MemoryError):continue
                if z.shape==y.shape and np.array_equal(z>0,y>0):ns.append(q)
            surv=ns
            if not surv:break
        if surv:
            r={'task':t,'fixed_examples':len(ex),'equations':surv};hits.append(r);print(json.dumps(r),flush=True)
    (ROOT/a.output).write_text(json.dumps(hits,indent=2)+'\n')

if __name__=='__main__':main()
