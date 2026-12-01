"""Outward-rounded residual enclosure and a sufficient full-separability bound.

The saved binary64 local coordinates and positive floating-point weights are
interpreted as exact rationals and normalized mathematically. No eigensolver,
JAX loss, SDP, or analytic reference decomposition is used by this checker.
Assumption: NumPy basic binary64 operations follow IEEE-754 round-to-nearest;
nextafter expands every arithmetic result outward. Overflow is rejected.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
import numpy as np


def down(x): return np.nextafter(x,-np.inf)
def up(x): return np.nextafter(x,np.inf)
def point(x):
    x=np.asarray(x,dtype=np.float64)
    return x,x
def add(a,b): return down(a[0]+b[0]),up(a[1]+b[1])
def neg(a): return -a[1],-a[0]
def sub(a,b): return add(a,neg(b))
def mul(a,b):
    v=np.broadcast_arrays(a[0]*b[0],a[0]*b[1],a[1]*b[0],a[1]*b[1])
    return down(np.minimum.reduce(v)),up(np.maximum.reduce(v))
def div(a,b):
    if np.any((b[0]<=0)&(b[1]>=0)):
        raise ArithmeticError('Interval division by zero')
    inv=(down(1/b[1]),up(1/b[0]))
    return mul(a,inv)
def square(a):
    lo=np.minimum(a[0]*a[0],a[1]*a[1])
    lo=np.where((a[0]<=0)&(a[1]>=0),0,down(lo))
    hi=up(np.maximum(a[0]*a[0],a[1]*a[1]))
    return lo,hi
def take(a,idx): return a[0][idx],a[1][idx]
def reshape(a,shape): return a[0].reshape(shape),a[1].reshape(shape)
def isum(a,axis=0):
    lo=np.moveaxis(a[0],axis,0); hi=np.moveaxis(a[1],axis,0)
    out=point(np.zeros(lo.shape[1:]))
    for i in range(len(lo)):
        out=add(out,(lo[i],hi[i]))
    return out
def cadd(a,b): return add(a[0],b[0]),add(a[1],b[1])
def cmul(a,b):
    return sub(mul(a[0],b[0]),mul(a[1],b[1])),add(mul(a[0],b[1]),mul(a[1],b[0]))
def cscale(a,b): return mul(a[0],b),mul(a[1],b)
def creshape(a,shape): return reshape(a[0],shape),reshape(a[1],shape)
def ctake(a,idx): return take(a[0],idx),take(a[1],idx)


def interval_ensemble(raw,weights,n,name,symmetry):
    k=raw.shape[1]
    assert raw.shape==(n,k,2,2) and np.all(np.isfinite(raw))
    assert np.all(np.isfinite(weights)) and np.all(weights>=0) and np.any(weights>0)
    # Each complex ket is (a+ib,c+id). Local projectors are rational functions.
    a,b,c,d=[point(raw[:,:,j,h]) for j,h in [(0,0),(0,1),(1,0),(1,1)]]
    aa=add(square(a),square(b)); cc=add(square(c),square(d))
    norm=add(aa,cc)
    if np.any(norm[0]<=0): raise ArithmeticError('Zero local factor')
    diag0=div(aa,norm); diag1=div(cc,norm)
    off_r=div(add(mul(a,c),mul(b,d)),norm)
    off_i=div(sub(mul(b,c),mul(a,d)),norm)
    lr0=np.zeros((n,k,2,2));lr1=np.zeros_like(lr0)
    li0=np.zeros_like(lr0);li1=np.zeros_like(lr0)
    for v,idx in [(diag0,(slice(None),slice(None),0,0)),(diag1,(slice(None),slice(None),1,1)),
                  (off_r,(slice(None),slice(None),0,1)),(off_r,(slice(None),slice(None),1,0))]:
        lr0[idx],lr1[idx]=v
    li0[:,:,0,1],li1[:,:,0,1]=off_i
    li0[:,:,1,0],li1[:,:,1,0]=neg(off_i)
    local=((lr0,lr1),(li0,li1))
    w=div(point(weights),isum(point(weights)))
    D=2**n
    # Stream one rank-one product projector at a time.  The former vectorized
    # implementation stored K x D x D interval arrays and became the dominant
    # memory bottleneck at N=8,9.  This form has O(D^2) peak memory while using
    # exactly the same outward-rounded arithmetic.
    sigma=(point(np.zeros((D,D))),point(np.zeros((D,D))))
    for term in range(k):
        product=(point(np.ones((1,1))),point(np.zeros((1,1))))
        length=1
        for j in range(n):
            x=creshape(product,(length,1,length,1))
            y=creshape(ctake(ctake(local,j),term),(1,2,1,2))
            length*=2
            product=creshape(cmul(x,y),(length,length))
        sigma=cadd(sigma,cscale(product,take(w,term)))
    if not symmetry:
        return sigma
    if name in ('GHZ','Cluster'):
        indices=np.arange(D)
        generators=[]
        if name=='GHZ':
            generators.append((D-1,0))
            for j in range(1,n):
                generators.append((0,(1<<(n-1))|(1<<(n-1-j))))
        else:
            for j in range(n):
                zmask=0
                if j>0: zmask |= 1<<(n-j)
                if j<n-1: zmask |= 1<<(n-2-j)
                generators.append((1<<(n-1-j),zmask))
        for xmask,zmask in generators:
            index=indices^xmask
            signs=np.array([(-1)**(int(i&zmask).bit_count()) for i in index])
            changed=ctake(sigma,np.ix_(index,index))
            changed=cscale(changed,point(signs[:,None]*signs[None,:]))
            sigma=cscale(cadd(sigma,changed),point(.5))
        return sigma
    if name in ('W','Dicke'):
        # Permutations act by relabelling product factors, preserving full
        # separability even though SWAP is not a product unitary. Collective
        # phases remove unequal-excitation matrix elements. N+1 phases suffice.
        groups={}
        for i in range(D):
            for j in range(D):
                if i.bit_count()==j.bit_count():
                    groups.setdefault((i.bit_count(),(i&j).bit_count()),[]).append((i,j))
        result=tuple((np.zeros((D,D)),np.zeros((D,D))) for _ in range(2))
        for pairs in groups.values():
            ii,jj=np.asarray(pairs).T
            for cidx in (0,1):
                v=div(isum(take(sigma[cidx],(ii,jj))),point(len(pairs)))
                result[cidx][0][ii,jj]=v[0]
                result[cidx][1][ii,jj]=v[1]
        return result
    raise ValueError('Unrecognized symmetry')


def target_density(n,name,p,excitations=None):
    D=2**n
    signs=np.zeros(D,int)
    if name=='GHZ': signs[[0,D-1]]=1
    elif name=='Cluster':
        for i in range(D):
            bits=[(i>>(n-1-j))&1 for j in range(n)]
            signs[i]=(-1)**sum(bits[j]*bits[j+1] for j in range(n-1))
    elif name in ('W','Dicke'):
        m=1 if name=='W' else (n//2 if excitations is None else excitations)
        for i in range(D): signs[i]=int(i.bit_count()==m)
    else: raise ValueError(name)
    projector=div(point(signs[:,None]*signs[None,:]),point(np.count_nonzero(signs)))
    white=mul(div(sub(point(1),point(p)),point(D)),point(np.eye(D)))
    return add(mul(point(p),projector),white),point(np.zeros((D,D)))


def certify_file(path,out=None,verbose=True):
    started=time.perf_counter()
    path=Path(path)
    f=np.load(path,allow_pickle=False)
    raw=np.asarray(f['local']);n=int(f['n']);name=str(f['name']);p=float(f['p'])
    if not 0<=p<=1: raise ValueError('p outside [0,1]')
    symmetry=bool(f['symmetry'])
    # Conversion produces exact positive binary64 numbers, not an assumption
    # that exp itself was correctly rounded. The certificate normalizes these
    # stored numbers as exact rationals, independent of their provenance.
    if 'weights_rational' in f:
        w=f['weights_rational']
    else:
        a=np.asarray(f['logits']);w=np.exp(a-a.max())
    sigma=interval_ensemble(raw,w,n,name,symmetry)
    excitations=int(f['excitations']) if 'excitations' in f and int(f['excitations'])>=0 else None
    target=target_density(n,name,p,excitations)
    er=sub(target[0],sigma[0]);ei=sub(target[1],sigma[1])
    absr=np.maximum(np.abs(er[0]),np.abs(er[1]))
    absi=np.maximum(np.abs(ei[0]),np.abs(ei[1]))
    squared=add(square(point(absr)),square(point(absi)))
    sumsq=isum(reshape(squared,(-1,)))
    delta_up=float(up(np.sqrt(sumsq[1])))
    D=2**n
    factor_up=float(up(math.sqrt(D*(D**2-1))))
    b_up=float(up(factor_up*delta_up))
    lower=max(0.0,float(down(p/up(1+b_up))))
    if not np.isfinite(b_up): raise ArithmeticError('Nonfinite enclosure')
    cert=dict(n=n,state=name,p_test=p,certified_lower=lower,
              residual_frobenius_upper=delta_up,pauli_l1_upper=b_up,
              formula='p_L = round_down[p_test / round_up(1 + B_upper)]',
              guarantee='rho(p_L) is fully separable by outward-rounded residual enclosure and the Pauli separable ball',
              certificate_type='sufficient bound; not an optimality proof',
              arithmetic_assumption='IEEE-754 binary64 basic arithmetic; outward nextafter on every operation; no BLAS in verifier',
              symmetry=symmetry,k_seed=int(len(w)),source_file=path.name,
              source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
              elapsed_seconds=time.perf_counter()-started)
    if out:
        Path(out).write_text(json.dumps(cert,indent=2),encoding='utf-8')
    if verbose:
        print(json.dumps(cert,indent=2),flush=True)
    return cert


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('file')
    parser.add_argument('--out')
    args=parser.parse_args()
    certify_file(args.file,args.out)
