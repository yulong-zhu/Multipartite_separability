"""Section II in order: Eq. (1) structures, (2) target, (4)-(13) ansatz/loss."""
import math
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from .states import pure_state, state_basis
from .structures import validate_spec, permutation_invariant
from .symmetry import orbit_data, orbit_sums, dense_orbit_average


class Ensemble:
    """Pure block products with softmax weights; labels are 0-based in code."""
    def __init__(self, n, name, spec, k=32, symmetry='auto', excitations=None):
        self.spec=validate_spec(spec)
        if self.spec['n']!=n:
            raise ValueError('Structure and target qubit counts differ')
        self.n,self.d,self.name=n,2**n,name
        self.excitations=(n//2 if excitations is None else int(excitations)) if name=='Dicke' else (1 if name=='W' else -1)
        self.psi=pure_state(n,name,excitations)
        self.partitions=self.spec['partitions']
        if not isinstance(k,int) or isinstance(k,bool) or k<1:
            raise ValueError('k must be a positive integer seed budget')
        self.terms_per_partition=math.ceil(k/len(self.partitions))
        self.k=self.terms_per_partition*len(self.partitions)
        if symmetry=='auto':
            symmetry='stabilizer' if name in ('GHZ','Cluster') else ('orbit' if permutation_invariant(self.spec) else 'none')
        if symmetry not in ('none','stabilizer','orbit'):
            raise ValueError('symmetry must be auto, none, stabilizer or orbit')
        if symmetry=='stabilizer' and name not in ('GHZ','Cluster'):
            raise ValueError('Full stabilizer average requires GHZ or open-chain Cluster')
        if symmetry=='orbit' and (name not in ('W','Dicke') or not permutation_invariant(self.spec)):
            raise ValueError('Full permutation average must preserve the target and partition family')
        self.symmetry=symmetry
        self.basis=state_basis(n,name) if symmetry=='stabilizer' else None
        self.keys,self.counts=orbit_data(n)

    def random_parameters(self, seed):
        rng=np.random.default_rng(seed)
        r=self.terms_per_partition
        factors=tuple(tuple(jnp.asarray(rng.normal(size=(r,2**len(block),2))) for block in pi) for pi in self.partitions)
        return {'factors':factors,'logits':jnp.zeros(self.k,dtype=jnp.float64)}

    def normalize(self, params):
        """Eq. (4): exact algebraic normalization; invalid zero factors fail the fit."""
        factors=[]
        for partition in params['factors']:
            blocks=[]
            for raw in partition:
                z=raw[...,0]+1j*raw[...,1]
                blocks.append(z/jnp.sqrt(jnp.sum(jnp.abs(z)**2,axis=-1,keepdims=True)))
            factors.append(tuple(blocks))
        return tuple(factors),jax.nn.softmax(params['logits'])

    def valid(self, params):
        valid=jnp.all(jnp.isfinite(params['logits']))
        for pi in params['factors']:
            for raw in pi:
                squared_norm=jnp.sum(raw**2,axis=(-1,-2))
                valid=valid & jnp.all(jnp.isfinite(raw)) & jnp.all(jnp.isfinite(squared_norm)) & jnp.all(squared_norm>0)
        return valid

    def seed_vectors(self, factors):
        """Tensor factors in each partition, then restore physical qubit order."""
        result=[]
        r=self.terms_per_partition
        for pi,blocks in zip(self.partitions,factors):
            u=jnp.ones((r,1),dtype=jnp.complex128)
            for z in blocks:
                u=(u[:,:,None]*z[:,None,:]).reshape(r,-1)
            order=[q for block in pi for q in block]
            axes=(0,)+tuple(order.index(q)+1 for q in range(self.n))
            result.append(u.reshape((r,)+(2,)*self.n).transpose(axes).reshape(r,self.d))
        return jnp.concatenate(result,axis=0)

    def target(self,p):
        """Eq. (2); numerical target for optimization, never reused as certificate."""
        return p*jnp.outer(self.psi,self.psi.conj())+(1-p)*jnp.eye(self.d)/self.d

    def orbit_coefficients(self,params):
        """Eq. (13) via Appendix A, including block-product seeds (A4)."""
        factors,w=self.normalize(params)
        sums=jnp.concatenate([orbit_sums(blocks,self.n) for blocks in factors],axis=0)
        return jnp.sum(w[:,None]*sums,axis=0)/jnp.asarray(self.counts)

    def density(self,params):
        factors,w=self.normalize(params)
        u=self.seed_vectors(factors)
        raw=u.T@(w[:,None]*u.conj())
        if self.symmetry=='stabilizer':
            b=jnp.asarray(self.basis)
            probability=jnp.sum(w[:,None]*jnp.abs(u@b.conj())**2,axis=0)
            return (b*probability[None,:])@b.conj().T
        if self.symmetry=='orbit':
            return dense_orbit_average(raw,self.n)
        return raw

    def loss(self,params,p):
        """Eqs. (6), (7)-(8), or (10)-(12), all with the same unscaled loss."""
        if self.symmetry=='stabilizer':
            factors,w=self.normalize(params)
            u=self.seed_vectors(factors)
            probability=jnp.sum(w[:,None]*jnp.abs(u@jnp.asarray(self.basis).conj())**2,axis=0)
            target=jnp.full(self.d,(1-p)/self.d).at[0].add(p)
            return self.d*jnp.sum((probability-target)**2)
        if self.symmetry=='orbit':
            a,c=self.keys.T
            target=p*jnp.asarray(a==self.excitations)/math.comb(self.n,self.excitations)+(1-p)*jnp.asarray(a==c)/self.d
            return self.d*jnp.sum(jnp.asarray(self.counts)*jnp.abs(self.orbit_coefficients(params)-target)**2)
        return self.d*jnp.sum(jnp.abs(self.density(params)-self.target(p))**2)
