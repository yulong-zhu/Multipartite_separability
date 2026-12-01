"""Section II, Eqs. (5), (9)-(13); Appendix A polynomial recurrence.

The recurrence keeps unequal row/column weights until its final extraction.
Arrays are batched over seeds. General blocks cost exponentially in block size.
"""
import math
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp


def orbit_data(n):
    """Eq. (12): (a,c) labels and exact integer multiplicities."""
    keys = [(a, c) for a in range(n+1) for c in range(max(0, 2*a-n), a+1)]
    counts = [math.comb(n,c)*math.comb(n-c,a-c)*math.comb(n-a,a-c) for a,c in keys]
    return np.asarray(keys, dtype=int), np.asarray(counts, dtype=np.float64)


def orbit_sums(block_vectors, n):
    """Eqs. (A1)-(A4): return [s^a t^a u^c] product_X F_X per seed.

    Each vector has shape (seeds, 2**block_size). No full D x D state is built.
    Single-qubit blocks reduce exactly to the four updates in (A3).
    """
    r = block_vectors[0].shape[0]
    dp = jnp.zeros((r,n+1,n+1,n+1), dtype=jnp.complex128).at[:,0,0,0].set(1)
    for z in block_vectors:
        size = z.shape[1].bit_length()-1
        polynomial = {}
        for x in range(2**size):
            for y in range(2**size):
                key = (x.bit_count(),y.bit_count(),(x&y).bit_count())
                value = z[:,x]*z[:,y].conj()
                polynomial[key] = polynomial.get(key, 0) + value
        nxt = jnp.zeros_like(dp)
        for (a,b,c), value in polynomial.items():
            nxt = nxt.at[:,a:,b:,c:].add(
                dp[:,:n+1-a,:n+1-b,:n+1-c]*value[:,None,None,None])
        dp = nxt
    keys,_ = orbit_data(n)
    return dp[:,keys[:,0],keys[:,0],keys[:,1]]


def dense_orbit_average(matrix, n):
    """Independent dense expression of Eq. (5), useful for numerical checks."""
    keys,_ = orbit_data(n)
    lookup = {tuple(k):i for i,k in enumerate(keys)}
    labels = np.full((2**n,2**n), -1, dtype=int)
    for x in range(2**n):
        for y in range(2**n):
            if x.bit_count()==y.bit_count():
                labels[x,y]=lookup[(x.bit_count(),(x&y).bit_count())]
    result=jnp.zeros_like(matrix)
    for index in range(len(keys)):
        mask=jnp.asarray(labels==index)
        result=result+jnp.where(mask,jnp.sum(jnp.where(mask,matrix,0))/np.sum(labels==index),0)
    return result
