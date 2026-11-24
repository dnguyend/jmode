"""Base class for manifold in global embedded coordinates
"""
from jax import random as jrandom


class RandomKey:
    def __init__(self, seed):
        self.key = jrandom.PRNGKey(seed)

    def change_key(self, key):
        self.key = key

    def randn(self, shape):
        tmp, sk = jrandom.split(self.key)
        ret = jrandom.normal(sk, shape)
        self.change_key(tmp)
        return ret

    def uniform(self, shape=(), dtype=None, minval=0.0, maxval=1.0):
        tmp, sk = jrandom.split(self.key)
        ret = jrandom.uniform(self.key, shape, dtype, minval, maxval)
        self.change_key(tmp)
        return ret
