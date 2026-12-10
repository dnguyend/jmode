"""A mutable wrapper around a JAX random key for eager code."""
from jax import random as jrandom


class RandomKey:
    """Hold and advance a JAX PRNG key initialized from an integer seed.

    The current key is available as ``key``. Use this mutable wrapper outside
    JAX transformations and pass explicit keys inside compiled functions.
    """

    def __init__(self, seed):
        self.key = jrandom.PRNGKey(seed)

    def change_key(self, key):
        """Replace the stored key with the supplied JAX key."""
        self.key = key

    def randn(self, shape):
        """Draw a standard-normal array of ``shape`` and advance the stored key."""
        tmp, sk = jrandom.split(self.key)
        ret = jrandom.normal(sk, shape)
        self.change_key(tmp)
        return ret

    def uniform(self, shape=(), dtype=None, minval=0.0, maxval=1.0):
        """Draw uniform samples on ``[minval, maxval)`` and advance the key.

        The method samples with the current key and stores the first key
        returned by splitting it. ``shape=()`` produces a scalar array and
        ``dtype=None`` selects JAX's default floating dtype.
        """
        tmp, sk = jrandom.split(self.key)
        ret = jrandom.uniform(self.key, shape, dtype, minval, maxval)
        self.change_key(tmp)
        return ret
