
from jax import jit, Array
import jax.numpy as jnp
import jax.numpy.linalg as jla

from ..utils.random import RandomKey
from .global_manifold import GlobalManifold


class FullMatrix():
    def __init__(self, shape):
        """ a batch metric
        """
        self.shape = shape
        self.dim = shape[0]*shape[1]

    def name(self):
        return f"FullMatrix({self.shape})"

    def inner_ambient(self, a: Array, b: Array) -> Array:
        """ Inner product of the ambient space

        :param a: a vector in ambient space,
        :param b: a vector in ambient space,
        :return: the inner product of a and b using the metric :math:`\\mathsf{g}` .
        """
        return jnp.sum(a*b)

    def rand_ambient(self, key: RandomKey) -> Array:
        """Random ambient vector.
        """
        return key.randn(self.shape)

    def rand_point(self, key: RandomKey) -> Array:
        return self.rand_ambient(key)

    def rand_vec(self, key: RandomKey, x) -> Array:
        return self.rand_ambient(key)
    
