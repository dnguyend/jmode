import jax.numpy as jnp
import jax.numpy.linalg as jla
from jax import Array, jit


from ..utils.random import RandomKey
from .global_manifold import GlobalManifold


class Stiefel(GlobalManifold):
    def __init__(self, shape: list | tuple, alpha: Array) -> None:
        self.shape = tuple(shape)
        n, p = shape
        self.coshape = (p, p)

        self.dim = (n-p)*p + (p*(p-1))//2
        self.alpha = alpha

    def name(self) -> str:
        """ name of the manifold.
        """
        return f"Stiefel({self.shape})"

    def rand_point(self, key: RandomKey) -> Array:
        """ A random point on the manifold.
        """
        return self.approx_nearest(self.rand_ambient(key))

    @jit(static_argnums=(0,))
    def constraint(self, y: Array) -> Array:
        return y.T@y - jnp.eye(y.shape[1])

    @jit(static_argnums=(0,))
    def n_func(self, y: Array, mu: Array) -> Array:
        return 0.5*y@mu

    @jit(static_argnums=(0,))
    def approx_nearest(self, q: Array) -> Array:
        """ find point on the manifold that
        is nearest to q, same order as the nearest point
        """
        ei, ev = jla.eigh(q.T@q)
        return ((q@ev)*(ei**(-.5))[None, :])@ev.T
