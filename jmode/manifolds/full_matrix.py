
import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla

from ..utils.utils import (grand, sym, sym2, asym, esqrtm)
from .global_manifold import GlobalManifold


class FullMatrix(GlobalManifold):
    def __init__(self, shape):
        """ a batch metric
        """
        self.shape = shape
        self.dim = shape[0]*shape[1]

    @jax.jit(static_argnums=(0,))
    def name(self):
        return f"FullMatrix({self.shape})"

    @jax.jit(static_argnums=(0,))
    def aff_proj(self, x, omg):
        """ affine projection
        """
        return omg

    @jax.jit(static_argnums=(0,))
    def aff_proj_T(self, x, omg):
        """ adjoint of aff_proj
        """
        return omg

    @jax.jit(static_argnums=(0,))
    def d_aff_proj(self, x, dx, omg):
        """ derivative of aff_proj
        """
        return jnp.zeros_like(omg)

    @jax.jit(static_argnums=(0,))    
    def d_aff_proj_T(self, x, dx, omg):
        """ transpose of aff_proj
        """
        return jnp.zeros_like(omg)

    def x_aff_proj(self, x, omg, pp):
        return jnp.zeros_like(omg)

    def rand_point(self, key):
        return grand(key, (self.shape[0], self.shape[1]))

    def rand_vec(self, key, x):
        return grand(key, (self.shape[0], self.shape[1]))

    @jax.jit(static_argnums=(0,))
    def approx_nearest(self, q):
        """ find point on the manifold that
        is nearest to q, same order as the nearest point
        """
        return q

    def cotangent_approx_nearest(self, x, p, dq, dp):
        return x+dq, p+dp

    @jax.jit(static_argnums=(0,))
    def d_approx_nearest(self, q, dq):
        """ find point on the manifold that
        is nearest to q, same order as the nearest point
        """
        return q, dq

    @jax.jit(static_argnums=(0,))
    def d_approx_nearest_T(self, q, dq):
        """ find point on the manifold that
        is nearest to q, same order as the nearest point
        """
        return q, dq


