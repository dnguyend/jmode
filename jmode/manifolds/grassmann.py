import jax.numpy as jnp
import jax.numpy.linalg as jla
from jax import Array, jit

from ..utils.random import RandomKey
from ..utils.utils import (sym, sym2, asym, jpolar)
from .global_manifold import GlobalManifold


class Grassmann(GlobalManifold):
    """Real ``p``-dimensional subspaces represented by ``(n, p)`` frames.

    The columns of each representative are orthonormal. Use ``hproj`` for
    horizontal directions that change the represented subspace.
    """

    def __init__(self, shape: tuple[int, int] | list[int]) -> None:
        self.shape = shape
        n, p = shape
        self.coshape = (p, p)        
        self.dim = (n-p)*p

    def name(self) -> str:
        return f"Grassmann({self.shape})"

    @jit(static_argnums=(0,))
    def tproj(self, x: Array, omg: Array) -> Array:
        """ projection to tangent space
        """
        return omg - x@sym(x.T@omg)

    @jit(static_argnums=(0,))
    def tproj_T(self, x: Array, omg: Array) -> Array:
        """ adjoint of tproj
        """
        return self.tproj(x, omg)

    @jit(static_argnums=(0,))    
    def hproj(self, x: Array, omg: Array) -> Array:
        """Project each column of ``omg`` onto the complement of ``span(x)``."""
        return omg - x@(x.T@omg)

    @jit(static_argnums=(0,))    
    def hproj_T(self, x: Array, omg: Array) -> Array:
        """Apply the transpose of the horizontal projector."""
        return self.hproj(x, omg)

    @jit(static_argnums=(0,))
    def aff_proj(self, x: Array, omg: Array) -> Array:
        return self.tproj(x, omg)

    @jit(static_argnums=(0,))
    def aff_proj_T(self, x: Array, omg: Array) -> Array:
        return self.tproj_T(x, omg)

    @jit(static_argnums=(0,))
    def d_aff_proj(self, x: Array, dx: Array, omg: Array) -> Array:
        return - dx@sym(x.T@omg) - x@sym(dx.T@omg)

    @jit(static_argnums=(0,))
    def x_aff_proj(self, x: Array, pp: Array, omg: Array) -> Array:
        return - pp@sym(x.T@omg) - omg@sym(x.T@pp)

    @jit(static_argnums=(0,))
    def vproj(self, x: Array, omg: Array) -> Array:
        return x@asym(x.T@omg)

    def rand_vec(self, key: RandomKey, x: Array) -> Array:
        """random tangent vector
        """
        omg = key.randn(self.shape)
        return self.tproj(x, omg)

    def rand_vvec(self, key: RandomKey, x: Array) -> Array:
        """random tangent vector
        """
        a = asym(key.randn((self.shape[1], self.shape[1])))
        return x.at[:-1, :].set(x[:-1, :]@a).at[-1, :].set(-a@x[-1, :])

    def rand_hvec(self, key: RandomKey, x: Array) -> Array:
        omg = key.randn(self.shape)
        return omg - x@(x.T@omg)

    def rand_point(self, key: RandomKey) -> Array:
        """ A random point on the manifold.
        """
        return self.approx_nearest(self.rand_ambient(key))

    @jit(static_argnums=(0,))
    def d_hproj_hor(self, x: Array, xi: Array, eta: Array) -> Array:
        """ Both xi and eta are horizontal vectors
        """
        return - x@(xi.T@eta)
    
    @jit(static_argnums=(0,))
    def n_func(self, y: Array, a: Array) -> Array:
        return 0.5*y@a

    @jit(static_argnums=(0,))
    def n_func_adj(self, y: Array, pp: Array) -> Array:
        return 0.5*sym(y.T@pp)

    @jit(static_argnums=(0,))    
    def constraint(self, y: Array) -> Array:
        return y.T@y - jnp.eye(y.shape[1])

    @jit(static_argnums=(0,))
    def d_constraint(self, y: Array, xi: Array) -> Array:
        return sym2(y.T@xi)

    @jit(static_argnums=(0,))
    def d_constraint_adj(self, y: Array, a: Array) -> Array:
        return 2*y@a
    
    @jit(static_argnums=(0,))
    def approx_nearest(self, q: Array) -> Array:
        """Return the orthonormal polar factor of full-column-rank ``q``."""
        return jpolar(q)

    @jit(static_argnums=(0,))
    def d_hproj(self, x: Array, xi: Array, omg: Array) -> Array:
        return -xi@(x.T@omg)-x@(xi.T@omg)

    @jit(static_argnums=(0,))
    def x_hproj(self, x: Array, omg: Array, z: Array) -> Array:
        return - omg@z.T@x - z@omg.T@x
    
    @jit(static_argnums=(0,))
    def d_approx_nearest(self, q: Array, dq: Array) -> tuple[Array, Array]:
        """Return the retracted frame and its derivative in direction ``dq``."""
        ei, ev = jla.eigh(q.T@q)
        vsig = jnp.sqrt(ei)
        isig = ev@((1/vsig)[:, None]*ev.T)
        m = ev.T@(q.T@dq + dq.T@q)@ev
        dsig = ev@(m/(vsig[:, None] + vsig[None, :]))@ev.T
        return q@isig, \
            dq@isig - q@isig@dsig@isig

    @jit(static_argnums=(0,))
    def d_approx_nearest_T(self, q: Array, pp: Array) -> Array:
        """Pull the frame cotangent ``pp`` back through the polar retraction."""
        ei, ev = jla.eigh(q.T@q)
        vsig = jnp.sqrt(ei)
        isig = ev@((1/vsig)[:, None]*ev.T)
        return pp@isig - q@(ev@((ev.T@sym2(q.T@pp)@ev) \
                                / (vsig[:, None] * vsig[None, :])/(vsig[:, None] + vsig[None, :]))@ev.T)

    
