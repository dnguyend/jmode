import jax.numpy as jnp
from jax import Array, jit, jvp, vjp


from ..utils.random import RandomKey
from ..utils.utils import jpolar, sym
from .global_manifold import GlobalManifold


class Stiefel(GlobalManifold):
    """Real ``(n, p)`` frames with orthonormal columns and ``p <= n``.

    Multipliers are symmetric ``(p, p)`` matrices. ``alpha`` is stored as
    part of the manifold configuration. The inherited affine projection
    uses the Euclidean normal correction for the frame constraint.
    """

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
        """Return the Gram matrix minus the identity."""
        return y.T@y - jnp.eye(y.shape[1])

    @jit(static_argnums=(0,))
    def n_func(self, y: Array, mu: Array) -> Array:
        return 0.5*y@mu

    @jit(static_argnums=(0,))
    def n_func_adj(self, y: Array, pp: Array) -> Array:
        """Return the Frobenius adjoint on the symmetric multiplier space."""
        return sym(super().n_func_adj(y, pp))

    @jit(static_argnums=(0,))
    def approx_nearest(self, q: Array) -> Array:
        """Return the polar retraction of a full-column-rank matrix."""
        return jpolar(q)

    @jit(static_argnums=(0,))
    def d_approx_nearest(self, q: Array, dq: Array) -> tuple[Array, Array]:
        """Return the retracted point and its directional derivative."""
        return jvp(self.approx_nearest, (q,), (dq,))

    @jit(static_argnums=(0,))
    def d_approx_nearest_T(self, q: Array, pp: Array) -> Array:
        """Pull a cotangent back through the polar retraction."""
        point, pullback = vjp(self.approx_nearest, q)
        return pullback(pp.astype(point.dtype))[0]
