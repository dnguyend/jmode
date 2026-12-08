import jax.numpy as jnp
import jax.numpy.linalg as jla
from jax import jit

from .stiefel_lyapunov_exponent import StiefelLEODEBase
from ..utils.utils import expmv_antisymmetric_thin


class StiefelLyapunovDJODE(StiefelLEODEBase):
    """Apply a rotating diagonal operator using the thin SVD of ``Jpar``.

    J = [[0, -Jpar.T], [Jpar, 0]], where Jpar is static_pars[0].
    A(t) = exp(tJ) @ diag((1 + sum(alp**2)) * D0) @ exp(-tJ) + J.
    """

    def __init__(self, man, ambient_integrator_class, static_pars, *,
                 initial_frame=None, frame_seed: int = 0):
        super().__init__(man, ambient_integrator_class, static_pars,
                         initial_frame=initial_frame, frame_seed=frame_seed)
        n = man.shape[0]
        self.Jpar = static_pars[0]
        self.JU, self.Js, self.JVh = jla.svd(self.Jpar, full_matrices=False)
        self.D0 = (3. - jnp.arange(1, n + 1)) / n

    @jit(static_argnums=(0,))
    def Ax(self, t, x, alp):
        p = self.Jpar.shape[1]
        U, s, Vh = self.JU, self.Js, self.JVh
        emtJx = expmv_antisymmetric_thin(U, s, Vh, -t, x)
        diagonal = (1 + jnp.sum(alp**2)) * self.D0
        rotated = expmv_antisymmetric_thin(U, s, Vh, t, diagonal[:, None] * emtJx)
        Jx = jnp.concatenate([-self.Jpar.T @ x[p:, :], self.Jpar @ x[:p, :]])
        return rotated + Jx
