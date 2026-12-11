from abc import ABC, abstractmethod

import jax.numpy as jnp
from jax import jit

from ..core.parametrized_ode import ParametrizedODE
from ..utils.random import RandomKey


class StiefelLEODEBase(ParametrizedODE, ABC):
    """Stiefel dynamics driven by the subclass's ``Ax(t, x, alp)``."""

    def __init__(self, man, ambient_integrator_class, static_pars, *,
                 initial_frame=None, frame_seed: int = 0):
        super().__init__(man, ambient_integrator_class, static_pars)
        if initial_frame is None:
            initial_frame = man.rand_ambient(RandomKey(frame_seed))
        self.x_0_base = jnp.asarray(initial_frame)
        if self.x_0_base.shape != tuple(man.shape):
            raise ValueError(f"Expected initial frame shape {man.shape}, got {self.x_0_base.shape}")

    def name(self):
        return type(self).__name__

    @classmethod
    def loskew(cls, A):
        """Subtract the transpose of the strict lower triangle from itself."""
        B = jnp.tril(A, -1)
        return B - B.T

    def x_0(self, alp):
        """Orthonormalize the supplied frame or the reproducible Gaussian draw."""
        return self.man.approx_nearest(self.x_0_base)

    @abstractmethod
    def Ax(self, t, x, alp):
        """Return the operator applied to the columns of ``x`` using JAX."""
        raise NotImplementedError

    @jit(static_argnums=(0,))
    def vector_field(self, t, x, alp):
        """Form the Stiefel vector field from the operator product."""
        Ax = self.Ax(t, x, alp)
        xTAx = x.T @ Ax
        return Ax - x @ xTAx + x @ self.loskew(xTAx)

    @jit(static_argnums=(0,))
    def bfun(self, t, x, alp):
        """Return the upper triangular correction in the Stiefel vector field."""
        xTAx = x.T @ self.Ax(t, x, alp)
        return xTAx - self.loskew(xTAx)
