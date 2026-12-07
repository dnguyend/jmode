from abc import ABC, abstractmethod

import jax.numpy as jnp
import jax.numpy.linalg as jla
from jax import jit

from ..core.parametrized_ode import ParametrizedODE
from ..utils.utils import expmv_antisymmetric_thin


class StiefelLEODEBase(ParametrizedODE, ABC):
    """Stiefel dynamics driven by the subclass's ``Ax(t, x, alp)``."""

    def __init__(self, man, ambient_integrator_class, static_pars):
        super().__init__(man, ambient_integrator_class, static_pars)
        n, p = man.shape
        self.x_0_base = jnp.zeros((n, p)).at[:p, :].set(jnp.eye(p))

    def name(self):
        return type(self).__name__

    @classmethod
    def loskew(cls, A):
        B = jnp.tril(A, -1)
        return B - B.T

    def x_0(self, alp):
        """Return the initial Stiefel frame."""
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
