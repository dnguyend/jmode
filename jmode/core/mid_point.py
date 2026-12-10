"""Implicit midpoint integration in ambient coordinates."""

from jax import jit, Array

from jax.numpy import zeros_like
from .solver_interface import Kfunc

#: Scalar time or step width.
type Numeric = float | Array


class ImplicitMidPoint(Kfunc):
    """Second-order implicit midpoint step for the given ODE."""
        
    def K(self, t: Numeric, h: Numeric,
          x0: Array, x1: Array, alp: Array) -> Array:
        """Evaluate the field at time ``t + h/2`` and state ``(x0 + x1)/2``."""
        aode = self.aode
        return aode.vector_field(t + h / 2, 0.5 * (x0+x1), alp)
