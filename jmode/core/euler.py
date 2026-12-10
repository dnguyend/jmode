"""Forward Euler in ambient coordinates."""

from jax import jit, Array

from jax.numpy import zeros_like
from .solver_interface import Kfunc

#: Scalar time or step width.
type Numeric = float | Array


class Euler(Kfunc):
    """First-order forward Euler step for the given ODE."""
    def K(self, t: Numeric, h: Numeric,
          x0: Array, x1: Array, alp: Array) -> Array:
        """Return the vector field evaluated at ``(t, x0, alp)``."""
        return self.aode.vector_field(t, x0, alp)
