from jax import jit, Array

from jax.numpy import zeros_like
from .solver_interface import Kfunc

type Numeric = float | Array


class Euler(Kfunc):
    """ defining function for the mid point
    aode is the ode in ambient coordinates
    """
    def K(self, t: Numeric, h: Numeric,
          x0: Array, x1: Array, alp: Array) -> Array:
        return self.aode.vector_field(t, x0, alp)
