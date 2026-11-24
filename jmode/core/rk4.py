from jax import jit, Array

from jax.numpy import zeros_like
from .solver_interface import Kfunc

type Numeric = float | Array


class RK4(Kfunc):
    """ defining function for the mid point
    aode is the ode in ambient coordinates
    """
    def K(self, t: Numeric, h: Numeric,
          x0: Array, x1: Array, alp: Array) -> Array:
        f = self.aode.vector_field
        k1 = f(t, x0, alp)
        k2 = f(t + h/2, x0 + h*k1/2, alp)
        k3 = f(t + h/2, x0 + h*k2/2, alp)
        k4 = f(t + h, x0 + h*k3, alp)
        return (k1 + 2*k2 + 2*k3 + k4)/6
