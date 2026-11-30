from typing import Any
from jax import jit, tree, Array
from jax.numpy import zeros_like
from flax import nnx
from ..utils.flax_utils import flax_zeros_like
from .solver_interface import Kfunc

type Numeric = float | Array


class ImplicitMidPoint(Kfunc):
    """ defining function for the mid point
    aode is the ode in ambient coordinates
    """
        
    def K(self, t: Numeric, h: Numeric,
          x0: Array, x1: Array, alp: Array) -> Array:
        aode = self.aode
        return aode.vector_field(t + h / 2, 0.5 * (x0+x1), alp)
