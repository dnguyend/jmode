"""Implicit midpoint integrator at the legacy Flax import path."""

from typing import Any
from jax import jit, tree, Array
from jax.numpy import zeros_like
from flax import nnx
from ..utils.flax_utils import flax_zeros_like
from .solver_interface import Kfunc

#: Scalar time or step width.
type Numeric = float | Array


class ImplicitMidPoint(Kfunc):
    """Implicit midpoint step, equivalent to :class:`jmode.core.mid_point.ImplicitMidPoint`."""
        
    def K(self, t: Numeric, h: Numeric,
          x0: Array, x1: Array, alp: Array) -> Array:
        """Evaluate the field at time ``t + h/2`` and state ``(x0 + x1)/2``."""
        aode = self.aode
        return aode.vector_field(t + h / 2, 0.5 * (x0+x1), alp)
