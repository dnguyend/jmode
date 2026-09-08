from typing import Any
from jax import jit, tree, Array
from jax.numpy import zeros_like
from flax import nnx
from ..utils.flax_utils import flax_zeros_like
from .solver_interface import Kfunc

type Numeric = float | Array


class MidPoint(Kfunc):
    """ defining function for the mid point
    aode is the ode in ambient coordinates
    """
    @jit(static_argnums=(0,))
    def K(self, t: Numeric, h: Numeric, x0: Array, x1: Array, alp: Any) -> Array:
        aode = self.aode
        return 0.5 * (aode.vector_field(t + h / 2, x0, alp)
                      + aode.vector_field(t + h / 2, x1, alp))

    @jit(static_argnums=(0,))
    def Kx0(self, t: Numeric, h: Numeric, x0: Array, x1: Array,
            alp: Any, dx0: Array) -> Array:
        aode = self.aode
        return 0.5 * aode.dxa_vector_field(t + h / 2, x0, alp, dx0,
                                           flax_zeros_like(alp))[1]

    @jit(static_argnums=(0,))
    def Kx1(self, t: Numeric, h: Numeric, x0: Array, x1: Array,
            alp: Any, dx1: Array) -> Array:
        aode = self.aode
        return 0.5 * aode.dxa_vector_field(t + h / 2, x1, alp, dx1,
                                           flax_zeros_like(alp))[1]

    @jit(static_argnums=(0,))
    def Kalp(self, t: Numeric, h: Numeric, x0: Array, x1: Array,
             alp: Any, dalp: Any) -> Array:
        aode = self.aode
        return 0.5 * (
            aode.dxa_vector_field(t + h / 2, x0, alp, zeros_like(x0), dalp)[1]
            + aode.dxa_vector_field(t + h / 2, x1, alp, zeros_like(x1), dalp)[1])

    @jit(static_argnums=(0,))
    def Kx0_adj(self, t: Numeric, h: Numeric, x0: Array, x1: Array,
                alp: Any, pp: Array) -> Array:
        return self.aode.partial_x_vector_field_adj(t + h / 2, x0, alp, 0.5*pp)

    @jit(static_argnums=(0,))
    def Kx1_adjoint(self, t: Numeric, h: Numeric, x0: Array, x1: Array,
                    alp: Any, pp: Array) -> Array:
        return self.aode.partial_x_vector_field_adj(t + h / 2, x1, alp, 0.5*pp)

    @jit(static_argnums=(0,))
    def Kalp_adj(self, t: Numeric, h: Numeric, x0: Array, x1: Array,
                 alp: Any, pp: Array) -> Array:
        aode = self.aode
        ret = aode.da_vector_field_adj(t+h/2, x0, alp, 0.5*pp)
        state1 = nnx.state(aode.da_vector_field_adj(t+h/2, x1, alp, 0.5*pp))
        nnx.update(ret, tree.map(lambda p, g: p+g, nnx.state(ret), state1))
        return ret
