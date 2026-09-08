from jax import jit, Array

from jax.numpy import zeros_like
from .solver_interface import Kfunc

type Numeric = float | Array


class MidPoint(Kfunc):
    """ defining function for the mid point
    aode is the ode in ambient coordinates
    """
        
    def K(self, t: Numeric, h: Numeric,
          x0: Array, x1: Array, alp: Array) -> Array:
        aode = self.aode
        return 0.5 * (aode.vector_field(t + h / 2, x0, alp)
                      + aode.vector_field(t + h / 2, x1, alp))

    @jit(static_argnums=(0,))
    def Kx0(self, t: Numeric, h: Numeric,
            x0: Array, x1: Array, alp: Array, dx0: Array) -> Array:
        aode = self.aode
        return 0.5 * aode.dxa_vector_field(t + h / 2, x0, alp, dx0,
                                           zeros_like(alp))[1]
    
    @jit(static_argnums=(0,))
    def Kx1(self, t: Numeric, h: Numeric,
            x0: Array, x1: Array, alp: Array, dx1: Array) -> Array:
        aode = self.aode
        return 0.5 * aode.dxa_vector_field(t + h / 2, x1, alp, dx1,
                                           zeros_like(alp))[1]

    @jit(static_argnums=(0,))
    def Kalp(self, t: Numeric, h: Numeric,
             x0: Array, x1: Array, alp: Array, dalp: Array) -> Array:
        aode = self.aode
        return 0.5 * (
            aode.dxa_vector_field(t + h / 2, x0, alp, zeros_like(x0), dalp)[1]
            + aode.dxa_vector_field(t + h / 2, x1, alp, zeros_like(x1), dalp)[1])

    @jit(static_argnums=(0,))
    def Kx0_adj(self, t: Numeric, h: Numeric,
                x0: Array, x1: Array, alp: Array, pp: Array) -> Array:
        aode = self.aode
        return 0.5*aode.partial_x_vector_field_adj(t + h / 2, x0, alp, pp)

    @jit(static_argnums=(0,))
    def Kx1_adj(self, t: Numeric, h: Numeric,
                x0: Array, x1: Array, alp: Array, pp: Array) -> Array:
        aode = self.aode
        return 0.5*aode.partial_x_vector_field_adj(t + h / 2, x1, alp, pp)

    @jit(static_argnums=(0,))
    def Kalp_adj(self, t: Numeric, h: Numeric,
                 x0: Array, x1: Array, alp: Array, pp: Array) -> Array:
        aode = self.aode
        return 0.5*(aode.da_vector_field_adj(t+h/2, x0, alp, pp)
                    + aode.da_vector_field_adj(t+h/2, x1, alp, pp))
