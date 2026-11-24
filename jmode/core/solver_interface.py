from jax import jvp, vjp, Array, jit
from .parametrized_ode import ParametrizedODE

type Numeric = float | Array


class Kfunc():
    """ function defining the forward step in ambient space for an ambient ode
    """
    def __init__(self, aode: ParametrizedODE) -> None:
        self.aode = aode

    def K(self, t: Numeric, h: Numeric,
          x0: Array, x1: Array, alp: Array) -> Array:
        raise NotImplementedError

    @jit(static_argnums=(0,))    
    def Kx0(self, t: Numeric, h: Numeric,
            x0: Array, x1: Array, alp: Array, dx0: Array) -> Array:
        return jvp(lambda x0: self.K(t, h, x0, x1, alp), (x0,), (dx0,))[1]

    @jit(static_argnums=(0,))
    def Kx1(self, t: Numeric, h: Numeric,
            x0: Array, x1: Array, alp: Array, dx1: Array) -> Array:
        return jvp(lambda x1: self.K(t, h, x0, x1, alp), (x1,),  (dx1,))[1]

    @jit(static_argnums=(0,))
    def Kalp(self, t: Numeric, h: Numeric,
             x0: Array, x1: Array, alp: Array, dalp: Array) -> Array:
        return jvp(lambda alp: self.K(t, h, x0, x1, alp), (alp,), (dalp,))[1]

    @jit(static_argnums=(0,))
    def Kx0_adj(self, t: Numeric, h: Numeric,
                x0: Array, x1: Array, alp: Array, pp: Array) -> Array:
        return vjp(lambda x0: self.K(t, h, x0, x1, alp), x0)[1](pp)[0]

    @jit(static_argnums=(0,))
    def Kx1_adj(self, t: Numeric, h: Numeric,
                x0: Array, x1: Array, alp: Array, pp: Array) -> Array:
        return vjp(lambda x1: self.K(t, h, x0, x1, alp), x1)[1](pp)[0]

    @jit(static_argnums=(0,))
    def Kalp_adj(self, t: Numeric, h: Numeric,
                 x0: Array, x1: Array, alp: Array, pp: Array) -> Array:
        return vjp(lambda alp: self.K(t, h, x0, x1, alp), alp)[1](pp)[0]
