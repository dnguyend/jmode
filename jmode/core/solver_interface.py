"""Base interface for one-step integrators in ambient coordinates."""

from jax import jvp, vjp, Array, jit
from .parametrized_ode import ParametrizedODE

#: Scalar time or step width accepted by the ambient integrator.
type Numeric = float | Array


class Kfunc():
    """Ambient step contribution and its derivative products.

    Construct with the parametrized ODE as ``aode``. Implement :meth:`K`
    to return the increment per unit step length. The remaining methods
    apply its Jacobian or transpose to a direction using JAX.
    """
    def __init__(self, aode: ParametrizedODE) -> None:
        self.aode = aode

    def K(self, t: Numeric, h: Numeric,
          x0: Array, x1: Array, alp: Array) -> Array:
        """Evaluate the ambient step slope at the supplied endpoints.

        The grid step starts at ``(t, x0)`` with width ``h`` and candidate
        endpoint ``x1``. Return an array with the shape of ``x0``. The
        unconstrained step equation is ``x1 = x0 + h * K(...)``.
        """
        raise NotImplementedError

    @jit(static_argnums=(0,))    
    def Kx0(self, t: Numeric, h: Numeric,
            x0: Array, x1: Array, alp: Array, dx0: Array) -> Array:
        """Apply the derivative of ``K`` with respect to ``x0`` to ``dx0``."""
        return jvp(lambda x0: self.K(t, h, x0, x1, alp), (x0,), (dx0,))[1]

    @jit(static_argnums=(0,))
    def Kx1(self, t: Numeric, h: Numeric,
            x0: Array, x1: Array, alp: Array, dx1: Array) -> Array:
        """Apply the derivative of ``K`` with respect to ``x1`` to ``dx1``."""
        return jvp(lambda x1: self.K(t, h, x0, x1, alp), (x1,),  (dx1,))[1]

    @jit(static_argnums=(0,))
    def Kalp(self, t: Numeric, h: Numeric,
             x0: Array, x1: Array, alp: Array, dalp: Array) -> Array:
        """Apply the parameter derivative of ``K`` to ``dalp``."""
        return jvp(lambda alp: self.K(t, h, x0, x1, alp), (alp,), (dalp,))[1]

    @jit(static_argnums=(0,))
    def Kx0_adj(self, t: Numeric, h: Numeric,
                x0: Array, x1: Array, alp: Array, pp: Array) -> Array:
        """Pull back the slope cotangent ``pp`` to ``x0``."""
        return vjp(lambda x0: self.K(t, h, x0, x1, alp), x0)[1](pp)[0]

    @jit(static_argnums=(0,))
    def Kx1_adj(self, t: Numeric, h: Numeric,
                x0: Array, x1: Array, alp: Array, pp: Array) -> Array:
        """Pull back the slope cotangent ``pp`` to ``x1``."""
        return vjp(lambda x1: self.K(t, h, x0, x1, alp), x1)[1](pp)[0]

    @jit(static_argnums=(0,))
    def Kalp_adj(self, t: Numeric, h: Numeric,
                 x0: Array, x1: Array, alp: Array, pp: Array) -> Array:
        """Pull back the slope cotangent ``pp`` to the parameters."""
        return vjp(lambda alp: self.K(t, h, x0, x1, alp), alp)[1](pp)[0]
