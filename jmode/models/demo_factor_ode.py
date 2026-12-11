from typing import Type

from typing import NamedTuple, Callable


import jax
import jax.numpy as jnp
from jax import Array


from ..manifolds.factor import Factor
from ..core.parametrized_ode import ParametrizedODE


class ParametrizedFactorODEDemo(ParametrizedODE):
    """Project a time-dependent linear field onto the factor state constraints.

    The drift acts on the flattened factor state. The final parameter block
    displaces the initial state before retraction.
    """
    def __init__(self, man: Factor,
                 ambient_integrator_class: Type,
                 static_pars):
        n, p = man.shape
        super().__init__(man, ambient_integrator_class, static_pars)
        self.btpars = jnp.array([static_pars[0], static_pars[1]])
        self.x_0_base = jnp.zeros((n, p)).at[:p, :].set(jnp.eye(p))

    def bt(self, t):
        """Return the affine scale from the first two entries of ``static_pars``."""
        return self.btpars[1]*t + self.btpars[0]

    def name(self):
        return "ParametrizedFactorODEDemo"

    def _split_alpha(self, alp):
        n, p = self.man.shape
        # diagonal
        a_drift_0 = alp[:2*n*p-1]
        a_drift_1 = alp[2*n*p-1:4*n*p-2]
        a_x = alp[4*n*p-2:].reshape(n, p)
        return a_drift_0, a_drift_1, a_x

    def x_0(self, alp):
        """Retract the displaced initial factor state."""
        _, _, a_x = self._split_alpha(alp)
        return self.man.approx_nearest(self.x_0_base + a_x)

    def inner(self, t, x, alp, xi, eta):
        """Return the Frobenius pairing of the directions divided by ``bt(t)``."""
        return 1/self.bt(t)*jnp.sum(xi*eta, axis=(0, 1))

    def _apply_alpha(self, t, x, a_drift_0, a_drift_1):
        n, p = self.man.shape
        ret = (a_drift_0 + t*a_drift_1)[:n*p].reshape(n, p)*x
        return ret + jnp.zeros(n*p).at[:-1].set(
            (a_drift_0 + t*a_drift_1)[n*p:]*x.reshape(-1)[1:]).reshape(n, p)

    def _apply_alpha_T_dx(self, t, pp, a_drift_0, a_drift_1):
        n, p = self.man.shape
        return (a_drift_0 + t*a_drift_1)[:n*p].reshape(n, p)*pp \
            + jnp.zeros(n*p).at[1:].set(
                pp.reshape(-1)[:-1]*(
                    (a_drift_0 + t*a_drift_1)[n*p:])).reshape(n, p)

    def _apply_alpha_T_da(self, t, x, pp):
        n, p = self.man.shape
        ret0 = jnp.concatenate([
            (x*pp).reshape(-1),
            pp.reshape(-1)[:-1]*x.reshape(-1)[1:]])
            
        ret1 = jnp.concatenate([
            t*(x*pp).reshape(-1),
            t*pp.reshape(-1)[:-1]*x.reshape(-1)[1:]])
        return jnp.concatenate([ret0, ret1, jnp.zeros(n*p)])

    def vector_field(self, t, x, alp):
        """Evaluate the linear drift and project it onto the state constraints."""
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        return self.man.aff_proj(x, self._apply_alpha(t, x, a_drift_0, a_drift_1))

    def da_x_0(self, alp, dalp):
        _, _, a_x = self._split_alpha(alp)
        _, _, da_x = self._split_alpha(dalp)

        ret = self.man.d_approx_nearest(self.x_0_base + a_x, da_x)
        return ret

    def da_x_0_T(self, alp, b):
        n, p = self.man.shape
        _, _, a_x = self._split_alpha(alp)
        gradient = self.man.d_approx_nearest_T(self.x_0_base + a_x, b)
        return jnp.zeros_like(alp).at[4*n*p-2:].set(gradient.reshape(-1))
    
    def dxa_vector_field(self, t, x, alp, dx, dalp):
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        da_drift_0, da_drift_1, da_x = self._split_alpha(dalp)
        # (a_drift_0 + t*a_drift_1)[:, None]*x
        val = self.man.aff_proj(x, self._apply_alpha(t, x, a_drift_0, a_drift_1))
        dvfx = self.man.d_aff_proj(x, dx, self._apply_alpha(t, x, a_drift_0, a_drift_1)) \
            + self.man.aff_proj(x, self._apply_alpha(t, dx, a_drift_0, a_drift_1))

        dvfa = self.man.aff_proj(x, self._apply_alpha(t, x, da_drift_0, da_drift_1))
        return val, dvfx, dvfa

    def dxa_vector_field_adj(self, t, x, alp, pp):
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        val = self.man.aff_proj(x, self._apply_alpha(t, x, a_drift_0, a_drift_1))
        gradx = self.man.x_aff_proj(x, pp, self._apply_alpha(t, x, a_drift_0, a_drift_1)) \
            + self._apply_alpha_T_dx(t, self.man.aff_proj(x, pp), a_drift_0, a_drift_1)

        grada = self._apply_alpha_T_da(t, x, self.man.aff_proj_T(x, pp))

        return val, self.man.aff_proj_T(x, gradx), grada

