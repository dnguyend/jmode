from typing import Type


from jax import jit, Array
import jax.numpy as jnp
import jax.numpy.linalg as jla

from ..core.unconstrained_parametrized_ode import UnconstrainedParametrizedODE
from ..manifolds.full_matrix import FullMatrix


class ParametrizedFullMatrixODEDemo(UnconstrainedParametrizedODE):
    """
    simplest form:
    a base density A x
    """
    def __init__(self, man: FullMatrix, ambient_integrator_class: Type, static_pars: list) -> None:
        n, p = man.shape
        super().__init__(man, ambient_integrator_class, static_pars)
        self.x_0_base = jnp.zeros((n, p)).at[:p, :].set(jnp.eye(p))

    def name(self):
        return "ParametrizedFullMatrixODEDemo"

    def _split_alpha(self, alp):
        n, p = self.man.shape
        # diagonal
        a_drift_0 = alp[:2*n*p-1]
        a_drift_1 = alp[2*n*p-1:4*n*p-2]
        a_x = alp[4*n*p-2:].reshape(n, p)
        return a_drift_0, a_drift_1, a_x

    def x_0(self, alp):
        """ initial point
        """
        _, _, a_x = self._split_alpha(alp)
        return self.x_0_base + a_x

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
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        return self._apply_alpha(t, x, a_drift_0, a_drift_1)

    def da_x_0(self, alp, dalp):
        _, _, a_x = self._split_alpha(alp)
        _, _, da_x = self._split_alpha(dalp)

        return self.x_0_base + a_x, da_x

    def da_x_0_T(self, alp, b):
        n, p = self.man.shape
        _, _, a_x = self._split_alpha(alp)

        return jnp.zeros_like(alp).at[4*n*p-2:].set(b.reshape(-1))

    def dxa_vector_field(self, t, x, alp, dx, dalp):
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        da_drift_0, da_drift_1, da_x = self._split_alpha(dalp)
        # (a_drift_0 + t*a_drift_1)[:, None]*x
        val = self._apply_alpha(t, x, a_drift_0, a_drift_1)
        dvfx = self._apply_alpha(t, dx, a_drift_0, a_drift_1)

        dvfa = self._apply_alpha(t, x, da_drift_0, da_drift_1)
        return val, dvfx, dvfa

    def da_vector_field_adjoint(self, t, x, alp, pp):
        # a_drift_0, a_drift_1, a_x = self._split_alpha(alp)

        return self._apply_alpha_T_da(t, x, pp)

    def partial_x_vector_field_adjoint(self, t, x, alp, pp):
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        return self._apply_alpha_T_dx(t, pp, a_drift_0, a_drift_1)
