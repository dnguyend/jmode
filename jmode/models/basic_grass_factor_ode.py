from typing import Type


from jax import jit, Array
import jax.numpy as jnp
import jax.numpy.linalg as jla

from ..manifolds.grass_factor import GrassFactor
from jmode.models.parametrized_ode import ParametrizedODE

type Numeric = float | Array


class ParametrizedGrassFactorODEBasicTest(ParametrizedODE):
    """
    simplest form:
    brownian + a base density A x
    """
    def __init__(self, man: GrassFactor,
                 ambient_integrator_class: Type,
                 static_pars: list) -> None:
        n, p = man.shape
        super().__init__(man, ambient_integrator_class, static_pars)
        self.x_0_base = jnp.zeros((n, p)).at[:p, :].set(jnp.eye(p))

    def name(self) -> str:
        return "ParametrizedGrassmannODEBasicTest"

    @jit(static_argnums=(0,))
    def _split_alpha(self, alp: Array) -> tuple[Array, Array, Array]:
        n1, p = self.man.shape
        # diagonal
        a_drift_0 = alp[:2*n1-1]
        a_drift_1 = alp[2*n1-1:4*n1-2]
        a_x = alp[4*n1-2:].reshape(n1, p)
        return a_drift_0, a_drift_1, a_x

    @jit(static_argnums=(0,))
    def x_0(self, alp: Array) -> Array:
        """ initial point
        """
        _, _, a_x = self._split_alpha(alp)
        return self.man.approx_nearest(self.x_0_base + a_x)

    @jit(static_argnums=(0,))
    def _apply_alpha(self, t: Numeric, x: Array,
                     a_drift_0: Array, a_drift_1: Array) -> Array:
        n1, p = self.man.shape
        ret = (a_drift_0 + t*a_drift_1)[:n1][:, None]*x
        return ret + jnp.zeros((n1, p)).at[:-1, :].set(
            (a_drift_0 + t*a_drift_1)[n1:][:, None]*x[1:, :])

    @jit(static_argnums=(0,))
    def _apply_alpha_T_dx(self, t: Numeric, pp: Array,
                          a_drift_0: Array, a_drift_1: Array) -> Array:
        n1, p = self.man.shape
        return (a_drift_0 + t*a_drift_1)[:n1][:, None]*pp \
            + jnp.zeros((n1, p)).at[1:, :].set(
                pp[:-1, :]*((a_drift_0 + t*a_drift_1)[n1:][:, None]))

    @jit(static_argnums=(0,))
    def _apply_alpha_T_da(self, t: Numeric, x: Array, pp: Array) -> Array:
        n1, p = self.man.shape
        ret0 = jnp.concatenate([
            jnp.sum(x*pp, axis=1),
            jnp.sum(pp[:-1, :]*x[1:, :], axis=1)])
        ret1 = jnp.concatenate([
            t*jnp.sum(x*pp, axis=1),
            t*jnp.sum(pp[:-1, :]*x[1:, :], axis=1)])

        return jnp.concatenate([ret0, ret1, jnp.zeros(n1*p)])

    @jit(static_argnums=(0,))
    def vector_field(self, t: Numeric, x: Array, alp: Array) -> Array:
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        return self.man.aff_proj(x, self._apply_alpha(t, x, a_drift_0, a_drift_1))

    @jit(static_argnums=(0,))
    def da_x_0(self, alp: Array, dalp: Array) -> Array:
        _, _, a_x = self._split_alpha(alp)
        _, _, da_x = self._split_alpha(dalp)

        ret = self.man.d_approx_nearest(self.x_0_base + a_x, da_x)
        return ret

    @jit(static_argnums=(0,))
    def da_x_0_T(self, alp: Array, b: Array) -> Array:
        """gradient of alp mapsto jnp.sum(self.x_0(alp)*b)
        """
        n1, p = self.man.shape
        _, _, a_x = self._split_alpha(alp)

        q = self.x_0_base + a_x
        ei, ev = jla.eigh(q[:-1, :].T@q[:-1, :])
        c = ((1/ei)[:, None]*((ev.T@(b[:-1, :].T@q[:-1, :] + q[:-1, :].T@b[:-1, :])@ev)*(1/ei)[None, :]))/((1/ei**.5)[:, None] + (1/ei**.5)[None, :])
        bret = b.at[:-1, :].set(((b[:-1, :]@ev)*(ei**(-.5))[None, :])@ev.T - ((q[:-1, :]@ev)@c)@ev.T)
        return jnp.zeros_like(alp).at[4*n1-2:].set(bret.reshape(-1))

    @jit(static_argnums=(0,))
    def dxa_vector_field(self, t: Numeric, x: Array, alp: Array,
                         dx: Array, dalp: Array) \
            -> tuple[Array, Array, Array]:
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        da_drift_0, da_drift_1, da_x = self._split_alpha(dalp)
        # (a_drift_0 + t*a_drift_1)[:, None]*x
        val = self.man.aff_proj(x, self._apply_alpha(t, x, a_drift_0, a_drift_1))
        dvfx = self.man.d_aff_proj(x, dx, self._apply_alpha(t, x, a_drift_0, a_drift_1)) \
            + self.man.aff_proj(x, self._apply_alpha(t, dx, a_drift_0, a_drift_1))

        dvfa = self.man.aff_proj(x, self._apply_alpha(t, x, da_drift_0, da_drift_1))
        return val, dvfx, dvfa

    @jit(static_argnums=(0,))
    def da_vector_field_adj(self, t: Numeric, x: Array,
                            alp: Array, pp: Array) -> Array:
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        return self._apply_alpha_T_da(t, x, self.man.aff_proj_T(x, pp))

    @jit(static_argnums=(0,))
    def partial_x_vector_field_adj(
            self, t: Numeric, x: Array, alp: Array, pp: Array) -> Array:
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        return self.man.x_aff_proj(x, pp, self._apply_alpha(t, x, a_drift_0, a_drift_1)) \
            + self._apply_alpha_T_dx(t, self.man.aff_proj_T(x, pp), a_drift_0, a_drift_1)
