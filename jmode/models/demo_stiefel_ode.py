from typing import Type

from jax import jit, Array
import jax.numpy as jnp

from ..manifolds.stiefel import Stiefel

from ..core.parametrized_ode import ParametrizedODE

type Numeric = float | Array


class ParametrizedStiefelODEDemo(ParametrizedODE):
    """Evolve an ordered Stiefel frame under a projected linear field.

    The drift acts on the flattened frame. The final parameter block
    displaces the initial frame before its polar retraction.
    """
    def __init__(self, man: Stiefel,
                 ambient_integrator_class: Type,
                 static_pars: list) -> None:
        n, p = man.shape
        super().__init__(man, ambient_integrator_class, static_pars)
        self.x_0_base = jnp.zeros((n, p)).at[:p, :].set(jnp.eye(p))

    def name(self) -> str:
        return "ParametrizedStiefelODEDemo"

    @jit(static_argnums=(0,))
    def _split_alpha(self, alp: Array) -> tuple[Array, Array, Array]:
        n, p = self.man.shape
        # diagonal
        a_drift_0 = alp[:2*n*p-1]
        a_drift_1 = alp[2*n*p-1:4*n*p-2]
        a_x = alp[4*n*p-2:].reshape(n, p)
        return a_drift_0, a_drift_1, a_x

    @jit(static_argnums=(0,))
    def x_0(self, alp: Array) -> Array:
        """Retract the displaced initial frame."""
        _, _, a_x = self._split_alpha(alp)
        return self.man.approx_nearest(self.x_0_base + a_x)

    @jit(static_argnums=(0,))
    def _apply_alpha(self, t: Numeric, x: Array,
                     a_drift_0: Array, a_drift_1: Array) -> Array:
        n, p = self.man.shape
        ret = (a_drift_0 + t*a_drift_1)[:n*p].reshape(n, p)*x
        return ret + jnp.zeros(n*p).at[:-1].set(
            (a_drift_0 + t*a_drift_1)[n*p:]*x.reshape(-1)[1:]).reshape(n, p)

    @jit(static_argnums=(0,))
    def _apply_alpha_T_dx(self, t: Numeric, pp: Array,
                          a_drift_0: Array, a_drift_1: Array) -> Array:
        n, p = self.man.shape
        return (a_drift_0 + t*a_drift_1)[:n*p].reshape(n, p)*pp \
            + jnp.zeros(n*p).at[1:].set(
                pp.reshape(-1)[:-1]*(
                    (a_drift_0 + t*a_drift_1)[n*p:])).reshape(n, p)

    @jit(static_argnums=(0,))
    def _apply_alpha_T_da(self, t: Numeric, x: Array, pp: Array) -> Array:
        n, p = self.man.shape
        ret0 = jnp.concatenate([
            (x*pp).reshape(-1),
            pp.reshape(-1)[:-1]*x.reshape(-1)[1:]])

        ret1 = jnp.concatenate([
            t*(x*pp).reshape(-1),
            t*pp.reshape(-1)[:-1]*x.reshape(-1)[1:]])
        return jnp.concatenate([ret0, ret1, jnp.zeros(n*p)])

    @jit(static_argnums=(0,))
    def vector_field(self, t: Numeric, x: Array, alp: Array) -> Array:
        """Apply the linear drift and project onto the frame tangent space."""
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        return self.man.aff_proj(x, self._apply_alpha(t, x, a_drift_0, a_drift_1))

    @jit(static_argnums=(0,))
    def da_x_0(self, alp: Array, dalp: Array) -> tuple[Array, Array]:
        _, _, a_x = self._split_alpha(alp)
        _, _, da_x = self._split_alpha(dalp)
        return self.man.d_approx_nearest(self.x_0_base + a_x, da_x)

    @jit(static_argnums=(0,))
    def da_x_0_T(self, alp: Array, b: Array) -> Array:
        n, p = self.man.shape
        _, _, a_x = self._split_alpha(alp)
        pullback = self.man.d_approx_nearest_T(self.x_0_base + a_x, b)
        return jnp.zeros_like(alp).at[4*n*p-2:].set(pullback.reshape(-1))

    @jit(static_argnums=(0,))
    def dxa_vector_field(self, t: Numeric, x: Array,
                         alp: Array, dx: Array, dalp: Array)\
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
            + self._apply_alpha_T_dx(t, self.man.aff_proj(x, pp), a_drift_0, a_drift_1)
