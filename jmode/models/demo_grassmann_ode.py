from typing import Type

from jax import jit, Array
import jax.numpy as jnp

from ..manifolds.grassmann import Grassmann
from ..core.parametrized_ode import ParametrizedODE

type Numeric = float | Array


class ParametrizedGrassmannODEDemo(ParametrizedODE):
    """Evolve a Grassmann representative under a projected linear field.

    A time-dependent bidiagonal operator acts along the rows of the frame.
    Horizontal projection gives the corresponding subspace motion.
    """
    def __init__(self, man: Grassmann,
                 ambient_integrator_class: Type,
                 static_pars: list) -> None:
        n, p = man.shape
        super().__init__(man, ambient_integrator_class, static_pars)
        self.x_0_base = jnp.zeros((n, p)).at[:p, :].set(jnp.eye(p))

    def name(self):
        return "ParametrizedGrassmannODEDemo"

    @jit(static_argnums=(0,))    
    def _split_alpha(self, alp):
        n, p = self.man.shape
        # diagonal
        a_drift_0 = alp[:2*n-1]
        a_drift_1 = alp[2*n-1:4*n-2]
        a_x = alp[4*n-2:].reshape(n, p)
        return a_drift_0, a_drift_1, a_x

    @jit(static_argnums=(0,))    
    def x_0(self, alp):
        """Retract the displaced initial frame."""
        _, _, a_x = self._split_alpha(alp)
        return self.man.approx_nearest(self.x_0_base + a_x)

    @jit(static_argnums=(0,))    
    def _apply_alpha(self, t, x, a_drift_0, a_drift_1):
        n, p = self.man.shape
        ret = (a_drift_0 + t*a_drift_1)[:n][:, None]*x
        return ret + jnp.zeros((n, p)).at[:-1, :].set(
            (a_drift_0 + t*a_drift_1)[n:][:, None]*x[1:, :])

    @jit(static_argnums=(0,))    
    def _apply_alpha_T_dx(self, t, pp, a_drift_0, a_drift_1):
        n, p = self.man.shape
        return (a_drift_0 + t*a_drift_1)[:n][:, None]*pp \
            + jnp.zeros((n, p)).at[1:, :].set(
                pp[:-1, :]*((a_drift_0 + t*a_drift_1)[n:][:, None]))

    @jit(static_argnums=(0,))    
    def _apply_alpha_T_da(self, t, x, pp):
        n, p = self.man.shape
        ret0 = jnp.concatenate([
            jnp.sum(x*pp, axis=1),
            jnp.sum(pp[:-1, :]*x[1:, :], axis=1)])
        ret1 = jnp.concatenate([
            t*jnp.sum(x*pp, axis=1),
            t*jnp.sum(pp[:-1, :]*x[1:, :], axis=1)])
            
        return jnp.concatenate([ret0, ret1, jnp.zeros(n*p)])

    @jit(static_argnums=(0,))    
    def vector_field(self, t, x, alp):
        """Apply the row-wise linear drift and project horizontally."""
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        return self.man.hproj(x, self._apply_alpha(t, x, a_drift_0, a_drift_1))

    @jit(static_argnums=(0,))    
    def da_x_0(self, alp, dalp):
        """Return the initial frame and its JVP along ``dalp``."""
        _, _, a_x = self._split_alpha(alp)
        _, _, da_x = self._split_alpha(dalp)

        ret = self.man.d_approx_nearest(self.x_0_base + a_x, da_x)
        return ret

    @jit(static_argnums=(0,))    
    def da_x_0_T(self, alp, b):
        """Pull an initial-frame cotangent back to the displacement parameters."""
        n, p = self.man.shape
        _, _, a_x = self._split_alpha(alp)

        q = self.x_0_base + a_x
        # ei, ev = jla.eigh(q.T@q)
        # c = ((1/ei)[:, None]*((ev.T@(b.T@q + q.T@b)@ev)*(1/ei)[None, :]))/((1/ei**.5)[:, None] + (1/ei**.5)[None, :])
        
        return jnp.zeros_like(alp).at[4*n-2:].set(self.man.d_approx_nearest_T(q, b).reshape(-1))

    @jit(static_argnums=(0,))    
    def dxa_vector_field(self, t, x, alp, dx, dalp):
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        da_drift_0, da_drift_1, da_x = self._split_alpha(dalp)
        # (a_drift_0 + t*a_drift_1)[:, None]*x
        val = self.man.hproj(x, self._apply_alpha(t, x, a_drift_0, a_drift_1))
        dvfx = self.man.d_hproj(x, dx, self._apply_alpha(t, x, a_drift_0, a_drift_1)) \
            + self.man.hproj(x, self._apply_alpha(t, dx, a_drift_0, a_drift_1))

        dvfa = self.man.hproj(x, self._apply_alpha(t, x, da_drift_0, da_drift_1))
        return val, dvfx, dvfa

    @jit(static_argnums=(0,))    
    def da_vector_field_adj(self, t, x, alp, pp):
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        grada = self._apply_alpha_T_da(t, x, self.man.hproj_T(x, pp))

        return grada
