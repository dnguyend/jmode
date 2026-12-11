

import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla

from jmode.utils.utils import (grand, sym, sym2)

from jmode.core.parametrized_ode import ParametrizedODE
from jmode.manifolds.linkage import TangentCircularLinkage


class CircularLinkageLanding(ParametrizedODE):
    """Control the position and velocity of a closed linkage.

    Use a :class:`~jmode.manifolds.linkage.TangentCircularLinkage` with
    three parameter blocks for the constant force, its linear-in-time
    coefficient, and the initial velocity adjustment.
    """
    def __init__(self, man, ambient_integrator, static_pars):
        n, _ = man.shape
        super().__init__(man, ambient_integrator, static_pars)
        self.x_0_base = man.base.approx_nearest(static_pars[0])
        self.v_0_base = man.base.aff_proj(self.x_0_base, static_pars[1])
        self.drift_base = static_pars[2]

    def name(self):
        return "CircularLinkageLanding"

    def _split_alpha(self, alp):
        d = self.man.base.shape[0]  # default is 3
        a_drift_0, a_drift_1, a_x = alp[:d, :], alp[d:2*d, :], alp[2*d:, :]
        return a_drift_0, a_drift_1, a_x

    def x_0(self, alp):
        """Return the fixed initial position and adjusted tangent velocity."""
        _, _, a_x = self._split_alpha(alp)
        return jnp.vstack(
            [self.x_0_base,
             self.v_0_base + self.man.base.aff_proj(self.x_0_base, a_x)])

    def vector_field(self, t, xv, alp):
        """Return the velocity and constrained acceleration stacked by rows."""
        x, v = jnp.vsplit(xv, 2)
        a_drift_0, a_drift_1, _ = self._split_alpha(alp)
        return jnp.vstack(
            [v,
             self.man.base.d_aff_proj(x, v, v)
             + self.man.base.aff_proj(x, 1/self.man.base.mass*(a_drift_1*t + a_drift_0))])

    def da_x_0_T(self, alp, b):
        """Pull back the initial-state cotangent to the velocity-adjustment block."""
        d, n = self.man.base.shape
        return jnp.vstack([jnp.zeros((2*d, n)),
                           self.man.base.aff_proj_T(
                               self.x_0_base, b[d:, :])])

    def dxa_vector_field(self, t, xv, alp, dxv, dalp):
        # return *jvp(lambda x: self.vector_field(t, x, alp), (x,), (dx,)), \
        #    jvp(lambda alp: self.vector_field(t, x, alp), (alp,), (dalp,))[1]
        x, v = jnp.vsplit(xv, 2)
        dx, dv = jnp.vsplit(dxv, 2)
        a_drift_0, a_drift_1, _ = self._split_alpha(alp)
        da_drift_0, da_drift_1, _ = self._split_alpha(dalp)

        val = jnp.vstack(
            [v,
             self.man.base.d_aff_proj(x, v, v)
             + self.man.base.aff_proj(x, 1/self.man.base.mass*(a_drift_1*t + a_drift_0))])
                
        dvfx = jnp.vstack([dv, jax.jvp(lambda x: self.man.base.d_aff_proj(x, v, v), (x,), (dx,))[1]
                           + self.man.base.d_aff_proj(x, dv, v)
                           + self.man.base.d_aff_proj(x, v, dv)
                           + self.man.base.d_aff_proj(
                               x, dx,
                               1/self.man.base.mass*(a_drift_1*t + a_drift_0))
                           ])
        
        dvfa = jnp.vstack([jnp.zeros_like(v),
                           self.man.base.aff_proj(x, 1/self.man.base.mass*(da_drift_1*t + da_drift_0))])
        
        return val, dvfx, dvfa

    def da_vector_field_adjoint(self, t, xv, alp, pp):
        """
        return jax.grad(lambda alp: self.man.inner_ambient(
            self.vector_field(t, x, alp), pp))(alp)
        """
        x, v = jnp.vsplit(xv, 2)
        d = x.shape[0]
        return jnp.vstack(
            [1/self.man.base.mass*self.man.base.aff_proj_T(x, pp[d:, :]),
             t*1/self.man.base.mass*self.man.base.aff_proj_T(x, pp[d:, :]),
             jnp.zeros_like(v)])

    @jax.jit(static_argnums=(0,))
    def partial_x_vector_field_adjoint(self, t, xv, alp, pp):
        """
        return jax.grad(lambda x: self.man.inner_ambient(
            self.vector_field(t, x, alp), pp))(x)
        """
        x, v = jnp.vsplit(xv, 2)
        a_drift_0, a_drift_1, _ = self._split_alpha(alp)
        base = self.man.base
        d = base.shape[0]
        ia = base.inner_ambient
        retx = jax.grad(lambda x: ia(base.d_aff_proj(x, v, v), pp[d:, :]))(x) \
            + base.x_aff_proj(x, pp[d:, :], 1/self.man.base.mass*(a_drift_1*t + a_drift_0))
        retv = pp[:d, :] \
            + jax.grad(lambda v: ia(base.d_aff_proj(x, v, v), pp[d:, :]))(v)
        return jnp.vstack([retx, retv])

