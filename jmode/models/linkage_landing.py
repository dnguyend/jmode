

import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla

from jmode.utils.utils import (grand, sym, sym2)

from jmode.models.parametrized_ode import ParametrizedODE
from jmode.manifolds.linkage import TangentCircularLinkage


class CircularLinkageLanding(ParametrizedODE):
    """
    Base setup for several problems
    Include: initial velocity, constant force field
    Apply an initial pulse to change velocity and
    apply an affine force so at time T it lands at position with zero velocity
    Constant force so we are there with zero velocity
    so there are 2 alpha: velocity and force
    a_drift, a_x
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
        """ initial point
        """
        _, _, a_x = self._split_alpha(alp)
        return jnp.vstack(
            [self.x_0_base,
             self.v_0_base + self.man.base.aff_proj(self.x_0_base, a_x)])

    def vector_field(self, t, xv, alp):
        x, v = jnp.vsplit(xv, 2)
        a_drift_0, a_drift_1, _ = self._split_alpha(alp)
        return jnp.vstack(
            [v,
             self.man.base.d_aff_proj(x, v, v)
             + self.man.base.aff_proj(x, 1/self.man.base.mass*(a_drift_1*t + a_drift_0))])

    def da_x_0(self, alp, dalp):
        """ return jax.jvp(self.x_0, (alp,), (dalp,))[1]
        """
        _, _, a_x = self._split_alpha(alp)
        _, _, da_x = self._split_alpha(dalp)
        return jnp.vstack(
            [jnp.zeros_like(self.x_0_base),
             self.man.base.aff_proj(self.x_0_base, da_x)])

    def da_x_0_T(self, alp, b):
        """ return jax.grad(lambda alp: jnp.sum(self.x_0(alp)*b))(alp)
        """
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

    @jax.jit(static_argnums=(0,))
    def initialize_mu(self):
        _, n = self.man.base.shape
        return jnp.zeros((2, n))

