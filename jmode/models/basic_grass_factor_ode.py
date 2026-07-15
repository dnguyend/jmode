from functools import partial


import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla

from jmode.models.parametrized_ode import ParametrizedODE


class ParametrizedGrassFactorODEBasicTest(ParametrizedODE):
    """
    simplest form:
    brownian + a base density A x
    """
    def __init__(self, man, ambient_integrator_class, static_pars):
        n, p = man.shape
        super().__init__(man, ambient_integrator_class, static_pars)
        self.btpars = jnp.array([static_pars[0], static_pars[1]])
        self.x_0_base = jnp.zeros((n, p)).at[:p, :].set(jnp.eye(p))

    def bt(self, t):
        return self.btpars[1]*t + self.btpars[0]

    def name(self):
        return "ParametrizedGrassmannODEBasicTest"

    def _split_alpha(self, alp):
        n1, p = self.man.shape
        # diagonal
        a_drift_0 = alp[:2*n1-1]
        a_drift_1 = alp[2*n1-1:4*n1-2]
        a_x = alp[4*n1-2:].reshape(n1, p)
        return a_drift_0, a_drift_1, a_x

    def x_0(self, alp):
        """ initial point
        """
        _, _, a_x = self._split_alpha(alp)
        return self.man.approx_nearest(self.x_0_base + a_x)

    def inner(self, t, x, alp, xi, eta):
        """ Inner product
        """
        # return 1/self.bt(t)*jnp.sum(xi*eta, axis=(0, 1))
        raise NotImplementedError

    def _apply_alpha(self, t, x, a_drift_0, a_drift_1):
        n1, p = self.man.shape
        ret = (a_drift_0 + t*a_drift_1)[:n1][:, None]*x
        return ret + jnp.zeros((n1, p)).at[:-1, :].set(
            (a_drift_0 + t*a_drift_1)[n1:][:, None]*x[1:, :])

    def _apply_alpha_T_dx(self, t, pp, a_drift_0, a_drift_1):
        n1, p = self.man.shape
        return (a_drift_0 + t*a_drift_1)[:n1][:, None]*pp \
            + jnp.zeros((n1, p)).at[1:, :].set(
                pp[:-1, :]*((a_drift_0 + t*a_drift_1)[n1:][:, None]))

    def _apply_alpha_T_da(self, t, x, pp):
        n1, p = self.man.shape
        ret0 = jnp.concatenate([
            jnp.sum(x*pp, axis=1),
            jnp.sum(pp[:-1, :]*x[1:, :], axis=1)])
        ret1 = jnp.concatenate([
            t*jnp.sum(x*pp, axis=1),
            t*jnp.sum(pp[:-1, :]*x[1:, :], axis=1)])

        return jnp.concatenate([ret0, ret1, jnp.zeros(n1*p)])

    def vector_field(self, t, x, alp):
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        return self.man.aff_proj(x, self._apply_alpha(t, x, a_drift_0, a_drift_1))

    def da_x_0(self, alp, dalp):
        _, _, a_x = self._split_alpha(alp)
        _, _, da_x = self._split_alpha(dalp)

        ret = self.man.d_approx_nearest(self.x_0_base + a_x, da_x)
        return ret

    def da_x_0_T(self, alp, b):
        """gradient of alp mapsto jnp.sum(self.x_0(alp)*b)
        """
        n1, p = self.man.shape
        _, _, a_x = self._split_alpha(alp)

        q = self.x_0_base + a_x
        ei, ev = jla.eigh(q[:-1, :].T@q[:-1, :])
        c = ((1/ei)[:, None]*((ev.T@(b[:-1, :].T@q[:-1, :] + q[:-1, :].T@b[:-1, :])@ev)*(1/ei)[None, :]))/((1/ei**.5)[:, None] + (1/ei**.5)[None, :])
        bret = b.at[:-1, :].set(((b[:-1, :]@ev)*(ei**(-.5))[None, :])@ev.T - ((q[:-1, :]@ev)@c)@ev.T)
        return jnp.zeros_like(alp).at[4*n1-2:].set(bret.reshape(-1))
    
    def dxa_vector_field(self, t, x, alp, dx, dalp):
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        da_drift_0, da_drift_1, da_x = self._split_alpha(dalp)
        # (a_drift_0 + t*a_drift_1)[:, None]*x
        val = self.man.aff_proj(x, self._apply_alpha(t, x, a_drift_0, a_drift_1))
        dvfx = self.man.d_aff_proj(x, dx, self._apply_alpha(t, x, a_drift_0, a_drift_1)) \
            + self.man.aff_proj(x, self._apply_alpha(t, dx, a_drift_0, a_drift_1))

        dvfa = self.man.aff_proj(x, self._apply_alpha(t, x, da_drift_0, da_drift_1))
        return val, dvfx, dvfa

    @jax.jit(static_argnums=(0,))
    def da_vector_field_adjoint(self, t, x, alp, pp):
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        # gradx = self.man.x_aff_proj(x, pp, self._apply_alpha(t, x, a_drift_0, a_drift_1)) \
        #    + self._apply_alpha_T_dx(t, self.man.aff_proj_T(x, pp), a_drift_0, a_drift_1)
        # return self.man.aff_proj_T(x, gradx), grada
        return self._apply_alpha_T_da(t, x, self.man.aff_proj_T(x, pp))

    @partial(jax.jit, static_argnums=(0,))
    def initialize_mu(self):
        p = self.man.shape[1]
        return jnp.zeros((p, p))

    @partial(jax.jit, static_argnums=(0,))
    def da_vector_field_raw_adjoint(self, t, x, alp, pp):
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        return self.man.x_aff_proj(x, pp, self._apply_alpha(t, x, a_drift_0, a_drift_1)) \
            + self._apply_alpha_T_dx(t, self.man.aff_proj_T(x, pp), a_drift_0, a_drift_1)
