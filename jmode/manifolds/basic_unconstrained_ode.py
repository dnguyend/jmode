from functools import partial


import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla

from malliavin.utils.utils import (grand)

from malliavin.manifolds.parametrized_ode import (
    ParametrizedODE)


class FullMatrix():
    def __init__(self, n, p):
        """ a batch metric        
        """
        # dfunc, cfunc, d_dfunc, d_cfunc, x_dfunc, x_cfunc, pm = params
        self.shape = (n, p)
        self.dim = n*p

    @partial(jax.jit, static_argnums=(0,))
    def name(self):
        return f"FullMatrix({self.shape})"

    @partial(jax.jit, static_argnums=(0,))
    def aff_proj(self, x, omg):
        """ affine projection
        """
        return omg

    @partial(jax.jit, static_argnums=(0,))
    def aff_proj_T(self, x, omg):
        """ adjoint of aff_proj
        """
        return omg

    @partial(jax.jit, static_argnums=(0,))
    def d_aff_proj(self, x, dx, omg):
        """ derivative of aff_proj
        """
        return jnp.zeros_like(omg)

    @partial(jax.jit, static_argnums=(0,))    
    def d_aff_proj_T(self, x, dx, omg):
        """ transpose of aff_proj
        """
        return jnp.zeros_like(omg)

    def x_aff_proj(self, x, omg, pp):
        return jnp.zeros_like(omg)
    
    def rand_point(self, key):
        return grand(key, (self.shape[0], self.shape[1]))

    def rand_vec(self, key, x):
        return grand(key, (self.shape[0], self.shape[1]))
    
    @partial(jax.jit, static_argnums=(0,))
    def approx_nearest(self, q):
        """ find point on the manifold that
        is nearest to q, same order as the nearest point
        """
        return q

    def cotangent_approx_nearest(self, x, p, dq, dp):
        return x+dq, p+dp

    @partial(jax.jit, static_argnums=(0,))
    def d_approx_nearest(self, q, dq):
        """ find point on the manifold that
        is nearest to q, same order as the nearest point
        """
        return q, dq

    @partial(jax.jit, static_argnums=(0,))
    def d_approx_nearest_T(self, q, dq):
        """ find point on the manifold that
        is nearest to q, same order as the nearest point
        """
        return q, dq


class ParametrizedFullMatrixODEBasic(ParametrizedODE):
    """
    simplest form:
    a base density A x
    """
    def __init__(self, man, static_pars):
        n, p = man.shape
        super().__init__(man, static_pars)
        self.btpars = jnp.array([static_pars[0], static_pars[1]])
        self.x_base_0 = jnp.zeros((n, p)).at[:p, :].set(jnp.eye(p))

    def bt(self, t):
        return self.btpars[1]*t + self.btpars[0]

    def name(self):
        return "ParametrizedFullMatrixSDEBasic"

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
        return self.man.approx_nearest(self.x_base_0 + a_x)

    def inner(self, t, x, alp, xi, eta):
        """ Inner product
        """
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
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        return self.man.aff_proj(x, self._apply_alpha(t, x, a_drift_0, a_drift_1))

    def da_x_0(self, alp, dalp):
        _, _, a_x = self._split_alpha(alp)
        _, _, da_x = self._split_alpha(dalp)

        return self.x_base_0 + a_x, da_x

    def da_x_0_T(self, alp, b):
        n, p = self.man.shape
        _, _, a_x = self._split_alpha(alp)

        return jnp.zeros_like(alp).at[4*n*p-2:].set(b.reshape(-1))

    def dxa_vector_field(self, t, x, alp, dx, dalp):
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        da_drift_0, da_drift_1, da_x = self._split_alpha(dalp)
        # (a_drift_0 + t*a_drift_1)[:, None]*x
        val = self.man.aff_proj(x, self._apply_alpha(t, x, a_drift_0, a_drift_1))
        dvfx = self.man.d_aff_proj(x, dx, self._apply_alpha(t, x, a_drift_0, a_drift_1)) \
            + self.man.aff_proj(x, self._apply_alpha(t, dx, a_drift_0, a_drift_1))

        dvfa = self.man.aff_proj(x, self._apply_alpha(t, x, da_drift_0, da_drift_1))
        return val, dvfx, dvfa

    def dxa_vector_field_adjoint(self, t, x, alp, pp):
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        val = self.man.aff_proj(x, self._apply_alpha(t, x, a_drift_0, a_drift_1))
        gradx = self.man.x_aff_proj(x, pp, self._apply_alpha(t, x, a_drift_0, a_drift_1)) \
            + self._apply_alpha_T_dx(t, self.man.aff_proj(x, pp), a_drift_0, a_drift_1)

        grada = self._apply_alpha_T_da(t, x, self.man.aff_proj_T(x, pp))

        return val, self.man.aff_proj_T(x, gradx), grada

    @partial(jax.jit, static_argnums=(0,))    
    def initialize_mu(self):
        p = self.man.shape[1]
        return jnp.zeros((p, p))

    # @partial(jax.jit, static_argnums=(0,))
    def symmetric_step(self, y0, y, mu, t, alp, h, n_inner):
        for _ in jnp.arange(n_inner):
            diff = y0 + 0.5*h*(self.vector_field(t+h/2, y0, alp)
                               + self.vector_field(t+h/2, y, alp)) \
                               - y

            y += diff
        return y, mu

    
