

import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla

from jmode.utils.utils import (grand, sym, sym2)

from jmode.models.parametrized_ode import ParametrizedODE
from jmode.manifolds.diag_hypersurface import TangentDiagHypersurface


class HypersurfaceJacobiField(ParametrizedODE):
    """
    Base setup for several problems
    Include: initial velocity
    Force constant force.
    """
    def __init__(self, man, ambient_integrator, static_pars):
        n, _ = man.shape
        super().__init__(man, ambient_integrator, static_pars)
        self.x_0_base = man.base.approx_nearest(static_pars[0])

    def name(self):
        return "HypersurfaceJacobiField"

    def _split_alpha(self, alp):
        n, _ = self.man.shape
        a_drift, a_x = alp[:n], alp[n:]
        return a_drift, a_x

    def x_0(self, alp):
        """ initial point
        """
        _, a_x = self._split_alpha(alp)
        return jnp.column_stack(
            [self.x_0_base,
             self.man.base.aff_proj(self.x_0_base, a_x)])

    def vector_field(self, t, xv, alp):
        x, v = xv[:, 0], xv[:, 1]
        a_drift, _ = self._split_alpha(alp)
        return jnp.column_stack([v, self.man.base.d_aff_proj(x, v, v)
                                 + self.man.base.aff_proj(x, a_drift)])

    def da_x_0(self, alp, dalp):
        """ return jax.jvp(self.x_0, (alp,), (dalp,))[1]
        """
        _, a_x = self._split_alpha(alp)
        _, da_x = self._split_alpha(dalp)
        return jnp.column_stack(
            [jnp.zeros_like(self.x_0_base),
             self.man.base.aff_proj(self.x_0_base, da_x)])

    def da_x_0_T(self, alp, b):
        """ return jax.grad(lambda alp: jnp.sum(self.x_0(alp)*b))(alp)
        """
        n = self.man.shape[0]
        return jnp.concatenate([jnp.zeros(n), self.man.base.aff_proj_T(
            self.x_0_base, b[:, 1])])

    def dxa_vector_field(self, t, xv, alp, dxv, dalp):
        # return *jvp(lambda x: self.vector_field(t, x, alp), (x,), (dx,)), \
        #    jvp(lambda alp: self.vector_field(t, x, alp), (alp,), (dalp,))[1]
        x, v = xv[:, 0], xv[:, 1]
        dx, dv = dxv[:, 0], dxv[:, 1]        
        a_drift, _ = self._split_alpha(alp)
        da_drift, da_x = self._split_alpha(dalp)
        
        val = jnp.column_stack([v, self.man.base.d_aff_proj(x, v, v)
                                + self.man.base.aff_proj(x, a_drift)])
        
        dvfx = jnp.column_stack([dv, self.man.base.h_aff_proj(x, dx, v, v)
                                 + self.man.base.d_aff_proj(x, dv, v)
                                 + self.man.base.d_aff_proj(x, v, dv)
                                 + self.man.base.d_aff_proj(x, dx, a_drift)
                                 ])
        
        dvfa = jnp.column_stack([jnp.zeros_like(v),
                                 self.man.base.aff_proj(x, da_drift)])
        
        return val, dvfx, dvfa

    def da_vector_field_adjoint(self, t, xv, alp, a):
        """
        return jax.grad(lambda alp: self.man.inner_ambient(
            self.vector_field(t, x, alp), a))(alp)
        """
        x, v = xv[:, 0], xv[:, 1]
        # a_drift, _ = self._split_alpha(alp)
        return jnp.concatenate([self.man.base.aff_proj_T(x, a[:, 1]),
                                jnp.zeros_like(v)])
                                

        

    @jax.jit(static_argnums=(0,))
    def partial_x_vector_field_adjoint(self, t, xv, alp, pp):
        """
        return jax.grad(lambda x: self.man.inner_ambient(
            self.vector_field(t, x, alp), pp))(x)
        """
        x, v = xv[:, 0], xv[:, 1]
        a_drift, _ = self._split_alpha(alp)
        
        return jnp.column_stack([self.man.base.x_aff_proj(x, pp[:, 1], a_drift)
                                 + jax.grad(lambda x: self.man.base.d_aff_proj(x, v, v).dot(pp[:, 1]))(x),
                                 pp[:, 0]
                                 + jax.grad(lambda v: self.man.base.d_aff_proj(x, v, v).dot(pp[:, 1]))(v)
                                 ])

    @jax.jit(static_argnums=(0,))
    def initialize_mu(self):
        return jnp.zeros(2)

    @jax.jit(static_argnums=(0,))
    def obsolete_solve_kpp_inv_F_ymu_adjoint(self, t, h, y0, y, mu, alp, n_inner, ry, rmu):
        mnf = self.man

        ay = ry.copy()
        amu = rmu.copy()

        def cond_fn(carry):
            _, _, i = carry
            return i < n_inner

        def body_fn(carry):
            ay, amu, i = carry
            amu = rmu
            ay_CpTNTamu = ay - mnf.d_constraint_adj(
                y, amu + mnf.n_func_adj(y, ay))
            
            ay = ry + mnf.d_n_func_adj(y, ay_CpTNTamu, mu) \
                + h*self.Kx1_adjoint(t, h, y0, y, alp, ay_CpTNTamu)
            return ay, amu, i + 1

        ay, amu, _ = jax.lax.while_loop(cond_fn, body_fn, (ay, amu, 0))

        return ay, amu

    @jax.jit(static_argnums=(0,))
    def F_ymu(self, t, h, y0, y, mu, alp, n_inner, dymu):
        """ directional derivative of ymu in direction dymu. F_ymu in the paper
        True value y of forward_step is given
        """
        mnf = self.man
        n, p = y0.shape
        # y = ymu[:n, :]
        # mu = ymu[n:, :]
        dy = dymu[:n, :]
        dmu = dymu[n:, :]
        
        # vf, dvfx, dvfa = self.dxa_vector_field(t+h/2, y, alp, dy, dalp)
        diff = y - mnf.n_func(y, mu) - y0 - h*self.K(t, h, y0, y, alp)
        diff1 = mnf.constraint(y)

        d_diff = dy - mnf.d_n_func(y, dy, mu) - mnf.n_func(y, dmu) \
            - h*self.Kx1(t, h, y0, y, alp, dy)
        d_diff1 = mnf.d_constraint(y, dy)
        
        return jnp.concatenate([diff, diff1], axis=0), \
            jnp.concatenate([d_diff, d_diff1], axis=0)

    @jax.jit(static_argnums=(0,))
    def solve_F_ymu_adjoint(self, tf, h, y0, y, mu, alp, n_inner, ry, rmu):
        """ 
        """
        # n, p = y0.shape
        # ymu = jnp.concatenate([y, mu], axis=0)
        # aiz = jnp.concatenate([ai, jnp.zeros((p, p))], axis=0)
        return self.man.kpp_inv_adj(
            y, mu,
            *self.solve_kpp_inv_F_ymu_adjoint(tf-h, h, y0, y, mu, alp, n_inner, ry, rmu))

