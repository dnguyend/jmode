from functools import partial
from typing import NamedTuple, Callable


import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla
from jax import Array


from jmode.utils.utils import (grand, sym2, sym, asym)

from jmode.manifolds.parametrized_ode import (
    ParametrizedODE)


class Stiefel():
    def __init__(self, n, p, alpha):
        """ a batch metric        
        """
        # dfunc, cfunc, d_dfunc, d_cfunc, x_dfunc, x_cfunc, pm = params
        self.shape = (n, p)
        self.dim = (n-p)*p + (p*(p-1))//2
        self.alpha = alpha

    @partial(jax.jit, static_argnums=(0,))
    def name(self):
        return f"Stiefel({self.shape})"

    def aff_proj(self, x, omg):
        """ simple (grassmann projection)
        """
        return omg - x@sym(x.T@omg)

    @partial(jax.jit, static_argnums=(0,))
    def inner(self, x, a, b):
        al = self.alpha
        return al[0]*jnp.sum(a*b) + (al[1]-al[0])*jnp.sum((x.T@a)*(x.T@b))

    @partial(jax.jit, static_argnums=(0,))
    def proj(self, x, omg):
        return self.aff_proj(x, omg)

    @partial(jax.jit, static_argnums=(0,))
    def n_func(self, y, a):
        return 0.5*y@a

    @partial(jax.jit, static_argnums=(0,))    
    def n_func_adj(self, y, pp):
        return 0.5*sym(y.T@pp)

    def constraint(self, y):        
        return y.T@y - jnp.eye(y.shape[1])

    @partial(jax.jit, static_argnums=(0,))    
    def d_constraint(self, y, xi):
        return sym2(y.T@xi)

    @partial(jax.jit, static_argnums=(0,))
    def d_constraint_adj(self, y, a):
        return 2*y@a

    @partial(jax.jit, static_argnums=(0,))
    def d_n_func(self, y, a, xi):
        return 0.5*xi@a

    @partial(jax.jit, static_argnums=(0,))    
    def d_n_func_adj(self, y, mu, pp):
        return 0.5*pp@mu

    @partial(jax.jit, static_argnums=(0,))
    def kpp_inv_adj(self, y, mu, dy, dmu):
        n, p = self.shape
        # y = ymu[:n, :]
        # mu = ymu[n:, :]
        # dy, dmu = dymu

        rm = dmu + self.n_func_adj(y, dy)        
        ry =  dy  - self.d_constraint_adj(y, rm)
        
        return ry, rm
    
    @partial(jax.jit, static_argnums=(0,))    
    def hess_constraint(self, y, omg, xi):
        return sym2(xi.T@omg)
    
    @partial(jax.jit, static_argnums=(0,))
    def proj_inv_g(self, x, omg):
        """ Metric compatible projection
        """
        al = self.alpha
        igomg = 1/al[0]*omg + (1/al[1]-1/al[0])*x@(x.T@omg)
        return igomg - x@sym(x.T@igomg)

    @partial(jax.jit, static_argnums=(0,))
    def gamma(self, x, xi, eta):
        """Christoffel function
        """
        def grass_proj(omg):
            return omg - x@(x.T@omg)

        al = self.alpha
        return x@sym(xi.T@eta) \
            + (al[0] - al[1])/al[0]*grass_proj(xi@(eta.T@x) + eta@(xi.T@x))

    def hess_vec(
        self,
        egrad:  Callable[[Array], Array],
        ehess:  Callable[[Array, Array], Array],
        X:      Array,
        rgrad:  Array,
        eta:    Array,
    ) -> Array:
        """
        Riemannian Hessian–vector product  Hess f(X)[eta].
        ehess should be the Euclidean Hessian-vector product.
        """
        return self.proj(X, ehess(X, eta) + self.gamma(X, eta, rgrad))

    def retract(self, x, v):
        """ second order retraction, but simple
        """
        x1 = x + v - 0.5* self.proj(x, self.gamma(x, v, v))
        ei, ev = jla.eigh(x1.T@x1)
        return x1@ev@((1/jnp.sqrt(ei))[:, None]*ev.T)

    def aff_proj_T(self, x, omg):
        """ adjoint of proj simple
        """
        return self.aff_proj(x, omg)

    def d_aff_proj(self, x, dx, omg):
        """ simple (round sphere projection)
        """
        return - dx@sym(x.T@omg) - x@sym(dx.T@omg)

    def d_aff_proj_T(self, x, dx, omg):
        """ simple (round sphere projection)
        """
        return - dx@sym(x.T@omg) - x@sym(dx.T@omg)

    def x_aff_proj(self, x, omg, pp):
        return - pp@sym(x.T@omg) - omg@sym(x.T@pp)
    
    def rand_point(self, key):
        pnt, key = grand(key, (self.shape[0], self.shape[1]))
        return self.approx_nearest(pnt), key

    def rand_vec(self, key, x):
        vec, key = grand(key, x.shape)
        return self.aff_proj(x, vec), key

    @partial(jax.jit, static_argnums=(0,))
    def approx_nearest(self, q):
        """ find point on the manifold that
        is nearest to q, same order as the nearest point
        """
        ei, ev = jla.eigh(q.T@q)
        return ((q@ev)*(ei**(-.5))[None, :])@ev.T

    def cotangent_approx_nearest(self, x, p, dq, dp):
        x_new = self.approx_nearest(x+dq)
        p_new = self.aff_proj_T(x_new, p+dp)
        return x_new, p_new

    @partial(jax.jit, static_argnums=(0,))
    def d_approx_nearest(self, q, dq):
        """ find point on the manifold that
        is nearest to q, same order as the nearest point
        """
        ei, ev = jla.eigh(q.T@q)
        x_i = ((q@ev)*(ei**(-.5))[None, :])@ev.T
        a = ((1/ei)[:, None]*((ev.T@(dq.T@q + q.T@dq)@ev)*(1/ei)[None, :]))/((1/ei**.5)[:, None] + (1/ei**.5)[None, :])
        dx_i = ((dq@ev)*(ei**(-.5))[None, :])@ev.T - ((q@ev)@a)@ev.T
        return x_i, dx_i

    @partial(jax.jit, static_argnums=(0,))
    def d_approx_nearest_T(self, q, dq):
        """ find point on the manifold that
        is nearest to q, same order as the nearest point
        """
        ei, ev = jla.eigh(q.T@q)
        x_i = ((q@ev)*(ei**(-.5))[None, :])@ev.T
        a = ((1/ei)[:, None]*((ev.T@(dq.T@q + q.T@dq)@ev)*(1/ei)[None, :]))/((1/ei**.5)[:, None] + (1/ei**.5)[None, :])
        dx_i = ((dq@ev)*(ei**(-.5))[None, :])@ev.T - ((q@ev)@a)@ev.T
        return x_i, dx_i


class ParametrizedStiefelODEBasicTest(ParametrizedODE):
    """
    simplest form:
    brownian + a base density A x
    """
    def __init__(self, man, static_pars):
        n, p = man.shape
        super().__init__(man, static_pars)
        self.btpars = jnp.array([static_pars[0], static_pars[1]])
        self.x_base_0 = jnp.zeros((n, p)).at[:p, :].set(jnp.eye(p))

    def bt(self, t):
        return self.btpars[1]*t + self.btpars[0]

    def name(self):
        return "ParametrizedSphereSDEBasic"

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

        ret = self.man.d_approx_nearest(self.x_base_0 + a_x, da_x)
        return ret

    def da_x_0_T(self, alp, b):
        n, p = self.man.shape
        _, _, a_x = self._split_alpha(alp)

        q = self.x_base_0 + a_x
        ei, ev = jla.eigh(q.T@q)
        c = ((1/ei)[:, None]*((ev.T@(b.T@q + q.T@b)@ev)*(1/ei)[None, :]))/((1/ei**.5)[:, None] + (1/ei**.5)[None, :])
        
        return jnp.zeros_like(alp).at[4*n*p-2:].set((((b@ev)*(ei**(-.5))[None, :])@ev.T - ((q@ev)@c)@ev.T).reshape(-1))
    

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

    def K(self, t, h, x0, x1, alp):
        return 0.5 * (self.vector_field(t + h / 2, x0, alp)
                          + self.vector_field(t +h / 2, x1, alp))

    def Kx0(self, t, h, x0, x1, alp, dx0):
        return 0.5 * self.dxa_vector_field(t + h / 2, x0, alp, dx0, jnp.zeros_like(alp))[1]
        
    def Kx1(self, t, h, x0, x1, alp, dx1):
        return 0.5 *  self.dxa_vector_field(t + h / 2, x1, alp, dx1, jnp.zeros_like(alp))[1]

    def Kalp(self, t, h, x0, x1, alp, dalp):
        return 0.5 * (
            self.dxa_vector_field(t + h / 2, x0, alp, jnp.zeros_like(x0), dalp)[1]
            + self.dxa_vector_field(t + h / 2, x1, alp, jnp.zeros_like(x1), dalp)[1])

    def Kx0_adjoint(self, t, h, x0, x1, alp, pp):
        return 0.5 * self.dxa_vector_field_raw_adjoint(t + h / 2, x0, alp, pp)

    def Kx1_adjoint(self, t, h, x0, x1, alp, pp):
        return 0.5 * self.dxa_vector_field_raw_adjoint(t + h / 2, x1, alp, pp)

    def Kalp_adjoint(self, t, h, x0, x1, alp, pp):
        return 0.5*(self.dxa_vector_field_adjoint(t+h/2, x0, alp, pp)[2]
                    + self.dxa_vector_field_adjoint(t+h/2, x1, alp, pp)[2])

    @partial(jax.jit, static_argnums=(0,))    
    def dxa_vector_field_raw_adjoint(self, t, x, alp, pp):
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        val = self.man.aff_proj(x, self._apply_alpha(t, x, a_drift_0, a_drift_1))
        return self.man.x_aff_proj(x, pp, self._apply_alpha(t, x, a_drift_0, a_drift_1)) \
            + self._apply_alpha_T_dx(t, self.man.aff_proj(x, pp), a_drift_0, a_drift_1)

    @partial(jax.jit, static_argnums=(0,))
    def solve_kpp_inv_F_ymu_adjoint(self, t, h, y0, y, mu, alp, n_inner, ry, rmu):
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
            
            ay = ry + mnf.d_n_func_adj(y, mu, ay_CpTNTamu) \
                + h*self.Kx1_adjoint(t, h, y0, y, alp, ay_CpTNTamu)
            return ay, amu, i + 1

        ay, amu, _ = jax.lax.while_loop(cond_fn, body_fn, (ay, amu, 0))

        return ay, amu

    @partial(jax.jit, static_argnums=(0,))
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
        dalp = jnp.zeros_like(alp)
        
        # vf, dvfx, dvfa = self.dxa_vector_field(t+h/2, y, alp, dy, dalp)
        diff = y - mnf.n_func(y, mu) - y0 - h*self.K(t, h, y0, y, alp)
        diff1 = mnf.constraint(y)

        d_diff = dy - mnf.d_n_func(y, mu, dy) - mnf.n_func(y, dmu) \
            - h*self.Kx1(t, h, y0, y, alp, dy)
        d_diff1 = mnf.d_constraint(y, dy)
        
        return jnp.concatenate([diff, diff1], axis=0), \
            jnp.concatenate([d_diff, d_diff1], axis=0)
    

    @partial(jax.jit, static_argnums=(0,))
    def solve_F_ymu_adjoint(self, tf, h, y0, y, mu, alp, n_inner, ry, rmu):
        """ 
        """
        # n, p = y0.shape
        # ymu = jnp.concatenate([y, mu], axis=0)
        # aiz = jnp.concatenate([ai, jnp.zeros((p, p))], axis=0)
        return self.man.kpp_inv_adj(
            y, mu,
            *self.solve_kpp_inv_F_ymu_adjoint(tf-h, h, y0, y, mu, alp, n_inner, ry, rmu))

    
    
    
