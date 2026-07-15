from functools import partial
from typing import NamedTuple, Callable


import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla
from jax import Array


from malliavin.utils.utils import (grand, sym2, sym, asym)

from malliavin.manifolds.parametrized_ode import (
    ParametrizedODE)


class Factor():
    def __init__(self, n, p, alpha):
        """ a batch metric        
        """
        # dfunc, cfunc, d_dfunc, d_cfunc, x_dfunc, x_cfunc, pm = params
        n1, p1 = n+1, p+1
        self.shape = (n1, p1)
        self.n = n
        self.p = p
        self.dim = (n-p)*p+(p*(p-1))//2 + n + p
        self.alpha = alpha

    @classmethod
    def a_mult(cls, x):
        return x.at[:-1].set(x[:-1] - x[1:])

    @classmethod
    def inv_a_mult(cls, x):
        return jnp.cumsum(x[::-1])[::-1]

    @classmethod
    def a_mult_T(cls, x):
        return x.at[1:].set(x[1:] - x[:-1])

    @classmethod
    def inv_a_mult_T(cls, x):
        return jnp.cumsum(x)        

    @partial(jax.jit, static_argnums=(0,))
    def name(self):
        return f"Factor manifold({self.shape})"

    def name(self):
        return f"FactorModel Ft({self.shape}) alpha={self.alpha}"

    @partial(jax.jit, static_argnums=(0,))
    def inner_ocone(self, x, xi, eta):
        return jnp.sum(1/self.a_mult(x)**2*self.a_mult(xi)*self.a_mult(eta))

    @partial(jax.jit, static_argnums=(0,))
    def aff_proj(self, xf, omg):
        """ Metric compatible projection
        """
        x = xf[:-1, :-1]
        return omg.at[:-1, :-1].set(omg[:-1, :-1]-x@sym(x.T@omg[:-1, :-1])).at[-1, -1].set(0)

    @partial(jax.jit, static_argnums=(0,))    
    def g_metric_ocone(self, x, xi):
        return self.a_mult_T(1/self.a_mult(x)**2*self.a_mult(xi))

    @partial(jax.jit, static_argnums=(0,))
    def inv_g_metric_ocone(self, x, xi):
        return self.inv_a_mult(self.a_mult(x)**2*jnp.cumsum(xi))            

    @partial(jax.jit, static_argnums=(0,))
    def inner(self, x, a, b):
        al = self.alpha
        return al[0]*jnp.sum(a[:-1, :-1]*b[:-1, :-1]) + (al[1]-al[0])*jnp.sum((x[:-1, :-1].T@a[:-1, :-1])*(x[:-1, :-1].T@b[:-1, :-1])) \
            + self.inner_ocone(x[-1, :-1], a[-1, :-1], b[-1, :-1]) \
            + jnp.sum(1/x[:-1, -1]**2*a[:-1, -1]*b[:-1, -1])

    @partial(jax.jit, static_argnums=(0,))
    def proj(self, x, omg):
        return self.aff_proj(x, omg)

    @partial(jax.jit, static_argnums=(0,))
    def g_metric(self, x, omg):
        al = self.alpha
        ret = omg.at[:-1, :-1].set(
            al[0]*omg[:-1, :-1]
            + (al[1]-al[0])*x[:-1, :-1]@(x[:-1, :-1].T@omg[:-1, :-1]))
        return ret.at[-1, :-1].set(self.g_metric_ocone(x[-1, :-1], omg[-1, :-1])).at[:-1, -1].set(1/x[:-1, -1]**2*omg[:-1, -1])

    @partial(jax.jit, static_argnums=(0,))
    def inv_g_metric(self, x, omg):
        al = self.alpha
        ret = omg.at[:-1, :-1].set(
            1/al[0]*omg[:-1, :-1]
            + (1/al[1]-1/al[0])*x[:-1, :-1]@(x[:-1, :-1].T@omg[:-1, :-1]))
        return ret.at[-1, :-1].set(self.inv_g_metric_ocone(x[-1, :-1], omg[-1, :-1])).at[:-1, -1].set(x[:-1, -1]**2*omg[:-1, -1])

    @partial(jax.jit, static_argnums=(0,))
    def proj_inv_g(self, x, omg):
        """ Metric compatible projection
        """
        al = self.alpha
        igomg = 1/al[0]*omg + (1/al[1]-1/al[0])*x@(x.T@omg)
        return igomg - x@sym(x.T@igomg)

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

    @partial(jax.jit, static_argnums=(0,))    
    def gamma_ocone(self, x, xi, eta):
        return - self.inv_a_mult(
            self.a_mult(xi)*self.a_mult(eta)/self.a_mult(x))
    
    @partial(jax.jit, static_argnums=(0,))
    def gamma(self, x, xi, eta):
        """Christoffel function
        """
        def grass_proj(omg):
            return omg - x[:-1, :-1]@(x[:-1, :-1].T@omg)

        al = self.alpha
        stfg = x[:-1, :-1]@sym(xi[:-1, :-1].T@eta[:-1, :-1]) \
            + (al[0] - al[1])/al[0]*grass_proj(xi[:-1, :-1]@(eta[:-1, :-1].T@x[:-1, :-1])
                                               + eta[:-1, :-1]@(xi[:-1, :-1].T@x[:-1, :-1]))
        
        ret = jnp.zeros_like(x).at[:-1, :-1].set(stfg)
        ret = ret.at[-1, :-1].set(self.gamma_ocone(x[-1, :-1], xi[-1, :-1],eta[-1, :-1]))
        return ret.at[:-1, -1].set(-xi[:-1, -1]*eta[:-1, -1]/x[:-1, -1])

    @partial(jax.jit, static_argnums=(0,))    
    def retract(self, x, v):
        """ second order retraction, but simple
        """
        x1 = x + v - 0.5* self.proj(x, self.gamma(x, v, v))
        dco = x1[-1, :-1] - x[-1, :-1]
        dce = x1[:-1, -1] - x[:-1, -1]
        ei, ev = jla.eigh(x1[:-1, :-1].T@x1[:-1, :-1])
        ret = x.at[:-1, :-1].set(x1[:-1, :-1]@ev@((1/jnp.sqrt(ei))[:, None]*ev.T))
        ax = self.a_mult(x[-1, :-1])
        ret = ret.at[-1, :-1].set(self.inv_a_mult(ax*jnp.exp(self.a_mult(dco)/ax)))
        return ret.at[:-1, -1].set(x[:-1, -1]*jnp.exp(dce/x[:-1, -1]))

    @partial(jax.jit, static_argnums=(0,))    
    def aff_proj_T(self, x, omg):
        """ adjoint of proj simple
        """
        return self.aff_proj(x, omg)

    @partial(jax.jit, static_argnums=(0,))    
    def d_aff_proj(self, x, dx, omg):
        """ simple (round sphere projection)
        """
        return jnp.zeros_like(x).at[:-1, :-1].set(
            - dx[:-1, :-1]@sym(x[:-1, :-1].T@omg[:-1, :-1])
            - x[:-1, :-1]@sym(dx[:-1, :-1].T@omg[:-1, :-1]))

    @partial(jax.jit, static_argnums=(0,))    
    def d_aff_proj_T(self, x, dx, omg):
        """ simple (round sphere projection)
        """
        return self.d_aff_proj(x, dx, omg)

    @partial(jax.jit, static_argnums=(0,))
    def x_aff_proj(self, x, omg, pp):
        # return - pp@sym(x.T@omg) - omg@sym(x.T@pp)
        return jnp.zeros_like(x).at[:-1, :-1].set(- pp[:-1, :-1]@sym(x[:-1, :-1].T@omg[:-1, :-1]) - omg[:-1, :-1]@sym(x[:-1, :-1].T@pp[:-1, :-1]))
        

    def rand_ambient(self, key):
        return grand(key, self.shape)
    
    def rand_point(self, key):
        xt, key = self.rand_ambient(key)
        x, _ = jla.qr(xt[:-1, :-1])
        xt = xt.at[:-1, :-1].set(x).at[-1, -1].set(1.)
        return xt.at[:-1, -1].set(jnp.abs(xt[:-1, -1])).at[-1, :-1].set(jnp.sort(jnp.abs(xt[-1, :-1]), descending=True)), key

    def rand_vec(self, key, x):
        vec, key = grand(key, x.shape)
        return self.aff_proj(x, vec), key

    @partial(jax.jit, static_argnums=(0,))
    def approx_nearest(self, q):
        """approximate nearest point
        """
        ei, ev = jla.eigh(q[:-1, :-1].T@q[:-1, :-1])
        return q.at[:-1, :-1].set(
            q[:-1, :-1]@ev@((1/jnp.sqrt(ei))[:, None]*ev.T))

    @partial(jax.jit, static_argnums=(0,))    
    def d_approx_nearest(self, q, dq):
        """ Not working find point on the manifold that
        is nearest to q, same order as the nearest point
        """
        ei, ev = jla.eigh(q[:-1, :-1].T@q[:-1, :-1])
        vsig = jnp.sqrt(ei)
        # sig = ev@(vsig[:, None]*ev.T)
        isig = ev@((1/vsig)[:, None]*ev.T)
        # print(q@sig)
        m = ev.T@(q.T@dq + dq.T@q)@ev
        dsig = ev@(m/(vsig[:, None] + vsig[None, :]))@ev.T
        return dq@isig - q@isig@dsig@isig    

    def cotangent_approx_nearest(self, x, p, dq, dp):
        x_new = self.approx_nearest(x+dq)
        p_new = self.aff_proj_T(x_new, p+dp)
        return x_new, p_new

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


class ParametrizedFactorODEBasicTest(ParametrizedODE):
    """
    simplest form:
    brownian + a base density A x
    """
    def __init__(self, man, static_pars):
        n, p = man.shape
        super().__init__(man, static_pars)
        self.btpars = jnp.array([static_pars[0], static_pars[1]])
        self.x_0_base = jnp.zeros((n, p)).at[:p, :].set(jnp.eye(p))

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
        return self.man.approx_nearest(self.x_0_base + a_x)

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

        ret = self.man.d_approx_nearest(self.x_0_base + a_x, da_x)
        return ret

    def da_x_0_T(self, alp, b):
        n, p = self.man.shape
        _, _, a_x = self._split_alpha(alp)

        q = self.x_0_base + a_x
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

    # @partial(jax.jit, static_argnums=(0,))
    def symmetric_step(self, y0, y, mu, t, alp, h, n_inner):
        def solv_appx_diff(x, A, B):
            b = 0.25*(x.T@A+A.T@x+B)
            return 2*x@b - A, b
        
        p = y.shape[1]
        for _ in range(n_inner):
            diff = y0 + y0@mu \
                + 0.5*h*(self.vector_field(t+h/2, y0 + y0@mu, alp)
                         + self.vector_field(t+h/2, y - y@mu, alp)) \
                         - y + y@mu
            diff1 = y.T@y - jnp.eye(p)
            dy, dmu = solv_appx_diff(y, -diff, -diff1)
            y += dy
            mu += dmu
        return y, mu

    def _forward_step_old(self, y0, y, mu, t, alp, h, n_iters):
        n, p = y0.shape
        for _ in jnp.arange(n_iters):
            diff = y - 0.5*y@mu \
                - y0 - 0.5*h*(self.vector_field(t+h/2, y0, alp)
                             + self.vector_field(t+h/2, y, alp))
            diff1 = y.T@y - jnp.eye(p)
            # print(i, jnp.sqrt(jnp.sum(diff**2) + jnp.sum(diff1**2)))
            dmu = sym2(y.T@diff) - diff1
            dy = - diff + y@dmu
            y += dy
            mu += dmu
        return y, mu

    @partial(jax.jit, static_argnums=(0,))
    def forward_step(self, y0, y, mu, t, alp, h, n_iters):
        def body_fn(_, carry):
            y, mu = carry
            vf = 0.5 * (self.vector_field(t + h / 2, y0, alp) \
                        + self.vector_field(t + h / 2, y, alp))
            diff = y[:-1, :-1] - 0.5 * y[:-1, :-1] @ mu \
                    - y0[:-1, :-1] - h * vf[:-1, :-1]
                    
            diff1 = y[:-1, :-1].T @ y[:-1, :-1] - jnp.eye(y.shape[1]-1)
            dmu = sym2(y[:-1, :-1].T @ diff) - diff1
            dys  = -diff + y[:-1, :-1] @ dmu
            ret = y.at[:-1, :-1].set(y[:-1, :-1] + dys)
                        
            ret = ret.at[:-1, -1].set(y0[:-1, -1]*jnp.exp(h*vf[:-1, -1]/y0[:-1, -1]))

            ay0 = self.man.a_mult(y0[-1, :-1])
            ret = ret.at[-1, :-1].set(self.man.inv_a_mult(ay0*jnp.exp(self.man.a_mult(h*vf[-1, :-1])/ay0)))
            # ret = ret.at[-1, :-1].set(newco)
            
            return ret, mu + dmu

        y, mu = jax.lax.fori_loop(0, n_iters, body_fn, (y, mu))
        return y, mu

    def backward_step(self, y0, y, mu, tf, alp, h, n_iters):
        def body_fn(_, carry):
            y0, mu = carry
            vf = 0.5 * (self.vector_field(tf - h / 2, y0, alp)
                        + self.vector_field(tf - h / 2, y, alp))
            diff = y0[:-1, :-1] + h*vf[:-1, :-1] - y[:-1, :-1] + 0.5 * y[-1, :-1] @ mu
            
            diff1 = y0[:-1, :-1].T @ y0[:-1, :-1] - jnp.eye(y0.shape[1]-1)
            dmu = -sym2(y0[:-1, :-1].T @ diff) + diff1
            dys0 = -diff - y0[-1, :-1] @ dmu
            y0 = y0.at[:-1, :-1].set(y0[:-1, :-1] + dys0)
            y0 = y0.at[:-1, -1].set(
                y0[:-1, -1]*jnp.exp((y[:-1, -1]
                                     - y0[:-1, -1]*jnp.exp(h*vf[:-1, -1]/y0[:-1, -1]))))
            # print(y0)

            # ay = self.man.a_mult(y[-1, :-1])
            ay0 = self.man.a_mult(y0[-1, :-1])
            newton_step = y[-1, :-1] - self.man.inv_a_mult(ay0*jnp.exp(self.man.a_mult(h*vf[-1, :-1])/ay0))
            # print(newton_step)
            y0 = y0.at[-1, :-1].set(
                self.man.inv_a_mult(ay0*jnp.exp(self.man.a_mult(newton_step)/ay0)))
            
            return y0, mu + dmu

        y0, mu = jax.lax.fori_loop(0, n_iters, body_fn, (y0, mu))
        # for i in range(n_iters):
        #    y0, mu = body_fn(i, (y0, mu))
                
        return y0, mu    

    @partial(jax.jit, static_argnums=(0,))    
    def dxa_vector_field_raw_adjoint(self, t, x, alp, pp):
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        val = self.man.aff_proj(x, self._apply_alpha(t, x, a_drift_0, a_drift_1))
        return self.man.x_aff_proj(x, pp, self._apply_alpha(t, x, a_drift_0, a_drift_1)) \
            + self._apply_alpha_T_dx(t, self.man.aff_proj(x, pp), a_drift_0, a_drift_1)

    def solve_df_mid_step_eq_adjoint_old(self, y0, ymu, t, alp, h, n_inner, rhs2):
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]

        ry2 = rhs2[:n, :]
        rmu2 = rhs2[n:, :]
        
        dy2 = rhs2[:n, :]
        dmu2 = rhs2[n:, :]
        for i in range(n_inner):
            dmu2 = rmu2 + 0.5*sym(y.T@dy2) - 0.5*sym(y.T@dy2)
            dy2 = ry2 - y@dmu2.T@mu.T \
                + 0.5*dy2@mu.T \
                - 0.5*y@sym(y.T@dy2)@mu.T \
                - h*self.dxa_vector_field_raw_adjoint(
                    t+h/2, y, alp, y@dmu2 + 0.5*y@sym(y.T@dy2) - 0.5*dy2)
        
        return jnp.concatenate([dy2, dmu2], axis=0)

    @partial(jax.jit, static_argnums=(0,))
    def solve_df_mid_step_eq_adjoint(self, y0, ymu, t, alp, h, n_inner, rhs2):
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]
        ry2 = rhs2[:n, :]
        rmu2 = rhs2[n:, :]

        dy2 = rhs2[:n, :]
        dmu2 = rhs2[n:, :]

        def cond_fn(carry):
            _, _, i = carry
            return i < n_inner

        def body_fn(carry):
            dy2, dmu2, i = carry
            dmu2 = rmu2 + 0.5 * sym(y.T @ dy2) - 0.5 * sym(y.T @ dy2)
            dy2 = (ry2
                   - y @ dmu2.T @ mu.T
                   + 0.5 * dy2 @ mu.T
                   - 0.5 * y @ sym(y.T @ dy2) @ mu.T
                   - h * self.dxa_vector_field_raw_adjoint(
                       t + h / 2, y, alp, y @ dmu2 + 0.5 * y @ sym(y.T @ dy2) - 0.5 * dy2))
            return dy2, dmu2, i + 1

        dy2, dmu2, _ = jax.lax.while_loop(cond_fn, body_fn, (dy2, dmu2, 0))

        return jnp.concatenate([dy2, dmu2], axis=0)    
    

    @partial(jax.jit, static_argnums=(0,))
    def solve_S1(self, y0, y, mu, tf, alp, h, n_inner, ai):
        """ 
        """
        p = y0.shape[1]
        ymu = jnp.concatenate([y, mu], axis=0)
        aiz = jnp.concatenate([ai, jnp.zeros((p, p))], axis=0)
        return self.KinvT(
            y0, ymu,
            self.solve_df_mid_step_eq_adjoint(y0, ymu, tf-h, alp, h, n_inner, aiz))[:-p, :]

    @partial(jax.jit, static_argnums=(0,))
    def KinvT(self, y0, ymu, dymu):
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]
        dy = dymu[:n, :]
        dmu = dymu[n:, :]
        ry = - 2*y@dymu[n:, :] + dymu[:n, :] - y@sym(dymu[:n, :].T@y)
        rm = dymu[n:, :] + 0.5*sym(y.T@dymu[:n, :])
        
        return jnp.concatenate([ry, rm], axis=0)
    
    
    
