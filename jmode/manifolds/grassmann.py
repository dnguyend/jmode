import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla

from jmode.utils.utils import (grand, sym, sym2, esqrtm)
from .global_manifold import GlobalManifold


class Grassmann(GlobalManifold):
    def __init__(self, shape):
        """ a batch metric
        """
        # dfunc, cfunc, d_dfunc, d_cfunc, x_dfunc, x_cfunc, pm = params
        self.shape = shape
        n, p = shape
        self.dim = (n-p)*p

    @jax.jit(static_argnums=(0,))
    def name(self):
        return f"Grassmann({self.shape})"

    def _retract(self, x, v):
        """ second order retraction, but simple
        """
        x1 = x + v - 0.5* self.aff_proj(x, self.gamma(x, v, v))
        ei, ev = jla.eigh(x1.T@x1)
        return x1@ev@((1/jnp.sqrt(ei))[:, None]*ev.T)

    def tangent_map(self, x, par):
        """ par
        """
        n1, p = x.shape
        P = esqrtm(x[:p, :].T@x[:p, :])
        return jnp.concatenate([- (x[:p, :]@jla.solve(P, x[p:, :].T))@par,
                                par - (x[p:, :]@jla.solve(P + jnp.eye(p),
                                                          x[p:, :].T))@par],
                               axis=0)

    @jax.jit(static_argnums=(0,))
    def gamma(self, x, xi, eta):
        return x@xi.T@eta

    def aff_proj(self, x, omg):
        return omg - x@(x.T@omg)

    def aff_proj_T(self, x, omg):
        return self.aff_proj(x, omg)

    def d_aff_proj(self, x, dx, omg):
        return - dx@(x.T@omg) - x@(dx.T@omg)

    def d_aff_proj_T(self, x, dx, omg):
        return - dx@(x.T@omg) - x@(dx.T@omg)

    def x_aff_proj(self, x, pp, omg):
        return - pp@(omg.T@x) - omg@(pp.T@x)
    
    def rand_point(self, key):
        pnt, key = grand(key, (self.shape[0], self.shape[1]))
        return self.approx_nearest(pnt), key

    @jax.jit(static_argnums=(0,))
    def n_func(self, y, a):
        return 0.5*y@a

    @jax.jit(static_argnums=(0,))
    def n_func_adj(self, y, pp):
        return 0.5*sym(y.T@pp)

    def constraint(self, y):
        return y.T@y - jnp.eye(y.shape[1])

    @jax.jit(static_argnums=(0,))
    def d_constraint(self, y, xi):
        return sym2(y.T@xi)

    @jax.jit(static_argnums=(0,))
    def d_constraint_adj(self, y, a):
        return 2*y@a

    @jax.jit(static_argnums=(0,))
    def d_n_func(self, y, xi, a):
        return 0.5*xi@a

    @jax.jit(static_argnums=(0,))
    def x_n_func_adj(self, y, pp, mu):
        return 0.5*pp@mu

    @jax.jit(static_argnums=(0,))
    def kpp_inv_adj(self, y, mu, dy, dmu):
        n, p = self.shape
        # y = ymu[:n, :]
        # mu = ymu[n:, :]
        # dy, dmu = dymu

        rm = dmu + self.n_func_adj(y, dy)
        ry = dy - self.d_constraint_adj(y, rm)

        return ry, rm

    @jax.jit(static_argnums=(0,))
    def approx_nearest(self, q):
        """ find point on the manifold that
        is nearest to q, same order as the nearest point
        """
        ei, ev = jla.eigh(q.T@q)
        return ((q@ev)*(ei**(-.5))[None, :])@ev.T

    @jax.jit(static_argnums=(0,))
    def d_approx_nearest(self, q, dq):
        """ find point on the manifold that
        is nearest to q, same order as the nearest point
        """
        ei, ev = jla.eigh(q.T@q)
        x_i = ((q@ev)*(ei**(-.5))[None, :])@ev.T
        a = ((1/ei)[:, None]*((ev.T@(dq.T@q + q.T@dq)@ev)*(1/ei)[None, :]))/((1/ei**.5)[:, None] + (1/ei**.5)[None, :])
        dx_i = ((dq@ev)*(ei**(-.5))[None, :])@ev.T - ((q@ev)@a)@ev.T
        return x_i, dx_i

    @jax.jit(static_argnums=(0,))
    def d_approx_nearest_T(self, q, pp):
        """ find point on the manifold that
        is nearest to q, same order as the nearest point
        """
        ei, ev = jla.eigh(q.T@q)
        a = ((1/ei)[:, None]*((ev.T@sym2(pp.T@q)@ev)*(1/ei)[None, :]))/((1/ei**.5)[:, None] + (1/ei**.5)[None, :])
        return ((pp@ev)*(ei**(-.5))[None, :])@ev.T - ((q@ev)@a)@ev.T

