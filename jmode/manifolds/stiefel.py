from typing import NamedTuple, Callable


import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla
from jax import Array


from jmode.utils.utils import (grand, sym2, sym, asym, esqrtm)
from .global_manifold import GlobalManifold


class Stiefel(GlobalManifold):
    def __init__(self, shape, alpha):
        """ a batch metric        
        """
        # dfunc, cfunc, d_dfunc, d_cfunc, x_dfunc, x_cfunc, pm = params
        self.shape = shape
        n, p = shape
        self.dim = (n-p)*p + (p*(p-1))//2
        self.alpha = alpha

    @jax.jit(static_argnums=(0,))
    def name(self):
        return f"Stiefel({self.shape})" 

    def aff_proj(self, x, omg):
        """ simple (stiefel projection)
        """
        return omg - x@sym(x.T@omg)

    @jax.jit(static_argnums=(0,))
    def inner(self, x, a, b):
        """ for convenience - not always required
        """        
        al = self.alpha
        return al[0]*jnp.sum(a*b) + (al[1]-al[0])*jnp.sum((x.T@a)*(x.T@b))

    @jax.jit(static_argnums=(0,))
    def n_func(self, y, a):
        return 0.5*y@a

    @jax.jit(static_argnums=(0,))    
    def n_func_adj(self, y, pp):
        return 0.5*sym(y.T@pp)

    def constraint(self, y):        
        return y.T@y - jnp.eye(y.shape[1])

    @jax.jit(static_argnums=(0,))    
    def d_constraint(self, xi, y):
        return sym2(y.T@xi)

    @jax.jit(static_argnums=(0,))
    def d_constraint_adj(self, y, a):
        return 2*y@a

    @jax.jit(static_argnums=(0,))
    def d_n_func(self, y, a, xi):
        return 0.5*xi@a

    @jax.jit(static_argnums=(0,))    
    def d_n_func_adj(self, y, pp, mu):
        return 0.5*pp@mu

    @jax.jit(static_argnums=(0,))
    def kpp_inv_adj(self, y, mu, dy, dmu):
        n, p = self.shape
        # y = ymu[:n, :]
        # mu = ymu[n:, :]
        # dy, dmu = dymu

        rm = dmu + self.n_func_adj(y, dy)        
        ry =  dy  - self.d_constraint_adj(y, rm)
        
        return ry, rm
    
    @jax.jit(static_argnums=(0,))    
    def hess_constraint(self, y, omg, xi):
        return sym2(xi.T@omg)
    
    @jax.jit(static_argnums=(0,))
    def proj_inv_g(self, x, omg):
        """ Metric compatible projection
        """
        al = self.alpha
        igomg = 1/al[0]*omg + (1/al[1]-1/al[0])*x@(x.T@omg)
        return igomg - x@sym(x.T@igomg)

    @jax.jit(static_argnums=(0,))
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

    def _retract(self, x, v):
        """ second order retraction, but simple
        """
        x1 = x + v - 0.5* self.aff_proj(x, self.gamma(x, v, v))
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

    def x_aff_proj(self, x, pp, omg):
        return - pp@sym(x.T@omg) - omg@sym(x.T@pp)
    
    def rand_point(self, key):
        pnt, key = grand(key, (self.shape[0], self.shape[1]))
        return self.approx_nearest(pnt), key

    def rand_vec(self, key, x):
        vec, key = grand(key, x.shape)
        return self.aff_proj(x, vec), key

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
    def d_approx_nearest_T(self, q, dq):
        """ find point on the manifold that
        is nearest to q, same order as the nearest point
        """
        ei, ev = jla.eigh(q.T@q)
        # x_i = ((q@ev)*(ei**(-.5))[None, :])@ev.T
        a = ((1/ei)[:, None]*((ev.T@sym2(dq.T@q)@ev)*(1/ei)[None, :]))/((1/ei**.5)[:, None] + (1/ei**.5)[None, :])
        dx_i = ((dq@ev)*(ei**(-.5))[None, :])@ev.T - ((q@ev)@a)@ev.T
        return dx_i

    def tangent_map(self, x, par):
        """ par
        """
        n1, p = x.shape
        P = esqrtm(x[:p, :].T@x[:p, :])
        return x@par[:p, :] + \
            jnp.concatenate([- (x[:p, :]@jla.solve(P, x[p:, :].T))@par[p:, :],
                             par[p:, :] - (x[p:, :]@jla.solve(P + jnp.eye(p),
                                                              x[p:, :].T))@par[p:, :]],
                            axis=0)

    def iprj(self, ab):
        p = ab.shape[1]
        return ab.at[:p, :].set(asym(ab[:p, :]))
        
    
