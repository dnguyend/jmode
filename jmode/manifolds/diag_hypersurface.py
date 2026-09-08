"""Hypersurface with a constraint of the form :math:`\\sum_i d_i x_i^p = 1`
"""
import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla
from .global_manifold import GlobalManifold
from ..utils.utils import (grand)


class DiagHypersurface(GlobalManifold):
    """Hypersurface of the form :math:`\\sum_i d_ix_i^p = 1`.

    :param dvec: vector :math:`d_i` of coefficients.
       Sort dvec so dvec[-1] is positive.
    :param p: :math:`p > 0` is an integer, degree of the constraint.

    Use embedded metric.
    """
    def __init__(self, dvec, p):
        self.dvec = dvec
        self.shape = dvec.shape
        self.p = p
        self.dim = dvec.shape[0]-1

    def retract(self, x, v):
        return self.approx_nearest(x + v - 0.5*self.aff_proj(x, self.gamma(x, v, v)))

    def name(self):
        return f"DH{self.shape[0]-1}, {self.p}"

    @jax.jit(static_argnums=(0,))
    def _cfunc(self, x):
        return jnp.sum(self.dvec*x**self.p)

    @jax.jit(static_argnums=(0,))    
    def _grad_c(self, x):
        """ gradient of cfunc
        """
        return self.p*self.dvec*x**(self.p-1)

    @jax.jit(static_argnums=(0,))
    def constraint(self, x):
        """ constraint for the surface is cfunc(x) = 1
        """
        return self._cfunc(x) - 1

    @jax.jit(static_argnums=(0,))
    def d_constraint(self, y, xi):
        return self._grad_c(y).dot(xi)

    @jax.jit(static_argnums=(0,))
    def d_constraint_adj(self, y, a):
        """ gradient of constraint
        """
        return self.p*self.dvec*y**(self.p-1)*a

    @jax.jit(static_argnums=(0,))
    def n_func(self, y, a):
        return 1/self.p*y*a

    @jax.jit(static_argnums=(0,))
    def n_func_adj(self, y, pp):
        return 1/self.p*y.dot(pp)

    @jax.jit(static_argnums=(0,))
    def d_n_func(self, y, a, xi):
        return 1/self.p*xi*a

    @jax.jit(static_argnums=(0,))
    def x_n_func_adj(self, y, pp, mu):
        return 1/self.p*pp*mu

    @jax.jit(static_argnums=(0,))
    def d_n_func_adj(self, y, pp, xi):
        return 1/self.p*xi.dot(pp)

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
    def hess_constraint(self, y, omg, a):
        return self.p*(self.p-1)*(self.dvec*y**(self.p-2)*omg)*a

    def rand_point(self, key):
        """random point on  manifold
        """
        p = self.p
        dvec = self.dvec
        x, key = grand(key, self.shape)
        val = self._cfunc(x)
        if p % 2 == 1:
            return x/jnp.abs(val)**(1/p)*jnp.sign(val), key
        if val < 0:
            ret = jnp.concatenate(
                [x[:-1],
                 jnp.array([1/dvec[-1]*(1-jnp.sum(dvec[:-1]*x[:-1]**p))**(1/p)])])
        else:
            ret = x/val**(1/p)
        return ret, key

    def rand_vec(self, key, x):
        """random tangent vector
        """
        omg, key = grand(key, self.shape)
        return self.aff_proj(x, omg), key

    def approx_nearest(self, q):
        """ tubular retraction. Need some work
        to show this is actually approx_nearest
        """
        val = self._cfunc(q)
        return q/val**(1/self.p)

    def aff_proj(self, x, omg):
        """rescale projection
        """
        return omg - x*jnp.sum(self.dvec*x**(self.p-1)*omg)

    def aff_proj_T(self, x, omg):
        return omg - self.dvec*x**(self.p-1)*x.dot(omg)

    def d_aff_proj(self, x, dx, omg):
        return - dx*jnp.sum(self.dvec*x**(self.p-1)*omg) \
            - (self.p-1)*x*jnp.sum(self.dvec*x**(self.p-2)*dx*omg)

    def h_aff_proj(self, x, dx, dx1, omg):
        return - (self.p-1)*dx1*jnp.sum(self.dvec*x**(self.p-2)*dx*omg) \
            - (self.p-1)*dx*jnp.sum(self.dvec*x**(self.p-2)*dx1*omg) \
            - (self.p-1)*(self.p-2)*x*jnp.sum(self.dvec*x**(self.p-3)*dx*dx1*omg)

    def d_aff_proj_T(self, x, dx, pp):
        return - self.dvec*x**(self.p-1)*pp.dot(dx) \
            - self.dvec*x**(self.p-2)*dx*((self.p-1)*x).dot(pp)

    def x_aff_proj(self, x, pp, omg):
        return - pp*jnp.sum(self.dvec*x**(self.p-1)*omg) \
            - (self.p-1)*x.dot(pp)*self.dvec*x**(self.p-2)*omg

    def gamma(self, x, xi, eta):
        """Christoffel function
        """
        p = self.p
        gcx = self._grad_c(x)
        return p*(p-1)*gcx*jnp.sum(self.dvec*x**(p-2)*xi*eta)/jnp.sum(gcx*gcx)

    def geodesic(self, x, v, t, nstep=100):
        """ approximate geodesic
        using the retraction to the tangent bundle rtr_tan
        """
        yv = jnp.concatenate([x[:, None], v[:, None]], axis=1)
        h = t/nstep

        def dyvdt(_, yv):
            return jnp.concatenate(
                [yv[:, [1]], -self.gamma(yv[:, 0], yv[:, 1], yv[:, 1])[:, None]],
                axis=1)

        t0 = 0
        for _ in range(1, nstep+1):
            # Apply Runge Kutta Formulas to find next value of y
            k1 = h * dyvdt(t0, yv)
            k2 = h * dyvdt(t0 + 0.5 * h, yv + 0.5 * k1)
            k3 = h * dyvdt(t0 + 0.5 * h, yv + 0.5 * k2)
            k4 = h * dyvdt(t0 + h, yv + k3)

            yv = self.rtr_tan_scale(yv,  (1.0 / 6.0)*(k1 + 2 * k2 + 2 * k3 + k4))
            t0 = t0 + h
        return yv[:, 0], yv[:, 1]
    

class TangentDiagHypersurface(GlobalManifold):
    """Hypersurface of the form :math:`\\sum_i d_ix_i^p = 1`.
    
    :param dvec: vector :math:`d_i` of coefficients.
       Sort dvec so dvec[-1] is positive.
    :param p: :math:`p > 0` is an integer, degree of the constraint.

    Use embedded metric.
    """
    def __init__(self, dvec, p):
        self.dvec = dvec
        self.shape = (dvec.shape[0], 2)
        self.p = p
        self.dim = 2*dvec.shape[0]-2
        self.base = DiagHypersurface(dvec, p)

    def name(self):
        return f"TanDH{self.shape[0]-1}, {self.p}"

    def rand_point(self, key):
        """random point on  manifold
        """
        x, key = self.base.rand_point(key)
        v, key = self.base.rand_vec(key, x)
        return jnp.concatenate([x[:, None], v[:, None]], axis=1), key

    def rand_vec(self, key, x):
        """random tangent vector
        """
        omg, key = grand(key, self.shape)
        return self.aff_proj(x, omg), key

    @jax.jit(static_argnums=(0,))
    def constraint(self, xv):
        """ constraint for the surface is cfunc(x) = 1
        """
        return jnp.array([self.base._cfunc(xv[:, 0]) - 1,
                          self.base.d_constraint(xv[:, 0], xv[:, 1])])

    @jax.jit(static_argnums=(0,))
    def d_constraint(self, xv, vdv):
        return jnp.array([self.base._grad_c(xv[:, 0]).dot(vdv[:, 0]),
                          self.base.hess_constraint(xv[:, 0], vdv[:, 0], 1).dot(xv[:, 1])
                          + self.base.d_constraint(xv[:, 0], vdv[:, 1])
                          ])

    @jax.jit(static_argnums=(0,))
    def d_constraint_adj(self, xv, ab):
        """ gradient of constraint
        """
        return jnp.column_stack(
            [self.base._grad_c(xv[:, 0])*ab[0]
             + self.base.hess_constraint(xv[:, 0], xv[:, 1], ab[1]),
             self.base.d_constraint_adj(xv[:, 0], ab[1])
             ])

    @jax.jit(static_argnums=(0,))
    def n_func(self, xv, ab):
        x, v = xv[:, 0], xv[:, 1]
        a, b = ab
        base = self.base
        return jnp.column_stack(
            [base.n_func(x, a),
             base.d_n_func(x, a, v) + base.n_func(x, b)])

    @jax.jit(static_argnums=(0,))
    def n_func_adj(self, xv, pxv):
        x, v = xv[:, 0], xv[:, 1]
        base = self.base
        return jnp.array(
            [base.n_func_adj(x, pxv[:, 0]) + base.d_n_func_adj(x, v, pxv[:, 1]),
             base.n_func_adj(x, pxv[:, 1])])

    @jax.jit(static_argnums=(0,))
    def x_n_func_adj(self, xv, pp, mu):
        a, b = mu
        base = self.base
        return jax.grad(
            lambda xv: base.n_func_adj(xv[:, 0], pp[:, 0])*a \
            + base.d_n_func_adj(xv[:, 0], pp[:, 1], xv[:, 1])*a \
            + base.n_func_adj(xv[:, 0], pp[:, 1])*b)(xv)

    @jax.jit(static_argnums=(0,))
    def aff_proj(self, xv, omgdv):
        """rescale projection
        """
        return omgdv - self.n_func(xv, self.d_constraint(xv, omgdv))

    @jax.jit(static_argnums=(0,))
    def aff_proj_T(self, xv, omgdv):
        """rescale projection
        """
        return omgdv - self.d_constraint_adj(xv, self.n_func_adj(xv, omgdv))
