"""Closed chains with fixed adjacent-node distances and their tangent bundles."""
# from functools import partial

from collections.abc import Callable
import math

import jax
import jax.numpy as jnp
from jax import Array

from ..utils.random import RandomKey
from ..utils.utils import (cyclic_solve)
from .global_manifold import GlobalManifold


_DEFAULT_MAX_SAMPLE_ATTEMPTS = 4096


def _sample_feasible(draw: Callable[[], Array], constraint: Callable[[Array], Array],
                     tol: float, max_attempts: int) -> Array:
    if not math.isfinite(tol) or tol < 0:
        raise ValueError("tol must be finite and nonnegative")
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")

    best_residual = math.inf
    for _ in range(max_attempts):
        candidate = draw()
        residual = float(jnp.max(jnp.abs(constraint(candidate))))
        if residual <= tol:
            return candidate
        best_residual = min(best_residual, residual)

    raise RuntimeError(
        f"Could not sample a feasible linkage in {max_attempts} attempts. "
        f"Best maximum absolute constraint residual was {best_residual:.6g} "
        f"with tolerance {tol:.6g}."
    )


class CircularLinkage(GlobalManifold):
    """A closed chain with one 3D node per column of ``base_point``.

    The base configuration sets the squared lengths of the ring edges.
    Supply one positive mass per node for the position projector.
    """

    def __init__(self, base_point, mass):
        self._base_point = base_point
        self.distances = self._calc_dist(base_point)
        self.mass = mass
        n = self.distances.shape[0]
        self.shape = (3, n)
        self.coshape = (n,)
        self.dim = 2 * n

    def _calc_dist(self, x):
        return jnp.append(
            jnp.sum((x[:, :-1] - x[:, 1:])**2, axis=0),
            jnp.sum((x[:, -1] - x[:, 0])**2))

    def name(self):
        return f"CircularLinkage({self.shape})"

    def aff_proj(self, x, omg):
        """Project a displacement using the mass-weighted edge constraints."""
        m = self.mass
        bc = self.cmc_bc(x)
        return omg - 1/m*self.d_constraint_adj(x, cyclic_solve(bc, self.d_constraint(x, omg)))

    @jax.jit(static_argnums=(0,))
    def n_func(self, y, a):
        return 1/self.mass*self.d_constraint_adj(
            y, cyclic_solve(self.cmc_bc(y), a))

    @jax.jit(static_argnums=(0,))
    def n_func_adj(self, y, pp):
        return cyclic_solve(self.cmc_bc(y), self.d_constraint(y, 1/self.mass*pp))

    @jax.jit(static_argnums=(0,))
    def d_n_func_adj(self, y, xi, pp):
        bc = self.cmc_bc(y)
        return - cyclic_solve(bc, self.d_cm1c_mult(y, xi, cyclic_solve(bc, self.d_constraint(y, 1/self.mass*pp)))) \
            + cyclic_solve(bc, self.hess_constraint(y, xi, 1/self.mass*pp))

    def constraint(self, x):
        """Return the squared-edge residuals in cyclic order."""
        return self._calc_dist(x) - self.distances

    @jax.jit(static_argnums=(0,))
    def d_constraint(self, x, xi):
        return jnp.append(
            jnp.sum(2*(x[:, :-1] - x[:, 1:])*(xi[:, :-1] - xi[:, 1:]), axis=0),
            jnp.sum(2*(x[:, -1] - x[:, 0])*(xi[:, -1] - xi[:, 0])))

    def dd_constraint_adj(self, x, xi, a):
        ret = jnp.zeros_like(x)
        ret = ret.at[:, 1:-1].set(2*(xi[:, 1:-1] - xi[:, 2:])*a[1:-1]
                                  - 2*(xi[:, :-2] - xi[:, 1:-1])*a[:-2])
        ret = ret.at[:, -1].set(
            2*(xi[:, -1] - xi[:, 0])*a[-1] - 2*(xi[:, -2] - xi[:, -1])*a[-2])
        return ret.at[:, 0].set(
            2*(xi[:, 0] - xi[:, 1])*a[0]
            - 2*(xi[:, -1] - xi[:, 0])*a[-1])

    def hess_constraint(self, x, xi, omg):
        return jnp.append(
            jnp.sum(2*(xi[:, :-1] - xi[:, 1:])*(omg[:, :-1] - omg[:, 1:]), axis=0),
            jnp.sum(2*(xi[:, -1] - xi[:, 0])*(omg[:, -1] - omg[:, 0])))

    @jax.jit(static_argnums=(0,))
    def d_constraint_adj(self, x, a):
        ret = jnp.zeros_like(x)
        ret = ret.at[:, 1:-1].set(2*(x[:, 1:-1] - x[:, 2:])*a[1:-1]
                                  - 2*(x[:, :-2] - x[:, 1:-1])*a[:-2])
        ret = ret.at[:, -1].set(
            2*(x[:, -1] - x[:, 0])*a[-1] - 2*(x[:, -2] - x[:, -1])*a[-2])
        return ret.at[:, 0].set(
            2*(x[:, 0] - x[:, 1])*a[0]
            - 2*(x[:, -1] - x[:, 0])*a[-1])

    @jax.jit(static_argnums=(0,))
    def cmc_bc(self, x):
        m = self.mass
        diff = x - jnp.roll(x, -1, axis=1)
        return jnp.column_stack([
            4*(1/jnp.roll(m, -1)+1/m)*jnp.sum(diff**2, axis=0),
            -4.0*jnp.sum(diff*jnp.roll(diff, -1, axis=1), axis=0)/jnp.roll(m, -1)])
    
    @jax.jit(static_argnums=(0,))
    def cm1c_mult(self, x, mu):
        m = self.mass
        diff = x - jnp.roll(x, -1, axis=1)

        diag = 4.0 * (1.0 / jnp.roll(m, -1) + 1.0 / m) * jnp.sum(diff**2, axis=0)
        off = -4.0 * jnp.sum(diff * jnp.roll(diff, 1, axis=1), axis=0) / m

        return diag * mu + jnp.roll(off*mu, -1) + off*jnp.roll(mu, 1)

    @jax.jit(static_argnums=(0,))
    def d_cm1c_mult(self, x, dx, mu):
        m = self.mass
        diff = x - jnp.roll(x, -1, axis=1)
        ddiff = dx - jnp.roll(dx, -1, axis=1)        

        ddiag = 8.0 * (1.0 / jnp.roll(m, -1) + 1.0 / m) * jnp.sum(diff*ddiff, axis=0)
        doff = -4.0 * jnp.sum(ddiff * jnp.roll(diff, 1, axis=1)
                              + diff * jnp.roll(ddiff, 1, axis=1)
                              , axis=0) / m

        return ddiag * mu + jnp.roll(doff*mu, -1) + doff*jnp.roll(mu, 1)
    
    @jax.jit(static_argnums=(0,))
    def cm1c_v1_v2_grad(self, x, v1, v2):
        """
        Explicitly computes

            grad_x [v1.T @ cm1c(m, x) @ v2]

        where:
            x  : (n1, n2)
            m  : (n2,)
            v1 : (n2,)
            v2 : (n2,)

        Returns:
            gradient with shape (n1, n2)
        """
        m = self.mass
        # d_j = x_j - x_{j+1}, cyclically
        d = x - jnp.roll(x, -1, axis=1)

        # a_j appearing in the diagonal
        a = 1.0 / jnp.roll(m, -1) + 1.0 / m

        # v1_j * v2_j
        q = v1 * v2

        # coefficient of the off-diagonal element associated
        # with the edge (j-1,j)
        r = jnp.roll(v1, 1) * v2 + v1 * jnp.roll(v2, 1)

        # derivative with respect to d_j
        h = (
            8.0 * a[None, :] * q[None, :] * d
            - 4.0 * (r / m)[None, :] * jnp.roll(d, 1, axis=1)
            - 4.0 * jnp.roll(r / m, -1)[None, :] * jnp.roll(d, -1, axis=1)
        )

        # d_j = x_j - x_{j+1}
        # => grad_x[j] = h_j - h_{j-1}
        return h - jnp.roll(h, 1, axis=1)

    @jax.jit(static_argnums=(0,))
    def x_dd_constraint(self, x, omg, mu):
        edge = 2.0 * (omg - jnp.roll(omg, -1, axis=1)) * mu[None, :]
        return edge - jnp.roll(edge, 1, axis=1)

    @jax.jit(static_argnums=(0,))
    def d_n_func(self, y, xi, a):
        return jax.jvp(lambda y: self.n_func(y, a), (y,), (xi,))[1]

    @jax.jit(static_argnums=(0,))
    def x_n_func_adj(self, y, pp, mu):
        """ jax.grad(lambda y: self.inner_ambient(self.n_func(y, mu), pp))(y)
        """
        m = self.mass
        bc = self.cmc_bc(y)
        ctbcmu = cyclic_solve(bc, mu)
        ctdcon = cyclic_solve(bc, self.d_constraint(y, 1/m*pp))

        return - self.cm1c_v1_v2_grad(y, ctbcmu, ctdcon) \
            + self.x_dd_constraint(y, 1/self.mass*pp, ctbcmu)

    @jax.jit(static_argnums=(0,))
    def aff_proj_T(self, x, omg):
        """Apply the ambient transpose of the mass-weighted projector."""
        m = self.mass
        bc = self.cmc_bc(x)
        return omg - self.d_constraint_adj(x, cyclic_solve(bc, self.d_constraint(x, 1/m*omg)))

    @jax.jit(static_argnums=(0,))
    def d_aff_proj(self, x, dx, omg):
        """
        jax.jvp(lambda x: self.aff_proj(x, omg), (x,), (dx,))[1]        
        """
        m = self.mass
        bc = self.cmc_bc(x)
        ctdc = cyclic_solve(bc, self.d_constraint(x, omg))
        return - 1/m*self.dd_constraint_adj(x, dx, ctdc) \
            + 1/m*self.d_constraint_adj(x, cyclic_solve(
                bc, self.d_cm1c_mult(x, dx, ctdc))) \
            - 1/m*self.d_constraint_adj(
                x, cyclic_solve(bc, self.hess_constraint(x, dx, omg)))

    @jax.jit(static_argnums=(0,))
    def d_aff_proj_T(self, x, dx, omg):
        """
        """
        return jax.jvp(lambda x: self.aff_proj_T(x, omg), (x,), (dx,))[1]

    @jax.jit(static_argnums=(0,))
    def x_aff_proj(self, x, pp, omg):
        """ jax.grad(lambda x: self.inner_ambient(self.aff_proj(x, omg), pp))(x)
        """
        m = self.mass
        bc = self.cmc_bc(x)
        
        ctdc = cyclic_solve(bc, self.d_constraint(x, omg))
        ct1mpp = cyclic_solve(bc, self.d_constraint(x, 1/m*pp))
        return - self.x_dd_constraint(x, 1/m*pp, ctdc) \
            + self.cm1c_v1_v2_grad(x, ctdc, ct1mpp) \
            - self.x_dd_constraint(x,  omg, ct1mpp)

    def _draw_position(self, key: RandomKey, explore: float) -> Array:
        return self.approx_nearest(self._base_point + explore * self.rand_ambient(key))

    def rand_point(self, key: RandomKey, tol: float = 1e-9, explore: float = .5,
                   *, max_attempts: int = _DEFAULT_MAX_SAMPLE_ATTEMPTS) -> Array:
        """Sample a position with maximum absolute squared-edge residual at most tol.

        Raise RuntimeError if no draw meets tol within max_attempts.
        """
        return _sample_feasible(lambda: self._draw_position(key, explore),
                                self.constraint, tol, max_attempts)

    def rand_vec(self, key, x):
        vec = self.rand_ambient(key)
        return self.aff_proj(x, vec)

    @jax.jit(static_argnums=(0, 2))
    def approx_nearest(self, q, n_iter=10):
        """ find point on the manifold that
        is nearest to q, same order as the nearest point
        
        system x - N(x) - q = 0
        C(x) = 0
        There is a quasi Newton move
        """
        y = q[...]
        mu = jnp.zeros(y.shape[1], dtype=y.dtype)
        
        for i in range(n_iter):
            ff0 = y - self.n_func(y, mu) - q
            ff1 = self.constraint(y)
            step1 = ff1 - self.d_constraint(y, ff0)
            step0 = ff0 + self.n_func(y, step1)
            y -= step0
            mu -= step1
        return y
        
    
class TangentCircularLinkage(GlobalManifold):
    """Stack the positions and velocities of a closed chain in six rows.

    The two constraint rows check the squared edge lengths and their time
    derivatives. Access the position manifold as ``base``.
    """
    def __init__(self, base_point, mass):
        self.base = CircularLinkage(base_point, mass)
        d, n = self.base.shape
        self.shape = (2 * d, n)
        self.coshape = (2, n)
        self.dim = 2 * self.base.dim

    def name(self):
        return f"TangentBundleCircularLinkage({self.shape})"

    def rand_point(self, key: RandomKey, tol: float = 1e-9, explore: float = .5,
                   *, max_attempts: int = _DEFAULT_MAX_SAMPLE_ATTEMPTS) -> Array:
        """Sample a position and velocity with both constraint residuals within tol.

        Raise RuntimeError if no draw meets tol within max_attempts.
        """
        def draw():
            x = self.base._draw_position(key, explore)
            v = self.base.rand_vec(key, x)
            return jnp.concatenate([x, v], axis=0)

        return _sample_feasible(draw, self.constraint, tol, max_attempts)

    def rand_vec(self, key, x):
        """random tangent vector
        """
        omg = self.rand_ambient(key)
        return self.aff_proj(x, omg)

    @jax.jit(static_argnums=(0,))
    def constraint(self, xv):
        """Return the position residual and the velocity tangency residual."""
        d = self.base.shape[0]
        return jnp.array([self.base.constraint(xv[:d, :]),
                          self.base.d_constraint(xv[:d, :], xv[d:, :])])

    @jax.jit(static_argnums=(0,))
    def d_constraint(self, xv, vdv):
        d = self.base.shape[0]
        return jnp.array([self.base.d_constraint(xv[:d, :], vdv[:d, :]),
                          self.base.hess_constraint(xv[:d, :], vdv[:d, :], xv[d:, :])
                          + self.base.d_constraint(xv[:d, :], vdv[d:, :])
                          ])

    @jax.jit(static_argnums=(0,))
    def d_constraint_adj(self, xv, ab):
        """ gradient of constraint
        """
        d = self.base.shape[0]

        return jnp.vstack(
            [self.base.d_constraint_adj(xv[:d, :], ab[0, :])
             + self.base.x_dd_constraint(xv[:d, :], xv[d:, :], ab[1, :]),
             self.base.d_constraint_adj(xv[:d, :], ab[1, :])
             ])

    @jax.jit(static_argnums=(0,))
    def n_func(self, xv, ab):
        x, v = jnp.vsplit(xv, 2)
        base = self.base
        return jnp.vstack(
            [base.n_func(x, ab[0, :]),
             base.d_n_func(x, v, ab[0, :]) + base.n_func(x, ab[1, :])])

    @jax.jit(static_argnums=(0,))
    def n_func_adj(self, xv, pxv):
        x, v = jnp.vsplit(xv, 2)
        px, pv = jnp.vsplit(pxv, 2)
        base = self.base
        return jnp.vstack(
            [base.n_func_adj(x, px) + base.d_n_func_adj(x, v, pv),
             base.n_func_adj(x, pv)])

    @jax.jit(static_argnums=(0,))
    def x_n_func_adj(self, xv, pxv, muxv):
        x, v = jnp.vsplit(xv, 2)
        px, pv = jnp.vsplit(pxv, 2)
        # mux, muv = jnp.vsplit(muxv, 2)
        d = x.shape[0]
        base = self.base
        return jnp.vstack(
            [jax.grad(lambda x: self.inner_ambient(base.d_n_func(x, v, muxv[0, :]), pv))(x)
             + base.x_n_func_adj(x, px, muxv[0, :])
             + base.x_n_func_adj(x, pv, muxv[1, :]),
             base.x_n_func_adj(x, pv, muxv[0, :])])
            
    @jax.jit(static_argnums=(0,))
    def aff_proj(self, xv, omgdv):
        """Project an ambient direction onto the tangent-bundle constraints."""
        return omgdv - self.n_func(xv, self.d_constraint(xv, omgdv))

    @jax.jit(static_argnums=(0,))
    def aff_proj_T(self, xv, omgdv):
        """Apply the ambient transpose of the tangent-bundle projector."""
        return omgdv - self.d_constraint_adj(xv, self.n_func_adj(xv, omgdv))

    @jax.jit(static_argnums=(0,))
    def x_aff_proj(self, xv, ppv, omgv):
        # ret = jax.grad(lambda xv: - jnp.sum(self.n_func(xv, self.d_constraint(xv, omgv))*ppv))(xv)
        nppv = self.n_func_adj(xv, ppv)
        return - self.x_n_func_adj(xv, ppv, self.d_constraint(xv, omgv)) \
            - jax.grad(lambda xv: jnp.sum(self.d_constraint(xv, omgv)*nppv))(xv)
