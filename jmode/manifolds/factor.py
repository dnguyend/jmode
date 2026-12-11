"""Grassmann Factor
"""

from jax import jit, Array
import jax.numpy as jnp
import jax.numpy.linalg as jla

from ..utils.utils import (sym, sym2, asym, esqrtm, jpolar)
from ..utils.random import RandomKey
from .global_manifold import GlobalManifold


class Factor(GlobalManifold):
    """Stack an orthonormal loading frame above one row of factor coordinates.

    ``shape`` is ``(n + 1, p)`` for ``n`` characteristics and ``p`` factors.
    ``metric_pars`` supplies the three parameters of the factor metric.
    """
    def __init__(self, shape: tuple[int, int] | list[int], metric_pars: Array) -> None:
        self.shape = shape
        n1, p = shape
        self.coshape = (p, p)

        self.dim = (n1-p)*p
        self.metric_pars = metric_pars

    @classmethod
    @jit(static_argnums=0)
    def grass_transport(cls, x: Array, y: Array, v: Array) -> Array:
        """This is the actual parallel transport on grassmann
        """
        u, s, w = jla.svd(x.T@y)
        return (- x@u - y@w.T)@jnp.diag(1/(1+s))@w@(y.T@v) + v

    def name(self) -> str:
        return f"Factor Ft({self.shape})"

    @jit(static_argnums=0)
    def tangent_map(self, x: Array, par: Array) -> Array:
        """ par
        """
        alp0, alp1, alp2 = self.metric_pars
        n1, p = x.shape
        P = esqrtm(x[:p, :].T@x[:p, :])
        ret = alp2/alp1*x[:-1, :]@asym(par[-1:, :].T@x[-1:, :]) \
            + jnp.concatenate([- (x[:p, :]@jla.solve(P, x[p:-1, :].T))@par[:-1, :],
                               par[:-1, :] - (x[p:-1, :]@jla.solve(P + jnp.eye(p),
                                                                   x[p:-1, :].T))@par[:-1, :]],
                              axis=0)
        return jnp.concatenate([ret, par[-1:, :]], axis=0)

    @jit(static_argnums=(0,))
    def tproj(self, x: Array, omg: Array) -> Array:
        """ projection to tangent space
        """
        return omg - jnp.zeros(self.shape).at[:-1, :].set(x[:-1, :]@sym(x[:-1, :].T@omg[:-1, :]))

    @jit(static_argnums=(0,))
    def tproj_T(self, x: Array, omg: Array) -> Array:
        """ adjoint of tproj
        """
        return self.tproj(x, omg)

    @jit(static_argnums=(0,))
    def hproj(self, xf: Array, omg: Array) -> Array:
        """Project an ambient direction horizontally using the factor metric."""
        al0, al1, al2 = self.metric_pars
        
        b = xf[-1:, :]
        b2 = jnp.sum(b*b)
        x = xf[:-1, :]
        omgx = omg[:-1, :]
        omgb = omg[-1:, :]

        a = asym(x.T@omgx) + al2/(2*al1 + al2*b2)*(
            2*asym(b.T@omgb) - b.T@b@asym(x.T@omgx) - asym(x.T@omgx)@b.T@b)
        return jnp.concatenate([omgx - x@sym(x.T@omgx) - x@a,
                                omgb-b@a], axis=0)

    @jit(static_argnums=(0,))
    def hproj_T(self, xf: Array, omg: Array) -> Array:
        """Pull a cotangent back through the horizontal projector."""
        al0, al1, al2 = self.metric_pars

        b = xf[-1:, :]
        b2 = jnp.sum(b*b)
        x = xf[:-1, :]
        omgx = omg[:-1, :]
        omgb = omg[-1:, :]

        aT = asym(x.T@omgx) + 1/(2*al1 + al2*b2)*(
            - al2*(asym(x.T@omgx)@b.T@b
                   + b.T@b@asym(x.T@omgx))
            + 2*al1*asym(b.T@omgb))

        retx = omgx - x@sym(x.T@omgx) - x@aT
        retb = omgb - 2*al2/(2*al1 + al2*b2)*b@(asym(x.T@omgx) + asym(b.T@omgb))

        return jnp.concatenate([retx, retb], axis=0)

    @jit(static_argnums=(0,))
    def aff_proj(self, xf: Array, omg: Array) -> Array:
        return self.tproj(xf, omg)

    @jit(static_argnums=(0,))
    def aff_proj_T(self, xf: Array, omg: Array) -> Array:
        return self.tproj_T(xf, omg)

    @jit(static_argnums=(0,))
    def d_aff_proj(self, xf: Array, dx: Array, omg: Array) -> Array:
        return jnp.zeros_like(omg).at[:-1, :].set(
            - dx[:-1, :]@sym(xf[:-1, :].T@omg[:-1, :])
            - xf[:-1, :]@sym(dx[:-1, :].T@omg[:-1, :]))

    @jit(static_argnums=(0,))
    def x_aff_proj(self, xf: Array, pp: Array, omg: Array) -> Array:
        return jnp.zeros_like(omg).at[:-1, :].set(
            - pp[:-1, :]@sym(xf[:-1, :].T@omg[:-1, :])
            - omg[:-1, :]@sym(xf[:-1, :].T@pp[:-1, :]))

    @jit(static_argnums=(0,))
    def vproj(self, xf: Array, omg: Array) -> Array:
        al0, al1, al2 = self.metric_pars

        b = xf[-1:, :]
        b2 = jnp.sum(b*b)
        x = xf[:-1, :]
        omgx = omg[:-1, :]
        omgb = omg[-1:, :]
        # ff0 = asym(al1*x.T@omgx + al2*b.T@omgb)
        # a = 1/al1*(ff0 -al2/(2*al1 + al2*b2)*(b.T@b@ff0 + ff0@b.T@b))
        a = asym(x.T@omgx) + al2/(2*al1 + al2*b2)*(
            2*asym(b.T@omgb) - b.T@b@asym(x.T@omgx) - asym(x.T@omgx)@b.T@b)

        return xf@a

    def rand_vec(self, key: RandomKey, x: Array) -> Array:
        """random tangent vector
        """
        omg = key.randn(self.shape)
        return self.tproj(x, omg)

    def rand_vvec(self, key: RandomKey, x: Array) -> Array:
        """random tangent vector
        """
        a = asym(key.randn((self.shape[1], self.shape[1])))
        return x.at[:-1, :].set(x[:-1, :]@a).at[-1, :].set(-a@x[-1, :])

    def rand_hvec(self, key: RandomKey, xf: Array) -> Array:
        al0, al1, al2 = self.metric_pars
        omg = key.randn(self.shape)
        return jnp.zeros(self.shape).at[:-1, :].set(
            omg[:-1, :] - xf[:-1, :]@xf[:-1, :].T@omg[:-1, :] + al2/al1*xf[:-1, :]@asym(
                omg[-1, :][:, None]@xf[-1, :][None, :])).at[-1, :].set(omg[-1, :])

    def rand_point(self, key: RandomKey) -> Array:
        xt = self.rand_ambient(key)
        x, _ = jla.qr(xt[:-1, :])
        return xt.at[:-1, :].set(x)

    @jit(static_argnums=(0,))
    def d_hproj_hor(self, xf: Array, xif: Array, etaf: Array) -> Array:
        """ Both xif and etaf are horizontal vectors
        """
        al0, al1, al2 = self.metric_pars
        
        b = xf[-1:, :]
        b2 = jnp.sum(b*b)
        x = xf[:-1, :]
        etax = etaf[:-1, :]
        etab = etaf[-1:, :]

        xix = xif[:-1, :]
        xib = xif[-1:, :]
        bda = 0.5*al2**2*b2/al1/(2*al1 + al2*b2)*(jnp.sum(etab*b)*xib - jnp.sum(b*xib)*etab)\
            + 2*al1/(2*al1 + al2*b2)*b@asym(xix.T@etax) \
            \
            + al2/al1*b@asym(xib.T@etab)

        return - jnp.concatenate([x@(xix.T@etax
                                  + al2/al1/(2*al1 + al2*b2)*(
                                      + al2*(jnp.sum(etab*b)*asym(b.T@xib)
                                             - jnp.sum(b*xib)*asym(b.T@etab))\
                                      - al1*(b.T@b@asym(xix.T@etax) + asym(xix.T@etax)@b.T@b)
                                  ) \
                                  + al2/al1*asym(xib.T@etab)),
                                  bda]
                                 , axis=0)
    
    @jit(static_argnums=(0,))
    def n_func(self, y: Array, a: Array) -> Array:
        return jnp.zeros_like(y).at[:-1, :].set(0.5*y[:-1, :]@a)

    @jit(static_argnums=(0,))
    def n_func_adj(self, y: Array, pp: Array) -> Array:
        return 0.5*sym(y[:-1, :].T@pp[:-1, :])

    def constraint(self, y: Array) -> Array:
        return y[:-1, :].T@y[:-1, :] - jnp.eye(y.shape[1])

    @jit(static_argnums=(0,))
    def d_constraint(self, y: Array, xi: Array) -> Array:
        return sym2(y[:-1, :].T@xi[:-1, :])

    @jit(static_argnums=(0,))
    def d_constraint_adj(self, y: Array, a: Array) -> Array:
        return jnp.zeros_like(y).at[:-1, :].set(2*y[:-1, :]@a)

    @jit(static_argnums=(0,))
    def d_n_func(self, y: Array, xi: Array, a: Array) -> Array:
        return jnp.zeros_like(y).at[:-1, :].set(0.5*xi[:-1, :]@a)

    @jit(static_argnums=(0,))
    def x_n_func(self, y: Array, pp: Array, mu: Array) -> Array:
        return jnp.zeros_like(y).at[:-1, :].set(0.5*pp[:-1, :]@mu)

    @jit(static_argnums=(0,))
    def approx_nearest(self, q: Array) -> Array:
        """Retract the loading frame by polar decomposition and keep the last row."""
        return jnp.concatenate([jpolar(q[:-1, :]), q[-1:, :]])

    @jit(static_argnums=(0,))
    def d_approx_nearest(self, q: Array, dq: Array) -> tuple[Array, Array]:
        """Return the retracted factor state and its directional derivative."""
        ei, ev = jla.eigh(q[:-1, :].T@q[:-1, :])
        vsig = jnp.sqrt(ei)
        # sig = ev@(vsig[:, None]*ev.T)
        isig = ev@((1/vsig)[:, None]*ev.T)
        # print(q@sig)
        m = ev.T@(q[:-1, :].T@dq[:-1, :] + dq[:-1, :].T@q[:-1, :])@ev
        dsig = ev@(m/(vsig[:, None] + vsig[None, :]))@ev.T
        return jnp.concatenate([q[:-1, :]@isig, q[-1:, :]]), \
            dq.at[:-1, :].set(
                dq[:-1, :]@isig - q[:-1, :]@isig@dsig@isig)

    @jit(static_argnums=(0,))
    def d_approx_nearest_T(self, q: Array, pp: Array) -> Array:
        """Pull a cotangent back through the factor retraction."""
        ei, ev = jla.eigh(q[:-1, :].T@q[:-1, :])
        vsig = jnp.sqrt(ei)
        isig = ev@((1/vsig)[:, None]*ev.T)
        return jnp.concatenate(
            [pp[:-1:, ]@isig
             - q[:-1, :]@(ev@((ev.T@sym2(q[:-1, :].T@pp[:-1:, ])@ev) \
                              / (vsig[:, None] * vsig[None, :])/(vsig[:, None] + vsig[None, :]))@ev.T),
             pp[-1:, :]], axis=0)
    
    @jit(static_argnums=(0,))
    def d_hproj(self, xf: Array, xif: Array, omgf: Array) -> Array:
        al0, al1, al2 = self.metric_pars
        
        b = xf[-1:, :]
        b2 = jnp.sum(b*b)
        x = xf[:-1, :]
        omgx = omgf[:-1, :]
        omgb = omgf[-1:, :]

        xix = xif[:-1, :]
        xib = xif[-1:, :]

        a = asym(x.T@omgx) + al2/(2*al1 + al2*b2)*(
            2*asym(b.T@omgb) - b.T@b@asym(x.T@omgx) - asym(x.T@omgx)@b.T@b)
        da = asym(xix.T@omgx) - 2*al2**2*jnp.sum(b*xib)/(2*al1 + al2*b2)**2*(
            2*asym(b.T@omgb) - b.T@b@asym(x.T@omgx) - asym(x.T@omgx)@b.T@b) \
            + al2/(2*al1 + al2*b2)*(
                2*asym(xib.T@omgb)
                - xib.T@b@asym(x.T@omgx) - b.T@xib@asym(x.T@omgx) - b.T@b@asym(xix.T@omgx)
                - asym(xix.T@omgx)@b.T@b - asym(x.T@omgx)@xib.T@b - asym(x.T@omgx)@b.T@xib
            )

        return jnp.concatenate(
            [-xix@sym(x.T@omgx)-x@sym(xix.T@omgx)-xix@a-x@da,
             -xib@a-b@da], axis=0)

    @jit(static_argnums=(0,))
    def x_hproj(self, xf: Array, omgf: Array, zf: Array) -> Array:
        _, al1, al2 = self.metric_pars

        x, b = xf[:-1, :], xf[-1:, :]
        ox, ob = omgf[:-1, :], omgf[-1:, :]
        zx, zb = zf[:-1, :], zf[-1:, :]

        den = 2*al1 + al2*jnp.sum(b*b)
        k = al2/den

        S = sym(x.T @ ox)
        A = asym(x.T @ ox)
        B = b.T @ b

        C = 2*asym(b.T @ ob) - B@A - A@B
        a = A + k*C

        U = x.T @ zx
        T = -asym(U + b.T @ zb)
        P = T - k*(B@T + T@B)

        # Transpose contribution in xix
        gx = (
            -zx@(S + a).T
            - ox@sym(U)
            - ox@P
        )

        # Transpose contribution in xib
        gb = (
            -zb@a.T
            - 2*k*ob@T
            + 2*k*b@(T@A + A@T)
            - 2*al2**2/den**2*jnp.sum(C*T)*b
        )

        return jnp.concatenate([gx, gb], axis=0)
