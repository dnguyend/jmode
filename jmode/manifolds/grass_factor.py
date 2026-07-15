"""Grassmann Factor
"""
# from functools import partial


import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla
# from jax import jvp

from ..utils.utils import (grand, sym, sym2, asym, esqrtm, jpolar)
from .global_manifold import GlobalManifold

# from .global_manifold import GlobalManifold, MGlobalManifold


class GrassFactor(GlobalManifold):
    """Factor manifold
    """
    def __init__(self, shape, metric_pars):
        """ shape and two metric parameter alpha
        the first n rows is for beta
        the last is F
        """
        self.shape = shape
        n1, k = shape
        self.dim = (n1-k)*k
        self.metric_pars = metric_pars

    def name(self):
        return f"Factor Ft({self.shape})"

    def tangent_map(self, x, par):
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

    @jax.jit(static_argnums=(0,))
    def inner(self, x, a, b):
        al0, al1, al2 = self.metric_pars
        xx = x[:-1, :]
        return al0*jnp.sum(a[:-1, :]*b[:-1, :]) \
            + (al1-al0)*jnp.sum((xx.T@a[:-1, :])*(xx.T@b[:-1, :])) \
            + al2*jnp.sum(a[-1, :]*b[-1, :])

    @jax.jit(static_argnums=(0,))
    def g_metric(self, x, omg):
        al0, al1, al2 = self.metric_pars
        xx = x[:-1, :]
        omgx = omg[:-1, :]
        return omg.at[:-1, :].set(al0*omgx + (al1-al0)*xx@(xx.T@omgx)
                                  ).at[-1, :].set(omg[-1, :]*al2)

    @jax.jit(static_argnums=(0,))
    def inv_g_metric(self, x, omg):
        al0, al1, al2 = self.metric_pars
        xx = x[:-1, :]
        omgx = omg[:-1, :]

        return omg.at[:-1, :].set(
            1/al0*omgx + (1/al1-1/al0)*xx@(xx.T@omgx)
        ).at[-1, :].set(omg[-1, :]/al2)

    @jax.jit(static_argnums=(0,))
    def tproj(self, x, omg):
        """ Metric compatible projection
        """
        return omg - jnp.zeros(self.shape).at[:-1, :].set(x[:-1, :]@sym(x[:-1, :].T@omg[:-1, :]))

    @jax.jit(static_argnums=(0,))
    def hproj(self, xf, omg):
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

    def hproj_T(self, xf, omg):
        al0, al1, al2 = self.metric_pars

        b = xf[-1:, :]
        b2 = jnp.sum(b*b)
        x = xf[:-1, :]
        omgx = omg[:-1, :]
        omgb = omg[-1:, :]

        aT = asym(x.T@omgx) + 1/(2*al1 + al2*b2)*(
            - al2*(asym(x.T@omgx)@b.T@b + b.T@b@asym(x.T@omgx)) \
            + 2*al1*asym(b.T@omgb))

        retx = omgx - x@sym(x.T@omgx) - x@aT
        retb = omgb - 2*al2/(2*al1 + al2*b2)*b@(asym(x.T@omgx) + asym(b.T@omgb))

        return jnp.concatenate([retx, retb], axis=0)


    @jax.jit(static_argnums=(0,))
    def aff_proj(self, xf, omg):
        return self.hproj(xf, omg)

    @jax.jit(static_argnums=(0,))
    def aff_proj_T(self, xf, omg):
        return self.hproj_T(xf, omg)

    @jax.jit(static_argnums=(0,))
    def d_aff_proj(self, xf, dx, omg):
        return self.d_hproj(xf, dx, omg)

    def x_aff_proj(self, xf, pp, omg):
        al0, al1, al2 = self.metric_pars

        b = xf[-1:, :]
        b2 = jnp.sum(b*b)
        x = xf[:-1, :]
        omgx = omg[:-1, :]
        omgb = omg[-1:, :]

        ppx = pp[:-1, :]
        ppb = pp[-1:, :]

        a = asym(x.T@omgx) + al2/(2*al1 + al2*b2)*(
            2*asym(b.T@omgb) - b.T@b@asym(x.T@omgx) - asym(x.T@omgx)@b.T@b)
        B = (x.T@ppx + b.T@ppb)
        retx = - ppx@sym(omgx.T@x) \
            - omgx@sym(x.T@ppx) \
            + ppx@a \
            + omgx@asym(B) \
            - al2/(2*al1 + al2*b2)*omgx@asym(B@b.T@b + b.T@b@B)
        retb = ppb@a \
            - 2*al2**2*b/(2*al1 + al2*b2)**2*jnp.trace((
                2*asym(b.T@omgb) - b.T@b@asym(x.T@omgx) - asym(x.T@omgx)@b.T@b)@B) \
            + al2/(2*al1 + al2*b2)*(
                2*omgb@asym(B)
                - b@asym(x.T@omgx)@B
                - b@B@asym(x.T@omgx)                
                + b@B.T@asym(x.T@omgx)
                + b@asym(x.T@omgx)@B.T
            )
        return jnp.concatenate([retx, retb], axis=0)

    @jax.jit(static_argnums=(0,))
    def kpp_inv_adj(self, y, mu, dy, dmu):
        n, p = self.shape
        # y = ymu[:n, :]
        # mu = ymu[n:, :]
        # dy, dmu = dymu

        rm = dmu + self.n_func_adj(y, dy)        
        ry =  dy - self.d_constraint_adj(y, rm)
        
        return ry, rm
    

    def hproj111(self, xf, omg):
        v = xf[-1:, :].T
        v2 = jnp.sum(v*v)
        x = xf[:-1, :]
        omgx = omg[:-1, :]
        omgv = omg[-1:, :].T
        
        homgx = omgx - x@x.T@omgx \
            + 1/(2+v2)*x@asym(x.T@omgx)@v@v.T \
            + 1/(2+v2)*x@v@v.T@asym(x.T@omgx) \
            - 2/(2+v2)*x@asym(v@omgv.T)
        
        homgv = (2/(2+v2)*asym(x.T@omgx)@v \
                 + 1/(2+v2)*v@omgv.T@v
                 + 2/(v2+2)*omgv
                 ).T
        return jnp.concatenate([homgx, homgv], axis=0)

    def vproj(self, xf, omg):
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

    def _vproj111(self, xf, omg):
        v = xf[-1:, :].T
        v2 = jnp.sum(v*v)
        x = xf[:-1, :]
        omgx = omg[:-1, :]
        omgv = omg[-1:, :].T
        a = asym(x.T@omgx) \
            - 1/(2+v2)*asym(x.T@omgx)@v@v.T \
            - 1/(2+v2)*v@v.T@asym(x.T@omgx) \
            + 2/(2+v2)*asym(v@omgv.T)
        
        return jnp.concatenate([xf[:-1, :]@a, (-a@v.reshape(-1))[None, :]], axis=0)
    
    def rand_tvec(self, key, x):
        """random tangent vector
        """
        omg, key = grand(key, self.shape)
        return self.tproj(x, omg), key

    def rand_vvec(self, key, x):
        """random tangent vector
        """
        a, key = grand(key, (self.shape[1], self.shape[1]))
        a = asym(a)
        return x.at[:-1, :].set(x[:-1, :]@a).at[-1, :].set(-a@x[-1, :]), key

    def rand_hvec(self, key, xf):
        al0, al1, al2 = self.metric_pars
        omg, key = grand(key, self.shape)
        # a, key = grand(key, (self.shape[1], self.shape[1]))
        return jnp.zeros(self.shape).at[:-1, :].set(
            omg[:-1, :] - xf[:-1, :]@xf[:-1, :].T@omg[:-1, :] + al2/al1*xf[:-1, :]@asym(
                omg[-1, :][:, None]@xf[-1, :][None, :])).at[-1, :].set(omg[-1, :]), key

    def rand_ambient(self, key):
        """Random ambient vector.
        """
        return grand(key, self.shape)    

    def rand_point(self, key):
        xt, key = self.rand_ambient(key)
        x, _ = jla.qr(xt[:-1, :])
        return xt.at[:-1, :].set(x), key

    def d_hproj_hor(self, xf, xif, etaf):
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
        bda =  0.5*al2**2*b2/al1/(2*al1 + al2*b2)*(jnp.sum(etab*b)*xib - jnp.sum(b*xib)*etab)\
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
    

    @jax.jit(static_argnums=(0,))
    def dhproj111(self, xf, xi, eta):
        """ when all parameters are 111
        """
        v = xf[-1:, :].T
        v2 = jnp.sum(v*v)
        x = xf[:-1, :]
        etax = eta[:-1, :]
        etav = eta[-1:, :].T
        xix = xi[:-1, :]
        xiv = xi[-1:, :].T
        xivdotv = jnp.sum(xiv*v)
        etavdotv = jnp.sum(etav*v)
        
        hetax = 1/(v2+2)*x@(
            + asym(xix.T@etax)@v@v.T
            + v@v.T@asym(xix.T@etax)
            - (v2+2)*xix.T@etax
            - xivdotv*asym(etav@v.T)
            + (v2+2)*asym(etav@xiv.T)
            + etavdotv*asym(xiv@v.T)
            )
        
        hetav = 1/(2+v2)*(etavdotv*xiv-xivdotv*etav
                          + xix.T@etax@v - etax.T@xix@v).T
        
        return jnp.concatenate([hetax, hetav], axis=0)

    def gamma(self, xf, xif, etaf):
        al0, al1, al2 = self.metric_pars

        b = xf[-1:, :]
        b2 = jnp.sum(b*b)
        x = xf[:-1, :]
        etax = etaf[:-1, :]
        etab = etaf[-1:, :]

        xix = xif[:-1, :]
        xib = xif[-1:, :]
        
        def grass_proj(omg):
            return omg - x@(x.T@omg)

        ggx =  x@sym(xix.T@etax) \
            + (al0 - al1)/al0*grass_proj(xix@(etax.T@x) + etax@(xix.T@x))
        
        ggb = jnp.zeros_like(b)
        bda =  0.5*al2**2*b2/al1/(2*al1 + al2*b2)*(jnp.sum(etab*b)*xib - jnp.sum(b*xib)*etab)\
                + 2*al1/(2*al1 + al2*b2)*b@asym(xix.T@etax) \
                + al2/al1*b@asym(xib.T@etab)

        return jnp.concatenate([x@(xix.T@etax
                                  + al2/al1/(2*al1 + al2*b2)*(
                                      + al2*(jnp.sum(etab*b)*asym(b.T@xib)
                                             - jnp.sum(b*xib)*asym(b.T@etab))\
                                      - al1*(b.T@b@asym(xix.T@etax) + asym(xix.T@etax)@b.T@b)
                                  ) \
                                  + al2/al1*asym(xib.T@etab))
                                + al2/al1*(al0 - al1)/al0*grass_proj(
                                    xix@asym(b.T@etab) + etax@asym(b.T@xib)),
                                  bda], axis=0)

    @jax.jit(static_argnums=(0,))
    def n_func(self, y, a):
        return jnp.zeros_like(y).at[:-1, :].set(0.5*y[:-1, :]@a)

    @jax.jit(static_argnums=(0,))    
    def n_func_adj(self, y, pp):
        return 0.5*sym(y[:-1, :].T@pp[:-1, :])

    def constraint(self, y):        
        return y[:-1, :].T@y[:-1, :] - jnp.eye(y.shape[1])

    @jax.jit(static_argnums=(0,))    
    def d_constraint(self, y, xi):
        return sym2(y[:-1, :].T@xi[:-1, :])

    @jax.jit(static_argnums=(0,))
    def d_constraint_adj(self, y, a):
        return jnp.zeros_like(y).at[:-1, :].set(2*y[:-1, :]@a)

    @jax.jit(static_argnums=(0,))
    def d_n_func(self, y, xi, a):
        return jnp.zeros_like(y).at[:-1, :].set(0.5*xi[:-1, :]@a)

    @jax.jit(static_argnums=(0,))    
    def d_n_func_adj(self, y, pp, mu):
        return jnp.zeros_like(y).at[:-1, :].set(0.5*pp[:-1, :]@mu)

    def _retract(self, xf, vf):
        """ second order retraction, but simple
        """
        xf1 = xf + vf - 0.5*self.hproj(xf, self.gamma(xf, vf, vf))
        ei, ev = jla.eigh(xf1[:-1, :].T@xf1[:-1, :])
        return jnp.concatenate(
            [xf1[:-1, :]@ev@((1/jnp.sqrt(ei))[:, None]*ev.T),
             xf1[-1:, :]], axis=0)

    def approx_nearest(self, q):
        """approximate nearest point
        """
        return jnp.concatenate([jpolar(q[:-1, :]), q[-1:, :]])

    def d_approx_nearest(self, q, dq):
        """ derivative of approx_nearest
        """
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

    def d_approx_nearest_T(self, q, pp):
        """ derivative of approx_nearest
        """
        ei, ev = jla.eigh(q[:-1, :].T@q[:-1, :])
        vsig = jnp.sqrt(ei)
        isig = ev@((1/vsig)[:, None]*ev.T)
        return jnp.concatenate(
            [pp[:-1:, ]@isig
             - q[:-1, :]@(ev@((ev.T@sym2(q[:-1, :].T@pp[:-1:, ])@ev) \
                              / (vsig[:, None] * vsig[None, :])/(vsig[:, None] + vsig[None, :]))@ev.T),
             pp[-1:, :]], axis=0)
    

    def d_hproj(self, xf, xif, omgf):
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
