import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla
from jax import random, jvp, grad

from jmode.utils.utils import (grand, tdot, complement_basis_for_vector,
                               tTdot, esqrtm)

from jmode.utils.random import RandomKey

from jmode.manifolds.factor import Factor


from jmode.utils.utils import (grand, sym, asym, jpolar, jdpolar,
                               tdot, tTdot, ttrans, tsym, tasym)

#from malliavin.manifolds.global_manifold import GlobalManifold, MGlobalManifold


jax.config.update("jax_enable_x64", True)


def cz(a):
    return jnp.max(jnp.abs(a))


def testFactor():
    n = 5
    p = 3
    key = RandomKey(0)
    metric_pars = jnp.array([1.1, 2.2, 1.3])

    ftm = Factor((n+1, p), metric_pars)
    
    xf = ftm.rand_point(key)
    tvf = ftm.rand_vec(key, xf)
    vvf = ftm.rand_vvec(key, xf)
    af = asym(key.randn((p, p)))
    
    omg = key.randn(ftm.shape)
    omg1 = key.randn(ftm.shape)

    print(cz(sym(xf[:-1, :].T@ftm.aff_proj(xf, omg)[:-1, :])))
    
    qq = key.randn((p, p))
    qq, _ = jla.qr(qq)

    aa = asym(key.randn((p, p)))
    vv = xf@aa

    hvf2 = ftm.rand_hvec(key, xf)
    print(sym(xf[:-1, :].T@hvf2[:-1, :]))
    
    xif = ftm.rand_vec(key, xf)
    etaf = ftm.rand_vec(key, xf)

    print(cz(ftm.d_aff_proj(xf, omg, omg1)
             - jax.jvp(lambda xf: ftm.aff_proj(xf, omg1), (xf,), (omg,))[1]))

    print(jnp.trace(ftm.aff_proj_T(xf, omg1)@omg.T))
    print(jnp.trace(ftm.aff_proj(xf, omg)@omg1.T))

    val1 = jax.jvp(lambda xf: jnp.trace(ftm.hproj(xf, omg)@omg1.T), (xf,), (xif,))[1]
    val1a = jnp.trace(ftm.d_hproj(xf, xif, omg)@omg1.T)
    print(val1 - val1a)
    print(val1)

    val1 = jax.jvp(lambda xf: jnp.trace(ftm.aff_proj(xf, omg)@omg1.T), (xf,), (xif,))[1]
    val1a = jnp.trace(ftm.d_aff_proj(xf, xif, omg)@omg1.T)
    print(val1 - val1a)
    print(val1)
    print(jnp.trace(xif.T@ftm.x_aff_proj(xf, omg1, omg)))
    
    # @jit(static_argnums=(0,))
    def gamma_prefactor(self, xf, xif, etaf):
        """Christoffel function
        """
        b = xf[-1:, :]
        b2 = jnp.sum(b*b)
        x = xf[:-1, :]
        
        etax = etaf[:-1, :]
        etab = etaf[-1:, :]

        xix = xif[:-1, :]
        xib = xif[-1:, :]

        def grass_proj(omg):
            return omg - x@(x.T@omg)

        al = self.metric_pars
        return jnp.vstack(
            [x@sym(xix.T@etax) \
             + (al[0] - al[1])/al[0]*grass_proj(xix@(etax.T@x) + etax@(xix.T@x)),
             jnp.zeros_like(b)])

    from jax.scipy.linalg import expm
    # @jit(static_argnums=(0,))
    def geodesics(self, xf, etaf, t):
        """ Geodesics, the formula involves matrices of size 2d

        Parameters
        ----------
        x    : a manifold point
        eta  : tangent vector
        
        Returns
        ----------
        gamma(1), where gamma(t) is the geodesics at Y in direction eta

        """
        b = xf[-1:, :]
        # b2 = jnp.sum(b*b)
        x = xf[:-1, :]

        etax = etaf[:-1, :]
        etab = etaf[-1:, :]

        p = etax.shape[1]
        K = etax - x @ (x.T @ etax)
        xp, R = jla.qr(K)
        alf = self.metric_pars[1]/self.metric_pars[0]
        A = x.T @ etax
        M = jnp.block([
            [2*alf*A, -R.T],
            [R, jnp.zeros((p, p))]])
        return jnp.vstack(
            [jnp.hstack([x, xp]) @ expm(t*M)[:, :p] @ expm(t*(1-2*alf)*A),
             b+etab*t])

    # verify
    xft = geodesics(ftm, xf, xif, 1.2)
    xdot = jax.jvp(lambda t: geodesics(ftm, xf, xif, t), (1.2,), (1.,))[1]
    xddot = jax.jvp(lambda t: jax.jvp(lambda t: geodesics(ftm, xf, xif, t), (t,), (1.,))[1], (1.2,), (1.,))[1]
    print(xddot + gamma_prefactor(ftm, xft, xdot, xdot))


    def stf_geodesics(self, x, eta, t):
        """ 
        """
        p = eta.shape[1]
        K = eta - x @ (x.T @ eta)
        xp, R = jla.qr(K)
        alf = self.metric_pars[1]/self.metric_pars[0]
        A = x.T @ eta
        M = jnp.block([
            [2*alf*A, -R.T],
            [R, jnp.zeros((p, p))]])
        return jnp.hstack([x, xp]) @ expm(t*M)[:, :p] @ expm(t*(1-2*alf)*A)
    
    t = 1.2
    xperp = jnp.array(null_space(xf[:-1, :].T))
    ab = jnp.hstack([xf[:-1, :], xperp]).T@xif[:-1, :]

    def geodesic2(self, x, xperp, eta, t):
        n, p = x.shape
        alf = self.metric_pars[1]/self.metric_pars[0]
        U = jnp.hstack([x, xperp])
        ab = U.T@eta
        A = ab[:p, :]
        B = ab[p:, :]
        Inp = jnp.zeros((n, p)).at[:p, :].set(jnp.eye(p))
        print(Inp)
        
        val1 = stf_geodesics(ftm, Inp, ab, t)
        Xab = jnp.block([[2*alf*A, -B.T],
                         [B, jnp.zeros((n-p, n-p))]])
        val1a = stf_geodesics(ftm, x, eta, t)
        
        val2a = U@expm(t*Xab)@Inp@expm(t*(1-2*alf)*A)
        dval2a = jax.jvp(lambda t: U@expm(t*Xab)@Inp@expm(t*(1-2*alf)*A),
                         (t,), (1.,))[1]
        dval2b = (U@Xab@U.T@val2a + (1-2*alf)*val2a@A)
        dval2b = (2*(alf-1)*x@A@x.T + eta@x.T - x@eta.T)@val2a + (1-2*alf)*val2a@A
   
        print(dval2a - dval2b)
        
    geodesic2(ftm, xf[:-1, :], xperp, xif[:-1, :], t)
    
    def geodesics2(self, xf, etaf, t):
        """ Geodesics, the formula involves matrices of size 2d

        Parameters
        ----------
        x    : a manifold point
        eta  : tangent vector
        
        Returns
        ----------
        gamma(1), where gamma(t) is the geodesics at Y in direction eta

        """
        b = xf[-1:, :]
        # b2 = jnp.sum(b*b)
        x = xf[:-1, :]

        etax = etaf[:-1, :]
        etab = etaf[-1:, :]

        p = etax.shape[1]
        K = etax - x @ (x.T @ etax)
        xp, R = jla.qr(K)
        alf = self.metric_pars[1]/self.metric_pars[0]
        A = x.T @ etax
        M = jnp.block([
            [2*alf*A, -R.T],
            [R, jnp.zeros((p, p))]])
        return jnp.vstack(
            [jnp.hstack([x, xp]) @ expm(t*M)[:, :p] @ expm(t*(1-2*alf)*A),
             b+etab*t])

    def geovector_field(self, xf, xf0, etaf0):
        alf = self.metric_pars[1]/self.metric_pars[0]
        x = xf[:-1, :]

        x0 = xf0[:-1, :]
        eta0 = etaf0[:-1, :]
        etab0 = etaf0[-1, :]

        return self.tproj(
            xf,
            jnp.vstack(
                [(2*(alf-1)*x0@x0.T@eta0@x0.T + eta0@x0.T - x0@eta0.T)@x
                 + (1-2*alf)*x@x0.T@eta0,
                 etab0]))

    print(geovector_field(ftm, xft, xf, xif) - xdot)
    

    def geodesics_dt(self, xf, etaf, t):
        x = xf[:-1, :]
        etax = etaf[:-1, :]
        etab = etaf[-1:, :]

        p = etax.shape[1]
        A = x.T @ etax
        K = etax - x @ A
        xp, R = jla.qr(K)

        alf = self.metric_pars[1] / self.metric_pars[0]
        M = jnp.block([
            [2 * alf * A, -R.T],
            [R, jnp.zeros((p, p), dtype=x.dtype)],
        ])
        B = (1 - 2 * alf) * A

        velocity = (
            jnp.concatenate([x, xp], axis=1)
            @ expm(t * M)
            @ jnp.vstack([A, R])
            @ expm(t * B)
        )
        return jnp.vstack([velocity, etab])
