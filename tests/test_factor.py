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
    

