"""test basic functionalities of sphere
"""
from functools import partial

import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla
from jax import jvp, grad

from jmode.manifolds.stiefel import (OldStiefel, Stiefel)

from jmode.utils.utils import (grand, tv_mode_product, sym, asym, jdpolar, tdot, tTdot, tsym, ttrans)
from jmode.utils.random import RandomKey


jax.config.update("jax_enable_x64", True)


def cz(a):
    return jnp.max(jnp.abs(a))


def test_stiefel():
    key = RandomKey(0)
    key1 = jax.random.PRNGKey(0)
    
    n = 5
    d = 3
    alpha = jnp.array([1, .6])

    stf = OldStiefel((n, d), alpha)
    rstf = Stiefel((n, d), alpha)

    x, key1 = stf.rand_point(key1)
    x1 = rstf.rand_point(key)
   
    print(cz(x1.T@x1 - jnp.eye(d)))
    y = rstf.rand_point(key)

    v = rstf.rand_vec(key, x)
    print(cz(sym(x.T@v)))
    print(rstf.constraint(x))
    print(rstf.d_constraint(x, v))    
    
    omg = rstf.rand_ambient(key)
    omg1 = rstf.rand_ambient(key)

    print(rstf.d_constraint(omg, omg1))
    print(stf.d_constraint(omg, omg1))    

    # test proj
    va = rstf.rand_vec(key, x)
    vb = rstf.rand_vec(key, x)

    pomg = rstf.aff_proj(x, omg)
    print(rstf.d_constraint(x, pomg))
    print(rstf.aff_proj(x, pomg) - pomg)

    print(stf.d_aff_proj(x, v, omg) -
          jax.jvp(lambda x: stf.aff_proj(x, omg), (x,), (v,))[1])

    print(stf.d_aff_proj(x, v, omg) - rstf.d_aff_proj(x, v, omg))
    
    print(stf.aff_proj(x, omg) - rstf.aff_proj_T(x, omg))
    
    print(stf.inner_ambient(stf.d_aff_proj_T(x, v, omg), omg1) -
          jax.jvp(lambda x: stf.inner_ambient(stf.aff_proj(x, omg1), omg),
                  (x,), (v,))[1])

    print(jax.grad(lambda x: stf.inner_ambient(stf.aff_proj(x, omg), omg1))(x)
          - stf.x_aff_proj(x, omg, omg1))
                   
    print(jvp(lambda x: stf.inner(x, vb, vb), (x,), (va,))[1])
    print(2*stf.inner(x, vb,
                      jvp(lambda x: stf.aff_proj(x, vb), (x,), (va,))[1] + stf.gamma(x, va, vb)))

    cz(stf.x_aff_proj(x, omg, omg1) - rstf.x_aff_proj(x, omg, omg1))
    

    mu = key.randn((d, d))
    mu = sym(mu)
    dmu = key.randn((d, d))
    dmu = sym(dmu)
    
    print(jnp.sum(rstf.d_constraint(x, omg)*mu) - jnp.sum(rstf.d_constraint_adj(x, mu)*omg))
    
    print(jax.jvp(lambda x: rstf.n_func(x, mu), (x,), (va,))[1] - rstf.d_n_func(x, va, mu))
    print(jax.jvp(lambda x: rstf.n_func(x, mu), (x,), (va,))[1] - stf.d_n_func(x, va, mu))

    rstf.d_n_func_adj(x, va, omg)

    dymu = jnp.vstack([key.randn((n, d)), sym(key.randn((d, d)))])    
    dymu1 = jnp.vstack([key.randn((n, d)), sym(key.randn((d, d)))])
    

    print(jnp.sum(rstf.d_n_func(x, omg, mu)*omg1) - jnp.sum(rstf.x_n_func(x, omg1, mu)*omg))

    print(stf.x_n_func(x, omg, mu) - rstf.x_n_func(x, omg, mu))

    print(cz(jnp.vstack(rstf.kpp(x, mu, va, dmu))
             - jnp.vstack(stf.kpp(x, mu, va, dmu))))

    kidmu = rstf.kpp_inv(y, mu, dymu[:n, :], dymu[n:, :])
    print(cz(jnp.vstack(rstf.kpp(y, mu, kidmu[0], kidmu[1])) - dymu))

    print(jnp.sum(jnp.vstack(rstf.kpp_inv(y, mu, dymu1[:n, :], dymu1[n:, :]))*dymu) \
          - jnp.sum(jnp.vstack(rstf.kpp_inv_adj(y, mu, dymu[:n, :], dymu[n:, :]))*dymu1))

    print(jnp.sum(jnp.vstack(stf.kpp_inv(y, mu, dymu1[:n, :], dymu1[n:, :]))*dymu) \
          - jnp.sum(jnp.vstack(stf.kpp_inv_adj(y, mu, dymu[:n, :], dymu[n:, :]))*dymu1))
    

    
