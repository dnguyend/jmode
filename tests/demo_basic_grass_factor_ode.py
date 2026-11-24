from functools import partial


import jax

import jax.numpy as jnp
import jax.numpy.linalg as jla
from jax import random, jvp, grad
import jaxopt
# import optax


from jmode.utils.utils import (grand, sym, unvec_skew, sym2)
from jmode.utils.random import RandomKey


from jmode.manifolds.grass_factor import GrassFactor


from jmode.optimizer.optimizer import riemannian_steepest_descent


from jmode.models.mid_point import MidPoint


from jmode.models.basic_grass_factor_ode import (
    ParametrizedGrassFactorODEBasicTest)

jax.config.update("jax_enable_x64", True)


def cz(a):
    return jnp.max(jnp.abs(a))


def vech(mat):
    p = mat.shape[0]
    rows, cols = jnp.triu_indices(p, 0)
    ret = mat.take(rows*p+cols)
    return ret


def unvech(v, p):
    sqrt2 = jnp.sqrt(2.)

    mu = jnp.zeros((p, p))
    mu = mu.at[jnp.triu_indices(p)].set(v/jnp.sqrt(2))
    mu = mu.at[jnp.diag_indices(p)].set(
        mu[jnp.diag_indices(p)]/sqrt2)

    return mu + mu.T


def jax_FG2(t, x, alp, amat):
    return jnp.sum(x*jnp.einsum('ij,jl->il', amat, x), axis=(0, 1)) + jnp.sum((x@x.T)**3), \
        jnp.einsum('ij,jl->il', amat+amat.T, x) + 6*(x@x.T)**2@x, jnp.zeros_like(alp)


@jax.jit
def jax_FG3(t, x, alp, amat):
    n_p = x.reshape(-1).shape[0]
    alpm = alp[:n_p].reshape(x.shape)
    return jnp.sum(x*jnp.einsum('ij,jl->il', amat, x), axis=(0, 1)) + jnp.sum((alpm.T@x@x.T@alpm)**3), \
        jnp.einsum('ij,jl->il', amat+amat.T, x) + 6*alpm@(alpm.T@x@x.T@alpm)**2@alpm.T@x, \
        jnp.zeros_like(alp).at[:n_p].set((6*x@x.T@alpm@(alpm.T@x@x.T@alpm)**2).reshape(-1))


@jax.jit
def jax_gG3(t, x, alp, amatg):
    n_p = x.reshape(-1).shape[0]
    alpm1 = alp[1:n_p+1].reshape(x.shape)

    return jnp.sum(x*jnp.einsum('ij,jl->il', amatg, x), axis=(0, 1)) \
        + t*jnp.sum((alpm1.T@x@x.T@alpm1)**3), \
        jnp.einsum('ij,jl->il', amatg+amatg.T, x) + 6*t*alpm1@(alpm1.T@x@x.T@alpm1)**2@alpm1.T@x, \
        jnp.zeros_like(alp).at[1:n_p+1].set((t*(6*x@x.T@alpm1@(alpm1.T@x@x.T@alpm1)**2)).reshape(-1))


@jax.jit
def dFG3(t, x, alp, dx, dalp, amat):
    n_p = x.reshape(-1).shape[0]
    alpm = alp[:n_p].reshape(x.shape)
    dalpm = dalp[:n_p].reshape(x.shape)

    return jnp.sum(x*jnp.einsum('ij,jl->il', amat, x), axis=(0, 1))  + jnp.sum((alpm.T@x@x.T@alpm)**3), \
        jnp.sum(dx*jnp.einsum('ij,jl->il', amat+amat.T, x), axis=(0, 1)) \
        + 6*jnp.sum((alpm.T@x@x.T@alpm)**2*(alpm.T@dx@x.T@alpm)),\
        6*jnp.sum((alpm.T@x@x.T@alpm)**2*(alpm.T@x@x.T@dalpm), axis=(0, 1))


@jax.jit
def dgG3(t, x, alp, dx, dalp, amatg):
    n_p = x.reshape(-1).shape[0]
    alpm1 = alp[1:n_p+1].reshape(x.shape)
    dalpm1 = dalp[1:n_p+1].reshape(x.shape)

    return jnp.sum((x@x.T)*jnp.einsum('ij,jl->il', amatg, x@x.T) + t*jnp.sum((alpm1.T@x@x.T@alpm1)**3), axis=(0, 1)), \
        jnp.sum(dx*jnp.einsum('ij,jl->il', amatg+amatg.T, x), axis=(0, 1)) \
        + t*6*jnp.sum((alpm1.T@x@x.T@alpm1)**2*(alpm1.T@dx@x.T@alpm1)),\
        6*t*jnp.sum((alpm1.T@x@x.T@alpm1)**2*(alpm1.T@x@x.T@dalpm1), axis=(0, 1))



def compareSim():
    n = 5
    p = 3
    key = RandomKey(0)
    metric_pars = jnp.array([1., .5, 1])

    n1 = n + 1
    ftm = GrassFactor((n1, p), metric_pars)

    t0 = 0.
    t_final = .5
    n_div = 50

    h = t_final/n_div
    n_inner = 10
    
    a_drift_0 = key.randn((2*n1-1,))
    a_drift_1 = key.randn((2*n1-1,))
    a_x = key.randn((n1, p))
    alp = jnp.abs(jnp.concatenate([a_drift_0, a_drift_1, a_x.reshape(-1)]))
    dalp = key.randn(alp.shape)

    params = alp, t_final, n_div

    
    ftm_ode = ParametrizedGrassFactorODEBasicTest(
        ftm,
        MidPoint,
        static_pars=jnp.array([.1, .2]))
   
    x = ftm.rand_point(key)
    dw = key.randn(x.shape)
    omg = ftm.rand_ambient(key)

    xi = ftm.aff_proj(x, dw)

    ymu0 = jnp.concatenate([x.reshape(-1), jnp.zeros((p*(p+1))//2)])

    ysolve, musolve = ftm_ode.forward_step(t0, h, x, x.copy(), jnp.zeros((p, p)), alp, 10)
    x0, musolve_0 = ftm_ode.backward_step(t0+h, h, ysolve.copy(), ysolve, jnp.zeros((p, p)), alp, 10)

    print(cz(x0 - x))

    # check:
    print((ysolve - x)/h)
    print(ftm_ode.vector_field(t0, x, alp))

    amat = key.randn((n1, n1))
    amatg = key.randn((n1, n1))


    def compare_steps(self, x, t, alp, h, n_inner, n_steps):
        y = x[...]
        yeu = x[...]
        mu = jnp.zeros((p, p))
        
        ymusave = []
        yeusave = []
        for i in range(n_steps):
            y, mu = self.forward_step(t0, h, x, x.copy(), jnp.zeros((p, p)), alp, 10)
            yeu = self.man.approx_nearest(yeu + h*self.vector_field(t, yeu, alp))
            yeusave.append(yeu)
            # print(i, jnp.sqrt(jnp.sum(diff**2) + jnp.sum(diff1**2)))
            
            ymusave.append([y, mu])
            t += h
        return ymusave, yeusave, t

    t0 = 0.

    h = t_final/n_div
    ret_steps = compare_steps(ftm_ode, ftm_ode.x_0(alp), t0, alp, h, n_inner, n_div)


    val1 = jvp(lambda x: ftm_ode.vector_field(t0, x, alp), (x,), (xi,))[1]
    val1a = ftm_ode.dxa_vector_field(t0, x, alp, xi, dalp)[1]
    print(cz(val1 - val1a))

    val2 = jvp(lambda alp: ftm_ode.vector_field(t0, x, alp), (alp,), (dalp,))[1]
    val2a = ftm_ode.dxa_vector_field(t0, x, alp, jnp.zeros_like(xi), dalp)[2]
    print(cz(val2 - val2a))
    
    xx0 = ftm_ode.x_0(alp)
    print(cz(xx0[:-1, :].T@xx0[:-1, :] - jnp.eye(p)))

    val1 = jvp(lambda x: jnp.trace(ftm.aff_proj(x, omg)@dw.T), (x,), (xi,))[1]
    val1a = jnp.trace(ftm.d_aff_proj(x, xi, omg)@dw.T)
    print(val1 - val1a)
    print(val1)
    print(jnp.trace(xi.T@ftm.x_aff_proj(x, dw, omg)))

    ret = ftm_ode.da_vector_field_adjoint(t0, x, alp, dw)
    # print(jnp.sum(ret[1]*xi) - jnp.sum(ftm_ode.dxa_vector_field(t0, x, alp, xi, dalp)[1]*dw))
    print(jnp.sum(ret*dalp) - jnp.sum(ftm_ode.dxa_vector_field(t0, x, alp, xi, dalp)[2]*dw))


    y0 = x[...]
    xi0 = ftm.rand_vec(key, y0)
    mu0 = key.randn((p, p))
    mu0 = sym2(mu0)
    # ymu = jnp.concatenate([y0, mu0], axis=0)

    ret1 = ftm_ode.forward_step(t0, h, y0, y0, jnp.zeros((p, p)), alp, 10)
    ymu = jnp.concatenate([ret1[0], ret1[1]], axis=0)

    
    dymu = jnp.vstack([key.randn((n1, p)), sym2(key.randn((p, p)))])

    
    rhs = jvp(lambda ymu: ftm_ode.F_ymu(
        t0, h, y0, ymu[:n1, :], ymu[n1:, :],
        alp, dymu[:n1, :], dymu[n1:, :])[0], (ymu,), (dymu,))[1]

    
    dret1 = ftm_ode.F_ymu(t0, h, y0, ymu[:n1, :], ymu[n1:, :], alp,
                          dymu[:n1, :], dymu[n1:, :])
    print(cz(jnp.concatenate(dret1[1], axis=0) - jnp.concatenate(rhs, axis=0)))

    dymu2 = jnp.vstack([key.randn((n1, p)), sym2(key.randn((p, p)))])
    # print(jnp.sum(kpp_inv(stf_ode, ymu, alp, dymu)*dymu2))
    # stf_ode.man.kpp_inv_adj(ymu[:n, :], ymu[n:, :], alp, dymu2[:n, :], dymu2[n:, :])
    # print(jnp.sum(*dymu))

    # may be problematic: remember to use t0+h instead of t0.
    dymu_s2 = ftm_ode.solve_F_ymu_adj(
        t0+h, h, y0,
        ymu[:n1, :], ymu[n1:, :],
        alp, dymu2[:n1, :], dymu2[n1:, :], n_inner)
    
    print(jnp.sum(dymu_s2[0]*rhs[0]) + jnp.sum(dymu_s2[1]*rhs[1]))

    print(jnp.sum(
        jnp.concatenate(ftm_ode.solve_F_ymu_adj(t0+h, h, y0,
                                                ymu[:n1, :], ymu[n1:, :],
                                                alp, dymu2[:n1, :], dymu2[n1:, :], n_inner),
                        axis=0) *
        jnp.concatenate(
            ftm_ode.F_ymu(t0, h, y0, ymu[:n1, :], ymu[n1:, :],
                          alp, dymu[:n1, :], dymu[n1:, :])[1], axis=0)))

    print(jnp.sum(
        jnp.concatenate(ftm_ode.man.kpp_inv_adj(
            ymu[:n1, :], ymu[n1:, :],
            * ftm_ode.solve_kpp_inv_F_ymu_adj(
                t0, h, y0,
                ymu[:n1, :], ymu[n1:, :], alp,
                dymu2[:n1, :], dymu2[n1:, :], n_inner)), axis=0) *
        jnp.concatenate(
            ftm_ode.F_ymu(t0, h, y0, ymu[:n1, :], ymu[n1:, :], alp,
                          dymu[:n1, :], dymu[n1:, :]
                          )[1], axis=0)
          ))
    
    retx = ftm_ode.retractive_euler(
        alp, dalp,
        None,
        lambda x, alp, dx, dalp: dFG3(t_final, x, alp, dx, dalp, amat),
        (t_final, n_div))

    # a_i, f_final2, path_sum2, tot_val, egf_alp2, dax0ai, egf_alp_tot2
    val = ftm_ode.integrate(
        alp, None,
        lambda t, x, alp: jax_FG3(t, x, alp, amat),
        (t0, t_final, n_div, n_inner))

    retjx = jvp(lambda alp:
                ftm_ode.integrate(
                    alp, None,
                    lambda t, x, alp: jax_FG3(t, x, alp, amat),
                    (t0, t_final, n_div, n_inner))[1],
                (alp,), (dalp,))

    print(retjx[1], retjx[-1], retx[-1])
    
    ret = ftm_ode.adjoint_gradient(
        alp, None,
        lambda t, x, alp: jax_FG3(t, x, alp, amat),
        (t0, t_final, n_div, n_inner))

    print(ret[-1].dot(dalp))

    # print(retx[-1])
    # print(ret[-1].dot(dalp_x0))
    # print(ret[-1].dot(dalp_body))
    
    # with path
    retxg = ftm_ode.retractive_euler(
        alp, dalp,
        lambda t, x, alp, dx, dalp: dgG3(t, x, alp, dx, dalp, amat),
        lambda x, alp, dx, dalp: dFG3(t_final, x, alp, dx, dalp, amat),
        (t_final, n_div))

    valg = ftm_ode.integrate(
        alp,
        lambda t, x, alp: jax_gG3(t, x, alp, amat),            
        lambda t, x, alp: jax_FG3(t, x, alp, amat),
        (t0, t_final, n_div, n_inner))

    print(jvp(lambda alp:
              ftm_ode.integrate(
                  alp,
                  lambda t, x, alp: jax_gG3(t, x, alp, amat),
                  lambda t, x, alp: jax_FG3(t, x, alp, amat),
                  (t0, t_final, n_div, n_inner))[3],
              (alp,), (dalp,))[1])

    ret3 = ftm_ode.adjoint_gradient(
        alp,
        lambda t, x, alp: jax_gG3(t, x, alp, amat),            
        lambda t, x, alp: jax_FG3(t, x, alp, amat),
        (t0, t_final, n_div, n_inner))

    print(retxg[-1])
    
    print(ret3[-1].dot(dalp))


def compareSimBig():
    n = 1000
    p = 20
    key = RandomKey(0)
    metric_pars = jnp.array([1., .5, 1])

    n1 = n + 1
    ftm = GrassFactor((n1, p), metric_pars)

    t0 = 0.
    t_final = .5
    n_div = 50

    h = t_final/n_div
    n_inner = 10
    
    a_drift_0 = key.randn((2*n1-1,))
    a_drift_1 = key.randn((2*n1-1,))
    a_x = key.randn((n1, p))
    alp = jnp.abs(jnp.concatenate([a_drift_0, a_drift_1, a_x.reshape(-1)]))
    dalp = key.randn(alp.shape)

    params = alp, t_final, n_div

    
    ftm_ode = ParametrizedGrassFactorODEBasicTest(
        ftm,
        MidPoint,
        static_pars=jnp.array([.1, .2]))
   
    x = ftm.rand_point(key)
    dw = key.randn(x.shape)
    omg = ftm.rand_ambient(key)

    xi = ftm.aff_proj(x, dw)

    ymu0 = jnp.concatenate([x.reshape(-1), jnp.zeros((p*(p+1))//2)])

    ysolve, musolve = ftm_ode.forward_step(t0, h, x, x.copy(), jnp.zeros((p, p)), alp, 10)
    x0, musolve_0 = ftm_ode.backward_step(t0+h, h, ysolve.copy(), ysolve, jnp.zeros((p, p)), alp, 10)

    print(cz(x0 - x))

    # check:
    print((ysolve - x)/h)
    print(ftm_ode.vector_field(t0, x, alp))

    amat = key.randn((n1, n1))
    amatg = key.randn((n1, n1))


    def compare_steps(self, x, t, alp, h, n_inner, n_steps):
        y = x[...]
        yeu = x[...]
        mu = jnp.zeros((p, p))
        
        ymusave = []
        yeusave = []
        for i in range(n_steps):
            y, mu = self.forward_step(t0, h, x, x.copy(), jnp.zeros((p, p)), alp, 10)
            yeu = self.man.approx_nearest(yeu + h*self.vector_field(t, yeu, alp))
            yeusave.append(yeu)
            # print(i, jnp.sqrt(jnp.sum(diff**2) + jnp.sum(diff1**2)))
            
            ymusave.append([y, mu])
            t += h
        return ymusave, yeusave, t

    t0 = 0.

    h = t_final/n_div
    ret_steps = compare_steps(ftm_ode, ftm_ode.x_0(alp), t0, alp, h, n_inner, n_div)


    val1 = jvp(lambda x: ftm_ode.vector_field(t0, x, alp), (x,), (xi,))[1]
    val1a = ftm_ode.dxa_vector_field(t0, x, alp, xi, dalp)[1]
    print(cz(val1 - val1a))

    val2 = jvp(lambda alp: ftm_ode.vector_field(t0, x, alp), (alp,), (dalp,))[1]
    val2a = ftm_ode.dxa_vector_field(t0, x, alp, jnp.zeros_like(xi), dalp)[2]
    print(cz(val2 - val2a))
    
    xx0 = ftm_ode.x_0(alp)
    print(cz(xx0[:-1, :].T@xx0[:-1, :] - jnp.eye(p)))

    val1 = jvp(lambda x: jnp.trace(ftm.aff_proj(x, omg)@dw.T), (x,), (xi,))[1]
    val1a = jnp.trace(ftm.d_aff_proj(x, xi, omg)@dw.T)
    print(val1 - val1a)
    print(val1)
    print(jnp.trace(xi.T@ftm.x_aff_proj(x, dw, omg)))

    ret = ftm_ode.da_vector_field_adjoint(t0, x, alp, dw)
    # print(jnp.sum(ret[1]*xi) - jnp.sum(ftm_ode.dxa_vector_field(t0, x, alp, xi, dalp)[1]*dw))
    print(jnp.sum(ret*dalp) - jnp.sum(ftm_ode.dxa_vector_field(t0, x, alp, xi, dalp)[2]*dw))


    y0 = x[...]
    xi0 = ftm.rand_vec(key, y0)
    mu0 = key.randn((p, p))
    mu0 = sym2(mu0)
    # ymu = jnp.concatenate([y0, mu0], axis=0)

    ret1 = ftm_ode.forward_step(t0, h, y0, y0, jnp.zeros((p, p)), alp, 10)
    ymu = jnp.concatenate([ret1[0], ret1[1]], axis=0)

    
    dymu = jnp.vstack([key.randn((n1, p)), sym2(key.randn((p, p)))])

    
    rhs = jvp(lambda ymu: ftm_ode.F_ymu(
        t0, h, y0, ymu[:n1, :], ymu[n1:, :],
        alp, dymu[:n1, :], dymu[n1:, :])[0], (ymu,), (dymu,))[1]

    
    dret1 = ftm_ode.F_ymu(t0, h, y0, ymu[:n1, :], ymu[n1:, :], alp,
                          dymu[:n1, :], dymu[n1:, :])
    print(cz(jnp.concatenate(dret1[1], axis=0) - jnp.concatenate(rhs, axis=0)))

    dymu2 = jnp.vstack([key.randn((n1, p)), sym2(key.randn((p, p)))])
    # print(jnp.sum(kpp_inv(stf_ode, ymu, alp, dymu)*dymu2))
    # stf_ode.man.kpp_inv_adj(ymu[:n, :], ymu[n:, :], alp, dymu2[:n, :], dymu2[n:, :])
    # print(jnp.sum(*dymu))

    # may be problematic: remember to use t0+h instead of t0.
    dymu_s2 = ftm_ode.solve_F_ymu_adj(
        t0+h, h, y0,
        ymu[:n1, :], ymu[n1:, :],
        alp, dymu2[:n1, :], dymu2[n1:, :], n_inner)
    
    print(jnp.sum(dymu_s2[0]*rhs[0]) + jnp.sum(dymu_s2[1]*rhs[1]))

    print(jnp.sum(
        jnp.concatenate(ftm_ode.solve_F_ymu_adj(t0+h, h, y0,
                                                ymu[:n1, :], ymu[n1:, :],
                                                alp, dymu2[:n1, :], dymu2[n1:, :], n_inner),
                        axis=0) *
        jnp.concatenate(
            ftm_ode.F_ymu(t0, h, y0, ymu[:n1, :], ymu[n1:, :],
                          alp, dymu[:n1, :], dymu[n1:, :])[1], axis=0)))

    print(jnp.sum(
        jnp.concatenate(ftm_ode.man.kpp_inv_adj(
            ymu[:n1, :], ymu[n1:, :],
            * ftm_ode.solve_kpp_inv_F_ymu_adj(
                t0, h, y0,
                ymu[:n1, :], ymu[n1:, :], alp,
                dymu2[:n1, :], dymu2[n1:, :], n_inner)), axis=0) *
        jnp.concatenate(
            ftm_ode.F_ymu(t0, h, y0, ymu[:n1, :], ymu[n1:, :], alp,
                          dymu[:n1, :], dymu[n1:, :]
                          )[1], axis=0)
          ))
    
    retx = ftm_ode.retractive_euler(
        alp, dalp,
        None,
        lambda x, alp, dx, dalp: dFG3(t_final, x, alp, dx, dalp, amat),
        (t_final, n_div))

    # a_i, f_final2, path_sum2, tot_val, egf_alp2, dax0ai, egf_alp_tot2
    val = ftm_ode.integrate(
        alp, None,
        lambda t, x, alp: jax_FG3(t, x, alp, amat),
        (t0, t_final, n_div, n_inner))

    retjx = jvp(lambda alp:
                ftm_ode.integrate(
                    alp, None,
                    lambda t, x, alp: jax_FG3(t, x, alp, amat),
                    (t0, t_final, n_div, n_inner))[1],
                (alp,), (dalp,))

    print(retjx[1], retjx[-1], retx[-1])
    
    ret = ftm_ode.adjoint_gradient(
        alp, None,
        lambda t, x, alp: jax_FG3(t, x, alp, amat),
        (t0, t_final, n_div, n_inner))

    print(ret[-1].dot(dalp))

    # print(retx[-1])
    # print(ret[-1].dot(dalp_x0))
    # print(ret[-1].dot(dalp_body))
    
    # with path
    retxg = ftm_ode.retractive_euler(
        alp, dalp,
        lambda t, x, alp, dx, dalp: dgG3(t, x, alp, dx, dalp, amat),
        lambda x, alp, dx, dalp: dFG3(t_final, x, alp, dx, dalp, amat),
        (t_final, n_div))

    valg = ftm_ode.integrate(
        alp,
        lambda t, x, alp: jax_gG3(t, x, alp, amat),            
        lambda t, x, alp: jax_FG3(t, x, alp, amat),
        (t0, t_final, n_div, n_inner))

    print(jvp(lambda alp:
              ftm_ode.integrate(
                  alp,
                  lambda t, x, alp: jax_gG3(t, x, alp, amat),
                  lambda t, x, alp: jax_FG3(t, x, alp, amat),
                  (t0, t_final, n_div, n_inner))[3],
              (alp,), (dalp,))[1])

    ret3 = ftm_ode.adjoint_gradient(
        alp,
        lambda t, x, alp: jax_gG3(t, x, alp, amat),            
        lambda t, x, alp: jax_FG3(t, x, alp, amat),
        (t0, t_final, n_div, n_inner))

    print(retxg[-1])
    
    print(ret3[-1].dot(dalp))
