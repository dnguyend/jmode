import jax

import jax.numpy as jnp


from jmode.utils.utils import (sym, sym2)
from jmode.utils.random import RandomKey

from jmode.manifolds.stiefel import Stiefel
from jmode.models.mid_point import MidPoint


from jmode.models.basic_stiefel_ode import ParametrizedStiefelODEBasicTest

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


def F(x, amat):
    return jnp.sum(x*(amat@x) + x)


@jax.jit
def jax_F(x, amat):
    """A is of size n, p, N and b is of size p, q, N
    return tdot(A, B) of size n, q, N
    """
    return jnp.sum(x*jnp.einsum('ij,jl->il', amat, x) + x, axis=(0, 1))

@jax.jit
def jax_FG(x, dx, amat):
    return jnp.sum(x*jnp.einsum('ij,jl->il', amat, x) + x, axis=(0, 1)), \
        jnp.sum(dx*jnp.einsum('ij,jl->il', amat, x)
                + x*jnp.einsum('ij,jl->il', amat, dx)
                + dx,
                axis=(0, 1))


@jax.jit
def jax_FG2(t, x, alp, amat):
    return jnp.sum(x*jnp.einsum('ij,jl->il', amat, x) + x, axis=(0, 1)), \
        jnp.einsum('ij,jl->il', amat+amat.T, x) + jnp.ones_like(x), jnp.zeros_like(alp)
    

@jax.jit
def jax_FG3(t, x, alp, amat):
    n_p = x.reshape(-1).shape[0]
    alpm = alp[:n_p].reshape(x.shape)
    return jnp.sum(x*jnp.einsum('ij,jl->il', amat, x) + alpm**2*x, axis=(0, 1)), \
        jnp.einsum('ij,jl->il', amat+amat.T, x) + alpm**2, \
        jnp.zeros_like(alp).at[:n_p].set((2*alpm*x).reshape(-1))


@jax.jit
def jax_gG3(t, x, alp, amatg):
    n_p = x.reshape(-1).shape[0]
    alpm1 = alp[1:n_p+1].reshape(x.shape)

    return jnp.sum(x*jnp.einsum('ij,jl->il', amatg, x) + t*alpm1**2*x, axis=(0, 1)), \
        jnp.einsum('ij,jl->il', amatg+amatg.T, x) + t*alpm1**2, \
        jnp.zeros_like(alp).at[1:n_p+1].set((t*2*alpm1*x).reshape(-1))


@jax.jit
def dFG3(t, x, alp, dx, dalp, amat):
    n_p = x.reshape(-1).shape[0]
    alpm = alp[:n_p].reshape(x.shape)
    dalpm = dalp[:n_p].reshape(x.shape)

    return jnp.sum(x*jnp.einsum('ij,jl->il', amat, x) + alpm**2*x, axis=(0, 1)), \
        jnp.sum(dx*jnp.einsum('ij,jl->il', amat+amat.T, x) + alpm**2*dx, axis=(0, 1)),\
        jnp.sum(2*alpm*dalpm*x, axis=(0, 1))


@jax.jit
def dgG3(t, x, alp, dx, dalp, amatg):
    n_p = x.reshape(-1).shape[0]
    alpm1 = alp[1:n_p+1].reshape(x.shape)
    dalpm1 = dalp[1:n_p+1].reshape(x.shape)

    return jnp.sum(x*jnp.einsum('ij,jl->il', amatg, x) + t*alpm1**2*x, axis=(0, 1)), \
        jnp.sum(dx*jnp.einsum('ij,jl->il', amatg+amatg.T, x) + t*alpm1**2*dx, axis=(0, 1)),\
        jnp.sum(t*2*alpm1*dalpm1*x)



def compareSim():
    n = 5
    p = 3
    key = RandomKey(0)
    alpha = jnp.array([1., .5])

    msf = Stiefel((n, p), alpha)

    t0 = 0.
    t_final = .5
    n_div = 50

    h = t_final/n_div
    n_inner = 10
    
    a_drift_0 = key.randn((2*n*p-1,))
    a_drift_1 = key.randn((2*n*p-1,))
    a_x = key.randn((n, p))
    alp = jnp.abs(jnp.concatenate([a_drift_0, a_drift_1, a_x.reshape(-1)]))
    dalp = key.randn(alp.shape)

    params = alp, t_final, n_div
        
    stf_ode = ParametrizedStiefelODEBasicTest(
        msf, MidPoint, static_pars=jnp.array([.1, .2]))
    
    x = msf.rand_point(key)
    dw = msf.rand_ambient(key)

    xi = msf.aff_proj(x, dw)

    # ymu0 = jnp.concatenate([x.reshape(-1), jnp.zeros((p*(p+1))//2)])

    ysolve, musolve = stf_ode.forward_step(t0, h, x, x.copy(), jnp.zeros((p, p)), alp, 10)
    x0, musolve_x = stf_ode.backward_step(t0+h, h, ysolve.copy(), ysolve, jnp.zeros((p, p)), alp, 10)

    print(cz(x0 - x))
    print(cz(musolve - musolve_x))

    # check:
    print((ysolve - x)/h)
    print(stf_ode.vector_field(t0, x, alp))

    amat = key.randn((n, n))
    amatg = key.randn((n, n))

    def compare_steps(self, x, t, alp, h, n_inner, n_steps):
        # y0 = x[...]
        y = x[...]
        yeu = x[...]
        mu = jnp.zeros((p, p))
        
        ymusave = []
        yeusave = []
        for i in range(n_steps):
            y, mu = stf_ode.forward_step(t0, h, x, x.copy(), jnp.zeros((p, p)), alp, 10)
            yeu = self.man.approx_nearest(yeu + h*self.vector_field(t, yeu, alp))
            yeusave.append(yeu)
            # print(i, jnp.sqrt(jnp.sum(diff**2) + jnp.sum(diff1**2)))
            
            ymusave.append([y, mu])
            # y0 = y.copy()
            t += h
        return ymusave, yeusave, t

    t0 = 0.

    h = t_final/n_div
    ret_steps = compare_steps(stf_ode, stf_ode.x_0(alp), t0, alp, h, n_inner, n_div)

    val1 = jax.jvp(lambda x: stf_ode.vector_field(t0, x, alp), (x,), (xi,))[1]
    val1a = stf_ode.dxa_vector_field(t0, x, alp, xi, dalp)[1]
    print(cz(val1 - val1a))

    val2 = jax.jvp(lambda alp: stf_ode.vector_field(t0, x, alp), (alp,), (dalp,))[1]
    val2a = stf_ode.dxa_vector_field(t0, x, alp, jnp.zeros_like(xi), dalp)[2]
    print(cz(val2 - val2a))
    
    xx0 = stf_ode.x_0(alp)
    print(cz(xx0.T@xx0 - jnp.eye(p)))

    ret = stf_ode.da_vector_field_adjoint(t0, x, alp, dw)    
    # print(jnp.sum(ret[1]*xi) - jnp.sum(stf_ode.dxa_vector_field(t0, x, alp, xi, dalp)[1]*dw))
    print(jnp.sum(ret*dalp) - jnp.sum(stf_ode.dxa_vector_field(t0, x, alp, xi, dalp)[2]*dw))

    y0 = x[...]
    xi0 = msf.rand_vec(key, y0)
    mu0 = key.randn((p, p))
    mu0 = sym2(mu0)
    # ymu = jnp.concatenate([y0, mu0], axis=0)

    ret1 = stf_ode.forward_step(t0, h, y0, y0, jnp.zeros((p, p)), alp, 10)
    ymu = jnp.concatenate([ret1[0], ret1[1]], axis=0)

    dymu = jnp.vstack([key.randn((n, p)), sym(key.randn((p, p)))])

    rhs = jax.jvp(lambda ymu: stf_ode.F_ymu(t0, h, y0, ymu[:n, :], ymu[n:, :], alp,
                                            dymu[:n, :], dymu[n:, :])[0],
                  (ymu,), (dymu,))[1]

    dret1 = stf_ode.F_ymu(t0, h, y0,  ymu[:n, :], ymu[n:, :], alp,
                          dymu[:n, :], dymu[n:, :])

    print(cz(jnp.vstack(dret1[1]) - jnp.vstack(rhs)))

    dymu2 = jnp.vstack([key.randn((n, p)), sym(key.randn((p, p)))])

    # print(jnp.sum(kpp_inv(stf_ode, ymu, alp, dymu)*dymu2))
    # stf_ode.man.kpp_inv_adj(ymu[:n, :], ymu[n:, :], alp, dymu2[:n, :], dymu2[n:, :])
    # print(jnp.sum(*dymu))

    dymu_s2 = stf_ode.solve_F_ymu_adjoint(t0+h, h, y0,
                                          ymu[:n, :], ymu[n:, :],
                                          alp, dymu2[:n, :], dymu2[n:, :], n_inner)

    print(jnp.sum(dymu_s2[0]*rhs[0]) + jnp.sum(dymu_s2[1]*rhs[1]))
    print(jnp.sum(dymu*dymu2))    
    
    # a_i, f_final2, path_sum2, tot_val, egf_alp2, dax0ai, egf_alp_tot2
    val = stf_ode.integrate(
        alp, None,
        lambda t, x, alp: jax_FG3(t, x, alp, amat),
        (t0, t_final, n_div, n_inner))

    retx = jax.jvp(lambda alp:
                   stf_ode.integrate(
                       alp, None,
                       lambda t, x, alp: jax_FG3(t, x, alp, amat),
                       (t0, t_final, n_div, n_inner))[1],
                   (alp,), (dalp,))
             
    print(retx[-1])
    
    ret = stf_ode.adjoint_gradient(
        alp, None,
        lambda t, x, alp: jax_FG3(t, x, alp, amat),
        (t0, t_final, n_div, n_inner))

    print(ret[-1].dot(dalp))
    
    # with path
    valg = stf_ode.integrate(
        alp,
        lambda t, x, alp: jax_gG3(t, x, alp, amat),            
        lambda t, x, alp: jax_FG3(t, x, alp, amat),
        (t0, t_final, n_div, n_inner))

    ret3x =jax.jvp(lambda alp:
                  stf_ode.integrate(
                      alp,
                      lambda t, x, alp: jax_gG3(t, x, alp, amat),
                      lambda t, x, alp: jax_FG3(t, x, alp, amat),
                      (t0, t_final, n_div, n_inner))[-1],
                  (alp,), (dalp,))[1]

    ret3 = stf_ode.adjoint_gradient(        
        alp,
        lambda t, x, alp: jax_gG3(t, x, alp, amat),            
        lambda t, x, alp: jax_FG3(t, x, alp, amat),
        (t0, t_final, n_div, n_inner))

    print(ret3x)
    
    print(ret3[-1].dot(dalp))


def compareSimBig():
    n = 1000
    p = 20
    key = RandomKey(0)
    alpha = jnp.array([1., .7])    
    msf = Stiefel((n, p), alpha)

    t0 = 0.
    t_final = .2
    n_div = 200

    t0 = 0.
    t_final = .5
    n_div = 50

    h = t_final/n_div
    n_inner = 10
    
    a_drift_0 = key.randn((2*n*p-1,))
    a_drift_1 = key.randn((2*n*p-1,))
    a_x = key.randn((n, p))
    alp = jnp.abs(jnp.concatenate([a_drift_0, a_drift_1, a_x.reshape(-1)]))
    dalp = key.randn(alp.shape)

    params = alp, t_final, n_div
        
    stf_ode = ParametrizedStiefelODEBasicTest(
        msf, MidPoint, static_pars=jnp.array([.1, .2]))
    
    x = msf.rand_point(key)
    dw = msf.rand_ambient(key)

    xi = msf.aff_proj(x, dw)

    # ymu0 = jnp.concatenate([x.reshape(-1), jnp.zeros((p*(p+1))//2)])

    ysolve, musolve = stf_ode.forward_step(t0, h, x, x.copy(), jnp.zeros((p, p)), alp, 10)
    x0, musolve_0 = stf_ode.backward_step(t0+h, h, ysolve.copy(), ysolve, jnp.zeros((p, p)), alp, 10)

    print(cz(x0 - x))

    # check:
    print((ysolve - x)/h)
    print(stf_ode.vector_field(t0, x, alp))

    amat = key.randn((n, n))
    amatg = key.randn((n, n))

    def compare_steps(self, x, t, alp, h, n_inner, n_steps):
        # y0 = x[...]
        y = x[...]
        yeu = x[...]
        mu = jnp.zeros((p, p))
        
        ymusave = []
        yeusave = []
        for i in range(n_steps):
            y, mu = stf_ode.forward_step(t0, h, x, x.copy(), jnp.zeros((p, p)), alp, 10)
            yeu = self.man.approx_nearest(yeu + h*self.vector_field(t, yeu, alp))
            yeusave.append(yeu)
            # print(i, jnp.sqrt(jnp.sum(diff**2) + jnp.sum(diff1**2)))
            
            ymusave.append([y, mu])
            # y0 = y.copy()
            t += h
        return ymusave, yeusave, t

    t0 = 0.

    h = t_final/n_div
    ret_steps = compare_steps(stf_ode, stf_ode.x_0(alp), t0, alp, h, n_inner, n_div)

    val1 = jax.jvp(lambda x: stf_ode.vector_field(t0, x, alp), (x,), (xi,))[1]
    val1a = stf_ode.dxa_vector_field(t0, x, alp, xi, dalp)[1]
    print(cz(val1 - val1a))

    val2 = jax.jvp(lambda alp: stf_ode.vector_field(t0, x, alp), (alp,), (dalp,))[1]
    val2a = stf_ode.dxa_vector_field(t0, x, alp, jnp.zeros_like(xi), dalp)[2]
    print(cz(val2 - val2a))
    
    xx0 = stf_ode.x_0(alp)
    print(cz(xx0.T@xx0 - jnp.eye(p)))

    ret = stf_ode.da_vector_field_adjoint(t0, x, alp, dw)    
    # print(jnp.sum(ret[1]*xi) - jnp.sum(stf_ode.dxa_vector_field(t0, x, alp, xi, dalp)[1]*dw))
    print(jnp.sum(ret*dalp) - jnp.sum(stf_ode.dxa_vector_field(t0, x, alp, xi, dalp)[2]*dw))

    y0 = x[...]
    xi0 = msf.rand_vec(key, y0)
    mu0 = key.randn((p, p))
    mu0 = sym2(mu0)
    # ymu = jnp.concatenate([y0, mu0], axis=0)

    ret1 = stf_ode.forward_step(t0, h, y0, y0, jnp.zeros((p, p)), alp, 10)
    ymu = jnp.concatenate([ret1[0], ret1[1]], axis=0)

    dymu = jnp.vstack([key.randn((n, p)), sym(key.randn((p, p)))])

    rhs = jax.jvp(lambda ymu: stf_ode.F_ymu(t0, h, y0, ymu[:n, :], ymu[n:, :], alp,
                                            dymu[:n, :], dymu[n:, :])[0],
                  (ymu,), (dymu,))[1]

    dret1 = stf_ode.F_ymu(t0, h, y0,  ymu[:n, :], ymu[n:, :], alp,
                          dymu[:n, :], dymu[n:, :])

    print(cz(jnp.vstack(dret1[1]) - jnp.vstack(rhs)))

    dymu2 = jnp.vstack([key.randn((n, p)), sym(key.randn((p, p)))])

    # print(jnp.sum(kpp_inv(stf_ode, ymu, alp, dymu)*dymu2))
    # stf_ode.man.kpp_inv_adj(ymu[:n, :], ymu[n:, :], alp, dymu2[:n, :], dymu2[n:, :])
    # print(jnp.sum(*dymu))

    dymu_s2 = stf_ode.solve_F_ymu_adjoint(t0+h, h, y0,
                                          ymu[:n, :], ymu[n:, :],
                                          alp, dymu2[:n, :], dymu2[n:, :], n_inner)

    print(jnp.sum(dymu_s2[0]*rhs[0]) + jnp.sum(dymu_s2[1]*rhs[1]))
    print(jnp.sum(dymu*dymu2))    
    
    # a_i, f_final2, path_sum2, tot_val, egf_alp2, dax0ai, egf_alp_tot2
    val = stf_ode.integrate(
        alp, None,
        lambda t, x, alp: jax_FG3(t, x, alp, amat),
        (t0, t_final, n_div, n_inner))

    retx = jax.jvp(lambda alp:
                   stf_ode.integrate(
                       alp, None,
                       lambda t, x, alp: jax_FG3(t, x, alp, amat),
                       (t0, t_final, n_div, n_inner))[1],
                   (alp,), (dalp,))
             
    print(retx[-1])
    
    ret = stf_ode.adjoint_gradient(
        alp, None,
        lambda t, x, alp: jax_FG3(t, x, alp, amat),
        (t0, t_final, n_div, n_inner))

    print(ret[-1].dot(dalp))
    
    # with path
    valg = stf_ode.integrate(
        alp,
        lambda t, x, alp: jax_gG3(t, x, alp, amat),            
        lambda t, x, alp: jax_FG3(t, x, alp, amat),
        (t0, t_final, n_div, n_inner))

    ret3x = jax.jvp(lambda alp:
                    stf_ode.integrate(
                        alp,
                        lambda t, x, alp: jax_gG3(t, x, alp, amat),
                        lambda t, x, alp: jax_FG3(t, x, alp, amat),
                        (t0, t_final, n_div, n_inner))[-1],
                  (alp,), (dalp,))[1]

    ret3 = stf_ode.adjoint_gradient(        
        alp,
        lambda t, x, alp: jax_gG3(t, x, alp, amat),            
        lambda t, x, alp: jax_FG3(t, x, alp, amat),
        (t0, t_final, n_div, n_inner))

    print(ret3x)
    
    print(ret3[-1].dot(dalp))

