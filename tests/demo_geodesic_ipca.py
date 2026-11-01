import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla
from jax import random, jvp, grad, jit
from jax.scipy.linalg import expm

import optax
from jmode.models.mid_point import MidPoint

from jmode.utils.random import RandomKey
from jmode.utils.utils import sym

from jmode.manifolds.factor import Factor

from jmode.models.geodesic_ipca import (
    FactorGeodesicODE)

from jmode.utils.utils import (grand, make_complement_basis,
                               asym)


jax.config.update("jax_enable_x64", True)


def cz(a):
    return jnp.max(jnp.abs(a))


def fcost_t(t, w, alp, ode, R, Z, n_inss, t0, h, l2reg):
    """ so that when t = h we sum over instruments over the interval
    """
    # i = jnp.rint(jnp.minimum((t-t0)/h, n_inss.shape[0]-1)).astype(int) - 1
    i = jnp.rint((t-t0)/h).astype(int) - 1
    if (i > n_inss.shape[0] - 1) or (i < 0):
        print(f"bad i {i} {n_inss.shape[0]}")
        raise IndexError

    penalty = l2reg*jnp.sum(ode.vector_field(t, w, alp)**2)
    
    ret = jnp.sum((R[n_inss[i]:n_inss[i+1]].ravel() - Z[n_inss[i]:n_inss[i+1], :]@(w[:-1, :]@w[-1, :]))**2) \
        + penalty
    # print(f"fcost {t}, {ret}")
    return ret


@jax.jit(static_argnums=(3,))
def fast_cost(t, w, alp, ode, RR, ZR, ZZ, t0, h, l2reg):
    # i = jnp.clip(        jnp.rint((t - t0) / h).astype(jnp.int32),        0, ZZ.shape[0] - 1,    ) - 1
    # i = jnp.rint(jnp.minimum((t-t0)/h, ZZ.shape[0])).astype(int) - 1
    i = jnp.rint((t-t0)/h).astype(int) - 1
    
    beta = w[:-1, :] @ w[-1, :]
    residual_loss = (RR[i] - 2 * beta @ ZR[i] + beta @ (ZZ[i] @ beta))
    penalty = l2reg * jnp.sum(ode.vector_field(t, w, alp)**2)
    return residual_loss + penalty



def prefactor_geodesics(self, xf, etaf, t):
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




def loss_fn(alp, ode, R, Z, n_inss, l2reg, extra_cfg):
    """ Objective function
    """
    # l2reg = 1e-2

    t0 = extra_cfg[0]
    t_end = extra_cfg[1]
    h = (t_end - t0)/(n_inss.shape[0]-1)
    ret = ode.adjoint_gradient(alp,
                               lambda t, w, alp: (
                                   fcost_t(t, w, alp, ode, R, Z, n_inss, t0, h, l2reg),
                                   *jax.grad(fcost_t, argnums=(1, 2))(t, w, alp, ode, R, Z, n_inss, t0, h, l2reg)),
                               lambda t, w, alp: (0, jnp.zeros_like(w), jnp.zeros_like(alp)),
                               extra_cfg)
    """
    ret = ode.adjoint_gradient(alp,
                               lambda t, w, alp: jax.tree.leaves(
                                   jax.value_and_grad(
                                       fcost_t, argnums=(1, 2))(t, w, alp, ode, R, Z, n_inss, t0, h, dlt)),
                               lambda t, w, alp: (0, jnp.zeros_like(w), jnp.zeros_like(alp)),
                               extra_cfg)
    """    
    # t0, t_final, n_div, n_inner = extra
    return ret[4], ret[-1], ret[1]


def loss_fn_fast(alp, ode, RR, ZR, ZZ, n_inss, l2reg, extra_cfg):
    """ Objective function
    """
    # l2reg = 1e-2

    t0 = extra_cfg[0]
    t_end = extra_cfg[1]
    h = (t_end - t0)/(n_inss.shape[0]-1)
    ret = ode.adjoint_gradient(alp,
                               lambda t, w, alp: (
                                   fast_cost(t, w, alp, ode, RR, ZR, ZZ, t0, h, l2reg),
                                   *jax.grad(fast_cost, argnums=(1, 2))(t, w, alp, ode, RR, ZR, ZZ, t0, h, l2reg)),
                               lambda t, w, alp: (0, jnp.zeros_like(w), jnp.zeros_like(alp)),
                               extra_cfg)
    return ret[4], ret[-1], ret[1]


def loss_check(alp, ode, R, Z, n_inss, l2reg, cfg):
    """ Objective function, but also check with out of sample data
    n_inss: total intervals to check. First is zero
    
    """
    n1, p = ode.man.shape
    r = R[n_inss[-1]:]
    z = Z[n_inss[-1]:, :]
    # l2reg = 1e-2
    t0, t_final, n_train, n_out, n_inner = cfg

    h = (cfg[1] - cfg[0])/(n_inss.shape[0]-1)
    ret = ode.integrate(alp,
                        lambda t, w, alp: (
                            fcost_t(t, w, alp, ode, R, Z,
                                    n_inss[:n_train+1], t0, h, l2reg),
                            *jax.grad(fcost_t, argnums=(1, 2))(
                                t, w, alp, ode, R, Z,
                                n_inss[:n_train+1], t0, h, l2reg)),
                        lambda t, w, alp: (
                            0.,
                            jnp.zeros_like(w),
                            jnp.zeros_like(alp)),
                        (t0, t0+n_train*h, n_train, n_inner))
    gf_train = ret[0]
    xf0 = ode.x_0(alp)
    mnf = ode.man
    vf1 = mnf.hproj(xf0, alp[n1*p:].reshape(n1, p))
    # gf_train1 = prefactor_geodesics(mnf, xf0, vf1, h*n_train)
    #gf_train1, v_train1 = jax.jvp(
    #    lambda t:
    #    prefactor_geodesics(mnf, xf0, vf1, t), (h*n_train,), (1.,))

    # print(gf_train, gf_train - gf_train1)
    ret_all = ode.integrate(alp,
                            lambda t, w, alp: (
                                fcost_t(t, w, alp, ode, R, Z, n_inss, t0, h, l2reg),
                                *jax.grad(fcost_t, argnums=(1, 2))(
                                    t, w, alp, ode, R, Z, n_inss, t0, h, l2reg)),
                            lambda t, w, alp: (0., jnp.zeros_like(w),
                                               jnp.zeros_like(alp)),
                            (t0, t0+(n_train+n_out)*h, n_train+n_out, n_inner))

    gf_all = prefactor_geodesics(mnf, xf0, vf1, h*(n_train+n_out))
    # print(ret_all[0], ret_all[0] - gf_all)
    
    ode_out = FactorGeodesicODE(ode.man, MidPoint, (gf_train,))
    # alp_out = jnp.concatenate(
    #    [gf_train.reshape(-1),
    #     translate_eta(ode.x_0(alp), gf_train, alp).reshape(-1)])
    # ode.vector_field(t0+n_train*h, gf_train, alp)
    # print(ode.vector_field(t0+n_train*h, gf_train, alp) - vf1)
    v_train = ode.vector_field(t0+n_train*h, gf_train, alp)
    alp_out = jnp.concatenate([gf_train.ravel(), v_train.ravel()])

    ret_out = ode_out.integrate(alp_out,
                                lambda t, w, alp: (
                                    fcost_t(t, w, alp, ode_out,
                                            R, Z,
                                            n_inss[n_train:],
                                            t0+n_train*h, h, l2reg),
                                    *jax.grad(fcost_t, argnums=(1, 2))(t, w, alp, ode_out, R[n_inss[n_train]:], Z[n_inss[n_train]:, :], n_inss[n_train:], t0+n_train*h, h, l2reg)),
                                lambda t, w, alp: (0., jnp.zeros_like(w),
                                                   jnp.zeros_like(alp)),
                                (t0+n_train*h, t0+(n_train+n_out)*h, n_out, n_inner))
    return ret, ret_all, ret_out


def loss_check_1(alp, ode, R, Z, n_inss, l2reg, cfg):
    """ Objective function, but also check with out of sample data
    n_inss: total intervals to check. First is zero
    
    """
    n1, p = ode.man.shape
    r = R[n_inss[-1]:]
    z = Z[n_inss[-1]:, :]
    # l2reg = 1e-2
    t0, t_final, n_train, n_out, n_inner = cfg

    h = (cfg[1] - cfg[0])/(n_inss.shape[0]-1)
    ret = ode.integrate(alp,
                        lambda t, w, alp: (
                            fcost_t(t, w, alp, ode, R, Z,
                                    n_inss[:n_train+1], t0, h, l2reg),
                            *jax.grad(fcost_t, argnums=(1, 2))(
                                t, w, alp, ode, R, Z,
                                n_inss[:n_train+1], t0, h, l2reg)),
                        lambda t, w, alp: (
                            0.,
                            jnp.zeros_like(w),
                            jnp.zeros_like(alp)),
                        (t0, t0+n_train*h, n_train, n_inner))
    
    ret_all = ode.integrate(alp,
                            lambda t, w, alp: (
                                fcost_t(t, w, alp, ode, R, Z, n_inss, t0, h, l2reg),
                                *jax.grad(fcost_t, argnums=(1, 2))(
                                    t, w, alp, ode, R, Z, n_inss, t0, h, l2reg)),
                            lambda t, w, alp: (0., jnp.zeros_like(w),
                                               jnp.zeros_like(alp)),
                            (t0, t0+(n_train+n_out)*h, n_train+n_out, n_inner))
    return ret, ret_all


def loss_check_2(alp, ode, RR, ZR, ZZ, R, Z, n_inss, l2reg, cfg):
    """ Objective function, but also check with out of sample data
    n_inss: total intervals to check. First is zero
    
    """
    n1, p = ode.man.shape
    t0, t_final, n_train, n_out, n_inner = cfg

    h = (cfg[1] - cfg[0])/(n_inss.shape[0]-1)
    # print(h)
    ret = ode.integrate(alp,
                        lambda t, w, alp: (
                            fast_cost(t, w, alp, ode, RR[:n_train], ZR[:n_train], ZZ[:n_train],
                                      t0, h, l2reg),
                            *jax.grad(fast_cost, argnums=(1, 2))(
                                t, w, alp, ode, RR[:n_train], ZR[:n_train], ZZ[:n_train],
                                t0, h, l2reg)),
                        lambda t, w, alp: (
                            0.,
                            jnp.zeros_like(w),
                            jnp.zeros_like(alp)),
                        (t0, t0+n_train*h, n_train, n_inner))

    def adjoint_gradient(self, alp,
                         fg_path_pay_off,
                         fg_final_pay_off,
                         params):
        abi = self.ambient_integrator
        man = self.man
        t0, t_final, n_div, n_inner = params
        h = t_final / n_div
        y0 = self.x_0(alp)
        y = y0.copy()
        mu = self.initialize_mu()

        t = t0
        path_sum0 = 0.
        for _ in range(n_div):
            y, mu = self.forward_step(t, h, y0, y, mu, alp, n_inner)
            f_path0 = fast_cost(t+h, y, alp, self, RR[:n_train], ZR[:n_train], ZZ[:n_train],
                                t0, h, l2reg)
            path_sum0 += f_path0*h
            
            y0 = y.copy()
            t += h

        f_final, egf_x, egf_alp0 = fg_final_pay_off(t, y, alp)
        a_i = egf_x
        y_final = y[...]
        path_sum = jnp.array(0.)
        path_sum1 = jnp.array(0.)
        g_path_sum_a = jnp.zeros_like(alp)
        g_phi_a = jnp.zeros_like(alp)

        for i in range(n_div):
            y0, mu = self.backward_step(t, h, y0, y, mu, alp, n_inner)

            if fg_path_pay_off:
                # _, _, gvfa = self.dxa_vector_field_adjoint(t, y, alp, a_i)
                f_path, eg_path_x, eg_path_a = fg_path_pay_off(t, y, alp)
                f_path1 = fast_cost(t, y, alp, self, RR[:n_train], ZR[:n_train], ZZ[:n_train],
                                    t0, h, l2reg)
                # print(f_path1*h)
                g_path_sum_a += eg_path_a*h
                path_sum += f_path*h
                path_sum1 += f_path1*h                

                # g_path_sum_x += eg_path_x*h
                # a_i = a_i+ eg_path_x*h
                a_hat = self.solve_F_ymu_adj(
                    t, h, y0, y, mu, alp,
                    a_i + eg_path_x*h, jnp.zeros_like(mu), n_inner)[0]
                a_i = man.aff_proj_T(y0, a_hat + h*abi.Kx0_adj(t-h, h, y0, y, alp, a_hat))
                g_phi_a += h*abi.Kalp_adj(t-h, h, y0, y, alp, a_hat)
            else:
                a_hat = self.solve_F_ymu_adj(
                    t, h, y0, y, mu, alp,
                    a_i, jnp.zeros_like(mu), n_inner)[0]
                a_i = man.aff_proj_T(
                    y0,
                    a_hat
                    + h*abi.Kx0_adj(t-h, h, y0, y, alp, a_hat))
                g_phi_a += h*abi.Kalp_adj(t-h, h, y0, y, alp, a_hat)

            y = y0.copy()
            # mu = mu0.copy()
            t -= h
        egf_alp_tot = egf_alp0 + g_path_sum_a + g_phi_a + self.da_x_0_T(alp, a_i)
        return y, y_final, f_final, path_sum, f_final+path_sum, egf_alp0, \
            g_path_sum_a, g_phi_a, self.da_x_0_T(alp, a_i), egf_alp_tot, path_sum1, path_sum0
    

    ret2 = adjoint_gradient(ode, alp,
                                lambda t, w, alp: (
                                    fast_cost(t, w, alp, ode,
                                              RR[:n_train], ZR[:n_train], ZZ[:n_train],
                                              t0, h, l2reg),
                                    *jax.grad(fast_cost, argnums=(1, 2))(
                                        t, w, alp, ode,
                                        RR[:n_train], ZR[:n_train], ZZ[:n_train],
                                        t0, h, l2reg)),
                                lambda t, w, alp: (0, jnp.zeros_like(w), jnp.zeros_like(alp)),
                                (t0, t0+n_train*h, n_train, n_inner))

    ret_all = ode.integrate(alp,
                            lambda t, w, alp: (
                                fast_cost(t, w, alp, ode, RR, ZR, ZZ, t0, h, l2reg),
                                *jax.grad(fast_cost, argnums=(1, 2))(
                                    t, w, alp, ode, RR, ZR, ZZ, t0, h, l2reg)),
                            lambda t, w, alp: (0., jnp.zeros_like(w),
                                               jnp.zeros_like(alp)),
                            (t0, t0+(n_train+n_out)*h, n_train+n_out, n_inner))
    """
    print(fcost_t(t0+(n_train+n_out)*h, ret_all[0], alp, ode, R[:n_inss[n_train+n_out]],
                  Z[:n_inss[n_train+n_out]], n_inss, t0, h, l2reg))
    
    print(fast_cost(t0+(n_train+n_out)*h, ret_all[0], alp, ode, RR, ZR, ZZ, t0, h, l2reg))
    """
    return ret, ret_all, ret2


def loss_check_2a(alp, ode, RR, ZR, ZZ, R, Z, n_inss, l2reg, cfg):
    """ Objective function, but also check with out of sample data
    n_inss: total intervals to check. First is zero
    
    """
    n1, p = ode.man.shape
    t0, t_final, n_train, n_out, n_inner = cfg

    h = (cfg[1] - cfg[0])/(n_inss.shape[0]-1)
    # print(h)
    def adjoint_gradient(self, alp,
                         fg_path_pay_off,
                         fg_final_pay_off,
                         params):
        abi = self.ambient_integrator
        man = self.man
        t0, t_final, n_div, n_inner = params
        h = t_final / n_div
        y0 = self.x_0(alp)
        y = y0.copy()
        mu = self.initialize_mu()

        t = t0
        path_sum0 = 0.
        for _ in range(n_div):
            y, mu = self.forward_step(t, h, y0, y, mu, alp, n_inner)
            f_path0 = fast_cost(t+h, y, alp, self, RR[:n_train], ZR[:n_train], ZZ[:n_train],
                                t0, h, l2reg)
            path_sum0 += f_path0*h
            
            y0 = y.copy()
            t += h

        f_final, egf_x, egf_alp0 = fg_final_pay_off(t, y, alp)
        a_i = egf_x
        y_final = y[...]
        path_sum = jnp.array(0.)
        path_sum1 = jnp.array(0.)
        g_path_sum_a = jnp.zeros_like(alp)
        g_phi_a = jnp.zeros_like(alp)

        for i in range(n_div):
            y0, mu = self.backward_step(t, h, y0, y, mu, alp, n_inner)

            if fg_path_pay_off:
                # _, _, gvfa = self.dxa_vector_field_adjoint(t, y, alp, a_i)
                f_path, eg_path_x, eg_path_a = fg_path_pay_off(t, y, alp)
                f_path1 = fast_cost(t, y, alp, self, RR[:n_train], ZR[:n_train], ZZ[:n_train],
                                    t0, h, l2reg)
                # print(f_path1*h)
                g_path_sum_a += eg_path_a*h
                path_sum += f_path*h
                path_sum1 += f_path1*h                

                # g_path_sum_x += eg_path_x*h
                # a_i = a_i+ eg_path_x*h
                a_hat = self.solve_F_ymu_adj(
                    t, h, y0, y, mu, alp,
                    a_i + eg_path_x*h, jnp.zeros_like(mu), n_inner)[0]
                a_i = man.aff_proj_T(y0, a_hat + h*abi.Kx0_adj(t-h, h, y0, y, alp, a_hat))
                g_phi_a += h*abi.Kalp_adj(t-h, h, y0, y, alp, a_hat)
            else:
                a_hat = self.solve_F_ymu_adj(
                    t, h, y0, y, mu, alp,
                    a_i, jnp.zeros_like(mu), n_inner)[0]
                a_i = man.aff_proj_T(
                    y0,
                    a_hat
                    + h*abi.Kx0_adj(t-h, h, y0, y, alp, a_hat))
                g_phi_a += h*abi.Kalp_adj(t-h, h, y0, y, alp, a_hat)

            y = y0.copy()
            # mu = mu0.copy()
            t -= h
        egf_alp_tot = egf_alp0 + g_path_sum_a + g_phi_a + self.da_x_0_T(alp, a_i)
        return y, y_final, f_final, path_sum, f_final+path_sum, egf_alp0, \
            g_path_sum_a, g_phi_a, self.da_x_0_T(alp, a_i), egf_alp_tot, path_sum1, path_sum0
    

    ret2 = adjoint_gradient(ode, alp,
                                lambda t, w, alp: (
                                    fast_cost(t, w, alp, ode,
                                              RR[:n_train], ZR[:n_train], ZZ[:n_train],
                                              t0, h, l2reg),
                                    *jax.grad(fast_cost, argnums=(1, 2))(
                                        t, w, alp, ode,
                                        RR[:n_train], ZR[:n_train], ZZ[:n_train],
                                        t0, h, l2reg)),
                                lambda t, w, alp: (0, jnp.zeros_like(w), jnp.zeros_like(alp)),
                                (t0, t0+n_train*h, n_train, n_inner))

    return ret2



@jax.jit(static_argnums=1)
def loss_check_fast(alp, ode, RR, ZR, ZZ, n_inss, l2reg, cfg):
    """ Objective function, but also check with out of sample data
    """
    n1, p = ode.man.shape
    t0, t_final, n_train, n_out, n_inner = cfg

    h = (cfg[1] - cfg[0])/(n_inss.shape[0]-1)
    y0 = ode.x_0(alp)
    y = y0[...]
    mu = ode.initialize_mu()

    t = t0
    spl_sum = jnp.zeros(2)
    cost = jnp.zeros(2)
    
    for i in range(RR.shape[0]):
        y, mu = ode.forward_step(t, h, y0, y, mu, alp, n_inner)
        # f_path, _, _ = fg_path_pay_off(t+h, y, alp)
        beta = y[:-1, :] @ y[-1, :]
        # pos = (i >= n_train).astype(jnp.int32)

        # i1 = jnp.rint((t+h-t0)/h).astype(int) - 1
        # print(i, i1)
        # valcost1 = fast_cost(t+h, y, alp, ode, RR, ZR, ZZ, t0, h, l2reg)
        
        val = (RR[i] - 2 * beta @ ZR[i] + beta @ ZZ[i] @ beta)
        valcost = val + l2reg*jnp.sum(ode.vector_field(t, y, alp)**2)
        # print(f"{i} {valcost}, {valcost1}")
        
        spl_sum, cost = jax.lax.cond(
            i < n_train,
            lambda: (spl_sum.at[0].add(val),
                     cost.at[0].add(h*valcost)),
            lambda: (spl_sum.at[1].add(val),
                     cost.at[1].add(h*valcost)),
        )

        y0 = y[...]
        t += h
    idx = jnp.arange(RR.shape[0])
    denom = jnp.array([jnp.sum(jnp.where(idx < n_train, RR, 0)),
                       jnp.sum(jnp.where(idx >= n_train, RR, 0))])

    spl_R2 = 1 - spl_sum / denom
    # in_spl_R2 = 1 - spl_sum[0]/RR[:n_train+1]
    # out_spl_R2 = 1 - spl_sum[1]/RR[n_train+1:]

    return cost, cost.sum(), spl_sum, denom, spl_R2
    
    """
    ret = ode.integrate(alp,
                        lambda t, w, alp: (
                            fast_cost(t, w, alp, ode, RR, ZR, ZZ,
                                      t0, h, l2reg),
                            *jax.grad(fast_cost, argnums=(1, 2))(
                                t, w, alp, ode, RR, ZR, ZZ,
                                n_inss[:n_train], t0, h, l2reg)),
                        lambda t, w, alp: (
                            0.,
                            jnp.zeros_like(w),
                            jnp.zeros_like(alp)),
                        (t0, t0+n_train*h, n_train, n_inner))

    ret_all = ode.integrate(alp,
                            lambda t, w, alp: (
                                fast_cost(t, w, alp, ode, RR, ZR, ZZ, n_inss, t0, h, l2reg),
                                *jax.grad(fast_cost, argnums=(1, 2))(
                                    t, w, alp, ode, RR, ZR, ZZ, n_inss, t0, h, l2reg)),
                            lambda t, w, alp: (0., jnp.zeros_like(w),
                                               jnp.zeros_like(alp)),
                            (t0, t0+(n_train+n_out)*h, n_train+n_out, n_inner))
    """
    
    return ret, ret_all



def loss_nograd(alp, ode, R, Z, n_inss, l2reg, extra_cfg):
    """ Objective function
    """
    # l2reg = 1e-2
    t0 = extra_cfg[0]
    
    h = (extra_cfg[1] - extra_cfg[0])/(n_inss.shape[0]-1)
    ret = ode.integrate(alp,
                        lambda t, w, alp: (
                            fcost_t(t, w, alp, ode, R, Z, n_inss, t0, h, l2reg),
                            *jax.grad(fcost_t, argnums=(1, 2))(t, w, alp, ode, R, Z, n_inss, t0, h, l2reg)),
                        lambda t, w, alp: (0, jnp.zeros_like(w), jnp.zeros_like(alp)),
                        extra_cfg)

    return ret[-1], ret[0]


@jit
def safe_update(param, loss):
    is_nan = jnp.isnan(loss)
    dlt = 1e-7
    
    def true_fn(param):
        return dlt*jnp.ones(param.shape)

    def false_fn(param):
        return param

    param = jax.lax.cond(is_nan, true_fn, false_fn, param)
    return param


# @jit(static_argnames=("optimizer", "ode", "cfg"))
def train_step(alp, optimizer, opt_state, ode, R: jnp.ndarray, Z: jnp.ndarray, n_inss, cfg):
    """ restrict R, Z, n_inss to training period only.
    """
    # Automatically computes gradients for all items marked as nnx.Param
    mnf = ode.man
    n1, p = mnf.shape
    loss, grads, y_final = loss_fn(alp, ode, R, Z, n_inss, cfg)
    # x0 = ode.x_0(alp)
    # dx0new = ode.man.hproj(x0, grads[:n1*p].reshape(n1, p))
    # vfnew = ode.man.hproj(x0, dx0new + grads[n1*p:].reshape(n1, p))
    # grads = jnp.concatenate([dx0new.ravel(), vfnew.ravel()])
    # grads = safe_update(grads, loss)
    
    updates, opt_state = optimizer.update(grads, opt_state, alp)
    alp = optax.apply_updates(alp, updates)
    return loss, jla.norm(grads), alp


def test():
    key = RandomKey(0)

    # rnorm = nnx.RngStream(rngs)
    # rngs.params.normal

    n = 5
    p = 3
    metric_pars = jnp.array([1., .5, 1.])

    mnf = Factor((n+1, p), metric_pars)
    x = mnf.rand_point(key)
    B = key.randn((n+1-p, p))

    def gen_vec(self, x, B):
        alp0, alp1, alp2 = self.metric_pars
        x1p = make_complement_basis(x[:-1, :])
        return jnp.concatenate(
            [alp2/alp1*x[:-1, :]@asym(B[-1:, :].T@x[-1:, :]) + x1p@B[:-1, :],
             B[-1:, :]], axis=0)

    vv = gen_vec(mnf, x, B)
    print(mnf.hproj(x, vv) - vv)

    print(cz(mnf.tangent_map(x, B) - vv))

    qq = mnf.rand_ambient(key)

    def jpolar_jvp2(primals, tangents):
        (q,), (dq,) = primals, tangents
        ei, ev = jla.eigh(q.T@q)
        vsig = jnp.sqrt(ei)
        # sig = ev@(vsig[:, None]*ev.T)
        isig = ev@((1/vsig)[:, None]*ev.T)
        # print(q@sig)
        m = ev.T@(q.T@dq + dq.T@q)@ev
        # dsig = ev@(m/(vsig[:, None] + vsig[None, :]))@ev.T
        return q@isig, dq@isig \
            - q@ev@((1/vsig)[:, None]*(m/(vsig[:, None] + vsig[None, :]))*(1/vsig)[None, :])@ev.T


    z_batch = jnp.ones((1, n+1))
    y_batch = jnp.ones((1, p))

    w0 = mnf.rand_point(key)
    omg = mnf.rand_ambient(key)
    omg1 = mnf.rand_ambient(key)
    omg2 = mnf.rand_ambient(key)

    # grad is nan if dont randomize. Why ? b/c eigenvalues are not distinct
    print(jnp.sum(omg1*mnf.d_approx_nearest_T(omg, omg2)))
    print(jnp.sum(mnf.d_approx_nearest(omg, omg1)[1]*omg2))

    t0 = 0.
    t_final = .5
    n_div = 20
    n_inner = 10
    extra_cfg = (t0, t_final, n_div, n_inner)

    ode = FactorGeodesicODE(mnf, MidPoint, (w0,))

    alp = key.randn((n+1)*2*p)
    # 4. Bind a single optimizer to the joint container
    optimizer = optax.adam(learning_rate=1e-3)
    
    # first - initial point
    gr1 = jax.grad(lambda alp: jnp.sum(ode.vector_field(0., w0, alp)**2))(alp)
    gr2 = ode.da_vector_field_adj(0., w0, alp, 2*ode.vector_field(0., w0, alp))
    # print(gr1.model.linear2.kernel)
    print(cz(gr1 - gr2))


    dlt = 1e-4
    # dalp = aMLPManifoldParameters(model, mnf)
    dalp = key.randn(alp.shape)

    i_ret = ode.integrate(alp,
                          lambda t, w, alp: (
                              jnp.sum(ode.vector_field(t, w, alp)**2),
                              2*ode.partial_x_vector_field_adj(t, x, alp, ode.vector_field(t, w, alp)),
                              ode.da_vector_field_adj(t, x, alp, 2*ode.vector_field(t, w, alp))),
                          lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                             -2*z_batch.T@(y_batch - z_batch@w),
                                             jax.tree.map(jnp.zeros_like, alp)),
                          extra_cfg)

    
    alp1 = alp + dlt*dalp
    # nnx.update(alp1, jax.tree.map(lambda a, b: a+dlt*b, nnx.state(alp),
    #                              nnx.state(dalp)))

    # print(ode.man.d_approx_nearest(alp.ambient_x_0(), jax.jvp(lambda alp: alp.ambient_x_0(), (alp,), (dalp,))[1])[1])
    print((ode.x_0(alp1) - ode.x_0(alp))/dlt)
    print(ode.da_x_0(alp, dalp)[1])

    i_ret1 = ode.integrate(alp1,
                           lambda t, w, alp: (
                               jnp.sum(ode.vector_field(t, w, alp)**2),
                               2*ode.partial_x_vector_field_adj(t, w, alp, ode.vector_field(t, w, alp)),
                               ode.da_vector_field_adj(t, w, alp, 2*ode.vector_field(t, w, alp))),
                           lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                              -2*z_batch.T@(y_batch - z_batch@w),
                                              jax.tree.map(jnp.zeros_like, alp)),
                           extra_cfg)

    print((i_ret1[-1] - i_ret[-1])/dlt)

    print(jax.jvp(lambda alp: ode.integrate(alp,
                                            lambda t, w, alp: (
                                                jnp.sum(ode.vector_field(t, w, alp)**2),
                                                2*ode.partial_x_vector_field_adj(t, w, alp, ode.vector_field(t, w, alp)),
                                                ode.da_vector_field_adj(t, w, alp, 2*ode.vector_field(t, w, alp))),
                                            lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                                               -2*z_batch.T@(y_batch - z_batch@w),
                                                               jax.tree.map(jnp.zeros_like, alp)),
                                            extra_cfg), (alp,), (dalp,)
                  )[1])
    

    print(jax.jvp(lambda alp: ode.integrate(alp,
                                            lambda t, w, alp: (
                                                jnp.sum(ode.vector_field(t, w, alp)**2),
                                                2*ode.partial_x_vector_field_adj(t, w, alp, ode.vector_field(t, w, alp)),
                                                ode.da_vector_field_adj(t, w, alp, 2*ode.vector_field(t, w, alp))),
                                            lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                                               -2*z_batch.T@(y_batch - z_batch@w),
                                                               jax.tree.map(jnp.zeros_like, alp)),
                                            extra_cfg), (alp,), (dalp,)
                  )[1])

    
    ret = ode.adjoint_gradient(alp,
                               lambda t, w, alp: (
                                   jnp.sum(ode.vector_field(t, w, alp)**2),
                                   2*ode.partial_x_vector_field_adj(t, w, alp, ode.vector_field(t, w, alp)),
                                   ode.da_vector_field_adj(t, w, alp, 2*ode.vector_field(t, w, alp))),
                               lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                                  -2*z_batch.T@(y_batch - z_batch@w),
                                                  jax.tree.map(jnp.zeros_like, alp)),
                               extra_cfg)

    print(ret[-1].dot(dalp))
     
    h = (t_final - t0)/n_div

    print(jax.jvp(lambda alp: ode.integrate(alp,
                                            lambda t, w, alp: (
                                                jnp.sum(ode.vector_field(t, w, alp)**2),
                                                2*ode.partial_x_vector_field_adj(t, w, alp, ode.vector_field(t, w, alp)),
                                                ode.da_vector_field_adj(t, w, alp, 2*ode.vector_field(t, w, alp))),
                                            lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                                               -2*z_batch.T@(y_batch - z_batch@w),
                                                               jax.tree.map(jnp.zeros_like, alp)),
                                            (t0, t0+h, 1, n_inner)), (alp,), (dalp,)
                  )[1])

    ret1 = ode.adjoint_gradient(alp,
                               lambda t, w, alp: (
                                   jnp.sum(ode.vector_field(t, w, alp)**2),
                                   2*ode.partial_x_vector_field_adj(t, w, alp, ode.vector_field(t, w, alp)),
                                   ode.da_vector_field_adj(t, w, alp, 2*ode.vector_field(t, w, alp))),
                               lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                                  -2*z_batch.T@(y_batch - z_batch@w),
                                                  jax.tree.map(jnp.zeros_like, alp)),
                               (t0, t0+h, 1, n_inner))

    print(ret1[-1].dot(dalp))

    # now check transport
    t1 = .25
    n_out = 10
    t2 = t1 + n_out*(t1-t0)/n_div
    cfg = (t0, t1, n_div, n_inner)
    cfg_a = (t0, t2, n_div+n_out, n_inner)
    cfg_o = (t1, t2, n_out, n_inner)
    
    retjvp = jax.jvp(lambda alp: ode.integrate(alp,
                                            lambda t, w, alp: (
                                                jnp.sum(ode.vector_field(t, w, alp)**2),
                                                2*ode.partial_x_vector_field_adj(t, w, alp, ode.vector_field(t, w, alp)),
                                                ode.da_vector_field_adj(t, w, alp, 2*ode.vector_field(t, w, alp))),
                                            lambda t, w, alp: (jnp.sum((y_batch - z_batch@w)**2),
                                                               -2*z_batch.T@(y_batch - z_batch@w),
                                                               jax.tree.map(jnp.zeros_like, alp)),
                                            cfg), (alp,), (dalp,)
                     )

    def translate_eta(xf0, xf1, alp):
        a_x_0, a_eta_0 = ode._split_alpha(alp)
        v0 = ode.man.hproj(xf0, a_eta_0)
        vx1 = Factor.grass_transport(xf0[:-1, :], xf1[:-1, :], v0[:-1, :])
        return jnp.vstack([vx1, v0[-1, :]])

    def vector_field2(self, t, xf, alp):
        # alf = self.man.metric
        a_x_0, a_eta_0 = self._split_alpha(alp)
        xf0 = self.x_0(alp)
        etaf0 = self.man.hproj(xf0, a_eta_0)
        alp0, alp1, alp2 = self.man.metric_pars
        alf = alp1/alp0
        x = xf[:-1, :]

        x0 = xf0[:-1, :]
        eta0 = etaf0[:-1, :]
        etab0 = etaf0[-1, :]

        vf = jnp.vstack(
                [(2*(alf-1)*x0@x0.T@eta0@x0.T + eta0@x0.T - x0@eta0.T)@x
                 + (1-2*alf)*x@x0.T@eta0,
                 etab0])
        print(self.man.hproj(xf, vf) - vf)

    vector_field2(ode, t1, xf1a, alp)

    from jax.scipy.linalg import expm
    
    vf1 = jax.jvp(lambda t:
                  geodesics(ode.man, ode.x_0(alp), ode.vector_field(t0, ode.x_0(alp), alp), t), (t1,), (1.,))[1]

    

def test_factor_geodesic():
    from jmode.manifolds.grassmann import Grassmann
    n = 5
    p = 3
    gr = Grassmann((n, p))
    key = random.PRNGKey(0)
    x, key = gr.rand_point(key)
    eta, key = gr.rand_vec(key, x)
    
    def ggeo(gr, x, eta):
        n, p = eta.shape
        e_mat = jnp.concatenate(
            [jnp.column_stack([jnp.zeros((p, p)), -eta.T@eta]),
             jnp.column_stack([jnp.eye(p), jnp.zeros((p, p))])])
        return (jnp.column_stack([x, eta]) @ expm(e_mat))[:, :p]
    
    xx = ggeo(gr, x, eta)

    def dggeo(gr, x, eta, t):
        n, p = eta.shape
        e_mat = jnp.concatenate(
            [jnp.column_stack([jnp.zeros((p, p)), -eta.T@eta]),
             jnp.column_stack([jnp.eye(p), jnp.zeros((p, p))])])
        ret0 = (jnp.column_stack([x, eta]) @ expm(t*e_mat))[:, :p]
        ret1 = (jnp.column_stack([x, eta]) @ e_mat @ expm(t*e_mat))[:, :p]
        return ret0, ret1

    print(cz(
        jax.jvp(lambda t: dggeo(gr, x, eta, t)[0], (1.,), (1.,))[1]
        - dggeo(gr, x, eta, 1.)[1]))

    xx1, dxx1 = dggeo(gr, x, eta, 1.)
    # ODE:
    print(cz(eta@(x.T@xx1) - x@(eta.T@xx1) - dxx1))

    eynp = jnp.zeros((n, p)).at[:p, :].set(jnp.eye(p))
    etanp, key = gr.rand_vec(key, eynp)
    
    x1, dx1 = dggeo(gr, eynp, etanp, 1.)
    bb = jnp.zeros((n, n)).at[:, :p].set(etanp).at[:p, :].set(-etanp.T)
    print(cz(bb@x1 - dx1))
    # does it satisfy an


def gen_R_data(self, t0, h, Z, n_inss, alp, key, sigma, n_inner):
    """ Z is characterisitic
    Z is given at points t0 to t_{n-1}
    Gf is combination of (Gamma, factor)
    Gamma is computed at points t0 to t_{n-1}
    noise and Y are at points t1 to t_n
    """
    t = t0
    # n_ins, n_chars, n_time = Z.shape
    # n_time = n_inss.shape[0] - 1
    # n_chars = Z[0].shape[1]
    
    mu = self.initialize_mu()
    Gf0 = self.x_0(alp)
    Gf = Gf0[...]

    R = []

    for i in range(n_inss.shape[0] - 1):
        Zi = Z[n_inss[i]:n_inss[i+1], :]
        R.append(Zi@(Gf[:-1, :]@Gf[-1, :]) + sigma*key.randn(shape=(n_inss[i+1]-n_inss[i], )))
        Gf, mu = self.forward_step(t, h, Gf0, Gf, mu, alp, n_inner)
        Gf0 = Gf[...]

    return jnp.concatenate(R)


def test_consolidate():
    key = RandomKey(0)

    t0 = 0
    t_final = .25 # 3 months of data
    n_train = 60
    n_out = 20
    n_time = n_train + n_out
    n_inner = 5
    h = (t_final - t0)/n_time
    sigma = 1e-1
    extra_cfg = (t0, t_final, n_time, n_inner)
    
    # n_ins, n_fea = (3000, 1000)
    # n_state = 50

    # n_ins, n_fea = (300, 10)
    # n_state = 3

    # allowing
    mean_n_ins = 300
    dev_n_ins = 20
    # append a zero to the beginning for ease of access
    n_inss = jnp.concatenate([
        jnp.zeros(1),
        jnp.rint(key.uniform(shape=(n_time,),
                             minval=mean_n_ins-dev_n_ins,
                             maxval=mean_n_ins+dev_n_ins))]).astype(jnp.int32).cumsum()
    
    tot_n_ins = n_inss[-1]
    
    n_fea = 5
    n_state = 3
    
    metric_pars = jnp.array([1., .5, 1])

    mnf = Factor((n_fea+1, n_state), metric_pars)
    Z = key.randn(shape=(tot_n_ins, n_fea))
    Gfbase = mnf.rand_point(key)
    Gf0a = mnf.rand_point(key)

    Omg = mnf.rand_ambient(key)
    q, _ = jla.qr(key.randn((n_state, n_state)))

    ode = FactorGeodesicODE(mnf, MidPoint, (Gfbase,))
    
    # generate some parameters
    def gen_alpha(key):
        alp_tmp = key.randn(2*n_state*(n_fea+1))
        alp_x_0 = mnf.approx_nearest(Gfbase + 0.1*alp_tmp[:n_state*(n_fea+1)].reshape(mnf.shape))
        alp_eta_0 = mnf.hproj(alp_x_0, alp_tmp[:n_state*(n_fea+1)].reshape(mnf.shape))
        return jnp.concatenate([alp_x_0.reshape(-1), alp_eta_0.reshape(-1)])

    alp_gen = gen_alpha(key)

    l2reg = .1
    # generate data using the model
    # self, t0, h, Z, n_inss, alp, key, sigma, n_inner
    R = gen_R_data(ode, t0, h, Z, n_inss, alp_gen, key, sigma, n_inner)
    
    ret = loss_fn(alp_gen, ode, R, Z, n_inss, l2reg, extra_cfg)
    ret_v = loss_nograd(alp_gen, ode, R, Z, n_inss, l2reg, extra_cfg)
    
    check_gen = loss_check(alp_gen, ode, R, Z, n_inss, l2reg, (t0, t_final, n_train, n_out, n_inner))
    
    val_gen0 = check_gen[-1][-2]

    Gf0a = mnf.rand_point(key)
    alp = jnp.concatenate([Gf0a.ravel(), mnf.rand_hvec(key, Gf0a).ravel()])
    
    optimizer = optax.adam(learning_rate=5e-2)
    opt_state = optimizer.init(alp)

    check_raw = loss_check(alp, ode, R, Z, n_inss, l2reg, (t0, t_final, n_train, n_out, n_inner))
    val_raw0 = check_raw[-1][-2]
    
    print(val_gen0, val_raw0)

    dlt = 1e-4
    retb = ode.integrate(alp,
                         lambda t, w, alp: (
                             fcost_t(t, w, alp, ode, R, Z, n_inss, t0, h, l2reg),
                             *jax.grad(fcost_t, argnums=(1, 2))(t, w, alp, ode, R, Z, n_inss, t0, h, l2reg)),
                         lambda t, w, alp: (0, jnp.zeros_like(w), jnp.zeros_like(alp)),
                         extra_cfg)
    
    p1 = ode.da_vector_field_adj(t0+h*(n_train-.5), retb[0], alp, Gf0a)    
    print(p1)

    dalp = key.randn(alp.shape)

    print(jax.jvp(lambda alp: jnp.sum(ode.vector_field(t0+h*(n_train-.5), retb[0], alp)*Gf0a), (alp,), (dalp,)))

    def da_vector_field(self, t, xf, alp, dalp):
        # alf = self.man.metric
        a_x_0, a_eta_0 = self._split_alpha(alp)
        da_x_0, da_eta_0 = self._split_alpha(dalp)
        
        xf0 = self.x_0(alp)
        dxf0 = self.da_x_0(alp, dalp)[1]
        etaf0 = self.man.hproj(xf0, a_eta_0)
        detaf0 = self.man.d_hproj(xf0, dxf0, a_eta_0) \
            + self.man.hproj(xf0, da_eta_0)
        
        alp0, alp1, alp2 = self.man.metric_pars
        alf = alp1/alp0
        x = xf[:-1, :]

        x0 = xf0[:-1, :]
        dx0 = dxf0[:-1, :]
        
        eta0 = etaf0[:-1, :]
        # etab0 = etaf0[-1, :]

        deta0 = detaf0[:-1, :]
        detab0 = detaf0[-1, :]

        return self.man.hproj(
            xf,
            jnp.vstack(
                [(2*(alf-1)*(dx0@x0.T@eta0@x0.T
                             + x0@dx0.T@eta0@x0.T
                             + x0@x0.T@deta0@x0.T
                             + x0@x0.T@eta0@dx0.T)
                  + deta0@x0.T + eta0@dx0.T
                  - dx0@eta0.T - x0@deta0.T
                  )@x
                 + (1-2*alf)*(x@dx0.T@eta0 + x@x0.T@deta0),
                 detab0]))

    dlt2 = 1e-4
    print(da_vector_field(ode, t0+h*(n_train-.5), retb[0], alp, dalp)
          - (ode.vector_field(t0+h*(n_train-.5), retb[0], alp+dlt2*dalp) - ode.vector_field(t0+h*(n_train-.5), retb[0], alp))/dlt2)

    print(jax.jvp(lambda alp: ode.vector_field(t0+h*(n_train-.5), retb[0], alp),
                  (alp,), (dalp,))[1])

    with jax.debug_nans(True), jax.disable_jit():
        val, tang = jax.jvp(lambda alp: ode.vector_field(t0+h*(n_train-.5), retb[0], alp),
                            (alp,), (dalp,))


    def da_vector_field_adj_dev(self, t, xf, alp, dalp, pp):
        # alf = self.man.metric
        a_x_0, a_eta_0 = self._split_alpha(alp)
        da_x_0, da_eta_0 = self._split_alpha(dalp)
        
        xf0 = self.x_0(alp)
        dxf0 = self.da_x_0(alp, dalp)[1]
        etaf0 = self.man.hproj(xf0, a_eta_0)
        detaf0 = self.man.d_hproj(xf0, dxf0, a_eta_0) \
            + self.man.hproj(xf0, da_eta_0)
        
        alp0, alp1, alp2 = self.man.metric_pars
        alf = alp1/alp0
        x = xf[:-1, :]

        x0 = xf0[:-1, :]
        dx0 = dxf0[:-1, :]
        
        eta0 = etaf0[:-1, :]
        # etab0 = etaf0[-1, :]

        deta0 = detaf0[:-1, :]
        detab0 = detaf0[-1, :]

        pTpp = self.man.hproj_T(xf, pp)
        pTppx = pTpp[:-1, :]
        pTppb = pTpp[-1, :]

        B1 = 2*(alf-1)*(x0.T@eta0@x0.T@x@pTppx.T).T \
            + 2*(alf-1)*eta0@x0.T@x@pTppx.T@x0 \
            + 2*(alf-1)*x@pTppx.T@x0@x0.T@eta0 \
            + x@pTppx.T@eta0 \
            - (eta0.T@x@pTppx.T).T \
            + (1-2*alf)*eta0@pTppx.T@x

        B2 = (x0.T@x@pTppx.T).T \
            + 2*(alf-1)*(x0.T@x@pTppx.T@x0@x0.T).T \
            - x@pTppx.T@x0 \
            + (1-2*alf)*(x@x0.T@pTppx)
        
        
        ret = 0*(jnp.trace(2*(alf-1)*dx0.T@(x0.T@eta0@x0.T@x@pTppx.T).T) \
                 + jnp.trace(2*(alf-1)*dx0.T@eta0@x0.T@x@pTppx.T@x0) \
                 + jnp.trace(2*(alf-1)*dx0.T@x@pTppx.T@x0@x0.T@eta0) \
                 + jnp.trace(dx0.T@x@pTppx.T@eta0) \
                 - jnp.trace(dx0.T@(eta0.T@x@pTppx.T).T) \
                 + jnp.trace((1-2*alf)*dx0.T@eta0@pTppx.T@x)
                 ) \
            + jnp.sum(dx0*B1) \
            \
            + 0*(jnp.trace(deta0.T@(x0.T@x@pTppx.T).T) \
                 + jnp.trace(2*(alf-1)*deta0.T@(x0.T@x@pTppx.T@x0@x0.T).T) \
                 - jnp.trace(deta0.T@x@pTppx.T@x0) \
                 + jnp.trace((1-2*alf)*(x@x0.T@pTppx)@deta0.T)) \
            + jnp.sum(deta0*B2) \
            \
            + jnp.sum(detab0*pTppb)
        print(ret)

    xif = mnf.rand_vec(key, Gf0a)
    etaf = mnf.rand_vec(key, Gf0a)

    def x_hproj(self, xf, omgf, zf):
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

    print(jnp.sum(mnf.d_hproj(Gf0a, xif, etaf)*Omg))
    print(jnp.sum(jax.linear_transpose(lambda xif: mnf.d_hproj(Gf0a, xif, etaf), xif)(Omg)[0]*xif))
    print(jnp.sum(x_hproj(mnf, Gf0a, etaf, Omg)*xif))

    def da_vector_field_adj_dev(self, t, xf, alp, dalp, pp):
        n1, p = xf.shape
        a_x_0, a_eta_0 = self._split_alpha(alp)
        da_x_0, da_eta_0 = self._split_alpha(dalp)
        
        xf0 = self.x_0(alp)
        dxf0 = self.da_x_0(alp, dalp)[1]
        etaf0 = self.man.hproj(xf0, a_eta_0)
        detaf0 = self.man.d_hproj(xf0, dxf0, a_eta_0) \
            + self.man.hproj(xf0, da_eta_0)
        
        alp0, alp1, alp2 = self.man.metric_pars
        alf = alp1/alp0
        x = xf[:-1, :]

        x0 = xf0[:-1, :]
        
        eta0 = etaf0[:-1, :]

        pTpp = self.man.hproj_T(xf, pp)
        pTppx = pTpp[:-1, :]
        pTppb = pTpp[-1, :]

        B1 = 2*(alf-1)*(x0.T@eta0@x0.T@x@pTppx.T).T \
            + 2*(alf-1)*eta0@x0.T@x@pTppx.T@x0 \
            + 2*(alf-1)*x@pTppx.T@x0@x0.T@eta0 \
            + x@pTppx.T@eta0 \
            - (eta0.T@x@pTppx.T).T \
            + (1-2*alf)*eta0@pTppx.T@x

        c = 2 * (alf - 1)
        P = pTppx

        A = x0.T @ x
        B = P.T @ x0
        C = x0.T @ eta0

        B1 = (
            P @ (c * (A.T @ C.T) - x.T @ eta0)
            + eta0 @ (c * (A @ B) + (1 - 2 * alf) * (P.T @ x))
            + x @ (c * (B @ C) + P.T @ eta0)
        )

        B2 = (x0.T@x@pTppx.T).T \
            + 2*(alf-1)*(x0.T@x@pTppx.T@x0@x0.T).T \
            - x@pTppx.T@x0 \
            + (1-2*alf)*(x@x0.T@pTppx)

        # P = pTppx
        # A = x0.T @ x
        # B = x0.T @ P

        B2 = (
            (P + 2 * (alf - 1) * (x0 @ B.T)) @ A.T
            + x @ ((1 - 2 * alf) * B.T - B)
        )
        
        pB1 = jnp.vstack([B1, jnp.zeros(p)])
        pB2 = jnp.vstack([B2, pTppb])
        
        ret = jnp.sum(self.da_x_0_T(alp, pB1)*dalp) \
            + jnp.sum(self.da_x_0_T(alp, x_hproj(self.man, xf0, a_eta_0, pB2))*dalp)  \
            + jnp.sum(jnp.zeros_like(alp).at[n1*p:].set(self.man.hproj_T(xf0, pB2).ravel())*dalp)
        print(ret)
        
    da_vector_field_adj_dev(ode, t0+h*(n_train-.5), retb[0], alp, dalp, Omg)
    print(jnp.sum(da_vector_field(ode, t0+h*(n_train-.5), retb[0], alp, dalp)*Omg))

    def da_vector_field_adj(self, t, xf, alp, pp):
        n1, p = xf.shape
        a_x_0, a_eta_0 = self._split_alpha(alp)

        xf0 = self.x_0(alp)
        etaf0 = self.man.hproj(xf0, a_eta_0)

        alp0, alp1, alp2 = self.man.metric_pars
        alf = alp1/alp0
        x = xf[:-1, :]

        x0 = xf0[:-1, :]
        
        eta0 = etaf0[:-1, :]

        pTpp = self.man.hproj_T(xf, pp)
        P = pTpp[:-1, :]
        pTppb = pTpp[-1, :]

        c = 2 * (alf - 1)

        A = x0.T @ x
        B = P.T @ x0
        C = x0.T @ eta0

        pB1 = jnp.vstack([P @ (c * (A.T @ C.T) - x.T @ eta0)
                          + eta0 @ (c * (A @ B) + (1 - 2 * alf) * (P.T @ x))
                          + x @ (c * (B @ C) + P.T @ eta0),
                          jnp.zeros(p)])
        pB2 = jnp.vstack([(P + 2 * (alf - 1) * (x0 @ B.T)) @ A.T
                          + x @ ((1 - 2 * alf) * B.T - B),
                          pTppb])
        
        return self.da_x_0_T(alp, pB1) \
            + self.da_x_0_T(alp, x_hproj(self.man, xf0, a_eta_0, pB2))  \
            + jnp.zeros_like(alp).at[n1*p:].set(self.man.hproj_T(xf0, pB2).ravel())

    print(jnp.sum(ode.da_vector_field_adj(t0+h*(n_train-.5), retb[0], alp, Omg)*dalp))
    print(jnp.sum(ode.dxa_vector_field(t0+h*(n_train-.5), retb[0], alp, jnp.zeros_like(retb[0]), dalp)[2]*Omg))
    
                     
    # train a few steps
    for i in range(50):
        # train_step(alp, optimizer, ode, R: jnp.ndarray, Z: jnp.ndarray, n_inss, cfg):
        """ restrict R, Z, n_inss to training period only.
        """

        # loss, norm_grads, alp = train_step(alp, optimizer, opt_state, ode, R[:n_inss[n_train]], Z[:n_inss[n_train], :],
        #                                   n_inss[:n_train],
        #                                   (t0, t0+h*n_train, n_train, n_inner))
        loss, grads, y_final = loss_fn(
            alp, ode, R[:n_inss[n_train]],
            Z[:n_inss[n_train], :],
            n_inss[:n_train], l2reg,
            (t0, t0+h*n_train, n_train, n_inner))
        # x0 = ode.x_0(alp)
        # dx0new = ode.man.hproj(x0, grads[:n1*p].reshape(n1, p))
        # vfnew = ode.man.hproj(x0, dx0new + grads[n1*p:].reshape(n1, p))
        # grads = jnp.concatenate([dx0new.ravel(), vfnew.ravel()])
        # grads = safe_update(grads, loss)
    
        # print(grads)
        # print(alp)

        # print(loss)
        if i % 5 == 0:
            rret = loss_check(alp, ode, R, Z, n_inss, l2reg,
                              (t0, t_final, n_train, n_out, n_inner))
            ret, ret_all, ret_out = rret
            
            print(f"Doing i={i}")
            print(f"gen={val_gen0} raw={val_raw0} loss={loss/n_train*n_out} out={ret_out[-2]} out2={ret_all[-2] - ret[-2]}")

        updates, opt_state = optimizer.update(grads, opt_state, alp)
        alp = optax.apply_updates(alp, updates)
            
    rret = loss_check(alp, ode, R, Z, n_inss, l2reg, (t0, t_final, n_train, n_out, n_inner))
    ret, ret_all, ret_out = rret

    print(f"Doing i={i}")
    print(f"gen={val_gen0} raw={val_raw0} loss={loss/n_train*n_out} out={ret_out[-2]} out2={ret_all[-2] - ret[-2]}")
    

def fit_one_period(mnf, key, R, Z, n_inss, n_factors, n_chars,
                   validate_interval, out_sample_interval,
                   n_iter, n_inner, scale, l2reg, lr):

    xf_init = mnf.rand_point(key)
    alp = jnp.concatenate([xf_init.ravel(), mnf.rand_hvec(key, xf_init).ravel()])
    n_tot = n_inss.shape[0] - 1
    n_train = n_tot - validate_interval - out_sample_interval

    ode = FactorGeodesicODE(mnf, MidPoint, (xf_init,))
    optimizer = optax.adam(learning_rate=lr)
    opt_state = optimizer.init(alp)

    t0 = 0.
    h = scale/12.
    t_final = (n_tot+1)*scale/12.
    check_init = loss_check(alp, ode, R, Z,
                            n_inss, l2reg,
                            (t0, t_final, n_train, out_sample_interval, n_inner))
    training_loss_init = check_init[0][-2]
    out_sample_init = check_init[-1][-2]
    
    for i in range(n_iter):
        # train_step(alp, optimizer, ode, R: jnp.ndarray, Z: jnp.ndarray, n_inss, cfg):
        """ restrict R, Z, n_inss to training period only.
        """
        loss, grads, y_final = loss_fn(
            alp, ode, R[:n_inss[n_train]],
            Z[:n_inss[n_train], :],
            n_inss[:n_train+1], l2reg,
            (t0, t0+h*n_train, n_train, n_inner))
        # x0 = ode.x_0(alp)
        # dx0new = ode.man.hproj(x0, grads[:n1*p].reshape(n1, p))
        # vfnew = ode.man.hproj(x0, dx0new + grads[n1*p:].reshape(n1, p))
        # grads = jnp.concatenate([dx0new.ravel(), vfnew.ravel()])
        # grads = safe_update(grads, loss)
    
        # print(grads)
        # print(alp)

        # print(loss)
        if i % 5 == 0:
            rret = loss_check(alp, ode, R, Z,
                              n_inss, l2reg,
                              (t0, t_final, n_train,
                               out_sample_interval, n_inner))
            ret, ret_all, ret_out = rret
            
            print(f"Doing i={i}")
            print(f"initial scaled training loss={training_loss_init/n_train*out_sample_interval} initial out sample={out_sample_init} scaled training loss={loss/n_train*out_sample_interval} out={ret_out[-2]} out2={ret_all[-2] - ret[-2]}")

        updates, opt_state = optimizer.update(grads, opt_state, alp)
        alp = optax.apply_updates(alp, updates)
            
    rret = loss_check(alp, ode, R, Z, n_inss, l2reg,
                      (t0, t_final, n_train, out_sample_interval, n_inner))
    ret, ret_all, ret_out = rret

    print(f"Doing i={i}")
    print(f"initial scaled training loss={training_loss_init/n_train*out_sample_interval} initial out sample={out_sample_init} scaled training loss={loss/n_train*out_sample_interval} out={ret_out[-2]} out2={ret_all[-2] - ret[-2]}")
    
    return ret, ret_all, ret_out


def old_fast_fit_one_period(mnf, alp, R, Z, n_inss, n_factors, n_chars,
                        validate_interval, out_sample_interval,
                        n_iter, n_inner, scale, l2reg, lr):

    # xf_init = mnf.rand_point(key)
    # alp = jnp.concatenate([xf_init.ravel(), mnf.rand_hvec(key, xf_init).ravel()])
    n_tot = n_inss.shape[0] - 1
    n_train = n_tot - validate_interval - out_sample_interval

    ode = FactorGeodesicODE(mnf, MidPoint, (None,))
    optimizer = optax.adam(learning_rate=lr)
    opt_state = optimizer.init(alp)

    t0 = 0.
    h = scale/12.
    t_final = (n_tot+1)*scale/12.

    ZZ, ZR, RR = [], [], []

    for start, stop in zip(n_inss[:-1], n_inss[1:]):
        start, stop = int(start), int(stop)
        z = Z[start:stop]
        r = R[start:stop].ravel()

        ZZ.append(z.T @ z)
        ZR.append(z.T @ r)
        RR.append(r @ r)

    RR = jnp.asarray(RR) # n_inss-1 times (1, 1 )
    ZZ = jnp.stack(ZZ) # (n_inss-1) times n_chars times n_chars
    ZR = jnp.stack(ZR) # (n_inss-1) times n_chars times 1
    
    cost_init, cost_all_init, spl_sum_init, denom_init, spl_R2_init = loss_check_fast(
        alp, ode, RR, ZR, ZZ,
        n_inss, l2reg,
        (t0, t_final, n_train, out_sample_interval, n_inner))
    training_loss_init = cost_init[0]
    out_sample_init = cost_init[1]
    
    for i in range(n_iter):
        # train_step(alp, optimizer, ode, R: jnp.ndarray, Z: jnp.ndarray, n_inss, cfg):
        """ restrict R, Z, n_inss to training period only.
        """
        loss, grads, y_final = loss_fn_fast(
            alp, ode, RR, ZR, ZZ,
            n_inss[:n_train+1], l2reg,
            (t0, t0+h*n_train, n_train, n_inner))
        
        # x0 = ode.x_0(alp)
        # dx0new = ode.man.hproj(x0, grads[:n1*p].reshape(n1, p))
        # vfnew = ode.man.hproj(x0, dx0new + grads[n1*p:].reshape(n1, p))
        # grads = jnp.concatenate([dx0new.ravel(), vfnew.ravel()])
        # grads = safe_update(grads, loss)
    
        # print(grads)
        # print(alp)

        # print(loss)
        if i % 5 == 0:
            rret = loss_check_fast(alp, ode, RR, ZR, ZZ,
                                   n_inss, l2reg,
                                   (t0, t_final, n_train,
                                    out_sample_interval, n_inner))

            cost, cost_all, spl_sum, denom, spl_R2 = rret
            
            print(f"Doing i={i}")
            print(f"initial scaled training loss={training_loss_init/n_train*out_sample_interval} initial out sample={out_sample_init} scaled training loss={cost[0]/n_train*out_sample_interval} out={cost[1]} in_R2={spl_R2[0]} out_R2={spl_R2[1]} grad={jla.norm(grads)} spl_sum={spl_sum}")

        updates, opt_state = optimizer.update(grads, opt_state, alp)
        alp = optax.apply_updates(alp, updates)
            
    rret = loss_check_fast(alp, ode, RR, ZR, ZZ, n_inss, l2reg,
                           (t0, t_final, n_train, out_sample_interval, n_inner))
    cost, cost_all, spl_sum, denom, spl_R2 = rret

    print(f"Doing i={i}")
    print(f"initial scaled training loss={training_loss_init/n_train*out_sample_interval} initial out sample={out_sample_init} scaled training loss={cost[0]/n_train*out_sample_interval} out={cost[1]} in_R2={spl_R2[0]} out_R2={spl_R2[1]} grad={jla.norm(grads)}")
    
    return cost, cost_all, spl_sum, denom, spl_R2, alp, jla.norm(grads)


def fast_fit_one_period(mnf, alp, RR, ZR, ZZ, n_inss, n_factors, n_chars,
                        out_sample_interval,
                        n_iter, n_inner, scale, l2reg, lr):

    # xf_init = mnf.rand_point(key)
    # alp = jnp.concatenate([xf_init.ravel(), mnf.rand_hvec(key, xf_init).ravel()])
    n_tot = n_inss.shape[0] - 1
    n_train = n_tot - out_sample_interval

    ode = FactorGeodesicODE(mnf, MidPoint, (None,))
    optimizer = optax.adam(learning_rate=lr)
    opt_state = optimizer.init(alp)

    t0 = 0.
    h = scale/12.
    t_final = (n_tot+1)*scale/12.

    cost_init, cost_all_init, spl_sum_init, denom_init, spl_R2_init \
        = loss_check_fast(
            alp, ode, RR, ZR, ZZ,
            n_inss, l2reg,
            (t0, t_final, n_train, out_sample_interval, n_inner))
    training_loss_init = cost_init[0]
    out_sample_init = cost_init[1]
    
    for i in range(n_iter):
        # train_step(alp, optimizer, ode, R: jnp.ndarray, Z: jnp.ndarray, n_inss, cfg):
        """ restrict to training period only.
        """
        loss, grads, y_final = loss_fn_fast(
            alp, ode, RR, ZR, ZZ,
            n_inss[:n_train+1], l2reg,
            (t0, t0+h*n_train, n_train, n_inner))
        
        if i % 5 == 0:
            rret = loss_check_fast(alp, ode, RR, ZR, ZZ,
                                   n_inss, l2reg,
                                   (t0, t_final, n_train,
                                    out_sample_interval, n_inner))

            cost, cost_all, spl_sum, denom, spl_R2 = rret
            
            print(f"Doing i={i}")
            print(f"initial scaled training loss={training_loss_init/n_train*out_sample_interval} initial out sample={out_sample_init} scaled training loss={cost[0]/n_train*out_sample_interval} out={cost[1]} in_R2={spl_R2[0]} out_R2={spl_R2[1]} grad={jla.norm(grads)} spl_sum={spl_sum}")

        updates, opt_state = optimizer.update(grads, opt_state, alp)
        alp = optax.apply_updates(alp, updates)
            
    rret = loss_check_fast(alp, ode, RR, ZR, ZZ, n_inss, l2reg,
                           (t0, t_final, n_train, out_sample_interval, n_inner))
    cost, cost_all, spl_sum, denom, spl_R2 = rret

    print(f"Doing i={i}")
    print(f"initial scaled training loss={training_loss_init/n_train*out_sample_interval} initial out sample={out_sample_init} scaled training loss={cost[0]/n_train*out_sample_interval} out={cost[1]} in_R2={spl_R2[0]} out_R2={spl_R2[1]} grad={jla.norm(grads)}")
    
    return cost, cost_all, spl_sum, denom, spl_R2, alp, jla.norm(grads)



def test_market_data():
    import numpy as np
    data_file = "/home/dnguyen/dev/ipca-code/reports/ipca_panels.npz"
    
    with np.load(data_file, allow_pickle=False) as data:
        Z = jnp.asarray(data["Z"])
        R = jnp.asarray(data["R"])
        n_inss = data["n_inss"]          # Keep boundaries on CPU for slicing
        month_years = data["month_years"]  # String labels stay in NumPy

    train_start = '1987-12'
    validate_interval = 0
    out_sample_interval = 12

    n_iter = 100
    n_inner = 5
    
    training_scores = []
    start_idx = jnp.where(month_years == train_start)[0][0]
    training_limit = (month_years.shape[0] - validate_interval
                      - out_sample_interval)
    
    n_chars = Z.shape[1]
    metric_pars = jnp.array([1., .5, 1])
    key = RandomKey(0)

    scale = 1.
    next_step = 12
    l2reg = .1
    lr = 5e-2

    for end_idx in range(start_idx, training_limit, next_step):
        stop = end_idx + 1
        n_factors = 6
        tot_interval = stop + validate_interval + out_sample_interval
        mnf = Factor((n_chars+1, n_factors), metric_pars)

        results = fit_one_period(mnf, key, R[:n_inss[tot_interval]],
                                 Z[:n_inss[tot_interval]],
                                 n_inss[:tot_interval+1], n_factors, n_chars,
                                 validate_interval, out_sample_interval,
                                 n_iter, n_inner, scale, l2reg, lr)
        break
        training_scores.append(results)


def initialize_factor(X, n_factors):
    # X has size n_char times T
    # X@X.T has size n_char times n_char
    # Xstack = jnp.hstack(X)
    U, s, VT = jla.svd(X.T, full_matrices=False)
    # truncate at n_factors, return F, W1 (size n_factors, n_chars
    return X@U[:, :n_factors], U[:, :n_factors].T
        

#@jit
def fit_and_backtest_als(X, RR, ZR, ZZ, n_train, out_sample_interval, n_factors,
                         max_iter, tol):
    factors, _ = initialize_factor(X[:n_train], n_factors)

    ZZ_train = ZZ[:n_train]
    ZR_train = ZR[:n_train]
    RR_train = RR[:n_train]

    n_chars = ZZ.shape[-1]

    def step(state):
        iteration, _, factors, previous_loss, _ = state

        design = jnp.einsum(
            "tk,tl,tpq->kplq", factors, factors, ZZ_train
        ).reshape(n_factors * n_chars, n_factors * n_chars)

        target = jnp.einsum("tk,tp->kp", factors, ZR_train)

        gamma = jla.lstsq(
            design, target.ravel(), rcond=None
        )[0].reshape(n_factors, n_chars)

        gzzg = jnp.einsum("kc,tcd,ld->tkl", gamma, ZZ_train, gamma)
        gzr = jnp.einsum("kc,tc->tk", gamma, ZR_train)

        factors = jax.vmap(
            lambda A, b: jla.lstsq(A, b, rcond=None)[0]
        )(gzzg, gzr)

        beta = factors @ gamma
        loss = jnp.sum(
            RR_train
            - 2 * jnp.einsum("tp,tp->t", beta, ZR_train)
            + jnp.einsum("tp,tpq,tq->t", beta, ZZ_train, beta)
        )

        converged = jnp.abs(previous_loss - loss) <= tol
        return iteration + 1, gamma, factors, loss, converged

    initial = (
        jnp.int32(0),
        jnp.zeros((n_factors, n_chars), dtype=factors.dtype),
        factors,
        jnp.asarray(jnp.inf, dtype=factors.dtype),
        jnp.bool_(False),
    )

    iterations, gamma, factors, loss, converged = jax.lax.while_loop(
        lambda state: (state[0] < max_iter) & ~state[4],
        step,
        initial,
    )

    beta_out = jnp.tile((jnp.mean(factors, axis=0) @ gamma)[None, :], (out_sample_interval, 1))
    loss_out = jnp.sum(
        RR[n_train:]
        - 2 * jnp.einsum("tp,tp->t", beta_out, ZR[n_train:])
        + jnp.einsum("tp,tpq,tq->t", beta_out, ZZ[n_train:], beta_out)
    )
    idx = jnp.arange(RR.shape[0])
    denom = jnp.array([jnp.sum(jnp.where(idx < n_train, RR, 0)),
                       jnp.sum(jnp.where(idx >= n_train, RR, 0))])

    R2 = jnp.array([loss, loss_out])/denom

    return gamma, factors, iterations, loss, converged, loss_out, denom, R2


def old_fit_and_backtest_als(R, Z, X, RR, ZR, ZZ, n_inss, n_train, out_sample_interval, n_factors,
                         max_iter, tol):
    """ Data to n_inss[-1] = R.shape[0] = Z.shape[0]
    n_inss.shape[0] = n_train + out_sample + 1 (first entry of n_inss = 0)
    train in sample.
    predict out sample
    """
    factors, _ = initialize_factor(X[:n_train], n_factors)
    n_chars = Z.shape[1]

    # first step. Train. Go to n_train only
    previous_loss = jnp.inf
    # f2 = 
    # if factor is known
    for _ in range(max_iter):
        # design = sum([
        #    jnp.kron(factors[:, t][None, :], Z[n_inss[t]:n_inss[t+1]])
        #    for t in jnp.arange(n_train)
        #])
        design = jnp.einsum("tk,tl,tpq->kplq", factors[:n_train],
                            factors[:n_train], ZZ[:n_train]).reshape(
            n_factors * n_chars, n_factors * n_chars)
        target = jnp.einsum("tk,tp->kp", factors[:n_train], ZR[:n_train])

        gamma = jla.solve(design, target.ravel()).reshape(n_factors, n_chars)

        gzzg = jnp.einsum("kc,tcd,ld->tkl", gamma, ZZ[:n_train], gamma)
        gzr = jnp.einsum("kc,tc->tk", gamma, ZR[:n_train])
        factors = jax.vmap(jla.solve)(gzzg, gzr)
        beta = jnp.einsum("tk,kc-> tc", factors, gamma)
        loss = (RR[:n_train]
                - 2*jnp.einsum("tc,tc->t", beta, ZR[:n_train])
                + jnp.einsum("tc,tcd,td->t", beta, ZZ[:n_train], beta)
                ).sum()

        print(_, loss)
        if abs(previous_loss - loss) <= tol:
            break
        previous_loss = loss
    return gamma, factors


def make_sufficient_stats(R, Z, n_inss):
    ZZ, ZR, RR, X = [], [], [], []

    for start, stop in zip(n_inss[:-1], n_inss[1:]):
        start, stop = int(start), int(stop)
        z = Z[start:stop]
        r = R[start:stop].ravel()

        ZZ.append(z.T @ z)
        ZR.append(z.T @ r)
        RR.append(r @ r)
        X.append(jla.pinv(ZZ[-1])@ZR[-1])

    RR = jnp.asarray(RR) # n_inss-1 times (1, 1 )
    ZZ = jnp.stack(ZZ) # (n_inss-1) times n_chars times n_chars
    ZR = jnp.stack(ZR) # (n_inss-1) times n_chars times 1
    X = jnp.stack(X)
    return RR, ZR, ZZ, X



def test_market_data_fast():
    import numpy as np
    data_file = "/home/dnguyen/dev/ipca-code/reports/ipca_panels.npz"
    
    with np.load(data_file, allow_pickle=False) as data:
        Z = jnp.asarray(data["Z"])
        R = jnp.asarray(data["R"])
        n_inss = data["n_inss"]          # Keep boundaries on CPU for slicing
        month_years = data["month_years"]  # String labels stay in NumPy

    RR, ZR, ZZ, X = make_sufficient_stats(R, Z, n_inss)
    train_start = '1987-12'
    validate_interval = 0
    out_sample_interval = 12

    n_iter = 400
    n_inner = 30
    
    training_scores = []
    start_idx = jnp.where(month_years == train_start)[0][0]
    training_limit = (month_years.shape[0] - validate_interval
                      - out_sample_interval)
    
    n_chars = Z.shape[1]
    metric_pars = jnp.array([1., .5, 1])
    key = RandomKey(0)

    scale = 1.
    next_step = 12
    l2reg = 1e-2
    lr = 5e-2

    n_factors = 6
    mnf = Factor((n_chars+1, n_factors), metric_pars)
    xf_init = mnf.rand_point(key)
    alp = jnp.concatenate([xf_init.ravel(), mnf.rand_hvec(key, xf_init).ravel()])

    max_iter = 100
    tol = 1e-5

    
    for end_idx in range(start_idx, training_limit, next_step):
        stop = end_idx + 1
        tot_interval = stop + validate_interval + out_sample_interval
    
        gamma, factor, itr, loss, cvg, loss_out, denom, R2 \
            = fit_and_backtest_als(
                X[:tot_interval],
                RR[:tot_interval], ZR[:tot_interval], ZZ[:tot_interval],
                tot_interval-out_sample_interval,
                out_sample_interval, n_factors,  max_iter, tol)

        results = fast_fit_one_period(mnf, alp, R[:n_inss[tot_interval]],
                                      Z[:n_inss[tot_interval]],
                                      n_inss[:tot_interval+1], n_factors, n_chars,
                                      validate_interval, out_sample_interval,
                                      n_iter, n_inner, scale, l2reg, lr)
        cost, cost_all, spl_sum, denom, spl_R2, alp, norm_grads = results
        
        n_iter = 100
        # break
        training_scores.append(results)
        


def test_market_data_test():
    import numpy as np
    data_file = "/home/dnguyen/dev/ipca-code/reports/ipca_panels.npz"
    
    with np.load(data_file, allow_pickle=False) as data:
        Z = jnp.asarray(data["Z"])
        R = jnp.asarray(data["R"])
        n_inss = data["n_inss"]          # Keep boundaries on CPU for slicing
        month_years = data["month_years"]  # String labels stay in NumPy

    train_start = '1987-12'
    validate_interval = 0
    out_sample_interval = 12

    n_iter = 100
    n_inner = 30
    
    training_scores = []
    start_idx = jnp.where(month_years == train_start)[0][0]
    training_limit = (month_years.shape[0] - validate_interval
                      - out_sample_interval)
    
    n_chars = Z.shape[1]
    metric_pars = jnp.array([1., .5, 1])
    key = RandomKey(0)

    scale = 1.
    next_step = 1
    l2reg = .1
    lr = 5e-2

    # test block
    n_factors = 6
    mnf = Factor((n_chars+1, n_factors), metric_pars)
    Gfbase = mnf.rand_point(key)
    
    def gen_alpha(key):
        alp_tmp = key.randn(2*n_factors*(n_chars+1))
        alp_x_0 = mnf.approx_nearest(Gfbase + 0.1*alp_tmp[:n_factors*(n_chars+1)].reshape(mnf.shape))
        alp_eta_0 = mnf.hproj(alp_x_0, alp_tmp[:n_factors*(n_chars+1)].reshape(mnf.shape))
        return jnp.concatenate([alp_x_0.reshape(-1), alp_eta_0.reshape(-1)])

    alp_gen = gen_alpha(key)

    stop = start_idx + 1
    tot_interval = stop + validate_interval + out_sample_interval
    
    xf_init = mnf.rand_point(key)
    # alp = jnp.concatenate([xf_init.ravel(), mnf.rand_hvec(key, xf_init).ravel()])
    # n_tot = n_inss.shape[0] - 1
    # n_train = n_tot - validate_interval - out_sample_interval

    ode = FactorGeodesicODE(mnf, MidPoint, (xf_init,))
    # optimizer = optax.adam(learning_rate=lr)
    # opt_state = optimizer.init(alp)

    t0 = 0.
    h = scale/12.
    # t_final = (n_tot+1)*scale/12.

    sigma = 1e-1

    Rtest = gen_R_data(ode, t0, h, Z[:n_inss[tot_interval]],
                       n_inss[:tot_interval+1], alp_gen, key, sigma, n_inner)
        
    retest = fit_one_period(mnf, key, Rtest,
                            Z[:n_inss[tot_interval]],
                            n_inss[:tot_interval+1], n_factors, n_chars,
                            validate_interval, out_sample_interval,
                            n_iter, n_inner, scale, l2reg, lr)

    retest_fast = fast_fit_one_period(mnf, key, Rtest,
                                      Z[:n_inss[tot_interval]],
                                      n_inss[:tot_interval+1], n_factors, n_chars,
                                      validate_interval, out_sample_interval,
                                      n_iter, n_inner, scale, l2reg, lr)
    
    # END TEST BLOCK

    # test block for fit

    stop = start_idx + 1
    n_factors = 6
    
    xf_init = mnf.rand_point(key)
    alp = jnp.concatenate([xf_init.ravel(), mnf.rand_hvec(key, xf_init).ravel()])

    # start_idx is index of start date in month year.
    # so Z[n_inss[start_idx]:n_inss[start_idx+1]], R[n_inss[start_idx]:n_inss[start_idx+1]] are the instruments chars and return corresponding to start_dates

    # so if we set stop = start_idx + 1, thats is the end of the Z indices.
    # tot_idx = stop + validate_interval + out_sample_interval, so 
    # Z[:n_inss[tot_idx]] is the full data, while n_inss[:tot_idx+1] is the full indices.
    tot_idx = stop + validate_interval + out_sample_interval

    R = R[:n_inss[tot_idx]]
    Z = Z[:n_inss[tot_idx]]
    n_inss = n_inss[:tot_idx+1]

    ZZ, ZR, RR = [], [], []

    for start, stop in zip(n_inss[:-1], n_inss[1:]):
        start, stop = int(start), int(stop)
        z = Z[start:stop]
        r = R[start:stop].ravel()

        ZZ.append(z.T @ z)
        ZR.append(z.T @ r)
        RR.append(r @ r)

    RR = jnp.asarray(RR) # n_inss-1 times (1, 1 )
    ZZ = jnp.stack(ZZ) # (n_inss-1) times n_chars times n_chars
    ZR = jnp.stack(ZR) # (n_inss-1) times n_chars times 1
    

    def compare_one_batch(n_inss, R, Z):
        n_tot = n_inss.shape[0] - 1
        # recover tot_idx
        n_train = n_tot - validate_interval - out_sample_interval
        # tot_interval = stop + validate_interval + out_sample_interval

        ode = FactorGeodesicODE(mnf, MidPoint, (xf_init,))
        optimizer = optax.adam(learning_rate=lr)
        opt_state = optimizer.init(alp)

        t0 = 0.
        h = scale/12.
        t_final = (n_tot)*scale/12.


        # now test function
        w = ode.man.rand_point(key)
        t = key.uniform(1, minval=t0, maxval=t_final)[0]
        print(t)
        val1 = fcost_t(t, w, alp, ode, R, Z, n_inss, t0, h, l2reg)
        val2 = fast_cost(t, w, alp, ode, RR, ZR, ZZ, t0, h, l2reg)
        print(val1)
        print(val2)
        print(val1, val2)
        
        check_init = loss_check(alp, ode, R, Z,
                                n_inss, l2reg,
                                (t0, t_final, n_train, out_sample_interval, n_inner))

        check_init2 = loss_check_2(alp, ode, RR, ZR, ZZ,
                                   n_inss, l2reg,
                                   (t0, t_final, n_train, out_sample_interval, n_inner))

        # work to odx = 11, but not 12. Something is missing.
        odx = 12
        cinit = loss_check_1(alp, ode,
                             R[:n_inss[n_train+odx]], Z[:n_inss[n_train+odx]],
                             n_inss[:n_train+odx+1], l2reg,
                             (t0, t0+h*(n_train+odx), n_train, odx, n_inner))

        cinit2 = loss_check_2(alp, ode,
                              RR[:n_train+odx],
                              ZR[:n_train+odx],
                              ZZ[:n_train+odx],
                              R[:n_inss[n_train+odx]], Z[:n_inss[n_train+odx]],
                              n_inss[:n_train+odx+1], l2reg,
                              (t0, t0+h*(n_train+odx), n_train, odx, n_inner))

        print(cinit2[0][1:], cinit2[1][1:])
        print(cinit[0][1:], cinit[1][1:])

        cinit3 = loss_check_fast(alp, ode,
                                 RR[:n_train+odx], ZR[:n_train+odx],
                                 ZZ[:n_train+odx],
                                 n_inss[:n_train+odx+1], l2reg,
                                 (t0, t0+h*(n_train+odx), n_train, odx, n_inner))

        cinit4 = loss_fn_fast(alp, ode, RR[:n_train], ZR[:n_train], ZZ[:n_train],
                              n_inss[:n_train+1], l2reg,
                              (t0, t0+h*(n_train), n_train, n_inner))
        

        training_loss_init = check_init[0][-2]
        all_init = check_init[1][-2]        
        # out_sample_init = check_init[-1][-2]

        check_init_fast = loss_check_fast(alp, ode, RR, ZR, ZZ,
                                          n_inss, l2reg,
                                          (t0, t_final, n_train, out_sample_interval, n_inner))

        """

        loss, grads, y_final = loss_fn(
            alp, ode, R[:n_inss[n_train]],
            Z[:n_inss[n_train], :],
            n_inss[:n_train+1], l2reg,
            (t0, t0+h*n_train, n_train, n_inner))

        rret = loss_check(alp, ode, R, Z,
                          n_inss, l2reg,
                          (t0, t_final, n_train,
                           out_sample_interval, n_inner))
        ret, ret_all, ret_out = rret
        """
            
    compare_one_batch()
