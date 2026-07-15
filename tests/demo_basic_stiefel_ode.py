from functools import partial


import jax

import jax.numpy as jnp
import jax.numpy.linalg as jla
from jax import random, jvp, grad
import jaxopt
# import optax


from jmode.utils.utils import (grand, tdot, complement_basis_for_vector,
                                   tTdot, esqrtm, sym, unvec_skew, sym2)


from jmode.manifolds.stiefel import Stiefel


from jmode.optimizer.optimizer import rtr, riemannian_steepest_descent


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
    key = random.PRNGKey(0)
    alpha = jnp.array([1., .5])

    msf = Stiefel((n, p), alpha)

    t0 = 0.
    t_final = .5
    n_div = 50

    h = t_final/n_div
    n_inner = 10
    
    a_drift_0, key = grand(key, (2*n*p-1,))
    a_drift_1, key = grand(key, (2*n*p-1,))
    a_x, key = grand(key, (n, p))
    alp = jnp.abs(jnp.concatenate([a_drift_0, a_drift_1, a_x.reshape(-1)]))
    dalp, key = grand(key, alp.shape)

    params = alp, t_final, n_div
        
    stf_ode = ParametrizedStiefelODEBasicTest(
        msf, static_pars=jnp.array([.1, .2]))
    
    x, key = msf.rand_point(key)
    dw, key = grand(key, x.shape)

    xi = msf.aff_proj(x, dw)

    ymu0 = jnp.concatenate([x.reshape(-1), jnp.zeros((p*(p+1))//2)])

    ysolve, musolve = stf_ode.forward_step(t0, h, x, x.copy(), jnp.zeros((p, p)), alp, 10)
    x0, musolve_0 = stf_ode.backward_step(t0+h, h, ysolve.copy(), ysolve, jnp.zeros((p, p)), alp, 10)

    print(cz(x0 - x))

    # check:
    print((ysolve - x)/h)
    print(stf_ode.vector_field(t0, x, alp))

    amat, key = grand(key, (n, n))
    amatg, key = grand(key, (n, n))

    

    def compare_steps(self, x, t, alp, h, n_inner, n_steps):
        y0 = x.copy()
        y = x.copy()
        yeu = x.copy()
        mu = jnp.zeros((p, p))
        
        ymusave = []
        yeusave = []
        for i in range(n_steps):
            y, mu = stf_ode.forward_step(t0, h, x, x.copy(), jnp.zeros((p, p)), alp, 10)
            yeu = self.man._retract(yeu, h*self.vector_field(t, yeu, alp))
            yeusave.append(yeu)
            # print(i, jnp.sqrt(jnp.sum(diff**2) + jnp.sum(diff1**2)))
            
            ymusave.append([y, mu])
            y0 = y.copy()
            t += h
        return ymusave, yeusave, t

    t0 = 0.

    # 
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

    ret = stf_ode.dxa_vector_field_adjoint(t0, x, alp, dw)    
    print(jnp.sum(ret[1]*xi) - jnp.sum(stf_ode.dxa_vector_field(t0, x, alp, xi, dalp)[1]*dw))
    print(jnp.sum(ret[2]*dalp) - jnp.sum(stf_ode.dxa_vector_field(t0, x, alp, xi, dalp)[2]*dw))


    y0 = x.copy()
    xi0, key = msf.rand_vec(key, y0)
    mu0, key = grand(key, (p, p))
    mu0 = sym2(mu0)
    # ymu = jnp.concatenate([y0, mu0], axis=0)

    ret1 = stf_ode.forward_step(t0, h, y0, y0, jnp.zeros((p, p)), alp, 10)
    ymu = jnp.concatenate([ret1[0], ret1[1]], axis=0)

    
    dymu, key = grand(key, (n+p, p))
    dymu = dymu.at[n:, :].set(sym2(dymu[n:, :]))

    
    def df_step_eq_old(self, y0, ymu, t, alp, h, n_inner, dymu):
        """ This is S1, derivative in ymu. True value y of forward_step is given
        """
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]
        dy = dymu[:n, :]
        dmu = dymu[n:, :]
        dalp = jnp.zeros_like(alp)
        
        vf, dvfx, dvfa = self.dxa_vector_field(t+h/2, y, alp, dy, dalp)
        diff = y - 0.5*y@mu \
            - y0 - 0.5*h*(self.vector_field(t+h/2, y0, alp)
                          + vf)
        diff1 = y.T@y - jnp.eye(p)

        d_diff = dy - 0.5*dy@mu - 0.5*y@dmu \
            - 0.5*h*(dvfx)
        d_diff1 = sym2(y.T@dy)
        
        return jnp.concatenate([diff, diff1], axis=0), \
            jnp.concatenate([d_diff, d_diff1], axis=0)


    dret0 = df_step_eq_old(stf_ode, y0, ymu, t0, alp, h, n_inner, dymu)

    def kpp(self, ymu, alp, dymu):
        n, p = stf_ode.man.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]
        dy = dymu[:n, :]
        dmu = dymu[n:, :]

        # rm =  -sym2(y.T@dymu[:n, :]) + dymu[n:, :]
        # ry = dymu[:n, :] + y@rm
        ry = dymu[:n, :] - 0.5*y@dymu[n:, :]
        rm = sym2(y.T@dy)
        return jnp.concatenate([ry, rm], axis=0)

    def kpp_inv(self, ymu, alp, dymu):
        n, p = stf_ode.man.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]
        dy = dymu[:n, :]
        dmu = dymu[n:, :]

        rm =  -sym2(y.T@dymu[:n, :]) + dymu[n:, :]
        ry = dymu[:n, :] - y@sym(y.T@dymu[:n, :]) + 0.5*y@dymu[n:, :]
        return jnp.concatenate([ry, rm], axis=0)

    def kpp_adj(self, ymu, alp, dymu):
        n, p = stf_ode.man.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]
        dy = dymu[:n, :]
        dmu = dymu[n:, :]

        ry = dymu[:n, :] + 2*y@dymu[n:, :]
        rm = -0.5*sym(y.T@dy)
        return jnp.concatenate([ry, rm], axis=0)    
    

    def F_ymu(self, t, h, y0, ymu, alp, n_inner, dymu):
        """ directional derivative of ymu in direction dymu. F_ymu in the paper
        True value y of forward_step is given
        """
        mnf = self.man
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]
        dy = dymu[:n, :]
        dmu = dymu[n:, :]
        dalp = jnp.zeros_like(alp)
        
        # vf, dvfx, dvfa = self.dxa_vector_field(t+h/2, y, alp, dy, dalp)
        diff = y - mnf.n_func(y, mu) - y0 - h*self.K(t, h, y0, y, alp)
        diff1 = mnf.constraint(y)

        d_diff = dy - mnf.d_n_func(y, dy, mu) - mnf.n_func(y, dmu) \
            - h*self.Kx1(t, h, y0, y, alp, dy)
        d_diff1 = mnf.d_constraint(y, dy)
        
        return jnp.concatenate([diff, diff1], axis=0), \
            jnp.concatenate([d_diff, d_diff1], axis=0)
    

    rhs = jax.jvp(lambda ymu: F_ymu(stf_ode, t0, h, y0, ymu, alp, n_inner, dymu)[0],
                  (ymu,), (dymu,))[1]

    print(cz(rhs - F_ymu(stf_ode, t0, h, y0, ymu, alp, n_inner, dymu)[1]))
    
    
    dret1 = stf_ode.F_ymu(t0, h, y0, ymu[:n, :], ymu[n:, :], alp, n_inner, dymu)
    print(cz(dret1[1] - rhs))

    dymu2, key = grand(key, (n+p, p))
    dymu2 = dymu2.at[n:, :].set(sym2(dymu2[n:, :]))

    # print(jnp.sum(kpp_inv(stf_ode, ymu, alp, dymu)*dymu2))
    # stf_ode.man.kpp_inv_adj(ymu[:n, :], ymu[n:, :], alp, dymu2[:n, :], dymu2[n:, :])
    # print(jnp.sum(*dymu))


    dymu_s2 = stf_ode.solve_F_ymu_adjoint(t0, h, y0,
                                          ymu[:n, :], ymu[n:, :],
                                          alp, n_inner, dymu2[:n, :], dymu2[n:, :])
    
    print(jnp.sum(dymu_s2[0]*rhs[:n, :]) + jnp.sum(dymu_s2[1]*rhs[n:, :]))
    print(jnp.sum(dymu*dymu2))

    print(jnp.sum(kpp_inv(stf_ode.man, ymu, alp, dymu)*
                  kpp_adj(stf_ode.man, ymu, alp, dymu2)))

    print(kpp_adj(stf_ode.man, ymu, alp, jnp.concatenate(dymu_s2,axis=0)))

    print(
        jnp.concatenate(
            stf_ode.solve_kpp_inv_F_ymu_adjoint(
                t0, h, y0,
                ymu[:n, :], ymu[n:, :], alp, n_inner,
                dymu2[:n, :], dymu2[n:, :])))

    print(stf_ode.man.kpp_inv_adj(
        ymu[:n, :], ymu[n:, :],
        *stf_ode.solve_kpp_inv_F_ymu_adjoint(
            t0, h, y0,
            ymu[:n, :], ymu[n:, :], alp, n_inner,
            dymu2[:n, :], dymu2[n:, :])))

    def solve_F_ymu_adjoint2(self, tf, h, y0, y, mu, alp, n_inner, ry, rmu):
        """ 
        """
        # n, p = y0.shape
        # ymu = jnp.concatenate([y, mu], axis=0)
        # aiz = jnp.concatenate([ai, jnp.zeros((p, p))], axis=0)
        # problem is we put tf causing confusion.
        return self.man.kpp_inv_adj(
            y, mu,
            *self.solve_kpp_inv_F_ymu_adjoint(tf-h, h, y0, y, mu, alp, n_inner, ry, rmu))
    
    dymu_s2a = solve_F_ymu_adjoint2(stf_ode, t0+h, h, y0,
                                    ymu[:n, :], ymu[n:, :],
                                    alp, n_inner, dymu2[:n, :], dymu2[n:, :])
    
                       

    def solve_df_step(self, y0, ymu, t, alp, h, n_inner, rhs):
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]
        dalp = jnp.zeros_like(alp)

        rm =  - sym2(y.T@rhs[:n, :]) + rhs[n:, :]
        ry = rhs[:n, :] + 0.5*y@rm

        dy = ry.copy()
        dmu = rm.copy()
        
        for i in range(n_inner):
            vf, dvfx, dvfa = self.dxa_vector_field(t+h/2, y, alp, dy, dalp)
            # rm = dmu + sym2((0.5*y.T@dy@mu + 0.5*h*y.T@dvfx))
            # ry = dy - 0.5*dy@mu - 0.5*y@dmu - 0.5*h*dvfx + 0.5*y@lhs1
            # return lhs0 - ry, lhs1 - rm
            
            
            dmu = rm - sym2((0.5*y.T@dy@mu + 0.5*h*y.T@dvfx))
            # dy = ry - 0.5*y@(dmu + sym2((0.5*y.T@dy@mu + 0.5*h*y.T@dvfx))) \
            #    + 0.5*dy@mu + 0.5*y@dmu + 0.5*h*dvfx
            dy = ry - 0.5*y@sym(y.T@dy@mu + h*y.T@dvfx) \
                + 0.5*dy@mu + 0.5*h*dvfx
            
            # dmu = dmunew
            # dy = dynew
        return jnp.concatenate([dy, dmu], axis=0)
    dymu_s2 = solve_df_step(stf_ode, y0, ymu, t0, alp, h, n_inner*20, rhs)
    print(cz(dymu_s2 - dymu))

    def df_mid_step_eq(self, y0, ymu, t, alp, h, n_inner, rymu):
        y = ymu[:n, :]
        mu = ymu[n:, :]
        dalp = jnp.zeros_like(alp)    
        ry = rymu[:n, :]
        rmu = rymu[n:, :]

        vf, dvfx, dvfa = self.dxa_vector_field(t+h/2, y, alp, ry, dalp)
        # lhs1 = rmu + sym2((0.5*y.T@ry@mu + 0.5*h*y.T@dvfx))
        # lhs0 = ry - 0.5*ry@mu - 0.5*y@rmu - 0.5*h*dvfx + 0.5*y@lhs1
        lhs1 = rmu + sym2((0.5*y.T@ry@mu + 0.5*h*y.T@dvfx))
        lhs0 = ry - 0.5*ry@mu - 0.5*y@rmu - 0.5*h*dvfx + 0.5*y@lhs1
        
        return jnp.concatenate([lhs0, lhs1], axis=0)


    def kpp_inv_F_ymu(self, y0, ymu, t, alp, h, n_inner, dymu):
        n, p = stf_ode.man.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]
    
        dy = dymu[:n, :]
        dmu = dymu[n:, :]
        # apply kappa_inv on rhs and on the lhs

        Npymudy = Nfunc_p(y, mu, dy)
        Kx1dy = self.Kx1(t, h, y0, y, alp, dy)
        lhs_m = dmu + Cp(y, Npymudy + h*Kx1dy)        
        lhs_y = dy - Npymudy + Nfunc(y, Cp(y, Npymudy + h*Kx1dy)) - h*Kx1dy
        
        return jnp.concatenate([lhs_y, lhs_m], axis=0)


    diff = F_ymu(stf_ode, y0, ymu, t0, alp, h, n_inner, dymu)[1]    \
        - kpp(stf_ode, ymu, alp, kpp_inv_F_ymu(stf_ode, y0, ymu, t0, alp, h, n_inner, dymu))
    print(diff)
    
    def kpp_inv_F_ymu_adjoint0(self, y0, ymu, t, alp, h, n_inner, dymu2):
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]

        dy2 = dymu2[:n, :]
        dmu2 = dymu2[n:, :]
        """
        rety = ry2 + y@rmu2@mu.T \
            + h*dxa_vector_field_raw_adjoint(
                self, t+h/2, y, alp, y@rmu2 + y@sym(y.T@ry2) - 0.5*ry2) \
            - 0.5*ry2@mu.T + y@sym(y.T@ry2)@mu.T
        retmu = rmu2 - 0.5*sym(y.T@ry2) + sym(y.T@ry2)
        """
        retmu = dmu2 - 0.5*sym(y.T@dy2) + 0.5*sym(y.T@dy2)
        rety = dy2 \
            + y@dmu2.T@mu.T \
            + h*self.dxa_vector_field_raw_adjoint(t+h/2, y, alp,
                                             y@dmu2 + 0.5*y@sym(y.T@dy2) - 0.5*dy2) \
            - 0.5*dy2@mu.T \
            + 0.5*y@sym(y.T@dy2)@mu.T
        
        
        return jnp.concatenate([rety, retmu], axis=0)


    def kpp_inv_F_ymu_adjoint_dev(self, y0, ymu, t, alp, h, n_inner, aymu, dymu):
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]

        ay = aymu[:n, :]
        amu = aymu[n:, :]

        dy = dymu[:n, :]
        dmu = dymu[n:, :]
        # apply kappa_inv on rhs and on the lhs

        Npymudy = Nfunc_p(y, mu, dy)
        Kx1dy = self.Kx1(t, h, y0, y, alp, dy)
        retmu = amu
        
        Cp_adj_amu = Cp_adj(y, amu)
        CpTNT = Cp_adj(y, Nfunc_adj(y, ay))
        # Cp_adj(y, Nfunc_adj(y, ay))
        s = jnp.sum(dmu*amu) \
            + jnp.sum(dy*ay) \
            + 0*jnp.sum(Npymudy*(-ay+Cp_adj_amu+CpTNT)) \
            + jnp.sum(dy*Nfunc_p_adj(y, mu, -ay+Cp_adj_amu+CpTNT)) \
            - 0*jnp.sum(Npymudy*ay) \
            + 0*jnp.sum(Npymudy*CpTNT) \
            + 0*h*jnp.sum(Kx1dy*(-ay+CpTNT+Cp_adj_amu)) \
            + 0*h*0.5*jnp.sum(
                dy*
                self.dxa_vector_field_raw_adjoint(
                    t+h/2, y, alp,
                    Cp_adj_amu + CpTNT - ay)) \
            + h*jnp.sum(dy*self.Kx1_adjoint(t, h, y0, y, alp, (-ay+CpTNT+Cp_adj_amu))) \
            - h*0*jnp.sum(Kx1dy*ay) \
            + h*0*jnp.sum(Kx1dy*Cp_adj_amu)
            
        return s
        

        """
        rety = ay - Nfunc_p_adj(y, mu, ay) \
            + Nfunc_p_adj(y, mu, CpTNT) + h*self.Kx1_adjoint(t, h, y0, y, alp, CpTNT) \
            + Nfunc_p_adj(y, mu, Cp_adjdmu) \
            + h*self.Kx1_adjoint(t, h, y0, y, alp, Cp_adjdmu) 
        
        return jnp.concatenate([rety, retmu], axis=0)
        """

    rhs2 = kpp_inv_F_ymu_adjoint(stf_ode, y0, ymu, t0, alp, h, n_inner, dymu2)
    

    aymu2 = jnp.concatenate(stf_ode.solve_F_ymu_adjoint(t0+h, h, y0, ymu[:n, :], ymu[n:, :], alp, n_inner, dymu2[:n, :], dymu2[n:, :]), axis=0)
    print(jnp.sum(stf_ode.F_ymu(t0, h, y0, ymu[:n, :], ymu[n:, :],
                                alp, n_inner, dymu)[1]*aymu2))
    print(jnp.sum(dymu*dymu2))
    
    def d_y0_forward_step_adjoint(self, tf, h, y0, y, mu, alp, n_inner, ai):
        """ derivative of forward in y0. True value y of forward_step is given
        """
        p = y0.shape[1]
        # ymu = jnp.concatenate([y, mu], axis=0)
        # aiz = jnp.concatenate([ai, jnp.zeros((p, p))], axis=0)
        ahf = self.solve_F_ymu_adjoint(tf-h, h, y0, y, mu, alp, n_inner,
                                       ai, jnp.zeros((p, p)))[0]
        
        return self.man.aff_proj(y0, ahf + h*self.Kx0_adjoint(tf-h, h, y0, y, alp, ahf))
        
    
    xcp = y0.copy()
    y1, mu1 = stf_ode.forward_step( t0, h, y0, xcp, jnp.zeros((p, p)), alp, 10)
    ret = jax.jvp(lambda y0: jnp.sum(stf_ode.forward_step(t0, h, y0, xcp, jnp.zeros((p, p)), alp, 10)[0]*dw),
                  (y0,), (xi0,)
                  )[1]
    print(ret)
    print(jnp.sum(d_y0_forward_step_adjoint(stf_ode, t0+h, h, y0, y1, mu1, alp, n_inner, dw)*xi0))

    def d_alp_forward_step_adjoint(self, tf, h, y0, y, mu, alp, n_inner, ai):
        """ partial derivative of y in in alpha
        """
        p = y0.shape[1]
        # ymu = jnp.concatenate([y, mu], axis=0)
        # aiz = jnp.concatenate([ai, jnp.zeros((p, p))], axis=0)
        # need to be tf here.
        ahf = self.solve_F_ymu_adjoint(tf, h, y0, y, mu, alp, n_inner,
                                       ai, jnp.zeros((p, p)))[0]
        
        # return h*self.Kalp_adjoint(tf-h/2, h, y0, y, alp, ahf)
        return 0.5*h*(self.dxa_vector_field_adjoint(tf-h/2, y0, alp, ahf)[2]
                      + self.dxa_vector_field_adjoint(tf-h/2, y, alp, ahf)[2])
        

    reta = jax.jvp(lambda alp: jnp.sum(stf_ode.forward_step(t0, h, y0, y1, mu1, alp, n_inner)[0]*dw),
                   (alp,), (dalp,)
                   )[1]
    print(reta)
    print(jnp.sum(d_alp_forward_step_adjoint(stf_ode, t0+h, h, y0, y1, mu1, alp, n_inner*2, dw)*dalp))

    def solve_df_mid_step_eq_adjoint(self, y0, ymu, t, alp, h, n_inner, rhs2):
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]

        ry2 = rhs2[:n, :]
        rmu2 = rhs2[n:, :]
        
        dy2 = rhs2[:n, :]
        dmu2 = rhs2[n:, :]
        for i in range(n_inner):
            dmu2 = rmu2 + 0.5*sym(y.T@dy2) - 0.5*sym(y.T@dy2)
            # - y@dmu2.T@mu.T + 0.5*dy2@mu.T - 0.5*y@sym(y.T@dy2)@mu.T
            dy2 = ry2 - y@dmu2.T@mu.T \
                + 0.5*dy2@mu.T \
                - 0.5*y@sym(y.T@dy2)@mu.T \
                - h*self.dxa_vector_field_raw_adjoint(
                    t+h/2, y, alp, y@dmu2 + 0.5*y@sym(y.T@dy2) - 0.5*dy2)
        
        return jnp.concatenate([dy2, dmu2], axis=0)
    
    # dymu2a = solve_df_mid_step_eq_adjoint(stf_ode, y0, ymu1, t, alp, h, n_inner//2, rhs2)
    

    def KinvT(self, y0, ymu, t, alp, h, dymu):
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]
        dy = dymu[:n, :]
        dmu = dymu[n:, :]
        ry = - 2*y@dymu[n:, :] + dymu[:n, :] - y@sym(dymu[:n, :].T@y)
        rm = dymu[n:, :] + 0.5*sym(y.T@dymu[:n, :])
        
        return jnp.concatenate([ry, rm], axis=0)
    
    def df_step_a_adjoint(self, y0, y, mu, tf, alp, h, n_inner, ai):
        """ forward step y0 is given y is a guess
        """
        p = y0.shape[1]
        ymu = jnp.concatenate([y, mu], axis=0)
        aiz = jnp.concatenate([ai, jnp.zeros((p, p))], axis=0)
        ahf = KinvT(
            self, y0, ymu, tf-h, alp, h,
            solve_df_mid_step_eq_adjoint(self, y0, ymu, tf-h, alp, h, n_inner, aiz))[:-p, :]
        
        return 0.5*h*(self.dxa_vector_field_adjoint(tf-h/2, y0, alp, ahf)[2]
                      + self.dxa_vector_field_adjoint(tf-h/2, y, alp, ahf)[2])

    print(jnp.sum(df_step_a_adjoint(stf_ode, y0, y1, mu1, t0+h, alp, h, n_inner, dw)*dalp))
    
    
    
    


    
    
    
    
    
    retx = stf_ode.path_simulate(
        alp, dalp,
        None,
        lambda x, alp, dx, dalp: dFG3(t_final, x, alp, dx, dalp, amat),
        (t_final, n_div))

    # a_i, f_final2, path_sum2, tot_val, egf_alp2, dax0ai, egf_alp_tot2
    val = stf_ode.integrate(
        alp, None,
        lambda t, x, alp: jax_FG3(t, x, alp, amat),
        (t0, t_final, n_div, n_inner))

    print(jax.jvp(lambda alp:
                  stf_ode.integrate(
                      alp, None,
                      lambda t, x, alp: jax_FG3(t, x, alp, amat),
                      (t0, t_final, n_div, n_inner))[1],
                  (alp,), (dalp,))[1])
             

    
    ret = stf_ode.adjoint_gradient(
        alp, None,
        lambda t, x, alp: jax_FG3(t, x, alp, amat),
        (t0, t_final, n_div, n_inner))

    print(retx[-1])
    print(ret[-1].dot(dalp))
    
    # with path
    retxg = stf_ode.path_simulate(
        alp, dalp,
        lambda t, x, alp, dx, dalp: dgG3(t, x, alp, dx, dalp, amat),        
        lambda x, alp, dx, dalp: dFG3(t_final, x, alp, dx, dalp, amat),
        (t_final, n_div))

    valg = stf_ode.integrate(
        alp,
        lambda t, x, alp: jax_gG3(t, x, alp, amat),            
        lambda t, x, alp: jax_FG3(t, x, alp, amat),
        (t0, t_final, n_div, n_inner))

    print(jax.jvp(lambda alp:
                  stf_ode.integrate(
                      alp,
                      lambda t, x, alp: jax_gG3(t, x, alp, amat),
                      lambda t, x, alp: jax_FG3(t, x, alp, amat),
                      (t0, t_final, n_div, n_inner))[3],
                  (alp,), (dalp,))[1])

    ret3 = stf_ode.adjoint_gradient(        
        alp,
        lambda t, x, alp: jax_gG3(t, x, alp, amat),            
        lambda t, x, alp: jax_FG3(t, x, alp, amat),
        (t0, t_final, n_div, n_inner))

    print(retxg[-1])
    
    print(ret3[-1].dot(dalp))


def test_fit_data():    
    # fitting data
    
    dvs = 10
    def grid_pay_off(t, x, i, alp, grid_data):
        return jnp.sum((x - grid_data[(i-dvs+1)//dvs])**2), \
            2*(x - grid_data[(i-dvs+1)//dvs]), jnp.zeros_like(alp)

    # pay_off_grid = jnp.arange(dvs-1, n_div, dvs)
    def in_pay_off_grid(i):
        # return (i - dvs + 1) % dvs == 0
        return i % dvs == 0

    grid_data = [ret_steps[0][i*dvs+dvs-1][0] for i in range(n_div//dvs)]
    # time is i
    
    ret_fit = adjoint_gradient(
        stf_ode,
        alp,
        lambda t, x, alp: jax_gG3(t, x, alp, amat),
        lambda t, x, i, alp: grid_pay_off(t, x, i, alp, grid_data),
        in_pay_off_grid,        
        lambda t, x, alp: jax_FG3(t, x, alp, amat),
        (t0, t_final, n_div, n_inner))

    print(jnp.sum(ret_fit[-1]*dalp))
    ret_fit1 = jax.jvp(lambda alp:
                   adjoint_gradient(
                       stf_ode,
                       alp,
                       lambda t, x, alp: jax_gG3(t, x, alp, amat),
                       lambda t, x, i, alp: grid_pay_off(t, x, i, alp, grid_data),
                       in_pay_off_grid,                       
                       lambda t, x, alp: jax_FG3(t, x, alp, amat),
                       (t0, t_final, n_div, n_inner))[4],
                   (alp,), (dalp,))[1]
    print(ret_fit1)

    ret_fit_0 = adjoint_gradient(
        stf_ode,
        alp,
        None,
        lambda t, x, i, alp: grid_pay_off(t, x, i, alp, grid_data),
        in_pay_off_grid,        
        None,
        (t0, t_final, n_div, n_inner))

    print(jnp.sum(ret_fit_0[-1]*dalp))
    ret_fit_0a = jax.jvp(lambda alp:
                   adjoint_gradient(
                       stf_ode,
                       alp,
                       None,
                       lambda t, x, i, alp: grid_pay_off(t, x, i, alp, grid_data),
                       in_pay_off_grid,                       
                       None,
                       (t0, t_final, n_div, n_inner))[4],
                   (alp,), (dalp,))[1]
    print(ret_fit_0a)
    
    
    
    # --- Optimizer setup ---
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adam(learning_rate=1e-3)
    )

    # --- Single update step ---
    # @jax.jit
    @partial(jax.jit, static_argnums=(2, 3, 4, 5, 6, 7))
    def step(alp, opt_state, self, fg_path_pay_off, fg_grid_pay_off,
             in_pay_off_grid,
             fg_final_pay_off,            
             params):
        jit_ad_grad = partial(jax.jit, static_argnums=(1, 2, 3, 4, 5))(
            lambda alp, fg_path_pay_off, fg_grid_pay_off, in_pay_off_grid,
            fg_final_pay_off, params:
            adjoint_gradient(
                self, alp,
                fg_path_pay_off,
                fg_grid_pay_off,
                in_pay_off_grid,
                fg_final_pay_off,
                params))
        ret = jit_ad_grad(
            alp, fg_path_pay_off, fg_grid_pay_off, in_pay_off_grid, fg_final_pay_off, params
        )
        (loss, grad) = ret[4], ret[-1]
        updates, opt_state = optimizer.update(grad, opt_state, alp)
        alp = optax.apply_updates(alp, updates)
        return alp, opt_state, loss

    step(alp, optimizer.init(alp),
         stf_ode,
         lambda t, x, alp: jax_gG3(t, x, alp, amat),
         lambda t, x, i, alp: grid_pay_off(t, x, i, alp, grid_data),
         in_pay_off_grid,
         lambda t, x, alp: jax_FG3(t, x, alp, amat),         
         (t0, t_final, n_div, n_inner))
    # --- Training loop ---
    def optimize_alp(self,
                     alp_init,
                     fg_path_pay_off,
                     fg_grid_pay_off,
                     in_pay_off_grid,
                     fg_final_pay_off,
                     params,
                     n_iters=1000,
                     log_every=100):

        alp = alp_init
        opt_state = optimizer.init(alp)
    
        loss_history = []

        for i in range(n_iters):
            alp, opt_state, loss = step(
                alp, opt_state, self, fg_path_pay_off, fg_grid_pay_off, in_pay_off_grid,
                fg_final_pay_off,                
                params
            )
            loss_history.append(loss)

            if i % log_every == 0:
                print(f"iter {i:4d}  loss {loss:.6f}")

        return alp, loss_history    

    
    ret_opt = optimize_alp(stf_ode,
                           alp,
                           # ret_opt[0],
                           lambda t, x, alp: jax_gG3(t, x, alp, amat),
                           lambda t, x, i, alp: grid_pay_off(t, x, i, alp, grid_data),
                           in_pay_off_grid,
                           lambda t, x, alp: jax_FG3(t, x, alp, amat),
                           (t0, t_final, n_div, n_inner),
                           n_iters=1000,
                           log_every=100)

    ret_opt_fit1 = optimize_alp(stf_ode,
                                jnp.ones_like(alp),
                                # jnp.abs(dalp*alp+dalp),
                                None,
                                lambda t, x, i, alp: grid_pay_off(t, x, i, alp, grid_data),
                                in_pay_off_grid,
                                None,
                                (t0, t_final, n_div, n_inner),
                                n_iters=2000,
                                log_every=100)

    print(stf_ode.x_0(ret_opt_fit1[0]))
    print(stf_ode.x_0(alp))

    print(adjoint_gradient(
        stf_ode,
        ret_opt_fit1[0],
        None,
        lambda t, x, i, alp: grid_pay_off(t, x, i, alp, grid_data),
        in_pay_off_grid,        
        None,
        (t0, t_final, n_div, n_inner)))
    
    ret_steps_fit = compare_steps(stf_ode, stf_ode.x_0(ret_opt_fit1[0]),
                                  t0, ret_opt_fit1[0], h, n_inner, n_div)

    print(ret_steps_fit[0][-1])
    print(ret_steps[0][-1])    


def jk2():    
    def df_step_eq(self, y0, ymu, t, alp, h, n_inner, dymu):
        """ This is S1, derivative in ymu. True value y of forward_step is given
        """
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]
        dy = dymu[:n, :]
        dmu = dymu[n:, :]
        dalp = jnp.zeros_like(alp)
        
        vf, dvfx, dvfa = self.dxa_vector_field(t+h/2, y, alp, dy, dalp)
        diff = y - 0.5*y@mu \
            - y0 - 0.5*h*(self.vector_field(t+h/2, y0, alp)
                          + vf)
        diff1 = y.T@y - jnp.eye(p)

        d_diff = dy - 0.5*dy@mu - 0.5*y@dmu \
            - 0.5*h*(dvfx)
        d_diff1 = sym2(y.T@dy)
        
        return jnp.concatenate([diff, diff1], axis=0), \
            jnp.concatenate([d_diff, d_diff1], axis=0)

    y0 = stf_ode.x_0(alp) 
    mu0, key = grand(key, (p, p))
    mu0 = sym2(mu0)
    ymu = jnp.concatenate([y0, mu0], axis=0)
    dymu, key = grand(key, (n+p, p))
    dymu = dymu.at[n:, :].set(sym2(dymu[n:, :]))

    dymu2, key = grand(key, (n+p, p))
    dymu2 = dymu2.at[n:, :].set(sym2(dymu2[n:, :]))
    

    print(jax.jvp(lambda ymu: df_step_eq(stf_ode, y0, ymu, t0, alp, h, n_inner, dymu)[0],
                  (ymu,), (dymu,))[1])
    print(df_step_eq(stf_ode, y0, ymu, t0, alp, h, n_inner, dymu)[1])


    rhs = jax.jvp(lambda ymu: df_step_eq(stf_ode, y0, ymu, t0, alp, h, n_inner, dymu)[0],
                  (ymu,), (dymu,))[1]

    print(rhs - df_step_eq(stf_ode, y0, ymu, t0, alp, h, n_inner, dymu)[1])

    def K(self, y0, ymu, dymu):
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]
        dy = dymu[:n, :]
        dmu = dymu[n:, :]

        # rm =  -sym2(y.T@dymu[:n, :]) + dymu[n:, :]
        # ry = dymu[:n, :] + y@rm
        ry = dymu[:n, :] - 0.5*y@dymu[n:, :]
        rm = sym2(y.T@dy)
        return jnp.concatenate([ry, rm], axis=0)

    def KT(self, y0, ymu, dymu):
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]
        dy = dymu[:n, :]
        dmu = dymu[n:, :]

        # rm =  -sym2(y.T@dymu[:n, :]) + dymu[n:, :]
        # ry = dymu[:n, :] + y@rm
        ry = dymu[:n, :] + 2*y@dymu[n:, :]
        rm = -0.5*sym(y.T@dy)
        return jnp.concatenate([ry, rm], axis=0)
    
    print(jnp.sum(K(stf_ode, y0, ymu, dymu)*dymu2))
    print(jnp.sum(KT(stf_ode, y0, ymu, dymu2)*dymu))
    

    def Kinv(self, y0, ymu, t, alp, h, dymu):
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]
        dy = dymu[:n, :]
        dmu = dymu[n:, :]

        rm =  -sym2(y.T@dymu[:n, :]) + dymu[n:, :]
        ry = dymu[:n, :] - y@sym(y.T@dymu[:n, :]) + 0.5*y@dymu[n:, :]
        return jnp.concatenate([ry, rm], axis=0)

    print(Kinv(stf_ode, y0, ymu, t, alp, h, K(stf_ode, y0, ymu, t, alp, h, dymu)) - dymu)

    def KinvT(self, y0, ymu, t, alp, h, dymu):
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]
        dy = dymu[:n, :]
        dmu = dymu[n:, :]
        ry = - 2*y@dymu[n:, :] + dymu[:n, :] - y@sym(dymu[:n, :].T@y)
        rm = dymu[n:, :] + 0.5*sym(y.T@dymu[:n, :])
        
        return jnp.concatenate([ry, rm], axis=0)
    

    print(jnp.sum(Kinv(stf_ode, y0, ymu, t, alp, h, dymu)*dymu2))
    print(jnp.sum(KinvT(stf_ode, y0, ymu, t, alp, h, dymu2)*dymu))

    def solve_df_step_dev(self, y0, ymu, t, alp, h, n_inner, dymu, rhs):
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]
        dy = dymu[:n, :]
        dmu = dymu[n:, :]
        
        dalp = jnp.zeros_like(alp)

        rm =  -sym2(y.T@rhs[:n, :]) + rhs[n:, :]
        ry = rhs[:n, :] + 0.5*y@rm

        vf, dvfx, dvfa = self.dxa_vector_field(t+h/2, y, alp, dy, dalp)        
        
        # d_diff = dy - 0.5*dy@mu - 0.5*y@dmu - 0.5*h*(dvfx)  - rhs[:n, :]
        # d_diff1 = sym2(y.T@dy) - rhs[n:, :]
        lhs1 = dmu + sym2((0.5*y.T@dy@mu + 0.5*h*y.T@dvfx))
        lhs0 = dy - 0.5*dy@mu - 0.5*y@dmu - 0.5*h*dvfx + 0.5*y@lhs1
        return lhs0 - ry, lhs1 - rm

    print(solve_df_step_dev(stf_ode, y0, ymu, t, alp, h, n_inner*10, dymu, rhs))

    def solve_df_step_dev2(self, y0, ymu, t, alp, h, n_inner, dymu, rhs, dymu2):
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]
        dy = dymu[:n, :]
        dmu = dymu[n:, :]

        dy2 = dymu2[:n, :]
        dmu2 = dymu2[n:, :]        
        
        dalp = jnp.zeros_like(alp)

        rm =  -sym2(y.T@rhs[:n, :]) + rhs[n:, :]
        ry = rhs[:n, :] + 0.5*y@rm

        vf, dvfx, dvfa = self.dxa_vector_field(t+h/2, y, alp, dy, dalp)        
        
        # d_diff = dy - 0.5*dy@mu - 0.5*y@dmu - 0.5*h*(dvfx)  - rhs[:n, :]
        # d_diff1 = sym2(y.T@dy) - rhs[n:, :]
        lhs1 = dmu + sym2((0.5*y.T@dy@mu + 0.5*h*y.T@dvfx))
        lhs0 = dy - 0.5*dy@mu - 0.5*y@dmu - 0.5*h*dvfx \
            + 0.5*y@dmu \
            + 0.5*y@sym2((0.5*y.T@dy@mu + 0.5*h*y.T@dvfx))
        ret1 = jnp.trace(dmu2.T@lhs1) + jnp.trace(dy2.T@lhs0)
        # return lhs0 - ry, lhs1 - rm
        print(ret1)
        ret1a = jnp.trace(dmu2@dmu.T) \
            + jnp.trace(dmu2@y.T@dy@mu) \
            + h*jnp.trace(dmu2@y.T@dvfx) \
            + jnp.trace(dy2@dy.T) \
            - 0.5*jnp.trace(dy2@mu.T@dy.T) \
            - 0.5*jnp.trace(dy2@dmu@y.T) \
            - 0.5*h*jnp.trace(dy2@dvfx.T) \
            + 0.5*jnp.trace(dy2@dmu@y.T) \
            + 0.5*jnp.trace(dy2@sym2(0.5*y.T@dy@mu + 0.5*h*y.T@dvfx)@y.T)
        
        
        return ret1a

    print(solve_df_step_dev2(stf_ode, y0, ymu, t, alp, h, n_inner*10, dymu, rhs, dymu2))
    print(jnp.sum(Kinv(stf_ode, y0, ymu, t, alp, h, rhs)*dymu2))
    print(jnp.sum(Kinv(stf_ode, y0, ymu, t, alp, h, df_step_eq(stf_ode, y0, ymu, t, alp, h, n_inner, dymu)[1])*dymu2))    
    
    def dxa_vector_field_raw_adjoint(self, t, x, alp, pp):
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        val = self.man.aff_proj(x, self._apply_alpha(t, x, a_drift_0, a_drift_1))
        return self.man.x_aff_proj(x, pp, self._apply_alpha(t, x, a_drift_0, a_drift_1)) \
            + self._apply_alpha_T_dx(t, self.man.aff_proj(x, pp), a_drift_0, a_drift_1)


    def solve_df_step_dev2(self, y0, ymu, t, alp, h, n_inner, dymu, rhs, dymu2):
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]
        dy = dymu[:n, :]
        dmu = dymu[n:, :]

        dy2 = dymu2[:n, :]
        dmu2 = dymu2[n:, :]        
        
        dalp = jnp.zeros_like(alp)

        rm =  -sym2(y.T@rhs[:n, :]) + rhs[n:, :]
        ry = rhs[:n, :] + y@rm
        vf, dvfx, dvfa = self.dxa_vector_field(t+h/2, y, alp, dy, dalp)        
        
        lhs1 = dmu + sym2((0.5*y.T@dy@mu + 0.5*h*y.T@dvfx))
        lhs0 = dy - 0.5*dy@mu - 0.5*y@dmu - 0.5*h*dvfx + 0.5*y@lhs1
        ret1 = jnp.trace(dmu2.T@lhs1) + jnp.trace(dy2.T@lhs0)
        # return lhs0 - ry, lhs1 - rm
        print(ret1)
        ret1a = jnp.trace(dmu2@dmu.T) \
            + jnp.trace(dmu2@y.T@dy@mu) \
            + h*jnp.trace(dmu2@y.T@dvfx) \
            + jnp.trace(dy2@dy.T) \
            - 0.5*jnp.trace(dy2@mu.T@dy.T) \
            - 0.5*jnp.trace(dy2@dmu@y.T) \
            - 0.5*h*jnp.trace(dy2@dvfx.T) \
            + 0.5*jnp.trace(dy2@dmu@y.T) \
            + 0.5*jnp.trace(dy2@sym2(0.5*y.T@dy@mu + 0.5*h*y.T@dvfx)@y.T)

        ret1a = jnp.trace(dmu.T@dmu2) \
            + jnp.trace(dy.T@y@dmu2.T@mu.T) \
            + h*jnp.trace(dvfx.T@y@dmu2) \
            \
            + jnp.trace(dy.T@dy2) \
            - 0.5*jnp.trace(dy.T@dy2@mu.T) \
            - 0.5*jnp.trace(dmu@sym(y.T@dy2)) \
            - 0.5*h*jnp.trace(dvfx.T@dy2) \
            + 0.5*jnp.trace(dmu@sym(y.T@dy2)) \
            + 0.5*jnp.trace(dy.T@y@sym(y.T@dy2)@mu) \
            + 0.5*h*jnp.trace(dvfx.T@y@sym(y.T@dy2))

        ret1a = jnp.trace(dmu@dmu2) \
            - 0.5*jnp.trace(dmu@sym(y.T@dy2)) \
            + 0.5*jnp.trace(dmu@sym(y.T@dy2)) \
            \
            + jnp.trace(dy.T@dy2) \
            + jnp.trace(dy.T@y@dmu2.T@mu.T) \
            + h*jnp.trace(dy.T@dxa_vector_field_raw_adjoint(self, t+h/2, y, alp, y@dmu2 + 0.5*y@sym(y.T@dy2) - 0.5*dy2)) \
            \
            - 0.5*jnp.trace(dy.T@dy2@mu.T) \
            + 0.5*jnp.trace(dy.T@y@sym(y.T@dy2)@mu)
        
        
        retmu = dmu2 - 0.5*sym(y.T@dy2) + 0.5*sym(y.T@dy2)
        rety = dy2 \
            + y@dmu2.T@mu.T \
            + h*dxa_vector_field_raw_adjoint(self, t+h/2, y, alp,
                                             y@dmu2 + 0.5*y@sym(y.T@dy2) - 0.5*dy2) \
            - 0.5*dy2@mu.T \
            + 0.5*y@sym(y.T@dy2)@mu.T
            

        ret1b = jnp.concatenate([rety, retmu], axis=0)
        print(ret1a - jnp.sum(ret1b*dymu))

        # print(jnp.trace(self.dxa_vector_field(t+h/2, y, alp, dy, dalp)[1].T@(
        #    y@dmu2 + y@sym(y.T@dy2) - 0.5*dy2)))

        # print(jnp.trace(dxa_vector_field_raw_adjoint(self, t+h/2, y, alp, (
        #    y@dmu2 + y@sym(y.T@dy2) - 0.5*dy2))@dy.T))
        
        return ret1a
    
    print(solve_df_step_dev2(stf_ode, y0, ymu, t, alp, h, n_inner*10, dymu, rhs, dymu2))
    

    def solve_df_step(self, y0, ymu, t, alp, h, n_inner, rhs):
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]
        dalp = jnp.zeros_like(alp)

        rm =  - sym2(y.T@rhs[:n, :]) + rhs[n:, :]
        ry = rhs[:n, :] + 0.5*y@rm

        dy = ry.copy()
        dmu = rm.copy()
        
        for i in range(n_inner):
            vf, dvfx, dvfa = self.dxa_vector_field(t+h/2, y, alp, dy, dalp)
            # rm = dmu + sym2((0.5*y.T@dy@mu + 0.5*h*y.T@dvfx))
            # ry = dy - 0.5*dy@mu - 0.5*y@dmu - 0.5*h*dvfx + 0.5*y@lhs1
            # return lhs0 - ry, lhs1 - rm
            
            
            dmu = rm - sym2((0.5*y.T@dy@mu + 0.5*h*y.T@dvfx))
            # dy = ry - 0.5*y@(dmu + sym2((0.5*y.T@dy@mu + 0.5*h*y.T@dvfx))) \
            #    + 0.5*dy@mu + 0.5*y@dmu + 0.5*h*dvfx
            dy = ry - 0.5*y@sym(y.T@dy@mu + h*y.T@dvfx) \
                + 0.5*dy@mu + 0.5*h*dvfx
            
            # dmu = dmunew
            # dy = dynew
        return jnp.concatenate([dy, dmu], axis=0)
    
    print(cz(solve_df_step(stf_ode, y0, ymu, t, alp, h, n_inner*20, rhs) - dymu))

    def df_mid_step_eq(self, y0, ymu, t, alp, h, n_inner, rymu):
        y = ymu[:n, :]
        mu = ymu[n:, :]
        dalp = jnp.zeros_like(alp)    
        ry = rymu[:n, :]
        rmu = rymu[n:, :]

        vf, dvfx, dvfa = self.dxa_vector_field(t+h/2, y, alp, ry, dalp)
        # lhs1 = rmu + sym2((0.5*y.T@ry@mu + 0.5*h*y.T@dvfx))
        # lhs0 = ry - 0.5*ry@mu - 0.5*y@rmu - 0.5*h*dvfx + 0.5*y@lhs1
        lhs1 = rmu + sym2((0.5*y.T@ry@mu + 0.5*h*y.T@dvfx))
        lhs0 = ry - 0.5*ry@mu - 0.5*y@rmu - 0.5*h*dvfx + 0.5*y@lhs1
        
        return jnp.concatenate([lhs0, lhs1], axis=0)

    diff = df_step_eq(stf_ode, y0, ymu, t, alp, h, n_inner, dymu)[1]    \
        - K(stf_ode, y0, ymu, t, alp, h, df_mid_step_eq(stf_ode, y0, ymu, t, alp, h, n_inner, dymu))
    print(diff)
    
    
    def df_mid_step_eq_adjoint(self, y0, ymu, t, alp, h, n_inner, dymu2):
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]

        dy2 = dymu2[:n, :]
        dmu2 = dymu2[n:, :]
        """
        rety = ry2 + y@rmu2@mu.T \
            + h*dxa_vector_field_raw_adjoint(
                self, t+h/2, y, alp, y@rmu2 + y@sym(y.T@ry2) - 0.5*ry2) \
            - 0.5*ry2@mu.T + y@sym(y.T@ry2)@mu.T
        retmu = rmu2 - 0.5*sym(y.T@ry2) + sym(y.T@ry2)
        """
        retmu = dmu2 - 0.5*sym(y.T@dy2) + 0.5*sym(y.T@dy2)
        rety = dy2 \
            + y@dmu2.T@mu.T \
            + h*dxa_vector_field_raw_adjoint(self, t+h/2, y, alp,
                                             y@dmu2 + 0.5*y@sym(y.T@dy2) - 0.5*dy2) \
            - 0.5*dy2@mu.T \
            + 0.5*y@sym(y.T@dy2)@mu.T
        
        
        return jnp.concatenate([rety, retmu], axis=0)

    diff = df_step_eq(stf_ode, y0, ymu, t, alp, h, n_inner, dymu)[1]    \
        - K(stf_ode, y0, ymu, t, alp, h, df_mid_step_eq(stf_ode, y0, ymu, t, alp, h, n_inner, dymu))
    
    print(jnp.sum(df_mid_step_eq(stf_ode, y0, ymu, t, alp, h, n_inner, dymu)*dymu2))
    
    print(jnp.sum(df_mid_step_eq_adjoint(stf_ode, y0, ymu, t, alp, h, n_inner, dymu2)*dymu))


    print(jnp.sum(
        df_step_eq(stf_ode, y0, ymu, t, alp, h, n_inner, dymu)[1]*dymu2))

    print(jnp.sum(df_mid_step_eq(stf_ode, y0, ymu, t, alp, h, n_inner, dymu)*
                  KT(stf_ode, y0, ymu, t, alp, h, dymu2)))

    print(jnp.sum(df_mid_step_eq_adjoint(
        stf_ode, y0, ymu, t, alp, h, n_inner,
        KT(stf_ode, y0, ymu, t, alp, h, dymu2))*dymu))
    
    
    print(jnp.sum(df_mid_step_eq_adjoint(stf_ode, y0, ymu, t, alp, h, n_inner,
                                         KT(stf_ode, y0, ymu, t, alp, h, dymu2))*dymu))

    rhs2 = df_mid_step_eq_adjoint(stf_ode, y0, ymu1, t, alp, h, n_inner, dymu2)

    def solve_df_mid_step_eq_adjoint(self, y0, ymu, t, alp, h, n_inner, rhs2):
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]

        ry2 = rhs2[:n, :]
        rmu2 = rhs2[n:, :]
        
        dy2 = rhs2[:n, :]
        dmu2 = rhs2[n:, :]
        for i in range(n_inner):
            dmu2 = rmu2 + 0.5*sym(y.T@dy2) - 0.5*sym(y.T@dy2)
            # - y@dmu2.T@mu.T + 0.5*dy2@mu.T - 0.5*y@sym(y.T@dy2)@mu.T
            dy2 = ry2 - y@dmu2.T@mu.T \
                + 0.5*dy2@mu.T \
                - 0.5*y@sym(y.T@dy2)@mu.T \
                - h*dxa_vector_field_raw_adjoint(
                    self, t+h/2, y, alp, y@dmu2 + 0.5*y@sym(y.T@dy2) - 0.5*dy2)
        
        return jnp.concatenate([dy2, dmu2], axis=0)
    
    dymu2a = solve_df_mid_step_eq_adjoint(stf_ode, y0, ymu1, t, alp, h, n_inner//2, rhs2)

    print(cz(dymu2a - dymu2))

    print(jnp.sum(dymu*dymu2))
    print(jnp.sum(df_step_eq(stf_ode, y0, ymu1, t, alp, h, n_inner, dymu)[1]*
                  KinvT(stf_ode, y0, ymu1, t, alp, h, 
                        solve_df_mid_step_eq_adjoint(stf_ode, y0, ymu1, t, alp, h, n_inner//2, dymu2))))

    def solve_S1(self, y0, y, mu, tf, alp, h, n_inner, ai):
        """ 
        """
        p = y0.shape[1]
        ymu = jnp.concatenate([y, mu], axis=0)
        aiz = jnp.concatenate([ai, jnp.zeros((p, p))], axis=0)
        return KinvT(
            self, y0, ymu, tf-h, alp, h,
            solve_df_mid_step_eq_adjoint(self, y0, ymu, tf-h, alp, h, n_inner, aiz))[:-p, :]
    
    
    
    def df_step_y0_adjoint(self, y0, y, mu, tf, alp, h, n_inner, ai):
        """ derivative in y0. True value y of forward_step is given
        """
        p = y0.shape[1]
        ymu = jnp.concatenate([y, mu], axis=0)
        aiz = jnp.concatenate([ai, jnp.zeros((p, p))], axis=0)
        ahf = KinvT(
            self, y0, ymu, tf-h, alp, h,
            solve_df_mid_step_eq_adjoint(self, y0, ymu, tf-h, alp, h, n_inner, aiz))[:-p, :]
        
        return self.man.aff_proj(y0, ahf + 0.5*h*self.dxa_vector_field_adjoint(tf-h/2, y0, alp, ahf)[1])
    
    ret = jax.jvp(lambda y0: jnp.sum(forward_step(stf_ode, y0, xcp, jnp.zeros((p, p)), t0, alp, h, 10)[0]*dw),
                  (y0,), (xi0,)
                  )[1]
    print(ret)
    print(jnp.sum(df_step_y0_adjoint(stf_ode, y0, y1, mu1, t0+h, alp, h, n_inner, dw)*xi0))

    def df_step_a_adjoint(self, y0, y, mu, tf, alp, h, n_inner, ai):
        """ forward step y0 is given y is a guess
        """
        p = y0.shape[1]
        ymu = jnp.concatenate([y, mu], axis=0)
        aiz = jnp.concatenate([ai, jnp.zeros((p, p))], axis=0)
        ahf = KinvT(
            self, y0, ymu, tf-h, alp, h,
            solve_df_mid_step_eq_adjoint(self, y0, ymu, tf-h, alp, h, n_inner, aiz))[:-p, :]
        
        return 0.5*h*(self.dxa_vector_field_adjoint(tf-h/2, y0, alp, ahf)[2]
                      + self.dxa_vector_field_adjoint(tf-h/2, y, alp, ahf)[2])

    reta = jax.jvp(lambda alp: jnp.sum(forward_step(stf_ode, y0, y1, mu1, t0, alp, h, n_inner)[0]*dw),
                   (alp,), (dalp,)
                   )[1]
    print(reta)
    print(jnp.sum(df_step_a_adjoint(stf_ode, y0, y1, mu1, t0+h, alp, h, n_inner, dw)*dalp))
    
    def func_ode_path_alp(self, t0, t_final, alp, n_div, use_path):
        y0 = self.x_0(alp)
        p = y0.shape[1]        
        y = y0.copy()
        
        mu = jnp.zeros((p, p))
        h = t_final / n_div
        t = t0
        # path_sum = jax_gG3(t, y, alp, amat)[0]*h
        path_sum = 0.
        for _ in range(n_div):
            y, mu = self.forward_step(y0, y, mu, t, alp, h, n_inner)
            t += h
            if use_path:
                path_sum += jax_gG3(t, y, alp, amatg)[0]*h
            y0 = y.copy()
        f_val = jax_FG3(t_final, y, alp, amat)[0]
        return path_sum, f_val, f_val + path_sum

    retjax_path_alp = jax.jvp(lambda alp: func_ode_path_alp(stf_ode, t0, t_final, alp, n_div, False), (alp,), (dalp,))
    n_div2 = 1
    retjax_path_alp2 = jax.jvp(lambda alp: func_ode_path_alp(stf_ode, t0, t_final, alp, n_div2, False), (alp,), (dalp,))
    
    def der_func_ode_path_alp(self, t0, t_final, alp, dalp, n_div, use_path):
        y0, dy0 = self.da_x_0(alp, dalp)
        y = y0.copy()
        h = t_final / n_div
        t = t0
        # path_sum = jax_gG3(t, y, alp, amat)[0]*h
        path_sum = 0.
        der0 = 0.
        der1 = 0.
        mu = jnp.zeros((p, p))
        for _ in range(n_div):
            jy = jax.jvp(lambda alp: self.forward_step(y0, y, mu, t, alp, h, n_inner), (alp,), (dalp,))
            jy0 = jax.jvp(lambda y0: self.forward_step(y0, y, mu, t, alp, h, n_inner), (y0,), (dy0,))
            y = jy[0][0]
            dy = jy[1][0] + jy0[1][0]
            t += h
            if use_path:
                dd = jax_gG3(t, y, alp, amatg)
                path_sum += dd[0]*h
                der0 += h*jnp.sum(dd[2]*dalp)
                der1 += h*jnp.sum(dd[1]*dy)
            y0 = y.copy()
            mu = jy[0][1]
            dy0 = dy
        jf = jax_FG3(t_final, y, alp, amat)
        f_val = jf[0]
        df0 = jnp.sum(jf[2]*dalp)
        df1 = jnp.sum(jf[1]*dy)
        return y, mu, path_sum, f_val, f_val + path_sum, der0, der1, df0, df1, der0 + der1 + df0 + df1

    der2 = der_func_ode_path_alp(stf_ode, t0, t_final, alp, dalp, n_div2, False)
    display(retjax_path_alp2)
    display(der2)
    
    



def compareSimBig():
    n = 1000
    p = 20
    key = random.PRNGKey(0)
    alpha = jnp.array([1., .7])    

    msf = Stiefel(n, p, alpha)

    t0 = 0.
    t_final = .2
    n_div = 200

    h = t_final/n_div
    n_inner = 10

    a_drift_0, key = grand(key, (2*n*p-1,))
    a_drift_1, key = grand(key, (2*n*p-1,))
    a_x, key = grand(key, (n, p))
    alp = jnp.abs(jnp.concatenate([a_drift_0, a_drift_1, a_x.reshape(-1)]))
    dalp, key = grand(key, alp.shape)

    params = alp, t_final, n_div
        
    stf_ode = ParametrizedStiefelODEBasicTest(
        msf, static_pars=jnp.array([.1, .2]))

    amat, key = grand(key, (n, n))
    amatg, key = grand(key, (n, n))
    
    
    x, key = msf.rand_point(key)
    xi, key = msf.rand_vec(key, x)
    
    # sensitivity to path
    def jax_FG3(t, x, alp):
        n_p = x.reshape(-1).shape[0]
        alpm = alp[:n_p].reshape(x.shape)
        return jnp.sum(x*jnp.einsum('ij,jl->il', amat, x) + alpm**2*x, axis=(0, 1)), \
            jnp.einsum('ij,jl->il', amat+amat.T, x) + alpm**2, \
            jnp.zeros_like(alp).at[:n_p].set((2*alpm*x).reshape(-1))

    print(jax.jvp(lambda x: jax_FG3(t_final, x, alp)[0], (x,), (xi,))[1])
    print(jnp.sum(jax_FG3(t_final, x, alp)[1]*xi))

    print(jax.jvp(lambda alp: jax_FG3(t_final, x, alp)[0], (alp,), (dalp,))[1])
    print(jnp.sum(jax_FG3(t_final, x, alp)[2]*dalp))
    
    def jax_gG3(t, x, alp):
        n_p = x.reshape(-1).shape[0]
        alpm1 = alp[1:n_p+1].reshape(x.shape)
        
        return jnp.sum(x*jnp.einsum('ij,jl->il', amatg, x) + t*alpm1**2*x, axis=(0, 1)), \
            jnp.einsum('ij,jl->il', amatg+amatg.T, x) + t*alpm1**2, \
            jnp.zeros_like(alp).at[1:n_p+1].set((t*2*alpm1*x).reshape(-1))

    print(jax.jvp(lambda x: jax_gG3(t_final, x, alp)[0], (x,), (xi,))[1])
    print(jnp.sum(jax_gG3(t_final, x, alp)[1]*xi))

    print(jax.jvp(lambda alp: jax_gG3(t_final, x, alp)[0], (alp,), (dalp,))[1])
    print(jnp.sum(jax_gG3(t_final, x, alp)[2]*dalp))

    def dFG3(t, x, alp, dx, dalp):
        n_p = x.reshape(-1).shape[0]
        alpm = alp[:n_p].reshape(x.shape)
        dalpm = dalp[:n_p].reshape(x.shape)
        
        return jnp.sum(x*jnp.einsum('ij,jl->il', amat, x) + alpm**2*x, axis=(0, 1)), \
            jnp.sum(dx*jnp.einsum('ij,jl->il', amat+amat.T, x) + alpm**2*dx, axis=(0, 1)),\
            jnp.sum(2*alpm*dalpm*x, axis=(0, 1))

    print(dFG3(t_final, x, alp, xi, dalp))
    print(jax_FG3(t_final, x, alp)[0])
    print(jax.jvp(lambda x: jax_FG3(t_final, x, alp)[0], (x,), (xi,))[1])

    print(jax.jvp(lambda alp: jax_FG3(t_final, x, alp)[0], (alp,), (dalp,))[1])
    print(jnp.sum(jax_FG3(t_final, x, alp)[2]*dalp))
    

    def dgG3(t, x, alp, dx, dalp):
        n_p = x.reshape(-1).shape[0]
        alpm1 = alp[1:n_p+1].reshape(x.shape)
        dalpm1 = dalp[1:n_p+1].reshape(x.shape)
        
        return jnp.sum(x*jnp.einsum('ij,jl->il', amatg, x) + t*alpm1**2*x, axis=(0, 1)), \
            jnp.sum(dx*jnp.einsum('ij,jl->il', amatg+amatg.T, x) + t*alpm1**2*dx, axis=(0, 1)),\
            jnp.sum(t*2*alpm1*dalpm1*x)

    print(dgG3(t_final, x, alp, xi, dalp))
    print(jax_gG3(t_final, x, alp)[0])
    
    print(jax.jvp(lambda x: jax_gG3(t_final, x, alp)[0], (x,), (xi,))[1])
    print(jnp.sum(jax_gG3(t_final, x, alp)[1]*xi))

    print(jax.jvp(lambda alp: jax_gG3(t_final, x, alp)[0], (alp,), (dalp,))[1])
    print(jnp.sum(jax_gG3(t_final, x, alp)[2]*dalp))
    
    
    retas3 = adjoint_gradient(stf_ode, alp, jax_gG3,
                              jax_FG3,
                              (t0, t_final, n_div, n_inner))

    ret3 = stf_ode.path_simulate(alp, dalp,
                                  lambda t, x, alp, dx, dalp: dgG3(t, x, alp, dx, dalp),
                                  lambda x, alp, dx, dalp: dFG3(t_final, x, alp, dx, dalp),
                                  (t_final, n_div))

    print(jnp.sum(retas3[-1]*dalp))
    print(ret3[-1])
    


def testStiefel():
    n = 3
    p = 1
    key = random.PRNGKey(0)
    alpha = jnp.array([1., .5])

    msf = Stiefel(n, p, alpha)

    t_final = .2
    n_path = 10000*2
    n_div = 50
    d_coeff = .5

    params = alp, t_final, n_div
    

    x, key = msf.rand_point(key)
    y, key = msf.rand_point(key)

    
    dw, key = grand(key, (n, p))
    dw2, key = grand(key, (n, p))
    xi = msf.aff_proj(x, dw)

    ret2 = msf.d_approx_nearest(dw, dw2)
    
    print(cz(jax.jvp(msf.approx_nearest, (dw,), (dw2,))[1]
             - ret2[1]))

    stf_ode = ParametrizedStiefelODEBasicTest(
        msf, static_pars=jnp.array([.1, .2]))
    t = .1
    a_drift_0, key = grand(key, (2*n*p-1,))
    a_drift_1, key = grand(key, (2*n*p-1,))
    a_x, key = grand(key, (n, p))
    alp = jnp.abs(jnp.concatenate([a_drift_0, a_drift_1, a_x.reshape(-1)]))
    dalp, key = grand(key, alp.shape)
    
    h = .03

    stf_ode.dxa_vector_field_adjoint(t+h/2, y, alp, dw)[1]
    ret = stf_ode.dxa_vector_field_adjoint(t+h/2, y, alp, dw)
    print(jnp.sum(ret[1]*xi) - jnp.sum(stf_ode.dxa_vector_field(t+h/2, y, alp, xi, dalp)[1]*dw))
    
    print(jnp.sum(stf_ode.dxa_vector_field(t+h/2, y, alp, xi, dalp)[1]*dw))
    print(jnp.sum(jax.grad(lambda y: jnp.sum(stf_ode.vector_field(t+h/2, y, alp)*dw))(y)*xi))
    print(jax.jvp(lambda y: jnp.sum(stf_ode.vector_field(t+h/2, y, alp)*dw), (y,), (xi,))[1])

    print(jax.jvp(lambda y: jnp.sum(stf_ode.vector_field(t+h/2, y, alp)*dw), (y,), (xi,))[1])
    print(jnp.sum(stf_ode.dxa_vector_field(t+h/2, y, alp, xi, dalp)[1]*dw))

    def dxa_vector_field_adjoint_dev(self, t, x, alp, dx, dalp, pp):
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        da_drift_0, da_drift_1, da_x = self._split_alpha(dalp)
        # (a_drift_0 + t*a_drift_1)[:, None]*x
        val = self.man.aff_proj(x, self._apply_alpha(t, x, a_drift_0, a_drift_1))
        vvfx = jnp.sum(self.man.x_aff_proj(x, pp, self._apply_alpha(t, x, a_drift_0, a_drift_1))*dx) \
            + jnp.sum(self._apply_alpha_T_dx(t, self.man.aff_proj(x, pp), a_drift_0, a_drift_1)*dx)

        vvfa = jnp.sum(self._apply_alpha_T_da(t, x, self.man.aff_proj_T(x, pp))*dalp)

        return vvfx, vvfa
    
    def dxa_vector_field_adjoint(self, t, x, alp, pp):
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        val = self.man.aff_proj(x, self._apply_alpha(t, x, a_drift_0, a_drift_1))
        gradx = self.man.x_aff_proj(x, pp, self._apply_alpha(t, x, a_drift_0, a_drift_1)) \
            + self._apply_alpha_T_dx(t, self.man.aff_proj(x, pp), a_drift_0, a_drift_1)
        

        grada = self._apply_alpha_T_da(t, x, self.man.aff_proj_T(x, pp))

        # in this case, pp is not tangent
        
        # return val, self.man.aff_proj(x, gradx), grada
        return val, gradx, grada        
        
    ret_dev = dxa_vector_field_adjoint_dev(stf_ode, t+h/2, y, alp, xi, dalp, dw)
    print(jnp.sum(dxa_vector_field_adjoint(stf_ode, t+h/2, y, alp, dw)[1]*xi))

    def d2(y, x, t, h):
        diff = x + 0.5*h*(stf_ode.vector_field(t+h/2, x, alp)
                          + stf_ode.vector_field(t+h/2, y, alp)) - y
        return jnp.sum(diff*diff)

    def egrad_d2(y, x, t, h):
        a_drift_0, a_drift_1, a_x = stf_ode._split_alpha(alp)
        
        diff = x + 0.5*h*(stf_ode.vector_field(t+h/2, x, alp)
                          + stf_ode.vector_field(t+h/2, y, alp)) - y
        gradx = stf_ode.man.x_aff_proj(y, diff, stf_ode._apply_alpha(t+h/2, y, a_drift_0, a_drift_1)) \
            + stf_ode._apply_alpha_T_dx(t+h/2, stf_ode.man.aff_proj(y, diff), a_drift_0, a_drift_1)
        
        # return  h*stf_ode.dxa_vector_field_adjoint(t+h/2, y, alp, diff)[1] - 2*diff
        return  h*gradx - 2*diff

    print(jax.grad(lambda y: d2(y, x, t, h))(y) - egrad_d2(y, x, t, h))
    

    def grad_vector_field_prod(y, t, omg):
        a_drift_0, a_drift_1, a_x = stf_ode._split_alpha(alp)
        
        return stf_ode.man.x_aff_proj(y, omg, stf_ode._apply_alpha(t, y, a_drift_0, a_drift_1)) \
            + stf_ode._apply_alpha_T_dx(t, stf_ode.man.aff_proj(y, omg), a_drift_0, a_drift_1)
        
    print(cz(jax.grad(lambda y: jnp.sum(stf_ode.vector_field(t, y, alp)*dw))(y) - grad_vector_field_prod(y, t, dw)))

    # now test the iterator
    def symmetric_iterate(self, x, t, h):
        """
        x_opt, info = rtr(
            lambda y: d2(y, x, t, h),
            lambda y: egrad_d2(y, x, t, h),
            x,
            manifold=self,
            max_iter=5,
            tol=1e-8,
            verbosity=2
            
        )
        """
        x_opt = riemannian_steepest_descent(
            lambda y: d2(y, x, t, h),
            lambda y: egrad_d2(y, x, t, h),
            x,
            self,
            lr=0.3,
            max_iter=101,
            tol=1e-14,
            verbose=True,
        )
        return x_opt.x

    x1 = symmetric_iterate(msf, x, t, h)
    x0 = symmetric_iterate(msf, x1, t+h, -h)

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

    def hairer_cost(ymu, x, t, h):
        n, p = x.shape
        y1 = ymu[:n*p].reshape(n, p)
        
        mu = unvech(ymu[n*p:], p)
        diff = x + x@mu + 0.5*h*(stf_ode.vector_field(t+h/2, x + x@mu, alp)
                                 + stf_ode.vector_field(t+h/2, y1 - y1@mu, alp)) \
            - y1 + y1@mu
        diff1 = y1.T@y1 - jnp.eye(p)
        # return jnp.concatenate([diff.reshape(-1), diff1.reshape(-1)])
        return jnp.sum(diff**2) + jnp.sum(diff1)

    ymu0 = jnp.concatenate([x.reshape(-1), jnp.zeros((p*(p+1))//2)])
    print(hairer_cost(ymu0, x, t, h))

    def hairer_jac(ymu, x, t, h, dymu):
        n, p = x.shape
        y1 = ymu[:n*p].reshape(n, p)
        mu = unvec_skew(ymu[n*p:])

        dy1 = dymu[:n*p].reshape(n, p)
        dmu = unvec_skew(dymu[n*p:])
        
        diff = x@dmu + 0.5*h*(stf_ode.vector_field(t+h/2, x + x@mu, alp)
                              + stf_ode.vector_field(t+h/2, y1 - y1@mu, alp)) \
            - y1 + y1@mu
        d_diff1 = dy1.T@y1 + y1.T@dy1
        return jnp.concatenate([diff.reshape(-1), d_diff1.reshape(-1)])


    solver = jaxopt.GaussNewton(
        residual_fun=hairer_cost,
        maxiter=50)
    result = solver.run(ymu0, x=x, t=t, h=h)
    print(result.params)
    print(hairer_cost(result.params, x, t, h))

    # run newton
    def hairer_diff(ymu, x, t, h):
        n, p = x.shape
        y1 = ymu[:n*p].reshape(n, p)
        
        mu = unvech(ymu[n*p:], p)
        diff = x + x@mu + 0.5*h*(stf_ode.vector_field(t+h/2, x + x@mu, alp)
                                 + stf_ode.vector_field(t+h/2, y1 - y1@mu, alp)) \
            - y1 + y1@mu
        diff1 = y1.T@y1 - jnp.eye(p)
        return jnp.concatenate(
            [diff.reshape(-1), vech(diff1)])
    
    # quasinewton step.
    def appx_diff(x, a, b):
        return -a + 2*x@b, x.T@a + a.T@x

    xx = x+jnp.ones_like(x)*.1
    a, key = grand(key, (n, p))
    b, key = grand(key, (p, p))
    b = sym(b)

    A, B = appx_diff(xx, a, b)

    @jax.jit
    def solv_appx_diff_long(x, A, B):
        ei, ev = jla.eigh(x.T@x)
        b = 0.5*ev@(1/(ei[:, None] + ei[None, :])*(ev.T@(x.T@A+A.T@x+B)@ev))@ev.T
        return 2*x@b - A, b
    a1, b1 = solv_appx_diff_long(xx, A, B)
    print(cz(a-a1))
    print(cz(b-b1))

    @jax.jit
    def solv_appx_diff(x, A, B):
        b = 0.25*(x.T@A+A.T@x+B)
        return 2*x@b - A, b
    
    
    def hairer_step(x, t, h, n_iters):
        y = x.copy()
        mu = jnp.zeros((p, p))
        for i in range(n_iters):
            diff = x + x@mu + 0.5*h*(stf_ode.vector_field(t+h/2, x + x@mu, alp)
                                     + stf_ode.vector_field(t+h/2, y - y@mu, alp)) \
                                     - y + y@mu
            diff1 = y.T@y - jnp.eye(p)
            # print(i, jnp.sqrt(jnp.sum(diff**2) + jnp.sum(diff1**2)))
            dy, dmu = solv_appx_diff(y, -diff, -diff1)
            y += dy
            mu += dmu
        return y, mu
        
    ysolve, musolve = hairer_step(x, t, h, 10)
    x0, musolve_0 = hairer_step(ysolve, t+h, -h, 10)

    def compare_steps(x, t, alp, h, n_inner, n_steps):
        y0 = x.copy()

        y = x.copy()
        mu = jnp.zeros((p, p))
        
        ymusave = []
        for i in range(n_steps):
            for _ in range(n_inner):
                diff = y0 + y0@mu + 0.5*h*(stf_ode.vector_field(t+h/2, y0 + y0@mu, alp)
                                         + stf_ode.vector_field(t+h/2, y - y@mu, alp)) \
                                         - y + y@mu
                diff1 = y.T@y - jnp.eye(p)
                dy, dmu = solv_appx_diff(y, -diff, -diff1)
                y += dy
                mu += dmu
            print(i, jnp.sqrt(jnp.sum(diff**2) + jnp.sum(diff1**2)))
            ymusave.append([y, mu])
            y0 = y.copy()
            t += h
        return ymusave, t
            
    def test_back_and_forth(x, t, alp, h, n_inner, n_steps):
        y0 = x.copy()

        y = x.copy()
        mu = jnp.zeros((p, p))
        
        ymusave = []
        for i in range(n_steps):
            for _ in range(n_inner):
                diff = y0 + y0@mu + 0.5*h*(stf_ode.vector_field(t+h/2, y0 + y0@mu, alp)
                                         + stf_ode.vector_field(t+h/2, y - y@mu, alp)) \
                                         - y + y@mu
                diff1 = y.T@y - jnp.eye(p)
                dy, dmu = solv_appx_diff(y, -diff, -diff1)
                y += dy
                mu += dmu
            print(i, jnp.sqrt(jnp.sum(diff**2) + jnp.sum(diff1**2)))
            ymusave.append([y, mu])
            y0 = y.copy()
            t += h
        return ymusave, t

    
    n_steps = 50
    t0 = 0
    t_final = .2
    h = t_final/n_steps
    n_inner = 10

    hst = hairer_step(x, t0, h, 1)
    
    ret = test_back_and_forth(x, t0, alp, h, n_inner, n_steps)
    ret2 = test_back_and_forth(ret[0][-1][0], t0+n_steps*h, alp, -h, n_inner, n_steps)

    jax_FG(x, dx)

    print(cz(ret2[0][-1][0] - x))
    ps2 = stf_ode.path_simulate(alp, dalp, None, jax_FG, params[1:])
    print(ps2[1].mean())
    print(ps2[-1].mean())
    
    

    

    aret = stf_ode._split_alpha(alp)

    def _apply_alpha(self, t, x, a_drift_0, a_drift_1):
        n, p = self.man.shape
        ret = (a_drift_0 + t*a_drift_1)[:n*p].reshape(n, p)*x
        return ret + jnp.zeros(n*p).at[:-1].set(
            (a_drift_0 + t*a_drift_1)[n*p:]*x.reshape(-1)[1:]).reshape(n, p)
    
    xalp = stf_ode._apply_alpha(t, x, a_drift_0, a_drift_1)

    print((x.T@stf_ode.vector_field(t, x, alp)))

    val1 = jax.jvp(lambda x: stf_ode.vector_field(t, x, alp), (x,), (xi,))[1]
    val1a = stf_ode.dxa_vector_field(t, x, alp, xi, dalp)[1]
    print(cz(val1 - val1a))

    val2 = jax.jvp(lambda alp: stf_ode.vector_field(t, x, alp), (alp,), (dalp,))[1]
    val2a = stf_ode.dxa_vector_field(t, x, alp, jnp.zeros_like(xi), dalp)[2]
    print(cz(val2 - val2a))
    
    xx0 = stf_ode.x_0(alp)
    print(cz(xx0.T@xx0 - jnp.eye(p)))

    xi0, key = stf_ode.man.rand_vec(key, stf_ode.x_base_0)
    eta0, key = stf_ode.man.rand_vec(key, stf_ode.x_base_0)

    def test_gamma(self, x0, xi0, eta0):
        v1 = jax.jvp(lambda x: self.inner(t, x, None, xi0, xi0),
                     (x0,), (eta0,))[1]
        print(v1)
        print(self.inner(t, x, None, xi0, self.bt(t)*xi0))
        print(jnp.sum(xi0*xi0))

    test_gamma(stf_ode, stf_ode.x_base_0, xi0, eta0)

    vf = stf_ode.vector_field(t, x, alp)
    print(cz(sym(x.T@vf)))

    print(cz(stf_ode.dxa_vector_field(t, x, alp, xi, dalp)[0] - vf))
    print(cz(stf_ode.dxa_vector_field(t, x, alp, xi, dalp)[1]
             - jax.jvp(lambda x: stf_ode.vector_field(t, x, alp), (x,), (xi,))[1]))

    print(cz(stf_ode.dxa_vector_field(t, x, alp, xi, dalp)[2]
             - jax.jvp(lambda alp: stf_ode.vector_field(t, x, alp), (alp,), (dalp,))[1]))

    dalp2 = grand(key, dalp.shape)
    print(jnp.sum(stf_ode.dxa_vector_field(t, x, alp, xi, dalp)[2]*dw))


    def x_proj_simple_dev(self, x, dx, omg, pp):
        """ simple (round sphere projection)
        """
        return - jnp.trace(pp@sym(x.T@omg)@dx.T) \
            - jnp.trace(omg@sym(x.T@pp)@dx.T)

    print(jnp.sum(stf_ode.man.d_aff_proj(x, xi, dw)*dw2)    )
    print(x_proj_simple_dev(stf_ode.man, x, xi, dw, dw2))
    

    
    def x_proj_simple(self, x, omg, pp):
        return - pp@sym(x.T@omg) - omg@sym(x.T@pp)
        
        # return - pp@omg.T@x - omg@pp.T@x

    print(jnp.sum(stf_ode.man.x_aff_proj(x, dw, dw2)*xi))
    print(jnp.sum(stf_ode.man.d_aff_proj(x, xi, dw)*dw2))

    def _apply_alpha_T_dx_dev(self, t, omg, a_drift_0, a_drift_1, dx):
        n, p = self.man.shape
        return jnp.sum(((a_drift_0 + t*a_drift_1)[:n*p].reshape(n, p)*omg)*dx) \
            + jnp.sum(
                omg.reshape(-1)[:-1]*(
                    (a_drift_0 + t*a_drift_1)[n*p:]*dx.reshape(-1)[1:]))

    def _apply_alpha_T_dx(self, t, pp, a_drift_0, a_drift_1):
        n, p = self.man.shape
        return (a_drift_0 + t*a_drift_1)[:n*p].reshape(n, p)*pp \
            + jnp.zeros(n*p).at[1:].set(
                pp.reshape(-1)[:-1]*(
                    (a_drift_0 + t*a_drift_1)[n*p:])).reshape(n, p)
    
    print(jnp.sum(stf_ode._apply_alpha_T_dx(t, dw, a_drift_0, a_drift_1)*xi))
    print(jnp.sum(stf_ode._apply_alpha(t, xi, a_drift_0, a_drift_1)*dw))

    def _apply_alpha_T_da_dev(self, t, x, omg, dalp):
        da_drift_0, da_drift_1, _ = self._split_alpha(dalp)
        n, p = self.man.shape
        
        ret = jnp.sum(da_drift_0[:n*p].reshape(n, p)*x*omg) \
            + jnp.sum(omg.reshape(-1)[:-1]*x.reshape(-1)[1:]*da_drift_0[n*p:]) \
            \
            + jnp.sum(t*da_drift_1[:n*p].reshape(n, p)*x*omg) \
            + jnp.sum(omg.reshape(-1)[:-1]*x.reshape(-1)[1:]*t*da_drift_1[n*p:])
        
        ret0 = jnp.concatenate([
            (x*omg).reshape(-1),
            omg.reshape(-1)[:-1]*x.reshape(-1)[1:]])
            
        ret1 = jnp.concatenate([
            t*(x*omg).reshape(-1),
            t*omg.reshape(-1)[:-1]*x.reshape(-1)[1:]])
        return ret0.dot(da_drift_0) + ret1.dot(da_drift_1)

    def _apply_alpha_T_da(self, t, x, pp):
        n, p = self.man.shape
        ret0 = jnp.concatenate([
            (x*pp).reshape(-1),
            pp.reshape(-1)[:-1]*x.reshape(-1)[1:]])
            
        ret1 = jnp.concatenate([
            t*(x*pp).reshape(-1),
            t*pp.reshape(-1)[:-1]*x.reshape(-1)[1:]])
        return jnp.concatenate([ret0, ret1, jnp.zeros(n*p)])
    
    print(stf_ode._apply_alpha_T_da(t, xi, dw).dot(dalp))
    print(jnp.sum(stf_ode._apply_alpha(t, xi, dalp[:2*n*p-1], dalp[2*n*p-1:4*n*p-2])*dw))
    

    def dxa_vector_field_adjoint_dev(self, t, x, alp, dx, dalp, pp):
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        da_drift_0, da_drift_1, da_x = self._split_alpha(dalp)
        # (a_drift_0 + t*a_drift_1)[:, None]*x
        val = self.man.aff_proj(x, self._apply_alpha(t, x, a_drift_0, a_drift_1))
        vvfx = jnp.sum(self.man.x_aff_proj(x, pp, self._apply_alpha(t, x, a_drift_0, a_drift_1))*dx) \
            + jnp.sum(self._apply_alpha_T_dx(t, self.man.aff_proj(x, pp), a_drift_0, a_drift_1)*dx)

        vvfa = jnp.sum(self._apply_alpha_T_da(t, x, self.man.aff_proj_T(x, pp))*dalp)

        return vvfx, vvfa
        
    ret = dxa_vector_field_adjoint_dev(stf_ode, t, x, alp, xi, dalp, dw)
    print(ret[0] - jnp.sum(stf_ode.dxa_vector_field(t, x, alp, xi, dalp)[1]*dw))
    print(ret[1] - jnp.sum(stf_ode.dxa_vector_field(t, x, alp, xi, dalp)[2]*dw))

    def dxa_vector_field_adjoint(self, t, x, alp, pp):
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        val = self.man.proj_simple(x, self._apply_alpha(t, x, a_drift_0, a_drift_1))
        gradx = self.man.x_proj_simple(x, pp, self._apply_alpha(t, x, a_drift_0, a_drift_1)) \
            + self._apply_alpha_T_dx(t, self.man.proj_simple(x, pp), a_drift_0, a_drift_1)

        grada = self._apply_alpha_T_da(t, x, self.man.proj_simple_T(x, pp))

        return val, self.man.proj_simple(x, gradx), grada
        
    ret = stf_ode.dxa_vector_field_adjoint(t, x, alp, dw)
    print(jnp.sum(ret[1]*xi) - jnp.sum(stf_ode.dxa_vector_field(t, x, alp, xi, dalp)[1]*dw))
    print(jnp.sum(ret[2]*dalp) - jnp.sum(stf_ode.dxa_vector_field(t, x, alp, xi, dalp)[2]*dw))
    
    

    amat, key = grand(key, (n, n))

    def F(x):
        return jnp.sum(x*(amat@x) + x)

    @jax.jit
    def jax_F(x):
        """A is of size n, p, N and b is of size p, q, N
        return tdot(A, B) of size n, q, N
        """
        return jnp.sum(x*jnp.einsum('ij,jl->il', amat, x) + x, axis=(0, 1))

    @jax.jit
    def jax_FG(x, dx):
        return jnp.sum(x*jnp.einsum('ij,jl->il', amat, x) + x, axis=(0, 1)), \
            jnp.sum(dx*jnp.einsum('ij,jl->il', amat, x)
                    + x*jnp.einsum('ij,jl->il', amat, dx)
                    + dx,
                    axis=(0, 1))

    print(jax_FG(x, xi)[1] - jax.jvp(lambda x: jax_F(x), (x,), (xi,))[1])


    # test
    print(stf_ode.x_0(alp))

    # t = .1

    # simulate with derivatives
    dlt = 1e-4
    n_div1 = 2
    parmtest = t_final, n_div1

    ret2a = stf_ode.path_simulate(alp, dalp, None, jax_FG, parmtest)
    
    ret2a1 = stf_ode.path_simulate(alp+dlt*dalp, dalp, None, jax_FG, parmtest)
    print((ret2a1[1] - ret2a[1])/dlt)

    ret2b = jax.jvp(lambda alp:
                    stf_ode.path_simulate(alp, dalp, None, jax_FG, parmtest)[1],
                    (alp,), (dalp,)
                    )

    print(ret2b)
    print(ret2a[-1])

    ret2 = stf_ode.path_simulate(alp, dalp, None, jax_FG, params[1:])
    print(ret2[1].mean())
    print(ret2[-1].mean())
    ret2j = jax.jvp(lambda alp:
                    stf_ode.path_simulate(alp, dalp, None, jax_FG, params[1:])[1],
                    (alp,), (dalp,)
                    )
    print(ret2j[1])

    # now, compute the gradient
    def jax_FG2(t, x, alp):
        return jnp.sum(x*jnp.einsum('ij,jl->il', amat, x), axis=(0, 1)), \
            jnp.einsum('ij,jl->il', amat+amat.T, x), jnp.zeros_like(alp)

    def Hamiltonian(self, t, x, alp, p, fg_path_pay_off):
        return jnp.sum(p*self.vector_field(t, x, alp)) + fg_path_pay_off(t, x, alp)[0]

    def Hvectorfield(self, t, x, alp, p, fg_path_pay_off):
        # assume vector field is already tangent        
        vf, gvfx, gvfa = self.dxa_vector_field_adjoint(t, x, alp, p)
        f, gfx, gfa = fg_path_pay_off(t, x, alp)
        Hp = vf
        Hqx = gvfx + gfx
        Hqa = gvfa + gfa
        mHqx = self.man.d_proj_simple_T(x, vf, p) \
            - self.proj_simple_T(x, Hqx + self.x_proj_simple(x, vf, p))
        return Hp,  mHqx, Hqa


    def da_x_0_T(self, alp, dalp, b):
        _, _, a_x = self._split_alpha(alp)
        _, _, da_x = self._split_alpha(dalp)

        q = self.x_base_0 + a_x
        ei, ev = jla.eigh(q.T@q)
        x_i = ((q@ev)*(ei**(-.5))[None, :])@ev.T
        a = ((1/ei)[:, None]*((ev.T@(da_x.T@q + q.T@da_x)@ev)*(1/ei)[None, :]))/((1/ei**.5)[:, None] + (1/ei**.5)[None, :])
        ret = jnp.sum(b*(((da_x@ev)*(ei**(-.5))[None, :])@ev.T - ((q@ev)@a)@ev.T))
        print(ret)
        c = ((1/ei)[:, None]*((ev.T@(b.T@q + q.T@b)@ev)*(1/ei)[None, :]))/((1/ei**.5)[:, None] + (1/ei**.5)[None, :])
        
        ret = jnp.sum(da_x*(((b@ev)*(ei**(-.5))[None, :])@ev.T - ((q@ev)@c)@ev.T))
        
        
        print(ret)

    def da_x_0_T(self, alp, b):
        n, p = self.man.shape
        _, _, a_x = self._split_alpha(alp)

        q = self.x_base_0 + a_x
        ei, ev = jla.eigh(q.T@q)
        c = ((1/ei)[:, None]*((ev.T@(b.T@q + q.T@b)@ev)*(1/ei)[None, :]))/((1/ei**.5)[:, None] + (1/ei**.5)[None, :])
        
        return jnp.zeros_like(alp).at[4*n*p-2:].set((((b@ev)*(ei**(-.5))[None, :])@ev.T - ((q@ev)@c)@ev.T).reshape(-1))
        
    print(jnp.sum(stf_ode.da_x_0(alp, dalp)[1]*xi))
    print(jnp.sum(stf_ode.da_x_0_T(alp, xi)*dalp))


    # ret2j = jax.jvp(lambda alp:
    #                stf_ode.path_simulate(alp, dalp, None, jax_FG, params[1:])[1],
    #                (alp,), (dalp,)
    #                )
    print(ret2j[1])
    

    ret6 = stf_ode.adjoint_gradient(alp, None, jax_FG2, params[1:])
    print(ret6[-1].dot(dalp))


    # alp = jnp.abs(jnp.concatenate([a_drift_0, a_drift_1, a_x.reshape(-1)]))
    dalp0 = dalp.at[a_drift_0.shape[0]:].set(0.)
    
    ret20 = stf_ode.path_simulate(alp, dalp0, None, jax_FG, params[1:])
    print(ret20[-1])
    print(ret6[-1].dot(dalp0))

    dalp1 = dalp.at[:a_drift_0.shape[0]].set(0.)
    dalp1 = dalp1.at[-a_x.reshape(-1).shape[0]:].set(0.)    

    ret21 = stf_ode.path_simulate(alp, dalp1, None, jax_FG, params[1:])
    print(ret21[-1])
    print(ret6[-1].dot(dalp1))

    dalpx = dalp.at[:-a_x.reshape(-1).shape[0]].set(0.)    

    retx = stf_ode.path_simulate(alp, dalpx, None, jax_FG, params[1:])
    print(retx[-1])
    print(ret6[-1].dot(dalpx))

    def test_both(x, t, h, n_inner, n_steps):
        y0 = x.copy()

        y = x.copy()
        mu = jnp.zeros((p, p))
        
        ymusave = []
        for i in range(n_steps):
            for _ in range(n_inner):
                diff = y0 + y0@mu + 0.5*h*(stf_ode.vector_field(t+h/2, y0 + y0@mu, alp)
                                         + stf_ode.vector_field(t+h/2, y - y@mu, alp)) \
                                         - y + y@mu
                diff1 = y.T@y - jnp.eye(p)
                dy, dmu = solv_appx_diff(y, -diff, -diff1)
                y += dy
                mu += dmu
            print(i, jnp.sqrt(jnp.sum(diff**2) + jnp.sum(diff1**2)))
            ymusave.append([y, mu])
            y0 = y.copy()
            t += h
    
        ymuback = []
        for i in range(n_steps):
            for _ in range(n_inner):
                diff = y0 + y0@mu - 0.5*h*(stf_ode.vector_field(t-h/2, y0 + y0@mu, alp)
                                         + stf_ode.vector_field(t-h/2, y - y@mu, alp)) \
                                         - y + y@mu
                diff1 = y.T@y - jnp.eye(p)
                dy, dmu = solv_appx_diff(y, -diff, -diff1)
                y += dy
                mu += dmu
            print(i, jnp.sqrt(jnp.sum(diff**2) + jnp.sum(diff1**2)))
            ymuback.append([y, mu])
            y0 = y.copy()
            t -= h
        return ymusave, ymuback

    retboth = test_both(x, t, h, n_inner, n_steps)
    

    def adjoint_gradient_symmetric(self,
                                   alp,
                                   fg_path_pay_off,
                                   fg_final_pay_off,
                                   params):
        """ Simulate the derivative using the pathwise method
        Two passes. First, generate the
        """
        t_final, n_div = params
        # p2 = 0.5
        # a_h = (2*p2*np.abs(np.log(t_final/n_div)))**.5

        x_0 = self.x_0(alp)
        x_i = x_0.copy()
        scale = t_final/n_div

        # forward pass
        for j in range(n_div):
            t = t_final*j/n_div
            vf = self.vector_field(t, x_i, alp)
            z = x_i + vf*scale
            x_i = self.man.approx_nearest(z)

        x_T = x_i.copy()
        # backward pass
        f_final, egf_x, egf_alp = fg_final_pay_off(t_final, x_i, alp)
        a_i = self.man.aff_proj(x_i, egf_x)
        # adjoint process

        for j in range(n_div):
            t = t_final*(n_div-1-j)/n_div
            vf, gvfx, gvfa = self.dxa_vector_field_adjoint(t, x_i, alp, a_i)
            # z = x_i - vf*scale
            if fg_path_pay_off:
                f_path, eg_path_x, eg_path_a = fg_path_pay_off(t, x_i, alp)
                egf_alp += eg_path_a*scale + gvfa*scale
                x_i, a_i = self.man.cotangent_approx_nearest(
                    x_i, a_i, - vf*scale, (-gvfx - eg_path_x)*scale)
            else:
                egf_alp += gvfa*scale
                x_i, a_i = self.man.cotangent_approx_nearest(
                    x_i, a_i, - vf*scale, -gvfx*scale)

        # at the end, x_i is close to x_0.
        # Do a projection to force
        egf_alp += self.da_x_0_T(alp, a_i)

        return f_final, x_T, x_i, egf_alp
    
    

def testStiefel():
    n = 2
    p = 1
    key = random.PRNGKey(0)
    alpha = jnp.array([1., .5])

    msf = Stiefel(n, p, alpha)

    x, key = msf.rand_point(key)
    y, key = msf.rand_point(key)

    
    dw, key = grand(key, (n, p))
    dw2, key = grand(key, (n, p))
    xi = msf.aff_proj(x, dw)

    ret2 = msf.d_approx_nearest(dw, dw2)
    
    print(cz(jax.jvp(msf.approx_nearest, (dw,), (dw2,))[1]
             - ret2[1]))

    stf_ode = ParametrizedStiefelODEBasicTest(
        msf, static_pars=jnp.array([.1, .2]))
    t = .1
    a_drift_0, key = grand(key, (2*n*p-1,))
    a_drift_1, key = grand(key, (2*n*p-1,))
    a_x, key = grand(key, (n, p))
    alp = jnp.abs(jnp.concatenate([a_drift_0, a_drift_1, a_x.reshape(-1)]))
    dalp, key = grand(key, alp.shape)

    aret = stf_ode._split_alpha(alp)

    amat, key = grand(key, (n, n))

    def F(x):
        return jnp.sum(x*(amat@x) + x)

    @jax.jit
    def jax_F(x):
        """A is of size n, p, N and b is of size p, q, N
        return tdot(A, B) of size n, q, N
        """
        return jnp.sum(x*jnp.einsum('ij,jl->il', amat, x) + x, axis=(0, 1))

    @jax.jit
    def jax_FG(x, dx):
        return jnp.sum(x*jnp.einsum('ij,jl->il', amat, x) + x, axis=(0, 1)), \
            jnp.sum(dx*jnp.einsum('ij,jl->il', amat, x)
                    + x*jnp.einsum('ij,jl->il', amat, dx)
                    + dx,
                    axis=(0, 1))

    t_final = .2
    n_path = 10000*2
    n_div = 1000*3
    d_coeff = .5

    params = alp, t_final, n_div

    # simulate with derivatives
    dlt = 1e-4
    n_div1 = 2
    parmtest = t_final, n_div1

    ret2a = stf_ode.path_simulate(alp, dalp, None, jax_FG, parmtest)
    
    ret2a1 = stf_ode.path_simulate(alp+dlt*dalp, dalp, None, jax_FG, parmtest)
    print((ret2a1[1] - ret2a[1])/dlt)

    ret2b = jax.jvp(lambda alp:
                    stf_ode.path_simulate(alp, dalp, None, jax_FG, parmtest)[1],
                    (alp,), (dalp,)
                    )

    print(ret2b)
    print(ret2a[-1])

    ret2 = stf_ode.path_simulate(alp, dalp, None, jax_FG, params[1:])
    print(ret2[1].mean())
    print(ret2[-1].mean())
    ret2j = jax.jvp(lambda alp:
                    stf_ode.path_simulate(alp, dalp, None, jax_FG, params[1:])[1],
                    (alp,), (dalp,)
                    )
    print(ret2j[1])

    # now, compute the gradient
    def jax_FG2(t, x, alp):
        return jnp.sum(x*jnp.einsum('ij,jl->il', amat, x), axis=(0, 1)), \
            jnp.einsum('ij,jl->il', amat+amat.T, x), jnp.zeros_like(alp)

    def Hamiltonian(self, t, x, alp, p, fg_path_pay_off):
        return jnp.sum(p*self.vector_field(t, x, alp)) + fg_path_pay_off(t, x, alp)[0]

    def Hvectorfield(self, t, x, alp, p, fg_path_pay_off):
        # assume vector field is already tangent        
        vf, gvfx, gvfa = self.dxa_vector_field_adjoint(t, x, alp, p)
        f, gfx, gfa = fg_path_pay_off(t, x, alp)
        Hp = vf
        Hqx = gvfx + gfx
        Hqa = gvfa + gfa
        mHqx = self.man.d_proj_simple_T(x, vf, p) \
            - self.proj_simple_T(x, Hqx + self.x_proj_simple(x, vf, p))
        return Hp,  mHqx, Hqa

    ret6 = stf_ode.adjoint_gradient(alp, None, jax_FG2, params[1:])
    print(ret6[-1].dot(dalp))

    
def test_num_nt():
    n = 3
    
    def f(t, y):
        return t+jnp.sum(y**4)

    # trapezoid
    def trapezoid_step_eq(
            yip, ti, yi, h):
        return yi + 0.5*h*(f(ti, yi) + f(ti +h, yip)) - yip

    h = .01
    ti = 0
    yi = jnp.ones(n)
    yip = jnp.ones(n)
    
    solver = jaxopt.GaussNewton(
        residual_fun=trapezoid_step_eq,
        maxiter=50)
    result = solver.run(yip, ti=ti, yi=yi, h=h)
    print(result.params)
    # print(result.state)    # convergence info

    yip = result.params

    result1 = solver.run(yip, ti=ti+h, yi=yip, h=-h)
    print(result1.params)

    def mid_step_eq(yip, ti, yi, h):
        return yi + h*f(ti +h/2, 0.5*(yi+yip)) - yip
    
    h = .01
    ti = 0
    yi = jnp.ones(n)
    yip = jnp.ones(n)
    
    solver = jaxopt.GaussNewton(
        residual_fun=mid_step_eq,
        maxiter=50)
    result = solver.run(yip, ti=ti, yi=yi, h=h)
    print(result.params)
    # print(result.state)    # convergence info

    yip = result.params

    result1 = solver.run(yip, ti=ti+h, yi=yip, h=-h)
    print(result1.params)


    
    
    


    @partial(jax.jit, static_argnums=(0,))    
    def backward_step(self, y0, y, mu, tf, alp, h, n_iters):
        def body_fn(_, carry):
            y0, mu = carry
            diff = (y0 + 0.5 * h * (self.vector_field(tf - h / 2, y0, alp)
                                    + self.vector_field(tf - h / 2, y, alp))
                    - y + 0.5 * y @ mu)
            diff1 = y0.T @ y0 - jnp.eye(y0.shape[1])
            dmu = -sym2(y0.T @ diff) + diff1
            dy0 = -diff - y0 @ dmu
            return y0 + dy0, mu + dmu

        y0, mu = jax.lax.fori_loop(0, n_iters, body_fn, (y0, mu))
        return y0, mu

    @partial(jax.jit, static_argnums=(0,))
    def solve_df_mid_step_eq_adjoint(self, y0, ymu, t, alp, h, n_inner, rhs2):
        n, p = y0.shape
        y = ymu[:n, :]
        mu = ymu[n:, :]
        ry2 = rhs2[:n, :]
        rmu2 = rhs2[n:, :]

        dy2 = rhs2[:n, :]
        dmu2 = rhs2[n:, :]

        def cond_fn(carry):
            _, _, i = carry
            return i < n_inner

        def body_fn(carry):
            dy2, dmu2, i = carry
            dmu2 = rmu2 + 0.5 * sym(y.T @ dy2) - 0.5 * sym(y.T @ dy2)
            dy2 = (ry2
                   - y @ dmu2.T @ mu.T
                   + 0.5 * dy2 @ mu.T
                   - 0.5 * y @ sym(y.T @ dy2) @ mu.T
                   - h * self.dxa_vector_field_raw_adjoint(
                       t + h / 2, y, alp, y @ dmu2 + 0.5 * y @ sym(y.T @ dy2) - 0.5 * dy2))
            return dy2, dmu2, i + 1

        dy2, dmu2, _ = jax.lax.while_loop(cond_fn, body_fn, (dy2, dmu2, 0))

        return jnp.concatenate([dy2, dmu2], axis=0)    

    

