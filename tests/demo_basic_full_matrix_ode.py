from functools import partial


import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla
from jax import random, jvp, grad

from malliavin.utils.utils import (grand, tdot, complement_basis_for_vector,
                                   tTdot, esqrtm)

from malliavin.manifolds.basic_unconstrained_ode import (
    FullMatrix, ParametrizedFullMatrixODEBasic)

jax.config.update("jax_enable_x64", True)


def cz(a):
    return jnp.max(jnp.abs(a))


def F(x):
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

def jax_FG2(t, x, alp, amat):
    return jnp.sum(x*jnp.einsum('ij,jl->il', amat, x) + x, axis=(0, 1)), \
        jnp.einsum('ij,jl->il', amat+amat.T, x) + jnp.ones_like(x), jnp.zeros_like(alp)


def jax_FG3(t, x, alp, amat):
    n_p = x.reshape(-1).shape[0]
    alpm = alp[:n_p].reshape(x.shape)
    return jnp.sum(x*jnp.einsum('ij,jl->il', amat, x) + alpm**2*x, axis=(0, 1)), \
        jnp.einsum('ij,jl->il', amat+amat.T, x) + alpm**2, \
        jnp.zeros_like(alp).at[:n_p].set((2*alpm*x).reshape(-1))


def jax_gG3(t, x, alp, amatg):
    n_p = x.reshape(-1).shape[0]
    alpm1 = alp[1:n_p+1].reshape(x.shape)

    return jnp.sum(x*jnp.einsum('ij,jl->il', amatg, x) + t*alpm1**2*x, axis=(0, 1)), \
        jnp.einsum('ij,jl->il', amatg+amatg.T, x) + t*alpm1**2, \
        jnp.zeros_like(alp).at[1:n_p+1].set((t*2*alpm1*x).reshape(-1))


def dFG3(t, x, alp, dx, dalp, amat):
    n_p = x.reshape(-1).shape[0]
    alpm = alp[:n_p].reshape(x.shape)
    dalpm = dalp[:n_p].reshape(x.shape)

    return jnp.sum(x*jnp.einsum('ij,jl->il', amat, x) + alpm**2*x, axis=(0, 1)), \
        jnp.sum(dx*jnp.einsum('ij,jl->il', amat+amat.T, x) + alpm**2*dx, axis=(0, 1)),\
        jnp.sum(2*alpm*dalpm*x, axis=(0, 1))


def dgG3(t, x, alp, dx, dalp, amatg):
    n_p = x.reshape(-1).shape[0]
    alpm1 = alp[1:n_p+1].reshape(x.shape)
    dalpm1 = dalp[1:n_p+1].reshape(x.shape)

    return jnp.sum(x*jnp.einsum('ij,jl->il', amatg, x) + t*alpm1**2*x, axis=(0, 1)), \
        jnp.sum(dx*jnp.einsum('ij,jl->il', amatg+amatg.T, x) + t*alpm1**2*dx, axis=(0, 1)),\
        jnp.sum(t*2*alpm1*dalpm1*x)


def adjoint_gradient_dev(self, alp,
                     fg_path_pay_off,
                     fg_final_pay_off,
                     params):
    t0, t_final, n_div, n_inner = params
    h = t_final / n_div
    y0 = self.x_0(alp)
    y = y0.copy()
    # yeu = y0.copy()

    # ymusave = []   # Hairer step
    # yeusave = []   # Euler step
    mu = self.initialize_mu()
    t = t0
    for i in range(n_div):
        y, mu = self.symmetric_step(y0, y, mu, t, alp, h, n_inner)

        # ymusave.append([y, mu])
        y0 = y.copy()
        t += h

    # ymuback = []
    x_T = y.copy()
    f_final, egf_x, egf_alp = fg_final_pay_off(t, y, alp)
    a_i = self.man.aff_proj(y, egf_x)
    path_sum = 0

    for i in range(n_div):
        y, mu = self.symmetric_step(y0, y, mu, t, alp, -h, n_inner)
        _, gvfx, gvfa = self.dxa_vector_field_adjoint(t, y, alp, a_i)

        if fg_path_pay_off:
            f_path, eg_path_x, eg_path_a = fg_path_pay_off(t, y, alp)
            egf_alp += eg_path_a*h + gvfa*h
            a_i = self.man.aff_proj_T(y, a_i+ (gvfx + eg_path_x)*h)
            path_sum += f_path
        else:
            egf_alp += gvfa*h
            a_i = self.man.aff_proj_T(y, a_i + gvfx*h)

        # ymuback.append([y, mu])
        y0 = y.copy()
        t -= h
    egf_alp_tot = egf_alp + self.da_x_0_T(alp, a_i)
    # return ymusave, ymuback, a_i, f_final, path_sum, f_final+path_sum, egf_alp, self.da_x_0_T(alp, a_i), egf_alp_tot
    return x_T, a_i, f_final, path_sum, f_final+path_sum, egf_alp, self.da_x_0_T(alp, a_i), egf_alp_tot




def compareSim():
    n = 5
    p = 2
    key = random.PRNGKey(0)
    fm = FullMatrix(n, p)

    t = .1
    a_drift_0, key = grand(key, (2*n*p-1,))
    a_drift_1, key = grand(key, (2*n*p-1,))
    a_x, key = grand(key, (n, p))
    alp = jnp.abs(jnp.concatenate([a_drift_0, a_drift_1, a_x.reshape(-1)]))
    dalp, key = grand(key, alp.shape)

    amat, key = grand(key, (n, n))
    amatg, key = grand(key, (n, n))
    
    t0 = 0.
    t_final = .2
    n_div = 50

    h = t_final/n_div
    n_inner = 10

    fm_ode = ParametrizedFullMatrixODEBasic(
        fm, static_pars=jnp.array([.1, .2]))
    
    x, key = fm.rand_point(key)
    dw, key = grand(key, x.shape)
    xcp = x.copy()

    xi = fm.aff_proj(x, dw)
    eta, key = grand(key, x.shape)

    def f_step(self, y0, y, _, t, alp, h, n_inner):
        """ forward step y0 is given y is a guess
        """
        for _ in range(n_inner):
            diffy = y0 + 0.5*h*(self.vector_field(t+h/2, y0, alp)
                               + self.vector_field(t+h/2, y, alp)) \
                               - y

            y += diffy
        return y

    y1 = f_step(fm_ode, x, x.copy(), _, t0, alp, h, 10)

    def df_step_y0_adjoint(self, y0, y, _, tf, alp, h, n_inner, ai):
        """ forward step y0 is given y is a guess
        """
        ahf = ai
        for _ in range(n_inner):
            ahf = ai + 0.5*h*self.dxa_vector_field_adjoint(tf-h/2, y, alp, ahf)[1]
        return ahf + 0.5*h*self.dxa_vector_field_adjoint(tf-h/2, y0, alp, ahf)[1]
    
    ret = jax.jvp(lambda y0: jnp.sum(f_step(fm_ode, y0, xcp, _, t0, alp, h, 10)*dw),
                  (x,), (xi,)
                  )[1]
    print(ret)
    print(jnp.sum(df_step_y0_adjoint(fm_ode, x, y1, _, t0+h, alp, h, n_inner, dw)*xi))

    def df_step_a_adjoint(self, y0, y, _, tf, alp, h, n_inner, ai):
        """ forward step y0 is given y is a guess
        """
        ahf = ai
        for _ in range(n_inner):
            ahf = ai + 0.5*h*self.dxa_vector_field_adjoint(tf-h/2, y, alp, ahf)[1]
        return 0.5*h*(self.dxa_vector_field_adjoint(tf-h/2, y0, alp, ahf)[2]
                      + self.dxa_vector_field_adjoint(tf-h/2, y, alp, ahf)[2])

    reta = jax.jvp(lambda alp: jnp.sum(f_step(fm_ode, x, y1, _, t0, alp, h, 10)*dw),
                   (alp,), (dalp,)
                   )[1]
    print(reta)
    print(jnp.sum(df_step_a_adjoint(fm_ode, x, y1, _, t0+h, alp, h, n_inner, dw)*dalp))
    
    
    def b_step(self, y0, y, _, gy, t, n_inner):
        """ backward step y is given, y0 is a guess
        """
        for _ in range(n_inner):
            diffy0 = y - 0.5*h*(self.vector_field(t-h/2, y, alp)
                                + self.vector_field(t-h/2, y0, alp)) \
                               - y0

            y0 += diffy0

        g_hlf = gy
        
        for _ in range(n_inner):
            # s1 = self.vector_field(t+h/2, y0, alp)
            # vf0, gvfx0, gvfa0 = self.dxa_vector_field_adjoint(t-h/2, y0, alp, g0)
            # vf_hlf, gvfx, gvfa = self.dxa_vector_field_adjoint(t-h/2, y, alp, g_hlf)
            # y0 += diffy0
            # diffy0 = y0 - 0.5*h*(vf0 + vf) - y
            g_hlf = gy + 0.5*h*self.dxa_vector_field_adjoint(t-h/2, y, alp, g_hlf)[1]

        # print(g_hlf -(- gy + 0.5*h*self.dxa_vector_field_adjoint(t-h/2, y, alp, g_hlf)[1]))
            
        # _, gvfx0, _ = self.dxa_vector_field_adjoint(t-h/2, y0, alp, g_hlf)
        
        # self.vector_field(t-h/2, y0, alp)
        gy0 = g_hlf + 0.5*h*self.dxa_vector_field_adjoint(t-h/2, y0, alp, g_hlf)[1]
        return y0, gy0

    dy = xi.copy()
    rb = b_step(fm_ode, y1.copy(), y1, _, dy, t0+h, n_inner)
    print(rb[0] - x)
    # ciorrect
    print(jnp.sum(rb[1]*eta)
          - jnp.sum(jax.jvp(lambda y0: f_step(fm_ode, y0, x.copy(), _, t0, alp, h, n_inner), (x,), (eta,))[1]*xi))

    retajdev0 = adjoint_gradient_dev(fm_ode, alp, None,
                                     lambda t, x, alp: jax_FG3(t, x, alp, amat),
                                     (t0, t_final, n_div, n_inner))
    

    y0 = fm_ode.x_0(alp)
    
    def slow_step(self, t0, t_final, y0, n_div):
        # y0 = fm_ode.x_0(alp)
        y = y0.copy()
        h = t_final / n_div
        t = t0
        for i in range(n_div):
            y = f_step(self, y0, y, _, t, alp, h, n_inner)
            t += h
            y0 = y.copy()
        return y

    dalpx = jnp.zeros_like(dalp).at[-n*p:].set(dalp[-n*p:])
    xi0 = fm_ode.da_x_0(alp, dalpx)[1]

    def func_ode(self, t0, t_final, y0, n_div):
        y = slow_step(self, t0, t_final, y0, n_div)
        return jax_FG3(t_final, y, alp, amat)[0]

    retjax0 = jax.jvp(lambda y0: func_ode(fm_ode, t0, t_final, y0, n_div), (y0,), (xi0,))

    def func_ode_path(self, t0, t_final, y0, alp, n_div):
        # y0 = fm_ode.x_0(alp)
        y = y0.copy()
        h = t_final / n_div
        t = t0
        # path_sum = jax_gG3(t, y, alp, amat)[0]*h
        path_sum = 0.
        for _ in range(n_div):
            y = f_step(self, y0, y, _, t, alp, h, n_inner)
            t += h
            path_sum += jax_gG3(t, y, alp, amatg)[0]*h            
            y0 = y.copy()
        f_val = jax_FG3(t_final, y, alp, amat)[0]
        return path_sum, f_val, f_val + path_sum

    retjax_path0 = jax.jvp(lambda y0: func_ode_path(fm_ode, t0, t_final, y0, alp, n_div), (y0,), (xi0,))

    def func_ode_path_alp(self, t0, t_final, alp, n_div):
        y0 = fm_ode.x_0(alp)
        y = y0.copy()
        h = t_final / n_div
        t = t0
        # path_sum = jax_gG3(t, y, alp, amat)[0]*h
        path_sum = 0.
        for _ in range(n_div):
            y = f_step(self, y0, y, _, t, alp, h, n_inner)
            t += h
            path_sum += jax_gG3(t, y, alp, amatg)[0]*h
            y0 = y.copy()
        f_val = jax_FG3(t_final, y, alp, amat)[0]
        return path_sum, f_val, f_val + path_sum
    
    retjax_path_alp = jax.jvp(lambda alp: func_ode_path_alp(fm_ode, t0, t_final, alp, n_div), (alp,), (dalp,))
    n_div2 = 2
    retjax_path_alp2 = jax.jvp(lambda alp: func_ode_path_alp(fm_ode, t0, t_final, alp, n_div2), (alp,), (dalp,))

    def der_func_ode_path_alp(self, t0, t_final, alp, dalp, n_div):
        y0, dy0 = fm_ode.da_x_0(alp, dalp)
        y = y0.copy()
        h = t_final / n_div
        t = t0
        # path_sum = jax_gG3(t, y, alp, amat)[0]*h
        path_sum = 0.
        der0 = 0.
        der1 = 0.        
        for _ in range(n_div):
            jy = jax.jvp(lambda alp: f_step(self, y0, y, _, t, alp, h, n_inner), (alp,), (dalp,))
            jy0 = jax.jvp(lambda y0: f_step(self, y0, y, _, t, alp, h, n_inner), (y0,), (dy0,))
            y = jy[0]
            dy = jy[1] + jy0[1]
            t += h
            dd = jax_gG3(t, y, alp, amatg)
            path_sum += dd[0]*h
            der0 += h*jnp.sum(dd[2]*dalp)
            der1 += h*jnp.sum(dd[1]*dy)
            y0 = y.copy()
            dy0 = dy
        jf = jax_FG3(t_final, y, alp, amat)
        f_val = jf[0]
        df0 = jnp.sum(jf[2]*dalp)
        df1 = jnp.sum(jf[1]*dy)
        return path_sum, f_val, f_val + path_sum, der0, der1, df0, df1, der0 + der1 + df0 + df1

    der2 = der_func_ode_path_alp(fm_ode, t0, t_final, alp, dalp, n_div2)
    display(retjax_path_alp2)
    display(der2)
    
    print(retjax0)
    yT = retajdev0[0]
    def slow_back_step(self, t0, t_final, y0, y, n_div):
        # y is good, y0 is a guess
        # y0 = fm_ode.x_0(alp)
        h = t_final / n_div
        t = t_final
        y00 = y0.copy()
        gy = jax_FG3(t_final, y, alp, amat)[1]
        for i in range(n_div):
            # y = f_step(self, y0, y, _, t, n_inner)
            y00, gy = b_step(self, y00, y, _, gy, t, n_inner)
            t -= h
            y = y00.copy()
            
        return y00, gy

    retsb0 = slow_back_step(fm_ode, t0, t_final, yT, yT, n_div)
    print(retjax0[1] - jnp.sum(retsb0[1]*xi0))
    print(jnp.sum(retajdev0[-1]*dalpx))

    def adjoint_gradient_0(self, alp,
                           fg_path_pay_off,
                           fg_final_pay_off,
                           params):
        # version with no fg_path_pay_off
        t0, t_final, n_div, n_inner = params
        h = t_final / n_div
        y0 = self.x_0(alp)
        y = y0.copy()
        
        t = t0
        for i in range(n_div):
            # y, mu = self.symmetric_step(y0, y, mu, t, alp, h, n_inner)
            for _ in range(n_inner):
                diffy = y0 + 0.5*h*(self.vector_field(t+h/2, y0, alp)
                                    + self.vector_field(t+h/2, y, alp)) \
                                    - y

                y += diffy
            # ymusave.append([y, mu])
            y0 = y.copy()
            t += h

        f_final, egf_x, egf_alp0 = fg_final_pay_off(t, y, alp)
        a_i = egf_x
        path_sum = 0
        g_path_sum_a = jnp.zeros_like(alp)
        g_phi_a = 0
        for i in range(n_div):
            # y, mu = self.symmetric_step(y0, y, mu, t, alp, -h, n_inner)
            for _ in range(n_inner):
                diffy0 = y - 0.5*h*(self.vector_field(t-h/2, y, alp)
                                    + self.vector_field(t-h/2, y0, alp)) \
                                    - y0

                y0 += diffy0
            
            if fg_path_pay_off:
                # _, _, gvfa = self.dxa_vector_field_adjoint(t, y, alp, a_i)
                f_path, eg_path_x, eg_path_a = fg_path_pay_off(t, y, alp)
                g_path_sum_a += eg_path_a*h
                # g_path_sum_x += eg_path_x*h
                a_i = self.man.aff_proj_T(y, a_i+ eg_path_x*h)
                path_sum += f_path*h
                a_hlf = a_i
                for i in range(n_inner):
                    a_hlf = a_i + 0.5*h*self.dxa_vector_field_adjoint(t-h/2, y, alp, a_hlf)[1]
                a_i = a_hlf + 0.5*h*self.dxa_vector_field_adjoint(t-h/2, y0, alp, a_hlf)[1]
                g_phi_a += 0.5*h*(self.dxa_vector_field_adjoint(t-h/2, y0, alp, a_hlf)[2]
                                  + self.dxa_vector_field_adjoint(t-h/2, y, alp, a_hlf)[2])
            else:
                a_hlf = a_i
                for i in range(n_inner):
                    a_hlf = a_i + 0.5*h*self.dxa_vector_field_adjoint(t-h/2, y, alp, a_hlf)[1]
                    
                a_i = a_hlf + 0.5*h*self.dxa_vector_field_adjoint(t-h/2, y0, alp, a_hlf)[1]
                g_phi_a += 0.5*h*(self.dxa_vector_field_adjoint(t-h/2, y0, alp, a_hlf)[2]
                                  + self.dxa_vector_field_adjoint(t-h/2, y, alp, a_hlf)[2])
                
            y = y0.copy()
            t -= h
        egf_alp_tot = egf_alp0 + g_path_sum_a + g_phi_a + self.da_x_0_T(alp, a_i)
        # return ymusave, ymuback, a_i, f_final, path_sum, f_final+path_sum, egf_alp, self.da_x_0_T(alp, a_i), egf_alp_tot
        return y, a_i, f_final, path_sum, f_final+path_sum, egf_alp0, g_path_sum_a, g_phi_a, self.da_x_0_T(alp, a_i), egf_alp_tot
    
    retajg0 = adjoint_gradient_0(fm_ode, alp,  lambda t, x, alp: jax_gG3(t, x, alp, amatg),
                                 lambda t, x, alp: jax_FG3(t, x, alp, amat),
                                (t0, t_final, n_div, n_inner))
    
    retaj0 = adjoint_gradient_0(fm_ode, alp, None,
                                lambda t, x, alp: jax_FG3(t, x, alp, amat),
                                (t0, t_final, n_div, n_inner))
    print(jnp.sum(retaj0[-1]*dalpx))

    print(jnp.sum(retaj0[-1]*dalp))
    print(jnp.sum(retajg0[-1]*dalp))
    

def jk():    
    retaj_dev = adjoint_gradient_dev(fm_ode, alp,
                                     lambda t, x, alp: jax_gG3(t, x, alp, amatg),
                                     lambda t, x, alp: jax_FG3(t, x, alp, amat),
                                     (t0, t_final, n_div, n_inner))

    print(
        retjax_path_alp[-1][2],
        jnp.sum(retajg0[-1]*dalp),
        retjax_path_alp[-1][2] - jnp.sum(retajg0[-1]*dalp))
    
    print(retjax_path_alp[-1][1],jnp.sum(retaj0[-1]*dalp),
          retjax_path_alp[-1][1] - jnp.sum(retaj0[-1]*dalp))
    
    # print(retas[-1] - retas1[-1])
    ret0 = fm_ode.path_simulate(alp, dalpx,
                                None,
                                lambda x, alp, dx, dalp: dFG3(t_final, x, alp, dx, dalp, amat),
                                (t_final, n_div))

    retg0 = fm_ode.path_simulate(alp, dalp,
                                 lambda t, x, alp, dx, dalp: dgG3(t, x, alp, dx, dalp, amatg),
                                 lambda x, alp, dx, dalp: dFG3(t_final, x, alp, dx, dalp, amat),
                                 (t_final, n_div))
    


    # now a smaller n_div
    n_div2 = 2
    retjax_path_alp2 = jax.jvp(lambda alp: func_ode_path_alp(fm_ode, t0, t_final, alp, n_div2), (alp,), (dalp,))

    
    retajg2 = adjoint_gradient_0(fm_ode, alp,  lambda t, x, alp: jax_gG3(t, x, alp, amatg),
                                 lambda t, x, alp: jax_FG3(t, x, alp, amat),
                                 (t0, t_final, n_div2, n_inner))

    jvp_re2 = jax.jvp(
        lambda beta: adjoint_gradient_0(fm_ode, beta,
                                        lambda t, x, alp: jax_gG3(t, x, alp, amatg),
                                        lambda t, x, alp: jax_FG3(t, x, alp, amat),
                                        (t0, t_final, n_div2, n_inner)),
        (alp,), (dalp,))
    
    
    retaj2 = adjoint_gradient_0(fm_ode, alp, None,
                                lambda t, x, alp: jax_FG3(t, x, alp, amat),
                                (t0, t_final, n_div2, n_inner))
    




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
        
    StiefODE = ParametrizedStiefelODEBasicTest(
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
    
    
    retas3 = adjoint_gradient(StiefODE, alp, jax_gG3,
                              jax_FG3,
                              (t0, t_final, n_div, n_inner))

    ret3 = StiefODE.path_simulate(alp, dalp,
                                  lambda t, x, alp, dx, dalp: dgG3(t, x, alp, dx, dalp),
                                  lambda x, alp, dx, dalp: dFG3(t_final, x, alp, dx, dalp),
                                  (t_final, n_div))

    print(jnp.sum(retas3[-1]*dalp))
    print(ret3[-1])
    
    
def testFullMatrix():
    n = 3
    p = 1
    key = random.PRNGKey(0)

    fm = FullMatrix(n, p)

    x, key = fm.rand_point(key)
    dw, key = grand(key, (n, p))
    dw2, key = grand(key, (n, p))
    xi = fm.aff_proj(x, dw)

    ret2 = fm.d_approx_nearest(dw, dw2)
    
    print(cz(jax.jvp(lambda q: fm.approx_nearest(q), (dw,), (dw2,))[1]
             - ret2[1]))

    FMODE = ParametrizedFullMatrixODEBasic(
        fm, static_pars=jnp.array([.1, .2]))
    t = .1
    a_drift_0, key = grand(key, (2*n*p-1,))
    a_drift_1, key = grand(key, (2*n*p-1,))
    a_x, key = grand(key, (n, p))
    alp = jnp.abs(jnp.concatenate([a_drift_0, a_drift_1, a_x.reshape(-1)]))
    dalp, key = grand(key, alp.shape)

    a_drift_0, a_drift_1, a_x = FMODE._split_alpha(alp)

    def _apply_alpha(self, t, x, a_drift_0, a_drift_1):
        n, p = self.man.shape
        ret = (a_drift_0 + t*a_drift_1)[:n*p].reshape(n, p)*x
        return ret + jnp.zeros(n*p).at[:-1].set(
            (a_drift_0 + t*a_drift_1)[n*p:]*x.reshape(-1)[1:]).reshape(n, p)
    
    xalp = _apply_alpha(FMODE, t, x, a_drift_0, a_drift_1)

    def _mapply_alpha2(self, t, x, a_drift_0, a_drift_1):
        n, p = self.man.shape
        mat = jnp.diag((a_drift_0 + t*a_drift_1)[:n*p])
        mat = mat.at[jnp.arange(0, n-1), jnp.arange(1, n)].set((a_drift_0 + t*a_drift_1)[n*p:])
        # return ret + jnp.zeros(n*p).at[:-1].set(            *x.reshape(-1)[1:]).reshape(n, p)
        return mat

    mm = _mapply_alpha2(FMODE, t, x, a_drift_0, a_drift_1)
    print(mm@x - FMODE.vector_field(t, x, alp))
    
    val1 = jax.jvp(lambda x: FMODE.vector_field(t, x, alp), (x,), (xi,))[1]
    val1a = FMODE.dxa_vector_field(t, x, alp, xi, dalp)[1]
    print(cz(val1 - val1a))

    val2 = jax.jvp(lambda alp: FMODE.vector_field(t, x, alp), (alp,), (dalp,))[1]
    val2a = FMODE.dxa_vector_field(t, x, alp, jnp.zeros_like(xi), dalp)[2]
    print(cz(val2 - val2a))
    
    _ = FMODE.x_0(alp)

    xi0, key = FMODE.man.rand_vec(key, FMODE.x_base_0)
    eta0, key = FMODE.man.rand_vec(key, FMODE.x_base_0)

    def test_gamma(self, x0, xi0, eta0):
        v1 = jax.jvp(lambda x: self.inner(t, x, None, xi0, xi0),
                     (x0,), (eta0,))[1]
        print(v1)
        print(self.inner(t, x, None, xi0, self.bt(t)*xi0))
        print(jnp.sum(xi0*xi0))

    test_gamma(FMODE, FMODE.x_base_0, xi0, eta0)

    vf = FMODE.vector_field(t, x, alp)

    print(cz(FMODE.dxa_vector_field(t, x, alp, xi, dalp)[0] - vf))
    print(cz(FMODE.dxa_vector_field(t, x, alp, xi, dalp)[1]
             - jax.jvp(lambda x: FMODE.vector_field(t, x, alp), (x,), (xi,))[1]))

    print(cz(FMODE.dxa_vector_field(t, x, alp, xi, dalp)[2]
             - jax.jvp(lambda alp: FMODE.vector_field(t, x, alp), (alp,), (dalp,))[1]))

    dalp2 = grand(key, dalp.shape)
    print(jnp.sum(FMODE.dxa_vector_field(t, x, alp, xi, dalp)[2]*dw))

    print(jnp.sum(FMODE.man.x_aff_proj(x, dw, dw2)*xi))
    print(jnp.sum(FMODE.man.d_aff_proj(x, xi, dw)*dw2))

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
    
    print(jnp.sum(FMODE._apply_alpha_T_dx(t, dw, a_drift_0, a_drift_1)*xi))
    print(jnp.sum(FMODE._apply_alpha(t, xi, a_drift_0, a_drift_1)*dw))

    print(FMODE._apply_alpha_T_da(t, xi, dw).dot(dalp))
    print(jnp.sum(FMODE._apply_alpha(t, xi, dalp[:2*n*p-1], dalp[2*n*p-1:4*n*p-2])*dw))

    ret = FMODE.dxa_vector_field_adjoint(t, x, alp, dw)
    print(jnp.sum(ret[1]*xi) - jnp.sum(FMODE.dxa_vector_field(t, x, alp, xi, dalp)[1]*dw))
    print(jnp.sum(ret[2]*dalp) - jnp.sum(FMODE.dxa_vector_field(t, x, alp, xi, dalp)[2]*dw))

    def dxa_vector_field_adjoint(self, t, x, alp, pp):
        a_drift_0, a_drift_1, a_x = self._split_alpha(alp)
        val = self.man.proj_simple(x, self._apply_alpha(t, x, a_drift_0, a_drift_1))
        gradx = self.man.x_proj_simple(x, pp, self._apply_alpha(t, x, a_drift_0, a_drift_1)) \
            + self._apply_alpha_T_dx(t, self.man.proj_simple(x, pp), a_drift_0, a_drift_1)

        grada = self._apply_alpha_T_da(t, x, self.man.proj_simple_T(x, pp))

        return val, self.man.proj_simple(x, gradx), grada
        
    ret = FMODE.dxa_vector_field_adjoint(t, x, alp, dw)
    print(jnp.sum(ret[1]*xi) - jnp.sum(FMODE.dxa_vector_field(t, x, alp, xi, dalp)[1]*dw))
    print(jnp.sum(ret[2]*dalp) - jnp.sum(FMODE.dxa_vector_field(t, x, alp, xi, dalp)[2]*dw))
    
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

    t_final = .2
    n_div = 1000

    params = alp, t_final, n_div

    # test
    print(FMODE.x_0(alp))

    # t = .1

    # simulate with derivatives
    dlt = 1e-4
    n_div1 = 2
    parmtest = t_final, n_div1

    ret2a = FMODE.path_simulate(alp, dalp, None, jax_FG, parmtest)
    
    ret2a1 = FMODE.path_simulate(alp+dlt*dalp, dalp, None, jax_FG, parmtest)
    print((ret2a1[1] - ret2a[1])/dlt)

    ret2b = jax.jvp(lambda alp:
                    FMODE.path_simulate(alp, dalp, None, jax_FG, parmtest)[1],
                    (alp,), (dalp,)
                    )

    print(ret2b)
    print(ret2a[-1])

    ret2 = FMODE.path_simulate(alp, dalp, None, jax_FG, params[1:])
    print(ret2[1].mean())
    print(ret2[-1].mean())
    ret2j = jax.jvp(lambda alp:
                    FMODE.path_simulate(alp, dalp, None, jax_FG, params[1:])[1],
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
        
    print(jnp.sum(FMODE.da_x_0(alp, dalp)[1]*xi))
    print(jnp.sum(FMODE.da_x_0_T(alp, xi)*dalp))

    ret6 = FMODE.adjoint_gradient(alp, None, jax_FG2, params[1:])
    print(ret6[-1].dot(dalp))


    alp0 = alp.at[-n*p:].set(0.)
    dalp0 = dalp.at[-n*p:].set(0.)

    
    def path_simulate_simple(self,
                             alp,
                             dalp,
                             path_pay_off,
                             final_pay_off,
                             params):
        """ Simplest version.
        No path sum, no variation of initial condition
        gradient is just reversed
        """
        t_final, n_div = params

        path_sum = 0
        x_i, dx_i = self.da_x_0(alp, dalp)
        # x_i = jnp.broadcast_to(x_0[:, ..., None], list(x_0.shape))
        # dx_i = jnp.broadcast_to(dx_0[:, ..., None], list(x_0.shape))
        
        scale = t_final/n_div
 
        for j in range(n_div):
            t = t_final*j/n_div
            vf, dvfx, dvfa = self.dxa_vector_field(t, x_i, alp, dx_i, dalp)

            z = x_i + vf*scale

            # need to update dz first
            dz = dx_i + (dvfx + dvfa)*scale
            x_i, dx_i = self.man.d_approx_nearest(z, dz)
            
            # print(f"{j} x_i={x_i}")

            if path_pay_off:
                path_sum += path_pay_off(t, x_i, alp)*t_final/n_div

        #  w_i += self.inner(t, x_i, alp, dx_i,  self.bsigma(t, x_i, alp, dB*jnp.sqrt(scale)))
                
        fpay, dfpayx, _ = final_pay_off(t_final, x_i, dx_i)
        # return path_sum, fpay, z, dz, dfpay
        return path_sum, fpay, x_i, path_sum + fpay, dfpayx

    n_div2 = 1000
    ret7a = path_simulate_simple(
        FMODE, alp0, dalp0, None, jax_FG2, [t_final, n_div2])

    ret7b = jax.jvp(lambda alp: path_simulate_simple(
        FMODE, alp, dalp0, None, jax_FG2, [t_final, n_div2])[1], (alp0,), (dalp0,))[1]

    ret7 = FMODE.adjoint_gradient(alp0, None, jax_FG2, [t_final, n_div2])
    print(ret7[-1].dot(dalp0))


    def euler_step(self, x0, t_0, t_final, n_div, drift, alp):
        x_i = x0.copy()
        scale = (t_final-t_0)/n_div
 
        for j in range(n_div):
            t = t_0 + j*scale
            vf = drift(t, x_i, alp)
            x_i += vf*scale
        return x_i

    xT = euler_step(FMODE, FMODE.x_base_0, 0., t_final, n_div, FMODE.vector_field, alp0)
    val, gfx, gfa = jax_FG2(t_final, xT, alp0)

    ret = jax.jvp(lambda alp0: jax_FG2(
        t_final,
        euler_step(FMODE, FMODE.x_base_0, 0., t_final, n_div, FMODE.vector_field, alp0), alp0)[0],
                  (alp0,), (dalp0,))[1]
    print(ret)
    
    # now adjoint
    retg = jax.grad(lambda alp0: jax_FG2(
        t_final,
        euler_step(FMODE, FMODE.x_base_0, 0, t_final, n_div, FMODE.vector_field, alp0), alp0)[0])(alp0)
    

    mm = _mapply_alpha2(FMODE, t, x, a_drift_0, a_drift_1)
    print(mm@x - FMODE.vector_field(t, x, alp))

    xAT = jnp.concatenate([xT, gfx, gfa[:, None]])

    def split_xA(self, xA):
        n = self.man.shape[0]
        return xA[:n, :], xA[n:2*n, :], xA[2*n:, :]

    def _mapply_alpha2(self, t, x, a_drift_0, a_drift_1):
        n, p = self.man.shape
        mat = jnp.diag((a_drift_0 + t*a_drift_1)[:n*p])
        mat = mat.at[jnp.arange(0, n-1), jnp.arange(1, n)].set((a_drift_0 + t*a_drift_1)[n*p:])
        # return ret + jnp.zeros(n*p).at[:-1].set(            *x.reshape(-1)[1:]).reshape(n, p)
        return mat
        
    def drift_reverse(t, xA, alp):
        n = FMODE.man.shape[0]
        a_drift_0, a_drift_1, ax = FMODE._split_alpha(alp)

        x, A, AA = split_xA(FMODE, xA)
        m1 = jnp.diag((a_drift_0 + t*a_drift_1)[:n])
        m1 = m1.at[jnp.arange(0, n-1), jnp.arange(1, n)].set((a_drift_0 + t*a_drift_1)[n*p:])
        # m1 = - self.vector_field(t, x, alp)
        # vf, gvfx, gvfa = self.dxa_vector_field_adjoint(t, x, alp, A)
        vf = m1@x
        drifx = m1.T@A

        m1 = jnp.diag((a_drift_0 + t*a_drift_1)[:n])
        m1 = m1.at[jnp.arange(0, n-1), jnp.arange(1, n)].set((a_drift_0 + t*a_drift_1)[n*p:])

        drifta = - jax.grad(lambda dalp:
                            jnp.sum(FMODE.dxa_vector_field(t, x, alp, x, dalp)[2]*A))(alp)
        
        return jnp.concatenate([vf, drifx, drifta[:, None]])
    
    drv = drift_reverse(t, xAT, alp0)
    
    x00 = euler_step(FMODE, xAT, t_final, 0., n_div, drift_reverse, alp0)

    def adjoint_gradient2(self,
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
        xT = x_i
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
            # print(x_i, t)
        # at the end, x_i is close to x_0.
        # Do a projection to force
        egf_alp += self.da_x_0_T(alp, a_i)

        return f_final, xT, x_i, egf_alp
    

    ret0 = FMODE.adjoint_gradient(alp0, None, jax_FG2,  params[1:])
    print(jnp.sum(ret0[-1]*dalp0))

    ret7c = jax.jvp(lambda alp: path_simulate_simple(
        FMODE, alp, dalp0, None, jax_FG2, [t_final, n_div])[1], (alp0,), (dalp0,))[1]
    print(ret7c)
    # ok not quite that match. but works.
