"""Sphere with variable metric
We propose a simple metric which is position dependent
but Levi-Civita connection and projection are easy to compute
"""
from functools import partial


import jax

import jax.numpy as jnp
import jax.numpy.linalg as jla
from jax import jvp

from ..utils.utils import (grand, tdot)


class ParametrizedODE():
    """Parametrized SDE on a manifold.
    
    """
    def __init__(self, man, static_pars):
        self.man = man
        self.static_pars = static_pars

    def name(self):
        """ name of the manifold.
        """
        raise NotImplementedError

    def x_0(self, alph):
        """ initial point
        """
        raise NotImplementedError

    def inner(self, t, x, alp, xi, eta):
        """ Need for Malliavin derivatives
        """
        raise NotImplementedError

    def vector_field(self, t, x, alp):
        raise NotImplementedError

    def da_x_0(self, alp, dalp):
        raise NotImplementedError

    def da_x_0_T(self, alp, dalp):
        raise NotImplementedError

    def dxa_vector_field(self, t, x, alp, dx, dalp):
        raise NotImplementedError

    def dxa_vector_field_adjoint(self, t, x, alp, a):
        raise NotImplementedError

    def path_simulate(self,
                      alp,
                      dalp,
                      path_pay_off,
                      final_pay_off,
                      params):
        """ Simulate the derivative using the pathwise method
        return w. No change in sigma, only drift and initial x
        change
        """
        t_final, n_div = params

        path_sum = 0
        d_path_sum = 0        
        x_i, dx_i = self.da_x_0(alp, dalp)
        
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
                path_contrib = path_pay_off(t, x_i, alp, dx_i, dalp)
                path_sum += path_contrib[0]*scale
                d_path_sum += path_contrib[1]*scale + path_contrib[2]*scale 

        #  w_i += self.inner(t, x_i, alp, dx_i,  self.bsigma(t, x_i, alp, dB*jnp.sqrt(scale)))
                
        fpay, dx_fpay, dalp_fpay = final_pay_off(x_i, alp, dx_i, dalp)
        # return path_sum, fpay, z, dz, dfpay
        return path_sum, fpay, x_i, path_sum + fpay, dx_fpay, dalp_fpay,\
            d_path_sum, dx_fpay + dalp_fpay + d_path_sum

    def initialize_mu(self):
        raise NotImplementedError

    def symmetric_step(self, y0, y, mu, t, alp, h, n_inner):
        raise NotImplementedError    

    # @partial(jax.jit, static_argnums=(0,))    
    def _simple_adjoint_gradient(self, alp,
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
        return a_i, f_final, path_sum, f_final+path_sum, egf_alp, self.da_x_0_T(alp, a_i), egf_alp_tot

    def forward_step(self, t, h,
                     y0, y, mu, alp, n_iters):
        raise NotImplementedError

    def backward_step(self, tf, h, y0, y, mu, alp, n_iters):
        raise NotImplementedError

    def K(self, t, h, x0, x1, alp):
        raise NotImplementedError

    def Kx0(self, t, h, x0, x1, alp, dx0):
        raise NotImplementedError
        
    def Kx1(self, t, h, x0, x1, alp, dx1):
        raise NotImplementedError

    def Kx0_adjoint(self, t, h, x0, x1, alp, ax0):
        raise NotImplementedError

    def Kx1_adjoint(self, t, h, x0, x1, alp, ax1):
        raise NotImplementedError

    def Kalp_adjoint(self, t, h, x0, x1, alp, ax1):
        raise NotImplementedError

    # def solve_S1(self, y0, y, mu, tf, alp, h, n_inner, ai):
    def solve_F_ymu(self, t, h, y0, y, mu, alp, n_inner, rhs):
        raise NotImplementedError

    def solve_F_ymu_adjoint(self, tf, h, y0, y, mu, alp, n_inner, ry, rmu):
        raise NotImplementedError

    @partial(jax.jit, static_argnums=(0,))
    def forward_step(self, t, h, y0, y, mu, alp, n_iters):
        man = self.man
        def body_fn(_, carry):
            y, mu = carry
            diff = y - man.n_func(y, mu) - y0 - h * self.K(t, h, y0, y, alp)
            diff1 = man.constraint(y)
            dmu = man.d_constraint(y, diff) - diff1
            dy  = -diff + man.n_func(y, dmu)
            return y + dy, mu + dmu

        y, mu = jax.lax.fori_loop(0, n_iters, body_fn, (y, mu))
        return y, mu

    @partial(jax.jit, static_argnums=(0,))    
    def backward_step(self, tf, h, y0, y, mu, alp, n_iters):
        man = self.man
        
        def body_fn(_, carry):
            y0, mu = carry
            diff = y0 + h * self.K(tf - h , h, y0, y, alp) \
                - y + man.n_func(y, mu)
            diff1 = man.constraint(y0)
            dmu = -man.d_constraint(y0, diff) + diff1
            dy0 = -diff - man.n_func(y0, dmu)
            return y0 + dy0, mu + dmu

        y0, mu = jax.lax.fori_loop(0, n_iters, body_fn, (y0, mu))
        return y0, mu

    def adjoint_gradient(self, alp,
                         fg_path_pay_off,
                         fg_final_pay_off,
                         params):
        # version with no fg_path_pay_off
        t0, t_final, n_div, n_inner = params
        h = t_final / n_div
        y0 = self.x_0(alp)
        y = y0.copy()
        mu = self.initialize_mu()
        
        t = t0
        for _ in range(n_div):
            y, mu = self.forward_step(t, h, y0, y, mu, alp, n_inner)
            y0 = y.copy()
            t += h

        f_final, egf_x, egf_alp0 = fg_final_pay_off(t, y, alp)
        a_i = egf_x
        path_sum = 0
        g_path_sum_a = jnp.zeros_like(alp)
        g_phi_a = 0

        for i in range(n_div):
            y0, mu0 = self.backward_step(t, h, y0, y, mu, alp, n_inner)
            
            if fg_path_pay_off:
                # _, _, gvfa = self.dxa_vector_field_adjoint(t, y, alp, a_i)
                f_path, eg_path_x, eg_path_a = fg_path_pay_off(t, y, alp)
                g_path_sum_a += eg_path_a*h
                path_sum += f_path*h
                
                # g_path_sum_x += eg_path_x*h
                # a_i = a_i+ eg_path_x*h
                a_hat = self.solve_F_ymu_adjoint(
                    t, h, y0, y, mu, alp, n_inner,
                    a_i+ eg_path_x*h, jnp.zeros_like(mu))[0]
                a_i = self.man.aff_proj(y0, a_hat + h*self.Kx0_adjoint(t-h, h, y0, y, alp, a_hat))
                g_phi_a += h*self.Kalp_adjoint(t-h, h, y0, y, alp, a_hat)
            else:
                a_hat = self.solve_F_ymu_adjoint(
                    t, h, y0, y, mu, alp, n_inner,
                    a_i, jnp.zeros_like(mu))[0]
                a_i = self.man.aff_proj(y0, a_hat + h*self.Kx0_adjoint(t-h, h, y0, y, alp, a_hat))
                g_phi_a += h*self.Kalp_adjoint(t-h, h, y0, y, alp, a_hat)
                
            y = y0.copy()
            mu = mu0.copy()
            t -= h
        egf_alp_tot = egf_alp0 + g_path_sum_a + g_phi_a + self.da_x_0_T(alp, a_i)
        return y, a_i, f_final, path_sum, f_final+path_sum, egf_alp0, g_path_sum_a, g_phi_a, self.da_x_0_T(alp, a_i), egf_alp_tot

    def integrate(self, alp,
                  fg_path_pay_off,
                  fg_final_pay_off,
                  params):
        # version with no fg_path_pay_off
        t0, t_final, n_div, n_inner = params
        h = t_final / n_div
        y0 = self.x_0(alp)
        y = y0.copy()
        mu = self.initialize_mu()
        
        t = t0
        path_sum = 0
        
        for _ in range(n_div):
            y, mu = self.forward_step(t, h, y0, y, mu, alp, n_inner)
            if fg_path_pay_off:
                f_path, _, _ = fg_path_pay_off(t+h, y, alp)
                path_sum += f_path*h
            
            y0 = y.copy()
            t += h

        f_final, _, _ = fg_final_pay_off(t, y, alp)
        return y, f_final, path_sum, f_final+path_sum
    


