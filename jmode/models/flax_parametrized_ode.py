"""Flax version of parametrized_ode
"""
from functools import partial

import jax
from jax import grad, jvp

import jax.numpy as jnp
from flax import nnx
from jmode.manifolds.global_manifold import GlobalManifold
from .parametrized_ode import ParametrizedODE
from jax.numpy import zeros


class NeuralManifoldParameters(nnx.Module):
    """ Template class
    """
    def __init__(self, model: nnx.Module, mnf: GlobalManifold):
        self.model = model  # Holds network parameters (v1)
        self.man = mnf
        n, p = mnf.shape
        self.a_x_0 = nnx.Param(zeros((n, p)))

    def ambient_x_0(self, x_0_base):
        return x_0_base + self.a_x_0

    def ambient_vector_field(self, x):
        return self.model(x)


class NeuralParametrizedODE(ParametrizedODE):
    """Parametrized ODE on a manifold.
    the parameters
    """
    def __init__(self, man, ambient_integrator_class, static_pars):
        self.man = man
        self.ambient_integrator = ambient_integrator_class(self)
        self.static_pars = static_pars
        self.x_0_base = static_pars[0]

    def name(self):
        """ name of the manifold.
        """
        raise NotImplementedError

    def x_0(self, alp):
        """ initial point
        """
        return self.man.approx_nearest(alp.ambient_x_0(self.x_0_base))

    def vector_field(self, t, x, alp):
        return self.man.aff_proj(x, alp.ambient_vector_field(x))

    def da_x_0(self, alp, dalp):
        return jvp(self.x_0, (alp,), (dalp,))

    def da_x_0_T(self, alp, b):
        return grad(lambda alp: jnp.sum(self.x_0(alp)*b))(alp)

    def dxa_vector_field(self, t, x, alp, dx, dalp):
        return *jvp(lambda x: self.vector_field(t, x, alp), (x,), (dx,)), \
            jvp(lambda alp: self.vector_field(t, x, alp), (alp,), (dalp,))[1]

    def da_vector_field_adjoint(self, t, x, alp, a):
        """
        return self.vector_field(t, x, alp), \
            grad(lambda x: self.man.inner_ambient(
                self.vector_field(t, x, alp), a))(x), \
            grad(lambda alp: self.man.inner_ambient(
                self.vector_field(t, x, alp), a))(alp)
        """
        return grad(lambda alp: self.man.inner_ambient(
            self.vector_field(t, x, alp), a))(alp)

    @partial(jax.jit, static_argnums=(0,))
    def partial_x_vector_field_adjoint(self, t, x, alp, pp):
        """
        """
        return grad(lambda x: self.man.inner_ambient(
            self.vector_field(t, x, alp), pp))(x)

    def retractive_euler(self,
                         alp,
                         dalp,
                         path_pay_off,
                         final_pay_off,
                         params):
        """ Euler method with a retraction
        """
        t_final, n_div = params

        path_sum = 0
        d_path_sum = 0
        x_i, dx_i = self.da_x_0(alp, dalp)

        h = t_final/n_div

        for j in range(n_div):
            t = t_final*j/n_div
            vf, dvfx, dvfa = self.dxa_vector_field(t, x_i, alp, dx_i, dalp)

            z = x_i + vf*h

            # need to update dz first
            dz = dx_i + (dvfx + dvfa)*h
            x_i, dx_i = self.man.d_approx_nearest(z, dz)

            if path_pay_off:
                path_contrib = path_pay_off(t, x_i, alp, dx_i, dalp)
                path_sum += path_contrib[0]*h
                d_path_sum += path_contrib[1]*h + path_contrib[2]*h

        fpay, dx_fpay, dalp_fpay = final_pay_off(x_i, alp, dx_i, dalp)
        return path_sum, fpay, x_i, path_sum + fpay, dx_fpay, dalp_fpay, \
            d_path_sum, dx_fpay + dalp_fpay + d_path_sum

    def initialize_mu(self):
        raise NotImplementedError

    @jax.jit(static_argnums=(0,))
    def forward_step(self, t, h, y0, y, mu, alp, n_iters):
        man = self.man
        abi = self.ambient_integrator

        def body_fn(_, carry):
            y, mu = carry
            diff = y - man.n_func(y, mu) - y0 - h * abi.K(t, h, y0, y, alp)
            diff1 = man.constraint(y)
            dmu = man.d_constraint(y, diff) - diff1
            dy = -diff + man.n_func(y, dmu)
            return y + dy, mu + dmu

        y, mu = jax.lax.fori_loop(0, n_iters, body_fn, (y, mu))
        return y, mu

    @jax.jit(static_argnums=(0,))
    def backward_step(self, tf, h, y0, y, mu, alp, n_iters):
        man = self.man
        abi = self.ambient_integrator

        def body_fn(_, carry):
            y0, mu = carry
            diff = y0 + h * abi.K(tf - h, h, y0, y, alp) \
                - y + man.n_func(y, mu)
            diff1 = man.constraint(y0)
            dmu = -man.d_constraint(y0, diff) + diff1
            dy0 = -diff - man.n_func(y0, dmu)
            return y0 + dy0, mu + dmu

        y0, mu = jax.lax.fori_loop(0, n_iters, body_fn, (y0, mu))
        return y0, mu

    def adjoint_gradient(self,
                         alp: nnx.Module,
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
        for _ in range(n_div):
            y, mu = self.forward_step(t, h, y0, y, mu, alp, n_inner)
            y0 = y.copy()
            t += h

        f_final, egf_x, egf_alp0 = fg_final_pay_off(t, y, alp)
        a_i = egf_x
        path_sum = 0
        g_path_sum_a = jax.tree.map(jnp.zeros_like, alp)
        g_phi_a = jax.tree.map(jnp.zeros_like, alp)

        for i in range(n_div):
            y0, mu0 = self.backward_step(t, h, y0, y, mu, alp, n_inner)

            if fg_path_pay_off:
                # _, _, gvfa = self.dxa_vector_field_adjoint(t, y, alp, a_i)
                f_path, eg_path_x, eg_path_a = fg_path_pay_off(t, y, alp)
                # g_path_sum_a += eg_path_a*h
                nnx.update(g_path_sum_a,
                           jax.tree.map(lambda p, g: p+h*g,
                                        nnx.state(g_path_sum_a),
                                        nnx.state(eg_path_a)))
                
                path_sum += f_path*h

                a_hat = self.solve_F_ymu_adjoint(
                    t, h, y0, y, mu, alp, n_inner,
                    a_i + eg_path_x*h, jnp.zeros_like(mu))[0]
                a_i = man.aff_proj_T(y0, a_hat + h*abi.Kx0_adjoint(t-h, h, y0, y, alp, a_hat))
                # g_phi_a += h*abi.Kalp_adjoint(t-h, h, y0, y, alp, a_hat)
                nnx.update(g_phi_a,
                           jax.tree.map(lambda p, g: p+h*g,
                                        nnx.state(g_phi_a),
                                        nnx.state(
                                            abi.Kalp_adjoint(t-h, h, y0, y, alp, a_hat)
                                        )))
                
            else:
                a_hat = self.solve_F_ymu_adjoint(
                    t, h, y0, y, mu, alp, n_inner,
                    a_i, jnp.zeros_like(mu))[0]
                a_i = man.aff_proj_T(
                    y0,
                    a_hat
                    + h*abi.Kx0_adjoint(t-h, h, y0, y, alp, a_hat))
                # g_phi_a += h*abi.Kalp_adjoint(t-h, h, y0, y, alp, a_hat)
                nnx.update(g_phi_a,
                           jax.tree.map(lambda p, g: p+h*g,
                                        nnx.state(g_phi_a),
                                        nnx.state(
                                            abi.Kalp_adjoint(t-h, h, y0, y, alp, a_hat)
                                        )))

            y = y0.copy()
            mu = mu0.copy()
            t -= h
        # egf_alp_tot = egf_alp0 + g_path_sum_a + g_phi_a + self.da_x_0_T(alp, a_i)
        egf_alp_tot = jax.tree.map(jnp.zeros_like, alp)
        nnx.update(
            egf_alp_tot,
            jax.tree.map(lambda p1, p2, p3, p4: p1+p2+p3+p4,
                         nnx.state(egf_alp0), nnx.state(g_path_sum_a),
                         nnx.state(g_phi_a), nnx.state(self.da_x_0_T(alp, a_i))))
        
        return y, a_i, f_final, path_sum, f_final+path_sum, egf_alp0, \
            g_path_sum_a, g_phi_a, self.da_x_0_T(alp, a_i), egf_alp_tot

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

    @partial(jax.jit, static_argnums=(0,))
    def solve_kpp_inv_F_ymu_adjoint(self, t, h, y0, y, mu, alp, n_inner, ry, rmu):
        mnf = self.man
        abi = self.ambient_integrator

        ay = ry.copy()
        amu = rmu.copy()

        def cond_fn(carry):
            _, _, i = carry
            return i < n_inner

        def body_fn(carry):
            ay, amu, i = carry
            amu = rmu
            ay_CpTNTamu = ay - mnf.d_constraint_adj(
                y, amu + mnf.n_func_adj(y, ay))

            ay = ry + mnf.d_n_func_adj(y, ay_CpTNTamu, mu) \
                + h*abi.Kx1_adjoint(t, h, y0, y, alp, ay_CpTNTamu)
            return ay, amu, i + 1

        ay, amu, _ = jax.lax.while_loop(cond_fn, body_fn, (ay, amu, 0))

        return ay, amu

    @partial(jax.jit, static_argnums=(0,))
    def F_ymu(self, t, h, y0, y, mu, alp, n_inner, dy, dmu):
        """ directional derivative of ymu in direction dymu. F_ymu in the paper
        True value y of forward_step is given
        """
        mnf = self.man
        abi = self.ambient_integrator

        # vf, dvfx, dvfa = self.dxa_vector_field(t+h/2, y, alp, dy, dalp)
        diff = y - mnf.n_func(y, mu) - y0 - h*abi.K(t, h, y0, y, alp)
        diff1 = mnf.constraint(y)

        d_diff = dy - mnf.d_n_func(y, dy, mu) - mnf.n_func(y, dmu) \
            - h*abi.Kx1(t, h, y0, y, alp, dy)
        d_diff1 = mnf.d_constraint(y, dy)

        return [diff, diff1], [d_diff, d_diff1]

    @partial(jax.jit, static_argnums=(0,))
    def solve_F_ymu_adjoint(self, tf, h, y0, y, mu, alp, n_inner, ry, rmu):
        """
        """
        return self.man.kpp_inv_adj(
            y, mu,
            *self.solve_kpp_inv_F_ymu_adjoint(tf-h, h, y0, y, mu, alp, n_inner, ry, rmu))
