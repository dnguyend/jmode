"""Sphere with variable metric
We propose a simple metric which is position dependent
but Levi-Civita connection and projection are easy to compute
"""
import jax
import jax.numpy as jnp

from flax import nnx
# from jax import jvp, grad

from .unconstrained_parametrized_ode import UnconstrainedParametrizedODE


class NeuralUnconstrainedODE(UnconstrainedParametrizedODE):
    """
    """
    def __init__(self, man, ambient_integrator_class, static_pars):
        n, p = man.shape
        super().__init__(man, ambient_integrator_class, static_pars)
        self.x_0_base = static_pars[0]

    def name(self):
        return "NeuralUnconstrainedODE"

    def x_0(self, alp):
        """ i1nitial point
        """
        return alp.ambient_x_0(self.x_0_base)

    def vector_field(self, t, x, alp):
        return alp.ambient_vector_field(x)

    def adjoint_gradient(self, alp,
                         fg_path_pay_off,
                         fg_final_pay_off,
                         params):
        abi = self.ambient_integrator
        t0, t_final, n_div, n_inner = params
        h = t_final / n_div
        y0 = self.x_0(alp)
        y = y0.copy()

        t = t0
        for _ in range(n_div):
            y = self.forward_step(t, h, y0, y, alp, n_inner)
            y0 = y.copy()
            t += h

        f_final, egf_x, egf_alp0 = fg_final_pay_off(t, y, alp)
        a_i = egf_x
        path_sum = 0
        g_path_sum_a = jax.tree.map(jnp.zeros_like, alp)
        g_phi_a = jax.tree.map(jnp.zeros_like, alp)

        for i in range(n_div):
            y0 = self.backward_step(t, h, y0, y, alp, n_inner)

            if fg_path_pay_off:
                # _, _, gvfa = self.dxa_vector_field_adjoint(t, y, alp, a_i)
                f_path, eg_path_x, eg_path_a = fg_path_pay_off(t, y, alp)
                nnx.update(g_path_sum_a,
                           jax.tree.map(lambda p, g: p+h*g,
                                        nnx.state(g_path_sum_a),
                                        nnx.state(eg_path_a)))
                path_sum += f_path*h

                a_hat = self.solve_F_ymu_adjoint(
                    t, h, y0, y, alp, n_inner,
                    a_i + eg_path_x*h)
                a_i = a_hat + h*abi.Kx0_adjoint(t-h, h, y0, y, alp, a_hat)
                # g_phi_a += h*abi.Kalp_adjoint(t-h, h, y0, y, alp, a_hat)
                nnx.update(g_phi_a,
                           jax.tree.map(lambda p, g: p+h*g,
                                        nnx.state(g_phi_a),
                                        nnx.state(
                                            abi.Kalp_adjoint(t-h, h, y0, y, alp, a_hat)
                                        )))

            else:
                a_hat = self.solve_F_ymu_adjoint(
                    t, h, y0, y, alp, n_inner, a_i)
                a_i = a_hat + h*abi.Kx0_adjoint(t-h, h, y0, y, alp, a_hat)
                # g_phi_a += h*abi.Kalp_adjoint(t-h, h, y0, y, alp, a_hat)
                nnx.update(g_phi_a,
                           jax.tree.map(lambda p, g: p+h*g,
                                        nnx.state(g_phi_a),
                                        nnx.state(
                                            abi.Kalp_adjoint(t-h, h, y0, y, alp, a_hat)
                                        )))

            y = y0.copy()
            t -= h
        egf_alp_tot = jax.tree.map(jnp.zeros_like, alp)
        nnx.update(
            egf_alp_tot,
            jax.tree.map(lambda p1, p2, p3, p4: p1+p2+p3+p4,
                         nnx.state(egf_alp0), nnx.state(g_path_sum_a),
                         nnx.state(g_phi_a), nnx.state(self.da_x_0_T(alp, a_i))))

        return y, a_i, f_final, path_sum, f_final+path_sum, egf_alp0, \
            g_path_sum_a, g_phi_a, self.da_x_0_T(alp, a_i), egf_alp_tot
