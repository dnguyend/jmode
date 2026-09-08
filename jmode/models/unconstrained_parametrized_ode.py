"""Sphere with variable metric
We propose a simple metric which is position dependent
but Levi-Civita connection and projection are easy to compute
"""
from typing import Type, Callable, Any

from jax import jit, jvp, lax, vjp, Array
import jax.numpy as jnp
from ..manifolds.full_matrix import FullMatrix

type Numeric = float | Array


class UnconstrainedParametrizedODE():
    """Parametrized SDE on a manifold.
    """
    def __init__(self, man: FullMatrix,
                 ambient_integrator_class: Type,
                 static_pars: list) -> None:
        self.man = man
        self.ambient_integrator = ambient_integrator_class(self)
        self.static_pars = static_pars

    def name(self) -> str:
        """ name of the manifold.
        """
        raise NotImplementedError

    def x_0(self, alph: Array) -> Array:
        """ initial point
        """
        raise NotImplementedError

    def vector_field(self, t: Numeric, x: Array, alp: Array) -> Array:
        raise NotImplementedError

    @jit(static_argnums=(0,))
    def da_x_0(self, alp: Array, dalp: Array) -> tuple[Array, Array]:
        return jvp(self.x_0, (alp,), (dalp,))

    @jit(static_argnums=(0,))
    def da_x_0_T(self, alp: Array, b: Array) -> Array:
        # return grad(lambda alp: jnp.sum(self.x_0(alp)*b))(alp)
        return vjp(self.x_0, alp)[1](b)[0]

    @jit(static_argnums=(0,))
    def dxa_vector_field(self, t: Numeric, x: Array, alp: Array,
                         dx: Array, dalp: Array) -> tuple[Array, Array, Array]:
        return *jvp(lambda x: self.vector_field(t, x, alp), (x,), (dx,)), \
            jvp(lambda alp: self.vector_field(t, x, alp), (alp,), (dalp,))[1]

    @jit(static_argnums=(0,))
    def da_vector_field_adj(self, t: Numeric, x: Array,
                            alp: Array, pp: Array) -> Array:
        # return grad(lambda alp: self.man.inner_ambient(
        #    self.vector_field(t, x, alp), a))(alp)
        return vjp(lambda alp: self.vector_field(t, x, alp), alp)[1](pp)[0]

    @jit(static_argnums=(0,))
    def partial_x_vector_field_adj(
            self, t: Numeric, x: Array, alp: Array, pp: Array) -> Array:
        """
        """
        # return grad(lambda x: self.man.inner_ambient(
        #    self.vector_field(t, x, alp), pp))(x)
        return vjp(lambda x: self.vector_field(t, x, alp), x)[1](pp)[0]

    def retractive_euler(self,
                         alp: Array,
                         dalp: Array,
                         path_pay_off: Callable[[Numeric, Array, Array, Array, Array], tuple[Numeric, Numeric, Numeric]] | None,
                         final_pay_off: Callable[[Array, Array, Array, Array], tuple[Numeric, Numeric, Numeric]],
                         params: list) -> tuple[Numeric, Numeric, Array, Numeric, Numeric, Numeric, Numeric, Numeric]:
        """ Euler method with a retraction
        global_manifold need an approx_nearest and derivative
        """
        t_final, n_div = params

        path_sum = jnp.array(0.)
        d_path_sum = jnp.array(0.)
        x_i, dx_i = self.da_x_0(alp, dalp)

        h = t_final/n_div

        for j in range(n_div):
            t = t_final*j/n_div
            vf, dvfx, dvfa = self.dxa_vector_field(t, x_i, alp, dx_i, dalp)

            x_i = x_i + vf*h

            # need to update dz first
            dx_i = dx_i + (dvfx + dvfa)*h

            if path_pay_off:
                path_contrib = path_pay_off(t, x_i, alp, dx_i, dalp)
                path_sum += path_contrib[0]*h
                d_path_sum += path_contrib[1]*h + path_contrib[2]*h

        fpay, dx_fpay, dalp_fpay = final_pay_off(x_i, alp, dx_i, dalp)
        return path_sum, fpay, x_i, path_sum + fpay, dx_fpay, dalp_fpay, \
            d_path_sum, dx_fpay + dalp_fpay + d_path_sum

    @jit(static_argnums=(0,))
    def forward_step(self, t: Numeric, h: Numeric, y0: Array,
                     y: Array, alp: Array, n_iters: int) -> Array:
        abi = self.ambient_integrator

        def body_fn(_: Any, y: Array) -> Array:
            diff = y - y0 - h * abi.K(t, h, y0, y, alp)
            return y - diff

        y = lax.fori_loop(0, n_iters, body_fn, y)
        return y

    @jit(static_argnums=(0,))
    def backward_step(
            self, tf: Numeric, h: Numeric, y0: Array, y: Array,
            alp: Array, n_iters: int) -> tuple[Array, Array]:
        abi = self.ambient_integrator

        def body_fn(_: Any, y0: Array) -> Array:
            diff = y0 + h * abi.K(tf - h, h, y0, y, alp) \
                - y
            return y0 - diff

        y0 = lax.fori_loop(0, n_iters, body_fn, y0)
        return y0

    def adjoint_gradient(self, alp: Array,
                         fg_path_pay_off: Callable[[Numeric, Array, Array],
                                                   tuple[Numeric, Array, Array]] | None,
                         fg_final_pay_off: Callable[[Numeric, Array, Array],
                                                    tuple[Numeric, Array, Array]],
                         params: tuple[Numeric, Numeric, int, int]) -> \
            tuple[Array, Array, Numeric, Numeric, Numeric, Array,
                  Array, Array, Array, Array]:
        abi = self.ambient_integrator
        man = self.man
        t0, t_final, n_div, n_inner = params
        h = t_final / n_div
        y0 = self.x_0(alp)
        y = y0.copy()

        t = t0
        for _ in range(n_div):
            y, mu = self.forward_step(t, h, y0, y, mu, alp, n_inner)
            y0 = y.copy()
            t += h

        f_final, egf_x, egf_alp0 = fg_final_pay_off(t, y, alp)
        a_i = egf_x
        y_final = y[...]
        path_sum: Numeric = jnp.array(0.)
        g_path_sum_a = jnp.zeros_like(alp)
        g_phi_a = jnp.zeros_like(alp)

        for i in range(n_div):
            y0 = self.backward_step(t, h, y0, y, alp, n_inner)

            if fg_path_pay_off:
                # _, _, gvfa = self.dxa_vector_field_adjoint(t, y, alp, a_i)
                f_path, eg_path_x, eg_path_a = fg_path_pay_off(t, y, alp)
                g_path_sum_a += eg_path_a*h
                path_sum += f_path*h

                # g_path_sum_x += eg_path_x*h
                # a_i = a_i+ eg_path_x*h
                a_hat = self.solve_F_ymu_adj(
                    t, h, y0, y, alp,
                    a_i + eg_path_x*h, n_inner)[0]
                a_i = a_hat + h*abi.Kx0_adj(t-h, h, y0, y, alp, a_hat)
                g_phi_a += h*abi.Kalp_adj(t-h, h, y0, y, alp, a_hat)
            else:
                a_hat = self.solve_F_ymu_adj(
                    t, h, y0, y, alp,
                    a_i, n_inner)[0]
                a_i = a_hat + h*abi.Kx0_adj(t-h, h, y0, y, alp, a_hat)
                g_phi_a += h*abi.Kalp_adj(t-h, h, y0, y, alp, a_hat)

            y = y0.copy()
            t -= h
        egf_alp_tot = egf_alp0 + g_path_sum_a + g_phi_a + self.da_x_0_T(alp, a_i)
        return y, y_final, f_final, path_sum, f_final+path_sum, egf_alp0, \
            g_path_sum_a, g_phi_a, self.da_x_0_T(alp, a_i), egf_alp_tot

    def integrate(self, alp: Array,
                  fg_path_pay_off: Callable[[Numeric, Array, Array],
                                            tuple[Numeric, Array, Array]] | None,
                  fg_final_pay_off: Callable[[Numeric, Array, Array],
                                             tuple[Numeric, Array, Array]],
                  params: tuple[Numeric, Numeric, int, int]) ->\
            tuple[Array, Numeric, Numeric, Numeric]:
        # version with no fg_path_pay_off
        t0, t_final, n_div, n_inner = params
        h = t_final / n_div
        y0 = self.x_0(alp)
        y = y0.copy()

        t = t0
        path_sum: Numeric = 0.

        for _ in range(n_div):
            y = self.forward_step(t, h, y0, y, alp, n_inner)
            if fg_path_pay_off:
                f_path, _, _ = fg_path_pay_off(t+h, y, alp)
                path_sum += f_path*h

            y0 = y.copy()
            t += h

        f_final, _, _ = fg_final_pay_off(t, y, alp)
        return y, f_final, path_sum, f_final+path_sum

    @jit(static_argnums=(0,))
    def solve_F_ymu_adj(
            self, t: Numeric, h: Numeric,
            y0: Array, y: Array,
            alp: Array, ry: Array, n_inner: int) \
            -> Array:
        abi = self.ambient_integrator

        ay = ry.copy()

        def cond_fn(carry: tuple[Any, int]) -> bool:
            _, i = carry
            return i < n_inner

        def body_fn(carry: tuple[Array, int]) -> tuple[Array, int]:
            ay, i = carry
            ay_CpTNTamu = ay

            ay = ry + h*abi.Kx1_adj(t, h, y0, y, alp, ay_CpTNTamu)
            return ay, i + 1

        ay, _ = lax.while_loop(cond_fn, body_fn, (ay, 0))

        return ay

    @jit(static_argnums=(0,))
    def F_ymu(self, t: Numeric, h: Numeric,
              y0: Array, y: Array,
              alp: Array,
              dy: Array) -> tuple[Array, Array]:
        """ directional derivative of ymu in direction dymu. F_ymu in the paper
        True value y of forward_step is given
        """
        abi = self.ambient_integrator

        # vf, dvfx, dvfa = self.dxa_vector_field(t+h/2, y, alp, dy, dalp)
        diff = y - y0 - h*abi.K(t, h, y0, y, alp)

        d_diff = dy - h*abi.Kx1(t, h, y0, y, alp, dy)

        return diff, d_diff
