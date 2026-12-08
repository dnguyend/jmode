"""Unconstrained specialization of the parametrized ODE solver."""
from collections.abc import Sequence
from typing import Any, Callable

from jax import Array, jit, lax
import jax.numpy as jnp

from .parametrized_ode import (
    AdjointResult, ForwardTolerances, IntegrationResult, Numeric, ParametrizedODE, PathPayoff,
    PathReducer, PayoffWithGradient, Trajectory,
)


class UnconstrainedParametrizedODE(ParametrizedODE):
    """Euclidean steps and adjoints with the shared time-grid integration loop."""

    def initialize_mu(self) -> Array:
        return jnp.empty((0,))

    def _advance(self, t0: Numeric, t1: Numeric, y0: Array, y: Array, mu: Array,
                 alp, n_inner: int | Array) -> tuple[Array, Array, Array]:
        return (self.forward_step(t0, t1 - t0, y0, y, alp, n_inner), mu,
                jnp.maximum(0, jnp.asarray(n_inner, dtype=jnp.int32)))

    def _forward_residuals(self, t: Numeric, h: Numeric, y0: Array, y: Array,
                           mu: Array, alp) -> tuple[Array, Array]:
        return y - y0 - h * self.ambient_integrator.K(t, h, y0, y, alp), mu

    def _solve_step_adjoint(self, t0: Numeric, t1: Numeric, y0: Array, y: Array,
                            mu: Array, alp, rhs: Array, n_inner: int | Array,
                            adjoint_rtol: Numeric) -> Array:
        # The unconstrained solver uses a fixed iteration count.
        return self.solve_F_ymu_adj(t0, t1 - t0, y0, y, alp, rhs, n_inner)

    def _project_adjoint(self, y: Array, covector: Array) -> Array:
        return covector

    @staticmethod
    def _time_grid(
            ts: Array | Sequence[Numeric] | None, n_inner: int | Array | None,
            params: Sequence[Numeric] | None,
    ) -> tuple[Array, int | Array]:
        """Accept an explicit grid or the original (t0, t_final, n_div, n_inner)."""
        if params is not None:
            if ts is not None or n_inner is not None:
                raise TypeError("Supply either params or an explicit time grid and n_inner")
            ts = params
        if n_inner is None:
            t0, t_final, n_div, n_inner = ts
            ts = jnp.linspace(t0, t_final, n_div + 1)
        return ts, n_inner

    def integrate[Params](
            self, alp: Params, fg_path_pay_off: PathPayoff[Params] | None,
            fg_final_pay_off: PayoffWithGradient[Params],
            ts: Array | Sequence[Numeric] | None = None, n_inner: int | Array | None = None,
            quadrature: str = "right", *, params: Sequence[Numeric] | None = None,
        store_trajectory: bool = False, path_reduce: PathReducer | None = None,
        forward_tolerances: ForwardTolerances | None = None,
    ) -> IntegrationResult | tuple[IntegrationResult, Trajectory]:
        ts, n_inner = self._time_grid(ts, n_inner, params)
        return super().integrate(
            alp, fg_path_pay_off, fg_final_pay_off, ts, n_inner, quadrature,
            store_trajectory=store_trajectory, path_reduce=path_reduce,
            forward_tolerances=forward_tolerances)

    def adjoint_gradient[Params](
            self, alp: Params, fg_path_pay_off: PathPayoff[Params] | None,
            fg_final_pay_off: PayoffWithGradient[Params],
            ts: Array | Sequence[Numeric] | None = None, n_inner: int | Array | None = None,
            quadrature: str = "right", *, params: Sequence[Numeric] | None = None,
            store_trajectory: bool = False, path_reduce: PathReducer | None = None,
            forward_tolerances: ForwardTolerances | None = None,
            adjoint_rtol: Numeric | None = None,
    ) -> AdjointResult[Params]:
        ts, n_inner = self._time_grid(ts, n_inner, params)
        return super().adjoint_gradient(
            alp, fg_path_pay_off, fg_final_pay_off, ts, n_inner, quadrature,
            store_trajectory=store_trajectory, path_reduce=path_reduce,
            forward_tolerances=forward_tolerances, adjoint_rtol=adjoint_rtol)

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
            alp: Array, n_iters: int) -> Array:
        abi = self.ambient_integrator

        def body_fn(_: Any, y0: Array) -> Array:
            diff = y0 + h * abi.K(tf - h, h, y0, y, alp) \
                - y
            return y0 - diff

        y0 = lax.fori_loop(0, n_iters, body_fn, y0)
        return y0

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
