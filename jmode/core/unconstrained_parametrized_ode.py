"""Unconstrained specialization of the parametrized ODE solver."""
from collections.abc import Sequence
from typing import Any, Callable

from jax import Array, jit, lax
import jax.numpy as jnp

from .parametrized_ode import (
    AdjointResult, ForwardTolerances, IntegrationResult, Numeric, ParametrizedODE, PathPayoff,
    PathReducer, PayoffWithGradient, Trajectory, TransposeStatus, _checked_result, _default_transpose_rtol,
    _mask_failed_transpose, _relative_transpose_residual, _transpose_status,
)


class UnconstrainedParametrizedODE(ParametrizedODE):
    """Euclidean steps and adjoints with the shared time-grid integration loop.

    Pass ``man=None`` when the subclass needs no manifold object. Subclasses
    supply the initial state and vector field as in :class:`ParametrizedODE`.
    """

    def initialize_mu(self) -> Array:
        """Return the empty multiplier array used by the shared integration loop."""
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
                            adjoint_rtol: Numeric) -> tuple[Array, TransposeStatus]:
        return self._solve_unconstrained_transpose(t0, t1 - t0, y0, y, alp, rhs, n_inner, adjoint_rtol)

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
        """Integrate on an explicit grid or build a uniform grid from ``params``.

        Supply ``ts`` and ``n_inner`` together or provide the tuple
        ``(t0, t_final, n_div, n_inner)``. Payoff callbacks and returned
        values follow :meth:`ParametrizedODE.integrate`.
        """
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
        """Differentiate the discrete objective on an explicit or legacy grid.

        Use the same grid inputs as :meth:`integrate`. Payoff callbacks and
        the returned gradient follow :meth:`ParametrizedODE.adjoint_gradient`.
        """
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
        """Evaluate a legacy forward Euler objective and one directional derivative.

        ``params=(t_final, n_div)`` defines a uniform grid starting at zero.
        Both callbacks return the value, the state directional derivative,
        and the parameter directional derivative. The path callback takes
        ``(t, x, alp, dx, dalp)`` at each right endpoint. The terminal
        callback takes ``(x, alp, dx, dalp)``.

        Return the path integral, terminal value, terminal state, total
        objective, terminal state and parameter derivative contributions,
        path derivative, and total derivative, in that order.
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
                t_next = t_final * (j + 1) / n_div
                path_contrib = path_pay_off(t_next, x_i, alp, dx_i, dalp)
                path_sum += path_contrib[0]*h
                d_path_sum += path_contrib[1]*h + path_contrib[2]*h

        fpay, dx_fpay, dalp_fpay = final_pay_off(x_i, alp, dx_i, dalp)
        return path_sum, fpay, x_i, path_sum + fpay, dx_fpay, dalp_fpay, \
            d_path_sum, dx_fpay + dalp_fpay + d_path_sum

    @jit(static_argnums=(0,))
    def forward_step(self, t: Numeric, h: Numeric, y0: Array,
                     y: Array, alp: Array, n_iters: int) -> Array:
        """Iterate for the endpoint at ``t+h`` from the initial guess ``y``.

        ``y0`` is the known state at ``t``. Use ``forward_step_with_status``
        to check convergence of a grid step.
        """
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
        """Iterate for the state at ``tf-h`` given the endpoint ``y`` at ``tf``.

        ``y0`` is the initial guess. Return the candidate after ``n_iters``
        fixed-point updates.
        """
        abi = self.ambient_integrator

        def body_fn(_: Any, y0: Array) -> Array:
            diff = y0 + h * abi.K(tf - h, h, y0, y, alp) \
                - y
            return y0 - diff

        y0 = lax.fori_loop(0, n_iters, body_fn, y0)
        return y0

    def solve_F_ymu_adj(
            self, t: Numeric, h: Numeric, y0: Array, y: Array, alp: Array, ry: Array,
            n_inner: int | Array, *, adjoint_rtol: Numeric | None = None) -> Array:
        """Solve the unconstrained transpose system for state cotangent ``ry``.

        ``t`` is the step's start time and ``h`` its width. The result has
        the shape of ``ry``. Convergence handling follows the base solver.
        """
        if adjoint_rtol is None:
            adjoint_rtol = _default_transpose_rtol(self.F_ymu_tol, ry)
        result, status = self._solve_unconstrained_transpose(t, h, y0, y, alp, ry, n_inner, adjoint_rtol)
        return _checked_result(_mask_failed_transpose(result, status), status)

    @jit(static_argnums=(0,))
    def _solve_unconstrained_transpose(
            self, t: Numeric, h: Numeric, y0: Array, y: Array, alp: Array, ry: Array,
            n_inner: int | Array, adjoint_rtol: Numeric) -> tuple[Array, TransposeStatus]:
        abi = self.ambient_integrator

        def update(_, ay):
            return ry + h * abi.Kx1_adj(t, h, y0, y, alp, ay)

        ay = lax.fori_loop(0, n_inner, update, ry)
        rhs_scale = jnp.max(jnp.abs(ry), initial=0)
        residual = _relative_transpose_residual(update(0, ay), ay, rhs_scale)
        return ay, _transpose_status(t, t + h, residual, adjoint_rtol, jnp.maximum(0, n_inner), n_inner, (ay,))

    @jit(static_argnums=(0,))
    def F_ymu(self, t: Numeric, h: Numeric,
              y0: Array, y: Array,
              alp: Array,
              dy: Array) -> tuple[Array, Array]:
        """Return the step residual and its JVP in endpoint direction ``dy``."""
        abi = self.ambient_integrator

        # vf, dvfx, dvfa = self.dxa_vector_field(t+h/2, y, alp, dy, dalp)
        diff = y - y0 - h*abi.K(t, h, y0, y, alp)

        d_diff = dy - h*abi.Kx1(t, h, y0, y, alp, dy)

        return diff, d_diff
