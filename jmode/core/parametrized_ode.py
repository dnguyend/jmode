"""Integration and discrete adjoints for parametrized ODEs."""
from __future__ import annotations
from typing import Type, Callable, NamedTuple
from jax import eval_shape, jit, jvp, vjp, lax, tree, value_and_grad, Array
from jax.core import Tracer

import jax.numpy as jnp
from ..manifolds.global_manifold import GlobalManifold
from .quadrature import integration_weights

#: A Python number or JAX array used for times, weights, or payoff values.
type Numeric = float | Array
#: A callback taking time, state, and parameters and returning a payoff value.
type Payoff[Params] = Callable[[Numeric, Array, Params], Numeric]
#: A scalar payoff callback returning its value, state derivative, and parameter derivative.
type PayoffWithGradient[Params] = Callable[[Numeric, Array, Params], tuple[Numeric, Array, Params]]
#: A path callback returning an integrand or the scalar integrand with its two derivatives.
type PathPayoff[Params] = Callable[[Numeric, Array, Params], Numeric | tuple[Numeric, Array, Params]]
#: A scalar function evaluated on the integrated path integrand.
type PathReducer = Callable[[Array], Numeric]
#: Two arrays of forward states and their matching multipliers, stacked by node.
type Trajectory = tuple[Array, Array]
#: Terminal state, terminal payoff, path integral, and total objective.
type IntegrationResult = tuple[Array, Numeric, Array, Numeric]
#: Initial state, result state, payoff values, four derivative contributions, and total gradient.
type AdjointResult[Params] = tuple[
    Array, Array, Numeric, Array, Numeric, Params, Params, Params, Params, Params
]
type _AdjointCarry[GradientState] = tuple[Array, Array, GradientState, GradientState, TransposeStatus]


class ForwardTolerances(NamedTuple):
    """Absolute infinity-norm tolerances for a forward step.

    ``step`` bounds the residual of the discrete step equation and
    ``constraint`` bounds the manifold constraint at its endpoint.
    """

    step: Numeric
    constraint: Numeric


class StepConvergenceError(RuntimeError):
    """A forward step failed to satisfy its primal equations."""

    def __init__(self, status: ForwardStatus):
        self.status = status
        super().__init__(
            f"Forward step {int(status.step)} on [{float(status.t0):.16g}, "
            f"{float(status.t1):.16g}] failed after {int(status.iterations)} iterations. "
            f"Step residual {float(status.step_residual):.6g} "
            f"(tolerance {float(status.step_tol):.6g}), "
            f"constraint residual {float(status.constraint_residual):.6g} "
            f"(tolerance {float(status.constraint_tol):.6g}), finite={bool(status.finite)}."
        )


class ForwardStatus(NamedTuple):
    """Forward status with one-based index of the first failed step.

    ``step=0`` means success and carries the last accepted diagnostics.
    ``t0`` and ``t1`` are the step endpoints. The two residuals are infinity
    norms, ``iterations`` counts forward iterations, and ``finite`` records
    whether the endpoint, multiplier, and both residuals were finite.
    """

    step: Array
    t0: Array
    t1: Array
    step_residual: Array
    constraint_residual: Array
    step_tol: Array
    constraint_tol: Array
    iterations: Array
    finite: Array

    @property
    def ok(self) -> Array:
        """Return whether the forward steps succeeded."""
        return self.step == 0

    def raise_if_failed(self) -> None:
        """Inspect the status at the Python boundary, outside JAX transformations."""
        if int(self.step) != 0:
            raise StepConvergenceError(self)


class TransposeConvergenceError(RuntimeError):
    """A reverse step failed to solve its transpose system."""

    def __init__(self, status: TransposeStatus):
        self.status = status
        super().__init__(
            f"Transpose solve at step {int(status.step)} on [{float(status.t0):.16g}, "
            f"{float(status.t1):.16g}] failed after {int(status.iterations)} of "
            f"{int(status.iteration_limit)} iterations. Relative residual "
            f"{float(status.relative_residual):.6g} (tolerance {float(status.rtol):.6g}), "
            f"finite={bool(status.finite)}."
        )


class TransposeStatus(NamedTuple):
    """Transpose status with one-based index of the first failed reverse step.

    ``step=0`` means success. The diagnostic includes the step endpoints,
    relative residual of the preconditioned equation, tolerance ``rtol``,
    iteration count and limit, and finiteness of the residual and covectors.
    """

    step: Array
    t0: Array
    t1: Array
    relative_residual: Array
    rtol: Array
    iterations: Array
    iteration_limit: Array
    finite: Array

    @property
    def ok(self) -> Array:
        """Return whether the transpose solves succeeded."""
        return self.step == 0

    def raise_if_failed(self) -> None:
        """Raise :class:`TransposeConvergenceError` outside JAX transformations."""
        if int(self.step) != 0:
            raise TransposeConvergenceError(self)


class AdjointStatus(NamedTuple):
    """Forward grid status and transpose status from the reverse sweep.

    When the forward grid fails, the transpose status has zero iterations.
    Forward diagnostic fields remain accessible directly.
    """

    forward: ForwardStatus
    transpose: TransposeStatus

    @property
    def ok(self) -> Array:
        """Return whether both the forward grid and reverse sweep succeeded."""
        return self.forward.ok & self.transpose.ok

    def __getattr__(self, name: str) -> Array:
        if name in ForwardStatus._fields:
            return getattr(self.forward, name)
        raise AttributeError(name)

    def raise_if_failed(self) -> None:
        """Raise the convergence error for the failed forward or reverse step."""
        self.forward.raise_if_failed()
        self.transpose.raise_if_failed()


type _ForwardCarry = tuple[Array, Array, Array, Numeric | None, ForwardStatus]


def _checked_result(result, status: ForwardStatus | TransposeStatus | AdjointStatus):
    if not isinstance(status.step, Tracer):
        status.raise_if_failed()
    return result


def _invalid_result(value):
    fill = jnp.nan if jnp.issubdtype(jnp.result_type(value), jnp.inexact) else 0
    return jnp.full_like(value, fill)


def _after_forward(status: ForwardStatus, evaluate):
    """Skip evaluation on a failed grid and invalidate the numerical result."""
    return lax.cond(status.ok, evaluate, lambda: tree.map(_invalid_result, eval_shape(evaluate)))


def _initial_transpose_status(ts: Array, y0: Array, n_inner: int | Array,
                              rtol: Numeric) -> TransposeStatus:
    time = ts[-1]
    zero = jnp.zeros((), dtype=jnp.result_type(ts, y0.real, rtol))
    return TransposeStatus(jnp.int32(0), time, time, zero, jnp.asarray(rtol, dtype=zero.dtype),
                           jnp.int32(0), jnp.asarray(n_inner, dtype=jnp.int32), jnp.bool_(True))


def _transpose_status(t0: Numeric, t1: Numeric, relative_residual: Array, rtol: Numeric,
                      iterations: Array, n_inner: int | Array,
                      covectors: tuple[Array, ...]) -> TransposeStatus:
    finite = jnp.isfinite(relative_residual)
    for covector in covectors:
        finite = finite & jnp.all(jnp.isfinite(covector))
    ok = finite & (relative_residual <= rtol)
    return TransposeStatus(
        jnp.where(ok, jnp.int32(0), jnp.int32(1)), jnp.asarray(t0), jnp.asarray(t1),
        relative_residual, jnp.asarray(rtol, dtype=relative_residual.dtype),
        jnp.asarray(iterations, dtype=jnp.int32), jnp.asarray(n_inner, dtype=jnp.int32), finite)


def _relative_transpose_residual(next_ay: Array, ay: Array, rhs_scale: Array) -> Array:
    # The fixed-point defect is the residual of the preconditioned equation.
    # The infinity norm works for very small and large right-hand sides.
    return jnp.max(jnp.abs(next_ay - ay), initial=0) / jnp.where(rhs_scale == 0, 1, rhs_scale)


def _default_transpose_rtol(rtol: Numeric, state: Array) -> Array:
    return jnp.maximum(rtol, 4 * float(jnp.finfo(state.real.dtype).eps))


def _mask_failed_transpose(result, status: TransposeStatus):
    return tree.map(lambda x: jnp.where(status.ok, x, _invalid_result(x)), result)


def _after_adjoint(forward: ForwardStatus, initial: TransposeStatus, evaluate):
    def reverse():
        result, transpose = evaluate()
        return _mask_failed_transpose(result, transpose), transpose

    def skip():
        result_shape, _ = eval_shape(evaluate)
        return tree.map(_invalid_result, result_shape), initial

    result, transpose = lax.cond(forward.ok, reverse, skip)
    return result, AdjointStatus(forward, transpose)


def checkpoint_grid(n_steps: int, r: int) -> list[int]:
    """Return increasing checkpoint indices, including 0 and N.

    ``n_steps`` is nonnegative and ``r`` is the positive target length of
    the last interval. Starting at ``n_steps``, the backward spacings are
    ``r, r+2, r+3, ...``, with the last backward spacing capped at node zero.
    ``checkpoint_grid(30, 2)`` returns ``[0, 6, 13, 19, 24, 28, 30]``.
    """
    n_steps, r = int(n_steps), int(r)
    if n_steps < 0 or r < 1:
        raise ValueError("Need n_steps >= 0 and r >= 1")
    if n_steps == 0:
        return [0]

    # Work backwards from the last checkpoint, n-r.
    if n_steps <= r:
        return [0, n_steps]
    c = n_steps - r
    points = [n_steps, c]
    j = 2
    while c > 0:
        c = max(0, c - (r + j))
        points.append(c)
        j += 1
    return points[::-1]


class ParametrizedODE():
    """Parametrized ODE with constrained steps on a manifold.

    Subclasses supply :meth:`x_0` and :meth:`vector_field`. ``man`` provides
    the constraint, projection, and normal-space operations. Pass a
    ``Kfunc`` subclass as ``ambient_integrator_class``. The solver constructs
    it with this ODE as its argument. ``static_pars`` contains the fixed
    problem data used by the subclass.
    """
    def __init__(self, man: GlobalManifold,
                 ambient_integrator_class: Type,
                 static_pars: list) -> None:
        self.man = man
        self.ambient_integrator = ambient_integrator_class(self)
        self.static_pars = static_pars
        self.F_ymu_tol = 1e-8  # Relative tolerance for the transpose solve.

    def name(self) -> str:
        """Return a descriptive name for the ODE subclass."""
        raise NotImplementedError

    def x_0(self, alph: Array) -> Array:
        """Return the initial state on the manifold for the given parameters."""
        raise NotImplementedError

    def vector_field(self, t: Numeric, x: Array, alp: Array) -> Array:
        """Evaluate the ambient vector field at time ``t`` and state ``x``.

        Return an array with the state shape. Ambient integrators can call
        this method at intermediate states in the ambient space.
        """
        raise NotImplementedError

    @jit(static_argnums=(0,))
    def da_x_0(self, alp: Array, dalp: Array) -> tuple[Array, Array]:
        """Return the initial state and its JVP in parameter direction ``dalp``."""
        return jvp(self.x_0, (alp,), (dalp,))

    @jit(static_argnums=(0,))
    def da_x_0_T(self, alp: Array, b: Array) -> Array:
        """Pull back the initial-state cotangent ``b`` to parameter space."""
        # return grad(lambda alp: jnp.sum(self.x_0(alp)*b))(alp)
        return vjp(self.x_0, alp)[1](b)[0]

    @jit(static_argnums=(0,))
    def dxa_vector_field(self, t: Numeric, x: Array, alp: Array,
                         dx: Array, dalp: Array) -> tuple[Array, Array, Array]:
        """Return the field and its separate state and parameter JVPs.

        The tuple entries are the field value, the derivative along ``dx``,
        and the derivative along ``dalp``.
        """
        return *jvp(lambda x: self.vector_field(t, x, alp), (x,), (dx,)), \
            jvp(lambda alp: self.vector_field(t, x, alp), (alp,), (dalp,))[1]

    @jit(static_argnums=(0,))
    def da_vector_field_adj(self, t: Numeric, x: Array,
                            alp: Array, pp: Array) -> Array:
        """Pull back field cotangent ``pp`` with respect to the parameters."""
        # return grad(lambda alp: self.man.inner_ambient(
        #    self.vector_field(t, x, alp), a))(alp)
        return vjp(lambda alp: self.vector_field(t, x, alp), alp)[1](pp)[0]

    @jit(static_argnums=(0,))
    def partial_x_vector_field_adj(
            self, t: Numeric, x: Array, alp: Array, pp: Array) -> Array:
        """Pull back field cotangent ``pp`` with respect to the state."""
        # return grad(lambda x: self.man.inner_ambient(
        #    self.vector_field(t, x, alp), pp))(x)
        return vjp(lambda x: self.vector_field(t, x, alp), x)[1](pp)[0]

    def initialize_mu(self) -> Array:
        """Return a zero multiplier with the shape of the constraint."""
        return self.man.zeros_coshape()

    def _advance(self, t0: Numeric, t1: Numeric, y0: Array, y: Array, mu: Array,
                 alp, n_inner: int | Array) -> tuple[Array, Array, Array]:
        """Run the quasi-Newton iteration for a candidate endpoint."""
        h = t1 - t0

        def body_fn(_, carry):
            y, mu = carry
            dy, dmu = self._forward_update(t0, h, y0, y, mu, alp)
            return y + dy, mu + dmu

        y, mu = lax.fori_loop(0, n_inner, body_fn, (y, mu))
        return y, mu, jnp.maximum(0, jnp.asarray(n_inner, dtype=jnp.int32))

    def _forward_residuals(self, t: Numeric, h: Numeric, y0: Array, y: Array,
                           mu: Array, alp) -> tuple[Array, Array]:
        residual = y - self.man.n_func(y, mu) - y0 - h * self.ambient_integrator.K(t, h, y0, y, alp)
        return residual, self.man.constraint(y)

    def _forward_update(self, t: Numeric, h: Numeric, y0: Array, y: Array,
                        mu: Array, alp) -> tuple[Array, Array]:
        diff, constraint = self._forward_residuals(t, h, y0, y, mu, alp)
        dmu = self.man.d_constraint(y, diff) - constraint
        return -diff + self.man.n_func(y, dmu), dmu

    @staticmethod
    def _initial_forward_status(t0: Numeric, y0: Array,
                                tolerances: ForwardTolerances | None) -> ForwardStatus:
        dtype = y0.real.dtype
        if tolerances is None:
            default = max(1e-10, 32 * float(jnp.finfo(dtype).eps))
            tolerances = ForwardTolerances(default, default)
        step_tol, constraint_tol = (jnp.asarray(tol, dtype=dtype) for tol in tolerances)
        zero = jnp.zeros((), dtype=dtype)
        time = jnp.asarray(t0)
        return ForwardStatus(jnp.int32(0), time, time, zero, zero, step_tol, constraint_tol,
                             jnp.int32(0), jnp.bool_(True))

    def _check_forward_step(self, i: Array, t0: Numeric, t1: Numeric, y0: Array,
                            y: Array, mu: Array, alp, iterations: Array,
                            status: ForwardStatus) -> ForwardStatus:
        step, constraint = self._forward_residuals(t0, t1 - t0, y0, y, mu, alp)
        step_norm = jnp.max(jnp.abs(step), initial=0).astype(status.step_tol.dtype)
        constraint_norm = jnp.max(jnp.abs(constraint), initial=0).astype(status.constraint_tol.dtype)
        finite = (jnp.isfinite(y).all() & jnp.isfinite(mu).all()
                  & jnp.isfinite(step_norm) & jnp.isfinite(constraint_norm))
        accepted = finite & (step_norm <= status.step_tol) & (constraint_norm <= status.constraint_tol)
        return ForwardStatus(jnp.where(accepted, jnp.int32(0), i), jnp.asarray(t0), jnp.asarray(t1),
                             step_norm, constraint_norm, status.step_tol, status.constraint_tol,
                             iterations, finite)

    def _grid_step(self, i: Array, t0: Numeric, t1: Numeric, carry: _ForwardCarry,
                   alp, n_inner: int | Array, path_payoff, weight: Array | None) -> _ForwardCarry:
        y0, y, mu, path_sum, status = carry

        def advance():
            next_y, next_mu, iterations = self._advance(t0, t1, y0, y, mu, alp, n_inner)
            checked = self._check_forward_step(i, t0, t1, y0, next_y, next_mu, alp, iterations, status)
            next_path = path_sum
            if path_payoff is not None:
                next_path = lax.cond(checked.ok,
                                     lambda: path_sum + weight * path_payoff(t1, next_y, alp),
                                     lambda: path_sum)
            accepted_y = jnp.where(checked.ok, next_y, y0)
            return accepted_y, accepted_y, jnp.where(checked.ok, next_mu, mu), next_path, checked

        return lax.cond(status.ok, advance, lambda: carry)

    def _solve_step_adjoint(self, t0: Numeric, t1: Numeric, y0: Array, y: Array,
                            mu: Array, alp, rhs: Array, n_inner: int | Array,
                            adjoint_rtol: Numeric) -> tuple[Array, TransposeStatus]:
        (covector, _), status = self._solve_F_ymu_adj(
            t0, t1 - t0, y0, y, mu, alp, rhs, jnp.zeros_like(mu), n_inner, adjoint_rtol)
        return covector, status

    def _project_adjoint(self, y: Array, covector: Array) -> Array:
        return self.man.aff_proj_T(y, covector)

    def forward_step(self, t0: Numeric, t1: Numeric, y0: Array,
                     y: Array, mu: Array, alp: Array, n_iters: int, *,
                     forward_tolerances: ForwardTolerances | None = None) -> tuple[Array, Array]:
        """Return the accepted endpoint and multiplier, or raise in Python.

        ``y0`` is the starting state. ``y`` and ``mu`` are initial guesses
        for the endpoint and multiplier. ``n_iters`` bounds the solve.
        Under JIT, failed floating-point results are NaN. Use
        ``forward_step_with_status`` for diagnostics under JIT.
        """
        return _checked_result(*self.forward_step_with_status(
            t0, t1, y0, y, mu, alp, n_iters, forward_tolerances=forward_tolerances))

    @jit(static_argnums=(0,))
    def forward_step_with_status(self, t0: Numeric, t1: Numeric, y0: Array, y: Array,
                                 mu: Array, alp, n_iters: int | Array, *,
                                 forward_tolerances: ForwardTolerances | None = None,
                                 ) -> tuple[tuple[Array, Array], ForwardStatus]:
        """Return the step result and a convergence status usable under JIT."""
        y, mu, iterations = self._advance(t0, t1, y0, y, mu, alp, n_iters)
        initial = self._initial_forward_status(t0, y0, forward_tolerances)
        status = self._check_forward_step(jnp.int32(1), t0, t1, y0, y, mu, alp, iterations, initial)
        return (jnp.where(status.ok, y, _invalid_result(y)),
                jnp.where(status.ok, mu, _invalid_result(mu))), status

    @jit(static_argnums=(0,))
    def backward_step(
            self, t1: Numeric, t0: Numeric, y0: Array, y: Array,
            mu: Array, alp: Array, n_iters: int) -> tuple[Array, Array]:
        """Iterate the inverse step equations for a known endpoint ``y``.

        Start at the guesses ``y0`` and ``mu`` and return the recovered
        state at ``t0`` and the updated multiplier after ``n_iters`` iterations.
        The checkpointed adjoint uses forward replay from saved nodes.
        """
        man = self.man
        abi = self.ambient_integrator

        def body_fn(_: Any, carry: tuple[Array, Array]) -> tuple[Array, Array]:
            y0, mu = carry
            diff = y0 + (t1-t0) * abi.K(t0, t1-t0, y0, y, alp) \
                - y + man.n_func(y, mu)
            diff1 = man.constraint(y0)
            dmu = -man.d_constraint(y0, diff) + diff1
            dy0 = -diff - man.n_func(y0, dmu)
            return y0 + dy0, mu + dmu

        y0, mu = lax.fori_loop(0, n_iters, body_fn, (y0, mu))
        return y0, mu

    def forward_segment[Params](
            self, ts: Array, y0: Array, y: Array, mu: Array, alp: Params,
            n_inner: int | Array, initially_saved: tuple[int, ...] = (), *,
            path_payoff: Payoff[Params] | None = None, weights: Array | None = None,
            path_sum: Numeric | None = None,
            forward_tolerances: ForwardTolerances | None = None,
    ) -> dict[int, tuple[Array, Array]] | tuple[dict[int, tuple[Array, Array]], Numeric | None]:
        """Integrate a segment and return selected state–multiplier pairs.

        The result maps grid indices to pairs. It includes the two endpoints
        and the indices in ``initially_saved``. With ``path_payoff``, also
        return the accumulator obtained by adding each right node value
        times its supplied ``weights`` entry to the initial ``path_sum``.
        """
        # Always save the initial and final states
        indices = sorted((set(initially_saved) | {len(ts) - 1}) - {0})
        (states, multipliers), path_sum, status = self._forward_checkpoints(
            ts, y0, y, mu, alp, n_inner, jnp.asarray(indices, dtype=jnp.int32),
            path_payoff=path_payoff, weights=weights, path_sum=path_sum,
            forward_tolerances=forward_tolerances)
        saved = {index: (states[i], multipliers[i]) for i, index in enumerate((0, *indices))}
        result = saved if path_payoff is None else (saved, path_sum)
        return _checked_result(_after_forward(status, lambda: result), status)

    @jit(static_argnames=("self", "path_payoff"))
    def _forward_checkpoints[Params](
            self, ts: Array, y0: Array, y: Array, mu: Array, alp: Params,
            n_inner: int | Array, ends: Array, *,
            path_payoff: Payoff[Params] | None = None, weights: Array | None = None,
            path_sum: Numeric | None = None,
            forward_tolerances: ForwardTolerances | None = None,
    ) -> tuple[Trajectory, Numeric | None, ForwardStatus]:
        """Save the initial state and each interval endpoint in stacked arrays."""
        status = self._initial_forward_status(ts[0], y0, forward_tolerances)
        if ends.shape[0] == 0:
            return (y0[None], mu[None]), path_sum, status

        def body(i: Array, state: _ForwardCarry) -> _ForwardCarry:
            weight = None if path_payoff is None else weights[i + 1]
            return self._grid_step(i + 1, ts[i], ts[i + 1], state, alp, n_inner, path_payoff, weight)

        def segment(
                carry: tuple[Array, _ForwardCarry], end: Array,
        ) -> tuple[tuple[Array, _ForwardCarry], tuple[Array, Array]]:
            start, state = carry
            state = lax.fori_loop(start, end, body, state)
            return (end, state), (state[1], state[2])

        (_, final), (states, multipliers) = lax.scan(
            segment, (jnp.zeros((), dtype=ends.dtype), (y0, y, mu, path_sum, status)), ends)
        return (jnp.concatenate((y0[None], states)),
                jnp.concatenate((mu[None], multipliers))), final[3], final[4]
    
    def _gradient_state(self, gradient):
        """Expose the numerical leaves used to accumulate parameter gradients."""
        return gradient

    def _gradient_from_state(self, alp, state):
        """Return the accumulated leaves in the caller's parameter representation."""
        return state

    def _adjoint_result_state(self, y_final: Array, initial_adjoint: Array) -> Array:
        return y_final

    @staticmethod
    def _path_weights(ts: Array, quadrature: str, has_path_payoff: bool) -> tuple[Array, bool]:
        """Return the node weights and whether to evaluate the initial payoff."""
        if not has_path_payoff or len(ts) <= 1:
            return jnp.zeros_like(ts), False

        method = quadrature.lower().replace("-", "").replace("_", "")
        if method in ("right", "riemann"):
            return jnp.zeros_like(ts).at[1:].set(jnp.diff(ts)), False

        return integration_weights(len(ts) - 1, ts[0], ts[-1], method), True

    @staticmethod
    def _initial_path_integral[Params](
            path_payoff: Payoff[Params], t0: Numeric, x0: Array, alp: Params,
            weights: Array, include_initial: bool,
    ) -> Array:
        if include_initial:
            value = jnp.asarray(path_payoff(t0, x0, alp))
        else:
            value = eval_shape(path_payoff, t0, x0, alp)
        initial = jnp.zeros(value.shape, dtype=jnp.result_type(x0, weights, value.dtype))
        return initial + weights[0] * value if include_initial else initial

    def _weighted_path_payoff[Params](
            self, path_payoff: PathPayoff[Params], t: Numeric, x: Array, alp: Params,
            weight: Array, path_cotangent: Array | None,
    ) -> tuple[Numeric, Array, object]:
        if path_cotangent is None:
            value, dx, dalp = path_payoff(t, x, alp)
            return value * weight, dx * weight, tree.map(
                lambda grad: weight * grad, self._gradient_state(dalp))
        # The unreduced integral is already available from the forward pass.
        value, pullback = vjp(lambda x, alp: jnp.asarray(path_payoff(t, x, alp)), x, alp)
        cotangent = path_cotangent.astype(jnp.result_type(weight, value))
        dx, dalp = pullback((weight * cotangent).astype(value.dtype))
        return 0.0, dx, self._gradient_state(dalp)

    def _adjoint_step[Params, GradientState](
            self, carry: _AdjointCarry[GradientState], y0: Array, y1: Array, mu1: Array,
            i: Array, t0: Array, t1: Array, weight: Array, alp: Params, n_inner: int | Array,
            fg_path_pay_off: PathPayoff[Params] | None, path_cotangent: Array | None = None,
            *, adjoint_rtol: Numeric,
    ) -> _AdjointCarry[GradientState]:
        a_i, path_sum, g_path_sum_a, g_phi_a, previous_status = carry
        h = t1 - t0
        abi = self.ambient_integrator
        if fg_path_pay_off is not None:
            f_path, eg_path_x, eg_path_a = self._weighted_path_payoff(
                fg_path_pay_off, t1, y1, alp, weight, path_cotangent)
            path_sum = path_sum + f_path
            g_path_sum_a = tree.map(lambda total, grad: total + grad, g_path_sum_a, eg_path_a)
            a_i = a_i + eg_path_x

        a_hat, status = self._solve_step_adjoint(t0, t1, y0, y1, mu1, alp, a_i, n_inner, adjoint_rtol)
        status = status._replace(
            step=jnp.where(status.ok, jnp.int32(0), i), t0=t0, t1=t1,
            relative_residual=status.relative_residual.astype(previous_status.relative_residual.dtype),
            rtol=previous_status.rtol)
        a_i = self._project_adjoint(y0, a_hat + h * abi.Kx0_adj(t0, h, y0, y1, alp, a_hat))
        step_gradient = abi.Kalp_adj(t0, h, y0, y1, alp, a_hat)
        g_phi_a = tree.map(lambda total, grad: total + h * grad,
                           g_phi_a, self._gradient_state(step_gradient))
        return a_i, path_sum, g_path_sum_a, g_phi_a, status

    @staticmethod
    def _reverse_steps[GradientState](
            n: int | Array,
            step: Callable[[Array, _AdjointCarry[GradientState]], _AdjointCarry[GradientState]],
            carry: _AdjointCarry[GradientState], *, start: int = 0,
    ) -> _AdjointCarry[GradientState]:
        def cond(loop_state):
            i, carry = loop_state
            return (i < n) & carry[-1].ok

        def body(loop_state):
            i, carry = loop_state
            return i + 1, step(i, carry)

        return lax.while_loop(cond, body, (jnp.int32(start), carry))[1]

    @jit(static_argnames=("self", "fg_path_pay_off"))
    def _adjoint_trajectory[Params, GradientState](
            self, carry: _AdjointCarry[GradientState], y0: Array, trajectory: Trajectory,
            ts: Array, weights: Array, alp: Params, n_inner: int | Array,
            fg_path_pay_off: PathPayoff[Params] | None, path_cotangent: Array | None = None,
            *, adjoint_rtol: Numeric,
    ) -> _AdjointCarry[GradientState]:
        states, multipliers = trajectory
        n_steps = states.shape[0]
        if n_steps == 0:
            return carry

        def step(i: Array, carry: _AdjointCarry[GradientState]) -> _AdjointCarry[GradientState]:
            j = n_steps - 1 - i
            previous = lax.cond(j == 0, lambda: y0, lambda: states[j - 1])
            return self._adjoint_step(carry, previous, states[j], multipliers[j],
                                      j + 1, ts[j], ts[j + 1], weights[j + 1], alp, n_inner,
                                      fg_path_pay_off, path_cotangent, adjoint_rtol=adjoint_rtol)

        # Weighted contributions can promote the accumulator dtypes on the first step.
        carry = step(jnp.int32(0), carry)
        if n_steps == 1:
            return carry
        return self._reverse_steps(n_steps, step, carry, start=1)

    @jit(static_argnames=("self", "max_interval", "fg_path_pay_off"))
    def _adjoint_checkpoints[Params, GradientState](
            self, carry: _AdjointCarry[GradientState], checkpoints: Trajectory,
            indices: Array, max_interval: int, ts: Array, weights: Array, alp: Params,
            n_inner: int | Array, fg_path_pay_off: PathPayoff[Params] | None,
            path_cotangent: Array | None, *, adjoint_rtol: Numeric,
    ) -> _AdjointCarry[GradientState]:
        """Replay one checkpoint interval at a time into a reusable work buffer."""
        states, multipliers = checkpoints
        n_intervals = indices.shape[0] - 1
        if n_intervals == 0:
            return carry

        # The checkpoint grid ends in a single step. Taking it before the loop
        # lets the accumulator dtypes promote once for mixed-precision inputs.
        carry = self._adjoint_step(carry, states[-2], states[-1], multipliers[-1],
                                  indices[-1], ts[-2], ts[-1], weights[-1], alp, n_inner,
                                  fg_path_pay_off, path_cotangent, adjoint_rtol=adjoint_rtol)
        if n_intervals == 1:
            return carry

        buffer_size = max_interval + 1
        state_buffer = jnp.empty((buffer_size, *states.shape[1:]), dtype=states.dtype)
        multiplier_buffer = jnp.empty((buffer_size, *multipliers.shape[1:]), dtype=multipliers.dtype)

        def segment(
                i: Array, loop_state: tuple[_AdjointCarry[GradientState], Array, Array],
        ) -> tuple[_AdjointCarry[GradientState], Array, Array]:
            carry, state_buffer, multiplier_buffer = loop_state
            interval = n_intervals - 1 - i
            start = indices[interval]
            length = indices[interval + 1] - start
            state_buffer = state_buffer.at[0].set(states[interval]).at[length].set(states[interval + 1])
            multiplier_buffer = multiplier_buffer.at[0].set(multipliers[interval])
            multiplier_buffer = multiplier_buffer.at[length].set(multipliers[interval + 1])

            def replay(j: Array, buffers: tuple[Array, Array]) -> tuple[Array, Array]:
                ys, mus = buffers
                previous = ys[j - 1]
                k = start + j
                # The original pass already accepted this step. Replay the same iteration.
                y, mu, _ = self._advance(ts[k - 1], ts[k], previous, previous, mus[j - 1], alp, n_inner)
                return ys.at[j].set(y), mus.at[j].set(mu)

            ys, mus = lax.fori_loop(1, length, replay, (state_buffer, multiplier_buffer))

            def backward(j: Array, carry: _AdjointCarry[GradientState]) -> _AdjointCarry[GradientState]:
                step = length - 1 - j
                k = start + step
                return self._adjoint_step(carry, ys[step], ys[step + 1], mus[step + 1],
                                          k + 1, ts[k], ts[k + 1], weights[k + 1], alp, n_inner,
                                          fg_path_pay_off, path_cotangent, adjoint_rtol=adjoint_rtol)

            return self._reverse_steps(length, backward, carry), ys, mus

        def cond(loop_state):
            i, (carry, _, _) = loop_state
            return (i < n_intervals) & carry[-1].ok

        def body(loop_state):
            i, buffers = loop_state
            return i + 1, segment(i, buffers)

        _, (carry, _, _) = lax.while_loop(
            cond, body, (jnp.int32(1), (carry, state_buffer, multiplier_buffer)))
        return carry

    def adjoint_gradient[Params](
            self, alp: Params,
            fg_path_pay_off: PathPayoff[Params] | None,
            fg_final_pay_off: PayoffWithGradient[Params],
            ts: Array, n_inner: int | Array, quadrature: str = "right", *,
            store_trajectory: bool = False, path_reduce: PathReducer | None = None,
            forward_tolerances: ForwardTolerances | None = None,
            adjoint_rtol: Numeric | None = None,
    ) -> AdjointResult[Params]:
        """Differentiate the scalar objective computed by :meth:`integrate`.

        With ``path_reduce``, the path callback returns just the scalar or
        vector integrand. The solver integrates each component using the
        chosen quadrature, then applies the reducer to the integral to get
        a scalar path contribution. The adjoint applies the reducer's
        pullback in a single reverse sweep.

        With ``store_trajectory=True``, save the full forward trajectory.
        The default uses checkpoints and a reusable buffer for one interval.
        Both modes run the adjoint sweep in compiled loops.

        The unreduced integral is at index ``3`` and the total scalar
        objective is at index ``4``. The total gradient is the last entry.

        ``adjoint_rtol`` sets the transpose solve's relative tolerance.
        The default is the current ``F_ymu_tol`` with a floor of four machine
        epsilons for the state dtype. Under an outer JIT, pass the tolerance
        as a numeric argument if it needs to vary across calls.

        Raises ``StepConvergenceError`` for a failed forward step or
        ``TransposeConvergenceError`` for a failed transpose solve in Python.
        Under JIT, either failure produces NaNs in floating-point outputs.
        Use ``adjoint_gradient_with_status`` to retrieve diagnostics.
        """
        return _checked_result(*self.adjoint_gradient_with_status(
            alp, fg_path_pay_off, fg_final_pay_off, ts, n_inner, quadrature,
            store_trajectory=store_trajectory, path_reduce=path_reduce,
            forward_tolerances=forward_tolerances, adjoint_rtol=adjoint_rtol))

    def adjoint_gradient_with_status[Params](
            self, alp: Params, fg_path_pay_off: PathPayoff[Params] | None,
            fg_final_pay_off: PayoffWithGradient[Params], ts: Array, n_inner: int | Array,
            quadrature: str = "right", *, store_trajectory: bool = False,
            path_reduce: PathReducer | None = None,
            forward_tolerances: ForwardTolerances | None = None,
            adjoint_rtol: Numeric | None = None,
    ) -> tuple[AdjointResult[Params], AdjointStatus]:
        """Return the adjoint result and diagnostics for the forward and reverse sweeps."""
        return self._adjoint_gradient_with_status(
            alp, fg_path_pay_off, fg_final_pay_off, ts, n_inner, quadrature,
            store_trajectory=store_trajectory, path_reduce=path_reduce,
            forward_tolerances=forward_tolerances, adjoint_rtol=adjoint_rtol,
            default_rtol=self.F_ymu_tol)

    @jit(static_argnames=("self", "fg_path_pay_off", "fg_final_pay_off",
                          "quadrature", "store_trajectory", "path_reduce"))
    def _adjoint_gradient_with_status[Params](
            self, alp: Params, fg_path_pay_off: PathPayoff[Params] | None,
            fg_final_pay_off: PayoffWithGradient[Params], ts: Array, n_inner: int | Array,
            quadrature: str, *, store_trajectory: bool, path_reduce: PathReducer | None,
            forward_tolerances: ForwardTolerances | None, adjoint_rtol: Numeric | None,
            default_rtol: Numeric,
    ) -> tuple[AdjointResult[Params], AdjointStatus]:
        if path_reduce is not None and fg_path_pay_off is None:
            raise ValueError("path_reduce requires a path payoff")
        y0 = self.x_0(alp)
        if adjoint_rtol is None:
            adjoint_rtol = _default_transpose_rtol(default_rtol, y0)
        weights, include_initial = self._path_weights(
            ts, quadrature, fg_path_pay_off is not None)
        if store_trajectory:
            y_final, path_integral, trajectory, status = self._forward_grid(
                y0, alp, fg_path_pay_off, ts, n_inner, weights, include_initial,
                store_trajectory=True, path_reduce=path_reduce, forward_tolerances=forward_tolerances)
        else:
            cpts = checkpoint_grid(ts.shape[0] - 1, 1)
            indices = jnp.asarray(cpts, dtype=jnp.int32)
            checkpoint_path = fg_path_pay_off if path_reduce is not None else None
            initial_path = None
            if checkpoint_path is not None:
                initial_path = self._initial_path_integral(checkpoint_path, ts[0], y0, alp, weights, include_initial)
            checkpoints, path_integral, status = self._forward_checkpoints(
                ts, y0, y0, self.initialize_mu(), alp, n_inner, indices[1:],
                path_payoff=checkpoint_path, weights=weights, path_sum=initial_path,
                forward_tolerances=forward_tolerances)
            y_final = checkpoints[0][-1]

        initial_transpose = _initial_transpose_status(ts, y0, n_inner, adjoint_rtol)

        def reverse():
            path_cotangent = None
            if path_reduce is not None:
                reduced_path, path_cotangent = value_and_grad(path_reduce)(path_integral)
            f_final, a_i, egf_alp0 = fg_final_pay_off(ts[-1], y_final, alp)
            path_sum = jnp.zeros((), dtype=jnp.result_type(y0, ts, weights))
            zero_gradient = tree.map(jnp.zeros_like, self._gradient_state(alp))
            g_path_sum_a = zero_gradient

            if fg_path_pay_off is not None and include_initial:
                f_path, eg_path_x0, g_path_sum_a = self._weighted_path_payoff(
                    fg_path_pay_off, ts[0], y0, alp, weights[0], path_cotangent)
                path_sum = path_sum + f_path

            carry = (a_i, path_sum, g_path_sum_a, zero_gradient, initial_transpose)
            if store_trajectory:
                carry = self._adjoint_trajectory(
                    carry, y0, trajectory, ts, weights, alp, n_inner,
                    fg_path_pay_off, path_cotangent, adjoint_rtol=adjoint_rtol)
            else:
                max_interval = max((b - a for a, b in zip(cpts, cpts[1:])), default=0)
                carry = self._adjoint_checkpoints(
                    carry, checkpoints, indices, max_interval, ts, weights, alp, n_inner,
                    fg_path_pay_off, path_cotangent, adjoint_rtol=adjoint_rtol)
            a_i, path_sum, g_path_sum_a, g_phi_a, transpose = carry
            if store_trajectory or path_reduce is not None:
                path_sum = path_integral
            if path_reduce is None:
                reduced_path = path_sum

            if fg_path_pay_off is not None and include_initial:
                a_i = a_i + eg_path_x0
            initial_gradient = self.da_x_0_T(alp, a_i)
            total = tree.map(lambda final, path, field, initial: final + path + field + initial,
                             self._gradient_state(egf_alp0), g_path_sum_a, g_phi_a,
                             self._gradient_state(initial_gradient))
            result = (y0, self._adjoint_result_state(y_final, a_i), f_final, path_sum,
                      f_final + reduced_path, egf_alp0, self._gradient_from_state(alp, g_path_sum_a),
                      self._gradient_from_state(alp, g_phi_a), initial_gradient,
                      self._gradient_from_state(alp, total))
            return result, transpose

        return _after_adjoint(status, initial_transpose, reverse)

    def integrate_(self, alp: Array,
                   fg_path_pay_off: Callable[[Numeric, Array, Array],
                                            tuple[Numeric, Array, Array]] | None,
                   fg_final_pay_off: Callable[[Numeric, Array, Array],
                                             tuple[Numeric, Array, Array]],
                   ts: Array, n_inner: int) ->\
            IntegrationResult:
        """Integrate with the legacy unrolled loop and right-endpoint quadrature.

        The result has the same layout as :meth:`integrate` without a
        returned trajectory.
        """
        return _checked_result(*self._integrate_legacy_with_status(
            alp, fg_path_pay_off, fg_final_pay_off, ts, n_inner))

    @jit(static_argnames=("self", "fg_path_pay_off", "fg_final_pay_off"))
    def _integrate_legacy_with_status(self, alp, fg_path_pay_off, fg_final_pay_off, ts, n_inner):
        """Keep the unrolled right-rule implementation as a reference."""
        y0 = self.x_0(alp)
        status = self._initial_forward_status(ts[0], y0, None)
        path_sum = jnp.zeros((), dtype=jnp.result_type(y0, ts))
        carry = (y0, y0, self.initialize_mu(), path_sum, status)
        path_payoff = None
        if fg_path_pay_off is not None:
            def path_payoff(t, y, params):
                return fg_path_pay_off(t, y, params)[0]

        for i, t1 in enumerate(ts[1:], start=1):
            t0 = ts[i - 1]
            carry = self._grid_step(jnp.int32(i), t0, t1, carry, alp, n_inner, path_payoff, t1 - t0)
        _, y, _, path_sum, status = carry

        def finish():
            f_final, _, _ = fg_final_pay_off(ts[-1], y, alp)
            return y, f_final, path_sum, f_final + path_sum

        return _after_forward(status, finish), status

    def integrate[Params](
            self, alp: Params, fg_path_pay_off: PathPayoff[Params] | None,
            fg_final_pay_off: PayoffWithGradient[Params], ts: Array, n_inner: int | Array,
            quadrature: str = "right", *, store_trajectory: bool = False,
            path_reduce: PathReducer | None = None,
            forward_tolerances: ForwardTolerances | None = None,
    ) -> IntegrationResult | tuple[IntegrationResult, Trajectory]:
        """Integrate the ODE and evaluate its scalar objective.

        With ``path_reduce``, the path callback returns just the scalar or
        vector integrand. Each component is integrated using the node weights.
        The reducer maps the resulting integral to a scalar contribution,
        which is added to the terminal payoff to form the objective.

        The right rule uses the actual interval widths. The other rules
        assume a uniform time grid.

        With ``store_trajectory=True``, return the usual result and a pair of
        arrays containing the states and multipliers at the ends of the steps.

        The third return value is the unreduced path integral. The fourth is
        the scalar objective.

        Both residual infinity norms must satisfy their absolute tolerances.
        By default each is max(1e-10, 32 * machine epsilon of the state dtype).
        Raises ``StepConvergenceError`` on failure in Python. Under JIT, a failed
        grid returns NaNs in floating-point outputs. Use ``integrate_with_status``
        to retrieve diagnostics.
        """
        return _checked_result(*self.integrate_with_status(
            alp, fg_path_pay_off, fg_final_pay_off, ts, n_inner, quadrature,
            store_trajectory=store_trajectory, path_reduce=path_reduce,
            forward_tolerances=forward_tolerances))

    @jit(static_argnames=("self", "fg_path_pay_off", "fg_final_pay_off",
                          "quadrature", "store_trajectory", "path_reduce"))
    def integrate_with_status[Params](
            self, alp: Params, fg_path_pay_off: PathPayoff[Params] | None,
            fg_final_pay_off: PayoffWithGradient[Params], ts: Array, n_inner: int | Array,
            quadrature: str = "right", *, store_trajectory: bool = False,
            path_reduce: PathReducer | None = None,
            forward_tolerances: ForwardTolerances | None = None,
    ) -> tuple[IntegrationResult | tuple[IntegrationResult, Trajectory], ForwardStatus]:
        """Return the integration result and status. On failure the result is invalid."""
        weights, include_initial = self._path_weights(
            ts, quadrature, fg_path_pay_off is not None)
        y, path_sum, trajectory, status = self._forward_grid(
            self.x_0(alp), alp, fg_path_pay_off, ts, n_inner, weights, include_initial,
            store_trajectory=store_trajectory, path_reduce=path_reduce,
            forward_tolerances=forward_tolerances)

        def finish():
            f_final, _, _ = fg_final_pay_off(ts[-1], y, alp)
            reduced_path = path_sum if path_reduce is None else jnp.asarray(path_reduce(path_sum))
            if path_reduce is not None and reduced_path.ndim != 0:
                raise ValueError("path_reduce must return a scalar")
            result = (y, f_final, path_sum, f_final + reduced_path)
            return (result, trajectory) if store_trajectory else result

        return _after_forward(status, finish), status

    def _forward_grid[Params](
            self, y: Array, alp: Params, fg_path_pay_off: PathPayoff[Params] | None,
            ts: Array, n_inner: int | Array, weights: Array, include_initial: bool, *,
            store_trajectory: bool, path_reduce: PathReducer | None,
            forward_tolerances: ForwardTolerances | None,
    ) -> tuple[Array, Array, Trajectory | None, ForwardStatus]:
        mu = self.initialize_mu()
        status = self._initial_forward_status(ts[0], y, forward_tolerances)
        path_sum = jnp.zeros((), dtype=jnp.result_type(y, ts, weights))

        path_payoff = fg_path_pay_off
        if path_reduce is not None:
            if fg_path_pay_off is None:
                raise ValueError("path_reduce requires a path payoff")
            path_sum = self._initial_path_integral(
                fg_path_pay_off, ts[0], y, alp, weights, include_initial)
        elif fg_path_pay_off is not None:
            def path_payoff(t, x, alp):
                return fg_path_pay_off(t, x, alp)[0]

            if include_initial:
                path_sum = path_sum + path_payoff(ts[0], y, alp) * weights[0]

        def step(carry: _ForwardCarry, inputs):
            i, ti, ti1, weight = inputs
            carry = self._grid_step(i, ti, ti1, carry, alp, n_inner, path_payoff, weight)
            return carry, (carry[1], carry[2]) if store_trajectory else None

        steps = jnp.arange(1, ts.shape[0], dtype=jnp.int32)
        (_, y, _, path_sum, status), trajectory = lax.scan(
            step, (y, y, mu, path_sum, status), (steps, ts[:-1], ts[1:], weights[1:]))
        return y, path_sum, trajectory, status

    def solve_kpp_inv_F_ymu_adj(
            self, t: Numeric, h: Numeric, y0: Array, y: Array, mu: Array, alp,
            ry: Array, rmu: Array, n_inner: int | Array, *,
            adjoint_rtol: Numeric | None = None,
    ) -> tuple[Array, Array]:
        """Solve the preconditioned transpose system with a relative tolerance."""
        if adjoint_rtol is None:
            adjoint_rtol = _default_transpose_rtol(self.F_ymu_tol, ry)
        result, status = self._solve_kpp_inv_F_ymu_adj(
            t, h, y0, y, mu, alp, ry, rmu, n_inner, adjoint_rtol)
        return _checked_result(_mask_failed_transpose(result, status), status)

    @jit(static_argnums=(0,))
    def _solve_kpp_inv_F_ymu_adj(
            self, t: Numeric, h: Numeric, y0: Array, y: Array, mu: Array, alp,
            ry: Array, rmu: Array, n_inner: int | Array, adjoint_rtol: Numeric,
    ) -> tuple[tuple[Array, Array], TransposeStatus]:
        mnf = self.man
        abi = self.ambient_integrator
        rhs_scale = jnp.maximum(jnp.max(jnp.abs(ry), initial=0),
                                jnp.max(jnp.abs(rmu), initial=0))

        def update(ay):
            projected = ay - mnf.d_constraint_adj(y, rmu + mnf.n_func_adj(y, ay))
            return ry + mnf.x_n_func(y, projected, mu) + h * abi.Kx1_adj(t, h, y0, y, alp, projected)

        def cond(carry):
            _, i, residual = carry
            return (i < n_inner) & ((i == 0) | jnp.isfinite(residual)) & (residual >= adjoint_rtol)

        def body(carry):
            ay, i, _ = carry
            next_ay = update(ay)
            return next_ay, i + 1, _relative_transpose_residual(next_ay, ay, rhs_scale)

        initial_residual = jnp.asarray(jnp.inf, dtype=rhs_scale.dtype)
        ay, iterations, _ = lax.while_loop(cond, body, (ry, jnp.int32(0), initial_residual))
        # The stopping test measures the previous iterate. Verify the returned one.
        residual = _relative_transpose_residual(update(ay), ay, rhs_scale)
        result = ay, rmu
        return result, _transpose_status(t, t + h, residual, adjoint_rtol, iterations, n_inner, result)

    @jit(static_argnums=(0,))
    def old_solve_kpp_inv_F_ymu_adj(
            self, t: Numeric, h: Numeric,
            y0: Array, y: Array, mu: Array,
            alp: Array, ry: Array, rmu: Array, n_inner: int) \
            -> tuple[Array, Array]:
        """Run the legacy fixed-count preconditioned transpose iteration.

        Return the candidate covectors after ``n_inner`` iterations.
        For a convergence-checked solve use :meth:`solve_kpp_inv_F_ymu_adj`.
        """
        mnf = self.man
        abi = self.ambient_integrator

        ay = ry[...]
        amu = rmu[...]

        def cond_fn(carry: tuple[Any, Any, int]) -> bool:
            _, _, i = carry
            return i < n_inner

        def body_fn(carry: tuple[Array, Array, int]) -> tuple[Array, Array, int]:
            ay, amu, i = carry
            amu = rmu
            ay_CpTNTamu = ay - mnf.d_constraint_adj(
                y, amu + mnf.n_func_adj(y, ay))

            ay = ry + mnf.x_n_func(y, ay_CpTNTamu, mu) \
                + h*abi.Kx1_adj(t, h, y0, y, alp, ay_CpTNTamu)
            return ay, amu, i + 1

        ay, amu, _ = lax.while_loop(cond_fn, body_fn, (ay, amu, 0))

        return ay, amu

    @jit(static_argnums=(0,))
    def F_ymu(self, t: Numeric, h: Numeric,
              y0: Array, y: Array,
              mu: Array, alp: Array,
              dy: Array, dmu: Array) -> tuple[list[Array], list[Array]]:
        """Evaluate the step residuals and their directional derivatives.

        ``t`` is the step's start time and ``h`` its width. The two returned
        lists contain the step and constraint residuals, and their JVPs
        with respect to endpoint ``y`` and multiplier ``mu`` along
        ``(dy, dmu)``.
        """
        mnf = self.man
        abi = self.ambient_integrator

        diff, diff1 = self._forward_residuals(t, h, y0, y, mu, alp)

        d_diff = dy - mnf.d_n_func(y, dy, mu) - mnf.n_func(y, dmu) \
            - h*abi.Kx1(t, h, y0, y, alp, dy)
        d_diff1 = mnf.d_constraint(y, dy)

        return [diff, diff1], [d_diff, d_diff1]

    def solve_F_ymu_adj(
            self, tf: Numeric, h: Numeric,
            y0: Array, y: Array, mu: Array,
            alp: Array, ry: Array, rmu: Array,
            n_inner: int | Array, *, adjoint_rtol: Numeric | None = None,
    ) -> tuple[Array, Array]:
        """Solve the transpose system at a converged forward endpoint.

        ``tf`` is the end time and ``h`` the step width. The right-hand sides
        for the state and multiplier are ``ry`` and ``rmu``. Return the
        two covectors in that order.
        """
        if adjoint_rtol is None:
            adjoint_rtol = _default_transpose_rtol(self.F_ymu_tol, ry)
        result, status = self._solve_F_ymu_adj(tf - h, h, y0, y, mu, alp, ry, rmu, n_inner, adjoint_rtol)
        return _checked_result(_mask_failed_transpose(result, status), status)

    @jit(static_argnums=(0,))
    def _solve_F_ymu_adj(
            self, t: Numeric, h: Numeric, y0: Array, y: Array, mu: Array, alp,
            ry: Array, rmu: Array, n_inner: int | Array, adjoint_rtol: Numeric,
    ) -> tuple[tuple[Array, Array], TransposeStatus]:
        candidate, status = self._solve_kpp_inv_F_ymu_adj(t, h, y0, y, mu, alp, ry, rmu, n_inner, adjoint_rtol)
        result = self.man.kpp_inv_adj(y, mu, *candidate)
        finite = status.finite & jnp.all(jnp.isfinite(result[0])) & jnp.all(jnp.isfinite(result[1]))
        return result, status._replace(step=jnp.where(finite, status.step, jnp.int32(1)), finite=finite)
