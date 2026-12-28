"""Self-convergence of the linkage state, adjoint and parameter gradient.

Run from the repository root with
PYTHONPATH=. python examples/constrained_dynamics/compare_linkage_order.py.

Compare each method on grids with step sizes h and h/2 at their common
time nodes. The gradient comparison uses the full parameter gradient.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
from examples.constrained_dynamics.compare_linkage_adjoint import controls, make_case
from jmode.core.mid_point import ImplicitMidPoint
from jmode.core.parametrized_ode import ForwardTolerances, _initial_transpose_status
from jmode.core.rk4 import RK4
from jmode.models.linkage_landing import CircularLinkageLanding

matplotlib.use("Agg")
import matplotlib.pyplot as plt


NODES = 5
HORIZON = 10.0
STEP_COUNTS = (8, 16, 32, 64, 128, 256)
METHODS = (("Implicit midpoint", ImplicitMidPoint, 2), ("RK4", RK4, 4))
N_INNER = 64
FORWARD_TOLERANCES = ForwardTolerances(2e-12, 2e-12)
ADJOINT_RTOL = 2e-13
OUTPUT = Path(__file__).resolve().parents[2] / "output" / "constrained_dynamics" / "step_size_self_convergence"


def terminal_payoff(target):
    def payoff(t, state, control):
        difference = jnp.vstack((state[:3] - target, state[3:]))
        return jnp.sum(difference**2), 2 * difference, jnp.zeros_like(control)

    return payoff


def max_path_difference(values, other):
    difference = (np.asarray(values) - np.asarray(other)).reshape(len(values), -1)
    return float(np.max(np.linalg.norm(difference, axis=1)))


def successive_differences(coarse, fine):
    return dict(
        state_difference=max_path_difference(coarse["states"], fine["states"][::2]),
        adjoint_difference=max_path_difference(coarse["adjoints"], fine["adjoints"][::2]),
        gradient_difference=float(np.linalg.norm(coarse["gradient"] - fine["gradient"])),
    )


def make_discrete_evaluator(ode, params, payoff):
    control, pullback = jax.vjp(lambda p: controls(p, HORIZON), params)

    @jax.jit
    def trace_adjoint(ts, states, multipliers):
        # Record the same reverse steps as adjoint_gradient; the public
        # gradient calculation below independently checks the accumulator.
        _, terminal_covector, direct_gradient = payoff(ts[-1], states[-1], control)
        zero = jnp.zeros_like(control)
        carry = (terminal_covector, jnp.zeros((), dtype=states.dtype), zero, zero,
                 _initial_transpose_status(ts, states[0], N_INNER, ADJOINT_RTOL))

        def step(carry, data):
            i, t0, t1, x0, x1, mu = data
            carry = ode._adjoint_step(carry, x0, x1, mu, i, t0, t1, jnp.zeros(()),
                                      control, N_INNER, None, adjoint_rtol=ADJOINT_RTOL)
            return carry, (carry[0], carry[-1].relative_residual, carry[-1].ok)

        carry, (before, residuals, ok) = jax.lax.scan(
            step, carry, (jnp.arange(1, len(ts), dtype=jnp.int32), ts[:-1], ts[1:],
                          states[:-1], states[1:], multipliers), reverse=True)
        adjoints = jnp.concatenate((before, ode._project_adjoint(states[-1], terminal_covector)[None]))
        gradient = direct_gradient + carry[2] + carry[3] + ode.da_x_0_T(control, carry[0])
        cotangent_residual = jnp.max(jnp.abs(jax.vmap(ode.man.n_func_adj)(states, adjoints)))
        return adjoints, gradient, jnp.max(residuals), jnp.all(ok), cotangent_residual

    @jax.jit
    def grid_residuals(ts, states, multipliers):
        step, constraint = jax.vmap(lambda t, h, x0, x1, mu:
                                   ode._forward_residuals(t, h, x0, x1, mu, control))(
            ts[:-1], jnp.diff(ts), states[:-1], states[1:], multipliers)
        initial_constraint = ode.man.constraint(states[0])
        return (jnp.max(jnp.abs(step)),
                jnp.maximum(jnp.max(jnp.abs(constraint)), jnp.max(jnp.abs(initial_constraint))))

    def evaluate(steps):
        ts = jnp.linspace(0.0, HORIZON, steps + 1)
        (forward, (states, multipliers)), status = ode.integrate_with_status(
            control, None, payoff, ts, N_INNER, "simpson", store_trajectory=True,
            forward_tolerances=FORWARD_TOLERANCES)
        status.raise_if_failed()
        states = jnp.concatenate((ode.x_0(control)[None], states))
        adjoints, traced_gradient, transpose_residual, ok, cotangent_residual = trace_adjoint(
            ts, states, multipliers)
        if not bool(ok):
            raise RuntimeError("A transpose solve in the recorded adjoint grid failed")
        result, status = ode.adjoint_gradient_with_status(
            control, None, payoff, ts, N_INNER, "simpson", store_trajectory=True,
            forward_tolerances=FORWARD_TOLERANCES, adjoint_rtol=ADJOINT_RTOL)
        status.raise_if_failed()
        np.testing.assert_allclose(traced_gradient, result[-1], rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(forward[-1], result[4], rtol=1e-13, atol=1e-13)
        gradient, = pullback(result[-1])
        step_residual, constraint_residual = grid_residuals(ts, states, multipliers)
        return dict(states=np.asarray(states), adjoints=np.asarray(adjoints), gradient=np.asarray(gradient),
                    cost=float(forward[-1]), max_step_residual=float(step_residual),
                    max_constraint_residual=float(constraint_residual),
                    max_transpose_residual=float(transpose_residual),
                    max_cotangent_residual=float(cotangent_residual),
                    recorded_adjoint_gradient_error=float(jnp.linalg.norm(traced_gradient - result[-1])))

    return evaluate


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_figure(output, rows):
    plt.rcParams.update({"font.family": "serif", "font.size": 10, "mathtext.fontset": "stix"})
    figure, axes = plt.subplots(1, 2, figsize=(8.1, 3.55), layout="constrained", sharey=True)
    series = (("state_difference", r"State $X$", "o", "#275D8C"),
              ("adjoint_difference", r"Adjoint $A$", "s", "#A64138"),
              ("gradient_difference", r"Parameter gradient", "^", "#267A64"))
    for axis, (name, _, order) in zip(axes, METHODS, strict=True):
        group = [row for row in rows if row["method"] == name]
        h = np.array([row["h"] for row in group])
        for key, label, marker, color in series:
            axis.loglog(h, [row[key] for row in group], marker=marker, color=color,
                        linewidth=1.5, markersize=4, label=label)
        anchor = group[2]["state_difference"] * 0.45
        axis.loglog(h, anchor * (h / h[2])**order, "--", color="#555555",
                    linewidth=1.1, label=rf"$O(h^{order})$")
        axis.set(title=name, xlabel="Time step $h$")
        axis.grid(True, which="major", alpha=0.22)
        axis.legend(loc="lower left" if order == 2 else "upper left", fontsize=8)
    axes[0].set_ylabel("Successive-grid difference")
    figure.savefig(output / "step_size_convergence.pdf", bbox_inches="tight")
    figure.savefig(output / "step_size_convergence.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def write_tex(output, slopes):
    (output / "step_size_convergence_figure.tex").write_text(
        r"""% Supplementary self-convergence experiment. Requires graphicx.
For each integrator we compare its state, adjoint and parameter gradient
on time grids with step sizes $h$ and $h/2$. With $g_h$ denoting the
computed parameter gradient, the differences are
\[
\begin{gathered}
E_X(h)=\max_i\|x_i^h-x_{2i}^{h/2}\|_F,\qquad
E_A(h)=\max_i\|A_i^h-A_{2i}^{h/2}\|_F,\\
E_g(h)=\|g_h-g_{h/2}\|_F.
\end{gathered}
\]
For an order-$r$ error expansion, successive-grid differences are of order $h^r$.
\Cref{fig:linkage-step-size-convergence} plots these differences.
\begin{figure}[tbp]
  \centering
  \includegraphics[width=\linewidth]{step_size_convergence.pdf}
  \caption{Self-convergence for the five-node circular linkage with a fixed
  horizon $T=10$, fixed seeded geometry and controls, and terminal cost
  $\|x(T)-x_{\rm target}\|_F^2+\|v(T)\|_F^2$.
  The plotted differences compare each method at step sizes $h$ and $h/2$.
  State and adjoint differences are measured at the common time nodes.
  The parameter gradient is with respect to the force and velocity-pulse
  parameters. The implicit midpoint and RK4
  calculations use double precision, 64 inner iterations, primal residual
  tolerances of $2\times10^{-12}$ and transpose relative tolerance
  $2\times10^{-13}$. Dashed lines indicate the theoretical orders.}
  \label{fig:linkage-step-size-convergence}
\end{figure}
The observed convergence orders are reported in Section~5.1 of the main text.
""")
    lines = [r"% Requires \usepackage{booktabs}.", r"\begin{table}[tbp]", r"\centering\small",
             r"\caption{Observed convergence orders for the five-node linkage at $T=10$, estimated by log--log least-squares fits of successive-grid differences over the four finest step-size pairs.}",
             r"\label{tab:linkage-self-convergence-orders}", r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
             r"Method & Predicted order & State & Adjoint & Parameter gradient \\", r"\midrule"]
    for name, _, order in METHODS:
        values = [f"{slopes[name][key]:.3f}" for key in ("state", "adjoint", "gradient")]
        lines.append(" & ".join((name, str(order), *values)) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (output / "step_size_order_table.tex").write_text("\n".join(lines) + "\n")


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "step_size_convergence.csv"
    if csv_path.exists():
        raise FileExistsError(f"Choose a new output directory: {csv_path} already exists")
    manifold, static_parameters, target, params, _ = make_case(NODES)
    payoff = terminal_payoff(target)
    rows = []
    for name, integrator, order in METHODS:
        ode = CircularLinkageLanding(manifold, integrator, static_parameters)
        evaluate = make_discrete_evaluator(ode, params, payoff)
        previous = None
        coarse = evaluate(STEP_COUNTS[0])
        for steps, fine_steps in zip(STEP_COUNTS[:-1], STEP_COUNTS[1:], strict=True):
            if fine_steps != 2 * steps:
                raise ValueError("Successive grids must halve the step size")
            fine = evaluate(fine_steps)
            row = dict(method=name, theoretical_order=order, steps=steps, fine_steps=fine_steps,
                       h=HORIZON / steps, **successive_differences(coarse, fine))
            for key in ("state", "adjoint", "gradient"):
                error_key = key + "_difference"
                row[key + "_order"] = None if previous is None else math.log(
                    previous[error_key] / row[error_key]) / math.log(previous["h"] / row["h"])
            row.update(coarse_cost=coarse["cost"], fine_cost=fine["cost"])
            row.update({key: max(coarse[key], fine[key])
                        for key in ("max_step_residual", "max_constraint_residual", "max_transpose_residual",
                                    "max_cotangent_residual", "recorded_adjoint_gradient_error")})
            rows.append(row)
            previous = row
            coarse = fine
            write_csv(csv_path, rows)
            print(f"{name:18s} h={row['h']:.6g} | X {row['state_difference']:.3e} | "
                  f"A {row['adjoint_difference']:.3e} | gradient {row['gradient_difference']:.3e} | "
                  f"constraint {row['max_constraint_residual']:.2e}", flush=True)

    slopes = {}
    for name, _, _ in METHODS:
        group = [row for row in rows if row["method"] == name][-4:]
        slopes[name] = {key: float(np.polyfit(np.log([row["h"] for row in group]),
                                              np.log([row[key + "_difference"] for row in group]), 1)[0])
                        for key in ("state", "adjoint", "gradient")}
    summary = dict(nodes=NODES, seed=1, horizon=HORIZON, step_counts=list(STEP_COUNTS),
                   initial_position=np.asarray(static_parameters[0]).tolist(),
                   initial_velocity=np.asarray(static_parameters[1]).tolist(),
                   mass=np.asarray(manifold.base.mass).tolist(), target=np.asarray(target).tolist(),
                   parameters=np.asarray(params).tolist(), n_inner=N_INNER,
                   forward_tolerances=list(FORWARD_TOLERANCES), adjoint_rtol=ADJOINT_RTOL,
                   comparison="Successive grids with step sizes h and h/2 for each integrator",
                   slopes_last_four_levels=slopes, rows=rows)
    (output / "step_size_convergence_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    write_figure(output, rows)
    write_tex(output, slopes)
    print(f"Observed slopes (last four step sizes): {slopes}", flush=True)
    print(f"Results saved in {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    run(args.output)


if __name__ == "__main__":
    main()
