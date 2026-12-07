"""Compare the linkage adjoint with forward JVPs over a range of horizons.

Run from the repository root with
PYTHONPATH=. python examples/constrained_dynamics/compare_linkage_adjoint.py.
Use --resume with the same output directory to finish an interrupted sweep.
"""

import argparse
import csv
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jmode.core.mid_point import ImplicitMidPoint
from jmode.core.rk4 import RK4
from jmode.manifolds.linkage import TangentCircularLinkage
from jmode.models.linkage_landing import CircularLinkageLanding
from jmode.utils.random import RandomKey


NODE_SEEDS = {4: 1, 5: 1, 20: 6}
HORIZONS = (0.5, 1, 2, 5, 10, 25, 50, 100, 250, 500)
METHODS = {"Implicit midpoint": ImplicitMidPoint, "RK4": RK4}
STEP_SIZE = 0.01
N_INNER = 10
QUADRATURE = "simpson"
FEASIBILITY_TOLERANCE = 1e-8
DERIVATIVE_FLOOR = 1e-12
PROBE_COUNT = 3
VELOCITY_SCALE = 0.05
ACCELERATION_SCALE = 0.001
OUTPUT = Path(__file__).resolve().parents[2] / "output" / "constrained_dynamics" / "adjoint_accuracy"


def make_case(n):
    key = RandomKey(NODE_SEEDS[n])
    base_point = key.randn((3, n))
    mass = jnp.abs(key.randn((n,)))
    manifold = TangentCircularLinkage(base_point, mass)
    x0 = manifold.base.rand_point(key)
    v0 = VELOCITY_SCALE * manifold.base.rand_vec(key, x0)
    target = manifold.base.rand_point(key) + 2.0
    force = ACCELERATION_SCALE * mass * key.randn((3, n))
    pulse = VELOCITY_SCALE * manifold.base.rand_vec(key, x0)
    params = jnp.vstack((force, pulse))
    probes = key.randn((PROBE_COUNT, *params.shape))
    probes /= jnp.linalg.norm(probes, axis=(1, 2), keepdims=True)
    return manifold, (x0, v0, jnp.zeros_like(x0)), target, params, probes


def controls(params, horizon):
    force, pulse = jnp.split(params, 2, axis=0)
    return jnp.vstack((force, -force / horizon, pulse))


def make_evaluator(ode, target):
    def terminal(t, state, control):
        position_error = state[:3] - target
        velocity = state[3:]
        return (jnp.sum(position_error**2 + velocity**2),
                2 * jnp.vstack((position_error, velocity)), jnp.zeros_like(control))

    def objective(params, ts):
        result = ode.integrate(controls(params, ts[-1]), None, terminal, ts, N_INNER, QUADRATURE)
        return result[-1]

    @jax.jit
    def directional_jvps(params, ts, probes):
        def derivative(direction):
            return jax.jvp(lambda p: objective(p, ts), (params,), (direction,))[1]

        return jax.vmap(derivative)(probes)

    trajectory_constraints = jax.jit(jax.vmap(ode.man.constraint))

    def evaluate(params, probes, horizon):
        steps = round(horizon / STEP_SIZE)
        ts = jnp.linspace(0.0, horizon, steps + 1)
        control, pullback = jax.vjp(lambda p: controls(p, horizon), params)
        forward, (states, _) = ode.integrate(
            control, None, terminal, ts, N_INNER, QUADRATURE, store_trajectory=True)
        states = jnp.concatenate((ode.x_0(control)[None], states))
        residuals = np.abs(np.asarray(trajectory_constraints(states)))
        state_is_finite = np.isfinite(np.asarray(states)).all(axis=(1, 2))
        finite_residuals = np.where(np.isfinite(residuals), residuals, np.inf)
        feasible = state_is_finite & (finite_residuals.max(axis=(1, 2)) <= FEASIBILITY_TOLERANCE)
        max_position, max_tangent = finite_residuals.max(axis=(0, 2))

        result = ode.adjoint_gradient(control, None, terminal, ts, N_INNER, QUADRATURE)
        gradient, = pullback(result[-1])
        adjoint = np.asarray(jnp.einsum("ij,kij->k", gradient, probes))
        reference = np.asarray(directional_jvps(params, ts, probes))
        finite = np.isfinite(adjoint) & np.isfinite(reference)
        difference = np.abs(adjoint[finite] - reference[finite])
        relative = difference / np.maximum(np.abs(reference[finite]), DERIVATIVE_FLOOR)
        row = dict(
            horizon=horizon, steps=steps, grid_nodes=steps + 1, feasible_nodes=int(np.sum(feasible)),
            max_position_residual=float(max_position), max_tangent_residual=float(max_tangent),
            forward_cost=float(forward[-1]), adjoint_cost=float(result[4]),
            finite_probes=int(np.sum(finite)),
            max_absolute_error=float(difference.max()) if difference.size else math.nan,
            max_relative_error=float(relative.max()) if relative.size else math.nan,
        )
        for i, (jvp, adj) in enumerate(zip(reference, adjoint, strict=True), 1):
            row[f"jvp_{i}"] = float(jvp)
            row[f"adjoint_{i}"] = float(adj)
        return row

    return evaluate


def write_csv(path, rows):
    pending = path.with_suffix(".tmp")
    with pending.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def tex_number(value):
    if not math.isfinite(value):
        return r"$\infty$" if math.isinf(value) else "--"
    if value == 0:
        return "$0$"
    coefficient, exponent = f"{value:.2e}".split("e")
    return rf"${coefficient}\times10^{{{int(exponent)}}}$"


def max_probe_error(rows):
    if not rows or any(int(row["finite_probes"]) != PROBE_COUNT for row in rows):
        return math.nan
    return max(float(row["max_relative_error"]) for row in rows)


def write_table(path, rows, nodes, horizons, methods):
    lines = [
        r"% Import with \input{...}. Requires \usepackage{booktabs,graphicx}.",
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{Checkpointed discrete adjoint accuracy and grid feasibility for the circular linkage. "
        r"For each node count and integrator, the table summarizes " + str(len(horizons)) + r" horizons "
        r"$T\in\{" + ",".join(f"{h:g}" for h in horizons) + r"\}$ with step size "
        rf"$h={STEP_SIZE:g}$ and {N_INNER} inner iterations in double precision. The terminal cost is "
        r"$\|x(T)-x_{\mathrm{target}}\|_F^2+\|v(T)\|_F^2$. The reference derivatives are forward-mode "
        rf"JAX JVPs in {PROBE_COUNT} seeded unit directions of the force and velocity-pulse parameters.}}",
        r"\label{tab:linkage-adjoint-accuracy}",
        r"\small",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}rlrrrrr@{}}",
        r"\toprule",
        r"$n$ & Integrator & Feasible grids & Max. pos. residual & Max. tang. residual & "
        r"Max. rel. error ($T\leq100$) & Max. rel. error (all $T$) \\",
        r"\midrule",
    ]
    for n in nodes:
        for method in methods:
            group = [row for row in rows if int(row["n"]) == n and row["integrator"] == method]
            feasible = sum(int(row["feasible_nodes"]) == int(row["grid_nodes"]) for row in group)
            position = max(float(row["max_position_residual"]) for row in group)
            tangent = max(float(row["max_tangent_residual"]) for row in group)
            short = [row for row in group if float(row["horizon"]) <= 100]
            fields = [str(n), method, f"{feasible}/{len(group)}", tex_number(position),
                      tex_number(tangent), tex_number(max_probe_error(short)), tex_number(max_probe_error(group))]
            lines.append(" & ".join(fields) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\par\smallskip",
        r"\begin{minipage}{\linewidth}\footnotesize\raggedright",
        r"For each $n$, the seeded geometry, initial state, target, force amplitude, and probe directions are shared across cases. "
        rf"Initial velocity and pulse draws are scaled by ${VELOCITY_SCALE:g}$ and force-per-mass draws by ${ACCELERATION_SCALE:g}$. "
        r"The force tapers linearly to zero at $T$. "
        r"A grid is feasible if every state is finite and every position and tangency constraint "
        rf"component has magnitude at most {tex_number(FEASIBILITY_TOLERANCE)}. "
        r"The position residual measures squared edge-length error and the tangency residual its time derivative. "
        r"Relative error is $|d_{\rm adj}-d_{\rm JVP}|/\max(|d_{\rm JVP}|,10^{-12})$. "
        r"Residual maxima cover all horizons. Error maxima cover all test directions in the indicated range. "
        r"A dash indicates a nonfinite derivative or an empty range.",
        r"\end{minipage}",
        r"\end{table}",
        "",
    ])
    path.write_text("\n".join(lines))


def run_suite(output, *, nodes=tuple(NODE_SEEDS), horizons=HORIZONS, methods=tuple(METHODS), resume=False):
    output.mkdir(parents=True, exist_ok=True)
    results = output / "adjoint_accuracy.csv"
    rows = []
    if results.exists():
        if not resume:
            raise FileExistsError(f"{results} exists. Use --resume or choose another output directory.")
        with results.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
    done = {(int(row["n"]), row["integrator"], float(row["horizon"])) for row in rows}
    expected = {(n, method, horizon) for n in nodes for method in methods for horizon in horizons}
    if len(done) != len(rows) or not done.issubset(expected):
        raise ValueError("The saved cases do not match this sweep.")

    for n in nodes:
        manifold, static_parameters, target, params, probes = make_case(n)
        for method in methods:
            ode = CircularLinkageLanding(manifold, METHODS[method], static_parameters)
            evaluate = make_evaluator(ode, target)
            for horizon in horizons:
                if (n, method, horizon) in done:
                    continue
                row = dict(n=n, integrator=method, seed=NODE_SEEDS[n], **evaluate(params, probes, horizon))
                rows.append(row)
                write_csv(results, rows)
                print(f"n={n:2d} | {method:17s} | T={horizon:5g} | "
                      f"feasible nodes {row['feasible_nodes']}/{row['grid_nodes']} | "
                      f"relative error {row['max_relative_error']:.3g}", flush=True)
    write_table(output / "adjoint_accuracy_table.tex", rows, nodes, horizons, methods)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    run_suite(args.output, resume=args.resume)


if __name__ == "__main__":
    main()
