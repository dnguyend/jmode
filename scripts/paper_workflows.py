"""Headless entry points for numerical stages of the paper reproduction."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import tempfile
from time import perf_counter


REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "examples"
IPCA_INPUT = REPO / "output/neural_ipca"
SECTION7_CASES = EXAMPLES / "lyapunov_exponents/section7_cases.json"
PAPER_RING_CASES = ("a", "c")


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


class NotebookCells:
    """Run the specified code cells of a checked-in notebook on the CPU."""

    def __init__(self, name):
        self.path = EXAMPLES / "neural_ipca" / f"{name}.ipynb"
        self.cells = {cell["id"]: cell for cell in read_json(self.path)["cells"]}
        self.context = {"__name__": "__main__"}

    def run(self, *ids):
        for cell_id in ids:
            cell = self.cells[cell_id]
            if cell["cell_type"] != "code":
                raise ValueError(f"Expected a code cell for {self.path.name} cell {cell_id}")
            exec(compile("".join(cell["source"]), f"{self.path}:{cell_id}", "exec"), self.context)


def ambient_adjoint_example(out):
    from decimal import Decimal, localcontext

    import jax
    import jax.numpy as jnp
    import matplotlib.pyplot as plt
    import numpy as np

    from jmode.core.parametrized_ode import ParametrizedODE, _initial_transpose_status
    from jmode.core.rk4 import RK4
    from jmode.core.unconstrained_parametrized_ode import UnconstrainedParametrizedODE
    from jmode.manifolds.global_manifold import GlobalManifold

    tangent = jnp.ones(2)
    normal = jnp.array([-0.5, 0.5])
    horizon, h, rho, n_inner, adjoint_rtol = 40.0, 0.01, 1.0, 4, 2e-13

    class DiagonalLine(GlobalManifold):
        def __init__(self):
            self.shape, self.dim, self.coshape = (2,), 1, (1,)

        def constraint(self, z):
            return jnp.array([z[1] - z[0]])

        def n_func(self, z, mu):
            return mu[0] * normal

    class LineField:
        def x_0(self, alp):
            return alp * tangent

        def vector_field(self, t, z, alp):
            rho = self.static_pars[0]
            return tangent + 0.5 * (z[1] - z[0]) * jnp.array([1 - rho, 1 + rho])

    class ProjectedLineODE(LineField, ParametrizedODE):
        pass

    class AmbientLineODE(LineField, UnconstrainedParametrizedODE):
        pass

    def terminal(t, z, alp):
        return 0.5 * jnp.sum(z), 0.5 * tangent, jnp.zeros_like(alp)

    # Round the exact ambient adjoint before extracting its tangent component.
    with localcontext() as ctx:
        ctx.prec = 80
        L = Decimal(40).exp() - 1
        rounded = [float((1 - L) / 2), float((1 + L) / 2)]

    alp = jnp.array(0.)
    ts = jnp.linspace(0., horizon, round(horizon / h) + 1)

    @jax.jit(static_argnums=(0,))
    def trace_adjoint(ode, states, multipliers):
        _, covector, _ = terminal(ts[-1], states[-1], alp)
        zero = jnp.zeros_like(alp)
        carry = (covector, zero, zero, zero, _initial_transpose_status(ts, states[0], n_inner, adjoint_rtol))

        def step(carry, data):
            i, t0, t1, x0, x1, mu = data
            carry = ode._adjoint_step(carry, x0, x1, mu, i, t0, t1, zero, alp, n_inner,
                                      None, adjoint_rtol=adjoint_rtol)
            return carry, (carry[0], carry[-1].ok)

        _, (before, ok) = jax.lax.scan(
            step, carry, (jnp.arange(1, len(ts), dtype=jnp.int32), ts[:-1], ts[1:],
                          states[:-1], states[1:], multipliers), reverse=True)
        return jnp.concatenate((before, covector[None])), jnp.all(ok)

    results, histories = {}, {}
    for name, ode in (("ambient", AmbientLineODE(None, RK4, [rho])),
                      ("projected", ProjectedLineODE(DiagonalLine(), RK4, [rho]))):
        result, status = ode.adjoint_gradient_with_status(
            alp, None, terminal, ts, n_inner, store_trajectory=True, adjoint_rtol=adjoint_rtol)
        status.raise_if_failed()
        forward, (states, multipliers) = ode.integrate(alp, None, terminal, ts, n_inner, store_trajectory=True)
        states = jnp.concatenate((ode.x_0(alp)[None], states))
        adjoints, ok = trace_adjoint(ode, states, multipliers)
        if not bool(ok):
            raise RuntimeError(f"A transpose solve failed in the {name} adjoint trace")
        pairs = jnp.sum(adjoints, axis=1)
        np.testing.assert_allclose(pairs[0], result[-1], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(forward[-1], result[4], rtol=1e-12, atol=1e-12)
        state_errors = jnp.linalg.norm(states - ts[:, None] * tangent, axis=1)
        results[name] = dict(objective=float(result[4]), gradient=float(result[-1]),
                             gradient_error=abs(float(result[-1]) - 1.0),
                             state_error=float(state_errors[-1]), max_state_error=float(jnp.max(state_errors)),
                             max_objective_error=float(jnp.max(jnp.abs(0.5 * states.sum(axis=1) - ts))))
        histories[name] = dict(states=np.asarray(states), adjoints=np.asarray(adjoints)[::-1],
                               gradients=np.asarray(pairs)[::-1])
        print(name, results[name], flush=True)

    backward_time = horizon - np.asarray(ts)[::-1]
    ambient_pairs = histories["ambient"]["gradients"]
    zero_indices = np.flatnonzero(ambient_pairs == 0.0)
    first_zero = int(zero_indices[0]) if zero_indices.size else None
    write_json(out / "ambient_adjoint_example.json", dict(
        T=horizon, h=h, rho=rho, alpha=float(alp), n_inner=n_inner, adjoint_rtol=adjoint_rtol,
        exact_objective=horizon, exact_gradient=1.0, rounded_ambient_adjoint=rounded,
        rounded_tangent_component=sum(rounded), results=results,
        first_zero_tangent_time=None if first_zero is None else float(backward_time[first_zero]),
        max_ambient_error_before_zero=float(np.max(np.abs(ambient_pairs[:first_zero] - 1.0), initial=0.0))))
    np.savez(out / "ambient_adjoint_trace.npz", times=np.asarray(ts), backward_time=backward_time,
             **{f"{name}_{key}": value for name, history in histories.items() for key, value in history.items()})

    def pair_text(pair):
        scale = max(map(abs, pair))
        if scale >= 1e6:
            exponent = math.floor(math.log10(scale))
            scaled = pair / 10.0**exponent
            return rf"$({scaled[0]:.4f},{scaled[1]:.4f})\times10^{{{exponent}}}$"
        return f"$({pair[0]:.8g},{pair[1]:.8g})$"

    rows = []
    for time in (0.0, 5.55, 10.0, 37.42, 37.43, 40.0):
        index = round(time / h)
        rows.append([f"{time:g}", pair_text(histories["ambient"]["adjoints"][index]),
                     f"{ambient_pairs[index]:.16f}", pair_text(histories["projected"]["adjoints"][index]),
                     f"{histories['projected']['gradients'][index]:g}"])
    latex_table(out / "ambient_adjoint_comparison_table.tex",
                r"Computed adjoints and tangent sums for the diagonal-line example with "
                r"$\rho=1$, $T=40$, and $h=0.01$. Sums are evaluated before rounding the displayed components.",
                ["$T-t$", r"$(\lambda_1,\lambda_2)$", r"$\lambda_1+\lambda_2$", "$(A_1,A_2)$", "$A_1+A_2$"],
                rows, label="tab:ambient-adjoint-comparison", align="rlrlr")

    with plt.rc_context({"font.family": "serif", "font.size": 10, "legend.fontsize": 9,
                         "mathtext.fontset": "stix", "pdf.fonttype": 42}):
        figure, (norms, gradients) = plt.subplots(1, 2, figsize=(6.4, 2.55), layout="constrained")
        for name, color in (("ambient", "#A64138"), ("projected", "#267A64")):
            history = histories[name]
            norms.semilogy(backward_time, np.linalg.norm(history["adjoints"], axis=1),
                           color=color, label=name.capitalize())
            gradients.plot(backward_time, history["gradients"], color=color, label=name.capitalize())
        gradients.axhline(1.0, color="0.3", ls=":", lw=1, label="Exact")
        norms.set(title="Adjoint magnitude", ylabel=r"Euclidean norm")
        gradients.set(title="Recovered gradient", ylabel=r"Tangent pairing")
        for axis in (norms, gradients):
            axis.set(xlabel=r"Backward time $T-t$", xlim=(0, horizon))
            axis.grid(alpha=0.22)
            axis.legend(loc="best")
        figure.savefig(out / "ambient_adjoint_comparison.pdf")
        figure.savefig(out / "ambient_adjoint_comparison.png", dpi=200)
        plt.close(figure)


def linkage_fit(out, smoke, nodes):
    from examples.constrained_dynamics.fit_linkage import run_for_one
    from examples.constrained_dynamics.linkage_animation import save_linkage_snapshots, save_linkage_trajectory
    from jmode.utils.random import RandomKey

    seed = {5: 1, 20: 6}[nodes]
    fit = run_for_one(nodes, RandomKey(seed), 5 if smoke else 1000, return_fit=True,
                      output_root=out, save_history=True)
    if nodes == 5:
        save_linkage_trajectory(**fit, filename=out / "linkage_5_trajectory.pdf")
    else:
        save_linkage_snapshots(**fit, filename=out / "linkage_20_snapshots.pdf")


def linkage_accuracy(out, smoke):
    from examples.constrained_dynamics.compare_linkage_adjoint import run_suite

    options = {"nodes": (4,), "horizons": (0.5,)} if smoke else {}
    run_suite(out, resume=True, **options)


def linkage_order(out):
    from examples.constrained_dynamics.compare_linkage_order import run

    run(out)


def linkage_baselines(out):
    from examples.constrained_dynamics.compare_linkage_adjoint import tex_number
    from examples.constrained_dynamics.compare_linkage_baselines import run

    data = run(out)
    rows = [
        [f"{row['h']:g}", *(tex_number(row[key]) for key in (
            "ambient_constraint_residual", "projected_constraint_residual", "state_difference",
            "relative_gradient_difference", "relative_adjoint_ad_difference"))]
        for row in data["comparisons"]
    ]
    latex_table(out / "linkage_baseline_comparison_table.tex",
                r"Ambient and projected RK4 at $n=5$ and $T=10$. The quantities $R_{\rm amb}$ and "
                r"$R_{\rm proj}$ are the maximum absolute constraint components. The state difference "
                r"$\Delta_X$ is the maximum Frobenius norm difference over the common grid. The relative "
                r"gradient differences $\delta_{\rm amb}$ and $\delta_{\rm adj}$ compare the ambient reverse-AD "
                r"and projected adjoint gradients with the projected reverse-AD gradient, respectively, normalized by its norm.",
                ["$h$", r"$R_{\rm amb}$", r"$R_{\rm proj}$", r"$\Delta_X$", r"$\delta_{\rm amb}$",
                 r"$\delta_{\rm adj}$"], rows, label="tab:supp-baselines", resize=False)
    rows = [
        [tex_number(row["rtol"]), tex_number(row["max_relative_residual"]),
         str(row["max_iterations"]), tex_number(row["relative_gradient_difference"])]
        for row in data["tolerance_sweep"]
    ]
    latex_table(out / "linkage_transpose_tolerance_table.tex",
                "Effect of the requested transpose-solve tolerance on the implicit-midpoint gradient. "
                "The residual and iteration count are maxima over the backward time steps.",
                ["Requested tolerance", "Relative residual", "Iterations", "Relative gradient discrepancy"],
                rows, label="tab:supp-tolerance", resize=False)


def ring_fit(out, smoke, label):
    from examples.lyapunov_exponents.run_ring_oscillator_section7_slsqp_restart import optimize

    case = next(case for case in read_json(SECTION7_CASES) if case["label"] == label)
    if smoke:
        case.update(T=0.2, iteration_limit=1, run_limit=1)
    write_json(out / "preset.json", case)
    equal_start = case["budget"] if len(set(case["initial_d"])) == 1 else None
    result = optimize(out, case["iteration_limit"], equal_start, run_limit=case["run_limit"], preset=case)
    if "verified_best_cost" not in result:
        raise RuntimeError(f"Section 7 case {label} has no verified fit")


def ring_timing(out, smoke, m):
    import jax
    import jax.numpy as jnp
    import numpy as np

    from examples.lyapunov_exponents import run_ring_oscillator_section7 as section7
    from jmode.core.parametrized_ode import checkpoint_grid

    case = next(case for case in read_json(SECTION7_CASES)
                if case["m"] == m and len(set(case["initial_d"])) == 1)
    budget = {5: 0.2, 15: 3.0}[m]
    equal_damping = [budget / m] * m
    ode, x0, path, terminal = section7.create_problem(
        m=m, initial_z=case["initial_z"], initial_frame=case["initial_frame"])
    grid = section7.time_grid(0.2 if smoke else case["T"], case["h"])
    reduce_path = section7.make_rate_reducer(grid, case["weights"])
    damping = jnp.asarray(equal_damping)
    options = dict(path_reduce=reduce_path)
    integration_args = (path, terminal, grid, case["n_inner"], case["quadrature"])

    def objective(d, state):
        return ode.integrate((d, state), *integration_args, **options)[-1]

    def adjoint(d, state, stored):
        return ode.adjoint_gradient((d, state), *integration_args, store_trajectory=stored, **options)

    def measure(function):
        start = perf_counter()
        compiled = jax.jit(function).lower(damping, x0).compile()
        compile_seconds = perf_counter() - start
        jax.block_until_ready(compiled(damping, x0))
        start = perf_counter()
        result = jax.block_until_ready(compiled(damping, x0))
        return result, perf_counter() - start, compile_seconds

    value, forward_time, forward_compile = measure(objective)
    jvp, jvp_time, jvp_compile = measure(jax.jacfwd(objective))
    stored, stored_time, stored_compile = measure(lambda d, state: adjoint(d, state, True))
    checkpointed, checkpoint_time, checkpoint_compile = measure(lambda d, state: adjoint(d, state, False))
    gradient = np.asarray(stored[-1][0])
    checkpoint_gradient = np.asarray(checkpointed[-1][0])
    if not all(np.isfinite(x).all() for x in (value, jvp, gradient, checkpoint_gradient)):
        raise FloatingPointError(f"Nonfinite Section 7 timing result for m={m}")
    np.testing.assert_allclose([stored[4], checkpointed[4]], value, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(checkpoint_gradient, gradient, rtol=1e-9, atol=1e-12)
    relative_error = np.linalg.norm(jvp - gradient) / max(np.linalg.norm(gradient), 1e-300)
    write_json(out / "timing.json", dict(
        m=m, D=budget, p=case["p"], T=float(grid[-1]), h=case["h"],
        n_steps=len(grid) - 1, checkpoint_count=len(checkpoint_grid(len(grid) - 1, 1)),
        objective=case["objective"], jax_version=jax.__version__, device=str(damping.device),
        cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        damping=equal_damping, cost=float(value), forward_integration=forward_time,
        batched_forward_jvps=jvp_time, full_storage_adjoint=stored_time,
        checkpoint_adjoint=checkpoint_time, relative_gradient_error=float(relative_error),
        jvp_gradient=np.asarray(jvp).tolist(), full_storage_gradient=gradient.tolist(),
        checkpoint_gradient=checkpoint_gradient.tolist(), compile_seconds=dict(
            forward=forward_compile, jvp=jvp_compile, stored=stored_compile, checkpoint=checkpoint_compile),
    ))


def latex_table(path, caption, columns, rows, *, label, align=None, resize=True, notes=()):
    lines = [r"% Requires \usepackage{booktabs,graphicx}.", r"\begin{table}[tbp]", r"\centering\small",
             rf"\caption{{{caption}}}", rf"\label{{{label}}}"]
    if resize:
        lines.append(r"\resizebox{\linewidth}{!}{%")
    lines.extend([r"\begin{tabular}{@{}" + (align or "r" * len(columns)) + "@{}}", r"\toprule",
                  " & ".join(columns) + r" \\", r"\midrule"])
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}%"])
    if resize:
        lines.append("}")
    if notes:
        lines.extend([r"\par\smallskip", r"\begin{minipage}{\linewidth}\footnotesize\raggedright",
                      *notes, r"\end{minipage}"])
    lines.append(r"\end{table}")
    path.write_text("\n".join(lines) + "\n")


def ring_tables(out, run_root, smoke):
    import matplotlib.pyplot as plt
    import numpy as np

    from examples.lyapunov_exponents.plot_adjoint_scaling import plot_timings

    def projected_norm(gradient):
        if gradient is None:
            return None
        scale = max(map(abs, gradient)) or 1.0
        g = np.asarray(gradient) / scale
        return scale * math.hypot(*(g - g.mean()))

    def recorded_gradient(gradients, damping):
        return next((row["gradient"] for row in gradients
                     if row["d"] == damping and row["gradient"] is not None), None)

    def point(run, label, damping, cost):
        trace = run[f"{label}_lyapunov"]
        if "gradient" in trace:
            grad = trace["gradient"]
        else:
            grad = recorded_gradient((row for solve in run["solves"] for row in solve["gradients"]), damping)
        return dict(d=damping, cost=cost, rates=trace["rates"], projected_gradient_norm=projected_norm(grad))

    def number(x, digits=4):
        if x is None:
            return "--"
        value = f"{x:.{digits}g}"
        if "e" not in value:
            return value
        coefficient, exponent = value.split("e")
        return r"$%s\times 10^{%d}$" % (coefficient, int(exponent))

    def scaled_cost(x, digits=4):
        return number(None if x is None else 1000 * x, digits)

    def rates(point):
        # Preserve QR column order. Very small rates are rounded only in the table.
        values = [1000 * rate for rate in point["rates"]]
        return "$(" + ",".join(r"\approx0" if 0 < abs(r) < 1e-6 else number(r, 3).strip("$")
                                 for r in values) + ")$"

    rows, summaries, restart_rows, restart_history = [], [], [], []
    for label in PAPER_RING_CASES:
        run = read_json(run_root / f"ring_fit_{label}" / "run.json")
        initial = point(run, "initial", run["initial_d"], run["initial_cost"])
        fitted = point(run, "best", run["best"]["d"], run["verified_best_cost"])
        reduction = 100 * (1 - fitted["cost"] / initial["cost"]) if initial["cost"] else None
        summaries.append(dict(m=run["m"], D=run["budget"], initial=initial, fitted=fitted,
                              decrease_percent=reduction, iterations=run["total_iterations"],
                              runs=len(run["solves"]), status=run["status"]))
        case_name = f"$({run['m']},{run['budget']})$"
        rows.append([case_name, "Initial", scaled_cost(initial["cost"], 3),
                     number(initial["projected_gradient_norm"], 3), rates(initial), ""])
        rows.append(["", "Best", scaled_cost(fitted["cost"], 3),
                     number(fitted["projected_gradient_norm"], 3), rates(fitted),
                     "--" if reduction is None else rf"{reduction:.0f}\%"])
        costs = [initial["cost"]]
        history = []
        for index, solve in enumerate(run["solves"], 1):
            start_cost = next((row["cost"] for row in solve["evaluations"] if row["d"] == solve["start"]), None)
            start_gradient = recorded_gradient(solve["gradients"], solve["start"])
            best_cost = min((row["cost"] for row in solve["evaluations"]
                             if row["feasible"] and row["cost"] is not None), default=None)
            initial_norm = projected_norm(start_gradient)
            history.append(dict(run=index, iterations=solve["iterations"], initial_gradient_norm=initial_norm,
                                start_cost=start_cost, best_feasible_cost=best_cost))
            restart_rows.append([case_name if index == 1 else "", str(index), str(solve["iterations"]),
                                 number(initial_norm, 3), scaled_cost(start_cost), scaled_cost(best_cost)])
            costs.extend(cost for cost in solve["callback_costs"] if cost is not None)
        restart_history.append(dict(m=run["m"], D=run["budget"], runs=history))
        fig, ax = plt.subplots(figsize=(5.7, 3.1), layout="constrained")
        ax.plot(range(len(costs)), costs, marker=".")
        ax.set(xlabel="SLSQP iteration", ylabel="Weighted positive Lyapunov cost")
        ax.grid(alpha=.25)
        fig.savefig(out / f"ring_convergence_{label}.pdf")
        plt.close(fig)

    suffix = " (smoke run)" if smoke else ""
    latex_table(out / "selected_fit_table.tex",
                r"Damping optimization for the ring of $m+1$ oscillators, with $D=\sum_{i=1}^m d_i$, "
                r"$d_i\geq0$, and cost $C=\sum_{i=1}^p c_i(\lambda_i(T))_+$. "
                r"The weights are $c_1=0.85$ and $c_i=0.05$ for $i>1$. The finite-time rates are listed in QR order." + suffix,
                ["$(m,D)$", "Point", "$10^3 C$", "$G$", r"$10^3\lambda_i(T)$", "Decrease"], rows,
                label="tab:ring-oscillator-damping-fits", align="llrrlr",
                notes=[r"$G=\|g-\bar g\mathbf{1}\|_2$, with $g=\nabla_d C$ and $\bar g$ its mean. "
                       r"Both cases start at $d_i=D/m$. Damping vectors and SLSQP restart histories are in the supplement."])
    write_json(out / "selected_fit_summary.json", {"cases": summaries})
    latex_table(out / "ring_restart_history_table.tex",
                "Restart history of the damping fits. Costs are the unscaled finite-time objective. "
                "The reported best point in each run is the feasible trial with lowest cost." + suffix,
                ["$(m,D)$", "Run", "Major iterations", "Initial $G$", r"$10^3 C_{\rm start}$", r"$10^3 C_{\rm best}$"],
                restart_rows, label="tab:supp-restarts", resize=False)
    write_json(out / "ring_restart_history.json", {"cases": restart_history})
    timings = [read_json(run_root / f"ring_timing_{m}" / "timing.json") for m in (5, 15)]
    checkpoint_count = timings[0]["checkpoint_count"]
    if any(t["checkpoint_count"] != checkpoint_count for t in timings):
        raise ValueError("The timing cases must use the same checkpoint grid")
    write_json(out / "adjoint_storage_timing.json", {"cases": timings, "includes_compilation": False,
                                                    "checkpoint_count": checkpoint_count, "units": "seconds"})
    timing_rows = [
        [str(t["m"]), str(t["D"]), *(number(t[k]) for k in ("forward_integration", "batched_forward_jvps",
                                                               "full_storage_adjoint", "checkpoint_adjoint",
                                                               "relative_gradient_error"))]
        for t in timings
    ]
    latex_table(out / "adjoint_storage_timing_table.tex",
                r"\textbf{Forward integration and gradient timings.} CPU wall times (seconds) and "
                r"gradient agreement for the ring oscillator with equal damping $d_i=D/m$. "
                f"Both cases use $p={timings[0]['p']}$, $T={timings[0]['T']:g}$, "
                f"and $h={timings[0]['h']:g}$ with RK4 and Simpson quadrature." + suffix,
                ["$m$", "$D$", r"\shortstack{Forward\\integration}", r"\shortstack{Batched\\forward JVPs}",
                 r"\shortstack{Full-storage\\adjoint}", r"\shortstack{Checkpoint\\adjoint}",
                 r"\shortstack{JVP--adjoint\\relative error}"], timing_rows,
                label="tab:ring-oscillator-adjoint-storage-timings",
                notes=["Forward integration evaluates the weighted positive Lyapunov objective. "
                       "Batched forward JVPs and both adjoint modes compute the full damping gradient. "
                       f"Checkpointing saves {checkpoint_count} state--multiplier pairs and replays one interval at a time. "
                       r"Times exclude JIT compilation. Relative gradient error is "
                       r"$\|g_{\mathrm{JVP}}-g_{\mathrm{adj}}\|_2/\|g_{\mathrm{adj}}\|_2$."])
    plot_timings(out / "adjoint_storage_timing.json", out)


def ipca_panel(out):
    import jax.numpy as jnp
    import numpy as np

    from examples.neural_ipca.generate_neural_ipca_data import (
        _month_end_betas, load_ipca_checkpoint, save_gaussian_panel,
    )
    from jmode.core.euler import Euler
    from jmode.models.neural_ipca_ode import NeuralIpcaODE

    zz = np.load(IPCA_INPUT / "ipca_panels_ZZ.npy", allow_pickle=False)
    counts = np.load(IPCA_INPUT / "ipca_panels_n_inss.npy", allow_pickle=False)
    alp = load_ipca_checkpoint(IPCA_INPUT / "reports/alp_gen.msgpack")
    ode = NeuralIpcaODE(alp.man, Euler, ())
    n_months = len(zz)
    ts = jnp.arange(n_months + 1) / n_months * (n_months / 12)
    fitted_zr = np.einsum("tij,tj->ti", zz, _month_end_betas(ode, alp, ts, n_inner=30))
    save_gaussian_panel(None, None, zz, counts, fitted_zr, noise_std=0.02615091038497827, seed=0,
                        output_dir=out / "simulated")


def ipca_first_period(out, run_root, smoke):
    book = NotebookCells("neural_ipca_one_period")
    book.run("c264fdc4", "48abbd4b")
    book.context.update(OUTPUT_DIR=out, PANEL_PREFIX=run_root / "ipca_panel/simulated/ipca_panels",
                        display=lambda *args, **kwargs: None)
    if smoke:
        book.context.update(n_steps=10, eval_every=5)
    book.run("426501fa", "4dc29bc2", "9938780d", "a8f96fa5", "first-period-detail-plot")


def write_r2_summary_tex(path, summary):
    """Write a LaTeX sentence summarizing the final scores across windows."""
    mean_in, mean_out = summary["mean"]
    std_in, std_out = summary["std"]
    path.write_text(
        r"Across the training windows, the in-sample and out-of-sample $R^2$ values "
        rf"average {100 * mean_in:.2f}\% and {100 * mean_out:.2f}\%, with standard "
        rf"deviations of {100 * std_in:.2f}\% and {100 * std_out:.2f}\%, respectively."
        "\n",
        encoding="utf-8",
    )


def ipca_windows(out, run_root, smoke):
    import matplotlib.pyplot as plt
    import numpy as np

    from examples.neural_ipca.generate_neural_ipca_data import load_ipca_checkpoint, save_ipca_checkpoint

    book = NotebookCells("neural_ipca_expanding_windows")
    book.run("b359bc8d", "6b3868a4")
    book.context.update(OUTPUT_DIR=out, PANEL_PREFIX=run_root / "ipca_panel/simulated/ipca_panels",
                        display=lambda *args, **kwargs: None)
    if smoke:
        book.context.update(n_steps=5, max_windows=2, eval_every=5, accuracy_windows=(1,), accuracy_probes=2)
    book.run("d702cc8c", "7adc9c90")
    ctx = book.context
    params = ctx["alp1"]
    results = []
    windows = out / "windows"
    windows.mkdir(exist_ok=True)
    for stop in ctx["fit_stops"]:
        final = windows / str(stop)
        if final.exists():
            with np.load(final / "scores.npz", allow_pickle=False) as saved:
                if int(saved["fit_months"]) != stop or len(saved["adam_loss"]) != ctx["n_steps"]:
                    raise ValueError(f"Saved IPCA window {stop} does not match this run")
                result = dict(saved)
            params = load_ipca_checkpoint(final / "parameters.msgpack")
            print(f"Reuse verified IPCA checkpoint through month {stop}", flush=True)
        else:
            def progress(month, steps, loss, gradients, r2):
                print(f"Month {month} | update {steps[-1]} | fit loss {loss[-1, 0]:.6g}", flush=True)

            params, result = ctx["fit_window"](stop, params, progress)
            with tempfile.TemporaryDirectory(dir=windows) as pending:
                ready = Path(pending) / "ready"
                ready.mkdir()
                save_ipca_checkpoint(ready / "parameters.msgpack", params)
                np.savez(ready / "scores.npz", **result)
                ready.rename(final)
        results.append(result)

    stats = {key: np.stack([row[key] for row in results]) for key in results[0]}
    scores = stats["r2_history"][:, -1]
    np.savez(out / "training_scores.npz", **stats, r2_in_sample=scores[:, 0], r2_out_of_sample=scores[:, 1])
    summary = dict(mean=scores.mean(axis=0).tolist(), std=scores.std(axis=0).tolist())
    write_json(out / "r2_summary.json", summary)
    write_r2_summary_tex(out / "r2_summary.tex", summary)
    fig, ax = plt.subplots(figsize=(6, 3.8), layout="constrained")
    ax.plot(stats["fit_months"], scores[:, 0], marker=".", label="In-sample")
    ax.plot(stats["fit_months"], scores[:, 1], marker=".", label="Out-of-sample")
    ax.set(xlabel="Last in-sample month", ylabel="$R^2$")
    ax.axhline(0, color="0.5", lw=.8, ls=":")
    ax.legend()
    fig.savefig(out / "r2_by_window.pdf")
    plt.close(fig)
    book.run("3c765ef2-b6f7-45ad-b2f7-b075f439d5fa")


def ipca_large(out, smoke):
    book = NotebookCells("neural_ipca_synthetic_large")
    book.run("ff6e4040", "5f98ae5c")
    book.context.update(output_dir=out, display=lambda *args, **kwargs: None)
    if smoke:
        book.context.update(n_ins=90, n_chars=30, n_factors=4, n_train=4, n_holdout=2,
                            n_periods=6, n_updates=2, n_probes=2, perturbation_multiplier=2.0)
    book.run("initialize-synthetic-model", "43c72dbf", "e96f5a22", "2c3c1120", "b9d81f5d")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    parser.add_argument("output", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("mode", choices=("smoke", "full"))
    args = parser.parse_args()
    smoke, out, root = args.mode == "smoke", args.output, args.run_root

    import jax
    jax.config.update("jax_enable_x64", True)
    stages = {
        "ambient_adjoint_example": lambda: ambient_adjoint_example(out),
        "linkage_5": lambda: linkage_fit(out, smoke, 5),
        "linkage_20": lambda: linkage_fit(out, smoke, 20),
        "linkage_accuracy": lambda: linkage_accuracy(out, smoke),
        "linkage_order": lambda: linkage_order(out),
        "linkage_baselines": lambda: linkage_baselines(out),
        **{f"ring_fit_{label}": lambda label=label: ring_fit(out, smoke, label) for label in PAPER_RING_CASES},
        **{f"ring_timing_{m}": lambda m=m: ring_timing(out, smoke, m) for m in (5, 15)},
        "ring_tables": lambda: ring_tables(out, root, smoke),
        "ipca_panel": lambda: ipca_panel(out),
        "ipca_first_period": lambda: ipca_first_period(out, root, smoke),
        "ipca_windows": lambda: ipca_windows(out, root, smoke),
        "ipca_large": lambda: ipca_large(out, smoke),
    }
    stages[args.stage]()


if __name__ == "__main__":
    main()
