"""Headless entry points for numerical stages of the paper reproduction."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import tempfile
from time import perf_counter


REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "examples"
IPCA_INPUT = REPO / "output/neural_ipca"
SECTION7_CASES = EXAMPLES / "lyapunov_exponents/section7_cases.json"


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


def ring_fit(out, smoke, label):
    from examples.lyapunov_exponents.run_ring_oscillator_section7_slsqp_restart import optimize

    case = next(case for case in read_json(SECTION7_CASES) if case["label"] == label)
    if smoke:
        case.update(T=0.2, iteration_limit=1, run_limit=1)
    write_json(out / "preset.json", case)
    result = optimize(out, case["iteration_limit"], None, run_limit=case["run_limit"], preset=case)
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
        damping=equal_damping, cost=float(value), forward_integration=forward_time,
        batched_forward_jvps=jvp_time, full_storage_adjoint=stored_time,
        checkpoint_adjoint=checkpoint_time, relative_gradient_error=float(relative_error),
        jvp_gradient=np.asarray(jvp).tolist(), full_storage_gradient=gradient.tolist(),
        checkpoint_gradient=checkpoint_gradient.tolist(), compile_seconds=dict(
            forward=forward_compile, jvp=jvp_compile, stored=stored_compile, checkpoint=checkpoint_compile),
    ))


def latex_table(path, caption, columns, rows, *, notes=()):
    lines = [r"% Requires \usepackage{graphicx}.", r"\begin{table}[tbp]", r"\centering",
             rf"\caption{{{caption}}}", r"\resizebox{\linewidth}{!}{%",
             r"\begin{tabular}{" + "r" * len(columns) + "}", r"\hline",
             " & ".join(columns) + r" \\", r"\hline"]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend([r"\hline", r"\end{tabular}%", r"}"])
    lines.extend(r"\par\small " + note for note in notes)
    lines.append(r"\end{table}")
    path.write_text("\n".join(lines) + "\n")


def ring_tables(out, run_root, smoke):
    import matplotlib.pyplot as plt
    import numpy as np

    def point(run, label, damping, cost):
        trace = run[f"{label}_lyapunov"]
        grad = trace["gradient"]
        projected = None
        if grad is not None:
            scale = max(map(abs, grad)) or 1.0
            g = np.asarray(grad) / scale
            projected = scale * math.hypot(*(g - g.mean()))
        return dict(d=damping, cost=cost, rates=trace["rates"], projected_gradient_norm=projected)

    def number(x):
        if x is None:
            return "--"
        value = f"{x:.4g}"
        if "e" not in value:
            return value
        coefficient, exponent = value.split("e")
        return r"$%s\times 10^{%d}$" % (coefficient, int(exponent))

    def rates(point, *, descending):
        values = point["rates"]
        if descending:
            values = sorted(values, reverse=True)
        return "$(" + ",".join(f"{1000 * r:.3g}" for r in values) + ")$"

    rows, summaries, notes = [], [], []
    for label in "abc":
        run = read_json(run_root / f"ring_fit_{label}" / "run.json")
        initial = point(run, "initial", run["initial_d"], run["initial_cost"])
        fitted = point(run, "best", run["best"]["d"], run["verified_best_cost"])
        reduction = 100 * (1 - fitted["cost"] / initial["cost"]) if initial["cost"] else None
        summaries.append(dict(m=run["m"], D=run["budget"], initial=initial, fitted=fitted,
                              decrease_percent=reduction, iterations=run["total_iterations"], status=run["status"]))
        descending = label == "a"
        rows.append([f"$({run['m']},{run['budget']})$", number(1e3 * initial["cost"]),
                     number(initial["projected_gradient_norm"]), rates(initial, descending=descending),
                     number(1e3 * fitted["cost"]), number(fitted["projected_gradient_norm"]),
                     rates(fitted, descending=descending), number(reduction)])
        initial_d, final_d = (", ".join(f"{v:.6g}" for v in data["d"]) for data in (initial, fitted))
        notes.append(f"({label}) Initial ({initial_d}). Fitted ({final_d}). "
                     f"{run['total_iterations']} SLSQP iterations.")
        costs = [initial["cost"]]
        for solve in run["solves"]:
            costs.extend(cost for cost in solve["callback_costs"] if cost is not None)
        fig, ax = plt.subplots(figsize=(5.7, 3.1), layout="constrained")
        ax.plot(range(len(costs)), costs, marker=".")
        ax.set(xlabel="SLSQP iteration", ylabel="Weighted positive Lyapunov cost")
        ax.grid(alpha=.25)
        fig.savefig(out / f"ring_convergence_{label}.pdf")
        plt.close(fig)

    suffix = " (smoke run)" if smoke else ""
    latex_table(out / "selected_fit_table.tex",
                r"SLSQP optimization of a weighted sum of positive finite-time Lyapunov exponents "
                r"for a ring of $m+1$ oscillators with fixed total damping $D=\sum_{i=1}^m d_i$." + suffix,
                ["$(m,D)$", "$10^3 C_0$", "$G_0$", "$10^3$ initial LEs", "$10^3 C_*$",
                 "$G_*$", "$10^3$ fitted LEs", r"Decrease (\%)"], rows,
                notes=[r"The weights are $(0.85,0.05,0.05,0.05)$. "
                       r"$G$ is the norm of the gradient projected onto the budget hyperplane.",
                       "Case (a) lists the exponents in descending order. "
                       "The objective applies the weights in Stiefel frame column order.", *notes])
    write_json(out / "selected_fit_summary.json", {"cases": summaries})
    timings = [read_json(run_root / f"ring_timing_{m}" / "timing.json") for m in (5, 15)]
    write_json(out / "adjoint_storage_timing.json", {"cases": timings, "includes_compilation": False})
    timing_rows = [
        [str(t["m"]), str(t["D"]), *(number(t[k]) for k in ("forward_integration", "batched_forward_jvps",
                                                               "full_storage_adjoint", "checkpoint_adjoint",
                                                               "relative_gradient_error"))]
        for t in timings
    ]
    latex_table(out / "adjoint_storage_timing_table.tex",
                "CPU wall times in seconds and relative gradient error after JIT warm-up. "
                "The full forward gradient uses one JVP per damping coefficient, evaluated as a batch." + suffix,
                ["$m$", "$D$", "Forward", "Full JVP", "Full adjoint", "Checkpoint adjoint", "Relative error"],
                timing_rows)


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
        "linkage_5": lambda: linkage_fit(out, smoke, 5),
        "linkage_20": lambda: linkage_fit(out, smoke, 20),
        "linkage_accuracy": lambda: linkage_accuracy(out, smoke),
        **{f"ring_fit_{label}": lambda label=label: ring_fit(out, smoke, label) for label in "abc"},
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
