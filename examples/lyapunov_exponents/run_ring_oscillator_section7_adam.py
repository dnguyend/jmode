"""Fit the evolving Section 7 oscillator and export the Adam history."""

import argparse
import csv
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from examples.lyapunov_exponents import run_ring_oscillator_section7 as section7


BUDGET = 2.0
FIRST_STEP_FRACTION = 0.01
BETA1, BETA2, EPSILON = 0.9, 0.999, 1e-8
OUTPUT = section7.OUTPUT / "m5_D2_projected_adam"


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def project_budget(damping, budget=BUDGET):
    ordered = np.sort(damping)[::-1]
    thresholds = (np.cumsum(ordered) - budget) / np.arange(1, damping.size + 1)
    last = np.flatnonzero(ordered > thresholds)[-1]
    return np.maximum(damping - thresholds[last], 0.0)


def write_convergence(output, run, title):
    from matplotlib import rc_context
    from matplotlib.figure import Figure

    rows = run["history"]
    iterations = np.array([row["iteration"] for row in rows])
    root_cost = np.sqrt([row["cost"] for row in rows])
    best_so_far = np.minimum.accumulate(root_cost)
    best = int(root_cost.argmin())
    damping_columns = [f"d_{i+1}" for i in range(section7.M)]
    gradient_columns = [f"grad_{i+1}" for i in range(section7.M)]

    with (output / "convergence.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["iteration", "cost", "root_cost", "best_root_cost", "update_norm",
                         "equality_constraint_residual",
                         *damping_columns, *gradient_columns])
        for row, root, best_root in zip(rows, root_cost, best_so_far, strict=True):
            residual = row.get("equality_constraint_residual", row.get("budget_residual"))
            writer.writerow([row["iteration"], row["cost"], root, best_root, row.get("update_norm"),
                             residual,
                             *row["damping"], *row.get("gradient", [None]*section7.M)])

    caption = (
        rf"Projected Adam for the evolving ring oscillator with $m={run['m']}$, "
        rf"$p={run['p']}$, and $D={run['budget']:g}$. "
        r"The curves show $\sqrt{J/(pT^2)}$ at each iterate and its running minimum. "
        rf"Each objective evaluation uses projected RK4 with $h={run['h']:g}$ and "
        rf"$T={run['T']:g}$, Simpson quadrature, and zero terminal payoff. "
        rf"The starting damping is uniform and the fixed learning rate is ${run['learning_rate']:.6g}$. "
        r"The selected fit is the lowest-cost iterate."
    )
    (output / "convergence_caption.tex").write_text("\\caption{" + caption + "}\n")

    style = {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42,
             "font.size": 11, "axes.spines.top": False, "axes.spines.right": False}
    with rc_context(style):
        fig = Figure(figsize=(5.7, 3.1), layout="constrained")
        ax = fig.subplots()
        ax.plot(iterations, root_cost, color="#57758e", lw=1, alpha=.8, label="Each iterate")
        ax.step(iterations, best_so_far, where="post", color="#a63227", lw=1.7, label="Best so far")
        ax.scatter(iterations[best], root_cost[best], color="#a63227", s=18, zorder=3)
        ax.set(xlabel="Projected Adam iteration", ylabel=r"$\sqrt{J/(pT^2)}$")
        ax.set_xlim(left=0, right=max(1, int(iterations[-1])))
        if title:
            ax.set_title(title)
        ax.grid(axis="y", color="#d8dce0", lw=.6)
        ax.legend(frameon=False)
        fig.savefig(output / "convergence.pdf")


def optimize(output, n_steps, resume, learning_rate):
    checkpoint = output / "run.json"
    ode, x0, path, terminal = section7.create_problem(squared_payoff=True)
    grid = section7.time_grid(section7.EVALUATION_TIME)
    norm = section7.P * section7.EVALUATION_TIME**2
    damping = np.full(section7.M, BUDGET / section7.M)
    momentum = np.zeros_like(damping)
    rms = np.zeros_like(damping)
    settings = dict(
        method="Projected Adam with centered gradients and Euclidean simplex projection",
        m=section7.M, p=section7.P, budget=BUDGET, T=section7.EVALUATION_TIME,
        h=section7.STEP_SIZE, quadrature="simpson", n_inner=section7.N_INNER,
        integrator="RK4", gradient_method="ParametrizedODE.adjoint_gradient, store_trajectory=True",
        objective="J/(p*T**2)", terminal_payoff=0, planned_updates=n_steps,
        beta1=BETA1, beta2=BETA2, epsilon=EPSILON,
        first_step_fraction=FIRST_STEP_FRACTION if learning_rate is None else None,
        physical_parameters=list(section7.PHYSICAL_PARAMETERS), initial_z_seed=section7.INITIAL_STATE_SEED,
        initial_frame_seed=section7.INITIAL_FRAME_SEED,
        initial_z=np.asarray(x0[:, 0]).tolist(), initial_frame=np.asarray(x0[:, 1:]).tolist(),
        jax_version=jax.__version__, numpy_version=np.__version__, precision="float64",
    )
    if resume:
        run = json.loads(checkpoint.read_text())
        if any(run[key] != val for key, val in settings.items() if key != "planned_updates"):
            raise ValueError("Checkpoint settings differ from the current problem")
        if learning_rate is not None and run["learning_rate"] != learning_rate:
            raise ValueError("Checkpoint learning rate differs from the requested rate")
        state = run["optimizer_state"]
        start = state["next_iteration"]
        if start > n_steps:
            raise ValueError("Requested iteration limit precedes the checkpoint")
        damping = np.asarray(state["damping"])
        momentum = np.asarray(state["momentum"])
        rms = np.asarray(state["rms"])
        run.update(status="running", planned_updates=n_steps, history=run["history"][:start])
        run.setdefault("resume_iterations", []).append(start)
        for key in ("results", "stop_reason", "failed_iteration", "failed_damping"):
            run.pop(key, None)
    else:
        if checkpoint.exists():
            raise FileExistsError(f"{checkpoint} exists. Use --resume or a new --output.")
        start = 0
        run = dict(settings, status="running", history=[])
    history = run["history"]

    status = "completed"
    for step in range(start, n_steps + 1):
        params = (jnp.asarray(damping), x0)
        if step < n_steps:
            result = ode.adjoint_gradient(params, path, terminal, grid, section7.N_INNER,
                                          "simpson", store_trajectory=True)
            cost = float(result[4]) / norm
            gradient = np.asarray(result[-1][0]) / norm
        else:
            forward, _ = ode.integrate(params, path, terminal, grid, section7.N_INNER,
                                       "simpson", store_trajectory=True)
            cost = float(forward[-1]) / norm
        residual = math.fsum(damping) - BUDGET
        if abs(residual) > 1e-12 or np.min(damping) < 0:
            raise ArithmeticError("Damping is outside the budget simplex")
        if not math.isfinite(cost):
            status = "nonfinite_cost"
            run.update(failed_iteration=step, failed_damping=damping.tolist())
            break
        row = dict(iteration=step, damping=damping.tolist(), cost=cost,
                   equality_constraint_residual=residual)

        if step < n_steps:
            if not np.isfinite(gradient).all():
                status = "nonfinite_gradient"
                run["failed_iteration"] = step
                history.append(row)
                break
            centered = gradient - gradient.mean()
            momentum = BETA1 * momentum + (1 - BETA1) * centered
            rms = np.hypot(math.sqrt(BETA2) * rms, math.sqrt(1 - BETA2) * centered)
            index = step + 1
            direction = (momentum / (1 - BETA1**index)) / (rms / math.sqrt(1 - BETA2**index) + EPSILON)
            if step == 0:
                if learning_rate is None:
                    target_norm = FIRST_STEP_FRACTION * math.hypot(*damping)
                    run["learning_rate"] = target_norm / math.hypot(*(direction - direction.mean()))
                else:
                    run["learning_rate"] = learning_rate
            proposal = project_budget(damping - run["learning_rate"] * direction)
            update_norm = math.hypot(*(proposal - damping))
            if step == 0:
                if learning_rate is None:
                    np.testing.assert_allclose(update_norm, target_norm, rtol=1e-11, atol=0)
                print(f"Learning rate {run['learning_rate']:.12g} | first update {update_norm:.12g}", flush=True)
            row.update(gradient=gradient.tolist(), gradient_norm=math.hypot(*gradient),
                       budget_tangent_gradient_norm=math.hypot(*centered), update_norm=update_norm)
            damping = proposal
        history.append(row)
        # Replay the last evaluated point if extending a completed run.
        run["optimizer_state"] = dict(next_iteration=min(step + 1, n_steps), damping=damping.tolist(),
                                      momentum=momentum.tolist(), rms=rms.tolist())
        write_json(checkpoint, run)
        best_cost = min(entry["cost"] for entry in history)
        print(f"Iteration {step:3d}/{n_steps} | cost {cost:.12g} | best {best_cost:.12g}", flush=True)

    if not history:
        raise ArithmeticError(f"No evaluations completed ({status})")
    if status != "completed":
        print(f"Stopped at iteration {run['failed_iteration']} ({status})", flush=True)
    best = min(history, key=lambda row: row["cost"])
    measure = section7.full_trajectory(ode, path, terminal, grid)
    results = {}
    for label, row in (("initial", history[0]), ("fitted", best)):
        damping = jnp.asarray(row["damping"])
        value, le, qr, error = measure(damping, x0)
        np.testing.assert_allclose(float(value) / norm, row["cost"], rtol=1e-12, atol=0)
        if not np.isfinite(np.r_[le, qr, error]).all() or float(error) > 1e-10:
            raise ArithmeticError(f"Invalid Lyapunov exponent calculation for {label}")
        results[label] = dict(row, root_cost=math.sqrt(row["cost"]),
                              lyapunov_exponents=np.asarray(le).tolist(),
                              qr_same_trajectory=np.asarray(qr).tolist(),
                              frame_constraint_error=float(error))
        print(f"{label.capitalize()} Lyapunov exponents {np.asarray(le)}", flush=True)
    results["final_iterate"] = history[-1]
    run.update(status=status, results=results)
    write_json(checkpoint, run)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--title", default=None)
    options = parser.parse_args()
    if options.steps < 1:
        parser.error("--steps must be at least 1")
    if options.learning_rate is not None and (
        options.learning_rate <= 0 or not math.isfinite(options.learning_rate)
    ):
        parser.error("--learning-rate must be positive and finite")
    if (options.plot_only or options.resume) and options.output == OUTPUT:
        options.output = section7.saved_output(OUTPUT.name)
    if options.plot_only:
        run = json.loads((options.output / "run.json").read_text())
    else:
        jax.config.update("jax_enable_x64", True)
        options.output.mkdir(parents=True, exist_ok=True)
        run = optimize(options.output, options.steps, options.resume, options.learning_rate)
    write_convergence(options.output, run, options.title)


if __name__ == "__main__":
    main()
