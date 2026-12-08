"""Run full-horizon SLSQP with noisy restart proposals after failed solves."""

import argparse
import json
import math
from decimal import Decimal
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import LinearConstraint, minimize

from examples.lyapunov_exponents import run_ring_oscillator_section7 as section7
from examples.lyapunov_exponents.run_ring_oscillator_section7 import project_budget, write_json


FTOL = 1e-12
FEASIBILITY_TOL = 1e-12
STATIONARITY_TOL = 1e-8
NOISE_SEED = 0
NOISE_FRACTION = 0.25
RESTART_STEP_FRACTION = 0.01
SETTINGS = "section7_m15_matched_damping_gradient_ladder.json"
REFINED_LADDER = "section7_m15_gradient_ladder_D3_to_D3p6.json"
LINEAR_LADDER = "section7_m5_linear_payoff_gradient_ladder.json"
WEIGHTED_LE_LADDER = "section7_m5_weighted_le_gradient_ladder.json"
PAPER_BASELINE = "section7_results.json"
PREVIOUS_RUN = "section7_m15_D3_uniform_slsqp.json"
OUTPUT = section7.OUTPUT / "m15_D3_slsqp_noisy_restarts"


def feasible(d, budget):
    return np.min(d) >= 0 and abs(math.fsum(d) - budget) <= FEASIBILITY_TOL


def stationarity_residual(d, gradient):
    """Return the KKT residual for a nonnegative vector with fixed sum."""
    positive_gradients = gradient[d > FEASIBILITY_TOL]
    return float(np.max(positive_gradients) - np.min(gradient))


def noisy_restart(d, gradient, budget, rng):
    # Normalize before centering to avoid overflow on the longest trajectories.
    largest_component = np.max(np.abs(gradient))
    direction = -gradient / (largest_component or 1.0)
    direction -= direction.mean()
    magnitude = math.hypot(*direction)
    if magnitude:
        direction /= magnitude
    noise = rng.standard_normal(d.size)
    noise -= noise.mean()
    noise *= NOISE_FRACTION / math.hypot(*noise)
    direction += noise
    direction /= math.hypot(*direction)
    step = RESTART_STEP_FRACTION * math.hypot(*d)
    return project_budget(d + step * direction, budget), noise


class NonfiniteGradient(Exception):
    pass


def optimize(output, iteration_limit, equal_start, linear_payoff=False, weighted_le=False,
             positive_exponents=False, run_limit=None, alternating_start=None, resume_from=None, *, preset=None):
    if preset is None:
        settings_file = LINEAR_LADDER if linear_payoff else SETTINGS
        if weighted_le and alternating_start is None:
            settings_file = WEIGHTED_LE_LADDER
        settings = json.loads(section7.saved_output(settings_file).read_text())
        if weighted_le and alternating_start is not None:
            objective_settings = json.loads(section7.saved_output(WEIGHTED_LE_LADDER).read_text())
            settings.update(weights=objective_settings["weights"], objective=objective_settings["objective"])
        cached_start = None
        if alternating_start is not None:
            start = np.resize(alternating_start, settings["m"])
            budget = float(sum(Decimal(str(value)) for value in start))
            expected_cost = starting_point_file = None
        elif equal_start is None and positive_exponents:
            baseline = json.loads(section7.saved_output(PAPER_BASELINE).read_text())
            initial = next(row for row in baseline["cases"] if row["name"] == "baseline")
            start = np.asarray(section7.BASELINE_DAMPING)
            np.testing.assert_array_equal(start, initial["damping"])
            budget = float(sum(Decimal(str(value)) for value in start))
            expected_cost = float(np.asarray(settings["weights"]) @ np.maximum(initial["rates"], 0))
            starting_point_file = PAPER_BASELINE
        elif equal_start is None:
            previous = json.loads(section7.saved_output(PREVIOUS_RUN).read_text())
            budget = previous["budget"]
            start = np.array(previous["best"]["d"])
            expected_cost = previous["best"]["cost"]
            starting_point_file = PREVIOUS_RUN
        else:
            budget = equal_start
            start = np.full(settings["m"], float(Decimal(str(budget)) / settings["m"]))
            expected_cost = starting_point_file = None
            if positive_exponents:
                ladder_files = ()
            elif linear_payoff or weighted_le:
                ladder_files = (settings_file,)
            else:
                ladder_files = (SETTINGS, REFINED_LADDER)
            for filename in ladder_files:
                ladder_path = section7.saved_output(filename)
                if not ladder_path.exists():
                    continue
                ladder = json.loads(ladder_path.read_text())
                keys = ("m", "p", "T", "h", "n_inner", "integrator", "quadrature", "initial_z", "initial_frame")
                if any(ladder[key] != settings[key] for key in keys):
                    continue
                for row in ladder["evaluations"]:
                    if row["D"] == budget and row["damping"] == start.tolist():
                        cached_start = row
                        expected_cost = row["cost"]
                        starting_point_file = filename
                        break
                if cached_start is not None:
                    break
        section7.M = settings["m"]
        section7.PHYSICAL_PARAMETERS = (*section7.PHYSICAL_PARAMETERS[:4], section7.M)
        section7.INITIAL_Z = settings["initial_z"]
        ode, x0, path, terminal = section7.create_problem(squared_payoff=None if weighted_le else not linear_payoff)
        np.testing.assert_array_equal(x0[:, 0], settings["initial_z"])
        np.testing.assert_array_equal(x0[:, 1:], settings["initial_frame"])
        grid = section7.time_grid(settings["T"])
    else:
        settings = preset
        settings_file = "section7_cases.json"
        cached_start = expected_cost = starting_point_file = None
        start = np.asarray(settings["initial_d"], dtype=float)
        budget = settings["budget"]
        weighted_le = positive_exponents = True
        ode, x0, path, terminal = section7.create_problem(
            m=settings["m"], initial_z=settings["initial_z"], initial_frame=settings["initial_frame"])
        grid = section7.time_grid(settings["T"], settings["h"])
    norm = settings["p"] * settings["T"]**(1 if linear_payoff else 2)
    integration_options = {"store_trajectory": True}
    if weighted_le:
        weights = settings["weights"]
        horizon = float(grid[-1] - grid[0])
        integration_options["path_reduce"] = section7.make_rate_reducer(grid, weights, positive=positive_exponents)
        norm = 1.0
    n_inner = settings["n_inner"]
    rng = np.random.default_rng(NOISE_SEED)
    record = dict(
        status="running", method="SLSQP with noisy restarts after failed solves",
        m=settings["m"], p=settings["p"], T=settings["T"], h=settings["h"], budget=budget,
        objective=settings["objective"], n_inner=n_inner, integrator=settings["integrator"],
        quadrature=settings["quadrature"], settings_file=settings_file, starting_point_file=starting_point_file,
        initial_d=start.tolist(), initial_cost=expected_cost, equal_start=equal_start is not None,
        ftol=FTOL, feasibility_tolerance=FEASIBILITY_TOL,
        unscaled_stationarity_tolerance=STATIONARITY_TOL, iteration_limit=iteration_limit,
        noise_seed=NOISE_SEED, noise_fraction=NOISE_FRACTION,
        restart_step_fraction=RESTART_STEP_FRACTION, total_iterations=0, solves=[],
    )
    if alternating_start is not None:
        record["alternating_start"] = list(alternating_start)
    if weighted_le:
        record["weights"] = settings["weights"]
    if positive_exponents:
        record["objective"] = "sum(c_i*max(I_i/T, 0))"
    if run_limit is not None:
        record["run_limit"] = run_limit
    checkpoint = output / "run.json"
    if checkpoint.exists():
        raise FileExistsError(checkpoint)
    costs = {}
    gradients = {}
    if cached_start is not None and cached_start["cost"] is not None:
        costs[start.tobytes()] = cached_start["cost"]
        if all(g is not None for g in cached_start["gradient"]):
            gradients[start.tobytes()] = np.array(cached_start["gradient"])

    if resume_from is not None:
        previous = json.loads(resume_from.read_text())
        if previous["status"] not in {"interrupted", "iteration_limit", "run_limit"}:
            raise ValueError("Resume requires an interrupted run or one that reached a limit")
        completed_iterations = [solve.get("iterations") for solve in previous["solves"]]
        if None in completed_iterations or sum(completed_iterations) != previous["total_iterations"]:
            raise ValueError("Resume requires a checkpoint with complete SLSQP run records")
        if iteration_limit <= previous["total_iterations"]:
            raise ValueError("The new iteration limit must exceed the completed iteration count")
        if run_limit is not None and run_limit <= len(previous["solves"]):
            raise ValueError("The new run limit must exceed the completed run count")
        for key in record.keys() - {"status", "initial_cost", "iteration_limit", "run_limit",
                                    "total_iterations", "solves"}:
            if record[key] != previous.get(key):
                raise ValueError(f"Resume settings differ for {key}")
        record.update(
            total_iterations=previous["total_iterations"], solves=previous["solves"],
            best=previous["best"], initial_cost=previous["initial_cost"],
            resumed_from=str(resume_from.resolve()), resumed_at_iteration=previous["total_iterations"],
        )
        nonfinite_proposals = previous.get("nonfinite_restart_proposals", [])
        if nonfinite_proposals:
            record["nonfinite_restart_proposals"] = nonfinite_proposals
        restart_draws = len(nonfinite_proposals)
        for solve in record["solves"]:
            restart_draws += "noise" in solve
            for row in solve["evaluations"]:
                if row["cost"] is not None:
                    costs[np.array(row["d"]).tobytes()] = row["cost"]
            for row in solve["gradients"]:
                if row["gradient"] is not None:
                    gradients[np.array(row["d"]).tobytes()] = np.array(row["gradient"])
        costs[start.tobytes()] = record["initial_cost"]
        costs[np.array(record["best"]["d"]).tobytes()] = record["best"]["cost"]
        for _ in range(restart_draws):
            rng.standard_normal(start.size)

    def forward(d):
        result, _ = ode.integrate((jnp.asarray(d), x0), path, terminal, grid, n_inner,
                                  "simpson", **integration_options)
        return float(result[-1]) / norm

    def update_best(d, value):
        best = record.get("best")
        if feasible(d, budget) and math.isfinite(value) and (best is None or value < best["cost"]):
            record["best"] = dict(d=d.tolist(), cost=value, solve=len(record["solves"]))
            print(f"Best feasible cost {value:.12g}", flush=True)

    def gradient(d):
        key = d.tobytes()
        if key not in gradients:
            result = ode.adjoint_gradient((jnp.asarray(d), x0), path, terminal, grid, n_inner,
                                          "simpson", **integration_options)
            cost = float(result[4]) / norm
            if key in costs:
                np.testing.assert_allclose(costs[key], cost, rtol=1e-12, atol=0, equal_nan=True)
            costs[key] = cost
            gradients[key] = np.asarray(result[-1][0]) / norm
            update_best(d, cost)
        return gradients[key]

    restart_origin = start.copy()
    pending_noise = None
    if resume_from is None:
        initial_gradient = gradient(start)
        initial_cost = costs[start.tobytes()]
        if expected_cost is not None:
            np.testing.assert_allclose(initial_cost, expected_cost, rtol=1e-12, atol=0)
        record["initial_cost"] = initial_cost
        update_best(start, initial_cost)
        if not np.isfinite(initial_gradient).all():
            record["status"] = "nonfinite_initial_gradient"
            record["initial_gradient_finite_components"] = int(np.isfinite(initial_gradient).sum())
            write_json(checkpoint, record)
            if not math.isfinite(initial_cost):
                raise ArithmeticError("The starting point has a nonfinite cost and gradient")
    else:
        initial_cost = record["initial_cost"]
        restart_origin = np.array(record["best"]["d"])
        write_json(checkpoint, record)
        restart_gradient = gradient(restart_origin)
        if np.isfinite(restart_gradient).all():
            start, pending_noise = noisy_restart(restart_origin, restart_gradient, budget, rng)
        else:
            record["status"] = "nonfinite_restart_gradient"
    failed_starts = 0

    while record["status"] == "running" and record["total_iterations"] < iteration_limit:
        g0 = gradient(start)
        if not np.isfinite(g0).all() or not math.isfinite(costs[start.tobytes()]):
            # The solver cannot start at this input. Use another noise draw at the same point.
            record.setdefault("nonfinite_restart_proposals", []).append(start.tolist())
            failed_starts += 1
            if failed_starts >= 5:
                record["status"] = "nonfinite_restart_proposals"
                break
            start, pending_noise = noisy_restart(restart_origin, gradient(restart_origin), budget, rng)
            write_json(checkpoint, record)
            continue
        failed_starts = 0
        scale = 1.0 / max(1.0, float(np.max(np.abs(g0))))
        remaining = iteration_limit - record["total_iterations"]
        solve = dict(start=start.tolist(), objective_scale=scale, iteration_limit=remaining,
                     evaluations=[], gradients=[], callback_costs=[])
        if pending_noise is not None:
            solve.update(restart_origin=restart_origin.tolist(), noise=pending_noise.tolist())
        record["solves"].append(solve)
        write_json(checkpoint, record)
        print(f"Solve {len(record['solves'])} | start cost {costs[start.tobytes()]:.12g} | "
              f"iterations remaining {remaining} | ftol {FTOL:g}", flush=True)

        def objective(d):
            key = d.tobytes()
            if key not in costs:
                costs[key] = forward(d)
            cost = costs[key]
            update_best(d, cost)
            solve["evaluations"].append(dict(
                d=d.tolist(), cost=cost if math.isfinite(cost) else None,
                feasible=bool(feasible(d, budget)), equality_constraint_residual=math.fsum(d)-budget,
            ))
            write_json(checkpoint, record)
            print(f"  Cost evaluation {len(solve['evaluations'])} | {cost:.12g}", flush=True)
            return cost * scale

        def jacobian(d):
            g = gradient(d)
            scaled = g * scale
            finite = bool(np.isfinite(scaled).all())
            solve["gradients"].append(dict(d=d.tolist(), gradient=g.tolist() if finite else None))
            write_json(checkpoint, record)
            if not finite:
                raise NonfiniteGradient
            return scaled

        def callback(d):
            value = costs.get(d.tobytes())
            solve["callback_costs"].append(value if value is not None and math.isfinite(value) else None)

        try:
            result = minimize(
                objective, start, jac=jacobian, method="SLSQP",
                bounds=[(0.0, None)] * start.size,
                constraints=LinearConstraint(np.ones((1, start.size)), budget, budget),
                callback=callback, options=dict(ftol=FTOL, maxiter=remaining),
            )
            consumed = int(result.nit)
            solve.update(status=int(result.status), message=str(result.message),
                         iterations=consumed, solver_success=bool(result.success), final=result.x.tolist())
            if result.success and feasible(result.x, budget):
                g = gradient(result.x)
                residual = stationarity_residual(result.x, g) if np.isfinite(g).all() else math.inf
                solve["stationarity_residual"] = residual if math.isfinite(residual) else None
                if residual <= STATIONARITY_TOL:
                    record["status"] = "converged"
        except NonfiniteGradient:
            # SciPy produces no result in this case. Count the reported major iterations.
            consumed = max(1, len(solve["callback_costs"]))
            solve.update(status="nonfinite_gradient", message="Nonfinite adjoint at an SLSQP iterate",
                         iterations=consumed, iteration_count_source="callback", solver_success=False)

        record["total_iterations"] += consumed
        write_json(checkpoint, record)
        print(f"  {solve['message']} | cumulative iterations {record['total_iterations']}", flush=True)
        if record["status"] == "converged" or record["total_iterations"] >= iteration_limit:
            break
        if run_limit is not None and len(record["solves"]) >= run_limit:
            record["status"] = "run_limit"
            break
        if consumed == 0:
            record["status"] = "solver_made_no_iterations"
            break
        restart_origin = np.array(record["best"]["d"])
        restart_gradient = gradient(restart_origin)
        if not np.isfinite(restart_gradient).all():
            record["status"] = "nonfinite_restart_gradient"
            break
        start, pending_noise = noisy_restart(restart_origin, restart_gradient, budget, rng)

    if record["status"] == "running":
        record["status"] = "iteration_limit"
    best = record["best"]
    if weighted_le:
        for label, row in (("initial", dict(d=record["initial_d"], cost=initial_cost)), ("best", best)):
            result, _ = ode.integrate((jnp.asarray(row["d"]), x0), path, terminal, grid, n_inner,
                                      "simpson", **integration_options)
            verified = float(result[-1])
            np.testing.assert_allclose(verified, row["cost"], rtol=1e-12, atol=0)
            rates = np.asarray(result[2]) / horizon
            terms = np.maximum(rates, 0) if positive_exponents else rates
            np.testing.assert_allclose(np.asarray(weights) @ terms, verified, rtol=1e-12, atol=0)
            record[f"{label}_lyapunov"] = dict(rates=rates.tolist())
            print(f"{label.capitalize()} Lyapunov exponents {rates}", flush=True)
    elif linear_payoff:
        measure = section7.full_trajectory(ode, path, terminal, grid)
        for label, row in (("initial", dict(d=record["initial_d"], cost=initial_cost)), ("best", best)):
            value, rates, qr_rates, constraint_error = measure(jnp.asarray(row["d"]), x0)
            measured_cost = float(value) / norm
            np.testing.assert_allclose(measured_cost, row["cost"], rtol=1e-12, atol=0)
            if not np.isfinite(np.r_[rates, qr_rates, constraint_error]).all():
                raise ArithmeticError(f"Nonfinite Lyapunov diagnostics at {label} point")
            record[f"{label}_lyapunov"] = dict(
                rates=np.asarray(rates).tolist(), qr_same_trajectory=np.asarray(qr_rates).tolist(),
                frame_constraint_error=float(constraint_error),
            )
            print(f"{label.capitalize()} Lyapunov exponents {np.asarray(rates)}", flush=True)
        verified = measured_cost
    else:
        verified = forward(np.array(best["d"]))
        best["root_cost"] = math.sqrt(verified)
    np.testing.assert_allclose(verified, best["cost"], rtol=1e-12, atol=0)
    record["verified_best_cost"] = verified
    if preset is not None:
        for label, damping in (("initial", record["initial_d"]), ("best", best["d"])):
            g = gradient(np.asarray(damping))
            record[f"{label}_lyapunov"]["gradient"] = g.tolist() if np.isfinite(g).all() else None
    write_json(checkpoint, record)
    print(f"{record['status']} | best {best}", flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maxiter", type=int, default=200)
    parser.add_argument("--max-runs", type=int)
    parser.add_argument("--resume-from", type=Path, metavar="RUN_JSON",
                        help="continue a completed checkpoint into a new output directory")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--equal-start", type=float, metavar="D",
                       help="use budget D and initialize every damping coefficient to D/m")
    start.add_argument("--alternating-start", type=float, nargs=2, metavar=("EVEN", "ODD"),
                       help="use m=15 and set the budget to the sum of alternating initial coefficients")
    objective = parser.add_mutually_exclusive_group()
    objective.add_argument("--linear-payoff", action="store_true",
                           help="use m=5 and the unsquared positive-part payoff")
    objective.add_argument("--weighted-le", action="store_true",
                           help="use m=5 and the weighted signed Lyapunov exponents")
    objective.add_argument("--weighted-positive-le", action="store_true",
                           help="weight the positive parts of the integrated exponents")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.maxiter < 1:
        parser.error("--maxiter must be at least 1")
    if args.max_runs is not None and args.max_runs < 1:
        parser.error("--max-runs must be at least 1")
    if args.alternating_start is not None:
        if not args.weighted_positive_le:
            parser.error("--alternating-start requires --weighted-positive-le")
        if any(not math.isfinite(value) or value < 0 for value in args.alternating_start):
            parser.error("--alternating-start requires nonnegative finite coefficients")
        if not any(args.alternating_start):
            parser.error("--alternating-start requires a positive budget")
    if (args.linear_payoff or args.weighted_le) and args.equal_start is None:
        args.equal_start = 2.0
    if args.equal_start is not None and (not math.isfinite(args.equal_start) or args.equal_start <= 0):
        parser.error("--equal-start requires a positive finite budget")
    jax.config.update("jax_enable_x64", True)
    args.output.mkdir(parents=True, exist_ok=True)
    optimize(args.output, args.maxiter, args.equal_start, args.linear_payoff,
             args.weighted_le or args.weighted_positive_le, args.weighted_positive_le, args.max_runs,
             alternating_start=args.alternating_start, resume_from=args.resume_from)


if __name__ == "__main__":
    main()
