"""Compare Stiefel and Benettin QR rates at saved ring oscillator damping vectors."""

import argparse
import csv
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from examples.lyapunov_exponents import run_ring_oscillator_section7 as section7
from jmode.core.parametrized_ode import StepConvergenceError
from jmode.core.quadrature import integration_weights
from tests.benettin_qr import rk4_tangent


BLOCK_STEPS = 40000


def read_json(path):
    return json.loads(path.read_text())


def measure_spectrum(preset, damping, frame, horizons, *, compare_qr=False):
    """Integrate one path and retain only the current state and payoff sums."""
    h = preset["h"]
    stops = {round(T / h): T for T in horizons}
    if any(stop < 2 or stop % 2 or not math.isclose(stop * h, T) for stop, T in stops.items()):
        raise ValueError("Each report horizon needs an even number of steps on the Simpson grid")
    times = section7.time_grid(max(horizons), h)
    weights = integration_weights(len(times) - 1, times[0], times[-1], preset["quadrature"])
    ode, x0, path, _ = section7.create_problem(
        m=preset["m"], initial_z=preset["initial_z"], initial_frame=frame)
    damping = jnp.asarray(damping)
    params = (damping, x0)
    forward = (x0, x0, ode.initialize_mu(), weights[0] * path(times[0], x0, params),
               ode._initial_forward_status(times[0], x0, None))
    qr = (jnp.asarray(frame), jnp.zeros(frame.shape[1], dtype=x0.dtype)) if compare_qr else None

    @jax.jit
    def scan_block(carry, indices, lower, upper, quadrature_weights):
        def step(carry, node):
            forward, qr = carry
            index, t0, t1, weight = node
            if compare_qr:
                q, log_diagonal = qr
                z = forward[1][:, 0]
                _, trial = rk4_tangent(z, q, damping, t1 - t0, ode.a, ode.b, ode.omega, ode.sigma)
                q, triangular = jnp.linalg.qr(trial)
                qr = (q, log_diagonal + jnp.log(jnp.abs(jnp.diag(triangular))))
            accepted = ode._grid_step(index, t0, t1, forward, params, preset["n_inner"], path, weight)
            return (accepted, qr), None

        return jax.lax.scan(step, carry, (indices, lower, upper, quadrature_weights))[0]

    carry = (forward, qr)
    start, results = 0, {}
    failure = None
    for target, horizon in sorted(stops.items()):
        key = f"{horizon:g}"
        if failure is None:
            try:
                while start < target:
                    stop = min(start + BLOCK_STEPS, target)
                    carry = scan_block(carry, jnp.arange(start + 1, stop + 1, dtype=jnp.int32),
                                       times[start:stop], times[start + 1:stop + 1], weights[start + 1:stop + 1])
                    carry[0][-1].raise_if_failed()
                    start = stop
                forward, qr = carry
                # An even interior node has weight 2h/3. A prefix ends with weight h/3.
                end_correction = (weights[target] - weights[-1]) * path(times[target], forward[1], params)
                rates = np.asarray((forward[3] - end_correction) / horizon)
                if not np.isfinite(rates).all():
                    raise FloatingPointError(f"Nonfinite Stiefel rates at T={horizon:g}")
            except (StepConvergenceError, FloatingPointError) as error:
                failure = str(error)
        if failure is not None:
            results[key] = dict(T=horizon, error=failure)
            print(f"p={frame.shape[1]} | T={horizon:g} | {failure}", flush=True)
            continue
        order = np.argsort(-rates, kind="stable")
        row = dict(T=horizon, rates_frame_order=rates.tolist(), rates_descending=rates[order].tolist(),
                   ranked_frame_columns=(order + 1).tolist(),
                   final_orthogonality_residual=float(forward[-1].constraint_residual))
        if compare_qr:
            qr_rates = np.asarray(qr[1] / horizon)
            if np.isfinite(qr_rates).all():
                row["qr_rates_frame_order"] = qr_rates.tolist()
            else:
                row["qr_error"] = f"Nonfinite Benettin QR rates at T={horizon:g}"
        results[key] = row
        print(f"p={frame.shape[1]} | T={horizon:g} | leading rate {rates[order[0]]:.8g}", flush=True)
    return results


def load_fitted_spectrum(path, preset, damping, horizons):
    saved = read_json(path)
    if saved["status"] != "complete":
        raise ValueError(f"{path} needs a completed full-frame run")
    for key in ("m", "h", "n_inner", "integrator", "quadrature"):
        if saved[key] != preset[key]:
            raise ValueError(f"{path} uses a different {key}")
    np.testing.assert_array_equal(saved["damping"], damping)
    np.testing.assert_array_equal(saved["initial_state"], preset["initial_z"])
    frame = np.asarray(saved["initial_frame"])
    size = 2 * preset["m"] + 2
    if frame.shape != (size, size):
        raise ValueError(f"{path} needs all {size} frame columns")
    np.testing.assert_array_equal(frame[:, :preset["p"]], preset["initial_frame"])
    np.testing.assert_allclose(frame.T @ frame, np.eye(size), atol=1e-12, rtol=0)
    results = {f"{T:g}": saved["evaluations"][f"{T:g}"] for T in horizons}
    for key, row in results.items():
        rates = np.asarray(row["rates_frame_order"])
        if row["T"] != float(key) or rates.shape != (size,) or not np.isfinite(rates).all():
            raise ValueError(f"Invalid full-frame spectrum at T={key} in {path}")
        order = np.argsort(-rates, kind="stable")
        np.testing.assert_array_equal(row["ranked_frame_columns"], order + 1)
        np.testing.assert_array_equal(row["rates_descending"], rates[order])
    print(f"Using the verified full-frame inputs in {path}", flush=True)
    return frame, results


def write_report(out, report):
    preset, results = report["preset"], report["results"]
    p, m, T, budget = (preset[key] for key in ("p", "m", "T", "budget"))
    n = 2 * m + 2
    key = f"{T:g}"
    text = [
        "# Ring oscillator spectrum check", "",
        f"The fit uses {p} Stiefel columns at m={m}, D={budget:g}, T={T:g}, and h={preset['h']:g}. "
        "The report uses the full-precision damping in run.json.",
        "",
        "The Benettin check propagates the tangent frame with RK4 along the oscillator states "
        "from the Stiefel integration and reorthonormalizes at every step. "
        "The full-frame Stiefel calculation starts with the same oscillator state and retains "
        "the original frame columns when completing the basis.",
        "",
        f"## Comparison at T={T:g}", "",
        "| Damping | Max abs. difference from saved fit rates | Max abs. difference from Benettin QR | "
        "Max abs. difference in original full-frame columns |",
        "| --- | ---: | ---: | ---: |",
    ]
    qr_errors, diagnostics = [], []
    for name, point in results.items():
        fit, full = point["fit_frame"], point["full_frame"][key]
        replay_error, qr_error, full_error = "—", "—", "—"
        if "error" in fit:
            diagnostics.append(f"{name} {p}-column frame at T={T:g}. {fit['error']}")
        else:
            rates = np.asarray(fit["rates_frame_order"])
            replay_error = f"{np.max(np.abs(rates - point['saved_fit_rates'])):.3g}"
            if "qr_rates_frame_order" in fit:
                discrepancy = np.max(np.abs(rates - fit["qr_rates_frame_order"]))
                qr_errors.append(discrepancy)
                qr_error = f"{discrepancy:.3g}"
            else:
                diagnostics.append(f"{name} damping. {fit['qr_error']}")
            if "rates_frame_order" in full:
                full_error = f"{np.max(np.abs(rates - full['rates_frame_order'][:p])):.3g}"
        text.append(f"| {name} | {replay_error} | {qr_error} | {full_error} |")

    text += [
        "", f"## Full {n}-column Stiefel spectra", "",
        f"| Damping | T | Leading rate | T × leading rate | Leading {p} columns | "
        f"Largest rate in columns {p + 1}–{n} | Final orthogonality residual |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    with (out / "spectrum.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("damping", "T", "rank", "frame_column", "LE"))
        for name, point in results.items():
            for row in point["full_frame"].values():
                horizon = row["T"]
                if "error" in row:
                    text.append(f"| {name} | {horizon:g} | — | — | — | — | — |")
                    diagnostics.append(f"{name} full frame at T={horizon:g}. {row['error']}")
                    continue
                leading = row["rates_descending"][0]
                order = row["ranked_frame_columns"]
                columns = ", ".join(map(str, order[:p]))
                omitted = f"{max(row['rates_frame_order'][p:]):.6g}" if p < n else "—"
                text.append(f"| {name} | {horizon:g} | {leading:.6g} | {horizon * leading:.6g} | "
                            f"{columns} | {omitted} | {row['final_orthogonality_residual']:.3g} |")
                for rank, column in enumerate(order, 1):
                    writer.writerow((name, horizon, rank, column, row["rates_frame_order"][column - 1]))
    if diagnostics:
        text += ["", "## Numerical diagnostics", "", *(f"- {message}" for message in diagnostics)]
    text += ["", "The horizon rows for each damping vector are finite-time estimates along one trajectory.",
             "See spectrum.csv for all ranks and report.json for the exact inputs and rate vectors.", ""]
    (out / "report.md").write_text("\n".join(text), encoding="utf-8")
    section7.write_json(out / "report.json", report)

    if len(qr_errors) == len(results):
        coefficient, exponent = f"{max(qr_errors):.2e}".split("e")
        error_tex = rf"{coefficient}\times10^{{{int(exponent)}}}"
        comparison = (rf"At $T={T:g}$, the maximum absolute difference between Stiefel and Benettin QR rates "
                      rf"on the same oscillator trajectory was approximately \({error_tex}\) "
                      rf"across the initial and fitted damping vectors. ")
    else:
        comparison = ""
    (out / "footnote.tex").write_text(
        comparison + f"See the accompanying {n}-column Stiefel spectrum report for the horizon checks.\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="directory containing run.json")
    parser.add_argument("--case", choices="abc", help="checked-in preset for older runs without preset.json")
    parser.add_argument("--output", type=Path, help="report directory (default RUN/spectrum_report)")
    parser.add_argument("--horizons", type=float, nargs="+", default=[8000.0, 16000.0],
                        help="additional fitted horizons on the even-step Simpson grid")
    parser.add_argument("--fitted-spectrum", type=Path, help="reuse a full-frame JSON for the exact fitted vector")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    preset_path = args.run / "preset.json"
    if preset_path.is_file():
        preset = read_json(preset_path)
    elif args.case is not None:
        cases = read_json(Path(__file__).with_name("section7_cases.json"))
        preset = next(case for case in cases if case["label"] == args.case)
    else:
        parser.error("Supply --case for a run without preset.json")
    run = read_json(args.run / "run.json")
    if "verified_best_cost" not in run:
        parser.error("Choose a run with verified fitted results")
    for key in ("m", "p", "T", "h", "n_inner", "integrator", "quadrature", "budget", "initial_d", "weights"):
        if run[key] != preset[key]:
            parser.error(f"The run and preset specify different {key} values")
    if preset["integrator"] != "RK4" or preset["quadrature"] != "simpson":
        parser.error("The report uses the RK4 ring problem with Simpson quadrature")
    horizons = sorted({preset["T"], *args.horizons})
    if not all(math.isfinite(T) and T > 0 for T in horizons):
        parser.error("The horizons must be positive and finite")

    p = preset["p"]
    original_frame = np.asarray(preset["initial_frame"])
    full_frame = np.linalg.qr(original_frame, mode="complete")[0]
    full_frame[:, :p] = original_frame
    np.testing.assert_allclose(full_frame.T @ full_frame, np.eye(full_frame.shape[1]), atol=1e-12, rtol=0)
    fitted = run["best"]["d"]
    if args.fitted_spectrum is not None:
        full_frame, fitted_full = load_fitted_spectrum(args.fitted_spectrum, preset, fitted, horizons)
    else:
        fitted_full = None

    T = preset["T"]
    key = f"{T:g}"
    results = {}
    for label, damping, saved_rates in (
        ("Initial", run["initial_d"], run["initial_lyapunov"]["rates"]),
        ("Fitted", fitted, run["best_lyapunov"]["rates"]),
    ):
        print(f"{label} damping", flush=True)
        fit_frame = measure_spectrum(preset, damping, original_frame, [T], compare_qr=True)[key]
        if label == "Initial":
            full = measure_spectrum(preset, damping, full_frame, [T])
        else:
            full = fitted_full if fitted_full is not None else measure_spectrum(preset, damping, full_frame, horizons)
        results[label] = dict(damping=damping, saved_fit_rates=saved_rates,
                              fit_frame=fit_frame, full_frame=full)

    out = args.output if args.output is not None else args.run / "spectrum_report"
    out.mkdir(parents=True, exist_ok=True)
    write_report(out, dict(preset=preset, source_run=str(args.run / "run.json"),
                           source_fitted_spectrum=str(args.fitted_spectrum) if args.fitted_spectrum else None,
                           jax_version=jax.__version__, backend=jax.default_backend(),
                           full_frame=full_frame.tolist(), results=results))
    print(out / "report.md")


if __name__ == "__main__":
    main()
