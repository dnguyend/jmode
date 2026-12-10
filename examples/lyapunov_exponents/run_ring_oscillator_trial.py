"""Start or resume the full-horizon ring oscillator damping trial."""

import argparse
import json
import math
from pathlib import Path

import jax

from examples.lyapunov_exponents.run_ring_oscillator_section7 import write_json
from examples.lyapunov_exponents.run_ring_oscillator_section7_slsqp_restart import optimize


CASES = Path(__file__).with_name("section7_cases.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="directory for the trial results")
    initial = parser.add_mutually_exclusive_group()
    initial.add_argument("--budget", type=float, help="equal-damping budget for m=15 (default 3.2)")
    initial.add_argument("--preset", type=Path, help="use the exact settings in this preset JSON")
    parser.add_argument("--resume-from", type=Path, metavar="RUN_JSON",
                        help="resume a completed checkpoint into a new output directory")
    parser.add_argument("--max-runs", type=int, default=5, help="cumulative SLSQP run limit (default 5)")
    parser.add_argument("--maxiter", type=int, default=200, help="cumulative major iteration limit")
    args = parser.parse_args()
    if args.max_runs < 1 or args.maxiter < 1:
        parser.error("The run and iteration limits must be positive")
    if args.resume_from is not None and args.budget is not None:
        parser.error("Resume uses the saved damping budget")

    preset_path = args.preset
    if args.resume_from is not None and preset_path is None:
        preset_path = args.resume_from.with_name("preset.json")
    if preset_path is not None:
        preset = json.loads(preset_path.read_text())
    else:
        preset = next(case for case in json.loads(CASES.read_text()) if case["label"] == "c")
        if args.budget is not None:
            budget = args.budget
            if not math.isfinite(budget) or budget <= 0:
                parser.error("The damping budget must be positive and finite")
            preset.update(budget=budget, initial_d=[budget / preset["m"]] * preset["m"])

    if (args.output / "run.json").exists():
        parser.error("Choose a new output directory for the trial")
    previous = json.loads(args.resume_from.read_text()) if args.resume_from is not None else None
    equal_start = len(set(preset["initial_d"])) == 1 if previous is None else previous["equal_start"]
    preset.update(iteration_limit=args.maxiter, run_limit=args.max_runs)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "preset.json", preset)

    jax.config.update("jax_enable_x64", True)
    print(f"m={preset['m']} | D={preset['budget']:g} | T={preset['T']:g} | h={preset['h']:g}", flush=True)
    optimize(args.output, args.maxiter, preset["budget"] if equal_start else None,
             run_limit=args.max_runs, resume_from=args.resume_from, preset=preset)


if __name__ == "__main__":
    main()
