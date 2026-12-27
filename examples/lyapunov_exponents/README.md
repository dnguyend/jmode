# Ring oscillator damping

This example integrates an orthonormal frame on the Stiefel manifold along
the state of the ring oscillator from Section 7 of Bridges and Reich’s paper.
SLSQP uses the discrete adjoint gradient to choose nonnegative damping
coefficients with a fixed sum `D`. The objective is the weighted sum of the
positive finite-time Lyapunov exponents, with weights `(0.85, 0.05, 0.05, 0.05)`.

## Reproduce the paper cases

Run from the repository root.

```bash
python scripts/reproduce_paper.py --full
```

[section7_cases.json](section7_cases.json) records the initial oscillator
states, frames, damping vectors, and SLSQP settings. The cases use four
exponents, RK4, Simpson quadrature, a horizon of 4000, and a step size
of 0.01.

| Case | Ring size `m` | Total damping `D` | Starting damping |
| --- | ---: | ---: | --- |
| (a) | 5 | 0.2 | Equal damping |
| (c) | 15 | 3.2 | Equal damping |

The system has `m` oscillators in the ring and one driver. Case (a) caps
total SLSQP iterations at 100. The reported case (a) resumed after iteration
4 and reached the cap in four runs. Case (c) has a limit of four SLSQP runs
and 20 total iterations. The reported fit used 17 iterations in four runs.
The reproduction command starts both cases at their preset initial points.
The earlier case (b), with `m=5` and `D=0.0525`, remains available in the presets
for standalone trials.

Find `selected_fit_table.tex`, the two convergence plots, the supplementary
`ring_restart_history_table.tex`, `adjoint_storage_timing_table.tex`, and
`adjoint_scaling.pdf` in `output/paper/paper_files/`. The timing
table compares forward integration, batched forward-mode JVPs, and adjoints
with full storage and checkpointing. It measures CPU wall time after JIT
warm-up at equal damping for `(m, D) = (5, 0.2)` and `(15, 3.0)`.
Each fit directory contains `run.json` and its exact `preset.json`.
`output/paper/ring_tables/selected_fit_summary.json` contains the full-precision
initial and fitted damping vectors, rates, costs, and gradient norms.

## Run case (c) on its own

The command below starts the paper's fit at equal damping for `D=3.2`.

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 python -m examples.lyapunov_exponents.run_ring_oscillator_trial \
    --output output/ring_D3p2 --max-runs 4 --maxiter 20
```

To resume an earlier trial, copy its `run.json` and `preset.json` into the
same directory and pass the source `run.json` with `--resume-from`. Choose
a new `--output` directory. Set `--max-runs` and `--maxiter` above the counts
already completed. Both limits are cumulative.

## Check the Lyapunov spectra

From the repository root, use a completed paper output directory.

```bash
for case in a c; do
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 python -m examples.lyapunov_exponents.report_ring_oscillator_spectrum \
        --run "output/paper/ring_fit_${case}" --case "$case"
done
```

The report replays the initial and fitted damping vectors at `T=4000` and
compares the Stiefel rates to Benettin QR along the same oscillator path.
It also integrates a full Stiefel frame, including checks at `T=8000` and
`T=16000` along one path per fitted vector. The reports keep completed
horizons and record any numerical failure. Each `spectrum_report/` contains
the Markdown report, the ranked spectra in CSV, the exact inputs and rates
in JSON, and a LaTeX footnote. Pass the trial directory to `--run` to check
a standalone fit. For older runs, `--case` supplies the checked-in preset
when the fit directory contains only `run.json`.

[run_ring_oscillator_section7.py](run_ring_oscillator_section7.py) defines the
ODE setup and objective. [run_ring_oscillator_section7_slsqp_restart.py](run_ring_oscillator_section7_slsqp_restart.py)
runs the constrained fits.
