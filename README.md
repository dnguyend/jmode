# JMODE

JMODE solves ordinary differential equations on embedded manifolds and computes
discrete adjoint gradients. This repository accompanies *Sensitivity Analysis
of Ordinary Differential Equations on Embedded Manifolds* by Du Nguyen and
Panos Parpas.

![A 20-node circular linkage lands at a target as its RMS speed and distance to the target decrease.](examples/constrained_dynamics/linkage_landing_demo.gif)

The [Constrained Dynamics notebook](examples/constrained_dynamics/ConstrainedDynamics.ipynb)
fits the controls and replays the landing.

## Install

From the repository root, create a Conda environment and install the
requirements. The examples were tested with Python 3.14.

```bash
conda create -n jmode-paper python=3.14 pip
conda activate jmode-paper
python -m pip install -r requirements.txt
```

The paper runner loads JMODE from the checkout. For custom scripts, add the
repository root to `PYTHONPATH`.

## Reproduce the paper

Install the dependencies for the command-line examples in the same environment.

```bash
python -m pip install -r requirements-examples.txt
```

Start with a smoke test. It exercises every workflow on smaller cases or
with fewer iterations and writes to `output/paper_smoke/`.

```bash
python scripts/reproduce_paper.py --smoke
```

Run the paper-scale experiments on JAX's CPU backend in double precision.

```bash
python scripts/reproduce_paper.py --full
```

The full run can take hours. It writes the main paper and supplementary PDF
figures and LaTeX tables to `output/paper/paper_files/`. Each stage has a directory under `output/paper/`
with its numerical results and `stage.log`. The run's `manifest.json` records
the stage status, software versions, and a fingerprint of the code and inputs.

To continue an interrupted full run, use the same checkout, inputs, and
environment.

```bash
python scripts/reproduce_paper.py --full --resume
```

Use `--output-dir PATH` to select a different destination and pass the same
path when resuming. The runner reuses completed stages, linkage accuracy
cases, and IPCA expanding windows. An interrupted SLSQP stage starts again
from its initial damping vector and leaves the partial history under
`.work/`.

Fitted values can vary across numerical environments. LAPACK builds can
produce different simulated IPCA draws from the same seed, and wall times
depend on the CPU. The reported ring-oscillator timings used two logical CPUs,
while the large synthetic IPCA experiment used 24. The runner records CPU
affinity and package versions with its measurements.

### Find the paper outputs

The filenames below are relative to `output/paper/paper_files/`.

| Result | File |
| --- | --- |
| Table 5.1, ring oscillator integration and gradient timings | `adjoint_storage_timing_table.tex` |
| Table 5.2, ring oscillator damping fits | `selected_fit_table.tex` |
| Table 6.1, Neural IPCA adjoint accuracy in windows 1, 16, and 31 | `neural_ipca_adjoint_accuracy_table.tex` |
| Table SM1.1, ambient and projected adjoints for the diagonal line | `ambient_adjoint_comparison_table.tex`, `ambient_adjoint_example.json` |
| Table SM2.1, linkage adjoint accuracy and grid feasibility | `linkage_adjoint_accuracy_table.tex` |
| Table SM2.2, observed step-size convergence orders | `step_size_order_table.tex` |
| Table SM2.3, ambient and constrained RK4 comparison | `linkage_baseline_comparison_table.tex` |
| Table SM2.4, transpose-solve tolerance | `linkage_transpose_tolerance_table.tex` |
| Table SM3.1, damping optimization restart histories | `ring_restart_history_table.tex` |
| Supplementary step-size convergence | `step_size_convergence.pdf`, `step_size_convergence_figure.tex` |
| Supplementary gradient timing comparison | `adjoint_scaling.pdf`, `adjoint_scaling_figure.tex` |
| Linkage landing figures and training convergence | `linkage_5_trajectory.pdf`, `linkage_20_snapshots.pdf`, `constrained_dyn_5.pdf`, `constrained_dyn_20.pdf` |
| First-window Neural IPCA convergence | `training_progress_first_period_detail.pdf` |
| Expanding-window R² summary and plot | `neural_ipca_r2_summary.tex`, `r2_by_window.pdf` |
| Large synthetic Neural IPCA gradient accuracy and convergence | `neural_ipca_large_adjoint_jvp_error_table.tex`, `neural_ipca_large_convergence.pdf` |

For the large synthetic experiment, the 24-period row of the accuracy table
uses the training horizon. The `Fit time` line in
`output/paper/ipca_large/stage.log` records the wall time for the 100 Adam updates.

## Examples

| Example | What it shows |
| --- | --- |
| [Constrained dynamics](examples/constrained_dynamics/README.md) | Fit controls for a circular linkage to land at a target and compare discrete adjoints with forward-mode differentiation. |
| [Lyapunov exponents](examples/lyapunov_exponents/README.md) | Optimize ring oscillator damping and compare gradient accuracy and timings. |
| [Neural IPCA](examples/neural_ipca/README.md) | Simulate return statistics, fit a neural ODE in expanding windows, and check gradients on a large synthetic panel. |

The command-line runner executes without a Jupyter server. For interactive
notebooks, install JupyterLab in the same environment and launch it from the
repository root.

```bash
python -m pip install -r requirements-notebooks.txt
JAX_PLATFORMS=cpu PYTHONPATH="$PWD" python -m jupyterlab
```

## Build the API documentation

From the repository root, use the library's Python environment to build the
[library reference](docs/index.md) for the core solvers, manifolds, models,
and utilities.

```bash
python -m pip install -r requirements-docs.txt
python -m sphinx -W -b html docs docs/_build/html
```

Open `docs/_build/html/index.html` in your browser.

## Run the regression tests

The regression suite uses `unittest` and runs with the library requirements
from `requirements.txt`.

```bash
JAX_PLATFORMS=cpu PYTHONPATH="$PWD" python -m unittest discover -s tests
```

## Citation and license

Cite Du Nguyen and Panos Parpas, *Sensitivity Analysis of Ordinary
Differential Equations on Embedded Manifolds*. Include the repository release
tag or commit used for the numerical results. The code is available under the
[Apache License 2.0](LICENSE).
