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

| Result | Reproduction stage | Implementation | File |
| --- | --- | --- | --- |
| Table 5.1, observed step-size convergence orders | `linkage_order` | [compare_linkage_order.py](examples/constrained_dynamics/compare_linkage_order.py) | `step_size_order_table.tex` |
| Table 5.2, ring oscillator integration and gradient timings | `ring_timing_5`, `ring_timing_15`, `ring_tables` | [paper_workflows.py](scripts/paper_workflows.py) (`ring_timing`, `ring_tables`) | `adjoint_storage_timing_table.tex` |
| Table 5.3, ring oscillator damping fits | `ring_fit_a`, `ring_fit_c`, `ring_tables` | [run_ring_oscillator_section7_slsqp_restart.py](examples/lyapunov_exponents/run_ring_oscillator_section7_slsqp_restart.py), [paper_workflows.py](scripts/paper_workflows.py) (`ring_tables`) | `selected_fit_table.tex` |
| Table 6.1, Neural IPCA adjoint accuracy in windows 1, 16, and 31 | `ipca_panel`, `ipca_windows` | [neural_ipca_expanding_windows.ipynb](examples/neural_ipca/neural_ipca_expanding_windows.ipynb) (`adjoint_accuracy_table`) | `neural_ipca_adjoint_accuracy_table.tex` |
| Table SM1.1, ambient and projected adjoints for the diagonal line | `ambient_adjoint_example` | [paper_workflows.py](scripts/paper_workflows.py) (`ambient_adjoint_example`) | `ambient_adjoint_comparison_table.tex`, `ambient_adjoint_example.json` |
| Table SM2.1, linkage adjoint accuracy and grid feasibility | `linkage_accuracy` | [compare_linkage_adjoint.py](examples/constrained_dynamics/compare_linkage_adjoint.py) | `linkage_adjoint_accuracy_table.tex` |
| Table SM2.2, ambient and constrained RK4 comparison | `linkage_baselines` | [compare_linkage_baselines.py](examples/constrained_dynamics/compare_linkage_baselines.py), [paper_workflows.py](scripts/paper_workflows.py) (`linkage_baselines`) | `linkage_baseline_comparison_table.tex` |
| Table SM2.3, transpose-solve tolerance | `linkage_baselines` | [compare_linkage_baselines.py](examples/constrained_dynamics/compare_linkage_baselines.py), [paper_workflows.py](scripts/paper_workflows.py) (`linkage_baselines`) | `linkage_transpose_tolerance_table.tex` |
| Table SM3.1, damping optimization restart histories | `ring_fit_a`, `ring_fit_c`, `ring_tables` | [run_ring_oscillator_section7_slsqp_restart.py](examples/lyapunov_exponents/run_ring_oscillator_section7_slsqp_restart.py), [paper_workflows.py](scripts/paper_workflows.py) (`ring_tables`) | `ring_restart_history_table.tex` |
| Supplementary step-size convergence | `linkage_order` | [compare_linkage_order.py](examples/constrained_dynamics/compare_linkage_order.py) | `step_size_convergence.pdf`, `step_size_convergence_figure.tex` |
| Supplementary gradient timing comparison | `ring_timing_5`, `ring_timing_15`, `ring_tables` | [plot_adjoint_scaling.py](examples/lyapunov_exponents/plot_adjoint_scaling.py), [paper_workflows.py](scripts/paper_workflows.py) (`ring_tables`) | `adjoint_scaling.pdf`, `adjoint_scaling_figure.tex` |
| Linkage landing figures and training convergence | `linkage_5`, `linkage_20` | [fit_linkage.py](examples/constrained_dynamics/fit_linkage.py), [linkage_animation.py](examples/constrained_dynamics/linkage_animation.py) | `linkage_5_trajectory.pdf`, `linkage_20_snapshots.pdf`, `constrained_dyn_5.pdf`, `constrained_dyn_20.pdf` |
| First-window Neural IPCA convergence | `ipca_panel`, `ipca_first_period` | [neural_ipca_one_period.ipynb](examples/neural_ipca/neural_ipca_one_period.ipynb) | `training_progress_first_period_detail.pdf` |
| Expanding-window R² summary and plot | `ipca_panel`, `ipca_windows` | [neural_ipca_expanding_windows.ipynb](examples/neural_ipca/neural_ipca_expanding_windows.ipynb), [paper_workflows.py](scripts/paper_workflows.py) (`ipca_windows`) | `neural_ipca_r2_summary.tex`, `r2_by_window.pdf` |
| Large synthetic Neural IPCA gradient accuracy and convergence | `ipca_large` | [neural_ipca_synthetic_large.ipynb](examples/neural_ipca/neural_ipca_synthetic_large.ipynb) | `neural_ipca_large_adjoint_jvp_error_table.tex`, `neural_ipca_large_convergence.pdf` |

The reproduction runner executes the stages in dependency order and records
all results in the stage directories under `output/paper/`. The stages
`ring_tables` and `ipca_windows` read results from earlier stages. The
`ipca_panel` stage generates synthetic return panels with
[generate_neural_ipca_data.py](examples/neural_ipca/generate_neural_ipca_data.py).

To run an individual stage, create its output directory and invoke
`paper_workflows.py` from the repository root. For example, the SM1.1
experiment can be run independently with

```bash
mkdir -p output/sm1_check
PYTHONPATH=. JAX_PLATFORMS=cpu MPLBACKEND=Agg python scripts/paper_workflows.py \
    ambient_adjoint_example output/sm1_check output/paper full
```

The four arguments are the stage name, its output directory, the full run
root (for stages that read previous results), and `smoke` or `full` mode.

For the large synthetic experiment, the 24-period row of the accuracy table
uses the training horizon. The `Fit time` line in
`output/paper/ipca_large/stage.log` records the wall time for the 100 Adam updates.

## Examples

| Example | What it shows |
| --- | --- |
| [Constrained dynamics](examples/constrained_dynamics/README.md) | Fit controls for a circular linkage to land at a target and compare discrete adjoints with forward-mode differentiation. |
| [Lyapunov exponents](examples/lyapunov_exponents/README.md) | Optimize ring oscillator damping and compare gradient accuracy and timings. |
| [Neural IPCA](examples/neural_ipca/README.md) | Simulate return statistics, fit a neural ODE in expanding windows, and check gradients on a large synthetic panel. |

Before opening the first-window or expanding-window Neural IPCA notebooks,
generate the simulated panel from the saved model and characteristic data.

```bash
JAX_PLATFORMS=cpu PYTHONPATH=. python examples/neural_ipca/generate_neural_ipca_data.py \
  --load-checkpoint output/neural_ipca/reports/alp_gen.msgpack \
  --noise-std 0.02615091038497827 --seed 0 \
  --output-dir output/neural_ipca/simulated_gaussian
```

Both notebooks read the simulated return statistics from
`output/neural_ipca/simulated_gaussian/`. The generator requires a new output
directory. See the [Neural IPCA README](examples/neural_ipca/README.md#generate-the-simulated-panel)
for the required inputs and how to use a different directory.

The command-line runner executes without a Jupyter server. For interactive
notebooks, install JupyterLab in the same environment and launch it from the
repository root.

```bash
python -m pip install -r requirements-notebooks.txt
JAX_PLATFORMS=cpu PYTHONPATH="$PWD" python -m jupyterlab
```

## Documentation

The [online documentation](https://dnguyend.github.io/jmode/) covers the core
solvers, manifolds, models, and utilities. From the repository root, use the
library's Python environment to build a local copy of the
[library reference](docs/index.md).

```bash
python -m pip install -r requirements-docs.txt
python -m sphinx -W -b html docs docs/_build/html
```

Open `docs/_build/html/index.html` in your browser.

The [documentation workflow](.github/workflows/docs.yml) rebuilds and
publishes the Sphinx site on each push to `main`. To enable publishing, select
**GitHub Actions** under the Pages publishing source in the repository
settings. A manual rebuild is also available through the **Documentation**
workflow in the Actions tab.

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
