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

The full run can take hours. It writes PDF figures and LaTeX table fragments
to `output/paper/paper_files/`. Each stage has a directory under `output/paper/`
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
depend on the CPU.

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
