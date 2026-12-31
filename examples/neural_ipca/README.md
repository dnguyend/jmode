# Neural IPCA

The Neural IPCA examples use a neural ODE to model how factor loadings and
factor returns evolve. The simulated-panel notebooks fit and forecast from
the same monthly return statistics.
[neural_ipca_synthetic_large.ipynb](neural_ipca_synthetic_large.ipynb)
generates its own panel and checks gradient accuracy at a larger scale.

## Generate the simulated panel

The checkout includes these inputs under `output/neural_ipca/`.

| File | Contents |
| --- | --- |
| `ipca_panels_ZZ.npy` | Monthly characteristic Gram matrices |
| `ipca_panels_n_inss.npy` | Cumulative observation counts |
| `ipca_panels_month_years.npy` | Month labels |
| `reports/alp_gen.msgpack` | Generating model parameters |

From the repository root, run the generator once before opening the two
simulated-panel notebooks.

```bash
JAX_PLATFORMS=cpu PYTHONPATH=. python examples/neural_ipca/generate_neural_ipca_data.py \
  --load-checkpoint output/neural_ipca/reports/alp_gen.msgpack \
  --noise-std 0.02615091038497827 --seed 0 \
  --output-dir output/neural_ipca/simulated_gaussian
```

The script creates the directory and writes `ipca_panels_RR.npy` and
`ipca_panels_ZR.npy` there. Both notebooks use this directory by default and
can then run in either order. Choose a fresh `--output-dir` for another
simulation, and set `PANEL_PREFIX` in the notebook settings to that directory
followed by `ipca_panels`. Different LAPACK builds can choose different
eigenvector signs for `ZZ`, which can change the draw from the same seed.

## Run the notebooks

Start JupyterLab as described in the [repository README](../../README.md).

| Notebook | Fit and outputs |
| --- | --- |
| [First window](neural_ipca_one_period.ipynb) | Fits the first 276 months and evaluates the next 12. Saves the scores and the paper convergence figure under `reports/one_period/`. |
| [Expanding windows](neural_ipca_expanding_windows.ipynb) | Adds 12 months per window and warm-starts from the previous fit. Saves in-sample and held-out scores and the JVP accuracy table under `reports/expanding_windows/`. |
| [Large synthetic example](neural_ipca_synthetic_large.ipynb) | Uses 3,000 instruments per period, 1,000 characteristics, and 50 factors. Saves the convergence plot, scores, and JVP accuracy table under `reports/synthetic_3000_1000_50/`. |

All notebook output paths above are relative to `output/neural_ipca/`. For
a shorter expanding-window demo, set `max_windows = 1` in its settings cell.
The expanding-window fit uses `n_inner = 10`, and the large synthetic
example uses `n_inner = 20`. If an implicit solve stops above its tolerance,
the reported step and residual help diagnose whether to raise that cap.

To run all three examples from the terminal, use
`python scripts/reproduce_paper.py --full` from the repository root. The
runner generates its panel inside the run directory and collects the figures
and LaTeX tables in `output/paper/paper_files/`.
