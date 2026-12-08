# Neural IPCA

## Recreate the paper's simulated panel

The fitting notebooks use simulated return statistics. To regenerate them, use the saved `alp_gen` checkpoint, `ipca_panels_ZZ.npy`, and `ipca_panels_n_inss.npy`. The command below uses the calibrated Gaussian standard deviation and seed from the paper run.

```bash
PYTHONPATH=. JAX_PLATFORMS=cpu python examples/neural_ipca/generate_neural_ipca_data.py \
  --load-checkpoint output/neural_ipca/reports/alp_gen.msgpack \
  --noise-std 0.02615091038497827 --seed 0 \
  --output-dir output/neural_ipca/reports/gaussian_noise_0.15_seed_0
```

Run this from the repository root with a fresh destination directory. It writes `ipca_panels_RR.npy` and `ipca_panels_ZR.npy` where both fitting notebooks expect them. The expanding-window notebook also uses `ipca_panels_month_years.npy` to look up dates.

The notebook environment reproduced the saved draws to floating-point precision with Python 3.14.10, JAX 0.12.1 on CPU, and NumPy 2.5.5 linked to OpenBLAS 0.3.34.237.2. Other LAPACK builds can choose different eigenvector signs for `ZZ` and produce a different draw with the same seed and noise scale.

## Fit a generator from observed data

`generate_neural_ipca_data.py` fits `alp_gen` over the full history, estimates the pooled Gaussian residual standard deviation, and generates synthetic `ZR` and `RR` statistics. It can save the fitted parameters as a `.msgpack` checkpoint. The script and notebooks share the loss, scoring, and initialization functions in `neural_ipca_fit.py`.

The default inputs are `ipca_panels_RR.npy`, `ipca_panels_ZR.npy`, `ipca_panels_ZZ.npy`, and `ipca_panels_n_inss.npy` under `output/neural_ipca/`. Use `--input-prefix` to read files from another location. `n_inss` contains the cumulative row counts by month.

Use `generate_neural_ipca_data.ipynb` with the observed data to fit a generator. In a fresh report directory it fits for 1,000 Adam updates at a learning rate of 0.005 with model seed 42 and generates a panel using 15% of the estimated residual standard deviation. Later runs load the saved checkpoint and panel in that directory.

The script can also refit the generator from the repository root.

```bash
PYTHONPATH=. python examples/neural_ipca/generate_neural_ipca_data.py \
  --iterations 1000 --learning-rate 5e-3 --model-seed 42 --noise-multiplier 0.15 \
  --output-dir output/neural_ipca/reports/gaussian_noise_0.15_seed_0 \
  --checkpoint output/neural_ipca/reports/alp_gen.msgpack
```

Choose a new output directory and checkpoint path. With an existing noiseless prediction file, `--fitted-mean-prefix` takes its path up to `_ZR.npy` and skips the fit. The simulated directory contains `ipca_panels_ZR.npy` and `ipca_panels_RR.npy`. The notebooks read the design statistics separately.

## Fit the simulated panel

| Notebook | Purpose |
| --- | --- |
| `neural_ipca_one_period.ipynb` | Fits the first window from a perturbed `alp_gen` and saves training progress and scores. |
| `neural_ipca_expanding_windows.ipynb` | Refits every 12 months using an expanding window, warm-starts from the previous fit, and records in-sample and held-out (R^2). |
| `experiments/neural_ipca_in_progress/neural_ipca_recovery.ipynb` | Uses the archived noiseless panel to compare recovery from several perturbation sizes. |

Both paper fit notebooks read `reports/alp_gen.msgpack` and `reports/gaussian_noise_0.15_seed_0/` from `output/neural_ipca/`. They save scores and plots in `reports/one_period/` and `reports/expanding_windows/`. Set `max_windows = 1` in the expanding-window notebook to fit only the first window.

Previous runs and reports are under `output/archive/neural_ipca/`.

### Solver convergence

The expanding-window notebook defaults to `n_inner = 10`. This caps the number of iterations per ODE step for both the forward and transpose solves. If an error reports that a solve reached the cap with a residual above tolerance, try increasing `n_inner` in the settings cell and rerun the affected fit. A converging solve can then take more iterations to meet its tolerance.

The large synthetic notebook defaults to `n_inner = 20` so the implicit midpoint steps meet the residual tolerance from the perturbed starting parameters. The accuracy and training cells report which solve failed and its residual if the cap is reached.
