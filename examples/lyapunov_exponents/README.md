# Lyapunov exponents

These examples compute Lyapunov exponents by integrating an orthonormal frame on the Stiefel manifold. The ring oscillator fits use the discrete adjoint to optimize the damping coefficients under an equality constraint on their sum.

| Script | Purpose |
| --- | --- |
| `test_stiefel_lyapunov_dj.py` | Checks the rotating diagonal example against its exact solution and compares the adjoint with forward AD. |
| `test_stiefel_lyapunov_ring_oscillator.py` | Checks derivatives and fits several damping budgets for the fixed-state ring. |
| `run_ring_oscillator_section7.py` | Runs the full-horizon evolving ring comparison with Benettin QR and writes `section7_results.json`. |
| `run_ring_oscillator_section7_slsqp_restart.py` | Runs SLSQP with optional restarts and records the iterates, exponents, and convergence history. |
| `run_ring_oscillator_section7_adam.py` | Runs projected Adam, resumes saved runs, and redraws convergence plots from saved histories. |

The ring-oscillator notebook defaults to JAX's CPU backend. Restart the kernel before applying a new backend setting. The paper's Section 7 timing cases ran on CPU with JAX 0.10.2. Set `JAX_PLATFORMS=cpu` when running the paper scripts from the terminal.

From the repository root, run the rotating diagonal example or inspect the optimizer options with these commands.

```bash
JAX_PLATFORMS=cpu PYTHONPATH=. python examples/lyapunov_exponents/test_stiefel_lyapunov_dj.py
JAX_PLATFORMS=cpu PYTHONPATH=. python examples/lyapunov_exponents/run_ring_oscillator_section7_slsqp_restart.py --help
JAX_PLATFORMS=cpu PYTHONPATH=. python examples/lyapunov_exponents/run_ring_oscillator_section7_adam.py --help
```

The Section 7 runs use `tests/benettin_qr.py` for the QR comparison. Full-horizon ring runs use (T=4000) and (h=0.01). For a new optimization, choose an output directory with `--output`.

The Section 7 script and the restart runner's `--weighted-positive-le` mode integrate each diagonal rate, divide by the grid duration, and sum the positive exponents with weights (0.85, 0.05, 0.05, 0.05). The historical Adam experiment uses the squared positive instantaneous payoff.

The Stiefel Lyapunov base class uses an orthonormalized Gaussian frame with `frame_seed=0`. Set `frame_seed` to choose another draw or pass `initial_frame` for a prescribed initial frame, as in the rotating diagonal example.

The paper artifacts are in `output/stiefel_lyapunov_section7/`. `selected_fit_table.pdf` and `.tex` summarize the three fits for ((m,D)=(5,0.0525),(5,0.2),(15,3.0)). `adjoint_storage_timing_table.pdf` and `.tex` report the integration and differentiation timings. Run histories are in the corresponding fit subdirectories, and the plotting and table scripts are in `helpers/` alongside the outputs.
