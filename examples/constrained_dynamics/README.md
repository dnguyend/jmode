# Constrained dynamics

`ConstrainedDynamics.ipynb` fits controls for a circular linkage to reach a target configuration with near-zero terminal velocity. It uses RK4, Simpson quadrature, and Adam. The notebook sets the horizon, linkage size, and target in its experiment cells.

The first cell selects JAX's CPU backend. If the notebook is already open, restart the kernel and run the first cell before running the fit. `jax.default_backend()` should report `cpu`.

## Run the notebook

From the repository root, launch JupyterLab and open `examples/constrained_dynamics/ConstrainedDynamics.ipynb`.

```bash
JAX_PLATFORMS=cpu PYTHONPATH="$PWD" python -m jupyterlab --ip=0.0.0.0 --no-browser
```

`linkage_animation.py` uses the fitted parameters to replay the motion. The notebook writes animations, snapshots, trajectory plots, and training figures under `output/constrained_dynamics/` in the checkout.

## Compare the adjoint with JVPs

`compare_linkage_adjoint.py` checks the checkpointed adjoint against three seeded JVP directions and checks the position and tangency constraints at every time node. The sweep covers 4, 5, and 20 nodes, horizons from 0.5 to 500, and both RK4 and implicit midpoint.

```bash
JAX_PLATFORMS=cpu PYTHONPATH=. python examples/constrained_dynamics/compare_linkage_adjoint.py \
  --output output/constrained_dynamics/adjoint_accuracy_new
```

The script saves `adjoint_accuracy.csv` and `adjoint_accuracy_table.tex`. Add `--resume` with the same output directory to continue a sweep. The existing paper table and PDF are in `output/constrained_dynamics/adjoint_accuracy/`.
