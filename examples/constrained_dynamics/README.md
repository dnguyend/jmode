# Constrained dynamics

The landing example fits controls for a circular linkage to reach a target
configuration with near-zero terminal velocity. The code generates the
initial linkage and target from seeded draws. The fit uses RK4, Simpson
quadrature, and Adam.

## Fit and visualize the linkage

Start JupyterLab as described in the [repository README](../../README.md)
and open [ConstrainedDynamics.ipynb](ConstrainedDynamics.ipynb). Run the
setup cells and the cells for the linkage sizes you want to fit. The notebook
writes training figures, animations, snapshots, and trajectories under
`output/constrained_dynamics/` in the checkout.

[fit_linkage.py](fit_linkage.py) supplies the shared `run_for_one` fitting
function. [linkage_animation.py](linkage_animation.py) replays the fitted
motion. To generate the paper's figures for 5 and 20 nodes from the terminal,
run `python scripts/reproduce_paper.py --full` from the repository root.
The figures appear in `output/paper/paper_files/`, and the numerical fitting
histories are in `output/paper/linkage_5/` and `output/paper/linkage_20/`.

## Compare the adjoint with forward JVPs

[compare_linkage_adjoint.py](compare_linkage_adjoint.py) tests the checkpointed
adjoint against forward-mode Jacobian–vector products (JVPs) in three seeded
directions. It checks the position and tangency constraints at every time
node. The sweep uses 4, 5, and 20 nodes, horizons
from 0.5 to 500, and both RK4 and implicit midpoint. From the repository root,
run

```bash
JAX_PLATFORMS=cpu PYTHONPATH=. python examples/constrained_dynamics/compare_linkage_adjoint.py \
  --output output/constrained_dynamics/adjoint_accuracy
```

The script saves `adjoint_accuracy.csv` and `adjoint_accuracy_table.tex`. Add
`--resume` with the same output directory to continue an interrupted sweep.
The full paper runner includes this sweep and collects its table as
`linkage_adjoint_accuracy_table.tex`.

## Supplementary convergence and gradient checks

[compare_linkage_order.py](compare_linkage_order.py) compares the state,
adjoint, and parameter gradient on successive grids with step sizes `h` and
`h/2` for the five-node linkage at `T=10`.
[compare_linkage_baselines.py](compare_linkage_baselines.py)
compares ambient RK4, reverse-mode differentiation through 64 projection
iterations, and the implicit adjoint on the same grid, then varies the transpose-solve
tolerance for implicit midpoint.

The paper runner includes both experiments. The successive-grid differences
and order estimates are in `output/paper/linkage_order/`, and the baseline
and tolerance results are in `output/paper/linkage_baselines/comparison.json`.
Find `step_size_convergence.pdf`, `step_size_order_table.tex`, `linkage_baseline_comparison_table.tex`, and
`linkage_transpose_tolerance_table.tex` in `output/paper/paper_files/`.
