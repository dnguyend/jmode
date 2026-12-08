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
| (b) | 5 | 0.0525 | `(0.0125, 0.0075, 0.0125, 0.0075, 0.0125)` |
| (c) | 15 | 3.0 | Equal damping |

The system has `m` oscillators in the ring and one driver. Case (a) caps
total SLSQP iterations at 100. The reported case (a) resumed after iteration
4. The reproduction command starts at the preset initial point. Cases (b)
and (c) use a limit of 10 SLSQP runs, which each took one major iteration in
the reported experiments.

Find `selected_fit_table.tex`, the three convergence plots, and
`adjoint_storage_timing_table.tex` in `output/paper/paper_files/`. The timing
table compares forward integration, batched forward-mode JVPs, and adjoints
with full storage and checkpointing. It measures CPU wall time after JIT
warm-up. The run directories retain each `run.json` and the timing gradients.

[run_ring_oscillator_section7.py](run_ring_oscillator_section7.py) defines the
ODE setup and objective. [run_ring_oscillator_section7_slsqp_restart.py](run_ring_oscillator_section7_slsqp_restart.py)
runs the constrained fits.
