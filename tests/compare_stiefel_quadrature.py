"""Run the quadrature checks on Stiefel with ImplicitMidPoint."""

import jax
import jax.numpy as jnp

from compare_ode_quadrature import (
    ImplicitMidPoint,
    assert_close,
    assert_results,
    compare_case,
    final_payoff,
    path_payoff,
    stiefel_case,
)


def main():
    jax.config.update("jax_enable_x64", True)
    ode, alp = stiefel_case(ImplicitMidPoint)
    compare_case(ode, alp, "Stiefel / ImplicitMidPoint")

    grids = {
        "uniform": jnp.linspace(0.2, 0.7, 21),
        "irregular": jnp.array([0.2, 0.22, 0.34, 0.51, 0.7]),
        "single point": jnp.array([0.2]),
    }
    for name, ts in grids.items():
        for payoff in (path_payoff, None):
            args = alp, payoff, final_payoff, ts, 16
            forward = ode.integrate(*args)
            adjoint = ode.adjoint_gradient(*args)
            assert_results(forward, ode.integrate_(*args), f"{name} grid, right forward")
            assert_results(adjoint[1:5], forward, f"{name} grid, right adjoint")
            assert_results(ode.adjoint_gradient(*args, store_trajectory=True), adjoint,
                           f"{name} grid, stored versus checkpointed adjoint")

            def reference_objective(params):
                return ode.integrate_(params, payoff, final_payoff, ts, 16)[-1]

            assert_close(adjoint[-1], jax.jacfwd(reference_objective)(alp),
                         f"{name} grid, right gradient")
    print("Right rule matches the original step-width sum on all three grids.")


if __name__ == "__main__":
    main()
