"""Fit neural IPCA on the full history and generate simulated panel statistics."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np

from jmode.core.parametrized_ode import _after_adjoint, _default_transpose_rtol, _initial_transpose_status


IPCA_DIR = Path(__file__).resolve().parents[2] / "output" / "neural_ipca"
DEFAULT_OUTPUT_DIR = IPCA_DIR / "simulated"
DEFAULT_GAUSSIAN_DIR = IPCA_DIR / "simulated_gaussian"


def save_ipca_checkpoint(path, alp):
    """Save the model's numeric NNX state and its Factor manifold settings."""
    from flax import nnx, serialization

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = serialization.msgpack_serialize({
        "shape": np.asarray(alp.man.shape),
        "metric_pars": np.asarray(alp.man.metric_pars),
        "parameters": nnx.to_pure_dict(nnx.state(alp)),
    })
    with path.open("xb") as checkpoint:
        checkpoint.write(data)
    return path


def load_ipca_checkpoint(path):
    """Load the numeric state into an aMLPManifoldParameters instance."""
    from flax import nnx, serialization

    from jmode.manifolds.factor import Factor
    from jmode.models.neural_ipca_ode import aMLP, aMLPManifoldParameters

    data = serialization.msgpack_restore(Path(path).read_bytes())
    manifold = Factor(tuple(map(int, data["shape"])), jnp.asarray(data["metric_pars"]))
    dtype = jnp.asarray(data["parameters"]["a_x_0"]).dtype
    model = aMLP(manifold, rngs=nnx.Rngs(0), dtype=dtype)
    alp = aMLPManifoldParameters(model, manifold)
    state = nnx.state(alp)
    nnx.replace_by_pure_dict(state, jax.tree.map(jnp.asarray, data["parameters"]))
    nnx.update(alp, state)
    return alp


def _zero_payoff(t, y, alp):
    return jnp.zeros((), dtype=y.real.dtype), jnp.zeros_like(y), jax.tree.map(jnp.zeros_like, alp)


def _month_end_betas(ode, alp_gen, ts, n_inner):
    _, (states, _) = ode.integrate(
        alp_gen, None, _zero_payoff, jnp.asarray(ts), n_inner, store_trajectory=True)
    return np.asarray(jnp.einsum("tip,tp->ti", states[:, :-1, :], states[:, -1, :]))


def _save_panel_arrays(output_dir, arrays):
    if not all(np.all(np.isfinite(a)) for a in arrays.values()):
        raise ValueError("Simulated statistics contain nonfinite values")
    output_dir = Path(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as tmp:
        panel_dir = Path(tmp) / "panel"
        panel_dir.mkdir()
        for suffix, values in arrays.items():
            np.save(panel_dir / f"ipca_panels_{suffix}.npy", values, allow_pickle=False)
        panel_dir.rename(output_dir)
    return output_dir / "ipca_panels"


def save_simulated_panel(
    ode, alp_gen, Z, n_inss, ts, *, n_inner=30, sigma=0.0, seed=0,
    output_dir=DEFAULT_OUTPUT_DIR,
):
    """Write monthly RR, ZR, ZZ and row boundaries and return their file prefix.

    Z contains characteristic rows grouped by month. n_inss gives cumulative row
    boundaries from 0 to len(Z), and ts gives the corresponding time boundaries.
    Use the same ODE, integrator, and time units as in the full-period fit.
    Simulated returns use the state at each month's right endpoint. With nonzero
    sigma, independent Gaussian noise has standard deviation sigma * abs(return)
    at each row, where return is the fitted mean. Only the panel statistics and
    the supplied row boundaries are written.
    """
    Z = np.asarray(Z)
    n_inss = np.asarray(n_inss)
    ts = np.asarray(ts)
    if Z.ndim != 2 or Z.shape[1] != ode.man.shape[0] - 1:
        raise ValueError("Z must have one column per characteristic in the fitted ODE")
    if (n_inss.ndim != 1 or n_inss.size < 2 or not np.issubdtype(n_inss.dtype, np.integer)
            or n_inss[0] != 0 or n_inss[-1] != len(Z)
            or np.any(n_inss[1:] < n_inss[:-1])):
        raise ValueError("n_inss must contain cumulative integer row boundaries from 0 to len(Z)")
    if ts.shape != n_inss.shape or not np.all(np.isfinite(ts)) or np.any(np.diff(ts) <= 0):
        raise ValueError("ts must have one finite, strictly increasing time per row boundary")
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and nonnegative")
    if n_inner < 1:
        raise ValueError("n_inner must be positive")

    output_dir = Path(output_dir)
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Choose a new directory for the simulated panel: {output_dir}")

    betas = _month_end_betas(ode, alp_gen, ts, n_inner)

    n_months, n_chars = betas.shape
    dtype = np.result_type(Z, betas)
    RR = np.empty(n_months, dtype=dtype)
    ZR = np.empty((n_months, n_chars), dtype=dtype)
    ZZ = np.empty((n_months, n_chars, n_chars), dtype=dtype)
    rng = np.random.default_rng(seed)
    for i, (start, stop) in enumerate(zip(n_inss[:-1], n_inss[1:])):
        z_month = Z[start:stop].astype(dtype, copy=False)
        returns = z_month @ betas[i]
        if sigma:
            returns += sigma * np.abs(returns) * rng.standard_normal(returns.shape)
        RR[i] = returns @ returns
        ZR[i] = z_month.T @ returns
        ZZ[i] = z_month.T @ z_month

    return _save_panel_arrays(output_dir, {"RR": RR, "ZR": ZR, "ZZ": ZZ, "n_inss": n_inss})


def _compiled_full_history_adjoint(ode, ts, n_inner, l2reg):
    """Compile the full-history objective and adjoint with convergence checks."""
    from examples.neural_ipca.neural_ipca_fit import fast_cost

    payoff = jax.value_and_grad(fast_cost, argnums=(1, 2))
    mean_step = (ts[-1] - ts[0]) / (len(ts) - 1)
    weights, _ = ode._path_weights(ts, "right", True)

    @jax.jit
    def checked_evaluate(alp, RR, ZR, ZZ, adjoint_rtol):
        y0 = ode.x_0(alp)
        adjoint_rtol = _default_transpose_rtol(adjoint_rtol, y0)
        _, _, trajectory, status = ode._forward_grid(
            y0, alp, None, ts, n_inner, weights, False, store_trajectory=True,
            path_reduce=None, forward_tolerances=None)
        initial_transpose = _initial_transpose_status(ts, y0, n_inner, adjoint_rtol)

        def path(t, y, params):
            value, (dx, da) = payoff(t, y, params, ode, RR, ZR, ZZ, ts[0], mean_step, l2reg)
            return value, dx, da

        def reverse():
            zero = jnp.zeros((), dtype=jnp.result_type(y0, ts))
            zero_gradient = jax.tree.map(jnp.zeros_like, ode._gradient_state(alp))
            adjoint, loss, path_gradient, field_gradient, transpose = ode._adjoint_trajectory(
                (jnp.zeros_like(y0), zero, zero_gradient, zero_gradient, initial_transpose),
                y0, trajectory, ts, weights, alp, n_inner, path, adjoint_rtol=adjoint_rtol)
            initial_gradient = ode._gradient_state(ode.da_x_0_T(alp, adjoint))
            gradient = jax.tree.map(lambda path, field, initial: path + field + initial,
                                    path_gradient, field_gradient, initial_gradient)
            return (loss, ode._gradient_from_state(alp, gradient)), transpose

        return _after_adjoint(status, initial_transpose, reverse)

    def evaluate(alp, RR, ZR, ZZ):
        result, status = checked_evaluate(alp, RR, ZR, ZZ, ode.F_ymu_tol)
        status.raise_if_failed()
        return result

    return evaluate


def fit_full_history(ode, alp, RR, ZR, ZZ, *, n_iters=100, n_inner=30,
                     h=1/12, l2reg=1e-5, lr=1e-3, plot_path=None):
    """Fit all months with the example's regularized objective and Adam."""
    from flax import nnx
    import matplotlib.pyplot as plt
    import optax

    from examples.neural_ipca.neural_ipca_fit import loss_nograd
    from jmode.utils.flax_utils import dot_pytree

    if n_iters < 1 or n_inner < 1:
        raise ValueError("n_iters and n_inner must be positive")
    n_months = RR.shape[0]
    cfg = (0., n_months * h, n_months, n_inner)
    ts = jnp.arange(n_months + 1) / n_months * cfg[1]
    evaluate = _compiled_full_history_adjoint(ode, ts, n_inner, l2reg)
    alp_gen = nnx.clone(alp)
    optimizer = nnx.Optimizer(alp_gen, optax.adam(lr), wrt=nnx.Param)
    losses = []
    gradient_norms = []
    for step in range(1, n_iters + 1):
        loss, grads = evaluate(alp_gen, RR, ZR, ZZ)
        value = float(loss)
        grad_norm = float(jnp.sqrt(dot_pytree(grads, grads)))
        if not np.isfinite(value) or not np.isfinite(grad_norm):
            raise FloatingPointError(f"Nonfinite loss or gradient at Adam step {step}")
        losses.append(value)
        gradient_norms.append(grad_norm)
        if step == 1 or step % 10 == 0:
            print(f"Step {step}/{n_iters} | loss {value:.8g} | gradient norm {grad_norm:.4g}", flush=True)
        optimizer.update(alp_gen, grads)

    final_loss = float(loss_nograd(alp_gen, ode, RR, ZR, ZZ, l2reg, cfg)[0])
    if not np.isfinite(final_loss):
        raise FloatingPointError("Nonfinite loss after the last Adam update")
    print(f"Final full-history loss {final_loss:.8g}", flush=True)

    if plot_path is None:
        return alp_gen, ts
    fig, (loss_ax, grad_ax) = plt.subplots(1, 2, figsize=(8, 3.4), layout="constrained")
    try:
        loss_ax.plot(range(n_iters + 1), [*losses, final_loss])
        loss_ax.set(xlabel="Adam updates", ylabel="Full-history objective")
        grad_ax.plot(range(n_iters), gradient_norms)
        grad_ax.set(xlabel="Adam updates", ylabel="Gradient norm")
        plot_path = Path(plot_path)
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(plot_path)
    finally:
        plt.close(fig)
    return alp_gen, ts


def _initialize_full_history(RR, ZR, ZZ, *, model_seed=42):
    """Initialize the state from ALS and the MLP from a random seed."""
    from flax import nnx

    from jmode.core.euler import Euler
    from jmode.manifolds.factor import Factor
    from jmode.models.neural_ipca_ode import NeuralIpcaODE, aMLP, aMLPManifoldParameters
    from examples.neural_ipca.neural_ipca_fit import fit_and_backtest_als

    n_months, n_chars = ZR.shape
    n_factors = 6
    X = lax.map(lambda row: jnp.linalg.pinv(row[0]) @ row[1], (ZZ, ZR), batch_size=4)
    # The existing initializer uses the full window with a zero-length holdout.
    gamma, factors, *_ = fit_and_backtest_als(
        X, RR, ZR, ZZ, n_months, 0, n_factors, max_iter=100, tol=1e-5,
    )
    times = jnp.arange(n_months) / 12
    centered_times = times - times.mean()
    mean_factor = factors.mean(axis=0)
    slope = (centered_times @ factors) / (centered_times @ centered_times)
    initial = jnp.vstack([gamma, mean_factor - slope * times.mean()])
    manifold = Factor((n_chars + 1, n_factors), jnp.array([1., .5, 1.]))
    ode = NeuralIpcaODE(manifold, Euler, ())
    model = aMLP(manifold, rngs=nnx.Rngs(model_seed), dtype=jnp.float64)
    alp = aMLPManifoldParameters(model, manifold)
    alp.set_x_eta_0(initial, jnp.zeros((n_chars - n_factors, n_factors)))
    return ode, alp


def save_gaussian_panel(
    RR, ZR, ZZ, n_inss, fitted_ZR, *, seed=0, noise_multiplier=1.0,
    output_dir=DEFAULT_GAUSSIAN_DIR, noise_std=None,
):
    """Save joint simulated RR and ZR with a given or estimated noise scale.

    fitted_ZR contains Z.T @ Z @ beta for each fitted month. The draw uses
    the same distribution as adding independent N(0, sigma**2) noise to
    every fitted return, expressed in the column space of Z and its orthogonal
    complement. Pass ``noise_std`` and ``RR=ZR=None`` to use only fitted and
    design statistics. Otherwise estimate the residual standard deviation
    from the observed statistics and scale it by ``noise_multiplier``.
    """
    output_dir = Path(output_dir)
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Choose a new directory for the simulated panel: {output_dir}")
    scale = noise_multiplier if noise_std is None else noise_std
    if not np.isfinite(scale) or scale < 0:
        name = "noise_multiplier" if noise_std is None else "noise_std"
        raise ValueError(f"{name} must be finite and nonnegative")

    ZZ, fitted_ZR = (np.asarray(array, dtype=np.float64) for array in (ZZ, fitted_ZR))
    n_inss = np.asarray(n_inss)
    n_months, n_chars = fitted_ZR.shape
    if ZZ.shape != (n_months, n_chars, n_chars):
        raise ValueError("Design and fitted statistics must cover the same panel")
    if (n_inss.shape != (n_months + 1,) or not np.issubdtype(n_inss.dtype, np.integer)
            or n_inss[0] != 0 or n_inss[-1] <= 0 or np.any(n_inss[1:] < n_inss[:-1])):
        raise ValueError("n_inss must be cumulative integer row counts for the full panel")
    if not all(np.all(np.isfinite(a)) for a in (ZZ, fitted_ZR)):
        raise ValueError("Panel statistics must be finite")
    counts = np.diff(n_inss).astype(np.int64)

    eigenvalues, eigenvectors = np.linalg.eigh(ZZ)
    tolerance = np.finfo(ZZ.dtype).eps * n_chars * np.max(np.abs(eigenvalues), axis=1, keepdims=True)
    if np.any(eigenvalues < -tolerance):
        raise ValueError("ZZ must contain positive semidefinite Gram matrices")
    positive = eigenvalues > tolerance
    rank = positive.sum(axis=1)
    if np.any(rank > counts):
        raise ValueError("The rank of ZZ exceeds the observation count for a month")
    roots = np.sqrt(np.maximum(eigenvalues, 0))

    def project(zr):
        coordinates = np.einsum("tij,ti->tj", eigenvectors, zr)
        return np.divide(coordinates, roots, out=np.zeros_like(coordinates), where=positive)

    fitted = project(fitted_ZR)
    sigma = noise_std
    if noise_std is None:
        RR, ZR = (np.asarray(array, dtype=np.float64) for array in (RR, ZR))
        if RR.shape != (n_months,) or ZR.shape != fitted_ZR.shape:
            raise ValueError("Observed and fitted statistics must cover the same panel")
        if not all(np.all(np.isfinite(a)) for a in (RR, ZR)):
            raise ValueError("Observed statistics must be finite")
        observed = project(ZR)
        residual_sum_squares = float(np.sum(RR) - 2 * np.sum(observed * fitted) + np.sum(fitted**2))
        if residual_sum_squares < -1e-10 * np.sum(np.abs(RR)):
            raise ValueError("The observed and fitted statistics imply a negative residual sum of squares")
        residual_variance = max(0., residual_sum_squares) / counts.sum()
        sigma = noise_multiplier * np.sqrt(residual_variance)

    rng = np.random.default_rng(seed)
    simulated = np.where(positive, fitted + sigma * rng.standard_normal(fitted.shape), 0.)
    simulated_zr = np.einsum("tij,tj->ti", eigenvectors, roots * simulated)
    orthogonal_df = counts - rank
    orthogonal_ss = np.zeros(n_months)
    orthogonal_ss[orthogonal_df > 0] = rng.chisquare(orthogonal_df[orthogonal_df > 0])
    simulated_rr = np.sum(simulated**2, axis=1) + sigma**2 * orthogonal_ss
    return _save_panel_arrays(output_dir, {"RR": simulated_rr, "ZR": simulated_zr}), sigma


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-prefix", type=Path, default=IPCA_DIR / "ipca_panels")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_GAUSSIAN_DIR)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--model-seed", type=int, default=42, help="Seed for the MLP initialization")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the simulated Gaussian noise")
    parser.add_argument("--noise-multiplier", type=float, default=1.0,
                        help="Scale the estimated residual standard deviation")
    model_source = parser.add_mutually_exclusive_group()
    model_source.add_argument("--checkpoint", type=Path, help="Save the fitted NNX parameters locally")
    model_source.add_argument("--fitted-mean-prefix", type=Path,
                              help="Use an existing noiseless ZR file ending in _ZR.npy")
    model_source.add_argument("--load-checkpoint", type=Path,
                              help="Simulate from saved parameters using ZZ, n_inss, and --noise-std")
    parser.add_argument("--noise-std", type=float,
                        help="Gaussian noise standard deviation for --load-checkpoint")
    args = parser.parse_args()
    if (args.load_checkpoint is None) != (args.noise_std is None):
        parser.error("--load-checkpoint and --noise-std must be used together")
    if args.noise_std is not None and args.noise_multiplier != 1.0:
        parser.error("Provide the final standard deviation in --noise-std")
    if args.checkpoint is not None and (args.checkpoint.exists() or args.checkpoint.is_symlink()):
        parser.error(f"Choose a new checkpoint path: {args.checkpoint}")
    if args.output_dir.exists() or args.output_dir.is_symlink():
        parser.error(f"Choose a new directory for the simulated panel: {args.output_dir}")

    jax.config.update("jax_enable_x64", True)

    def load_array(name):
        return np.load(f"{args.input_prefix}_{name}.npy", allow_pickle=False)

    ZZ, n_inss = (load_array(name) for name in ("ZZ", "n_inss"))
    RR, ZR = ((None, None) if args.load_checkpoint is not None
              else (load_array("RR"), load_array("ZR")))
    if args.load_checkpoint is not None:
        from jmode.core.euler import Euler
        from jmode.models.neural_ipca_ode import NeuralIpcaODE

        alp_gen = load_ipca_checkpoint(args.load_checkpoint)
        ode = NeuralIpcaODE(alp_gen.man, Euler, ())
        n_months = len(ZZ)
        ts = jnp.arange(n_months + 1) / n_months * (n_months / 12)
        fitted_ZR = np.einsum("tij,tj->ti", ZZ, _month_end_betas(ode, alp_gen, ts, n_inner=30))
    elif args.fitted_mean_prefix is None:
        print(f"Initializing from all {RR.shape[0]} months with model seed {args.model_seed}.", flush=True)
        rr, zr, zz = map(jnp.asarray, (RR, ZR, ZZ))
        ode, alp = _initialize_full_history(rr, zr, zz, model_seed=args.model_seed)
        plot = args.output_dir.parent / f"{args.output_dir.name}_full_history_fit.pdf"
        alp_gen, ts = fit_full_history(
            ode, alp, rr, zr, zz, n_iters=args.iterations, lr=args.learning_rate, plot_path=plot,
        )
        if args.checkpoint is not None:
            print(f"Model checkpoint {save_ipca_checkpoint(args.checkpoint, alp_gen)}", flush=True)
        fitted_ZR = np.einsum("tij,tj->ti", ZZ, _month_end_betas(ode, alp_gen, ts, n_inner=30))
        print(f"Fit plot {plot}", flush=True)
    else:
        fitted_ZR = np.load(f"{args.fitted_mean_prefix}_ZR.npy", allow_pickle=False)
    prefix, sigma = save_gaussian_panel(
        RR, ZR, ZZ, n_inss, fitted_ZR, seed=args.seed,
        noise_multiplier=args.noise_multiplier, output_dir=args.output_dir, noise_std=args.noise_std,
    )
    print(f"Simulated Gaussian standard deviation {sigma:.8g}")
    print(f"Simulated file prefix {prefix}", flush=True)


if __name__ == "__main__":
    main()
