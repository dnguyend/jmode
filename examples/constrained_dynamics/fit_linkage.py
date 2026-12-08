"""Fit the RK4 linkage example and save its training figure."""

from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax

from jmode.core.rk4 import RK4
from jmode.manifolds.linkage import TangentCircularLinkage
from jmode.models.linkage_landing import CircularLinkageLanding


DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "output" / "constrained_dynamics"
QUADRATURE = "simpson"


def generate_xT(cll_ode, key, cfg):
    d, n = cll_ode.man.base.shape
    agen = key.randn((2*d, n))
    t0, t_final, n_div, n_inner = cfg
    ts = jnp.arange(n_div+1)/n_div*(t_final-t0)
    ret = cll_ode.integrate(
        jnp.concatenate([t_final/(t_final-t0)*agen[:d, :],
                         -1/(t_final-t0)*agen[:d, :],
                         agen[d:, :]], axis=0),
        None,
        lambda t, w, al: (0*jnp.sum(w), \
                          jnp.zeros_like(w), \
                          jnp.zeros_like(al)),
        ts, n_inner, quadrature=QUADRATURE)

    return ret[0][:3, :] + 2.


@jax.jit(static_argnums=(0,))
def proj_ax(cll_ode, aa):
    d = aa.shape[0]//2
    return jnp.vstack([aa[:d, :], cll_ode.man.base.aff_proj(cll_ode.x_0_base, aa[d:, :])])

def linkage_output_dir(t_final, target_rotation_deg=0.0, target_hinge_deg=0.0, *,
                       output_root=DEFAULT_OUTPUT):
    """Choose the output folder for the horizon and target shape."""
    output_dir = output_root if t_final == 0.5 else output_root / f"t_final_{t_final:g}"
    if target_rotation_deg != 0:
        output_dir = output_dir / f"target_rotation_{target_rotation_deg:g}deg"
    if target_hinge_deg != 0:
        output_dir = output_dir / f"target_hinge_{target_hinge_deg:g}deg"
    return output_dir


def rotate_target(target, angle_deg):
    """Rotate the generated target around the vertical axis through its centroid."""
    if angle_deg == 0:
        return target
    centroid = target.mean(axis=1, keepdims=True)
    x, y, z = target - centroid
    angle = jnp.deg2rad(angle_deg)
    cosine, sine = jnp.cos(angle), jnp.sin(angle)
    return centroid + jnp.stack((cosine * x - sine * y, sine * x + cosine * y, z))


def hinge_target(target, angle_deg):
    """Rotate nodes 0–1–2 as a triangle around the line through nodes 0 and 2."""
    if angle_deg == 0:
        return target
    start, middle, end = target[:, :3].T
    axis = end - start
    length = jnp.linalg.norm(axis)
    if length == 0:
        raise ValueError("The two hinge endpoints must be distinct")
    axis = axis / length
    offset = middle - start
    parallel = jnp.dot(offset, axis) * axis
    perpendicular = offset - parallel
    angle = jnp.deg2rad(angle_deg)
    rotated = jnp.cos(angle) * perpendicular + jnp.sin(angle) * jnp.cross(axis, perpendicular)
    return target.at[:, 1].set(start + parallel + rotated)


def run_for_one(
    n, key, max_iter, lr=1., *, t_final=0.5, target_rotation_deg=0.0,
    target_hinge_deg=0.0, return_fit=False, output_root=DEFAULT_OUTPUT,
    save_history=False,
):
    """Fit the linkage over [0, t_final] and optionally keep the fit for replay."""
    if not 0 < t_final < float("inf"):
        raise ValueError("t_final must be positive and finite")
    if not -float("inf") < target_rotation_deg < float("inf"):
        raise ValueError("target_rotation_deg must be finite")
    if not -float("inf") < target_hinge_deg < float("inf"):
        raise ValueError("target_hinge_deg must be finite")
    base_point = key.randn((3, n))
    mass = key.randn((n,))
    mass = jnp.abs(mass)

    tmnf = TangentCircularLinkage(base_point, mass)

    t0 = 0.
    n_div = 50

    n_inner = 10

    x0 = tmnf.base.rand_point(key)

    xi0 = tmnf.base.rand_vec(key, x0)
    # Keep the notebook's second draw so later seeded draws stay reproducible.
    tmnf.base.rand_vec(key, x0)

    b0 = tmnf.base.rand_ambient(key)

    cll_ode = CircularLinkageLanding(
        tmnf, RK4, static_pars=(x0, xi0, b0))
    cfg = t0, t_final, n_div, n_inner
    xT = rotate_target(generate_xT(cll_ode, key, cfg), target_rotation_deg)
    xT = hinge_target(xT, target_hinge_deg)
    ts = jnp.arange(n_div+1)/n_div*(t_final-t0)
    d = xT.shape[0]

    @jax.jit
    def terminal_payoff(t, w, al):
        position_error = w[:d, :] - xT
        velocity = w[d:, :]
        return (jnp.sum(position_error**2 + velocity**2),
                jnp.vstack([2*position_error, 2*velocity]),
                jnp.zeros_like(al))

    @jax.jit
    def euclidean_dist_cost(a):
        # alpha is supplied through ab*(t_f - t)/(t_f - t0)
        a0, a1, ax = t_final/(t_final-t0)*a[:d, :], -1/(t_final-t0)*a[:d, :], a[d:, :]
        ret = cll_ode.adjoint_gradient(
            jnp.concatenate([a0, a1, ax], axis=0),
            None,
            terminal_payoff,
            ts, n_inner, quadrature=QUADRATURE)
        return ret[4], jnp.concatenate([
            t_final/(t_final-t0)*ret[9][:d, :] - 1/(t_final-t0)*ret[9][d:2*d, :],
            ret[9][2*d:, :]], axis=0)

    optimizer = optax.adam(learning_rate=lr)

    atan = cll_ode.man.base.aff_proj(cll_ode.x_0_base, xT - cll_ode.x_0_base) - cll_ode.v_0_base
    ab = - cll_ode.v_0_base/(t_final-t0)
    aa = jnp.vstack([ab, atan])
    opt_state = optimizer.init(aa)

    params = proj_ax(cll_ode, aa)
    eval_every = 5
    history_steps = []
    history = []
    metrics = jnp.zeros(2)

    for step in range(1, max_iter + 1):
        evaluated_params = params
        loss_val, grads = euclidean_dist_cost(evaluated_params)
        grad_norm = optax.global_norm(grads)
        metrics += jnp.array([loss_val, grad_norm])

        if not np.isfinite([loss_val, grad_norm]).all():
            raise FloatingPointError(f"Nonfinite linkage fit at n={n}, Adam step {step}")
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = proj_ax(cll_ode, optax.apply_updates(params, updates))

        if step % eval_every == 0:
            history_steps.append(step)
            history.append(metrics / eval_every)
            metrics = jnp.zeros(2)
            print(f"Step {step}: loss = {loss_val:.4f} gradient = {grad_norm:.4f}", end="\r")
        if loss_val < 1e-4:
            break

    # Include a final partial interval, including runs shorter than five steps.
    last_recorded = history_steps[-1] if history_steps else 0
    if step > last_recorded:
        history_steps.append(step)
        history.append(metrics / (step - last_recorded))

    means = jnp.stack(history)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.4), layout="constrained")
    ax1.plot(history_steps, means[:, 0], marker=".")
    ax1.set(title=f"Loss n={n}", xlabel="Adam step", ylabel="Mean loss")
    ax2.plot(history_steps, means[:, 1], marker=".")
    ax2.set(title=f"Gradient n={n}", xlabel="Adam step", ylabel="Mean gradient norm")
    output_dir = linkage_output_dir(t_final, target_rotation_deg, target_hinge_deg,
                                    output_root=output_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"constrained_dyn_{n}.pdf", bbox_inches="tight")
    if save_history:
        np.savez(output_dir / f"constrained_dyn_{n}.npz", steps=history_steps,
                 mean_loss=means[:, 0], mean_gradient_norm=means[:, 1],
                 params=evaluated_params, ts=ts, target=xT, terminal_loss=loss_val)
    plt.show()
    plt.close(fig)
    print(f"Step {step}: terminal fit loss = {loss_val:.8g}, gradient norm = {grad_norm:.4g}")
    if return_fit:
        # The printed loss was evaluated before the last Adam update.
        return dict(ode=cll_ode, params=evaluated_params, ts=ts, n_inner=n_inner, target=xT)
    return opt_state, loss_val, grads
