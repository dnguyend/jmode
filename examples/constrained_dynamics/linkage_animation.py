"""Render a fitted ConstrainedDynamics linkage as an animation or figure."""

from pathlib import Path

import jax.numpy as jnp
from jax import lax
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np


def _replay_linkage(ode, params, ts, n_inner):
    drift, pulse = jnp.split(params, 2, axis=0)
    duration = ts[-1] - ts[0]
    control = jnp.concatenate([ts[-1] * drift / duration, -drift / duration, pulse])
    initial = ode.x_0(control)

    def advance(carry, times):
        state, mu = carry
        state, mu = ode.forward_step(*times, state, state, mu, control, n_inner)
        return (state, mu), state

    _, trajectory = lax.scan(advance, (initial, ode.initialize_mu()), (ts[:-1], ts[1:]))
    return np.asarray(jnp.concatenate([initial[None], trajectory]))


def _set_linkage_axes(ax, frames, target):
    points = np.concatenate([frames.transpose(1, 0, 2).reshape(3, -1), target], axis=1)
    center = (points.min(axis=1) + points.max(axis=1)) / 2
    radius = max(float(np.ptp(points, axis=1).max()) * 0.55, 1e-8)
    offsets = np.array([-radius, radius])
    ax.set(xlabel="x", ylabel="y", zlabel="z",
           xlim=center[0] + offsets, ylim=center[1] + offsets, zlim=center[2] + offsets)
    ax.set_box_aspect((1, 1, 1))
    ax.set_proj_type("persp")
    ax.view_init(elev=30, azim=-60)


def _landing_diagnostics(states, target):
    squared_distance = np.sum((states[:, :3] - target) ** 2, axis=1)
    squared_speed = np.sum(states[:, 3:] ** 2, axis=1)
    rms_distance = np.sqrt(np.mean(squared_distance, axis=1))
    rms_speed = np.sqrt(np.mean(squared_speed, axis=1))
    terminal_loss = np.sum(squared_distance[-1] + squared_speed[-1])
    return rms_distance, rms_speed, terminal_loss


def save_linkage_snapshots(ode, params, ts, n_inner, target, filename):
    """Export start, nearest simulated midpoint, and final linkage in one figure."""
    states = _replay_linkage(ode, params, ts, n_inner)
    frames = states[:, :3]
    target = np.asarray(target)
    _, _, terminal_loss = _landing_diagnostics(states, target)
    times = np.asarray(ts)
    middle = np.abs(times - (times[0] + times[-1]) / 2).argmin()
    target_ring = np.concatenate([target, target[:, :1]], axis=1)
    fig = plt.figure(figsize=(9, 3.6))
    try:
        fig.subplots_adjust(left=0.02, right=0.98, bottom=0.23, top=0.90, wspace=0.12)
        for column, (label, i) in enumerate(zip(("Start", "Midpoint", "Final"), (0, middle, -1)), 1):
            ax = fig.add_subplot(1, 3, column, projection="3d")
            _set_linkage_axes(ax, frames, target)
            ax.locator_params(nbins=3)
            ax.tick_params(labelsize=8, pad=0)
            ax.set_title(f"{label} ($t={times[i]:g}$)", fontsize=11)
            ring = np.concatenate([frames[i], frames[i, :, :1]], axis=1)
            target_line, = ax.plot(*target_ring, "s--", color="#b14b12", mfc="none", ms=6,
                                   lw=1.4, label="Target")
            fitted_line, = ax.plot(*ring, "o-", color="#155ca2", ms=3, lw=1.6,
                                   label="Simulated linkage")
        fig.legend(handles=[fitted_line, target_line], loc="lower center",
                   bbox_to_anchor=(0.5, 0.08), ncol=2, frameon=False)
        fig.supxlabel(f"Terminal fit loss = {terminal_loss:.8g}", fontsize=8)
        path = Path(filename)
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.06)
        return path
    finally:
        plt.close(fig)


def save_linkage_trajectory(ode, params, ts, n_inner, target, filename):
    """Export selected node paths and the payoff diagnostics in one figure."""
    states = _replay_linkage(ode, params, ts, n_inner)
    return _save_trajectory_figure(states, np.asarray(ts), np.asarray(target), filename)


def _save_trajectory_figure(states, times, target, filename):
    frames = states[:, :3]
    rms_distance, rms_speed, terminal_loss = _landing_diagnostics(states, target)
    node_count = frames.shape[-1]
    nodes = (np.arange(node_count) if node_count <= 5 else
             np.linspace(0, node_count, 4, endpoint=False, dtype=int))

    fig = plt.figure(figsize=(7.6, 3.5), layout="constrained")
    try:
        grid = fig.add_gridspec(2, 2, width_ratios=(1.2, 1))
        ax = fig.add_subplot(grid[:, 0], projection="3d", computed_zorder=False)
        _set_linkage_axes(ax, frames, target)
        ax.locator_params(nbins=3)
        ax.tick_params(labelsize=8, pad=0)
        ax.set_title("Node trajectories", fontsize=11)

        trace_color = "#277a69"
        arrow_length = 0.06 * np.ptp(ax.get_xlim())
        for index, node in enumerate(nodes):
            trace = frames[:, :, node]
            ax.plot(*trace.T, color=trace_color, lw=1.1, zorder=2,
                    label="Node path" if index == 0 else None)
            segments = np.diff(trace, axis=0)
            arc_length = np.cumsum(np.linalg.norm(segments, axis=1))
            if len(arc_length) and arc_length[-1] > 0:
                mid = np.searchsorted(arc_length, arc_length[-1] / 2)
                ax.quiver(*trace[mid], *segments[mid], normalize=True, length=arrow_length,
                          arrow_length_ratio=0.4, color=trace_color, lw=1.1, zorder=2)

        for ring, label, style, color, width, order in (
            (frames[0], "Start", ":", "#5e6368", 1.3, 1),
            (frames[-1], "Final", "-", "#155ca2", 1.6, 3),
            (target, "Target", "--", "#9c4215", 1.1, 4),
        ):
            closed = np.concatenate([ring, ring[:, :1]], axis=1)
            ax.plot(*closed, linestyle=style, color=color, lw=width, label=label, zorder=order)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=4,
                  frameon=False, fontsize=8, columnspacing=1.05, handlelength=2)

        distance_ax = fig.add_subplot(grid[0, 1])
        speed_ax = fig.add_subplot(grid[1, 1], sharex=distance_ax)
        distance_ax.tick_params(labelbottom=False)
        speed_ax.set_xlabel("Simulation time")
        fig.supxlabel(f"Terminal fit loss = {terminal_loss:.8g}", fontsize=8)
        for panel, title, values, color in (
            (distance_ax, "RMS distance to target", rms_distance, "#9c4215"),
            (speed_ax, "RMS node speed", rms_speed, "#155ca2"),
        ):
            panel.plot(times, values, color=color, lw=1.6)
            panel.plot(times[-1], values[-1], "o", color=color, ms=3.5, clip_on=False)
            panel.set_xlim(times[0], times[-1])
            panel.set_ylim(0, max(float(values.max()) * 1.12, 1e-8))
            panel.set_title(title, loc="left", fontsize=10)
            panel.set_title(f"Final {values[-1]:.3g}", loc="right", fontsize=8)
            panel.locator_params(axis="y", nbins=4)
            panel.tick_params(labelsize=8)
            panel.grid(axis="y", color="0.9", linewidth=0.7)
            panel.spines[["top", "right"]].set_visible(False)

        path = Path(filename)
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.04)
        return path
    finally:
        plt.close(fig)


def save_linkage_animation(ode, params, ts, n_inner, target, filename):
    """Save a 3D animation of the fitted discrete trajectory."""
    states = _replay_linkage(ode, params, ts, n_inner)
    frames = states[:, :3]
    target = np.asarray(target)
    times = np.asarray(ts)
    rms_error, rms_speed, terminal_loss = _landing_diagnostics(states, target)

    # Repeat the first node to draw the closing link.
    rings = np.concatenate([frames, frames[:, :, :1]], axis=2)
    target_ring = np.concatenate([target, target[:, :1]], axis=1)

    fig = plt.figure(figsize=(9.5, 5.3))
    try:
        grid = fig.add_gridspec(1, 2, width_ratios=(1.4, 1), left=0.04, right=0.92,
                                bottom=0.14, top=0.87, wspace=0.26)
        ax = fig.add_subplot(grid[0], projection="3d")
        _set_linkage_axes(ax, frames, target)
        ax.plot(*rings[0], "o--", color="0.45", alpha=0.7, label="Start")
        ax.plot(*target_ring, "s--", color="#c45716", alpha=0.8, label="Target")
        moving, = ax.plot(*rings[0], "o-", color="#155ca2", lw=2.5, label="Simulated")
        ax.legend(loc="upper left")
        title = ax.set_title("")

        speed_color, distance_color = "#155ca2", "#b14b12"
        speed_ax = fig.add_subplot(grid[1])
        speed_ax.set(xlabel="Simulation time", xlim=(times[0], times[-1]),
                     ylim=(0, max(rms_speed.max() * 1.08, 1e-8)))
        fig.supxlabel(f"Terminal fit loss = {terminal_loss:.8g}", fontsize=9)
        speed_ax.set_ylabel("RMS node speed", color=speed_color)
        speed_ax.tick_params(axis="y", colors=speed_color)
        speed_ax.grid(axis="y", alpha=0.25)
        speed_line, = speed_ax.plot([], [], color=speed_color, linewidth=2)
        speed_dot, = speed_ax.plot([], [], "o", color=speed_color, clip_on=False)
        speed_title = speed_ax.set_title("")
        distance_ax = speed_ax.twinx()
        distance_ax.set_ylim(0, max(rms_error.max() * 1.08, 1e-8))
        distance_ax.set_ylabel("RMS distance to target", color=distance_color)
        distance_ax.tick_params(axis="y", colors=distance_color)
        distance_line, = distance_ax.plot([], [], "--", color=distance_color, linewidth=2)
        distance_dot, = distance_ax.plot([], [], "D", mfc="none", color=distance_color,
                                         markersize=8, clip_on=False)

        def draw(i):
            moving.set_data_3d(*rings[i])
            title.set_text(f"t = {times[i]:.3f}   |   RMS distance to target = {rms_error[i]:.4g}")
            speed_line.set_data(times[:i + 1], rms_speed[:i + 1])
            speed_dot.set_data(times[i:i + 1], rms_speed[i:i + 1])
            speed_title.set_text(f"RMS node speed = {rms_speed[i]:.4g}")
            distance_line.set_data(times[:i + 1], rms_error[:i + 1])
            distance_dot.set_data(times[i:i + 1], rms_error[i:i + 1])
            return moving, title, speed_line, speed_dot, speed_title, distance_line, distance_dot

        animation = FuncAnimation(fig, draw, frames=len(times), interval=80, blit=False)
        path = Path(filename)
        if path.suffix.lower() == ".gif":
            animation.save(path, writer="pillow", fps=12.5)
            return path
        html = animation.to_jshtml(default_mode="once")
        final_node_error = np.linalg.norm(frames[-1] - target, axis=0)
        path.write_text('<!doctype html><meta charset="utf-8"><title>Circular linkage</title>\n'
                        + html + f"<p>Final RMS node distance: {rms_error[-1]:.6g}. "
                        f"Largest final node distance: {final_node_error.max():.6g}. "
                        f"Final RMS node speed: {rms_speed[-1]:.6g}. "
                        f"Terminal loss (position and velocity): {terminal_loss:.8g}.</p>",
                        encoding="utf-8")
        return path
    finally:
        plt.close(fig)
