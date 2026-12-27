"""Plot the saved full-gradient timing measurements used in the paper.

Run from the repository root with
PYTHONPATH=. python examples/lyapunov_exponents/plot_adjoint_scaling.py.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


TIMING_ROOT = Path(__file__).resolve().parents[2] / "output" / "stiefel_lyapunov_section7"
SOURCE = TIMING_ROOT / "adjoint_storage_timing.json"
OUTPUT = TIMING_ROOT / "adjoint_scaling"


def plot_timings(source, output):
    data = json.loads(source.read_text())
    cases = sorted(data["cases"], key=lambda row: row["m"])
    common_settings = ("p", "T", "h", "n_steps", "cpu_affinity", "device", "objective", "jax_version")
    if len(cases) < 2 or data["includes_compilation"] or any(
            case[key] != cases[0][key] for case in cases for key in common_settings):
        raise ValueError("Expected comparable, post-compilation timing measurements")

    methods = (
        ("forward_integration", "Forward integration", "#929292"),
        ("batched_forward_jvps", "Batched forward JVPs", "#A64138"),
        ("full_storage_adjoint", "Full-storage adjoint", "#275D8C"),
        ("checkpoint_adjoint", "Checkpointed adjoint", "#267A64"),
    )
    rows = []
    for case in cases:
        row = {key: case[key] for key in ("m", "D", "p", "T", "h")}
        row.update({key: case[key] for key, _, _ in methods})
        row["full_storage_speedup"] = row["batched_forward_jvps"] / row["full_storage_adjoint"]
        row["checkpoint_speedup"] = row["batched_forward_jvps"] / row["checkpoint_adjoint"]
        error_key = ("relative_gradient_error" if "relative_gradient_error" in case
                     else "batched_forward_jvps_relative_gradient_error")
        row["relative_gradient_error"] = case[error_key]
        rows.append(row)

    output.mkdir(parents=True, exist_ok=True)
    with (output / "adjoint_scaling.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    plt.rcParams.update({"font.family": "serif", "font.size": 10, "mathtext.fontset": "stix"})
    figure, (times, speedups) = plt.subplots(1, 2, figsize=(7.8, 3.3),
                                             gridspec_kw={"width_ratios": (1.35, 1)})
    x = np.arange(len(rows))
    width = 0.19
    handles = []
    for index, (key, label, color) in enumerate(methods):
        values = [row[key] for row in rows]
        bars = times.bar(x + (index - 1.5) * width, values, width=width,
                         color=color, label=label)
        times.bar_label(bars, labels=[f"{v:.1f}" for v in values], padding=3, fontsize=8)
        handles.append(bars)
    times.set(title="CPU wall time", ylabel="Time (seconds)",
              ylim=(0, 1.18 * max(row[key] for row in rows for key, _, _ in methods)))

    ratio_keys = ("full_storage_speedup", "checkpoint_speedup")
    for index, (key, method) in enumerate(zip(ratio_keys, methods[2:], strict=True)):
        values = [row[key] for row in rows]
        bars = speedups.bar(x + (index - 0.5) * 0.33, values, width=0.33, color=method[2])
        speedups.bar_label(bars, labels=[f"{v:.2f}×" for v in values], padding=3, fontsize=9)
    speedups.axhline(1.0, color="#555555", linestyle="--", linewidth=0.9)
    speedups.set(title="Adjoint speedup", ylabel=r"$t_{\mathrm{JVP}}/t_{\mathrm{adjoint}}$",
                 ylim=(0, 1.22 * max(1.0, max(row[key] for row in rows for key in ratio_keys))))

    for axis in (times, speedups):
        axis.set_xticks(x, [str(row["m"]) for row in rows])
        axis.set_xlabel("Number of damping parameters $m$")
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.20)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_xlim(-0.53, len(rows) - 0.47)

    figure.legend(handles, [method[1] for method in methods], ncol=2, frameon=False,
                  loc="lower center", bbox_to_anchor=(0.5, 0.01), fontsize=9)
    figure.subplots_adjust(left=0.09, right=0.98, bottom=0.30, top=0.88, wspace=0.34)
    figure.savefig(output / "adjoint_scaling.pdf", bbox_inches="tight")
    figure.savefig(output / "adjoint_scaling.png", dpi=200, bbox_inches="tight")
    plt.close(figure)

    case_labels = ", ".join(f"$(m,D)=({row['m']},{row['D']:g})$" for row in rows)
    first = cases[0]
    (output / "adjoint_scaling_figure.tex").write_text(
        rf"""% Supplementary timing figure. Requires graphicx.
\begin{{figure}}[tbp]
  \centering
  \includegraphics[width=\linewidth]{{adjoint_scaling.pdf}}
  \caption{{CPU wall times and full-gradient speedups for the measured ring
  oscillator cases {case_labels}, with equal damping. Each case uses
  $p={first['p']:g}$, $T={first['T']:g}$, $h={first['h']:g}$, RK4,
  and Simpson quadrature. Forward integration evaluates the objective once.
  Batched forward JVPs and both adjoint methods compute the full $m$-component
  damping gradient. Timings exclude JIT compilation and use the same CPU
  affinity. The checkpointed adjoint saves {data['checkpoint_count']} state--multiplier pairs. The right panel gives
  the ratio of the batched JVP time to each adjoint time, with the dashed
  line indicating equal execution times.}}
  \label{{fig:adjoint-timing-scaling}}
\end{{figure}}
""", encoding="utf-8")
    for row in rows:
        print(f"m={row['m']} | full-storage speedup {row['full_storage_speedup']:.3f} | "
              f"checkpointed speedup {row['checkpoint_speedup']:.3f}")
    print(f"Saved timing figure and data in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    plot_timings(args.source, args.output)


if __name__ == "__main__":
    main()
