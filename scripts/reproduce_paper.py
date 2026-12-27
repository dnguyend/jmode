"""Run the paper examples on CPU and collect their figures, tables and source data."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter

from paper_workflows import EXAMPLES, IPCA_INPUT, PAPER_RING_CASES, REPO, SECTION7_CASES, read_json, write_json


REQUIRED_FILES = {
    "ambient_adjoint_example": ("ambient_adjoint_example.json", "ambient_adjoint_trace.npz",
                                "ambient_adjoint_comparison.pdf", "ambient_adjoint_comparison_table.tex"),
    "linkage_5": ("constrained_dyn_5.pdf", "constrained_dyn_5.npz", "linkage_5_trajectory.pdf"),
    "linkage_20": ("constrained_dyn_20.pdf", "constrained_dyn_20.npz", "linkage_20_snapshots.pdf"),
    "linkage_accuracy": ("adjoint_accuracy.csv", "adjoint_accuracy_table.tex"),
    "linkage_order": ("step_size_convergence.csv", "step_size_convergence_summary.json",
                      "step_size_convergence.pdf", "step_size_convergence_figure.tex", "step_size_order_table.tex"),
    "linkage_baselines": ("comparison.json", "linkage_baseline_comparison_table.tex",
                          "linkage_transpose_tolerance_table.tex"),
    **{f"ring_fit_{label}": ("run.json", "preset.json") for label in PAPER_RING_CASES},
    **{f"ring_timing_{m}": ("timing.json",) for m in (5, 15)},
    "ring_tables": ("selected_fit_table.tex", "selected_fit_summary.json", "adjoint_storage_timing_table.tex",
                    "adjoint_storage_timing.json", "ring_restart_history_table.tex", "ring_restart_history.json",
                    "adjoint_scaling.pdf", "adjoint_scaling.csv", "adjoint_scaling_figure.tex",
                    *(f"ring_convergence_{label}.pdf" for label in PAPER_RING_CASES)),
    "ipca_panel": ("simulated/ipca_panels_RR.npy", "simulated/ipca_panels_ZR.npy"),
    "ipca_first_period": ("training_scores.npz", "training_progress.pdf", "training_progress_first_period_detail.pdf"),
    "ipca_windows": ("training_scores.npz", "r2_summary.json", "r2_summary.tex", "r2_by_window.pdf",
                     "adjoint_accuracy_table.tex"),
    "ipca_large": ("adjoint_jvp_error_table.tex", "convergence.pdf", "training_scores.npz"),
}

COLLECTION = {
    "ambient_adjoint_example.json": "ambient_adjoint_example/ambient_adjoint_example.json",
    "ambient_adjoint_comparison.pdf": "ambient_adjoint_example/ambient_adjoint_comparison.pdf",
    "ambient_adjoint_comparison_table.tex": "ambient_adjoint_example/ambient_adjoint_comparison_table.tex",
    "constrained_dyn_5.pdf": "linkage_5/constrained_dyn_5.pdf",
    "linkage_5_trajectory.pdf": "linkage_5/linkage_5_trajectory.pdf",
    "constrained_dyn_20.pdf": "linkage_20/constrained_dyn_20.pdf",
    "linkage_20_snapshots.pdf": "linkage_20/linkage_20_snapshots.pdf",
    "linkage_adjoint_accuracy_table.tex": "linkage_accuracy/adjoint_accuracy_table.tex",
    "step_size_convergence.pdf": "linkage_order/step_size_convergence.pdf",
    "step_size_convergence_figure.tex": "linkage_order/step_size_convergence_figure.tex",
    "step_size_order_table.tex": "linkage_order/step_size_order_table.tex",
    "linkage_baseline_comparison_table.tex": "linkage_baselines/linkage_baseline_comparison_table.tex",
    "linkage_transpose_tolerance_table.tex": "linkage_baselines/linkage_transpose_tolerance_table.tex",
    "selected_fit_table.tex": "ring_tables/selected_fit_table.tex",
    "adjoint_storage_timing_table.tex": "ring_tables/adjoint_storage_timing_table.tex",
    "ring_restart_history_table.tex": "ring_tables/ring_restart_history_table.tex",
    "adjoint_scaling.pdf": "ring_tables/adjoint_scaling.pdf",
    "adjoint_scaling_figure.tex": "ring_tables/adjoint_scaling_figure.tex",
    **{f"ring_convergence_{label}.pdf": f"ring_tables/ring_convergence_{label}.pdf" for label in PAPER_RING_CASES},
    "training_progress_first_period_detail.pdf": "ipca_first_period/training_progress_first_period_detail.pdf",
    "r2_by_window.pdf": "ipca_windows/r2_by_window.pdf",
    "neural_ipca_r2_summary.tex": "ipca_windows/r2_summary.tex",
    "neural_ipca_adjoint_accuracy_table.tex": "ipca_windows/adjoint_accuracy_table.tex",
    "neural_ipca_large_adjoint_jvp_error_table.tex": "ipca_large/adjoint_jvp_error_table.tex",
    "neural_ipca_large_convergence.pdf": "ipca_large/convergence.pdf",
}

IPCA_ASSETS = (
    IPCA_INPUT / "ipca_panels_ZZ.npy",
    IPCA_INPUT / "ipca_panels_n_inss.npy",
    IPCA_INPUT / "reports/alp_gen.msgpack",
)


def fingerprint():
    sources = [Path(__file__), Path(__file__).with_name("paper_workflows.py"), SECTION7_CASES,
               *REPO.joinpath("jmode").rglob("*.py"), REPO / "tests/benettin_qr.py"]
    for directory in ("constrained_dynamics", "lyapunov_exponents", "neural_ipca"):
        sources.extend((EXAMPLES / directory).glob("*.py"))
    sources.extend(EXAMPLES / "neural_ipca" / f"{name}.ipynb" for name in (
        "neural_ipca_one_period", "neural_ipca_expanding_windows", "neural_ipca_synthetic_large"))
    digest = sha256()
    for path in sorted({path.absolute() for path in (*sources, *IPCA_ASSETS)}):
        digest.update(str(path.relative_to(REPO)).encode() + b"\0")
        with path.open("rb") as stream:
            digest.update(file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def environment(root):
    env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONUNBUFFERED="1", JAX_PLATFORMS="cpu",
               JAX_ENABLE_X64="true", MPLBACKEND="Agg", MPLCONFIGDIR=str(root / ".work/matplotlib"))
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    git_commit = None
    if shutil.which("git"):
        committed = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True)
        if committed.returncode == 0:
            git_commit = committed.stdout.strip()
    settings = dict(
        python=platform.python_version(), system=platform.platform(), processor=platform.processor(),
        cpu_count=os.cpu_count(), cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        git_commit=git_commit,
        packages={package: version(package) for package in
                  ("jax", "jaxlib", "flax", "numpy", "scipy", "optax", "matplotlib", "ipython")},
        backend=env["JAX_PLATFORMS"], blas_threads=env["OPENBLAS_NUM_THREADS"],
        xla_flags=env.get("XLA_FLAGS", ""), source_and_input_sha256=fingerprint(),
    )
    return env, settings


def check_outputs(stage, directory):
    missing = [name for name in REQUIRED_FILES[stage]
               if not (directory / name).is_file() or (directory / name).stat().st_size == 0]
    if missing:
        raise RuntimeError(f"Stage {stage} did not produce {', '.join(missing)}")


@contextmanager
def run_lock(root):
    # On Unix, the lock also releases if the process is interrupted.
    if os.name == "posix":
        import fcntl

        with (root / ".work/lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f"A paper run is already using {root}") from None
            yield
    else:
        yield


def reproduce(root, mode, resume):
    manifest_path = root / "manifest.json"
    if resume and not manifest_path.is_file():
        raise FileNotFoundError(f"No run manifest to resume at {manifest_path}")
    if not resume and root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Choose a fresh output directory or use --resume for {root}")
    (root / ".work").mkdir(parents=True, exist_ok=True)
    env, settings = environment(root)
    with run_lock(root):
        if resume:
            manifest = read_json(manifest_path)
            if manifest["mode"] != mode or manifest["environment"] != settings:
                raise ValueError("Resume requires the original mode, source, inputs and CPU environment")
        else:
            manifest = dict(mode=mode, environment=settings, stages={})
            write_json(manifest_path, manifest)

        for stage in REQUIRED_FILES:
            completed = root / stage
            if completed.exists():
                check_outputs(stage, completed)
                print(f"Reuse {stage}", flush=True)
                record = manifest["stages"].setdefault(stage, {})
                record.update(status="complete", directory=stage)
                write_json(manifest_path, manifest)
                continue

            if stage in {"ipca_windows", "linkage_accuracy"}:
                work = root / ".work" / stage
                work.mkdir(exist_ok=True)
            else:
                work = Path(tempfile.mkdtemp(prefix=f"{stage}-", dir=root / ".work"))
            log = work / "stage.log"
            record = dict(status="running", directory=str(work.relative_to(root)))
            manifest["stages"][stage] = record
            write_json(manifest_path, manifest)
            print(f"Run {stage} | {log}", flush=True)
            start = perf_counter()
            try:
                with log.open("a", encoding="utf-8") as stream:
                    subprocess.run([sys.executable, "-u", str(Path(__file__).with_name("paper_workflows.py")),
                                    stage, str(work), str(root), mode], cwd=REPO, env=env, check=True,
                                   stdout=stream, stderr=subprocess.STDOUT)
                check_outputs(stage, work)
                work.rename(completed)
            except (subprocess.CalledProcessError, RuntimeError, OSError, KeyboardInterrupt) as error:
                record.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                              seconds=perf_counter() - start)
                write_json(manifest_path, manifest)
                if isinstance(error, KeyboardInterrupt):
                    raise
                raise RuntimeError(f"Stage {stage} failed. See {log}") from error
            record.update(status="complete", directory=stage, seconds=perf_counter() - start)
            write_json(manifest_path, manifest)

        collected = root / "paper_files"
        collected.mkdir(exist_ok=True)
        for name, source in COLLECTION.items():
            shutil.copyfile(root / source, collected / name)
        manifest["paper_files"] = {name: dict(file=f"paper_files/{name}", source=source)
                                   for name, source in COLLECTION.items()}
        write_json(manifest_path, manifest)
        print(f"Paper files in {collected}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="exercise each workflow with shorter runs")
    mode.add_argument("--full", action="store_true", help="run the paper experiments and timings")
    parser.add_argument("--output-dir", type=Path, help="write results to this directory")
    parser.add_argument("--resume", action="store_true", help="continue the run in --output-dir")
    args = parser.parse_args()
    selected = "smoke" if args.smoke else "full"
    output = args.output_dir or REPO / "output" / ("paper_smoke" if args.smoke else "paper")
    try:
        reproduce(output.resolve(), selected, args.resume)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
