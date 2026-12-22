#!/usr/bin/env python3
"""Optional W&B / Training-Log Plot Exporter for Paper Training Dynamics Figures.

Extracts step-by-step RLVR / GRPD telemetry (Mean Reward, Policy Loss, Teacher-Student
LogRatio, and T1/T2 Conflict Rates) either directly from Weights & Biases runs or
offline from saved ``train_*.log`` files, writing publication-ready vector PDFs into
``papers/draft/figures/``:
1. ``fig_wandb_phase5b_dynamics.pdf``: Smoothed Mean Reward & Policy Loss across runs.
2. ``fig_wandb_teacher_logratio.pdf``: Teacher-Student LogRatio & T1/T2 conflict telemetry
   contrasting unaligned 14B vs. protocol-aligned 7B iterative teachers.

Usage (Offline from training logs on GPU server):
    python scripts/export_wandb_paper_plots.py --log-dir .

Usage (Online via Weights & Biases API):
    WANDB_API_KEY=... python scripts/export_wandb_paper_plots.py \
        --wandb-entity rl4aa --wandb-project ask-the-database
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)

_STEP_RE = re.compile(
    r"Step\s+(?P<step>\d+)/(?P<total>\d+).*?"
    r"Mean Reward:\s*(?P<reward>[-+]?\d+(?:\.\d+)?).*?"
    r"Policy Loss:\s*(?P<loss>[-+]?\d+(?:\.\d+)?)"
)
_LOGRATIO_RE = re.compile(r"LogRatio:\s*(?P<val>[-+]?\d+(?:\.\d+)?)")
_T1_RE = re.compile(r"T1 Conf:\s*(?P<val>[-+]?\d+(?:\.\d+)?)")
_T2_RE = re.compile(r"T2 Conf:\s*(?P<val>[-+]?\d+(?:\.\d+)?)")

DEFAULT_LOG_MAP: dict[str, tuple[str, str]] = {
    "C1 Pure GRPO": ("train_c1_grpo.log", "#1f6feb"),
    "C6-14B (Unaligned)": ("train_c6_14b_grpd.log", "#c0392b"),
    "C6-Iter-R2 (7B R1)": ("train_c6_iter_r2_grpd.log", "#6f42c1"),
    "Enterprise GRPD": ("train_enterprise_grpd_v2.log", "#0e8a7d"),
}


def _rolling_mean(values: list[float], window: int = 10) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if len(arr) < window or window <= 1:
        return arr
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="same")


def parse_training_log(log_path: Path) -> dict[str, list[float]]:
    """Parse per-step reward, loss, LogRatio, and T1/T2 conflict telemetry from a log file."""
    data: dict[str, list[float]] = {
        "step": [],
        "reward": [],
        "loss": [],
        "log_ratio": [],
        "t1_conf": [],
        "t2_conf": [],
    }
    if not log_path.is_file():
        return data

    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = _STEP_RE.search(line)
        if not m:
            continue
        data["step"].append(float(m.group("step")))
        data["reward"].append(float(m.group("reward")))
        data["loss"].append(float(m.group("loss")))
        lr_m = _LOGRATIO_RE.search(line)
        t1_m = _T1_RE.search(line)
        t2_m = _T2_RE.search(line)
        data["log_ratio"].append(float(lr_m.group("val")) if lr_m else float("nan"))
        data["t1_conf"].append(float(t1_m.group("val")) if t1_m else float("nan"))
        data["t2_conf"].append(float(t2_m.group("val")) if t2_m else float("nan"))
    return data


def fetch_wandb_runs(
    entity: str,
    project: str,
    run_names: dict[str, str],
) -> dict[str, dict[str, list[float]]]:
    """Fetch per-step training metrics directly from Weights & Biases API."""
    import wandb  # lazy import

    api = wandb.Api()
    runs = api.runs(f"{entity}/{project}")
    by_name: dict[str, Any] = {r.name: r for r in runs}
    extracted: dict[str, dict[str, list[float]]] = {}

    for label, run_name in run_names.items():
        run = by_name.get(run_name)
        if run is None:
            continue
        hist = run.history(samples=500)
        steps = hist.get("_step", hist.index).tolist()
        rewards = hist.get("train/mean_reward", hist.get("mean_reward", [])).tolist()
        losses = hist.get("train/policy_loss", hist.get("policy_loss", [])).tolist()
        log_ratios = (
            hist.get("distillation/log_ratio", []).tolist()
            if "distillation/log_ratio" in hist
            else []
        )
        t1 = (
            hist.get("distillation/t1_conflict", []).tolist()
            if "distillation/t1_conflict" in hist
            else []
        )
        t2 = (
            hist.get("distillation/t2_conflict", []).tolist()
            if "distillation/t2_conflict" in hist
            else []
        )
        extracted[label] = {
            "step": [float(s) for s in steps],
            "reward": [float(v) for v in rewards],
            "loss": [float(v) for v in losses],
            "log_ratio": [float(v) for v in log_ratios],
            "t1_conf": [float(v) for v in t1],
            "t2_conf": [float(v) for v in t2],
        }
    return extracted


def plot_dynamics(
    series: dict[str, dict[str, list[float]]],
    out_dir: Path,
    window: int = 10,
) -> None:
    """Render Mean Reward / Policy Loss and Teacher LogRatio / Conflict plots."""
    color_map = {k: v[1] for k, v in DEFAULT_LOG_MAP.items()}

    # 1. Reward & Policy Loss dynamics
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.6))
    plotted_any = False
    for label, d in series.items():
        if not d["step"] or not d["reward"]:
            continue
        plotted_any = True
        c = color_map.get(label, "#475569")
        steps = np.asarray(d["step"])
        ax1.plot(steps, _rolling_mean(d["reward"], window), label=label, color=c, lw=1.8)
        ax2.plot(steps, _rolling_mean(d["loss"], window), label=label, color=c, lw=1.8)

    if plotted_any:
        ax1.set_xlabel("Optimization Step")
        ax1.set_ylabel("Mean Episode Reward (Smoothed)")
        ax1.set_title("(a) Multi-Turn Verifiable Reward Progression")
        ax1.grid(linestyle=":", alpha=0.5)
        ax1.legend(loc="lower right", fontsize=7.5)

        ax2.set_xlabel("Optimization Step")
        ax2.set_ylabel("Composite Policy Loss (Smoothed)")
        ax2.set_title("(b) GRPO / GRPD Policy Loss Trajectory")
        ax2.grid(linestyle=":", alpha=0.5)
        ax2.legend(loc="upper right", fontsize=7.5)

        fig.tight_layout(pad=0.6)
        fig.savefig(out_dir / "fig_wandb_phase5b_dynamics.pdf", bbox_inches="tight")
    plt.close(fig)

    # 2. Teacher-Student LogRatio & T1/T2 Conflict telemetry
    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(10.6, 3.6))
    plotted_dist = False
    for label, d in series.items():
        if not d["step"] or not d["log_ratio"]:
            continue
        lr_arr = np.asarray(d["log_ratio"], dtype=float)
        valid = np.isfinite(lr_arr)
        if not np.any(valid):
            continue
        plotted_dist = True
        c = color_map.get(label, "#475569")
        steps = np.asarray(d["step"])[valid]
        ax3.plot(steps, _rolling_mean(lr_arr[valid].tolist(), window), label=label, color=c, lw=1.8)
        if d["t1_conf"]:
            t1_arr = np.asarray(d["t1_conf"], dtype=float)[valid]
            ax4.plot(
                steps,
                _rolling_mean(t1_arr.tolist(), window),
                label=f"{label} (T1)",
                color=c,
                lw=1.6,
            )

    if plotted_dist:
        ax3.axhline(0.0, color="#64748b", linestyle="--", lw=1.0)
        ax3.set_xlabel("Optimization Step")
        ax3.set_ylabel("Mean log(pi_T / pi_theta) [nats/tok]")
        ax3.set_title("(a) Teacher-Student Log-Ratio Alignment")
        ax3.grid(linestyle=":", alpha=0.5)
        ax3.legend(loc="lower right", fontsize=7.5)

        ax4.set_xlabel("Optimization Step")
        ax4.set_ylabel("T1 Token Conflict Rate")
        ax4.set_title("(b) Sign-Aligned ReLU Gating Conflict Rate")
        ax4.grid(linestyle=":", alpha=0.5)
        ax4.legend(loc="upper right", fontsize=7.5)

        fig2.tight_layout(pad=0.6)
        fig2.savefig(out_dir / "fig_wandb_teacher_logratio.pdf", bbox_inches="tight")
    plt.close(fig2)


def main() -> None:
    """Export training dynamics plots from W&B or local training logs."""
    parser = argparse.ArgumentParser(
        description="Export W&B or local log curves for paper figures."
    )
    parser.add_argument(
        "--log-dir", type=Path, default=None, help="Directory containing train_*.log files."
    )
    parser.add_argument("--wandb-entity", type=str, default=None, help="W&B entity (e.g. rl4aa).")
    parser.add_argument(
        "--wandb-project", type=str, default="ask-the-database", help="W&B project name."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("papers/draft/figures"), help="Output figure dir."
    )
    parser.add_argument("--smooth-window", type=int, default=10, help="Rolling mean window size.")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    series: dict[str, dict[str, list[float]]] = {}

    if args.wandb_entity:
        run_names = {
            "C1 Pure GRPO": "rlvr_c1_pure_grpo",
            "C6-14B (Unaligned)": "rlvr_c6_14b_grpd",
            "C6-Iter-R2 (7B R1)": "rlvr_c6_iter_r2_grpd",
            "Enterprise GRPD": "rlvr_enterprise_grpd",
        }
        series = fetch_wandb_runs(args.wandb_entity, args.wandb_project, run_names)
    elif args.log_dir:
        for label, (fname, _) in DEFAULT_LOG_MAP.items():
            parsed = parse_training_log(args.log_dir / fname)
            if parsed["step"]:
                series[label] = parsed
    else:
        raise SystemExit("Provide either --log-dir <path> or --wandb-entity <entity>.")

    if not series:
        raise SystemExit("No matching training runs or logs found.")

    plot_dynamics(series, out_dir=args.output_dir, window=args.smooth_window)
    print(f"Exported W&B/log dynamics plots to {args.output_dir.resolve()} for {len(series)} runs.")


if __name__ == "__main__":
    main()
