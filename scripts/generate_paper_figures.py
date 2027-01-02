#!/usr/bin/env python3
"""Generate publication-quality architecture diagrams and live empirical figures for the paper.

Writes vector PDFs (plus preview PNGs when requested) into ``papers/draft/figures/``:
1. ``fig_system_architecture.pdf``: End-to-end 5-stage post-training & evaluation architecture.
2. ``fig_dual_adapter_grpd.pdf``: Dual-Adapter Weight-Shared Privileged GRPD architecture.
3. ``fig_sql_zero_synthesis.pdf``: SQL-Zero Enterprise DBT synthesis & bounded-slice pipeline.
4. ``fig_phase5a_5b_comparison.pdf``: Live Phase 5A (7-condition) & Phase 5B (5-teacher) results.
5. ``fig_spider2_enterprise_transfer.pdf``: Spider 2.0-SQLite transfer & Gate M1 synthesis metrics.

Usage:
    python scripts/generate_paper_figures.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

# Publication typography and palette (colorblind-safe Okabe-Ito inspired)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

BLUE = "#1f6feb"
NAVY = "#1b365d"
TEAL = "#0e8a7d"
ORANGE = "#d97706"
RED = "#c0392b"
PURPLE = "#6f42c1"
SLATE = "#475569"
LIGHT_BG = "#f8fafc"
BORDER = "#cbd5e1"


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    facecolor: str,
    edgecolor: str,
    title_color: str = "#ffffff",
    header_frac: float = 0.34,
    fontsize_title: float = 8.2,
    fontsize_body: float = 7.4,
) -> None:
    """Draw a clean rounded architectural card with colored header strip."""
    # Main card background
    card = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor="#ffffff",
        edgecolor=edgecolor,
        linewidth=1.4,
        zorder=2,
    )
    ax.add_patch(card)

    # Header bar
    hh = h * header_frac
    header = mpatches.FancyBboxPatch(
        (x, y + h - hh),
        w,
        hh,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.0,
        zorder=3,
    )
    ax.add_patch(header)

    ax.text(
        x + w / 2,
        y + h - hh / 2,
        title,
        ha="center",
        va="center",
        color=title_color,
        fontsize=fontsize_title,
        fontweight="bold",
        zorder=4,
    )
    ax.text(
        x + w / 2,
        y + (h - hh) / 2,
        body,
        ha="center",
        va="center",
        color="#1e293b",
        fontsize=fontsize_body,
        linespacing=1.28,
        zorder=4,
    )


def _arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    label: str = "",
    color: str = SLATE,
    rad: float = 0.0,
    ls: str = "-",
    label_offset: tuple[float, float] = (0.0, 0.025),
) -> None:
    """Draw an annotated connector arrow."""
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops={
            "arrowstyle": "-|>,head_length=0.55,head_width=0.32",
            "color": color,
            "lw": 1.5,
            "linestyle": ls,
            "connectionstyle": f"arc3,rad={rad}",
        },
        zorder=5,
    )
    if label:
        mx = (x1 + x2) / 2 + label_offset[0]
        my = (y1 + y2) / 2 + label_offset[1]
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=7.0,
            color=color,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.16", "fc": "#ffffff", "ec": "none", "alpha": 0.9},
            zorder=6,
        )


def generate_system_architecture(out_dir: Path, save_png: bool) -> None:
    """Figure 1: End-to-End 5-Stage Post-Training & Evaluation Architecture."""
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Background band for Training Pipeline (top) and Evaluation & Serving (bottom)
    train_band = mpatches.FancyBboxPatch(
        (0.01, 0.45),
        0.98,
        0.52,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#f1f5f9",
        edgecolor="#cbd5e1",
        linewidth=1.0,
        zorder=0,
    )
    eval_band = mpatches.FancyBboxPatch(
        (0.01, 0.03),
        0.98,
        0.34,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        linewidth=1.0,
        zorder=0,
    )
    ax.add_patch(train_band)
    ax.add_patch(eval_band)

    ax.text(
        0.025,
        0.945,
        "POST-TRAINING PROGRESSION (Single 48 GB RTX A6000, Qwen2.5-Coder-7B-Instruct + PEFT LoRA r=16)",
        fontsize=8.2,
        fontweight="bold",
        color=NAVY,
        va="center",
    )
    ax.text(
        0.025,
        0.052,
        "MULTI-TIER EVALUATION, VERIFICATION & PRODUCTION DEPLOYMENT (HF Hub v2.0.0)",
        fontsize=8.0,
        fontweight="bold",
        color=NAVY,
        va="center",
    )

    # Top row: 5 post-training stages (crisp gaps for arrows)
    bw, bh, y0 = 0.156, 0.40, 0.495
    xs = [0.024, 0.223, 0.422, 0.621, 0.820]

    _draw_box(
        ax,
        xs[0],
        y0,
        bw,
        bh,
        "Stage 1: Harness-Zero",
        "In-flight procedural\nreviewer K_SQL\n(zero gold leakage)\n\nC0: 47.10% TS\n68.67% VA",
        facecolor=NAVY,
        edgecolor=NAVY,
    )
    _draw_box(
        ax,
        xs[1],
        y0,
        bw,
        bh,
        "Stage 2: Multi-Turn RLVR",
        "GRPO / DAPO / GSPO\n4-tier mutation rubric\n105-DB shuffle, std>=0.15\n\nC1: 68.47% TS\n94.68% VA",
        facecolor=BLUE,
        edgecolor=BLUE,
    )
    _draw_box(
        ax,
        xs[2],
        y0,
        bw,
        bh,
        "Stage 3: Iterative GRPD",
        "Dual-adapter OPDVR\nFrozen RL teacher +\nPrivileged Oracle DDL\n\nC6-Iter-R2: 70.02% TS\n106.01% Live 14B Parity",
        facecolor=PURPLE,
        edgecolor=PURPLE,
    )
    _draw_box(
        ax,
        xs[3],
        y0,
        bw,
        bh,
        "Stage 4: SQL-Zero Synth",
        "49 Spider 2.0-DBT DBs\nSample-row Challenger\nBounded-slice R_TS\n\n605 Verified Tasks\n85.79% Unique AST",
        facecolor=ORANGE,
        edgecolor=ORANGE,
    )
    _draw_box(
        ax,
        xs[4],
        y0,
        bw,
        bh,
        "Stage 5: Enterprise GRPD",
        "Warm-start C6-Iter-R2\nGold-Subgraph DDL +\n40% Spider 1.0 anchors\n\n70.02% TS | 95.55% VA\n68.89% Spider 2.0 VA",
        facecolor=TEAL,
        edgecolor=TEAL,
    )

    for i in range(4):
        _arrow(ax, xs[i] + bw + 0.013, y0 + bh / 2, xs[i + 1] - 0.013, y0 + bh / 2, color=NAVY)

    # Bottom row: 4 evaluation / verification / release cards
    ebw, ebh, ey0 = 0.205, 0.235, 0.098
    exs = [0.026, 0.273, 0.520, 0.767]

    _draw_box(
        ax,
        exs[0],
        ey0,
        ebw,
        ebh,
        "Zero-Budget Micro-Harness",
        "35 in-memory dual-mutation\nfixtures (5 error traps)\n35/35 in 23-69 ms | rho=1.000",
        facecolor=SLATE,
        edgecolor=SLATE,
        header_frac=0.36,
    )
    _draw_box(
        ax,
        exs[1],
        ey0,
        ebw,
        ebh,
        "Spider 1.0 Dev (N=1,034)",
        "Mutation Test-Suite (TS)\n70.02% TS | 73.69% EX\n95.55% VA | 1.10% MRR",
        facecolor=BLUE,
        edgecolor=BLUE,
        header_frac=0.36,
    )
    _draw_box(
        ax,
        exs[2],
        ey0,
        ebw,
        ebh,
        "Spider 2.0-SQLite (N=135)",
        "20-80+ table OOD schemas\n68.89% VA (+4.45 pp lift)\n2.96% EX (harness ceiling #128)",
        facecolor=ORANGE,
        edgecolor=ORANGE,
        header_frac=0.36,
    )
    _draw_box(
        ax,
        exs[3],
        ey0,
        ebw,
        ebh,
        "Compound Verifier & HF Hub",
        "LLM-as-a-Verifier (BoN logit)\nTrajectory Verifier (+8.13 pp)\nHF v2.0.0: enterprise_grpd",
        facecolor=TEAL,
        edgecolor=TEAL,
        header_frac=0.36,
    )

    # Vertical connectors from Stage 5 to bottom row
    _arrow(ax, xs[4] + bw / 2, y0 - 0.015, exs[3] + ebw / 2, ey0 + ebh + 0.015, color=TEAL)
    _arrow(
        ax,
        xs[4] + bw * 0.25,
        y0 - 0.015,
        exs[2] + ebw / 2,
        ey0 + ebh + 0.015,
        color=ORANGE,
        ls="--",
    )
    _arrow(ax, xs[2] + bw / 2, y0 - 0.015, exs[1] + ebw / 2, ey0 + ebh + 0.015, color=BLUE, ls="--")
    _arrow(
        ax, xs[0] + bw / 2, y0 - 0.015, exs[0] + ebw / 2, ey0 + ebh + 0.015, color=SLATE, ls="--"
    )

    fig.tight_layout(pad=0.2)
    fig.savefig(out_dir / "fig_system_architecture.pdf", bbox_inches="tight")
    if save_png:
        fig.savefig(out_dir / "fig_system_architecture.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def generate_dual_adapter_grpd(out_dir: Path, save_png: bool) -> None:
    """Figure 2: Dual-Adapter Weight-Shared Privileged GRPD Architecture."""
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Shared base model central pillar
    base_box = mpatches.FancyBboxPatch(
        (0.03, 0.36),
        0.24,
        0.28,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor="#e2e8f0",
        edgecolor=NAVY,
        linewidth=1.8,
        zorder=2,
    )
    ax.add_patch(base_box)
    ax.text(
        0.15,
        0.50,
        "Shared Frozen Base\nQwen2.5-Coder-7B\n(bfloat16, SDPA)\n\nSingle-GPU Footprint\n(~100 MB per LoRA)",
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=NAVY,
        zorder=3,
    )

    # Top path: Trainable Student Adapter
    _draw_box(
        ax,
        0.33,
        0.66,
        0.27,
        0.27,
        "Student Adapter: 'default' (Trainable)",
        "Unprivileged prompt (zero upfront DDL)\nInteractive multi-turn tool loop (G=4, B=5)\ninspect_schema -> sample_data -> execute_sql\nOutputs log pi_theta(y_t | x, h_t)",
        facecolor=BLUE,
        edgecolor=BLUE,
        header_frac=0.30,
    )

    # Bottom path: Frozen Privileged Teacher Adapter
    _draw_box(
        ax,
        0.33,
        0.07,
        0.27,
        0.27,
        "Teacher Adapter: 'teacher_sft' (Frozen)",
        "Privileged prompt (+ Oracle / Gold-Subgraph DDL)\nProtocol-aligned RL checkpoint (R1 / C6-Iter-R2)\nEvaluated teacher-forced on student tokens y_t\nOutputs log pi_T(y_t | x, S_gold, h_t)",
        facecolor=PURPLE,
        edgecolor=PURPLE,
        header_frac=0.30,
    )

    # Middle-right: Verifiable Sandbox & Group Advantages
    _draw_box(
        ax,
        0.67,
        0.66,
        0.30,
        0.27,
        "Verifiable SQLite Sandbox & GRPO",
        "4-tier reward: R_syntax + R_schema + R_TS + R_eff\nGroup advantage A_i = (R_i - mu) / (std + eps)\nFloor: min_reward_std = 0.15\nPrevents turn-penalty advantage inversion",
        facecolor=TEAL,
        edgecolor=TEAL,
        header_frac=0.30,
    )

    # Bottom-right: Sign-Aligned ReLU Gate & Composite Loss
    _draw_box(
        ax,
        0.67,
        0.07,
        0.30,
        0.46,
        "Sign-Aligned ReLU GRPD Objective",
        "1. Symmetric Log-Ratio Clamp:\n   delta_t = clip(log pi_T - log pi_theta, -2, +2)\n\n2. Sign-Aligned ReLU Gate:\n   r_t = A_i * ReLU(sign(A_i) * delta_t)\n   (Zero penalty on valid alt SQL when pi_theta > pi_T)\n\n3. Bounded Composite Loss:\n   L = L_GRPO + 0.2 * L_distill\n   Updates ONLY 'default' LoRA weights",
        facecolor=ORANGE,
        edgecolor=ORANGE,
        header_frac=0.19,
        fontsize_body=7.3,
    )

    # Arrows
    _arrow(
        ax,
        0.275,
        0.56,
        0.325,
        0.78,
        label="activate\n'default'",
        color=BLUE,
        label_offset=(-0.015, 0.05),
    )
    _arrow(
        ax,
        0.275,
        0.44,
        0.325,
        0.22,
        label="swap to\n'teacher_sft'",
        color=PURPLE,
        label_offset=(-0.015, -0.05),
    )
    _arrow(ax, 0.605, 0.80, 0.665, 0.80, label="y_1..y_G", color=TEAL, label_offset=(0.0, 0.04))
    _arrow(ax, 0.605, 0.21, 0.665, 0.21, label="log pi_T", color=PURPLE, label_offset=(0.0, 0.04))
    _arrow(
        ax,
        0.465,
        0.655,
        0.465,
        0.35,
        label="same y_t\n(1-to-1 mask)",
        color=SLATE,
        ls="--",
        label_offset=(0.085, 0.0),
    )
    _arrow(ax, 0.82, 0.655, 0.82, 0.54, label="A_i & mask", color=TEAL, label_offset=(0.06, 0.0))

    fig.tight_layout(pad=0.2)
    fig.savefig(out_dir / "fig_dual_adapter_grpd.pdf", bbox_inches="tight")
    if save_png:
        fig.savefig(out_dir / "fig_dual_adapter_grpd.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def generate_sql_zero_synthesis(out_dir: Path, save_png: bool) -> None:
    """Figure 3: SQL-Zero Enterprise Task Synthesis & Bounded-Slice Mutation Pipeline."""
    fig, ax = plt.subplots(figsize=(11.2, 3.6))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    bw, bh, y0 = 0.156, 0.64, 0.20
    xs = [0.024, 0.223, 0.422, 0.621, 0.820]

    _draw_box(
        ax,
        xs[0],
        y0,
        bw,
        bh,
        "1. Canonical DB Discovery",
        "49 Spider 2.0-DBT DBs\nExcludes tests/ & solution/\ngold.sqlite fixtures;\ndeduplicates DB stems\n\nSubgraphSchemaSampler\n+ 2 sample rows/table",
        facecolor=NAVY,
        edgecolor=NAVY,
        header_frac=0.26,
    )
    _draw_box(
        ax,
        xs[1],
        y0,
        bw,
        bh,
        "2. Hybrid Challenger",
        "Neural Challenger\n(c6_iter_r2_grpd, 20/DB)\nacross 14 analytical tiers\n+ 3-table subgraphs\n+ 14 catalog backups\n\n2,366 raw candidates",
        facecolor=BLUE,
        edgecolor=BLUE,
        header_frac=0.26,
    )
    _draw_box(
        ax,
        xs[2],
        y0,
        bw,
        bh,
        "3. Verify-Before-Dedup",
        "Neural-first ordering\nSQLTemplateMasker AST\nRead-only + leak check\nGlobal template cap <=4\n(with DB coverage floor)\n\nFailed SQL never evicts\nvalid template backups",
        facecolor=PURPLE,
        edgecolor=PURPLE,
        header_frac=0.26,
    )
    _draw_box(
        ax,
        xs[3],
        y0,
        bw,
        bh,
        "4. Bounded-Slice R_TS",
        "In-memory :memory: copy\n<=2,000 rows/gold table\nNon-empty / non-NULL\nK=3 row-drop mutations\nGold-Subgraph DDL check\n(<=2,500 tokens: 100%)",
        facecolor=ORANGE,
        edgecolor=ORANGE,
        header_frac=0.26,
    )
    _draw_box(
        ax,
        xs[4],
        y0,
        bw,
        bh,
        "5. Gate M1 Corpus & GRPD",
        "605 verified tasks\n(553 neural / 52 catalog)\n47/49 DBs | 85.79% uniq\n89.75% complex SQL\n\nMixed w/ 40% Spider 1.0\n-> enterprise_grpd",
        facecolor=TEAL,
        edgecolor=TEAL,
        header_frac=0.26,
    )

    for i in range(4):
        _arrow(ax, xs[i] + bw + 0.013, y0 + bh / 2, xs[i + 1] - 0.013, y0 + bh / 2, color=NAVY)

    ax.text(
        0.5,
        0.92,
        "Autonomous Offline Enterprise Task Synthesis Pipeline (SQL-Zero Adaptation + Bounded-Slice Mutation Verification)",
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color=NAVY,
    )
    ax.text(
        0.5,
        0.08,
        "Gate M1 Verified Outcome: All 6 Pre-Registered Quality Sub-Criteria PASSED  |  Published as chrisjcc/ask-the-database (enterprise_synthesized)",
        ha="center",
        va="center",
        fontsize=7.8,
        color=TEAL,
        fontweight="bold",
    )

    fig.tight_layout(pad=0.2)
    fig.savefig(out_dir / "fig_sql_zero_synthesis.pdf", bbox_inches="tight")
    if save_png:
        fig.savefig(out_dir / "fig_sql_zero_synthesis.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def generate_phase5a_5b_comparison(out_dir: Path, save_png: bool) -> None:
    """Figure 4: Live Phase 5A (7-Condition) and Phase 5B + Enterprise GRPD Spider 1.0 Results."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.2, 4.1), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    # --- Panel (a): Phase 5A 7-Condition Live Neural Study ---
    conds = [
        "C0\nSFT",
        "C1\nGRPO",
        "C2\nOPD",
        "C3\nOPDVR",
        "C4\nGRPD",
        "C5\nInv-GRPD",
        "C6\nPriv-SFT",
    ]
    ts_5a = [47.10, 68.47, 63.93, 58.41, 56.87, 46.81, 61.51]
    ex_5a = [49.71, 72.92, 67.70, 62.86, 60.74, 50.39, 65.57]
    va_5a = [68.67, 94.68, 90.33, 84.14, 80.08, 69.63, 83.66]

    x = np.arange(len(conds))
    w = 0.26
    b1 = ax1.bar(x - w, ts_5a, width=w, label="Test-Suite Acc (TS)", color=BLUE)
    b2 = ax1.bar(x, ex_5a, width=w, label="Execution Acc (EX)", color=TEAL, alpha=0.88)
    ax1.bar(
        x + w, va_5a, width=w, label="Valid SQL Rate (VA)", color="#cbd5e1", edgecolor=SLATE, lw=0.6
    )

    # Highlight C5 negative control bar in red
    b1[5].set_color(RED)
    b2[5].set_color("#e57373")

    for idx, val in enumerate(ts_5a):
        ax1.text(
            x[idx] - w,
            val + 1.0,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            fontweight="bold",
        )

    ax1.annotate(
        "+4.64 pp\n(Oracle DDL)",
        xy=(6 - w, 63.0),
        xytext=(5.85, 96.0),
        ha="center",
        fontsize=7.1,
        fontweight="bold",
        color=PURPLE,
        bbox={"boxstyle": "round,pad=0.2", "fc": "#ffffff", "ec": PURPLE, "lw": 0.7, "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": PURPLE, "lw": 1.1},
    )
    ax1.annotate(
        "Negative control\n(-0.29 pp vs C0)",
        xy=(5 - w, 49.0),
        xytext=(4.65, 92.0),
        ha="center",
        fontsize=6.8,
        fontweight="bold",
        color=RED,
        bbox={"boxstyle": "round,pad=0.2", "fc": "#ffffff", "ec": RED, "lw": 0.7, "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": RED, "lw": 1.0},
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(conds)
    ax1.set_ylim(25, 110)
    ax1.set_ylabel("Accuracy / Rate (%)")
    ax1.set_title("(a) Phase 5A: 7-Condition Study (Frozen 7B C0 Teacher)")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, ncol=3, fontsize=6.9)

    # --- Panel (b): Phase 5B 5-Teacher Ablation + Enterprise GRPD ---
    models_5b = [
        "C6-14B\n(Unaligned)",
        "C6-SFT\n(7B C0)",
        "C6-14B\n(Aligned)",
        "C6-Iter-R1\n(7B C1)",
        "C6-Iter-R2\n(7B R1)",
        "Enterprise\nGRPD",
    ]
    ts_5b = [54.16, 61.51, 66.63, 69.54, 70.02, 70.02]
    va_5b = [71.95, 83.66, 93.52, 94.58, 95.16, 95.55]
    colors_5b = [RED, SLATE, "#0ea5e9", BLUE, PURPLE, TEAL]

    x2 = np.arange(len(models_5b))
    bars_ts = ax2.bar(x2 - 0.17, ts_5b, width=0.34, color=colors_5b, label="Test-Suite Acc (TS)")
    ax2.bar(
        x2 + 0.17,
        va_5b,
        width=0.34,
        color="#e2e8f0",
        edgecolor=NAVY,
        lw=0.8,
        hatch="//",
        label="Valid SQL Rate (VA)",
    )

    for rect, val in zip(bars_ts, ts_5b, strict=True):
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            val + 0.9,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
        )
    ax2.text(
        x2[-1] + 0.17,
        va_5b[-1] + 0.9,
        "95.55%",
        ha="center",
        va="bottom",
        fontsize=7.0,
        fontweight="bold",
        color=TEAL,
    )

    ax2.axhline(68.47, color=BLUE, linestyle="--", linewidth=1.1, label="C1 Pure GRPO (68.47%)")
    ax2.axhline(
        64.73, color=ORANGE, linestyle="-.", linewidth=1.2, label="Live H4 98% Gate (64.73%)"
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(models_5b, fontsize=7.0)
    ax2.set_ylim(45, 110)
    ax2.set_ylabel("Spider 1.0 Dev Score (%)")
    ax2.set_title("(b) Phase 5B 5-Teacher Ablation & Enterprise GRPD")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.9, ncol=2)

    fig.tight_layout(pad=0.6)
    fig.savefig(out_dir / "fig_phase5a_5b_comparison.pdf", bbox_inches="tight")
    if save_png:
        fig.savefig(out_dir / "fig_phase5a_5b_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def generate_spider2_enterprise_transfer(out_dir: Path, save_png: bool) -> None:
    """Figure 5: Spider 2.0-SQLite Enterprise Transfer & Gate M1 Synthesis Composition."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.8, 3.8), gridspec_kw={"width_ratios": [1.0, 1.15]}
    )

    # --- Panel (a): Spider 2.0-SQLite (N=135) Progression ---
    labels = [
        "Earlier GSPO\nBaseline",
        "C6-Iter-R2\n(Zero-Shot)",
        "Enterprise GRPD\n(Promoted v2.0)",
    ]
    va_vals = [14.07, 64.44, 68.89]
    ex_vals = [0.74, 2.96, 2.96]

    x = np.arange(len(labels))
    w = 0.34
    bars_va = ax1.bar(
        x - w / 2, va_vals, width=w, color=[SLATE, PURPLE, TEAL], label="Valid Exec Rate (VA)"
    )
    bars_ex = ax1.bar(x + w / 2, ex_vals, width=w, color=ORANGE, label="Execution Acc (EX)")

    for rect, val in zip(bars_va, va_vals, strict=True):
        ax1.text(
            rect.get_x() + rect.get_width() / 2,
            val + 1.5,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
        )
    for rect, val in zip(bars_ex, ex_vals, strict=True):
        ax1.text(
            rect.get_x() + rect.get_width() / 2,
            val + 1.2,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=7.4,
            color="#9a3412",
            fontweight="bold",
        )

    ax1.axhline(65.0, color=TEAL, linestyle="--", linewidth=1.2, label="Gate M2 VA Target (65.0%)")
    ax1.annotate(
        "+4.45 pp VA lift\n(93/135 valid)",
        xy=(2 - w / 2, 73.8),
        xytext=(1.75, 83.0),
        ha="center",
        fontsize=7.3,
        fontweight="bold",
        color=TEAL,
        bbox={"boxstyle": "round,pad=0.2", "fc": "#ffffff", "ec": TEAL, "lw": 0.7, "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.1},
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 92)
    ax1.set_ylabel("Spider 2.0-SQLite Rate (%)")
    ax1.set_title("(a) Enterprise Transfer on Spider 2.0-SQLite (N=135)")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.2)

    # --- Panel (b): Gate M1 Synthesis Scorecard (Observed vs Threshold) ---
    metrics = [
        "Gold-Subgraph DDL\n<= 2,500 tok (%)",
        "Neural Challenger\nShare (%)",
        "Complex Enterprise\nSQL Share (%)",
        "Global Template\nUniqueness (%)",
        "DBT Database\nCoverage (%/49)",
        "Admitted Tasks\n(% of 500 target)",
    ]
    observed = [100.0, 91.4, 89.75, 85.79, 95.92, 121.0]
    thresholds = [100.0, 50.0, 30.0, 70.0, 51.02, 100.0]
    labels_txt = [
        "100.0% (605/605)",
        "91.4% (553/605)",
        "89.75% (543/605)",
        "85.79% (519/605)",
        "47/49 DBs (95.9%)",
        "605 tasks (+21%)",
    ]

    y = np.arange(len(metrics))
    ax2.barh(y, observed, height=0.55, color=BLUE, alpha=0.88, label="Observed (All PASS)")
    ax2.scatter(thresholds, y, color=RED, marker="D", s=34, zorder=5, label="Gate M1 Threshold")

    for yi, obs, txt in zip(y, observed, labels_txt, strict=True):
        ax2.text(
            obs + 2.0, yi, txt, va="center", ha="left", fontsize=7.2, fontweight="bold", color=NAVY
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels(metrics)
    ax2.set_xlim(0, 168)
    ax2.set_ylim(-1.15, 5.65)
    ax2.set_xlabel("Percentage / Target Attainment (%)")
    ax2.set_title("(b) SQL-Zero Enterprise Synthesis Gate M1 Scorecard")
    ax2.grid(axis="x", linestyle=":", alpha=0.5)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94, ncol=2, fontsize=7.1)

    fig.tight_layout(pad=0.6)
    fig.savefig(out_dir / "fig_spider2_enterprise_transfer.pdf", bbox_inches="tight")
    if save_png:
        fig.savefig(out_dir / "fig_spider2_enterprise_transfer.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """CLI entrypoint to regenerate all paper figures."""
    parser = argparse.ArgumentParser(description="Generate publication figures for AskTheDatabase.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("papers/draft/figures"),
        help="Destination directory for generated PDF/PNG figures.",
    )
    parser.add_argument(
        "--save-png",
        action="store_true",
        default=True,
        help="Also save PNG previews alongside vector PDFs.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    generate_system_architecture(args.output_dir, save_png=args.save_png)
    generate_dual_adapter_grpd(args.output_dir, save_png=args.save_png)
    generate_sql_zero_synthesis(args.output_dir, save_png=args.save_png)
    generate_phase5a_5b_comparison(args.output_dir, save_png=args.save_png)
    generate_spider2_enterprise_transfer(args.output_dir, save_png=args.save_png)
    print(f"Generated 5 publication figures in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
