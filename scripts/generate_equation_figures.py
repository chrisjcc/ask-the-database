"""Script to generate crisp, high-resolution mathematical equation images for documentation."""

import os
from pathlib import Path

# Ensure Matplotlib config dir is in /tmp
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render_equation(
    latex_str: str, output_path: Path, figsize: tuple[float, float], fontsize: int = 15
) -> None:
    """Render a LaTeX equation string to an image file with clean background."""
    fig, ax = plt.subplots(figsize=figsize, facecolor="white")
    ax.set_facecolor("white")
    ax.text(
        0.5,
        0.5,
        latex_str,
        fontsize=fontsize,
        ha="center",
        va="center",
        color="#111827",
    )
    ax.axis("off")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    plt.savefig(
        output_path,
        bbox_inches="tight",
        dpi=300,
        facecolor="white",
        edgecolor="none",
        pad_inches=0.15,
    )
    plt.close(fig)
    print(f"Rendered: {output_path}")


def main() -> None:
    out_dir = Path("docs/experiments/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Advantage Normalization
    render_equation(
        r"$\hat{A}_i = \frac{R_i - \mathrm{mean}\left(\{R_j\}_{j=1}^G\right)}{\mathrm{std}\left(\{R_j\}_{j=1}^G\right) + \epsilon_{\mathrm{adv}}}$",
        out_dir / "eq_advantage_normalization.png",
        figsize=(6.5, 1.8),
        fontsize=16,
    )

    # 2. Cold-Start Collapse
    render_equation(
        r"$\mathrm{std}\left(\{R_j\}_{j=1}^G\right) = 0 \Rightarrow \hat{A}_i = 0 \Rightarrow \nabla_\theta \mathcal{J}_{\mathrm{GRPO}}(\theta) \approx \mathbf{0}$",
        out_dir / "eq_cold_start_collapse.png",
        figsize=(8.0, 1.4),
        fontsize=15,
    )

    # 3. GRPO Objective
    render_equation(
        r"$\mathcal{J}_{\mathrm{GRPO}}(\theta) = \mathbb{E}_{q \sim \mathcal{D}, \{o_i\}_{i=1}^G \sim \pi_{\theta_{\mathrm{old}}}(q)} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \min\left(r_{i,t}(\theta)\hat{A}_i, \mathrm{clip}(r_{i,t}(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_i\right) - \beta D_{\mathrm{KL}}(\pi_\theta \parallel \pi_{\mathrm{ref}}) \right]$",
        out_dir / "eq_grpo_objective.png",
        figsize=(14.0, 2.0),
        fontsize=14,
    )

    # 4. Formal Hypotheses
    fig, ax = plt.subplots(figsize=(10.0, 3.2), facecolor="white")
    ax.set_facecolor("white")
    lines = [
        r"$\mathbf{H_1\ (Sample\ Efficiency):}\quad T_{\mathrm{milestone}}(\mathrm{Run\ B}) \leq \frac{1}{3} \times T_{\mathrm{milestone}}(\mathrm{Run\ A})$",
        r"$\mathbf{H_2\ (Reward\ AUC):}\quad \mathrm{AUC}_{0 \to 250}(R_{\mathrm{Run\ B}}) - \mathrm{AUC}_{0 \to 250}(R_{\mathrm{Run\ A}}) \geq +80.0$",
        r"$\mathbf{H_3\ (Asymptotic\ TS):}\quad \mathrm{TS}(\pi_{\mathrm{Run\ B}}) - \mathrm{TS}(\pi_{\mathrm{Run\ A}}) \geq +5.0\,\mathrm{pp}$",
        r"$\mathbf{H_4\ (Error\ Recovery):}\quad \mathrm{MRR}(\pi_{\mathrm{Run\ B}}) \geq 35.0\% \quad \mathrm{vs.}\quad \mathrm{MRR}(\pi_{\mathrm{Run\ A}}) \leq 22.0\%$",
    ]
    y_positions = [0.85, 0.60, 0.35, 0.10]
    for y, line in zip(y_positions, lines, strict=True):
        ax.text(0.04, y, line, fontsize=13, ha="left", va="center", color="#111827")
    ax.axis("off")
    fig.canvas.draw()
    plt.savefig(
        out_dir / "eq_formal_hypotheses.png",
        bbox_inches="tight",
        dpi=300,
        facecolor="white",
        edgecolor="none",
        pad_inches=0.2,
    )
    plt.close(fig)
    print(f"Rendered: {out_dir / 'eq_formal_hypotheses.png'}")

    # 5. Reward Rubric
    render_equation(
        r"$\mathcal{R}_{\mathrm{total}} = \mathcal{R}_{\mathrm{syntax}} + \mathcal{R}_{\mathrm{schema}} + \mathcal{R}_{\mathrm{TS}} + \mathcal{R}_{\mathrm{efficiency}}$",
        out_dir / "eq_reward_rubric.png",
        figsize=(6.5, 1.4),
        fontsize=16,
    )

    # 6. Test Suite Mutation Equivalence
    render_equation(
        r"$\mathcal{R}_{\mathrm{TS}} = \prod_{k=0}^K \mathbf{1}\left( Q_{\mathrm{gen}}(\mathcal{D}_k) \equiv Q_{\mathrm{gold}}(\mathcal{D}_k) \right)$",
        out_dir / "eq_test_suite_mutation.png",
        figsize=(5.5, 1.6),
        fontsize=16,
    )


if __name__ == "__main__":
    main()
