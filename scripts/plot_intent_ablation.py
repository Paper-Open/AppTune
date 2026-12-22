#!/usr/bin/env python3
"""Generate IEEE TC figure for Exp S3 at full 2-column print width (7.15 in) with ~10pt readable fonts."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.85,
})

STRATA = [
    "S1\nPara.",
    "S2\nTelem.",
    "S3\nDistr.",
    "S4\nConstr.",
    "S5\nAbst.",
    "S6\nConfl.",
]
RESOLVERS = ["Rule", "LLM-AppOnly", "LLM-NoFSKnow", "AppTune-7B"]
LABELS = ["Rule-based", "LLM-AppOnly", "LLM-NoFSKnow", "AppTune-7B"]

STRATUM_CONTRACT = {
    "Rule":         [33.3,  0.0, 100.0,  91.7,  83.3,  58.3],
    "LLM-AppOnly":  [75.0, 41.7,  66.7,  66.7,  50.0,  41.7],
    "LLM-NoFSKnow": [91.7, 58.3,  75.0,  66.7,  50.0,  50.0],
    "AppTune-7B":   [100.0, 91.7, 100.0, 100.0, 100.0,  83.3],
}

AGG_LABELS = ["Target\n(60)", "Abstain\n(12)", "Cstr.\n(72)", "Contract\n(72)"]
AGG_DATA = {
    "Rule":         [58.3,  83.3,  98.6, 61.1],
    "LLM-AppOnly":  [58.3,  50.0,  91.7, 56.9],
    "LLM-NoFSKnow": [68.3,  50.0,  95.8, 65.3],
    "AppTune-7B":   [95.0, 100.0, 100.0, 95.8],
}

STYLE = {
    "Rule":         ("#8f8f8f", ""),
    "LLM-AppOnly":  ("#d9a74a", "///"),
    "LLM-NoFSKnow": ("#66c2a5", ".."),
    "AppTune-7B":   ("#e85f5c", "xx"),
}

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "figures"


def main(out_dir: Path = DEFAULT_OUT_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(6.95, 1.46), dpi=300, gridspec_kw={"width_ratios": [1.40, 1.0], "wspace": 0.22})

    # (a) 6 Strata breakdown
    ax = axes[0]
    x = np.arange(len(STRATA))
    w = 0.20
    for idx, (r, lbl) in enumerate(zip(RESOLVERS, LABELS)):
        offs = (idx - 1.5) * w
        col, hat = STYLE[r]
        vals = STRATUM_CONTRACT[r]
        bars = ax.bar(x + offs, vals, width=w, color=col, hatch=hat, edgecolor="#222222", linewidth=0.65, label=lbl, zorder=3)
        if r == "AppTune-7B":
            for b, v in zip(bars, vals):
                txt = "100" if abs(v - 100.0) < 0.05 else f"{v:.1f}"
                ax.text(b.get_x() + b.get_width() / 2.0, v + 2.0, txt,
                        ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#b02220")
    ax.grid(axis="y", linestyle="--", color="#cccccc", alpha=0.8, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(STRATA, fontsize=9.1, fontweight="bold")
    ax.tick_params(axis="y", labelsize=9.1)
    ax.set_ylim(0, 121)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Accuracy (%)", fontsize=9.6, fontweight="bold")
    ax.set_title("(a) 6-Stratum Exact Contract (n=12)", fontsize=9.8, fontweight="bold", pad=5)
    ax.spines[["top", "right"]].set_visible(False)

    # (b) Aggregate Metrics across 72 cases
    ax = axes[1]
    x = np.arange(len(AGG_LABELS))
    for idx, r in enumerate(RESOLVERS):
        offs = (idx - 1.5) * w
        col, hat = STYLE[r]
        vals = AGG_DATA[r]
        bars = ax.bar(x + offs, vals, width=w, color=col, hatch=hat, edgecolor="#222222", linewidth=0.65, zorder=3)
        if r == "AppTune-7B":
            for b, v in zip(bars, vals):
                txt = "100" if abs(v - 100.0) < 0.05 else f"{v:.1f}"
                ax.text(b.get_x() + b.get_width() / 2.0, v + 2.0, txt,
                        ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#b02220")
    ax.grid(axis="y", linestyle="--", color="#cccccc", alpha=0.8, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(AGG_LABELS, fontsize=9.1, fontweight="bold")
    ax.tick_params(axis="y", labelsize=9.1)
    ax.set_ylim(0, 121)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("72-Case Rate (%)", fontsize=9.6, fontweight="bold")
    ax.set_title("(b) Aggregate Component & Contract", fontsize=9.8, fontweight="bold", pad=5)
    ax.spines[["top", "right"]].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.51, 1.08), ncol=4,
               frameon=False, fontsize=9.1, handlelength=1.4, columnspacing=1.2)

    out_pdf = out_dir / "intent_ablation_72.pdf"
    fig.subplots_adjust(left=0.075, right=0.995, top=0.79, bottom=0.20)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    print(f"Generated {out_pdf}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    main(args.out_dir)
