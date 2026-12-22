#!/usr/bin/env python3
"""Generate IEEE TC figure for Exp S1 at full 2-column print width (7.15 in) with ~10pt readable fonts."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.85,
})

# Exact measured data copied verbatim from exp_s1_workload_shift.json (unified ops:max across all 4 phases)
PHASES = [
    "P1: SeqScan-4K\n(Baseline)",
    "P2: Leaf32K-32W\n(Reject)",
    "P3: SeqScan-8K\n(Match)",
    "P4: Leaf32K-24W\n(Match)",
]
METHODS = ["Rule-based", "LLM-Direct", "RL-based", "BO-App", "Intent-Warm", "AppTune"]

MEANS = {
    "Rule-based":  [31.7344, -31.9070, 39.5612, -30.0979],
    "LLM-Direct":  [36.1819,   0.2934, 46.5069,  -0.0340],
    "RL-based":    [-45.0871,  7.7203,-43.0600,   4.1470],
    "BO-App":      [33.7237,   9.7618, 44.5620,   8.6906],
    "Intent-Warm": [35.4146,  -1.9548, 45.1442,  -2.8754],
    "AppTune":     [36.1016,   9.9649, 46.1328,   6.9328],
}

STDS = {
    "Rule-based":  [0.1762, 0.1457, 0.4036, 0.0530],
    "LLM-Direct":  [0.9444, 0.1282, 0.5837, 0.1218],
    "RL-based":    [0.2247, 3.9677, 0.8835, 1.6239],
    "BO-App":      [0.7245, 0.9017, 0.7214, 0.5121],
    "Intent-Warm": [2.1634, 8.6801, 1.6521, 6.6032],
    "AppTune":     [0.5578, 1.1243, 0.3759, 1.1194],
}

CUM_MEAN = {
    "P2": {
        "BO-App":      [-15.52, -8.49, -3.26, -3.26,  5.03,  6.21,  6.65,  6.65,  8.93,  9.13,  9.13, 10.03, 10.03, 10.03],
        "Intent-Warm": [-46.63, -43.84, -2.89, -2.12, -2.12, -2.04, -2.04, -2.00, -1.87, -1.84, -1.72, -1.72, -1.72, -1.65],
        "AppTune":     [  9.36,   9.36,  9.36,  9.36,  9.36,  9.36,  9.38,  9.38, 10.08, 10.08, 10.08, 10.11, 10.11, 10.11],
    },
    "P3": {
        "BO-App":      [  8.68,  29.14, 29.19, 29.42, 33.23, 33.23, 39.26, 39.26, 40.44, 41.79, 44.59, 44.59, 44.59, 44.59],
        "Intent-Warm": [ 45.49,  45.49, 45.49, 45.49, 45.49, 45.51, 45.51, 45.51, 45.65, 45.65, 45.74, 45.79, 45.79, 45.79],
        "AppTune":     [ 46.27,  46.32, 46.39, 46.39, 46.41, 46.44, 46.71, 46.71, 46.71, 46.71, 46.86, 46.86, 46.86, 46.86],
    },
    "P4": {
        "BO-App":      [-16.05, -10.82, -6.10, -6.10,  2.02,  3.92,  7.31,  7.34,  8.30,  8.30,  8.62,  8.76,  8.76,  8.76],
        "Intent-Warm": [-44.36,  -3.30, -3.30, -3.30, -3.30, -3.30, -3.20, -3.20, -3.20, -3.20, -3.20, -2.91, -2.84, -2.84],
        "AppTune":     [  7.21,   7.21,  7.21,  7.21,  7.21,  7.27,  7.27,  7.27,  7.27,  7.27,  7.28,  7.28,  7.28,  7.28],
    },
}

CUM_STD = {
    "P2": {
        "BO-App":      [16.28, 7.54,  9.27,  9.27,  2.81,  4.38,  4.13,  4.13,  2.35,  2.29,  2.29,  1.52,  1.52,  1.52],
        "Intent-Warm": [ 3.92, 4.01,  9.62,  8.66,  8.66,  8.75,  8.75,  8.75,  8.73,  8.69,  8.76,  8.76,  8.77,  8.84],
        "AppTune":     [ 0.12, 0.12,  0.12,  0.12,  0.12,  0.12,  0.10,  0.10,  1.09,  1.09,  1.09,  1.08,  1.08,  1.08],
    },
    "P3": {
        "BO-App":      [36.07, 10.31, 10.36, 10.05, 12.69, 12.69,  4.18,  4.18,  5.09,  4.47,  0.56,  0.56,  0.56,  0.56],
        "Intent-Warm": [ 1.89,  1.89,  1.89,  1.89,  1.90,  1.87,  1.87,  1.87,  1.94,  1.94,  2.02,  1.95,  1.95,  1.95],
        "AppTune":     [ 0.70,  0.70,  0.61,  0.61,  0.59,  0.59,  0.34,  0.34,  0.34,  0.34,  0.33,  0.33,  0.33,  0.33],
    },
    "P4": {
        "BO-App":      [13.50,  6.60,  9.19,  9.19,  3.11,  2.82,  1.51,  1.52,  0.45,  0.45,  0.03,  0.23,  0.23,  0.23],
        "Intent-Warm": [ 4.23,  7.35,  7.35,  7.35,  7.35,  7.35,  7.48,  7.48,  7.48,  7.48,  7.48,  7.13,  7.04,  7.04],
        "AppTune":     [ 1.09,  1.09,  1.09,  1.09,  1.09,  1.17,  1.17,  1.17,  1.17,  1.17,  1.17,  1.17,  1.17,  1.17],
    },
}

STEP90_MEAN = {
    "P2": {"BO-App": 9.0, "AppTune": 3.7},
    "P3": {"BO-App": 7.0, "AppTune": 1.0},
    "P4": {"BO-App": 8.0, "AppTune": 1.0},
}

STYLE = {
    "Rule-based":  ("#8f8f8f", ""),
    "LLM-Direct":  ("#d9a74a", "///"),
    "RL-based":    ("#4575b4", "//"),
    "BO-App":      ("#66c2a5", ".."),
    "Intent-Warm": ("#9970ab", "\\\\"),
    "AppTune":     ("#e85f5c", "xx"),
}

LINE_STYLE = {
    "BO-App":      ("#3d997e", "--", "s"),
    "Intent-Warm": ("#7b4d94", "-.", "^"),
    "AppTune":     ("#d93b38", "-",  "o"),
}

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "figures"


def main(out_dir: Path = DEFAULT_OUT_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    # Exact 2-col IEEE width = 7.15 in -> all font sizes render at true 1:1 pt!
    fig = plt.figure(figsize=(7.05, 2.58), dpi=300)
    gs = GridSpec(2, 3, height_ratios=[1.02, 1.00], hspace=0.84, wspace=0.22)

    ax_top = fig.add_subplot(gs[0, :])
    x = np.arange(len(PHASES))
    n_m = len(METHODS)
    w = 0.13

    for idx, m in enumerate(METHODS):
        offs = (idx - (n_m - 1) / 2.0) * w
        col, hatch = STYLE[m]
        bars = ax_top.bar(
            x + offs, MEANS[m], width=w, yerr=STDS[m],
            color=col, hatch=hatch, edgecolor="#222222", linewidth=0.65,
            error_kw=dict(ecolor="#222222", elinewidth=0.8, capsize=1.8),
            label=m, zorder=3,
        )
        if m == "AppTune":
            for b, val, sd in zip(bars, MEANS[m], STDS[m]):
                ax_top.text(b.get_x() + b.get_width() / 2.0, val + sd + 1.0, f"{val:+.1f}",
                            ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#b02220")

    ax_top.axhline(0, color="#111111", linewidth=0.8, zorder=2)
    ax_top.grid(axis="y", linestyle="--", color="#cccccc", alpha=0.8, zorder=0)
    ax_top.set_xticks(x)
    ax_top.set_xticklabels(PHASES, fontsize=9.2, fontweight="bold")
    ax_top.tick_params(axis="y", labelsize=9.2)
    ax_top.set_ylabel("Final Gain (%)", fontsize=9.8, fontweight="bold")
    ax_top.set_ylim(-52, 78)
    ax_top.set_yticks([-40, 0, 40])
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.set_title("(a) Final Gain Across Sequentially Shifting Workloads (z = ops:max)", fontsize=10.0, fontweight="bold", pad=19)
    ax_top.legend(
        loc="upper center", bbox_to_anchor=(0.5, 1.37), ncol=6,
        frameon=False, fontsize=8.5, handlelength=1.2, columnspacing=0.8, handletextpad=0.35,
    )

    sub_specs = [
        ("P2", "(b) P2: Leaf-32W (Reject)", (-56, 17)),
        ("P3", "(c) P3: Seq-8K (Match)", (-72, 56)),
        ("P4", "(d) P4: Leaf-24W (Match)", (-54, 17)),
    ]
    steps = np.arange(1, 15)
    for col_i, (pk, title, ylim) in enumerate(sub_specs):
        ax = fig.add_subplot(gs[1, col_i])
        for m in ["BO-App", "Intent-Warm", "AppTune"]:
            c, ls, mk = LINE_STYLE[m]
            ym = np.array(CUM_MEAN[pk][m])
            ys = np.array(CUM_STD[pk][m])
            ax.plot(steps, ym, color=c, linestyle=ls, marker=mk, markersize=2.8, linewidth=1.45, label=m, zorder=4)
            ax.fill_between(steps, ym - ys, ym + ys, color=c, alpha=0.14, zorder=2)

        ax.axhline(0, color="#111111", linewidth=0.75, zorder=1)
        ax.grid(True, linestyle="--", color="#dddddd", alpha=0.8, zorder=0)
        ax.set_xticks([1, 5, 10, 14])
        ax.set_xlim(0.7, 14.3)
        ax.set_ylim(*ylim)
        ax.tick_params(labelsize=9.0)
        ax.set_xlabel("Evaluation Step", fontsize=9.3)
        if col_i == 0:
            ax.set_ylabel("Best-So-Far (%)", fontsize=9.8, fontweight="bold")
        ax.set_title(title, fontsize=9.6, fontweight="bold", pad=4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        s_ap = STEP90_MEAN[pk]["AppTune"]
        s_bo = STEP90_MEAN[pk]["BO-App"]
        ax.text(
            0.97, 0.05,
            f"s90: {s_ap:.1f} vs BO {s_bo:.1f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.1, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#fff7f6", edgecolor="#d93b38", linewidth=0.7),
        )
        if col_i == 1:
            ax.legend(loc="center", bbox_to_anchor=(0.50, 0.42), ncol=3, frameon=True,
                      facecolor="white", edgecolor="#cccccc", fontsize=7.0,
                      handlelength=1.0, columnspacing=0.40, handletextpad=0.20, borderpad=0.15)

    out_pdf = out_dir / "workload_shift_tc.pdf"
    fig.subplots_adjust(left=0.08, right=0.995, top=0.88, bottom=0.12)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    print(f"Generated {out_pdf}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    main(args.out_dir)
