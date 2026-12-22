#!/usr/bin/env python3
"""Generate IEEE TC figure for Exp S2 at full 2-column print width (7.15 in) with ~10pt readable fonts."""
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

SEQ_LABELS = ["ext4\nSeq", "XFS\nSeq", "F2FS\nSeq", "F2FS\nRDB"]
SEQ_MEANS = {
    "Rule-based": [31.4307, 30.0947, 0.3118, 26.8701],
    "BO-App":     [32.5478, 30.9672, 1.2351, 25.6736],
    "AppTune":    [35.2933, 33.4102, 1.3116, 28.0311],
}
SEQ_STDS = {
    "Rule-based": [0.4012, 0.3674, 0.4567, 0.5995],
    "BO-App":     [0.6821, 0.8039, 0.1127, 3.2903],
    "AppTune":    [0.1144, 0.1644, 0.1499, 0.8342],
}

LEAF_LABELS = ["ext4\nLeaf", "XFS\nLeaf", "F2FS\nLeaf"]
LEAF_MEANS = {
    "Rule-based": [-32.8096, -32.8606, -34.9816],
    "BO-App":     [  5.8041,   6.3907,   7.2624],
    "AppTune":    [  6.3898,   6.3698,   6.9826],
}
LEAF_STDS = {
    "Rule-based": [0.0921, 0.2134, 0.0954],
    "BO-App":     [0.4086, 0.2124, 0.3549],
    "AppTune":    [0.0848, 0.0322, 0.3814],
}
LEAF_STEPS = {
    "BO-App":  [8.00, 6.33, 7.67],
    "AppTune": [1.00, 3.67, 7.67],
}

P99_LABELS = ["F2FS\nP99", "HDD\nP99"]
P99_VALS = {
    "Default":    [45.824, 1165.995],
    "Rule-based": [ 1.107,    3.099],
    "BO-App":     [ 1.072,    1.787],
    "AppTune":    [ 1.064,    1.213],
}
P99_RED = {"AppTune": [97.68, 99.90]}

COLORS = {
    "Default":    ("#d9d9d9", ""),
    "Rule-based": ("#8f8f8f", "//"),
    "BO-App":     ("#66c2a5", ".."),
    "AppTune":    ("#e85f5c", "xx"),
}

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "figures"


def main(out_dir: Path = DEFAULT_OUT_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(7.02, 1.48), dpi=300, gridspec_kw={"width_ratios": [1.18, 0.96, 0.80], "wspace": 0.38})

    # (a) Sequential & RocksDB ReadSeq
    ax = axes[0]
    x = np.arange(len(SEQ_LABELS))
    w = 0.25
    for i, m in enumerate(["Rule-based", "BO-App", "AppTune"]):
        offs = (i - 1.0) * w
        col, hat = COLORS[m]
        bars = ax.bar(x + offs, SEQ_MEANS[m], width=w, yerr=SEQ_STDS[m], color=col, hatch=hat,
                      edgecolor="#222222", linewidth=0.65, error_kw=dict(ecolor="#222222", elinewidth=0.75, capsize=1.8),
                      label=m, zorder=3)
        if m == "AppTune":
            for b, v, s in zip(bars, SEQ_MEANS[m], SEQ_STDS[m]):
                ax.text(b.get_x() + b.get_width() / 2.0, v + s + 1.0, f"+{v:.1f}%",
                        ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#b02220")
    ax.grid(axis="y", linestyle="--", color="#cccccc", alpha=0.8, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(SEQ_LABELS, fontsize=9.1, fontweight="bold")
    ax.tick_params(axis="y", labelsize=9.1)
    ax.set_ylim(0, 47)
    ax.set_yticks([0, 15, 30, 45])
    ax.set_ylabel("BW / Ops Gain (%)", fontsize=9.6, fontweight="bold")
    ax.set_title("(a) Seq. BW & RDB-Seq", fontsize=9.8, fontweight="bold", pad=5)
    ax.spines[["top", "right"]].set_visible(False)

    # (b) Random Leaf32K
    ax = axes[1]
    x = np.arange(len(LEAF_LABELS))
    w = 0.25
    for i, m in enumerate(["Rule-based", "BO-App", "AppTune"]):
        offs = (i - 1.0) * w
        col, hat = COLORS[m]
        mn, sd = LEAF_MEANS[m], LEAF_STDS[m]
        bars = ax.bar(x + offs, mn, width=w, yerr=sd, color=col, hatch=hat, edgecolor="#222222", linewidth=0.65,
                      error_kw=dict(ecolor="#222222", elinewidth=0.75, capsize=1.8), zorder=3)
        if m == "AppTune":
            for idx, (b, v, s) in enumerate(zip(bars, mn, sd)):
                ax.text(b.get_x() + b.get_width() / 2.0, v + s + 1.0,
                        f"+{v:.1f}%\n(s={LEAF_STEPS['AppTune'][idx]:.1f})",
                        ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#b02220")
        elif m == "Rule-based":
            for b, v, s in zip(bars, mn, sd):
                ax.text(b.get_x() + b.get_width() / 2.0, v - s - 1.2, f"{v:.0f}%",
                        ha="center", va="top", fontsize=8.2, color="#444444")
    ax.axhline(0, color="#111111", linewidth=0.8, zorder=2)
    ax.grid(axis="y", linestyle="--", color="#cccccc", alpha=0.8, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(LEAF_LABELS, fontsize=9.1, fontweight="bold")
    ax.tick_params(axis="y", labelsize=9.1)
    ax.set_ylim(-42, 24)
    ax.set_yticks([-40, -20, 0, 20])
    ax.set_ylabel("Ops/s Gain (%)", fontsize=9.4, fontweight="bold", labelpad=2)
    ax.set_title(r"(b) Leaf32K ($s$: $s_{90}$ steps)", fontsize=9.8, fontweight="bold", pad=5)
    ax.spines[["top", "right"]].set_visible(False)

    # (c) P99 Latency (log us)
    ax = axes[2]
    x = np.arange(len(P99_LABELS))
    w = 0.20
    for i, m in enumerate(["Default", "Rule-based", "BO-App", "AppTune"]):
        offs = (i - 1.5) * w
        col, hat = COLORS[m]
        bars = ax.bar(x + offs, P99_VALS[m], width=w, color=col, hatch=hat, edgecolor="#222222", linewidth=0.65,
                      label=m if m == "Default" else None, zorder=3)
        if m == "AppTune":
            for idx, (b, v) in enumerate(zip(bars, P99_VALS[m])):
                ax.text(b.get_x() + b.get_width() / 2.0, v * 1.45,
                        f"{v:.2f}us\n(-{P99_RED['AppTune'][idx]:.1f}%)",
                        ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#b02220",
                        bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.85))
    ax.set_yscale("log")
    ax.set_ylim(0.5, 4500)
    ax.grid(axis="y", which="major", linestyle="--", color="#cccccc", alpha=0.8, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(P99_LABELS, fontsize=9.1, fontweight="bold")
    ax.tick_params(axis="y", labelsize=9.1)
    ax.set_ylabel("P99 (us, log)", fontsize=9.4, fontweight="bold", labelpad=2)
    ax.set_title("(c) P99 Tail Latency", fontsize=9.8, fontweight="bold", pad=5)
    ax.spines[["top", "right"]].set_visible(False)

    handles, labels = [], []
    h0, l0 = axes[2].get_legend_handles_labels()
    h1, l1 = axes[0].get_legend_handles_labels()
    for h, l in list(zip(h0, l0)) + list(zip(h1, l1)):
        if l not in labels:
            handles.append(h)
            labels.append(l)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 1.08), ncol=4,
               frameon=False, fontsize=9.2, handlelength=1.4, columnspacing=1.2)

    out_pdf = out_dir / "cross_fs_generality.pdf"
    fig.subplots_adjust(left=0.07, right=0.995, top=0.79, bottom=0.20)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    print(f"Generated {out_pdf}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    main(args.out_dir)
