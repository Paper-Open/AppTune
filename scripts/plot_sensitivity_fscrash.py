#!/usr/bin/env python3
"""Generate IEEE TC figure for Exp S4 at full 2-column print width (7.15 in) with ~10pt readable fonts."""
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

TAUS = ["0.01\nw=0", "0.05\nw=6", "0.20\nw=12", "0.50\nw=12", "2.00\nw=24"]
TAU_FINAL = [24.3244, 27.2815, 27.4292, 26.3924, 26.9499]
TAU_FSTD  = [ 2.3280,  0.2233,  0.3083,  0.2838,  0.1785]
TAU_STEP1 = [-36.5547, 27.0146, 26.3703, 27.1399, 27.2310]

BUD_LABELS = ["B=6", "B=10", "B=14"]
BUD_WARM   = [26.6931, 26.3708, 26.9232]
BUD_WSTD   = [ 0.0587,  0.1832,  0.1624]
BUD_COLD   = [21.3865, 25.2111, 27.3035]
BUD_CSTD   = [ 0.7030,  2.1586,  0.3464]
BUD_BO     = [16.7241, 21.6825, 24.1379]
BUD_BSTD   = [ 7.7333,  1.9122,  1.7809]

CRASH_CFGS = ["Default", "App\nTune", "Unsafe\nFS", "Async"]
MOUNT_OK = [20, 20, 20, 20]
WAL_OK   = [20, 20, 20, 20]
CKPT_OK  = [20, 20,  0, 20]
ACKS_OK  = [20, 20, 20,  0]

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "figures"


def main(out_dir: Path = DEFAULT_OUT_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(6.95, 1.48), dpi=300, gridspec_kw={"width_ratios": [1.16, 0.92, 1.06], "wspace": 0.31})

    # (a) Tau sensitivity
    ax = axes[0]
    x = np.arange(len(TAUS))
    ax.axvspan(1.6, 3.4, color="#fde8e8", alpha=0.55, label="Sweet-spot", zorder=1)
    ax.plot(x, TAU_STEP1, color="#4575b4", linestyle="--", marker="s", markersize=4.5, linewidth=1.6, label="Step-1", zorder=3)
    ax.errorbar(x, TAU_FINAL, yerr=TAU_FSTD, color="#d93b38", linestyle="-", marker="o", markersize=4.8,
                linewidth=1.8, elinewidth=1.0, capsize=2.4, label="Final", zorder=4)
    ax.axhline(0, color="#111111", linewidth=0.8, zorder=2)
    ax.grid(True, linestyle="--", color="#cccccc", alpha=0.8, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(TAUS, fontsize=8.1, fontweight="bold")
    ax.tick_params(axis="y", labelsize=9.0)
    ax.set_ylabel("BW Gain (%)", fontsize=9.3, fontweight="bold", labelpad=2)
    ax.set_ylim(-46, 38)
    ax.set_yticks([-40, -20, 0, 20])
    ax.set_title(r"(a) Threshold $\tau$ (SeqScan-2J)", fontsize=9.7, fontweight="bold", pad=5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.annotate("Cold\n(s90=7)", xy=(0, -36.55), xytext=(0.45, -24),
                arrowprops=dict(arrowstyle="->", color="#4575b4", lw=1.0), fontsize=8.3, color="#2a5180", fontweight="bold")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.0, borderpad=0.25, labelspacing=0.18)

    # (b) Budget B sensitivity
    ax = axes[1]
    x = np.arange(len(BUD_LABELS))
    w = 0.25
    b_bo = ax.bar(x - w, BUD_BO, width=w, yerr=BUD_BSTD, color="#66c2a5", hatch="..", edgecolor="#222222", linewidth=0.65,
                  error_kw=dict(ecolor="#222222", elinewidth=0.8, capsize=1.8), label="BO-App", zorder=3)
    b_cd = ax.bar(x,     BUD_COLD, width=w, yerr=BUD_CSTD, color="#999999", hatch="//", edgecolor="#222222", linewidth=0.65,
                  error_kw=dict(ecolor="#222222", elinewidth=0.8, capsize=1.8), label="Cold TR-GP", zorder=3)
    b_wm = ax.bar(x + w, BUD_WARM, width=w, yerr=BUD_WSTD, color="#e85f5c", hatch="xx", edgecolor="#222222", linewidth=0.65,
                  error_kw=dict(ecolor="#222222", elinewidth=0.8, capsize=1.8), label="Warm", zorder=3)
    for b, v, s in zip(b_wm, BUD_WARM, BUD_WSTD):
        ax.text(b.get_x() + b.get_width() / 2.0, v + s + 0.8, f"+{v:.1f}%", ha="center", va="bottom",
                fontsize=7.9, fontweight="bold", color="#b02220")
    ax.grid(axis="y", linestyle="--", color="#cccccc", alpha=0.8, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(BUD_LABELS, fontsize=9.2, fontweight="bold")
    ax.tick_params(axis="y", labelsize=9.0)
    ax.set_ylabel("BW Gain (%)", fontsize=9.3, fontweight="bold", labelpad=2)
    ax.set_ylim(0, 45)
    ax.set_yticks([0, 10, 20, 30])
    ax.set_title("(b) Budget B (Warm vs Cold)", fontsize=9.7, fontweight="bold", pad=5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", edgecolor="#cccccc",
              fontsize=7.2, columnspacing=0.4, handlelength=1.1, handletextpad=0.25, borderpad=0.22)

    # (c) dm-flakey Crash Checks
    ax = axes[2]
    x = np.arange(len(CRASH_CFGS))
    w = 0.20
    metrics = [
        ("Mount", MOUNT_OK, "#b2df8a", ""),
        ("WAL",   WAL_OK,   "#66c2a5", "//"),
        ("Ckpt",  CKPT_OK,  "#4575b4", ".."),
        ("ACK",   ACKS_OK,  "#e85f5c", "xx"),
    ]
    for i, (lbl, vals, col, hat) in enumerate(metrics):
        offs = (i - 1.5) * w
        bars = ax.bar(x + offs, vals, width=w, color=col, hatch=hat, edgecolor="#222222", linewidth=0.65, label=lbl, zorder=3)
        for b, v in zip(bars, vals):
            if v == 0:
                ax.text(b.get_x() + b.get_width() / 2.0, 1.0, "0/20", ha="center", va="bottom",
                        fontsize=7.8, fontweight="bold", color="#b02220",
                        bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.9), zorder=5)
    ax.grid(axis="y", linestyle="--", color="#cccccc", alpha=0.8, zorder=0)
    ax.set_xlim(-0.52, 3.52)
    ax.set_xticks(x)
    ax.set_xticklabels(CRASH_CFGS, fontsize=7.8, fontweight="bold")
    ax.tick_params(axis="y", labelsize=9.0)
    ax.set_ylim(0, 29.5)
    ax.set_yticks([0, 10, 20])
    ax.set_ylabel("Passed / 20", fontsize=9.3, fontweight="bold", labelpad=2)
    ax.set_title("(c) dm-flakey Checks (20x)", fontsize=9.7, fontweight="bold", pad=5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", ncol=4, frameon=True, facecolor="white", edgecolor="#cccccc",
              fontsize=7.2, columnspacing=0.4, handlelength=1.0, handletextpad=0.2, borderpad=0.2)

    out_pdf = out_dir / "sensitivity_fscrash.pdf"
    fig.subplots_adjust(left=0.07, right=0.995, top=0.83, bottom=0.21)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    print(f"Generated {out_pdf}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    main(args.out_dir)
