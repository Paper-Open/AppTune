#!/usr/bin/env python3
"""Redraw mot1.pdf and mot2.pdf at true 1-column print width (3.50 in) with ~9.5-10pt fonts and exact original numbers."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "figures"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.85,
})

def draw_mot1(out_dir: Path = DEFAULT_OUT_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    all_s = [47.0, 42.0, 0.5, -46.9, -28.4, -39.7]
    all_a = [6.7, 3.1, 7.2, 23.9, 22.6, 21.9]
    x_lbls = ["Write\nBW", "Write\nIOPS", "TPS", "TPS\nCV", "P95\nLat.", "Max\nLat."]

    col_s = "#2c699a"   # Muted steel blue (Storage-oriented)
    col_a = "#e17025"   # Muted terracotta orange (App-oriented)

    # True 1:1 1-col canvas (<=252pt wide) and compact height (~1.68in) with ~10pt body-matching fonts
    fig = plt.figure(figsize=(3.46, 1.68), dpi=300)
    ax = fig.add_axes([0.175, 0.195, 0.815, 0.635])

    x = np.array([0.0, 0.92, 2.18, 3.10, 4.02, 4.94])
    w = 0.37

    b1 = ax.bar(x - w / 2, all_s, width=w, color=col_s, hatch="///", edgecolor="#1a1a1a", lw=0.65,
                label="Storage-oriented", zorder=3)
    b2 = ax.bar(x + w / 2, all_a, width=w, color=col_a, edgecolor="#1a1a1a", lw=0.65,
                label="App-oriented", zorder=3)

    for idx, (b, v) in enumerate(zip(b1, all_s)):
        x_txt = b.get_x() + b.get_width() / 2 - (0.09 if idx == 2 else 0.0)
        if v >= 0:
            ax.text(x_txt, v + 1.5, f"+{v:.1f}", ha="center", va="bottom",
                    fontsize=7.9, fontweight="bold", color=col_s)
        else:
            ax.text(x_txt, v - 1.8, f"{v:.1f}", ha="center", va="top",
                    fontsize=7.9, fontweight="bold", color=col_s)
    for idx, (b, v) in enumerate(zip(b2, all_a)):
        # Nudge +6.7 / +3.1 / +7.2 slightly right so '+' never touches tall blue neighbor edge
        x_txt = b.get_x() + b.get_width() / 2 + (0.07 if idx in (0, 1, 2) else 0.0)
        ax.text(x_txt, v + 1.5, f"+{v:.1f}", ha="center", va="bottom",
                fontsize=7.9, fontweight="bold", color="#b84b08")

    ax.axhline(0, color="#1a1a1a", lw=0.85, zorder=4)
    ax.axvline(1.55, color="#888888", lw=0.9, ls="--", zorder=2)
    ax.set_yticks([-40, -20, 0, 20, 40], minor=True)
    ax.grid(axis="y", which="both", linestyle=":", color="#d5d5d5", lw=0.65, zorder=0)

    # Top grouping brackets cleanly clear of +47.0 and legend
    for gx0, gx1, gtxt in [(-0.28, 1.24, "Storage Proxies"), (1.86, 5.26, "App-Level Goals")]:
        ax.plot([gx0, gx0, gx1, gx1], [65, 68.5, 68.5, 65], color="#444444", lw=0.95, zorder=4)
        ax.text((gx0 + gx1) / 2, 70.5, gtxt, ha="center", va="bottom",
                fontsize=8.8, fontweight="bold", color="#222222")

    ax.set_xticks(x)
    ax.set_xticklabels(x_lbls, fontsize=9.1, fontweight="bold", linespacing=0.92)
    ax.set_xlim(-0.62, 5.44)
    ax.set_ylim(-64, 85)
    ax.set_yticks([-40, 0, 40])
    ax.set_yticklabels(["-40%", "0%", "40%"], fontsize=9.0, fontweight="bold")
    ax.tick_params(axis="y", which="minor", left=False)
    ax.tick_params(axis="y", pad=1.5)
    ax.tick_params(axis="x", pad=2)
    ax.set_ylabel("Improvement", fontsize=10.0, fontweight="bold", labelpad=2)
    ax.spines[["top", "right"]].set_visible(False)

    ax.legend(loc="upper center", bbox_to_anchor=(0.49, 1.28), ncol=2, frameon=False,
              fontsize=9.4, handlelength=1.2, columnspacing=0.9, handletextpad=0.35)

    out = out_dir / "mot1.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.01)
    print(f"Saved {out}")

def draw_mot2(out_dir: Path = DEFAULT_OUT_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    knobs = ["Writeback", "Scheduler", "Readahead", "Commit"]
    workloads = ["Graph analytics", "MySQL OLTP"]
    max_mat = np.array([[-11.1, 7.2, 16.0, -6.1],
                        [ 19.7, 11.6, -9.1, 17.5]])
    p95_mat = np.array([[ -7.0, 5.3, 11.3, -4.2],
                        [ 23.4, 12.2, -8.2, 16.0]])

    # Stack 2 full-width 2x4 heatmaps vertically so every column is ~0.55 in wide with zero text overlap!
    fig, axes = plt.subplots(2, 1, figsize=(3.50, 1.62), dpi=300, gridspec_kw={"hspace": 0.30})
    mats = [(max_mat, "Max latency", False), (p95_mat, "P95 latency", True)]
    im = None
    for ax, (mat, ttl, show_x) in zip(axes, mats):
        im = ax.imshow(mat, cmap="viridis", vmin=-25, vmax=25, aspect="auto")
        for r in range(2):
            for c in range(4):
                v = mat[r, c]
                txt_col = "#111111" if v > 8.0 else "#f8f9fa"
                ax.text(c, r, f"{v:+.1f}%", ha="center", va="center", fontsize=8.8, fontweight="bold", color=txt_col)
        ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=1.3)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.set_xticks(np.arange(4))
        if show_x:
            ax.set_xticklabels(knobs, fontsize=8.4, fontweight="bold", rotation=18, ha="right", rotation_mode="anchor")
        else:
            ax.set_xticklabels(["", "", "", ""])
            ax.tick_params(axis="x", length=0)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Graph", "MySQL"], fontsize=8.8, fontweight="bold")
        ax.set_title(ttl, fontsize=9.4, fontweight="bold", pad=3)

    cbar = fig.colorbar(im, ax=axes, orientation="vertical", fraction=0.055, pad=0.03, aspect=16)
    cbar.set_ticks([-20, 0, 20])
    cbar.ax.tick_params(labelsize=8.2)
    cbar.set_label("Gain (%)", fontsize=8.6, fontweight="bold", labelpad=2)

    out = out_dir / "mot2.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.015)
    print(f"Saved {out}")

def main(out_dir: Path = DEFAULT_OUT_DIR):
    draw_mot1(out_dir)
    draw_mot2(out_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    main(args.out_dir)
