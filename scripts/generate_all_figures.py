#!/usr/bin/env python3
"""Regenerate all paper PDF figures into outputs/figures/."""
import argparse
from pathlib import Path

from plot_cross_fs import main as plot_cross_fs
from plot_intent_ablation import main as plot_intent_ablation
from plot_motivation import main as plot_motivation
from plot_sensitivity_fscrash import main as plot_sensitivity_fscrash
from plot_workload_shift import main as plot_workload_shift

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "figures"


def main(out_dir: Path = DEFAULT_OUT_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_motivation(out_dir)
    plot_workload_shift(out_dir)
    plot_cross_fs(out_dir)
    plot_intent_ablation(out_dir)
    plot_sensitivity_fscrash(out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate all AppTune PDF figures.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    main(args.out_dir)
