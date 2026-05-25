#!/usr/bin/env python3
"""plot_results.py — matplotlib plots from experiment_runner.py CSVs.

Usage:
  ros2 run localizer plot_results.py --csv /tmp/adaptive_runner_exp1_<ts>.csv
  ros2 run localizer plot_results.py --csv "/tmp/adaptive_runner_exp1_*.csv"
  ros2 run localizer plot_results.py --csv a.csv b.csv --labels adaptive baseline

Plots
  1. RMSE position vs time (overlay if multiple CSVs).
  2. RMSE heading vs time.
  3. n_updated and n_hot per scan (if maintainer-joined columns are present).
  4. Vertical dashed line at change_injected==1 rows.
"""
import argparse
import csv
import glob
import os
from typing import List, Optional

import matplotlib.pyplot as plt


def _read_csv(path: str):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def _f(rows, key) -> List[float]:
    out = []
    for r in rows:
        v = r.get(key, "")
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            out.append(float("nan"))
    return out


def _inject_times(rows) -> List[float]:
    out = []
    for r in rows:
        try:
            if int(float(r.get("change_injected", "0"))) == 1:
                out.append(float(r["t"]))
        except (TypeError, ValueError):
            pass
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", nargs="+", required=True,
                        help="CSV path(s) or glob(s).")
    parser.add_argument("--labels", nargs="*", default=None,
                        help="Legend labels — must match number of CSVs after expansion.")
    parser.add_argument("--save", default=None,
                        help="If set, save figure to this PNG instead of showing.")
    args = parser.parse_args()

    paths: List[str] = []
    for p in args.csv:
        expanded = sorted(glob.glob(p)) or [p]
        paths.extend(expanded)
    if not paths:
        print("No CSVs found.", flush=True)
        return

    labels = args.labels if args.labels else [os.path.basename(p) for p in paths]
    if len(labels) != len(paths):
        labels = [os.path.basename(p) for p in paths]

    # 3 stacked panels: pos RMSE, heading RMSE, maintainer activity
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    ax_pos, ax_head, ax_act = axes

    for path, label in zip(paths, labels):
        rows = _read_csv(path)
        if not rows:
            continue
        t = _f(rows, "t")
        rp = _f(rows, "rmse_position")
        rh = _f(rows, "rmse_heading")
        nu = _f(rows, "n_updated")
        nh = _f(rows, "n_hot")
        injects = _inject_times(rows)

        ax_pos.plot(t, rp, label=label)
        ax_head.plot(t, rh, label=label)
        if any(not _isnan(v) for v in nu):
            ax_act.plot(t, nu, label=f"{label} n_updated", linestyle="-")
        if any(not _isnan(v) for v in nh):
            ax_act.plot(t, nh, label=f"{label} n_hot", linestyle="--")

        for ti in injects:
            for ax in axes:
                ax.axvline(ti, color="red", linestyle=":", alpha=0.6)

    ax_pos.set_ylabel("RMSE position [m]\n(running 50-sample)")
    ax_pos.grid(True, alpha=0.3)
    ax_pos.legend(loc="best")
    ax_head.set_ylabel("RMSE heading [rad]\n(running 50-sample)")
    ax_head.grid(True, alpha=0.3)
    ax_act.set_ylabel("Maintainer activity\n(cells)")
    ax_act.set_xlabel("t [s]")
    ax_act.grid(True, alpha=0.3)
    if ax_act.has_data():
        ax_act.legend(loc="best", fontsize=8)

    fig.suptitle("Adaptive Map Maintenance — experiment results")
    fig.tight_layout()

    if args.save:
        fig.savefig(args.save, dpi=120)
        print(f"saved {args.save}")
    else:
        plt.show()


def _isnan(x: float) -> bool:
    return x != x


if __name__ == "__main__":
    main()
