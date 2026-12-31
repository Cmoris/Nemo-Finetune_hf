#!/usr/bin/env python3
"""Plot Q-Former JSONL metrics without loading training models.

Run without arguments to plot output/grpo_distill_v3_t2/qformer_metrics.jsonl.
Paths passed on the command line are relative to the current working directory.
The log contains no token mask: weight statistics include ALL logged positions,
including padding, and can differ from the masked student_mean_kd_weight.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Works on servers without a display.
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "output/grpo_distill_v3_1_t3_init0.5/qformer_metrics.jsonl"


def flatten_numbers(value):
    """Handle variable-length inner-step/batch/token lists without padding."""
    if isinstance(value, list):
        for item in value:
            yield from flatten_numbers(item)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if np.isfinite(value):
            yield float(value)


def read_metrics(path, bins=60, start=None, end=None):
    """Stream JSONL; retain only per-iteration summaries and histograms."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    histogram = np.zeros(bins, dtype=np.int64)
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                # Training may still be writing the final line. Other malformed
                # records should not silently disappear from the plots.
                if not line.endswith("\n"):
                    print(f"Warning: skipped incomplete final line {line_number}", file=sys.stderr)
                    break
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}")
            iteration = record.get("iteration", line_number)
            if not isinstance(iteration, (int, float)) or not np.isfinite(iteration):
                raise ValueError(f"Invalid iteration at {path}:{line_number}")
            if start is not None and iteration < start:
                continue
            if end is not None and iteration > end:
                continue
            weights = np.fromiter(flatten_numbers(record.get("student_update_weights")), dtype=float)
            rewards = np.fromiter(flatten_numbers(record.get("rewards")), dtype=float)
            if weights.size and ((weights < 0).any() or (weights > 1).any()):
                raise ValueError(f"Weights outside [0, 1] at {path}:{line_number}")
            row = {"iteration": iteration}
            row["adaptive_reward"] = "wer_costs" in record and "ada_costs" in record
            if weights.size:
                counts, _ = np.histogram(weights, bins=edges)
                histogram += counts
                row.update(weight_count=int(weights.size), weight_mean=float(weights.mean()),
                           weight_std=float(weights.std()), weight_min=float(weights.min()),
                           weight_max=float(weights.max()), histogram=counts / weights.size)
            if rewards.size:
                row.update(reward_mean=float(rewards.mean()), reward_min=float(rewards.min()),
                           reward_max=float(rewards.max()))
            masked_mean = record.get("student_mean_kd_weight")
            if isinstance(masked_mean, (int, float)) and np.isfinite(masked_mean):
                row["masked_mean"] = float(masked_mean)
            rows.append(row)
    if not rows:
        raise ValueError("No records found in the selected iteration range")
    if not histogram.sum():
        raise ValueError("No finite student_update_weights found")
    if not any("reward_mean" in row for row in rows):
        raise ValueError("No finite rewards found")
    return rows, edges, histogram


def moving_average(values, window):
    """Trailing mean, using shorter windows at the start."""
    sums = np.concatenate(([0.0], np.cumsum(values, dtype=float)))
    stops = np.arange(1, len(values) + 1)
    starts = np.maximum(0, stops - window)
    return (sums[stops] - sums[starts]) / (stops - starts)


def plot_metrics(rows, edges, histogram, output_dir, window=20, dpi=160):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    def save(fig, name):
        path = output_dir / name
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)

    weight_rows = [row for row in rows if "weight_mean" in row]
    iterations = np.array([row["iteration"] for row in weight_rows])
    total = int(histogram.sum())
    mean = sum(row["weight_mean"] * row["weight_count"] for row in weight_rows) / total
    low = min(row["weight_min"] for row in weight_rows)
    high = max(row["weight_max"] for row in weight_rows)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(edges[:-1], histogram / total, width=np.diff(edges), align="edge",
           color="#2878b5", edgecolor="white", linewidth=0.4)
    ax.axvline(mean, color="#d95319", linestyle="--", label=f"Mean = {mean:.9g}")
    ax.set(xlim=(0, 1), xlabel="Student KD weight", ylabel="Fraction of logged positions",
           title="student_update_weights: pooled distribution")
    ax.text(0.02, 0.96, f"Positions: {total:,}\nMin: {low:.12g}\nMax: {high:.12g}",
            transform=ax.transAxes, va="top")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.2)
    fig.text(0.5, 0.01, "All logged positions (padding cannot be excluded: no mask in JSONL).",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "student_update_weights_distribution.png")

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    means = np.array([row["weight_mean"] for row in weight_rows])
    axes[0].fill_between(iterations, [row["weight_min"] for row in weight_rows],
                         [row["weight_max"] for row in weight_rows],
                         color="#2878b5", alpha=0.2, label="Logged min-max")
    axes[0].plot(iterations, means, color="#2878b5", label="Logged mean (includes padding)")
    masked = [row for row in weight_rows if "masked_mean" in row]
    if masked:
        axes[0].plot([row["iteration"] for row in masked], [row["masked_mean"] for row in masked],
                     color="#d95319", linestyle="--", label="Training mean (valid tokens)")
    axes[0].set(ylabel="KD weight", title="Student update weights over training")
    axes[0].ticklabel_format(axis="y", style="plain", useOffset=False)
    axes[0].legend()
    axes[1].plot(iterations, [row["weight_std"] for row in weight_rows], color="#2878b5")
    axes[1].set(xlabel="Iteration", ylabel="Weight standard deviation")
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    save(fig, "student_update_weights_trend.png")

    reward_rows = [row for row in rows if "reward_mean" in row]
    iterations = np.array([row["iteration"] for row in reward_rows])
    means = np.array([row["reward_mean"] for row in reward_rows])
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.fill_between(iterations, [row["reward_min"] for row in reward_rows],
                    [row["reward_max"] for row in reward_rows],
                    color="#2878b5", alpha=0.18, label="Candidate min-max")
    ax.plot(iterations, means, color="#2878b5", alpha=0.5, linewidth=1, label="Candidate mean")
    ax.plot(iterations, moving_average(means, window), color="#d95319", linewidth=2,
            label=f"Trailing mean ({window} logged iterations)")
    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    adaptive = any(row.get("adaptive_reward", False) for row in reward_rows)
    if adaptive:
        ax.set(xlabel="Iteration", ylabel="Combined standardized cost (lower is better)",
               title="AdaReward: z(WER cost) + coefficient * z(Ada cost)")
    else:
        ax.set(xlabel="Iteration", ylabel="Raw reward (WER_after - WER_before)",
               title="Look-ahead rewards over training (lower is better; negative = WER improvement)")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    save(fig, "rewards_trend.png")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Training metrics JSONL")
    parser.add_argument("--output_dir", type=Path, help="Default: plots/ next to the input JSONL")
    parser.add_argument("--bins", type=int, default=60, help="Histogram bins in [0, 1]")
    parser.add_argument("--smooth_window", type=int, default=20, help="Reward trailing mean window")
    parser.add_argument("--start_iteration", type=int)
    parser.add_argument("--end_iteration", type=int)
    parser.add_argument("--dpi", type=int, default=160)
    args = parser.parse_args()
    if min(args.bins, args.smooth_window, args.dpi) < 1:
        parser.error("bins, smooth_window and dpi must be positive")
    if (args.start_iteration is not None and args.end_iteration is not None
            and args.start_iteration > args.end_iteration):
        parser.error("start_iteration must not exceed end_iteration")
    try:
        rows, edges, histogram = read_metrics(
            args.input, args.bins, args.start_iteration, args.end_iteration)
        paths = plot_metrics(rows, edges, histogram, args.output_dir or args.input.parent / "plots",
                             args.smooth_window, args.dpi)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Read {len(rows)} records; {int(histogram.sum()):,} logged weight positions.")
    print("Note: weights include padding; rewards are lower-is-better costs.")
    for path in paths:
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
