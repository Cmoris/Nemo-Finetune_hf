#!/usr/bin/env python3
"""Plot the KD-weight trend of a counterfactual KD run from trainer_state.json.

--input may be a trainer_state.json or a run directory. For a directory, its own
trainer_state.json is used if present, otherwise the one in the latest checkpoint-N.
Uses the averaged log entries (kd_weight, policy_prob_w*, cf_*_w*, cf_best_w) and,
when present, the per-step entries (kd_choice, kd_probs).
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Works on servers without a display.
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "output/counterfactual_kd_beta"


def resolve_state(path):
    path = Path(path)
    if path.is_file():
        return path
    if (path / "trainer_state.json").is_file():
        return path / "trainer_state.json"
    ckpts = [p for p in path.glob("checkpoint-*/trainer_state.json")
             if re.fullmatch(r"checkpoint-\d+", p.parent.name)]
    if not ckpts:
        raise ValueError(f"No trainer_state.json found under {path}")
    return max(ckpts, key=lambda p: int(p.parent.name.split("-")[1]))


def action_keys(rows, prefix):
    """Keys like policy_prob_w0.25 -> sorted by action value."""
    keys = {k for row in rows for k in row if k.startswith(prefix)}
    return sorted(keys, key=lambda k: float(k[len(prefix):]))


def moving_average(values, window):
    """Trailing mean, using shorter windows at the start."""
    sums = np.concatenate(([0.0], np.cumsum(values, dtype=float)))
    stops = np.arange(1, len(values) + 1)
    starts = np.maximum(0, stops - window)
    return (sums[stops] - sums[starts]) / (stops - starts)


def plot(history, output_dir, window, dpi):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    def save(fig, name):
        path = output_dir / name
        fig.tight_layout()
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)

    logged = [r for r in history if "kd_weight" in r]
    choices = [r for r in history if "kd_choice" in r]
    if not logged and not choices:
        raise ValueError("No kd_weight / kd_choice entries in log_history")

    # 1. KD weight trend.
    fig, ax = plt.subplots(figsize=(11, 5))
    if choices:
        steps = np.array([r["step"] for r in choices])
        ws = np.array([r["kd_choice"] for r in choices], dtype=float)
        ax.scatter(steps, ws, s=4, alpha=0.15, color="#2878b5", label="Per-step choice (kd_choice)")
        ax.plot(steps, moving_average(ws, window), color="#d95319", linewidth=2,
                label=f"Per-step trailing mean ({window} steps)")
    if logged:
        ax.plot([r["step"] for r in logged], [r["kd_weight"] for r in logged], color="#4d4d4d",
                linewidth=1, alpha=0.8, label="Logged mean kd_weight (per logging_steps)")
    best = [r for r in history if "cf_best_w" in r]
    if best:
        ax.plot([r["step"] for r in best], [r["cf_best_w"] for r in best], color="#77ac30",
                linewidth=1, alpha=0.7, linestyle="--", label="Counterfactual best w (cf_best_w)")
    ax.set(ylim=(-0.05, 1.05), xlabel="Step", ylabel="KD weight w",
           title="KD weight over training  (L = (1-w)·CE + w·KD)")
    ax.legend()
    ax.grid(alpha=0.2)
    save(fig, "kd_weight_trend.png")

    # 2. Policy action probabilities.
    prob_keys = action_keys(logged, "policy_prob_w")
    if prob_keys:
        rows = [r for r in logged if all(k in r for k in prob_keys)]
        steps = [r["step"] for r in rows]
        fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
        axes[0].stackplot(steps, *[[r[k] for r in rows] for k in prob_keys],
                          labels=[f"w={k[len('policy_prob_w'):]}" for k in prob_keys], alpha=0.85)
        axes[0].set(ylim=(0, 1), ylabel="Probability", title="Policy action probabilities")
        axes[0].legend(loc="upper left", ncol=len(prob_keys), fontsize=8)
        ent = [r for r in rows if "policy_entropy" in r]
        if ent:
            axes[1].plot([r["step"] for r in ent], [r["policy_entropy"] for r in ent], color="#2878b5")
            axes[1].axhline(np.log(len(prob_keys)), color="gray", linestyle="--", linewidth=1,
                            label="Uniform entropy")
            axes[1].legend()
        axes[1].set(xlabel="Step", ylabel="Policy entropy")
        for ax in axes:
            ax.grid(alpha=0.2)
        save(fig, "policy_probs_trend.png")

    # 3. Counterfactual score of each action (e.g. cf_wer_w0.25).
    cf_keys = sorted({k for r in logged for k in r if re.fullmatch(r"cf_[a-z]+_w[0-9.]+", k)},
                     key=lambda k: float(k.rsplit("_w", 1)[1]))
    if cf_keys:
        fig, ax = plt.subplots(figsize=(11, 5))
        for k in cf_keys:
            rows = [r for r in logged if k in r]
            ax.plot([r["step"] for r in rows], [r[k] for r in rows], linewidth=1, label=k)
        ax.set(xlabel="Step", ylabel="Score after virtual step (lower is better)",
               title="Counterfactual reward-batch score per action")
        ax.legend()
        ax.grid(alpha=0.2)
        save(fig, "cf_scores_trend.png")

    # 4. Distribution of chosen w.
    if choices:
        counts = Counter(round(r["kd_choice"], 4) for r in choices)
        actions = sorted(counts)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar([str(a) for a in actions], [counts[a] / len(choices) for a in actions], color="#2878b5")
        ax.set(xlabel="KD weight w", ylabel="Fraction of steps",
               title=f"Chosen w over {len(choices):,} steps (mean = {np.mean([r['kd_choice'] for r in choices]):.4f})")
        ax.grid(axis="y", alpha=0.2)
        save(fig, "kd_weight_distribution.png")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help="trainer_state.json or run directory")
    parser.add_argument("--output_dir", type=Path, help="Default: plots/ next to trainer_state.json")
    parser.add_argument("--smooth_window", type=int, default=200, help="Per-step trailing mean window")
    parser.add_argument("--start_step", type=int)
    parser.add_argument("--end_step", type=int)
    parser.add_argument("--dpi", type=int, default=160)
    args = parser.parse_args()
    if min(args.smooth_window, args.dpi) < 1:
        parser.error("smooth_window and dpi must be positive")
    try:
        state = resolve_state(args.input)
        history = [r for r in json.loads(state.read_text(encoding="utf-8"))["log_history"]
                   if (args.start_step is None or r.get("step", 0) >= args.start_step)
                   and (args.end_step is None or r.get("step", 0) <= args.end_step)]
        paths = plot(history, args.output_dir or state.parent / "plots", args.smooth_window, args.dpi)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Read {state}")
    print(f"Logged entries: {sum('kd_weight' in r for r in history)}, "
          f"per-step entries: {sum('kd_choice' in r for r in history)}")
    for path in paths:
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
