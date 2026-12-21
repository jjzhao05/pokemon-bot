import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.nonparametric.smoothers_lowess import lowess

TRAINING_METRICS_CSV = "training_metrics.csv"
EVAL_RESULTS_CSV = "evaluation_results.csv"
OUTPUT_DIR = "plots"

# encoder runs to overlay in the comparison plot (label -> evaluation CSV)
COMPARISON_RUNS = {
    "mlp": "evaluation_results.csv",
    "attention": "evaluation_results_attention.csv",
    "gru": "evaluation_results_gru.csv",
}

LOESS_FRAC = 0.08  # fraction of points used for each local fit - lower = less smooth
LOESS_MIN_POINTS = 8  # floor on neighbors per local fit - keeps sparse series (eval) actually smoothed
LOESS_LINE_COLOR = "black"  # fixed contrasting color for single-series plots


def darken(color, factor=0.5):
    r, g, b = mcolors.to_rgb(color)
    return (r * factor, g * factor, b * factor)


def add_loess(ax, x, y, line_color, label=None):
    mask = x.notna() & y.notna()
    x, y = x[mask], y[mask]
    if len(x) < 5:
        return
    order = x.argsort()
    x, y = x.to_numpy()[order], y.to_numpy()[order]
    # for small series, LOESS_FRAC alone can round down to ~1-2 neighbors,
    # which just reconnects the raw points instead of smoothing them
    frac = max(LOESS_FRAC, LOESS_MIN_POINTS / len(x))
    smoothed = lowess(y, x, frac=min(frac, 1.0), return_sorted=True)
    ax.plot(smoothed[:, 0], smoothed[:, 1], color=line_color, linewidth=2.5, label=label, zorder=5)


def plot_series(ax, df, column, title, color="tab:blue"):
    x, y = df["episode"], df[column]
    ax.scatter(x, y, s=8, alpha=0.25, color=color)
    add_loess(ax, x, y, LOESS_LINE_COLOR)
    ax.set_title(title)
    ax.set_xlabel("episode")
    ax.grid(alpha=0.3)


def plot_training_metrics():
    if not os.path.exists(TRAINING_METRICS_CSV):
        print(f"Skipping training metrics - {TRAINING_METRICS_CSV} not found yet.")
        return

    df = pd.read_csv(TRAINING_METRICS_CSV)
    columns = [
        ("epsilon", "Epsilon"),
        ("avg_reward", "Avg reward"),
        ("avg_loss", "Avg loss"),
        ("steps", "Steps per episode"),
        ("battle_turns", "Battle turns"),
        ("duration_seconds", "Episode duration (s)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for (col, title), ax in zip(columns, axes.flat):
        if col in df.columns:
            plot_series(ax, df, col, title)
        else:
            ax.set_visible(False)

    fig.suptitle("Training metrics")
    fig.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "training_metrics.png")
    fig.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


def plot_evaluation_results():
    if not os.path.exists(EVAL_RESULTS_CSV):
        print(f"Skipping evaluation results - {EVAL_RESULTS_CSV} not found yet.")
        return

    df = pd.read_csv(EVAL_RESULTS_CSV)
    opponents = sorted(df["opponent"].unique())
    colors = plt.cm.tab10.colors

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, opponent in enumerate(opponents):
        sub = df[df["opponent"] == opponent]
        color = colors[i % len(colors)]
        # label lives on the scatter so the legend still works even when
        # there aren't enough points yet for a LOESS line (needs 5+)
        ax.scatter(sub["episode"], sub["win_rate"], s=20, alpha=0.4, color=color, label=opponent)
        add_loess(ax, sub["episode"], sub["win_rate"], darken(color))

    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("episode")
    ax.set_ylabel("win rate")
    ax.set_title("Evaluation win rate by opponent")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "evaluation_results.png")
    fig.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


def plot_encoder_comparison():
    """One panel per opponent, one line per encoder run, so mlp vs attention is direct."""
    runs = {label: pd.read_csv(path) for label, path in COMPARISON_RUNS.items() if os.path.exists(path)}
    if len(runs) < 2:
        print("Skipping encoder comparison - need evaluation CSVs for both encoders.")
        return

    opponents = sorted(set().union(*(df["opponent"].unique() for df in runs.values())))
    colors = plt.cm.tab10.colors

    cols = 2
    rows = (len(opponents) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, 4.5 * rows), squeeze=False)

    for ax, opponent in zip(axes.flat, opponents):
        for i, (label, df) in enumerate(runs.items()):
            sub = df[df["opponent"] == opponent]
            color = colors[i % len(colors)]
            ax.scatter(sub["episode"], sub["win_rate"], s=20, alpha=0.4, color=color, label=label)
            add_loess(ax, sub["episode"], sub["win_rate"], darken(color))
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=1)
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(f"vs {opponent}")
        ax.set_xlabel("episode")
        ax.set_ylabel("win rate")
        ax.legend()
        ax.grid(alpha=0.3)

    for ax in list(axes.flat)[len(opponents):]:
        ax.set_visible(False)

    fig.suptitle("Encoder comparison: evaluation win rate")
    fig.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "encoder_comparison.png")
    fig.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plot_training_metrics()
    plot_evaluation_results()
    plot_encoder_comparison()


if __name__ == "__main__":
    main()
