"""Plots comparing training runs."""

import statistics
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure

TEXT = "#666666"
GRID = "#e7e7e7"
MAX_SCORE = 500
SEED_COLORS = ["#257de0", "#f2a600", "#008a17", "#ee7fac", "#191919"]

Runs = list[list[float]]  # one list of scores per seed: the average score of every iteration


def style_axes(ax: Axes, title: str) -> None:
    ax.set_title(title, loc="left")
    ax.set_xlabel("games played", color=TEXT)
    ax.set_ylim(0, MAX_SCORE * 1.04)
    ax.set_yticks(range(0, MAX_SCORE + 1, 100))
    ax.set_xlim(left=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT, length=0)


def games_axis(runs: Runs, games_per_iteration: int) -> list[int]:
    """Return how many games had been played at the end of every iteration."""
    return [games_per_iteration * (i + 1) for i in range(len(runs[0]))]


def save_learning_curves(
    results: dict[str, Runs], colors: dict[str, str], games_per_iteration: int, path: Path
) -> None:
    """Save a figure with the mean score of every algorithm and the range between its seeds."""
    fig = Figure(figsize=(9, 5), layout="constrained")
    ax = fig.subplots()
    for name, runs in results.items():
        games = games_axis(runs, games_per_iteration)
        by_iteration = list(zip(*runs, strict=True))  # scores of all seeds, per iteration
        ax.fill_between(
            games,
            [min(scores) for scores in by_iteration],
            [max(scores) for scores in by_iteration],
            color=colors[name],
            alpha=0.12,
            linewidth=0,
        )
        means = [statistics.mean(scores) for scores in by_iteration]
        ax.plot(games, means, color=colors[name], linewidth=2, label=name)
    style_axes(ax, "Average score while learning")
    ax.set_ylabel("score (500 is the maximum)", color=TEXT)
    ax.legend(frameon=False, labelcolor=TEXT, loc="lower right")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def save_seed_panels(results: dict[str, Runs], games_per_iteration: int, path: Path) -> None:
    """Save a figure with one panel per algorithm and one line per seed.

    A seed has the same color in every panel. There are colors for up to five seeds.
    """
    fig = Figure(figsize=(11, 4.2), layout="constrained")
    axes = fig.subplots(1, len(results), sharey=True)
    for ax, (name, runs) in zip(axes, results.items(), strict=True):
        games = games_axis(runs, games_per_iteration)
        for seed, run in enumerate(runs):
            ax.plot(games, run, color=SEED_COLORS[seed], linewidth=1.8, label=f"seed {seed}")
        style_axes(ax, name)
    axes[0].set_ylabel("score (500 is the maximum)", color=TEXT)
    axes[-1].legend(frameon=False, labelcolor=TEXT, loc="lower right")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
