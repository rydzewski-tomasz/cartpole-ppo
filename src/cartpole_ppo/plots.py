"""Plots comparing training runs."""

import statistics
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure

TEXT = "#666666"
GRID = "#e7e7e7"
MAX_SCORE = 500
PRAISE = "#257de0"
BLAME = "#ec4647"
SEED_COLORS = ["#257de0", "#f47230", "#00b894", "#a23b8f", "#3a3f4b"]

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


def style_step_axes(ax: Axes, title: str) -> None:
    """Style a plot that follows one game step by step."""
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel("step of the game", color=TEXT)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(colors=TEXT, length=0)
    ax.margins(x=0.01)


def save_ratings(panels: dict[str, list[float]], path: Path) -> None:
    """Save a figure with the rating of every action of one game, one panel per method."""
    fig = Figure(figsize=(11, 3.6), layout="constrained")
    axes = fig.subplots(1, len(panels), sharey=True)
    for ax, (title, ratings) in zip(axes, panels.items(), strict=True):
        steps = range(1, len(ratings) + 1)
        praised = [max(rating, 0) for rating in ratings]
        blamed = [min(rating, 0) for rating in ratings]
        ax.fill_between(steps, praised, color=PRAISE, linewidth=0, label="do it more often")
        ax.fill_between(steps, blamed, color=BLAME, linewidth=0, label="do it less often")
        ax.axhline(0, color=TEXT, linewidth=0.8)
        style_step_axes(ax, title)
    axes[0].set_ylabel("rating of the action", color=TEXT)
    axes[0].legend(frameon=False, labelcolor=TEXT, loc="lower left")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def save_critic_predictions(
    panels: dict[str, list[list[float]]], returns: list[float], path: Path
) -> None:
    """Save a figure comparing the critic's predictions with what followed, before a lost game ends.

    Every panel holds one list of predictions per game, for its last `len(returns)` steps.
    `returns` are the true values, which are the same in every lost game.
    """
    fig = Figure(figsize=(11, 3.8), layout="constrained")
    axes = fig.subplots(1, len(panels), sharey=True)
    steps = range(-len(returns), 0)
    for ax, (title, games) in zip(axes, panels.items(), strict=True):
        by_step = list(zip(*games, strict=True))  # predictions of all games, per step
        quartiles = [statistics.quantiles(values, n=4) for values in by_step]
        ax.fill_between(
            steps,
            [q[0] for q in quartiles],
            [q[2] for q in quartiles],
            color=PRAISE,
            alpha=0.15,
            linewidth=0,
        )
        means = [statistics.mean(values) for values in by_step]
        ax.plot(steps, means, color=PRAISE, linewidth=2, label="predicted by the critic")
        ax.plot(steps, returns, color="#f2a600", linewidth=2, label="what really followed")
        style_step_axes(ax, title)
        ax.set_xlabel("steps before the game was lost", color=TEXT)
        ax.set_xticks(range(-len(returns), 1, 20), range(len(returns), -1, -20))
    axes[0].set_ylim(bottom=0)  # shared by all panels
    axes[0].set_ylabel("reward still to come", color=TEXT)
    axes[0].legend(frameon=False, labelcolor=TEXT, loc="lower left")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
