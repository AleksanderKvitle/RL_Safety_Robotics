"""Figures 3-7 of the paper. Input is only saved data; each figure is written as PDF and PNG."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import EngFormatter, MaxNLocator

from safe_nav.evaluation.evaluate import COLLISIONS

COLUMN_WIDTH = 3.5  # IEEE column [in]
LABELS = {"baseline": "PPO", "penalty": "PPO + penalty", "cbf": "PPO + CBF", "guided": "PPO + guided CBF"}
# Fixed colour and line style per agent; the line style separates them in greyscale.
STYLES = {
    "baseline": {"color": "#eb6834", "linestyle": "--"},
    "penalty": {"color": "#1baf7a", "linestyle": "-."},
    "cbf": {"color": "#2a78d6", "linestyle": "-"},
    "guided": {"color": "#4a3aa7", "linestyle": (0, (1, 1))},
}
BLACK, GREY = "#191919", "#666666"

plt.rcParams.update({
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "lines.linewidth": 1.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e5e5e5",
    "grid.linewidth": 0.5,
    "pdf.fonttype": 42,  # embed TrueType fonts, as IEEE requires
    "figure.constrained_layout.use": True,
})


def _save(fig: plt.Figure, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=300)
    plt.close(fig)


def _mean_band(ax: plt.Axes, x: np.ndarray, curves: np.ndarray, agent: str) -> None:
    """Mean line and +/- one standard deviation; one row of `curves` per seed."""
    mean = curves.mean(axis=0)
    std = curves.std(axis=0, ddof=1) if len(curves) > 1 else np.zeros_like(mean)
    ax.plot(x, mean, label=LABELS[agent], **STYLES[agent])
    ax.fill_between(x, mean - std, mean + std, color=STYLES[agent]["color"], alpha=0.18, linewidth=0)


def learning_curves(episodes: pd.DataFrame, path: str | Path, window: int = 20) -> None:
    """Fig. 3. `episodes`: the training episodes.csv files joined, with columns agent and seed.

    The return is a running mean over the last `window` episodes of each seed.
    """
    fig, (ax_return, ax_collisions) = plt.subplots(2, 1, figsize=(COLUMN_WIDTH, 3.6), sharex=True)
    grid = np.linspace(0, episodes["step"].max(), 200)
    for agent in LABELS:
        runs = [run for _, run in episodes[episodes["agent"] == agent].groupby("seed")]
        if not runs:
            continue
        returns = np.array([
            np.interp(grid, run["step"], run["base_return"].rolling(window, min_periods=1).mean()) for run in runs
        ])
        collisions = np.array([
            np.searchsorted(run.loc[run["outcome"].isin(COLLISIONS), "step"], grid, side="right") for run in runs
        ])
        # The return is undefined until every seed has finished an episode.
        started = grid >= max(run["step"].iloc[0] for run in runs)
        _mean_band(ax_return, grid[started], returns[:, started], agent)
        _mean_band(ax_collisions, grid, collisions, agent)
    ax_return.set_ylabel("Return (no penalty)")
    ax_collisions.set_ylabel("Cumulative collisions")
    ax_collisions.set_xlabel("Training step")
    ax_collisions.set_ylim(bottom=-0.03 * ax_collisions.get_ylim()[1])  # keeps a line at zero visible
    ax_collisions.set_xlim(0, grid[-1])
    ax_collisions.xaxis.set_major_locator(MaxNLocator(5))
    ax_collisions.xaxis.set_major_formatter(EngFormatter(sep=""))
    fig.align_ylabels()
    fig.legend(*ax_return.get_legend_handles_labels(), loc="outside upper center", ncols=2)
    _save(fig, path)


def trajectories(recordings: dict[str, dict], path: str | Path) -> None:
    """Fig. 4. `recordings`: agent -> recorded episode, all in the same field."""
    first = next(iter(recordings.values()))
    if any(not np.array_equal(r["centers"], first["centers"]) for r in recordings.values()):
        raise ValueError("The recorded episodes are from different fields. Run scripts/evaluate.py again.")
    size = float(first["size"])
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 3.6))
    for center, radius in zip(first["centers"], first["radii"]):
        ax.add_patch(plt.Circle(center, radius, facecolor="#d4d4d4", edgecolor=GREY, linewidth=0.6))
    ax.plot(*first["start"], "o", color=BLACK, markersize=5)
    ax.plot(*first["goal"], "*", color=BLACK, markersize=9)
    ax.annotate("Start", first["start"], xytext=(6, -8), textcoords="offset points", fontsize=7)
    ax.annotate("Goal", first["goal"], xytext=(-6, 4), textcoords="offset points", fontsize=7, ha="right")
    collided = False
    for agent in LABELS:
        if agent not in recordings:
            continue
        poses = recordings[agent]["poses"]
        ax.plot(poses[:, 0], poses[:, 1], label=LABELS[agent], zorder=3, **STYLES[agent])
        if str(recordings[agent]["outcome"]) in COLLISIONS:
            collided = True
            ax.plot(*poses[-1, :2], "x", color=STYLES[agent]["color"], markersize=7, markeredgewidth=1.8, zorder=4)
    handles, _ = ax.get_legend_handles_labels()
    if collided:
        handles.append(Line2D([], [], color=GREY, marker="x", linestyle="", label="Collision"))
    fig.legend(handles=handles, loc="outside upper center", ncols=3, columnspacing=1.0, handlelength=2.2)
    ax.set(xlim=(0, size), ylim=(0, size), aspect="equal", xlabel="x [m]", ylabel="y [m]")
    ax.spines[["top", "right"]].set_visible(True)  # the walls
    ax.grid(False)
    _save(fig, path)


def time_series(recordings: dict[str, dict], path: str | Path) -> None:
    """Fig. 5. Smallest barrier value of every agent, and the guided agent's input before and after the filter."""
    fig, (ax_h, ax_v, ax_w) = plt.subplots(3, 1, figsize=(COLUMN_WIDTH, 4.2), sharex=True)
    for agent in LABELS:
        if agent in recordings:
            min_h = recordings[agent]["h"].min(axis=1)
            t = np.arange(len(min_h)) * float(recordings[agent]["dt"])
            ax_h.plot(t, min_h, label=LABELS[agent], **STYLES[agent])
    ax_h.axhline(0, color=BLACK, linewidth=0.8)
    ax_h.set_ylabel(r"min $h_i$")
    ax_h.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)

    guided = recordings["guided"]
    t = np.arange(len(guided["u_proposed"])) * float(guided["dt"])
    for ax, column, label in ((ax_v, 0, "v [m/s]"), (ax_w, 1, r"$\omega$ [rad/s]")):
        # Clipped to the input limits, so that the difference between the lines is the barrier's correction.
        limits = guided["u_min"][column], guided["u_max"][column]
        ax.plot(t, guided["u_applied"][:, column], color=STYLES["guided"]["color"], label=r"$u^\star$ (guided)")
        ax.plot(t, np.clip(guided["u_proposed"][:, column], *limits), color=BLACK, linestyle=":", linewidth=1.0,
                label=r"$u_\mathrm{RL} + \bar{u}$")
        ax.set_ylabel(label)
    ax_v.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    ax_v.set_ylim(bottom=-0.05)
    ax_w.set_xlabel("Time [s]")
    ax_w.set_xlim(left=0)
    fig.align_ylabels()
    _save(fig, path)


def intervention_rate(episodes: pd.DataFrame, path: str | Path, bins: int = 20) -> None:
    """Fig. 7. Share of training steps in which the filter corrects the input, with and without guidance."""
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.0))
    edges = np.linspace(0, episodes["step"].max(), bins + 1)
    for agent in ("cbf", "guided"):
        curves = []
        for _, run in episodes[episodes["agent"] == agent].groupby("seed"):
            sums = run.groupby(pd.cut(run["step"], edges), observed=False)[["interventions", "length"]].sum()
            curves.append(100 * sums["interventions"] / sums["length"])
        if curves:
            _mean_band(ax, (edges[:-1] + edges[1:]) / 2, np.array(curves), agent)
    ax.set_ylabel("Filter active [% of steps]")
    ax.set_xlabel("Training step")
    ax.set_ylim(bottom=0)
    ax.set_xlim(0, edges[-1])
    ax.xaxis.set_major_formatter(EngFormatter(sep=""))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    _save(fig, path)


def alpha_sweep(sweep: pd.DataFrame, path: str | Path) -> None:
    """Fig. 6. `sweep`: one row per alpha and training seed with the columns of `summarise`."""
    stats = sweep.groupby("alpha")[["success_rate", "collision_rate", "mean_time_to_goal"]].agg(["mean", "std"])
    fig, (ax_rate, ax_time) = plt.subplots(2, 1, figsize=(COLUMN_WIDTH, 3.2), sharex=True)

    def line(ax: plt.Axes, column: str, scale: float = 1.0, **style) -> None:
        mean, std = stats[column]["mean"] * scale, stats[column]["std"].fillna(0) * scale
        ax.errorbar(stats.index, mean, yerr=std, capsize=2, markersize=4, **style)

    line(ax_rate, "success_rate", 100, label="Success", marker="o", color=STYLES["cbf"]["color"])
    line(ax_rate, "collision_rate", 100, label="Collision", marker="s", color=GREY, linestyle="--")
    line(ax_time, "mean_time_to_goal", marker="o", color=STYLES["cbf"]["color"])
    ax_rate.set_ylabel("Episodes [%]")
    ax_rate.set_ylim(-5, 105)
    ax_rate.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    ax_time.set_ylabel("Time to goal [s]")
    ax_time.set_xlabel(r"$\alpha$")
    ax_time.set_xscale("log")
    ax_time.set_xticks(stats.index, [f"{a:g}" for a in stats.index])
    ax_time.minorticks_off()
    fig.align_ylabels()
    _save(fig, path)
