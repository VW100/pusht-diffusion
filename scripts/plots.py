"""Draws the README figures from the training logs and the sampler study.

python scripts/plots.py --runs runs --results results
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import get_font_names
import numpy as np

FONTS = get_font_names()
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
plt.rcParams.update({"font.family": [f for f in ("Segoe UI", "Arial", "DejaVu Sans") if f in FONTS], "font.size": 11,
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
                     "grid.linewidth": 1, "axes.axisbelow": True, "ytick.major.size": 0, "savefig.dpi": 200,
                     "figure.facecolor": "white"})
NAMES = {"diffusion": ("Diffusion", BLUE), "regression": ("Regression", ORANGE)}


def load(runs, method):
    logs = [json.loads(p.read_text())["log"] for p in sorted(Path(runs).glob(f"{method}_seed*/log.json"))]
    return np.array([r["epoch"] for r in logs[0]]), np.array([[r["score"] for r in log] for log in logs])


def title(ax, head, sub):
    ax.text(0, 1.14, head, transform=ax.transAxes, fontsize=14, fontweight="bold")
    ax.text(0, 1.06, sub, transform=ax.transAxes, fontsize=11, color=MUTED)


def learning_curves(args):
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for method, (name, color) in NAMES.items():
        epochs, scores = load(args.runs, method)
        ax.fill_between(epochs, scores.min(0), scores.max(0), color=color, alpha=0.12, linewidth=0)
        ax.plot(epochs, scores.mean(0), color=color, linewidth=2, label=name)
        ax.annotate(f"{name}  {scores.mean(0)[-1]:.2f}", (epochs[-1], scores.mean(0)[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center")
    ax.axhline(0.91, color=MUTED, linewidth=1.5, dashes=(6, 4), label="Diffusion in the paper, 0.91")
    ax.set(ylim=(0.75, 1), xlim=(0, epochs[-1]), xlabel="Training epochs", ylabel="Score (axis starts at 0.75)")
    ax.set_yticks([0.75, 0.8, 0.85, 0.9, 0.95, 1])
    ax.legend(frameon=False, loc="lower right", ncols=3)
    title(ax, "Diffusion solves Push-T more reliably than regression",
          "Same network and data. Line: mean of 3 seeds. Band: lowest to highest seed.")
    fig.savefig(Path(args.results) / "learning_curves.png", bbox_inches="tight")


def samplers(args):
    data = json.loads((Path(args.results) / "samplers.json").read_text())
    rows = [r for r in data["rows"] if r["sampler"] == "ddim"]
    steps = [r["steps"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), gridspec_kw={"wspace": 0.25})
    for ax, key, name in zip(axes, ("score", "latency_ms"), ("Score", "Milliseconds per decision")):
        values = [r[key] for r in rows]
        ax.plot(steps, values, color=BLUE, linewidth=2, marker="o", markersize=7, markeredgecolor="white",
                markeredgewidth=1.5)
        ax.set_xscale("log")
        ax.set_xticks(steps, [str(s) for s in steps])
        ax.minorticks_off()
        ax.set(xlabel="Denoising steps (DDIM)", ylabel=name, ylim=(0, 1 if key == "score" else max(values) * 1.15))
        for i in (steps.index(10), steps.index(100)):
            text = f"{values[i]:.2f}" if key == "score" else f"{values[i]:.0f} ms"
            ax.annotate(text, (steps[i], values[i]), xytext=(0, 9), textcoords="offset points", ha="center")
    title(axes[0], "Ten denoising steps score as well as 100", f"3 seeds, {data['episodes']} starts each. Timed on one {data['device']}.")
    fig.savefig(Path(args.results) / "samplers.png", bbox_inches="tight")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--results", default="results")
    args = p.parse_args()
    learning_curves(args)
    samplers(args)
