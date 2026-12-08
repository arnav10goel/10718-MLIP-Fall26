"""Bar plots for covariate, label, and domain shift slides."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "final presentation" / "figures"

PREC = "#0f766e"
REC = "#b45309"
F2 = "#1d4ed8"
SINGLE = "#1d4ed8"
SLICE = ["#1d4ed8", "#0f766e", "#b45309"]
MODELS = ["#1d4ed8", "#0f766e", "#b45309", "#6d28d9"]


def style() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 10,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
    })


def grouped(ax, labels, series, colors, names, ymax=1.05, legend=True) -> None:
    x = np.arange(len(labels))
    n = len(series)
    width = min(0.22, 0.7 / n)
    offset = (n - 1) * width / 2
    for i, (values, color, name) in enumerate(zip(series, colors, names)):
        left = x - offset + i * width
        heights = [0.0 if v is None else v for v in values]
        bars = ax.bar(left, heights, width, color=color, label=name, zorder=2)
        for bar, value in zip(bars, values):
            if value is None:
                bar.set_height(0)
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    0.03,
                    "—",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color="#4b5563",
                )
            else:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 0.02,
                    f"{value:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, ymax)
    ax.set_ylabel("F2" if names == ["F2"] or (len(names) == 1) else "Score")
    if legend and n > 1:
        ax.legend(frameon=False, ncol=n, loc="upper right")


def covariate() -> None:
    fig, ax = plt.subplots(figsize=(3.6, 2.3))
    labels = ["Original", "Low res", "Darkened"]
    values = [0.53, 0.45, 0.35]
    bars = ax.bar(labels, values, color=SINGLE, width=0.5, zorder=2)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.015,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylabel("F2")
    ax.set_ylim(0, 0.72)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "covariate.png", dpi=180)
    plt.close(fig)


def label_shift() -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    grouped(
        ax,
        ["Precision", "Recall", "F2"],
        [
            [0.67, 0.50, 0.53],
            [0.28, 0.50, 0.43],
            [0.85, 0.42, 0.47],
        ],
        SLICE,
        ["50-50", "80-20", "20-80"],
    )
    fig.tight_layout(pad=0.35)
    fig.savefig(OUT / "label.png", dpi=180)
    plt.close(fig)


def domain_shift() -> None:
    fig, ax = plt.subplots(figsize=(7.6, 3.3))
    grouped(
        ax,
        ["Selection tasks", "Selection tasks\nheld-out", "Unseen tasks"],
        [
            [0.71, 0.67, 0.36],
            [0.38, 0.59, 0.00],
            [0.71, 0.00, 0.19],
            [0.38, 0.00, None],
        ],
        MODELS,
        ["Argon", "3.8 Flash", "Muse", "GLM 5.3"],
        ymax=0.95,
    )
    ax.set_ylabel("F2")
    fig.tight_layout(pad=0.35)
    fig.savefig(OUT / "domain_grouped.png", dpi=180)
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    covariate()
    label_shift()
    domain_shift()
    print(f"wrote {OUT.relative_to(REPO)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
