"""Draw the walk-forward forecast against actual recessions."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, LINE, SHADE = "#191919", "#666666", "#257de0", "#e6e6e6"


def draw(results, recession, path):
    x = [q.year + (q.quarter - 1) / 4 for q in results.index]
    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=160)
    shaded = recession.reindex(results.index)
    for left, flag in zip(x, shaded, strict=True):
        if flag:
            ax.axvspan(left, left + 0.25, color=SHADE, lw=0)
    ax.plot(x, 100 * results["risk"], color=LINE, lw=2)
    ax.set_xlim(x[0], x[-1] + 0.25)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", color="#eeeeee", lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED, labelsize=9)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.text(0.065, 0.93, "Chance of a recession within a year, forecast one quarter at a time", color=INK, fontsize=12, weight="bold")
    fig.text(0.065, 0.875, "Shaded: actual recessions (NBER). Each point uses only earlier quarters for training.", color=MUTED, fontsize=9)
    fig.subplots_adjust(left=0.065, right=0.98, top=0.83, bottom=0.09)
    fig.savefig(path)
    plt.close(fig)
