from pathlib import Path

import matplotlib.pyplot as plt

from conformallab.data import DATASETS, MODELS

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#24ac5a"
INK, MUTED, GREY = "#191919", "#666666", "#c9c9c9"
STYLE = {
    "font.size": 10,
    "text.color": INK,
    "axes.edgecolor": GREY,
    "axes.labelcolor": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlelocation": "left",
    "xtick.color": MUTED,
    "ytick.color": INK,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
}


def draw_all(results: dict, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        filtering_effect(results, folder / "filtering.png")
        entropy_scaling(results, folder / "entropy_scaling.png")


def filtering_effect(results: dict, path: Path) -> None:
    """What filtering at 0.9 does to coverage, against the same number of random images."""
    scores = {"lac": ("LAC", BLUE), "aps": ("APS", ORANGE), "raps": ("RAPS", AQUA)}
    fig, axes = plt.subplots(1, len(MODELS), figsize=(9.5, 3.4), sharex=True, sharey=True)
    for axis, (model, title) in zip(axes, MODELS.items(), strict=True):
        for row, dataset in enumerate(DATASETS):
            for offset, (score, (label, color)) in enumerate(scores.items()):
                [found] = [
                    result
                    for result in results[model][dataset]["filtering"]
                    if result["score"] == score and result["confidence"] == 0.9
                ]
                change = found["pseudo"]["coverage"] - found["random_pseudo"]["coverage"]
                axis.barh(
                    row + (offset - 1) * 0.26,
                    change * 100,
                    height=0.22,
                    color=color,
                    label=label if row == 0 else None,
                )
        axis.axvline(0, color=INK, linewidth=1)
        axis.set_title(f"CLIP {title}")
        axis.set_yticks(range(len(DATASETS)), DATASETS.values())
        axis.tick_params(axis="y", length=0)
        axis.spines["left"].set_visible(False)
    axes[0].invert_yaxis()
    axes[1].set_xlabel("Change in coverage from filtering (percentage points)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper right", ncols=3, frameon=False, bbox_to_anchor=(0.92, 1.08)
    )
    fig.suptitle(
        "Keeping only confident predictions helps APS and RAPS but hurts LAC",
        x=0.06,
        y=1.13,
        ha="left",
        weight="bold",
    )
    fig.savefig(path)
    plt.close(fig)


def entropy_scaling(results: dict, path: Path) -> None:
    """Coverage on ImageNet-A for each model, before and after entropy scaling."""
    strategies = {
        "source": ("No change", MUTED),
        "ecp1": ("Linear (ECP1)", BLUE),
        "ecp2": ("Quadratic (ECP2)", ORANGE),
    }
    fig, axis = plt.subplots(figsize=(8, 2.7))
    axis.axvspan(88, 92, color="#e9f1fb", zorder=0)
    axis.text(90, -0.62, "pass: 88 to 92%", ha="center", color=MUTED)
    for row, model in enumerate(MODELS):
        found = results[model]["imagenet_a"]["strategies"]
        values = [found[name]["coverage"] * 100 for name in strategies]
        axis.plot([min(values), max(values)], [row, row], color=GREY, linewidth=2, zorder=1)
        for value, (label, color) in zip(values, strategies.values(), strict=True):
            axis.scatter(value, row, s=80, color=color, zorder=3, label=label if row == 0 else None)
            axis.annotate(
                f"{value:.1f}", (value, row), (0, 9), textcoords="offset points", ha="center"
            )
    axis.set_yticks(range(len(MODELS)), [f"CLIP {title}" for title in MODELS.values()])
    axis.tick_params(axis="y", length=0)
    axis.spines["left"].set_visible(False)
    axis.set(xlim=(66, 97), ylim=(2.5, -0.95), xlabel="Coverage on ImageNet-A (%)")
    axis.legend(loc="lower left", frameon=False, bbox_to_anchor=(0, 0.02))
    axis.set_title(
        "The right amount of entropy scaling depends on the model", weight="bold", pad=10
    )
    fig.savefig(path)
    plt.close(fig)
