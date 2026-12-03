"""Draw the tutorial's logical CNOT ladder and lattice-surgery circuit as PNGs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import Circle, FancyBboxPatch

HERE = Path(__file__).resolve().parent
INK = "#263449"
PURPLE = "#7646ac"
BLUE = "#e9f1fb"
ORANGE = "#fff0d9"


def cnot(axis: Axes, control: tuple[float, float], target: tuple[float, float]) -> None:
    """Draw a CNOT as a segment from its control dot to its target circle."""
    axis.plot(*zip(control, target), color=PURPLE, linewidth=2, zorder=2)
    axis.add_patch(Circle(control, 0.08, color=PURPLE, zorder=3))
    x, y = target
    axis.add_patch(
        Circle(target, 0.17, facecolor="white", edgecolor=PURPLE, linewidth=2, zorder=3)
    )
    axis.plot([x - 0.17, x + 0.17], [y, y], color=PURPLE, linewidth=1.5, zorder=4)
    axis.plot([x, x], [y - 0.17, y + 0.17], color=PURPLE, linewidth=1.5, zorder=4)


def draw_ladder(output: Path, width: int = 4, layers: int = 3) -> None:
    """Draw CNOT-ladder layers, skewed so each patch is a control before it is a target."""
    skew = 0.3
    figure, axis = plt.subplots(figsize=(9, 3.8))
    columns = [2 + 2.2 * layer for layer in range(layers)]
    right = columns[-1] + 1.4
    for layer, column in enumerate(columns):
        axis.axvspan(column - 0.9, column + 0.9, color="#f5f3f9", zorder=0)
        axis.text(
            column, width - 0.35, f"Layer {layer + 1}",
            ha="center", fontsize=12, weight="bold", color=INK,
        )
        for control in range(width - 1):
            cnot(axis, (column - skew, width - 1 - control), (column + skew, width - 2 - control))
    for patch in range(width):
        y = width - 1 - patch
        axis.plot([0.6, right], [y, y], color=INK, linewidth=1.3, zorder=1)
        axis.text(0.4, y, f"Patch {patch}", ha="right", va="center", fontsize=12, color=INK)
    axis.annotate(
        "time",
        xy=(right, -0.65),
        xytext=(right - 1.2, -0.65),
        arrowprops={"arrowstyle": "->", "color": INK},
        va="center",
        color=INK,
        fontsize=11,
    )
    axis.set(xlim=(-0.8, right + 0.2), ylim=(-0.9, width))
    axis.set_aspect("equal")
    axis.axis("off")
    figure.savefig(output, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def span(
    axis: Axes,
    start: float,
    end: float,
    bottom: float,
    top: float,
    label: str = "",
    *,
    color: str = BLUE,
) -> None:
    """Draw a box covering rounds ``start`` to ``end``, labelled inside."""
    axis.add_patch(
        FancyBboxPatch(
            (start + 0.08, bottom),
            end - start - 0.16,
            top - bottom,
            boxstyle="round,pad=0,rounding_size=0.15",
            facecolor=color,
            edgecolor=INK,
            linewidth=1.2,
            zorder=3,
        )
    )
    if label:
        axis.text(
            (start + end) / 2, (bottom + top) / 2, label,
            ha="center", va="center", fontsize=11, color=INK, zorder=4,
        )


def draw_surgery(output: Path, distance: int = 7) -> None:
    """Draw one ladder CNOT with box widths to scale in syndrome rounds."""
    d = distance
    control, ancilla, target = 4, 2, 0
    neighbor = "#f0f0f0"
    figure, axis = plt.subplots(figsize=(11, 5))
    for start, end, label in ((0, d, "ZZ merges"), (d, 2 * d, "XX merges")):
        shade = "#eef2f7" if start else "#f6f8fb"
        axis.fill_between([start, end], -0.6, 5.5, color=shade, linewidth=0, zorder=0)
        axis.text((start + end) / 2, 5.05, label, ha="center", fontsize=12, weight="bold", color=INK)
    for y, label in ((control, "Control (0)"), (ancilla, "Ancilla (2)"), (target, "Target (1)")):
        start, end = (0, 2 * d) if y == ancilla else (-0.6, 2 * d + 0.6)
        axis.plot([start, end], [y, y], color=INK, linewidth=1.3, zorder=1)
        axis.text(-1, y, label, ha="right", va="center", fontsize=12, color=INK)
    span(axis, 0, d, ancilla - 0.4, control + 0.4, "RX1_MZZ\nmerge & split, $d$ rounds", color="#eee5f7")
    span(axis, d, 2 * d, target - 0.4, ancilla + 0.4, "MXX_MZ0\nmerge & split, $d$ rounds", color="#eee5f7")
    span(axis, 0.25, 1.75, ancilla - 0.3, ancilla + 0.3, "$|+\\rangle$", color=ORANGE)
    span(axis, 2 * d - 1.75, 2 * d - 0.25, ancilla - 0.3, ancilla + 0.3, "$M_Z$", color=ORANGE)
    span(axis, 0, d, target - 0.4, target + 0.4, "RX1_MZZ with its next ancilla", color=neighbor)
    span(axis, d, 2 * d, control - 0.4, control + 0.4, "MXX_MZ0 with its previous ancilla", color=neighbor)
    for x, label in ((0, "0"), (d, "$d$"), (2 * d, "$2d$")):
        axis.plot([x, x], [-0.75, -0.6], color=INK, linewidth=1)
        axis.text(x, -0.95, label, ha="center", va="top", fontsize=10, color=INK)
    axis.plot([-0.6, 2 * d + 0.6], [-0.6, -0.6], color=INK, linewidth=1)
    axis.text(
        d, -1.45,
        f"Time in syndrome rounds, to scale for $d = {d}$. Gray: the data patches' merges with their other neighbors.",
        ha="center", va="top", fontsize=11, color=INK,
    )
    axis.set(xlim=(-4.5, 2 * d + 1), ylim=(-2.2, 5.5))
    axis.axis("off")
    figure.savefig(output, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def draw(output: Path) -> tuple[Path, Path]:
    output.mkdir(parents=True, exist_ok=True)
    ladder = output / "ladder-circuit.png"
    surgery = output / "lattice-surgery-cnot.png"
    draw_ladder(ladder)
    draw_surgery(surgery)
    return ladder, surgery


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    for path in draw(parser.parse_args().output):
        print(path)


if __name__ == "__main__":
    main()
