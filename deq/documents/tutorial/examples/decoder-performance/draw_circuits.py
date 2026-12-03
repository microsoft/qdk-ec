"""Draw the tutorial's logical brickwall and lattice-surgery circuit as PNGs."""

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


def gate(
    axis: Axes,
    x: float,
    y: float,
    label: str,
    *,
    height: float = 0.6,
    color: str = BLUE,
) -> None:
    axis.add_patch(
        FancyBboxPatch(
            (x - 0.8, y - height / 2),
            1.6,
            height,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            facecolor=color,
            edgecolor=INK,
            linewidth=1.2,
            zorder=3,
        )
    )
    axis.text(x, y, label, ha="center", va="center", fontsize=11, color=INK, zorder=4)


def draw_brickwall(output: Path) -> None:
    figure, axis = plt.subplots(figsize=(9, 3.8))
    for column, label in ((2, "Layer 1"), (5, "Layer 2")):
        axis.axvspan(column - 1, column + 1, color="#f5f3f9", zorder=0)
        axis.text(
            column, 3.65, label, ha="center", fontsize=12, weight="bold", color=INK
        )
    for patch in range(4):
        y = 3 - patch
        axis.plot([0.3, 6.7], [y, y], color=INK, linewidth=1.3, zorder=1)
        axis.text(
            0.1, y, f"Patch {patch}", ha="right", va="center", fontsize=12, color=INK
        )
    for x, control, target in ((2, 3, 2), (2, 1, 0), (5, 2, 1)):
        axis.plot([x, x], [target, control], color=PURPLE, linewidth=2, zorder=2)
        axis.add_patch(Circle((x, control), 0.08, color=PURPLE, zorder=3))
        axis.add_patch(
            Circle(
                (x, target),
                0.17,
                facecolor="white",
                edgecolor=PURPLE,
                linewidth=2,
                zorder=3,
            )
        )
        axis.plot(
            [x - 0.17, x + 0.17],
            [target, target],
            color=PURPLE,
            linewidth=1.5,
            zorder=4,
        )
        axis.plot(
            [x, x],
            [target - 0.17, target + 0.17],
            color=PURPLE,
            linewidth=1.5,
            zorder=4,
        )
    for y in (0, 3):
        gate(axis, 5, y, "3 SE blocks\nof $d$ rounds", height=0.75)
    axis.annotate(
        "time",
        xy=(6.6, -0.65),
        xytext=(5.4, -0.65),
        arrowprops={"arrowstyle": "->", "color": INK},
        va="center",
        color=INK,
        fontsize=11,
    )
    axis.set(xlim=(-1.1, 7), ylim=(-0.9, 4))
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
    """Draw the CNOT with box widths to scale in syndrome rounds."""
    d = distance
    control, ancilla, target = 4, 2, 0
    figure, axis = plt.subplots(figsize=(13, 5))
    for start, end, label in (
        (-5, 0, "Previous block"),
        (0, d, "ZZ surgery"),
        (d, 2 * d, "XX surgery"),
        (2 * d, 3 * d, "Read ancilla"),
    ):
        shade = "#f6f8fb" if start % (2 * d) else "#eef2f7"
        axis.fill_between([start, end], -0.6, 5.5, color=shade, linewidth=0, zorder=0)
        axis.text((start + end) / 2, 5.05, label, ha="center", fontsize=12, weight="bold", color=INK)
    for y, label in ((control, "Control (0)"), (ancilla, "Ancilla (2)"), (target, "Target (1)")):
        start, end = (-1, 2 * d + 1) if y == ancilla else (-5, 3 * d + 0.6)
        axis.plot([start, end], [y, y], color=INK, linewidth=1.3, zorder=1)
        axis.text(-5.4, y, label, ha="right", va="center", fontsize=12, color=INK)
    for y in (control, target):
        span(axis, -5, 0, y - 0.4, y + 0.4, "Prior work", color="#f0f0f0")
    span(axis, 0, d, target - 0.4, target + 0.4, "SE, $d$ rounds")
    span(axis, d, 2 * d, control - 0.4, control + 0.4, "SE, $d$ rounds")
    for y in (control, target):
        span(axis, 2 * d, 3 * d, y - 0.4, y + 0.4, "SE, $d$ rounds")
    span(axis, 0, d, ancilla - 0.4, control + 0.4, "$M_{ZZ}$ merge & split\n$d$ rounds", color="#eee5f7")
    span(axis, d, 2 * d, target - 0.4, ancilla + 0.4, "$M_{XX}$ merge & split\n$d$ rounds", color="#eee5f7")
    span(axis, -1, 0, ancilla - 0.4, ancilla + 0.4)
    axis.annotate(
        "PrepareXNonFT\n1 round", xy=(-0.5, ancilla - 0.4), xytext=(-2.5, ancilla - 1.0),
        ha="center", va="center", fontsize=11, color=INK,
        arrowprops={"arrowstyle": "-", "color": "#627086", "linewidth": 1},
    )
    span(axis, 2 * d, 2 * d + 1, ancilla - 0.4, ancilla + 0.4, color=ORANGE)
    axis.text(2 * d + 1.4, ancilla, "$M_Z$, 1 layer\n(1 round)", ha="left", va="center", fontsize=11, color=INK)
    ticks = [(-1, "-1"), (0, "0"), (d, "$d$"), (2 * d, "$2d$"), (3 * d, "$3d$")]
    for x, label in ticks:
        axis.plot([x, x], [-0.75, -0.6], color=INK, linewidth=1)
        axis.text(x, -0.95, label, ha="center", va="top", fontsize=10, color=INK)
    axis.plot([-5, 3 * d + 0.6], [-0.6, -0.6], color=INK, linewidth=1)
    axis.text(
        (3 * d - 5) / 2, -1.45,
        f"Time in syndrome rounds, to scale for $d = {d}$; ancilla preparation overlaps the final prior round.",
        ha="center", va="top", fontsize=11, color=INK,
    )
    axis.set(xlim=(-9.5, 3 * d + 1), ylim=(-2.2, 5.5))
    axis.axis("off")
    figure.savefig(output, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def draw(output: Path) -> tuple[Path, Path]:
    output.mkdir(parents=True, exist_ok=True)
    brickwall = output / "brickwall-circuit.png"
    surgery = output / "lattice-surgery-cnot.png"
    draw_brickwall(brickwall)
    draw_surgery(surgery)
    return brickwall, surgery


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    for path in draw(parser.parse_args().output):
        print(path)


if __name__ == "__main__":
    main()
