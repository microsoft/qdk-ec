"""Draw the 100 us block-coordinator sweep in the style of ``../run-block-coordinator``."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
_specification = importlib.util.spec_from_file_location("decoder_performance_plot", HERE.parent / "plot.py")
style = importlib.util.module_from_spec(_specification)
sys.modules[_specification.name] = style
_specification.loader.exec_module(style)

np, plt = style.np, style.plt
COLORS = {5e-4: "#c8323c", 1e-4: "#e67e00", 1e-5: "#2468b4"}
STOP_MEAN_MS = 1_000


def quantiles_ms(buckets: list[list[int]], count: int) -> list[float]:
    """``count`` evenly spaced quantiles of a log-histogram whose buckets hold
    ``[low_ns, high_ns, samples]``, interpolated geometrically within a bucket."""
    total = sum(samples for _, _, samples in buckets)
    targets = (np.arange(count) + 0.5) / count * total
    edges = np.cumsum([samples for _, _, samples in buckets])
    values = []
    for target in targets:
        index = int(np.searchsorted(edges, target, side="right"))
        index = min(index, len(buckets) - 1)
        low, high, samples = buckets[index]
        before = edges[index] - samples
        fraction = (target - before) / samples
        low, high = max(low, 1), max(high + 1, low + 1)
        values.append(low * (high / low) ** fraction / 1e6)
    return values


def first_overload(document: dict, series: str) -> str:
    for point in sorted((p for p in document["points"] if p["series"] == series), key=lambda p: p["width"]):
        if "stopped" in point:
            return f"stopped at W={point['width']}"
        if any(g["mean_ms"] is not None and g["mean_ms"] > STOP_MEAN_MS for g in point["populations"].values()):
            return f"over 1 s at W={point['width']}"
    return ""


def draw(documents: dict[float, dict], output: Path) -> Path:
    curves = [(probability, series) for probability, document in documents.items() for series in document["series"]]
    spacing = min(0.16, 0.8 / len(curves))
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    widths, extremes, handles = set(), [], []
    for index, (probability, series) in enumerate(curves):
        document = documents[probability]
        points = sorted(
            (p for p in document["points"] if p["series"] == series["key"] and "populations" in p),
            key=lambda p: p["width"],
        )
        offset = (index - (len(curves) - 1) / 2) * spacing
        color = COLORS.get(probability, "black")
        marker = style.MARKERS[series["key"]]
        line = "-" if series["key"] == "block" else "--"
        for axis, region in zip(axes, ("intermediate", "final")):
            positions, means = [], []
            for point in points:
                group = point["populations"][region]
                if not group["samples"]:
                    continue
                widths.add(point["width"])
                values = np.asarray(group["quantiles_ms"])
                extremes.extend((values[0], values[-1]))
                position = math.log2(point["width"]) + offset
                logarithms = np.log10(values)
                if len(set(logarithms)) > 1:
                    violin = axis.violinplot(
                        [logarithms], positions=[position], widths=0.875 * spacing, showextrema=False, points=100
                    )
                    for body in violin["bodies"]:
                        for path in body.get_paths():
                            path.vertices[:, 0] = np.exp2(path.vertices[:, 0])
                            path.vertices[:, 1] = np.power(10, path.vertices[:, 1])
                        body.set_facecolor(color)
                        body.set_edgecolor(color)
                        body.set_alpha(0.18)
                positions.append(2**position)
                means.append(group["mean_ms"])
            axis.plot(positions, means, marker + line, color=color, markersize=3, markerfacecolor="white", linewidth=1)
        overload = first_overload(document, series["key"])
        handles.append(
            style.Line2D(
                [], [], color=color, marker=marker, linestyle=line, markerfacecolor="white", markersize=4,
                label=f"{series['label']}, p={probability:.0e}" + (f" ({overload})" if overload else ""),
            )
        )
    block_ms = 1000 * next(iter(documents.values()))["block_seconds"]
    ordered = sorted(widths)
    for axis, label in zip(axes, ("Intermediate readout latency (ms)", "Final readout latency (ms)")):
        axis.axhline(block_ms, color="0.4", linewidth=0.8, linestyle=":")
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        axis.xaxis.set_minor_locator(style.NullLocator())
        axis.set_xticks(ordered, ordered)
        axis.set_xlim(min(ordered) * 2**-0.45, max(ordered) * 2**0.45)
        axis.set_xlabel("Circuit width W")
        axis.set_ylabel(label)
        axis.grid(axis="y", which="major", alpha=0.18)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].text(min(ordered) * 2**-0.4, block_ms * 1.15, f"one block ({block_ms:g} ms)", fontsize=8, color="0.3")
    axes[0].set_ylim(10 ** math.floor(math.log10(min(extremes))), 10 ** math.ceil(math.log10(max(extremes))))
    figure.legend(handles=handles, loc="upper center", ncol=len(documents), frameon=False, fontsize=8)
    seconds = next(iter(documents.values()))["program_seconds"]
    figure.text(
        0.5, 0.01,
        "Lines join mean latencies; violins show each distribution. Block coordinator, 100 us rounds "
        f"(0.7 ms blocks), {seconds:.1f} s shots, on a tuned 48-CPU Xeon 6973P-C host.",
        ha="center", fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 0.87))
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return output
