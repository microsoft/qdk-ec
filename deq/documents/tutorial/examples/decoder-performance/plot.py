"""Plot the compact decoder-performance summary without importing or running DEQ."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np

HERE = Path(__file__).resolve().parent
# Color identifies the execution configuration; the marker identifies the decoder.
BASIC, PERSISTENT, BLOCK = "#2468b4", "#e67e00", "#c8323c"
COLORS = {
    "mwpf": BASIC,
    "mwpm": BASIC,
    "persistent": PERSISTENT,
    "persistent_mwpf": PERSISTENT,
    "block": BLOCK,
    "block_mwpf": BLOCK,
    "pymatching": BASIC,
    "persistent_pymatching": PERSISTENT,
    "block_pymatching": BLOCK,
}
MARKERS = {
    "mwpf": "^",
    "mwpm": "o",
    "persistent": "o",
    "persistent_mwpf": "^",
    "block": "o",
    "block_mwpf": "^",
    "pymatching": "s",
    "persistent_pymatching": "s",
    "block_pymatching": "s",
}
# Results without a recorded series selection predate the block configurations.
LEGACY_SERIES = ("mwpf", "mwpm", "persistent", "persistent_mwpf")
# Matplotlib fills legend columns top to bottom: one column per configuration.
LEGEND_ORDER = (
    "mwpf",
    "mwpm",
    "pymatching",
    "persistent_mwpf",
    "persistent",
    "persistent_pymatching",
    "block_mwpf",
    "block",
    "block_pymatching",
)
WORKLOAD_SETTINGS = ("distance", "probability", "layers", "feedforward", "interval_ms", "seed")


def load_data(path: Path) -> dict:
    document = json.loads(path.read_text())
    if document.get("schema_version") != 3 or "quantile_count" not in document:
        raise ValueError(
            f"{path} is not a native-timing version-3 figure summary; create one with summarize.py"
        )
    keys = [series["key"] for series in document["series"]]
    requested = document["settings"].get("series", LEGACY_SERIES)
    if (
        not keys
        or len(keys) != len(set(keys))
        or len(requested) != len(set(requested))
        or set(keys) != set(requested)
        or not set(keys) <= set(COLORS)
    ):
        raise ValueError("unknown or repeated decoder configurations")
    incomplete = document["incomplete_series"]
    if not set(incomplete) <= set(keys) or (
        document["status"] == "complete" and incomplete
    ):
        raise ValueError("invalid incomplete-curve labels")
    if document["status"] not in ("complete", "stopped"):
        raise ValueError(
            "only completed or explicitly stopped evaluations can be plotted"
        )
    for key, stop in document["stopped"].items():
        if key not in keys or stop["reason"] not in ("threshold", "width_limit"):
            raise ValueError("invalid curve stopping reason")
        if (
            stop["reason"] == "width_limit"
            and stop["width"] != document["settings"]["max_width"]
        ):
            raise ValueError("width-limited curve does not reach the configured limit")
    for point in document["points"]:
        if point["series"] not in keys:
            raise ValueError("unknown series in figure data")
        for group in point["populations"].values():
            values = group["quantiles_ms"]
            if len(values) != min(group["samples"], document["quantile_count"]):
                raise ValueError("quantile count disagrees with the sample count")
            if any(not math.isfinite(value) or value <= 0 for value in values):
                raise ValueError("logarithmic plots require finite positive latencies")
    return document


def merge_data(paths: list[Path]) -> tuple[dict, list[str]]:
    """Combine summaries of disjoint series measured on the same workload."""
    documents = [load_data(path) for path in paths]
    workload = {key: documents[0]["settings"].get(key) for key in WORKLOAD_SETTINGS}
    series, points, stopped, incomplete, notes = [], [], {}, [], []
    for document in documents:
        settings = document["settings"]
        if {key: settings.get(key) for key in WORKLOAD_SETTINGS} != workload:
            raise ValueError("combined figure data must share one workload")
        if {item["key"] for item in series} & {item["key"] for item in document["series"]}:
            raise ValueError("combined figure data must not repeat a configuration")
        series.extend(document["series"])
        points.extend(document["points"])
        stopped.update(document["stopped"])
        incomplete.extend(document["incomplete_series"])
        if "warmup_shots" in settings:
            notes.append(
                f"Warm-only: {settings['warmup_shots']} warm-up shots excluded; "
                f"{settings['measured_shots']} measured shots per point."
            )
    if incomplete:
        notes.append(
            "Incomplete curves end at measured points; no latency is assigned to timed-out tasks."
        )
    series.sort(key=lambda item: LEGEND_ORDER.index(item["key"]))
    merged = {
        "series": series,
        "points": points,
        "stopped": stopped,
        "incomplete_series": incomplete,
    }
    return merged, list(dict.fromkeys(notes))


def plot(data: Path | list[Path], output: Path) -> None:
    document, notes = merge_data(data if isinstance(data, list) else [data])
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    spacing = min(0.16, 0.8 / len(document["series"]))
    widths = sorted({point["width"] for point in document["points"]})
    extremes = []
    for axis, region, label in zip(
        axes,
        ("intermediate", "final"),
        ("Intermediate readout latency (ms)", "Final readout latency (ms)"),
    ):
        for series_index, series in enumerate(document["series"]):
            color = COLORS[series["key"]]
            positions, medians = [], []
            points = sorted(
                (
                    point
                    for point in document["points"]
                    if point["series"] == series["key"]
                ),
                key=lambda point: point["width"],
            )
            for point in points:
                group = point["populations"][region]
                if not group["samples"]:
                    continue
                values = np.asarray(group["quantiles_ms"])
                extremes.extend((values[0], values[-1]))
                position = (
                    math.log2(point["width"])
                    + (series_index - (len(document["series"]) - 1) / 2) * spacing
                )
                logarithms = np.log10(values)
                if len(set(logarithms)) > 1:
                    violin = axis.violinplot(
                        [logarithms],
                        positions=[position],
                        widths=0.875 * spacing,
                        showextrema=False,
                        points=100,
                    )
                    for body in violin["bodies"]:
                        for path in body.get_paths():
                            path.vertices[:, 0] = np.exp2(path.vertices[:, 0])
                            path.vertices[:, 1] = np.power(10, path.vertices[:, 1])
                        body.set_facecolor(color)
                        body.set_edgecolor(color)
                        body.set_alpha(0.22)
                positions.append(2**position)
                medians.append(group["median_ms"])
            axis.plot(
                positions,
                medians,
                MARKERS[series["key"]] + "-",
                color=color,
                markersize=3,
                markerfacecolor="white",
                linewidth=1,
            )
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        axis.xaxis.set_minor_locator(NullLocator())
        axis.set_xticks(widths, widths)
        axis.set_xlim(min(widths) * 2**-0.45, max(widths) * 2**0.45)
        axis.set_xlabel("Circuit width W")
        axis.set_ylabel(label)
        axis.grid(axis="y", which="major", alpha=0.18)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(
        10 ** math.floor(math.log10(min(extremes))),
        10 ** math.ceil(math.log10(max(extremes))),
    )
    figure.legend(
        handles=[
            Line2D(
                [],
                [],
                color=COLORS[series["key"]],
                marker=MARKERS[series["key"]],
                markerfacecolor="white",
                markersize=4,
                label=series["label"]
                + (
                    " (incomplete)"
                    if series["key"] in document["incomplete_series"]
                    else ""
                ),
            )
            for series in document["series"]
        ],
        loc="upper center",
        ncol=len({COLORS[series["key"]] for series in document["series"]}),
        frameon=False,
        fontsize=9,
    )
    bottom = 0.04 * len(notes)
    if notes:
        figure.text(
            0.5,
            0.01,
            "\n".join(notes),
            ha="center",
            fontsize=9,
        )
    figure.tight_layout(rect=(0, bottom, 1, 0.87))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".png"), dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        nargs="+",
        default=[HERE / "performance-data.json", HERE / "performance-block-data.json"],
        help="Figure summaries of disjoint configurations on the same workload",
    )
    parser.add_argument("--output", type=Path, default=HERE / "performance.png")
    arguments = parser.parse_args()
    plot(arguments.data, arguments.output)


if __name__ == "__main__":
    main()
