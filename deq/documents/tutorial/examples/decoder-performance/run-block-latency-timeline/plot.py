"""Plot how readout latency and server memory evolve over a GigaQuop shot.

Each case directory written by ``run.py`` holds ``latency-series.jsonl``: one
log-histogram JSON line per 1/100 of the program's readouts, and ``rss.jsonl``:
the server's resident and peak memory every few seconds. This draws the mean,
p99 and p99.99 latency of every line, and the memory, against program time.
A shot that was stopped, by the memory guard or by the server, ends where it
stopped.

Usage::

    python plot.py                 # every finished or running case beside this script
    python plot.py w32-p1e-05      # selected cases
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
STATISTICS = (("mean_us", "Mean", "#2468b4"), ("p99_us", "p99", "#e67e00"), ("p9999_us", "p99.99", "#c8323c"))


DECODER_LABELS = {"mwpm": "MWPM", "pymatching": "PyMatching"}


def decoder_label(case: Path) -> str:
    """The decoder recorded in the case's server command."""
    commands = case / "commands.json"
    if not commands.exists():
        return "MWPM"
    server = json.loads(commands.read_text())["server"]
    decoder = server[server.index("--decoder") + 1]
    return DECODER_LABELS.get(decoder, decoder)


def case_name(width: int, probability: float) -> str:
    return f"w{width}-p{probability:.0e}"


def read_lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def optional(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def draw(case: Path, output: Path) -> Path:
    program = json.loads((case / "program" / "program.json").read_text())
    lines = read_lines(case / "latency-series.jsonl")
    if not lines:
        raise ValueError(f"{case} has no latency bins yet")
    memory = read_lines(case / "rss.jsonl")
    summary = optional(case / "summary.json")
    stopped = optional(case / "stopped.json")
    program_hours = program["layers"] * program.get("blocks_per_layer", 2) * program["block_ns"] / 3.6e12
    # Shots shorter than an hour are drawn in minutes.
    unit, per_hour = ("minutes", 60) if program_hours < 1 else ("hours", 1)
    operations, operation = (program["cnots"], "CNOTs") if "cnots" in program else (program["merges"], "merges")
    figure, (latency, resident) = plt.subplots(
        2, 1, figsize=(9, 6.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]}
    )
    hours = [line["elapsed_s"] / 3600 * per_hour for line in lines]
    for key, label, color in STATISTICS:
        latency.plot(hours, [line[key] for line in lines], "o-", color=color, markersize=2.5, linewidth=1, label=label)
    latency.set_yscale("log")
    latency.set_ylabel("Readout latency from\nlatest input (µs)")
    latency.grid(axis="y", which="major", alpha=0.25)
    latency.legend(frameon=False, fontsize=9, loc="upper left", ncol=3)
    low = min(line["mean_us"] for line in lines)
    high = max(line["p9999_us"] for line in lines)
    latency.set_ylim(10 ** math.floor(math.log10(low)), 10 ** math.ceil(math.log10(high)))
    if memory:
        seconds = [sample["seconds"] / 3600 * per_hour for sample in memory]
        resident.plot(seconds, [sample["rss_bytes"] / 2**30 for sample in memory], color="#7f7f7f", linewidth=1, label="Resident")
        resident.plot(seconds, [sample["peak_rss_bytes"] / 2**30 for sample in memory], color="#2a9d55", linewidth=1.4, label="Peak")
        resident.set_ylim(0, max(sample["peak_rss_bytes"] for sample in memory) / 2**30 * 1.15)
        resident.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    resident.set_ylabel("Server memory (GiB)")
    resident.set_xlabel(f"Program time ({unit})")
    resident.grid(axis="y", alpha=0.25)
    recorded = max([hours[-1], *(sample["seconds"] / 3600 * per_hour for sample in memory)])
    end = recorded * 1.03 if stopped is not None else max(program_hours * per_hour, recorded) * 1.01
    for axis in (latency, resident):
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_xlim(0, end)
        if stopped is not None:
            axis.axvline(stopped["seconds"] / 3600 * per_hour, color="black", linestyle="--", linewidth=0.8)
    executed = latency.secondary_xaxis(
        "top",
        functions=(
            lambda time: time / (program_hours * per_hour) * operations / 1e6,
            lambda count: count * 1e6 / operations * program_hours * per_hour,
        ),
    )
    executed.set_xlabel(f"Logical {operation} executed (millions)")
    circuit = " random circuit," if program.get("circuit") == "random" else ""
    title = (
        f"Block {decoder_label(case)},{circuit} W={program['width']}, p={program['probability']:.0e} "
        f"(d={program['distance']}, {operations / 1e6:,.4g} M {operation} in {program['layers']:,} layers, "
        f"{program['block_ns'] / 1e6:g} ms blocks)"
    )
    if summary is not None:
        total = summary["from_latest_input"]
        title += (
            f"\nWhole shot: mean {total['mean_us']:.0f} µs, p99 {total['p99_us']:.0f} µs, "
            f"p99.99 {total['p9999_us']:.0f} µs; {summary['logical_error_shots']} logical error shots"
        )
    elif stopped is not None:
        title += (
            f"\nStopped after {stopped['seconds'] / 3600:.2f} h "
            f"({stopped['seconds'] / (program_hours * 3600):.0%} of the program): {stopped['reason']}"
        )
    else:
        title += f"\nIn progress: {len(lines)} bins"
    latency.set_title(title, fontsize=10)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", nargs="*", help="case directory names (default: all with latency bins)")
    parser.add_argument("--directory", type=Path, default=HERE)
    arguments = parser.parse_args()
    names = arguments.cases or sorted(
        path.parent.name for path in arguments.directory.glob("w*-p*/latency-series.jsonl") if path.stat().st_size
    )
    for name in names:
        print(draw(arguments.directory / name, arguments.directory / f"{name}.png"))


if __name__ == "__main__":
    main()
