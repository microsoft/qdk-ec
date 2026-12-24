"""Readout latency and memory over time while decoding a random lattice-surgery circuit in real time.

The timeline of ``../run-block-latency-timeline/run.py`` on a random circuit
instead of the CNOT ladder (see ``lattice_surgery.random_program``):

- W=256 logical qubits and no ancillas, all prepared in Z at the start and
  measured in Z at the end;
- one-block layers (0.7 ms, seven 100 us rounds). Scanning the wires from left
  to right, each wire starts an MZZ or MXX merge (of random basis) with its
  right neighbour with probability 0.8; an unpaired wire is measured in a
  random basis for one round and prepared again in that basis for the rest of
  the block with probability 0.1, and otherwise idles for a block. That is
  about 114 merges and 148 gadgets per layer, like the W=128 ladder's 127
  CNOTs per layer;
- 1,000,007 layers, one 700 s shot, at p=1e-5 with the timeline's GigaQuop
  settings: d=7, pairwise 3aux extraction, measurement flips as the only
  noise, no classical feedforward, and fixed-gauge samples streamed through a
  FIFO.

The layers repeat with a period of 1,000 layers, each drawn from its own random
stream fixed by the seed (42): ``../generate_large_jit.py`` compiles one period
(1,007 layers) and extends it, as no compiler holds a program of 150 million
gadgets. A period holds about 256,000 wire slots, so every neighbourhood of
gadget types that the circuit can produce appears in it many times. A layer's
gadgets are emitted alternately from left to right, so that no decoding window
waits for a chain of windows along the wires.

Every random logical outcome is 0 in the fixed-gauge samples, so the final
readouts asserted to be 0 are those of a physical branch, and the decoder's
logical errors are counted as in the timeline.

The server, sampler, placement, memory guard, and host preparation are the
timeline's; see its docstring. The case's raw data stays in ``w256-p1e-05/``
(git-ignored) and its figure is ``w256-p1e-05.png``. Rerunning skips a finished
case.

Usage, from the repository root::

    python deq/documents/tutorial/examples/decoder-performance/run-random-block-latency-timeline/run.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))
sys.path.insert(0, str(PARENT.parent / "jit-basics"))

from generate_large_jit import template_layers
from lattice_surgery import RandomLayers


def load(name: str, path: Path):
    specification = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    specification.loader.exec_module(module)
    return module


timeline = load("block_latency_timeline_run", PARENT / "run-block-latency-timeline" / "run.py")
plot = timeline.plot

WIDTH = 256
PROBABILITY = 1e-5
SEED = 42
RANDOM_LAYERS = RandomLayers(period=1000, pair_probability=0.8, reset_probability=0.1)
BINS = 100
# One period needs 100 decoder templates, within the coordinator's default
# limit. Building their decoders can leave the shot behind at first, so the
# coordinator holds up to 2^22 live gadgets and the replay keeps the completion
# times of the whole shot (2 GiB) instead of the timeline's 2^20 gadgets.
SLOTS = 1 << 22
SCHEDULE_WINDOW = 1 << 28
# The compressed JIT and static libraries take about 13 kB per layer at W=256; keep a margin.
BYTES_PER_LAYER = 50_000


def generate(case: Path, layers: int, random_layers: RandomLayers) -> dict:
    program = case / "program"
    summary_file = program / "program.json"
    if summary_file.exists() and all((program / name).exists() for name in timeline.PROGRAM_FILES):
        summary = json.loads(summary_file.read_text())
        if summary["layers"] == layers and summary.get("random_layers") == vars(random_layers):
            return summary
    timeline.remove_large_files(program)
    program.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(program).free
    if free < BYTES_PER_LAYER * layers:
        raise RuntimeError(f"{free / 1e9:.0f} GB free; the program needs about {BYTES_PER_LAYER * layers / 1e9:.0f} GB")
    timeline.log(f"Generating W={WIDTH} p={PROBABILITY:g}: {layers} random layers; {free / 1e9:.0f} GB free")
    with (case / "generate.log").open("w") as output:
        subprocess.run(
            [
                sys.executable, str(PARENT / "generate_large_jit.py"),
                "--directory", str(program),
                "--width", str(WIDTH),
                "--layers", str(layers),
                "--block-seconds", str(timeline.BLOCK_SECONDS),
                "--use-3aux", "--noise", "measurement", "--no-feedforward",
                "--probability", str(PROBABILITY),
                "--seed", str(SEED),
                "--circuit", "random",
                "--period-layers", str(random_layers.period),
                "--pair-probability", str(random_layers.pair_probability),
                "--reset-probability", str(random_layers.reset_probability),
                "--static",
            ],
            check=True,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    summary = json.loads(summary_file.read_text())
    timeline.log(
        f"Generated {summary['merges']} merges in {summary['gadgets']} gadgets: JIT {summary['bytes'] / 1e9:.1f} GB, "
        f"static {summary['static'] / 1e9:.1f} GB; {shutil.disk_usage(program).free / 1e9:.0f} GB free"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keep-files", action="store_true", help="keep the generated programs after decoding")
    parser.add_argument("--period-layers", type=int, default=RANDOM_LAYERS.period, help="layers per random period")
    parser.add_argument("--copies", type=int, default=1000, help="periods per shot, so the depth is set by both")
    parser.add_argument("--directory", type=Path, default=HERE, help="where the case and its figure are written")
    parser.add_argument("--plot-only", action="store_true", help="redraw the figure from the saved case")
    arguments = parser.parse_args()
    case = arguments.directory.resolve() / plot.case_name(WIDTH, PROBABILITY)
    if arguments.plot_only:
        timeline.log(f"figure {plot.draw(case, case.parent / f'{case.name}.png')}")
        return
    if not timeline.JEMALLOC.exists():
        parser.error(f"{timeline.JEMALLOC} is missing; install it with: apt install libjemalloc2")
    random_layers = RandomLayers(arguments.period_layers, RANDOM_LAYERS.pair_probability, RANDOM_LAYERS.reset_probability)
    layers = template_layers(random_layers.period) + (arguments.copies - 1) * random_layers.period
    if (case / "summary.json").exists() or (case / "stopped.json").exists():
        timeline.log(f"{case.name} is finished; skipping")
        return
    case.mkdir(parents=True, exist_ok=True)
    for name in ("latency-series.jsonl", "rss.jsonl"):
        (case / name).unlink(missing_ok=True)
    timeline.check_isolation()
    program = generate(case, layers, random_layers)
    try:
        timeline.measure(case, program, BINS, SCHEDULE_WINDOW, {"slots": SLOTS})
    finally:
        if not arguments.keep_files:
            timeline.remove_large_files(case / "program")
            timeline.log(f"Removed the large program files of {case.name}")
    figure = plot.draw(case, case.parent / f"{case.name}.png")
    timeline.log(f"{case.name} finished; figure {figure}")


if __name__ == "__main__":
    main()
