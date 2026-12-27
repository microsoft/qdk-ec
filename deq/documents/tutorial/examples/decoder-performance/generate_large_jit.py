"""Extend a compiled CNOT-ladder or random ``.deq.jit`` to many layers without recompiling.

Compiling a PROGRAM in Python costs memory and time per gadget, which rules out
programs with hundreds of millions of gadgets. Every ladder layer is the same,
and the timed compiler orders gadgets by completion time, so its compiled
program repeats with a period of one layer (``2 * block_ns``). The random
circuit (``--circuit random``, see ``lattice_surgery.random_program``) repeats
with a period of ``--period-layers`` one-block layers instead.
This tool compiles a small template, splits its program by completion time
into a prefix, one period, and a suffix, and writes the prefix, ``copies``
shifted periods, and the shifted suffix. Gadget IDs, connectors, remote
conditional-correction sources, timing, and assertion readouts are remapped,
and the asserted final bits are recomputed for the new depth. The result is
the program that compiling ``template_layers(period) + (copies - 1) * period``
layers would produce; the tests check this equality on small widths.

The output is streamed: copies are encoded in worker processes and appended
in order, so memory does not grow with the program length. By default each
piece is a gzip member, compressed by the worker that encoded it; concatenated
members form one gzip stream that ``deq sample --simulator jit``, ``deq simulate timing``
and the JIT runtime read transparently. Timing metadata dominates the
uncompressed size (about 1 kB per CNOT), and compression removes its
repetition (about 70 B per CNOT).
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import multiprocessing
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "jit-basics"))

import deq.proto.deq_bin_pb2 as bin_pb
import deq.proto.deq_jit_pb2 as jit_pb
from deq.transpiler.program_timing import gadget_timing
from deq.transpiler.jit_library_builder import WINDOWS_MAX_PROCESS_WORKERS
from lattice_surgery import NOISE_MODELS, RandomLayers, compile_case

TEMPLATE_LAYERS = 8
PERIOD_LAYERS = 1
CUT_LAYERS = 3
SUFFIX_LAYERS = TEMPLATE_LAYERS - CUT_LAYERS - PERIOD_LAYERS
MERGES = ("MZZ", "MXX", "RX1_MZZ", "MXX_MZ0")
PROGRAM_FIELD_KEY = b"\x2a"
STATIC_PROGRAM_FIELD_KEY = b"\x32"
EXTERNAL_CHECK_MODEL = 2**64 - 3


def _varint(value: int) -> bytes:
    encoded = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            encoded.append(byte | 0x80)
        else:
            encoded.append(byte)
            return bytes(encoded)


def _entry(instruction: jit_pb.JitInstruction) -> bytes:
    payload = instruction.SerializeToString()
    return PROGRAM_FIELD_KEY + _varint(len(payload)) + payload


def _static_entry(instruction: bin_pb.Instruction) -> bytes:
    payload = instruction.SerializeToString()
    return STATIC_PROGRAM_FIELD_KEY + _varint(len(payload)) + payload


def template_layers(period_layers: int = PERIOD_LAYERS) -> int:
    """Layers of the template of a program repeating every ``period_layers`` layers."""
    return CUT_LAYERS + period_layers + SUFFIX_LAYERS


def final_bits(width: int, layers: int, basis: str, seed: int) -> list[int]:
    """Asserted final bits, following ``lattice_surgery.ladder_program``."""
    rng = random.Random(seed)
    bits = [rng.randrange(2) for _ in range(width)]
    for _ in range(layers):
        for control in reversed(range(width - 1)):
            if basis == "Z":
                bits[control + 1] ^= bits[control]
            else:
                bits[control] ^= bits[control + 1]
    return bits


@dataclass
class Template:
    """A compiled program split into prefix ``[0, prefix)``, period ``[prefix, suffix)``, and suffix."""

    library: jit_pb.JitLibrary
    configuration: dict
    prefix: int
    suffix: int
    shift_ns: int
    sigma: dict[int, int]
    tau: dict[int, int]
    period_readouts: int
    readout_start: list[int]
    final_wire: dict[int, int]
    period_layers: int

    @property
    def period(self) -> int:
        return self.suffix - self.prefix

    def position(self, template_position: int, shift: int, copies: int) -> int:
        """Output position of template gadget ``template_position`` moved forward by ``shift`` periods."""
        if template_position < self.prefix:
            if shift == 0:
                return template_position
            image = self.sigma.get(template_position)
            if image is None:
                raise ValueError(f"prefix gadget {template_position} has no periodic image")
            return self.prefix + (shift - 1) * self.period + image - self.prefix
        if template_position < self.suffix:
            if shift >= copies:
                raise ValueError("a reference crosses more than one period")
            return self.prefix + shift * self.period + template_position - self.prefix
        return self.prefix + copies * self.period + template_position - self.suffix

    def forward_position(self, template_position: int, shift: int, copies: int) -> int:
        """Output position of a later gadget referenced from copy ``shift`` of the period.

        A suffix gadget is the next copy's image of a period gadget unless
        ``shift`` is the last copy, whose successors are the real suffix.
        """
        if template_position < self.suffix or shift >= copies - 1:
            return self.position(template_position, shift, copies)
        image = self.tau.get(template_position)
        if image is None:
            raise ValueError(f"suffix gadget {template_position} has no periodic image")
        return self.position(image, shift + 1, copies)


def load_template(directory: Path) -> Template:
    library = jit_pb.JitLibrary.FromString((directory / "circuit.deq.jit").read_bytes())
    configuration = json.loads((directory / "configuration.json").read_text())
    period_layers = configuration.get("random_layers", {}).get("period", PERIOD_LAYERS)
    if configuration["layers"] != template_layers(period_layers):
        raise ValueError(f"template must have {template_layers(period_layers)} layers")
    block_ns = configuration["block_ns"]
    blocks_per_layer = configuration["blocks_per_layer"]
    shift_ns = blocks_per_layer * period_layers * block_ns
    cut_ns = (blocks_per_layer * CUT_LAYERS + 1) * block_ns
    timings = [gadget_timing(instruction.gadget) for instruction in library.program]
    if any(timing is None for timing in timings):
        raise ValueError("template gadgets need timing metadata")
    for position, instruction in enumerate(library.program):
        if instruction.gadget.gid != position + 1:
            raise ValueError("template gadget IDs must follow program order")
    ends = [timing.end for timing in timings]
    prefix = sum(end < cut_ns for end in ends)
    suffix = sum(end < cut_ns + shift_ns for end in ends)
    if (
        any(end >= cut_ns for end in ends[:prefix])
        or any(not cut_ns <= end < cut_ns + shift_ns for end in ends[prefix:suffix])
        or any(end < cut_ns + shift_ns for end in ends[suffix:])
    ):
        raise ValueError("template program is not ordered by completion time around the period")

    ranks: dict[tuple, int] = {}
    keys = []
    for instruction, timing in zip(library.program, timings):
        key = (instruction.gadget.gtype, timing.start, timing.duration)
        rank = ranks.get(key, 0)
        ranks[key] = rank + 1
        keys.append((*key, rank))
    period_positions = {
        keys[position]: position for position in range(prefix, suffix)
    }
    sigma = {}
    for position in range(prefix):
        gtype, start, duration, rank = keys[position]
        image = period_positions.get((gtype, start + shift_ns, duration, rank))
        if image is not None:
            sigma[position] = image
    suffix_ranks: dict[tuple, int] = {}
    tau = {}
    for position in range(suffix, len(keys)):
        gtype, start, duration, _ = keys[position]
        key = (gtype, start - shift_ns, duration)
        rank = suffix_ranks.get(key, 0)
        suffix_ranks[key] = rank + 1
        image = period_positions.get((*key, rank))
        if image is not None:
            tau[position] = image

    readout_counts = {
        gadget_type.base.gtype: len(gadget_type.base.readouts) for gadget_type in library.gadget_types
    }
    readout_start = []
    total = 0
    for instruction in library.program:
        readout_start.append(total)
        total += readout_counts[instruction.gadget.gtype]
    period_readouts = sum(
        readout_counts[library.program[position].gadget.gtype] for position in range(prefix, suffix)
    )
    width = configuration["width"]
    final_wire = {}
    for readouts, _bit, source in configuration["assertions"]:
        match = re.fullmatch(r"ASSERT_EQ rec\[-(\d+)\] [01]", source)
        if match is None or len(readouts) != 1:
            raise ValueError(f"unexpected ladder assertion {source!r}")
        final_wire[readouts[0]] = width - int(match[1])
    return Template(
        library, configuration, prefix, suffix, shift_ns, sigma, tau, period_readouts, readout_start, final_wire,
        period_layers,
    )


_TEMPLATE: Template | None = None
_STATIC: StaticTemplate | None = None
_COMPRESS = True
COMPRESSION_LEVEL = 6


def _initialize(directory: str, compress: bool, static: bool = False) -> None:
    global _TEMPLATE, _STATIC, _COMPRESS
    _TEMPLATE = load_template(Path(directory))
    _STATIC = load_static_template(Path(directory), _TEMPLATE) if static else None
    _COMPRESS = compress


def _pack(data: bytes, compress: bool) -> tuple[bytes, int]:
    """Return the bytes to append, as a gzip member when compressing, and the raw length."""
    return (gzip.compress(data, COMPRESSION_LEVEL, mtime=0) if compress else data), len(data)


def _shifted(
    template: Template, template_position: int, shift: int, copies: int, bits: list[int] | None
) -> jit_pb.JitInstruction:
    instruction = jit_pb.JitInstruction()
    instruction.CopyFrom(template.library.program[template_position])
    _shift_gadget(template, instruction.gadget, template_position, shift, copies, bits)
    return instruction


def _shift_gadget(
    template: Template, gadget, template_position: int, shift: int, copies: int, bits: list[int] | None
) -> None:
    gadget.gid = template.position(template_position, shift, copies) + 1
    for connector in gadget.connectors:
        connector.gid = template.position(connector.gid - 1, shift, copies) + 1
    for reference in gadget.modifier.remote_conditional_correction.remote_readouts:
        reference.gid = template.position(reference.gid - 1, shift, copies) + 1
    timing = gadget.metadata["timing"]
    timing["start_ns"] = str(int(timing["start_ns"]) + shift * template.shift_ns)
    if "assertions" in gadget.metadata:
        if template_position < template.suffix or bits is None:
            raise ValueError("assertions are only expected on the final gadgets")
        rows = []
        for row in gadget.metadata["assertions"]:
            readouts = [int(index) for index in row["readouts"]]
            if len(readouts) != 1 or readouts[0] not in template.final_wire:
                raise ValueError("unexpected assertion row")
            rows.append(
                {
                    "readouts": [readouts[0] + (copies - 1) * template.period_readouts],
                    "value": bool(bits[template.final_wire[readouts[0]]]),
                }
            )
        gadget.metadata["assertions"] = rows


@dataclass
class StaticTemplate:
    """The template's compact static library, as one (gadget, check, error) triple per gadget."""

    header: bin_pb.Library
    triples: list[tuple[bin_pb.Gadget, bin_pb.CheckModel, bin_pb.ErrorModel]]


def compile_static_template(directory: Path) -> Path:
    """Compile the template once with the compact static compiler and cache it."""
    path = directory / "circuit.deq.bin"
    if not path.exists():
        from deq.compiler.jit_compiler import static_jit_compiler

        library = jit_pb.JitLibrary.FromString((directory / "circuit.deq.jit").read_bytes())
        temporary = path.with_name(path.name + ".partial")
        temporary.write_bytes(static_jit_compiler(library, compact=True).SerializeToString())
        os.replace(temporary, path)
    return path


def load_static_template(directory: Path, template: Template) -> StaticTemplate:
    library = bin_pb.Library.FromString((directory / "circuit.deq.bin").read_bytes())
    count = len(template.library.program)
    gadgets: list = [None] * count
    checks: list = [None] * count
    errors: list = [None] * count
    for instruction in library.program:
        kind = instruction.WhichOneof("create")
        value = getattr(instruction, kind)
        if kind == "gadget":
            gadgets[value.gid - 1] = value
        elif kind == "check_model":
            if value.cid != value.gid:
                raise ValueError("static template needs one check model per gadget with cid = gid")
            checks[value.cid - 1] = value
        else:
            if value.eid != value.cid:
                raise ValueError("static template needs one error model per check model with eid = cid")
            errors[value.eid - 1] = value
    if any(item is None for item in gadgets + checks + errors):
        raise ValueError("static template must give every gadget one check and one error model")
    header = bin_pb.Library()
    header.CopyFrom(library)
    del header.program[:]
    header.ClearField("metadata")
    return StaticTemplate(header, list(zip(gadgets, checks, errors)))


def _type_id(template: Template, identifier: int, copies: int) -> int:
    """Compact types are named after their first instance; move those first used in the suffix."""
    position = identifier - 1
    if template.suffix <= position < len(template.library.program):
        return template.position(position, copies - 1, copies) + 1
    return identifier


def static_header(template: Template, static: StaticTemplate, copies: int) -> bin_pb.Library:
    header = bin_pb.Library()
    header.CopyFrom(static.header)
    for check_type in header.check_model_types:
        first_use_in_suffix = _type_id(template, check_type.ctype, copies) != check_type.ctype
        check_type.ctype = _type_id(template, check_type.ctype, copies)
        for remote in check_type.remote_gadgets:
            if first_use_in_suffix and remote.HasField("absolute_gid"):
                remote.absolute_gid = template.position(remote.absolute_gid - 1, copies - 1, copies) + 1
    for error_type in header.error_model_types:
        first_use_in_suffix = _type_id(template, error_type.etype, copies) != error_type.etype
        error_type.etype = _type_id(template, error_type.etype, copies)
        error_type.ctype = _type_id(template, error_type.ctype, copies)
        for remote in error_type.remote_check_models:
            if (
                first_use_in_suffix
                and remote.HasField("absolute_cid")
                and remote.absolute_cid != EXTERNAL_CHECK_MODEL
            ):
                remote.absolute_cid = template.position(remote.absolute_cid - 1, copies - 1, copies) + 1
    return header


def _static_shifted(
    template: Template,
    static: StaticTemplate,
    template_position: int,
    shift: int,
    copies: int,
    bits: list[int] | None,
) -> bytes:
    gadget, check, error = (type(item)() for item in static.triples[template_position])
    gadget.CopyFrom(static.triples[template_position][0])
    check.CopyFrom(static.triples[template_position][1])
    error.CopyFrom(static.triples[template_position][2])
    _shift_gadget(template, gadget, template_position, shift, copies, bits)
    gid = gadget.gid
    check.gid = check.cid = gid
    check.ctype = _type_id(template, check.ctype, copies)
    for reroute in check.modifier.reroute_remote_gadgets:
        if reroute.value.HasField("absolute_gid"):
            target = reroute.value.absolute_gid - 1
            if target > template_position:
                raise ValueError("check models may only reference earlier gadgets")
            reroute.value.absolute_gid = template.position(target, shift, copies) + 1
    error.cid = error.eid = gid
    error.etype = _type_id(template, error.etype, copies)
    for reroute in error.modifier.reroute_remote_check_models:
        if reroute.value.HasField("absolute_cid") and reroute.value.absolute_cid != EXTERNAL_CHECK_MODEL:
            target = reroute.value.absolute_cid - 1
            mapped = (
                template.forward_position(target, shift, copies)
                if target >= template_position
                else template.position(target, shift, copies)
            )
            reroute.value.absolute_cid = mapped + 1
    return b"".join(
        _static_entry(instruction)
        for instruction in (
            bin_pb.Instruction(gadget=gadget),
            bin_pb.Instruction(check_model=check),
            bin_pb.Instruction(error_model=error),
        )
    )


def _encode_copies(task: tuple[int, int, int]) -> tuple[bytes, int]:
    first, last, copies = task
    template = _TEMPLATE
    assert template is not None
    if _STATIC is not None:
        data = b"".join(
            _static_shifted(template, _STATIC, position, copy, copies, None)
            for copy in range(first, last)
            for position in range(template.prefix, template.suffix)
        )
    else:
        data = b"".join(
            _entry(_shifted(template, position, copy, copies, None))
            for copy in range(first, last)
            for position in range(template.prefix, template.suffix)
        )
    return _pack(data, _COMPRESS)


def write_program(
    template_directory: Path,
    layers: int,
    output: Path,
    *,
    jobs: int,
    compress: bool = True,
    static: bool = False,
) -> dict:
    """Write the template's program with ``layers`` layers: its own, plus a whole number of periods.

    With ``compress``, the file is a multi-member gzip stream of the serialized library.
    With ``static``, it is the compact static ``deq.bin`` library instead, with each
    gadget's check and error models following the gadget.
    """
    if layers < TEMPLATE_LAYERS:
        raise ValueError(f"layers must be at least {TEMPLATE_LAYERS}")
    template = load_template(template_directory)
    configuration = template.configuration
    minimum = template_layers(template.period_layers)
    if layers < minimum:
        raise ValueError(f"layers must be at least {minimum}")
    if (layers - minimum) % template.period_layers:
        raise ValueError(f"layers must be {minimum} plus a multiple of {template.period_layers}")
    copies = 1 + (layers - minimum) // template.period_layers
    random_circuit = configuration["circuit"] == "random"
    bits = (
        [0] * configuration["width"]
        if random_circuit
        else final_bits(configuration["width"], layers, configuration["basis"], configuration["seed"])
    )
    header = jit_pb.JitLibrary()
    header.CopyFrom(template.library)
    del header.program[:]
    header.ClearField("metadata")
    footer = jit_pb.JitLibrary()
    footer.metadata.CopyFrom(template.library.metadata)
    static_template = None
    if static:
        compile_static_template(template_directory)
        static_template = load_static_template(template_directory, template)
        header = static_header(template, static_template, copies)
        footer = bin_pb.Library()
        footer.metadata.CopyFrom(template.library.metadata)

    def encode(position: int, shift: int, final: list[int] | None) -> bytes:
        if static_template is not None:
            return _static_shifted(template, static_template, position, shift, copies, final)
        if final is None and shift == 0:
            return _entry(template.library.program[position])
        return _entry(_shifted(template, position, shift, copies, final))

    started = time.monotonic()
    temporary = output.with_name(output.name + ".partial")
    batch = max(1, 500_000 // max(template.period, 1))
    tasks = [(first, min(first + batch, copies), copies) for first in range(0, copies, batch)]
    uncompressed = 0
    with open(temporary, "wb") as file:
        def append(packed: tuple[bytes, int]) -> None:
            nonlocal uncompressed
            file.write(packed[0])
            uncompressed += packed[1]

        prefix = b"".join(encode(position, 0, None) for position in range(template.prefix))
        append(_pack(header.SerializeToString() + prefix, compress))
        workers = min(jobs, len(tasks))
        if sys.platform == "win32":
            workers = min(workers, WINDOWS_MAX_PROCESS_WORKERS)
        with multiprocessing.Pool(
            workers, initializer=_initialize, initargs=(str(template_directory), compress, static)
        ) as pool:
            # Bound the encoded chunks held in memory when workers outpace the writer.
            pending: collections.deque = collections.deque()
            for task in tasks:
                if len(pending) >= 2 * workers:
                    append(pending.popleft().get())
                pending.append(pool.apply_async(_encode_copies, (task,)))
            while pending:
                append(pending.popleft().get())
        suffix = b"".join(
            encode(position, copies - 1, bits)
            for position in range(template.suffix, len(template.library.program))
        )
        append(_pack(suffix + footer.SerializeToString(), compress))
    os.replace(temporary, output)
    readouts_per_gadget = {
        gadget_type.base.gtype: (
            len(gadget_type.base.measurements), len(gadget_type.base.readouts), gadget_type.base.name in MERGES
        )
        for gadget_type in template.library.gadget_types
    }
    def totals(positions):
        measurements = readouts = merges = 0
        for position in positions:
            count = readouts_per_gadget[template.library.program[position].gadget.gtype]
            measurements += count[0]
            readouts += count[1]
            merges += count[2]
        return measurements, readouts, merges
    prefix_totals = totals(range(template.prefix))
    period_totals = totals(range(template.prefix, template.suffix))
    suffix_totals = totals(range(template.suffix, len(template.library.program)))
    gadgets = template.prefix + copies * template.period + len(template.library.program) - template.suffix
    width = configuration["width"]
    summary = {
        **{key: configuration[key] for key in ("distance", "probability", "width", "basis", "seed", "block_ns")},
        "use_3aux": configuration.get("use_3aux", False),
        "noise": configuration.get("noise", "circuit"),
        "circuit": configuration["circuit"],
        **({"random_layers": configuration["random_layers"]} if random_circuit else {}),
        "layers": layers,
        "blocks_per_layer": configuration["blocks_per_layer"],
        **({} if random_circuit else {"cnots": (width - 1) * layers}),
        "merges": prefix_totals[2] + copies * period_totals[2] + suffix_totals[2],
        "gadgets": gadgets,
        "measurements": prefix_totals[0] + copies * period_totals[0] + suffix_totals[0],
        "readouts": prefix_totals[1] + copies * period_totals[1] + suffix_totals[1],
        "final_bits": bits,
        "bytes": output.stat().st_size,
        "uncompressed_bytes": uncompressed,
        "compressed": compress,
        "seconds": time.monotonic() - started,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--directory", type=Path, required=True, help="work directory for the template and output")
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--distance", type=int, default=7)
    parser.add_argument("--probability", type=float, default=1e-5)
    parser.add_argument("--block-seconds", type=float, default=0.07)
    parser.add_argument("--basis", choices=("X", "Z"), default="Z")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=max((os.cpu_count() or 2) - 2, 1))
    parser.add_argument("--use-3aux", action="store_true", help="pairwise-measurement 3aux syndrome extraction")
    parser.add_argument(
        "--noise", choices=NOISE_MODELS, default="circuit",
        help="circuit: every operation is noisy; measurement: only measurement flips",
    )
    parser.add_argument("--circuit", choices=("ladder", "random"), default="ladder")
    defaults = RandomLayers()
    parser.add_argument("--period-layers", type=int, default=defaults.period, help="random circuit: layers per period")
    parser.add_argument("--pair-probability", type=float, default=defaults.pair_probability, help="random circuit")
    parser.add_argument("--reset-probability", type=float, default=defaults.reset_probability, help="random circuit")
    parser.add_argument(
        "--no-feedforward", dest="feedforward", action="store_false",
        help="drop the CNOT's Pauli corrections, so that no readout waits for another; "
        "sample with --fixed-gauge to keep the assertions exact (see lattice_surgery.surgery_library)",
    )
    parser.add_argument(
        "--static", action="store_true",
        help="also write the compact static library circuit.deq.bin.gz for streamed block-coordinator decoding",
    )
    parser.add_argument(
        "--uncompressed", action="store_true",
        help="write a plain .deq.jit instead of a gzip-compressed .deq.jit.gz",
    )
    arguments = parser.parse_args()
    template = arguments.directory / "template"
    random_layers = RandomLayers(arguments.period_layers, arguments.pair_probability, arguments.reset_probability)
    requested = {
        "distance": arguments.distance,
        "probability": arguments.probability,
        "width": arguments.width,
        "basis": arguments.basis,
        "seed": arguments.seed,
        "block_ns": round(arguments.block_seconds * 1e9),
        "use_3aux": arguments.use_3aux,
        "noise": arguments.noise,
        "circuit": arguments.circuit,
        "feedforward": arguments.feedforward,
        **({"random_layers": vars(random_layers)} if arguments.circuit == "random" else {}),
    }
    if (template / "configuration.json").exists():
        existing = json.loads((template / "configuration.json").read_text())
        existing.setdefault("use_3aux", False)
        existing.setdefault("noise", "circuit")
        existing.setdefault("circuit", "brickwall")
        existing.setdefault("feedforward", True)
        mismatched = sorted(key for key, value in requested.items() if existing[key] != value)
        if mismatched:
            raise ValueError(f"existing template differs in {mismatched}; use a fresh --directory")
    if not (template / "circuit.deq.jit").exists():
        compile_case(
            template,
            distance=arguments.distance,
            probability=arguments.probability,
            width=arguments.width,
            layers=template_layers(random_layers.period if arguments.circuit == "random" else PERIOD_LAYERS),
            basis=arguments.basis,
            seed=arguments.seed,
            export_physical=False,
            block_seconds=arguments.block_seconds,
            use_3aux=arguments.use_3aux,
            noise=arguments.noise,
            circuit=arguments.circuit,
            feedforward=arguments.feedforward,
            random_layers=random_layers,
        )
    compress = not arguments.uncompressed
    output = arguments.directory / ("circuit.deq.jit.gz" if compress else "circuit.deq.jit")
    summary = write_program(template, arguments.layers, output, jobs=arguments.jobs, compress=compress)
    if arguments.static:
        static_output = arguments.directory / ("circuit.deq.bin.gz" if compress else "circuit.deq.bin")
        summary["static"] = write_program(
            template, arguments.layers, static_output, jobs=arguments.jobs, compress=compress, static=True
        )["bytes"]
    (arguments.directory / "program.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "final_bits"}))


if __name__ == "__main__":
    main()
