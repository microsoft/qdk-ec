"""The toy operating system in Python, for slower machines than toy_operating_system.rs.

python toy_operating_system.py 0.001 100
"""

import asyncio
import cmath
import math
import random
import sys
import tempfile
from collections.abc import Awaitable
from pathlib import Path

from deq_runtime import LiveDecoder, LiveMachine, LiveOutcomes

from deq.circuit.parser import render_and_parse_file
from deq.proto.coordinator_pb2 import Readouts
from deq.proto.deq_jit_pb2 import JitLibrary
from deq.runtime import Runtime
from deq.transpiler.jit_library_builder import build_jit_library

CYCLE_SECONDS = 0.002
Q, M = 0, 1  # the patch with the logical qubit, and the one for magic states


class Tester:
    """Follows the logical qubit without errors, and so knows its true readouts."""

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.amplitudes = [1.0 + 0j, 0j]

    def __call__(self, gadget: str, qubits: list[int]) -> list[bool | None] | None:
        zero, one = self.amplitudes
        if gadget == "H":
            self.amplitudes = [(zero + one) / math.sqrt(2), (zero - one) / math.sqrt(2)]
        elif gadget == "S":
            self.amplitudes[1] *= 1j
        elif gadget == "Merge":
            # The first readout says whether the gate was a T or its inverse.
            is_inverse, other = self.rng.random() < 0.5, self.rng.random() < 0.5
            self.amplitudes[1] *= cmath.exp(
                (-1 if is_inverse else 1) * 1j * math.pi / 4
            )
            return [is_inverse, other]
        elif gadget == "MeasureZ":
            return [self.rng.random() < abs(one) ** 2]
        return None


async def toy_operating_system(
    machine: LiveMachine, decoder: LiveDecoder, program: list[str]
) -> list[bool]:
    """The system under test."""
    tasks = set()

    def spawn(work: Awaitable) -> asyncio.Future:
        # asyncio forgets tasks that nobody holds.
        task = asyncio.ensure_future(work)
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        return task

    def run(gadget: str, qubits: list[int]) -> Awaitable[asyncio.Future[bytes]]:
        """Start a gadget at once, and later submit its outcomes. Does not wait for the decoder's answer."""
        outcomes = machine.apply(gadget, qubits)

        async def submit() -> asyncio.Future[bytes]:
            return decoder.submit(await outcomes)

        return submit()

    async def factory() -> LiveOutcomes:
        while (outcomes := await machine.apply("Cultivate", [M])).fired_checks():
            pass
        return outcomes

    spawn(run("PrepareZ", [Q]))
    results = []
    for gate in program:
        if gate == "T":
            # It does not wait for the decoder. Meanwhile, the logical qubit needs error correction.
            state = spawn(factory())
            while not state.done():
                await run("Idle", [Q])
            decoder.submit(await state)
            parity = await run("Merge", [Q, M])
            while not parity.done():
                await run("Idle", [Q])
            if is_odd(await parity):
                spawn(run("S", [Q]))
        elif gate == "MeasureZ":
            results.append(is_odd(await (await run(gate, [Q]))))
        else:
            # No decision depends on a Clifford gate, so do not wait for it, except to stay close to the machine.
            await machine.room([Q], 8)
            spawn(run(gate, [Q]))
    return results


def is_odd(readouts: bytes) -> bool:
    """The first logical readout, after correction."""
    return bool(Readouts.FromString(readouts).readouts.data[0] & 0x80)


async def run_once(path: Path, library: JitLibrary, seed: int) -> list[bool]:
    async with Runtime(
        decoder="mwpf",
        decoder_config={"cluster_node_limit": 10},
        coordinator="window",
        coordinator_config={"buffer_radius": 1},
        controller="jit",
    ) as runtime:
        await runtime.jit_controller.load_library(library)
        machine = LiveMachine(
            path,
            qubits=2,
            cycle_seconds=CYCLE_SECONDS,
            seed=seed,
            cycles={"Cultivate": [12, 6], "Merge": [13, 13, 20]},
            idle=["Idle"],
            tester=Tester(seed),
        )
        decoder = LiveDecoder(runtime.jit_controller.raw, machine)
        # Four T gates are a Z, which the two H turn into an X, so the right result is 1.
        program = ["H", "T", "T", "T", "T", "H", "MeasureZ"]
        results = await toy_operating_system(machine, decoder, program)
        await machine.stop()
        return results


def count_wrong_results(p: float, runs: int) -> int:
    source = Path(__file__).parent / "toy.deq"
    library = build_jit_library(
        render_and_parse_file(str(source), mako_defs={"p": str(p)})
    )
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder, "toy.deq.jit")
        path.write_bytes(library.SerializeToString())
        results = [asyncio.run(run_once(path, library, seed)) for seed in range(runs)]
    return sum(result != [True] for result in results)


if __name__ == "__main__":
    p, runs = float(sys.argv[1]), int(sys.argv[2])
    print(f"{count_wrong_results(p, runs)} of {runs} results are wrong")
