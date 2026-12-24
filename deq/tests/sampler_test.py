"""The sampler library works independently of CLI registration and optional engines."""

from importlib.util import find_spec
import subprocess
import sys

import pytest

from deq.misc import split_sample
from deq.sampler import (
    CompiledSampler,
    QdkCompiledSampler,
    Simulator,
    ShotSample,
    StimCompiledSampler,
    compile_sampler,
)


@pytest.mark.parametrize(
    "backend,implementation",
    [
        (Simulator.qdk, QdkCompiledSampler),
        pytest.param(
            Simulator.stim,
            StimCompiledSampler,
            marks=pytest.mark.skipif(
                find_spec("stim") is None, reason="stim not installed"
            ),
        ),
    ],
)
@pytest.mark.parametrize("use_string", [False, True])
def test_factory_selects_backend_for_library_callers(
    backend, implementation, use_string
):
    sampler: CompiledSampler = compile_sampler(
        "R 0 1\nX 1\nM 0 1",
        seed=17,
        simulator=backend.value if use_string else backend,
    )
    assert isinstance(sampler, implementation)
    for count in (3, 2):
        shots = sampler.sample(count)
        assert len(shots) == count
        for shot in shots:
            assert isinstance(shot, ShotSample)
            assert shot.outcomes.size == 2
            assert shot.outcomes.data == b"\x40"
            assert not shot.HasField("loss_mask")


@pytest.mark.skipif(find_spec("stim") is None, reason="stim not installed")
@pytest.mark.parametrize("width", [0, 1, 7, 8, 9, 65])
def test_stim_batch_packing_matches_the_shared_wire_encoding(width):
    from deq.misc import pack_bits

    qubits = " ".join(map(str, range(width)))
    ones = [index for index in (0, 6, 7, 8, 64) if index < width]
    flips = " ".join(map(str, ones))
    sampler = StimCompiledSampler(f"R {qubits}\nX {flips}\nM {qubits}", seed=3)
    expected = pack_bits([index in ones for index in range(width)])
    assert sampler.sample(0) == []
    for shot in sampler.sample(3):
        assert shot.outcomes == expected
        assert not shot.HasField("loss_mask")


def test_loss_flags_survive_non_byte_aligned_decoder_partition():
    qubits = " ".join(map(str, range(10)))
    sampler = compile_sampler(
        f"R {qubits}\nX 0 8\nLOSS_ERROR(1) 2 9\nM {qubits}",
        seed=3,
        simulator="qdk",
    )
    shot = sampler.sample(1)[0]
    assert shot.outcomes.size == shot.loss_mask.size == 10
    assert shot.outcomes.data == b"\x80\x80"
    assert shot.loss_mask.data == b"\x20\x40"
    messages = split_sample(shot, [0, 3, 7], [21, 22, 23])
    assert [message.gid for message in messages] == [21, 22, 23]
    assert [message.outcomes.size for message in messages] == [0, 3, 7]
    assert [message.outcomes.data for message in messages] == [b"", b"\x80", b"\x04"]
    assert [message.loss_mask.size for message in messages] == [0, 3, 7]
    assert [message.loss_mask.data for message in messages] == [b"", b"\x20", b"\x02"]


def test_split_sample_preserves_absent_loss_flags():
    shot = compile_sampler("R 0\nM 0", seed=3, simulator="qdk").sample(1)[0]
    messages = split_sample(shot, [0, 1], [1, 2])
    assert all(not message.HasField("loss_mask") for message in messages)


def test_split_sample_rejects_mismatched_mask_and_ids():
    shot = compile_sampler("R 0 1\nM 0 1", seed=3, simulator="qdk").sample(1)[0]
    with pytest.raises(ValueError, match="equal lengths"):
        split_sample(shot, [2], [])
    shot.loss_mask.size = 1
    shot.loss_mask.data = b"\x80"
    with pytest.raises(ValueError, match="size 1.*partition sum 2"):
        split_sample(shot, [2], [1])


@pytest.mark.asyncio
async def test_qdk_loss_sample_reaches_native_decoder():
    import asyncio

    from deq.circuit.parser import parse
    from deq.proto import deq_bin_pb2 as bin_pb, deq_jit_pb2 as jit_pb
    from deq.runtime import Runtime
    from deq.transpiler.jit_library_builder import build_jit_library
    from deq.transpiler.loss import NeutralAtomLossModel

    circuit = "R 0 1\nX 0\nLOSS_ERROR(1) 1\nM 0 1"
    source = parse(f"GADGET G {{\n{circuit}\nREADOUT M0\nREADOUT M1\n}}")
    library = build_jit_library(source, loss_model=NeutralAtomLossModel())
    shot = compile_sampler(circuit, seed=3, simulator="qdk").sample(1)[0]
    async with Runtime(
        decoder="relay-bp",
        coordinator="monolithic",
        coordinator_config={"loss_random_imputation": False},
        controller="jit",
    ) as runtime:
        controller = runtime.jit_controller
        await controller.load_library(library)
        gid = await controller.execute(
            jit_pb.JitInstruction(
                gadget=bin_pb.Gadget(gtype=library.gadget_types[0].base.gtype)
            )
        )
        requests = split_sample(shot, [2], [gid])
        assert requests[0].loss_mask.size == 2
        assert requests[0].loss_mask.data == b"\x40"
        (readout,) = await asyncio.wait_for(
            controller.batch_decode(requests), timeout=5
        )
        assert readout.gid == gid
        assert readout.readouts.size == 2
        assert readout.readouts.data[0] & 0x80


def test_import_does_not_load_cli_or_optional_backend_dependencies():
    script = """
import importlib.abc
import sys

class UnavailableModules(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"arguably", "deq_runtime", "qdk", "stim"} or fullname.startswith("deq.cli"):
            raise ModuleNotFoundError(f"blocked dependency: {fullname}", name=fullname)

sys.meta_path.insert(0, UnavailableModules())
from deq.sampler import JitCompiledSampler, Simulator, compile_sampler

for backend, message in (
    ("qdk", "the qdk simulator requires the 'qdk' package"),
    (
        "stim",
        "the stim simulator requires the optional 'stim' package; "
        "install it with: pip install 'deq[stim]'",
    ),
):
    try:
        compile_sampler("M 0", seed=1, simulator=backend)
    except RuntimeError as error:
        assert str(error) == message
    else:
        raise AssertionError(f"expected missing dependency error for {backend}")

try:
    JitCompiledSampler("circuit.deq.jit", seed=1)
except RuntimeError as error:
    assert str(error) == "the jit simulator requires the 'deq_runtime' package"
else:
    raise AssertionError("expected missing dependency error for jit")

for backend in ("jit", Simulator.jit):
    try:
        compile_sampler("M 0", seed=1, simulator=backend)
    except ValueError as error:
        assert "construct JitCompiledSampler(jit_path, seed) instead" in str(error)
    else:
        raise AssertionError("circuit text was accepted by the jit backend")

try:
    compile_sampler("M 0", seed=1, simulator="unknown")
except ValueError as error:
    assert str(error) == "unknown simulator: 'unknown'"
else:
    raise AssertionError("unknown backend was accepted")

assert not any(name.startswith("deq.cli") for name in sys.modules)
assert "arguably" not in sys.modules
assert "deq_runtime" not in sys.modules
"""
    completed = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
