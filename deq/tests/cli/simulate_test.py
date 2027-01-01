# pylint: disable=no-member
#   no-member: protobuf generated classes do not have members detected by pylint
"""End-to-end smoke test for `deq simulate ler` across simulator backends.

Regression test for the bug where `--simulator jit-static` panicked with
`Array index 0 out of bounds: array is empty` while `--simulator static`
worked on the same program.
"""

from pathlib import Path
import json
import math

import pytest

import deq_runtime
from deq.proto import simulator_pb2 as simulator_pb
from deq.cli.simulate import (
    _LerResult,
    _batch_trace_path,
    _circuit_sampler,
    _configure_loss_imputation,
    _merge_simulator_traces,
    _parse_server_output,
    _print_ler_report,
    _run_batch,
    simulate__ler,
)

requires_stim = pytest.mark.skipif(
    not deq_runtime.HAS_STIM, reason="deq_runtime was built without Stim"
)


def _record_runtime_commands(monkeypatch) -> list[list[str]]:
    from types import SimpleNamespace

    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(
            returncode=0, stdout="Simulation Complete\nShots: 2/2\nLogical errors: 0/2\n", stderr=""
        )

    monkeypatch.setattr("deq.cli.simulate.subprocess.run", run)
    return commands


def _simulator_config(command: list[str]) -> dict:
    return json.loads(command[command.index("--simulator-config") + 1])


def test_circuit_sampler_defaults_to_qdk_with_the_batch_loss_configuration():
    assert _circuit_sampler(None, 2, {"cz": "SKIP"}) == {
        "type": "qdk", "batch_size": 3, "loss_config": {"cz": "SKIP"},
    }
    assert _circuit_sampler("qdk", 2, None) == {"type": "qdk", "batch_size": 3, "loss_config": None}
    assert _circuit_sampler("stim", 2, {"cz": "SKIP"}) == {"type": "stim"}


@pytest.mark.parametrize("simulator", ["static", "jit-static"])
def test_circuit_sampling_options_apply_when_the_circuit_is_sampled(monkeypatch, simulator):
    commands = _record_runtime_commands(monkeypatch)
    sampling = {"circuit_sampler": {"type": "stim"}}
    _run_batch("input.bin", "input.stim", "input.jit", 2, 10,
               "black-box-tesseract", None, "monolithic", None, 17, None,
               simulator=simulator, circuit_sampling=sampling)
    command = commands[0]
    assert command[command.index("--simulator") + 1] == simulator
    config = _simulator_config(command)
    assert config["filepath"] == "input.stim"
    assert config["circuit_sampler"] == {"type": "stim"}


@pytest.mark.parametrize(
    "options, expected",
    [
        ({"simulator": "static"}, {"type": "qdk", "batch_size": 2, "loss_config": {}}),
        pytest.param({"simulator": "jit-static", "sampler": "stim"}, {"type": "stim"}, marks=requires_stim),
        ({"simulator": "qdk"}, None),
    ],
)
def test_simulate_passes_each_batch_its_circuit_sampler(tmp_path, monkeypatch, options, expected):
    batches = []

    def run_batch(**kwargs):
        batches.append(kwargs)
        return {"shots": kwargs["batch_size"], "logical_errors": 0, "failed_shots": 0}

    source = tmp_path / "circuit.deq"
    source.write_text(_TEST_PROGRAM_DEQ)
    monkeypatch.setattr("deq.cli.simulate._run_batch", run_batch)
    simulate__ler(
        str(source), program="TestProgram", shots=1, errors=2, jobs=1, batch_size=1,
        loss_model="none", simulation_loss_model="{}", **options,
    )
    sampling = batches[0]["circuit_sampling"]
    assert (sampling and sampling["circuit_sampler"]) == expected


def test_replayed_samples_select_no_circuit_sampler(monkeypatch):
    commands = _record_runtime_commands(monkeypatch)
    _run_batch("", "", "input.jit", 2, 10,
               "black-box-tesseract", None, "window", None, None, None,
               simulator="jit-static", strict_timing=True, samples_path="samples.b8",
               circuit_sampling={"circuit_sampler": {"type": "qdk"}})
    config = _simulator_config(commands[0])
    assert config["samples_filepath"] == "samples.b8"
    assert not {"filepath", "circuit_sampler"} & config.keys()


@pytest.mark.parametrize(
    "options, message",
    [
        ({"sampler": "tableau"}, "--sampler must be qdk or stim"),
        ({"sampler": "qdk", "simulator": "qdk"}, "--sampler selects"),
        ({"sampler": "stim", "simulator": "preselect"}, "--sampler selects"),
        ({"sampler": "qdk", "fast_dem": True}, "--sampler selects"),
    ],
)
def test_simulate_rejects_meaningless_sampler_options_before_compilation(tmp_path, options, message):
    with pytest.raises(ValueError, match=message):
        simulate__ler(str(tmp_path / "missing.deq"), program="Main", **options)


@pytest.mark.skipif(deq_runtime.HAS_STIM, reason="deq_runtime was built with Stim")
@pytest.mark.parametrize(
    "options, flag",
    [({"sampler": "stim"}, "--sampler stim"), ({"simulator": "preselect"}, "--simulator preselect")],
)
def test_simulate_explains_how_to_enable_stim(tmp_path, options, flag):
    with pytest.raises(ValueError, match=f"{flag} needs Stim.*--features stim"):
        simulate__ler(str(tmp_path / "missing.deq"), program="Main", **options)


def test_qdk_backend_uses_embedded_python_sampler(monkeypatch):
    commands = _record_runtime_commands(monkeypatch)
    _run_batch("input.bin", "input.stim", "input.jit", 2, 10,
               "black-box-tesseract", None, "monolithic", None, 17, None,
               simulator="qdk", loss_config={"cz": "SKIP"})
    command = commands[0]
    assert command[command.index("--simulator") + 1] == "python"
    config = _simulator_config(command)
    assert config["sampler"] == "@qdk_sampler"
    assert config["seed"] == 17
    assert config["py_config"] == {"batch_size": 3, "loss_config": {"cz": "SKIP"}}
    assert "circuit_sampler" not in config


@pytest.mark.parametrize(
    "gap_decoder,gap_config",
    [
        (None, None),
        ("black-box-relay-bp", None),
        ("black-box-relay-bp", '{"seed":17}'),
        (None, "{}"),
    ],
)
def test_gap_decoder_options_are_forwarded(monkeypatch, gap_decoder, gap_config):
    from types import SimpleNamespace

    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(
            returncode=0,
            stdout="Simulation Complete\nShots: 1/1\nLogical errors: 0/1\n",
            stderr="",
        )

    monkeypatch.setattr("deq.cli.simulate.subprocess.run", run)
    result = _run_batch(
        "input.bin",
        "input.stim",
        "input.jit",
        1,
        2,
        "black-box-tesseract",
        '{"parallel":1}',
        "monolithic",
        None,
        17,
        None,
        gap_decoder=gap_decoder,
        gap_decoder_config=gap_config,
    )
    assert result["shots"] == 1
    command = commands[0]
    assert command[command.index("--decoder") + 1] == "black-box-tesseract"
    for flag, value in (
        ("--gap-decoder", gap_decoder),
        ("--gap-decoder-config", gap_config),
    ):
        if value is None:
            assert flag not in command
        else:
            assert command[command.index(flag) + 1] == value


@pytest.mark.parametrize("parallel", [0, 1, 2, None, "auto"])
@pytest.mark.parametrize("gap_decoder", [None, "black-box-relay-bp"])
def test_simulate_rejects_gap_pool_size_before_compilation(
    tmp_path, parallel, gap_decoder
):
    with pytest.raises(ValueError, match="parallel.*--decoder-config"):
        simulate__ler(
            str(tmp_path / "not_compiled.deq"),
            program="TestProgram",
            decoder_config='{"parallel":1}',
            gap_decoder=gap_decoder,
            gap_decoder_config=json.dumps({"parallel": parallel}),
        )


def test_failed_shots_are_reported_separately_from_logical_errors() -> None:
    parsed = _parse_server_output(
        "Shots: 10/10\nLogical errors: 1/5\nFailed shots: 8\n"
    )
    assert parsed == {"shots": 10, "logical_errors": 1, "failed_shots": 8}
    result = _LerResult(**parsed)
    assert result.retained_shots == 2
    assert result.error_rate == 0.5
    assert _LerResult(shots=10, failed_shots=10).error_rate == 0


def test_shots_on_which_the_decoder_gave_up_are_reported(capsys) -> None:
    parsed = _parse_server_output(
        "Shots: 10/10\nFailed shots: 0\n  Uncorrected shots: 4 (the decoder gave up on a part of them)\n"
    )
    result = _LerResult()
    _print_ler_report(result)
    assert "Uncorrected" not in capsys.readouterr().out
    for _ in range(2):
        result.add_batch(parsed)
    _print_ler_report(result)
    assert "  Uncorrected:    8 (" in capsys.readouterr().out


def test_ler_batches_accumulate_and_missing_counts_add_nothing() -> None:
    result = _LerResult()
    result.add_batch(
        {"shots": 5, "logical_errors": 1, "failed_shots": 2, "retries": 3, "decode_time_per_shot": 0.5}
    )
    result.add_batch({"logical_errors": 1})
    assert (result.shots, result.logical_errors, result.failed_shots, result.retries) == (5, 2, 2, 3)
    assert result.decode_time_total == 2.5


def test_simulate_rejects_gap_locality_pools_before_compilation(tmp_path):
    with pytest.raises(ValueError, match="pools.*--decoder-config"):
        simulate__ler(
            str(tmp_path / "not_compiled.deq"),
            program="TestProgram",
            gap_decoder_config='{"pools":[{"cpus":"0"}]}',
        )


def test_fast_dem_assertion_script_does_not_request_measurements():
    from deq.cli.simulate import _rhai_assertion_script

    script = _rhai_assertion_script([([0], True, "ASSERT_EQ rec[-1] 1")], object())
    assert script.splitlines()[1] == "fn is_logical_error(shot, readouts) {"
    assert "if (readouts[0]) != true { return true; }" in script


@pytest.mark.parametrize(
    "options, message",
    [
        ({"timeout": 0}, "timeout must be positive"),
        ({"timeout": math.nan}, "timeout must be positive"),
        ({"strict_timing": True, "simulator": "preselect"}, "timed simulation currently supports"),
        ({"trace": "trace.pb", "jobs": 2, "batch_size": 1, "shots": 1}, "--trace requires"),
        ({"trace": "trace.pb", "jobs": 1, "batch_size": 1, "shots": 2}, "--trace requires"),
        ({"registration_lead_seconds": 0.1}, "registration lead requires"),
    ],
)
def test_simulate_rejects_invalid_timing_options_before_compilation(tmp_path, options, message):
    with pytest.raises(ValueError, match=message):
        simulate__ler(str(tmp_path / "missing.deq"), program="Main", **options)


@pytest.mark.parametrize(
    "options",
    [
        {"timeout": 0.5},
        {"strict_timing": True, "simulator": "jit-static", "registration_lead_seconds": 0.1},
        {"trace": "trace.pb", "jobs": 1, "batch_size": 2, "shots": 2},
    ],
)
def test_simulate_accepts_valid_timing_options(tmp_path, options):
    with pytest.raises(FileNotFoundError):
        simulate__ler(str(tmp_path / "missing.deq"), program="Main", **options)


_TEST_PROGRAM_DEQ = """\
CODE TrivialCode [[1,1]] {
    LOGICAL X0 Z0
}

GADGET PrepareZ {
    R 0
    OUTPUT TrivialCode 0
}

GADGET Idle {
    INPUT TrivialCode 0
    OUTPUT TrivialCode 1
}

GADGET MeasureZ {
    INPUT TrivialCode 0
    M 0
    READOUT rec[-1]
}

PROGRAM TestProgram {
    PrepareZ 0
    Idle 0
    MeasureZ 0
    ASSERT_EQ rec[-1] 0
}
"""


def test_export_streams_chunks_and_releases_them_before_sampling(tmp_path, monkeypatch):
    import weakref
    from deq.cli.jit import iter_program_stim

    class TrackedText(str):
        pass

    references = []

    def export(*args, **kwargs):
        for chunk in iter_program_stim(*args, **kwargs):
            text = TrackedText(chunk)
            references.append(weakref.ref(text))
            yield text

    def run_batch(**kwargs):
        assert len(references) > 1 and all(reference() is None for reference in references)
        return {"shots": kwargs["batch_size"], "logical_errors": 0, "failed_shots": 0}

    source = tmp_path / "circuit.deq"
    source.write_text(_TEST_PROGRAM_DEQ)
    monkeypatch.setattr("deq.cli.jit.iter_program_stim", export)
    monkeypatch.setattr("deq.cli.simulate._run_batch", run_batch)
    simulate__ler(
        str(source), program="TestProgram", simulator="jit-static",
        shots=1, errors=2, jobs=1, batch_size=1, loss_model="none",
    )


def test_stim_override_does_not_export_the_program(tmp_path, monkeypatch):
    def unexpected_export(*args, **kwargs):
        pytest.fail("a supplied Stim circuit must bypass program export")

    source = tmp_path / "circuit.deq"
    source.write_text(_TEST_PROGRAM_DEQ)
    circuit = tmp_path / "override.stim"
    circuit.write_text("R 0\nM 0\n")
    output = tmp_path / "saved"
    monkeypatch.setattr("deq.cli.jit.iter_program_stim", unexpected_export)
    monkeypatch.setattr(
        "deq.cli.simulate._run_batch",
        lambda **kwargs: {"shots": kwargs["batch_size"], "logical_errors": 0, "failed_shots": 0},
    )
    simulate__ler(
        str(source), program="TestProgram", simulator="jit-static", stim=str(circuit),
        shots=1, errors=2, jobs=1, batch_size=1, loss_model="none", save=str(output),
    )
    assert (output / "TestProgram.stim").read_bytes() == circuit.read_bytes()


def test_jit_simulation_does_not_compile_an_unused_static_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "circuit.deq"
    source.write_text(_TEST_PROGRAM_DEQ)

    def unused_compiler(*args):
        pytest.fail("jit-static must not compile a static library")

    monkeypatch.setattr("deq.compiler.jit_compiler.static_jit_compiler", unused_compiler)
    output = tmp_path / "saved"
    simulate__ler(
        str(source), program="TestProgram", simulator="jit-static",
        shots=4, errors=10, jobs=2, batch_size=2, save=str(output),
        loss_model="none", seed=17,
    )
    assert (output / "TestProgram.deq.jit").is_file()
    assert (output / "TestProgram.stim").is_file()
    assert not (output / "TestProgram.deq.bin").exists()


def test_export_streams_chunks_and_releases_them_before_sampling(tmp_path, monkeypatch):
    import weakref
    from deq.cli.jit import iter_program_stim

    class TrackedText(str):
        pass

    references = []

    def export(*args, **kwargs):
        for chunk in iter_program_stim(*args, **kwargs):
            text = TrackedText(chunk)
            references.append(weakref.ref(text))
            yield text

    def run_batch(**kwargs):
        assert len(references) > 1 and all(reference() is None for reference in references)
        return {"shots": kwargs["batch_size"], "logical_errors": 0, "failed_shots": 0}

    source = tmp_path / "circuit.deq"
    source.write_text(_TEST_PROGRAM_DEQ)
    monkeypatch.setattr("deq.cli.jit.iter_program_stim", export)
    monkeypatch.setattr("deq.cli.simulate._run_batch", run_batch)
    simulate__ler(
        str(source), program="TestProgram", simulator="jit-static",
        shots=1, errors=2, jobs=1, batch_size=1, loss_model="none",
    )


def test_static_compilation_uses_a_fresh_process(tmp_path, monkeypatch):
    import concurrent.futures

    executor = concurrent.futures.ProcessPoolExecutor
    contexts = []

    def record_executor(*args, **kwargs):
        contexts.append(kwargs["mp_context"].get_start_method())
        return executor(*args, **kwargs)

    source = tmp_path / "circuit.deq"
    source.write_text(_TEST_PROGRAM_DEQ)
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", record_executor)
    output = tmp_path / "saved"
    simulate__ler(
        str(source), program="TestProgram", simulator="static",
        shots=1, errors=2, jobs=1, batch_size=1, save=str(output),
        loss_model="none", seed=17,
    )
    assert contexts == ["spawn"]
    assert (output / "TestProgram.deq.bin").is_file()


def test_block_coordinator_compiles_the_compact_static_library(tmp_path: Path) -> None:
    from deq.compiler.jit_compiler import static_jit_compiler
    from deq.proto import deq_bin_pb2, deq_jit_pb2

    source = tmp_path / "circuit.deq"
    source.write_text(_TEST_PROGRAM_DEQ)
    output = tmp_path / "saved"
    simulate__ler(
        str(source), program="TestProgram", simulator="static", coordinator="block",
        coordinator_config=json.dumps({"worker_threads": 1, "cpus": "inherit"}),
        decoder="mwpm", decoder_config=json.dumps({"parallel": 1}),
        shots=1, errors=2, jobs=1, batch_size=1, save=str(output),
        loss_model="none", seed=17,
    )
    library = deq_jit_pb2.JitLibrary.FromString((output / "TestProgram.deq.jit").read_bytes())
    compiled = deq_bin_pb2.Library.FromString((output / "TestProgram.deq.bin").read_bytes())
    assert compiled == static_jit_compiler(library, compact=True)
    assert compiled != static_jit_compiler(library)


@pytest.mark.parametrize(
    "simulator, sampler",
    [("static", None), ("jit-static", None), pytest.param("static", "stim", marks=requires_stim)],
)
def test_simulate_ler_does_not_panic(tmp_path: Path, simulator: str, sampler: str | None) -> None:
    """Both simulators must run the same program to completion without panicking."""
    deq_path = tmp_path / "trivial.deq"
    deq_path.write_text(_TEST_PROGRAM_DEQ)

    output_dir = tmp_path / f"out_{simulator}"
    simulate__ler(
        str(deq_path),
        program="TestProgram",
        save=str(output_dir),
        shots=10,
        errors=1,
        batch_size=10,
        jobs=1,
        simulator=simulator,
        sampler=sampler,
        seed=42,
    )
    assert not list(output_dir.glob(".simulator-trace-*.pb"))


@pytest.mark.parametrize("simulator", ["static", "jit-static"])
@pytest.mark.parametrize("gap_decoder", [None, "black-box-relay-bp"])
def test_simulate_ler_forced_gap_outputs_readout_probability(
    tmp_path: Path, simulator: str, gap_decoder
) -> None:
    deq_path = tmp_path / "logical_error.deq"
    deq_path.write_text(
        _TEST_PROGRAM_DEQ.replace("    M 0\n", "    X_ERROR(0.1) 0\n    M 0\n")
    )
    probabilities_path = tmp_path / "probabilities.pb"

    simulate__ler(
        str(deq_path),
        program="TestProgram",
        save=str(tmp_path / "out"),
        shots=10,
        errors=11,
        batch_size=3,
        jobs=2,
        simulator=simulator,
        decoder="black-box-tesseract",
        decoder_config='{"parallel":1}',
        gap_decoder=gap_decoder,
        gap_decoder_config='{"seed":17}' if gap_decoder else None,
        coordinator_config='{"forced_gap":true}',
        simulator_trace_output=str(probabilities_path),
        seed=42,
    )

    output = simulator_pb.SimulatorTrace.FromString(probabilities_path.read_bytes())
    assert len(output.shots) == 10
    assert [record.shot for record in output.shots] == list(range(10))
    assert all(
        record.decode_result.probabilities == pytest.approx([0.1])
        for record in output.shots
    )
    assert not list((tmp_path / "out").glob(".simulator-trace-*.pb"))


def test_simulator_trace_output_can_record_hard_only_trace(tmp_path: Path) -> None:
    deq_path = tmp_path / "trivial.deq"
    deq_path.write_text(_TEST_PROGRAM_DEQ)
    output_path = tmp_path / "hard-only.pb"

    simulate__ler(
        str(deq_path),
        program="TestProgram",
        save=str(tmp_path / "out"),
        shots=10,
        errors=11,
        batch_size=10,
        jobs=1,
        simulator_trace_output=str(output_path),
        seed=42,
    )

    output = simulator_pb.SimulatorTrace.FromString(output_path.read_bytes())
    assert len(output.shots) == 10
    assert all(not record.decode_result.probabilities for record in output.shots)
    assert not list((tmp_path / "out").glob(".simulator-trace-*.pb"))


@pytest.mark.parametrize(
    "simulator", ["static", "jit-static", pytest.param("preselect", marks=requires_stim)]
)
@pytest.mark.parametrize("coordinator", ["window", "monolithic"])
def test_simulator_trace_preserves_statistics_for_postprocessing(
    tmp_path: Path, capsys, simulator: str, coordinator: str
) -> None:
    deq_path = tmp_path / "correction_statistics.deq"
    deq_path.write_text(
        _TEST_PROGRAM_DEQ.replace(
            "    M 0\n",
            "    R 1\n    X_ERROR(0.25) 1\n    M 1\n    CHECK rec[-1]\n    M 0\n",
        )
    )
    output = tmp_path / "shots.pb"
    config = {"merge_hyperedges": False}
    if coordinator == "window":
        config["buffer_radius"] = 0
    simulate__ler(
        str(deq_path),
        program="TestProgram",
        save=str(tmp_path / "out"),
        shots=32,
        errors=33,
        batch_size=16,
        jobs=1,
        simulator=simulator,
        coordinator=coordinator,
        coordinator_config=json.dumps(config),
        decoder="black-box-tesseract",
        simulator_trace_output=str(output),
        seed=42,
    )
    trace = simulator_pb.SimulatorTrace.FromString(output.read_bytes())
    assert len(trace.shots) == 32
    assert all(shot.HasField("decode_result") for shot in trace.shots)
    assert all(not shot.logical_error for shot in trace.shots)
    counts = []
    for shot in trace.shots:
        assert len(shot.gadget_readouts) == 3
        assert len({gadget.gid for gadget in shot.gadget_readouts}) == 3
        assert any(gadget.readouts.size == 0 for gadget in shot.gadget_readouts)
        for gadget in shot.gadget_readouts:
            assert gadget.syndrome_count == gadget.correction_count
            assert gadget.correction_weight == pytest.approx(
                gadget.correction_count * math.log(3)
            )
        counts.append(max(gadget.correction_count for gadget in shot.gadget_readouts))
        assert shot.decode_result.correction_count == sum(
            gadget.correction_count for gadget in shot.gadget_readouts
        )
    assert 0 < sum(count <= 0 for count in counts) < 32
    assert sum(count <= 1 for count in counts) == 32
    assert "  Failed shots:   0" in capsys.readouterr().out


def test_simulator_trace_batches_merge_in_order_with_global_shot_ids(
    tmp_path: Path,
) -> None:
    for batch_id in range(3):
        trace = simulator_pb.SimulatorTrace()
        for local_shot in range(2):
            trace.shots.add(
                shot=local_shot,
                logical_error=bool(batch_id % 2),
            )
        Path(_batch_trace_path(str(tmp_path), batch_id)).write_bytes(
            trace.SerializeToString()
        )

    output_path = tmp_path / "merged.pb"
    _merge_simulator_traces(str(tmp_path), 3, str(output_path), 6)

    merged = simulator_pb.SimulatorTrace.FromString(output_path.read_bytes())
    assert [record.shot for record in merged.shots] == list(range(6))
    assert [record.logical_error for record in merged.shots] == [
        False,
        False,
        True,
        True,
        False,
        False,
    ]


def test_failed_trace_merge_preserves_existing_output(tmp_path: Path) -> None:
    batch = simulator_pb.SimulatorTrace()
    batch.shots.add(shot=0)
    Path(_batch_trace_path(str(tmp_path), 0)).write_bytes(batch.SerializeToString())
    output = tmp_path / "merged.pb"
    output.write_bytes(b"existing trace")

    with pytest.raises(RuntimeError, match="1 records for 2 shots"):
        _merge_simulator_traces(str(tmp_path), 1, str(output), 2)

    assert output.read_bytes() == b"existing trace"
    assert not list(tmp_path.glob("merged.pb.tmp-*"))


def test_simulation_seed_defaults_loss_imputation_seed() -> None:
    assert (
        _configure_loss_imputation(
            "window",
            '{"forced_gap":true}',
            42,
        )
        == '{"forced_gap":true,"loss_random_imputation_seed":42}'
    )
    assert (
        _configure_loss_imputation(
            "window",
            None,
            42,
        )
        == '{"loss_random_imputation_seed":42}'
    )


@pytest.mark.parametrize("seed", [42, 43])
def test_explicit_loss_imputation_seed_is_preserved(seed: int) -> None:
    assert (
        _configure_loss_imputation(
            "monolithic",
            '{"loss_random_imputation_seed":7}',
            seed,
        )
        == '{"loss_random_imputation_seed":7}'
    )
    assert _configure_loss_imputation("window", "", 42) == ""
    assert _configure_loss_imputation("mock", None, 42) is None
    assert _configure_loss_imputation("window", None, None) is None
