import subprocess
import sys

import pytest

import deq.cli.sample as sample_cli
from deq.cli.util import parse_bits
from deq.sampler import ShotSample
from deq.misc import pack_bits

_preselect_deq = """
CODE Trivial [[1,1,1]] {
    LOGICAL X0 Z0
}

GADGET Prep {
    R 0 1
    MX 0
    MX 1
    PRESELECT rec[-1] rec[-2] 1
    OUTPUT Trivial 0
}

GADGET Measure {
    INPUT Trivial 0
    M 0
    READOUT rec[-1]
}

PROGRAM Simulation {
    Prep OUT(0)
    Measure IN(0)
}
"""


@pytest.mark.parametrize("precompiled_private", [False, True])
def test_sample_deq_with_preselect(tmp_path, precompiled_private) -> None:
    deq_file = tmp_path / "preselect.deq"
    source = _preselect_deq
    extra_args = []
    if precompiled_private:
        from deq.circuit.parser import parse
        from deq.transpiler.jit_library_builder import build_jit_library

        source = source.replace("GADGET Prep {", "@PRIVATE\nGADGET Prep {")
        source = source.replace("PROGRAM Simulation {", """
            COMPOSE PublicPrep { Prep 0 OUTPUT Trivial 0 }
            PROGRAM Simulation {
        """).replace("Prep OUT(0)", "PublicPrep OUT(0)")
        library = build_jit_library(parse(source))
        assert "Prep" not in {gadget.base.name for gadget in library.gadget_types}
        jit_path = tmp_path / "library.deq.jit"
        jit_path.write_bytes(library.SerializeToString())
        extra_args = ["--jit", str(jit_path)]
    deq_file.write_text(source, encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "deq",
            "sample",
            str(deq_file),
            "--program",
            "Simulation",
            "--shots",
            "30",
            "--seed",
            "42",
            *extra_args,
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    samples = result.stdout.splitlines()
    assert len(samples) == 30
    num_measurements = 3
    for sample in samples:
        measurements = parse_bits(sample, num_measurements)
        assert measurements[0] ^ measurements[1] == 1


def test_sample_stops_after_preselect_attempt_limit(monkeypatch) -> None:
    monkeypatch.setattr(sample_cli, "DEFAULT_MAX_PRESELECT_ATTEMPTS", 2)
    stim_text = """
SELECT {
    R 0
    M 0
    REQUIRE !rec[-1]
}
"""

    with pytest.raises(RuntimeError, match="not satisfied after 2 attempts"):
        sample_cli._sample_stim_text(stim_text, shots=1, seed=42)


@pytest.mark.parametrize(
    ("targets", "candidate", "expected"),
    [
        ("rec[-1]", [False], True),
        ("rec[-1] 0", [False], True),
        ("rec[-1] 1", [True], True),
        ("rec[-1] 1", [False], False),
        ("0", [False], True),
        ("1", [False], False),
    ],
)
def test_sample_parses_optional_constant_require_targets(
    targets, candidate, expected
) -> None:
    stim_text = f"""
SELECT {{
    M 0
    REQUIRE {targets}
}}
"""
    _, requires = sample_cli._strip_preselect_directives(stim_text)

    shot = ShotSample(outcomes=pack_bits(candidate))
    assert sample_cli._require_is_satisfied(shot, requires[0]) is expected


def test_lost_preselection_measurement_is_rejected(monkeypatch) -> None:
    monkeypatch.setattr(sample_cli, "DEFAULT_MAX_PRESELECT_ATTEMPTS", 2)
    circuit = "SELECT {\nR 0\nLOSS_ERROR(1) 0\nM 0\nREQUIRE rec[-1]\n}"
    with pytest.raises(RuntimeError, match="not satisfied after 2 attempts"):
        sample_cli._sample_stim_text(circuit, shots=1, seed=3)


def test_preselection_preserves_unrelated_loss_and_cancels_repeated_references() -> (
    None
):
    circuit = (
        "SELECT {\nR 0 1\nLOSS_ERROR(1) 0\nM 0 1\n" "REQUIRE rec[-1] rec[-2] rec[-2]\n}"
    )
    assert sample_cli._sample_stim_text(circuit, shots=1, seed=3) == ["0x00 0x80"]


def test_sample_cli_prints_measurements_and_loss_mask(tmp_path) -> None:
    source = tmp_path / "loss.stim"
    source.write_text("R 0 1\nX 0\nLOSS_ERROR(1) 1\nM 0 1", encoding="utf-8")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "deq",
            "sample",
            str(source),
            "--shots",
            "2",
            "--seed",
            "3",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.stdout.splitlines() == ["0x80 0x40"] * 2


def test_b8_rejects_loss_without_overwriting_output(tmp_path):
    source = tmp_path / "loss.stim"
    source.write_text("R 0\nLOSS_ERROR(1) 0\nM 0", encoding="utf-8")
    output = tmp_path / "loss.b8"
    output.write_bytes(b"keep")
    with pytest.raises(ValueError, match="cannot represent measurement loss"):
        sample_cli.sample(str(source), shots=1, seed=3, b8=str(output))
    assert output.read_bytes() == b"keep"


def test_sample_interpret_marks_loss_dependent_values_unknown(tmp_path, capsys) -> None:
    from deq.cli.interpret import _load_library, interpret_measurements

    source = tmp_path / "loss.deq"
    source.write_text(
        """
GADGET G {
    R 0 1
    X 0
    LOSS_ERROR(1) 1
    M 0 1
    READOUT M0
    READOUT M1
    READOUT M1 M1
}
PROGRAM Run { G }
""",
        encoding="utf-8",
    )
    results = sample_cli.sample(
        str(source),
        program="Run",
        shots=1,
        seed=3,
        interpret=True,
        verbose=True,
        jobs=1,
    )
    assert results == [("0b0?", "0b1?0")]
    output = capsys.readouterr().out
    assert "Loss mask: 0x40" in output
    assert "m1=?" in output
    library = _load_library(str(source), program="Run")
    assert interpret_measurements(library, "0x80", loss_mask="0x40") == results[0]
    with pytest.raises(ValueError, match="both inline and separately"):
        interpret_measurements(library, "0x80 0x40", loss_mask="0x40")
    with pytest.raises(ValueError, match="2 measurements expected"):
        interpret_measurements(library, "0x80", loss_mask="0b1")


_TRAPPED_ION_CZ_LOSS_DEQ = """
GADGET G {
    R 0 1
    H 1
    S 1
    LOSS_ERROR(1) 0
    CZ 0 1
    H 1
    M 0 1
    READOUT M1
}
PROGRAM Run { G }
"""


@pytest.mark.parametrize("precompiled", [False, True])
def test_sample_deq_applies_compiled_loss_model_to_qdk(tmp_path, precompiled) -> None:
    from deq.cli.jit import transpile

    source = tmp_path / "trapped_ion.deq"
    source.write_text(_TRAPPED_ION_CZ_LOSS_DEQ, encoding="utf-8")
    options: dict[str, str] = {"loss_model": "trapped-ion"}
    if precompiled:
        library = tmp_path / "trapped_ion.deq.jit"
        transpile(str(source), out=str(library), jobs=1, loss_model="trapped-ion")
        options = {"jit": str(library)}

    samples = sample_cli.sample(
        str(source), program="Run", shots=40, seed=3, jobs=1, **options
    )

    # RESIDUAL_S_DAGGER undoes S on the survivor, so it measures 0 every shot.
    assert samples == ["0x00 0x80"] * 40


def test_sample_counts_measurements_after_stripping_lowercase_require(
    tmp_path,
) -> None:
    source = tmp_path / "lowercase.stim"
    source.write_text("SELECT {\nR 0\nM 0\nrequire rec[-1]\n}\n", encoding="utf-8")

    assert sample_cli.sample(str(source), shots=2, seed=3) == ["0x00"] * 2


def test_sample_expands_repeat_blocks() -> None:
    stim_text = """
R 0 1 2
REPEAT 3 {
    CX 0 1
    M 1
    TICK
}
M 0 2
"""

    samples = sample_cli._sample_stim_text(stim_text, shots=2, seed=0)

    assert len(samples) == 2
    num_measurements = 3 + 2
    assert all(
        parse_bits(sample, num_measurements) == [0] * num_measurements
        for sample in samples
    )


def test_nested_repeat_blocks_with_select_directive() -> None:
    stim_text = """
REPEAT 2 {
    SELECT {
        REPEAT 2 {
            M 0
        }
        REQUIRE rec[-1]
    }
}
"""

    expanded = sample_cli._expand_repeat_blocks(stim_text)
    samples = sample_cli._sample_stim_text(stim_text, shots=1, seed=0)

    assert expanded.count("M 0") == 4
    assert expanded.count("SELECT {") == 2
    assert expanded.count("REQUIRE rec[-1]") == 2
    assert parse_bits(samples[0], 4) == [0] * 4


def test_preselection_counts_tagged_repeated_measurements_and_ignores_comments():
    source = (
        "SELECT { # prepare\nR 0\n"
        "repeat[round #1] 2 {\nM[tag{#inside] 0\n}\n"
        "REQUIRE rec[-1] rec[-2] # same deterministic result\n}"
    )
    assert sample_cli._sample_stim_text(source, shots=2, seed=3) == ["0x00"] * 2


def test_preselection_rejects_require_after_unrecognized_instruction() -> None:
    stim_text = "SELECT {\nM 0\nNOT_A_GATE 0\nREQUIRE rec[-1]\n}\n"
    with pytest.raises(ValueError, match="after unrecognized instruction 'NOT_A_GATE 0'"):
        sample_cli._strip_preselect_directives(stim_text)
    with pytest.raises(ValueError, match="invalid Stim-format instruction"):
        sample_cli._strip_preselect_directives("!M 0\n")


def test_sample_accepts_legacy_prepare_alias() -> None:
    stim_text = "PREPARE {\nM 0\nREQUIRE rec[-1]\n}\n"

    stripped, requires = sample_cli._strip_preselect_directives(stim_text)

    assert stripped == "M 0"
    assert len(requires) == 1


@pytest.mark.parametrize(
    ("stim_text", "message"),
    [
        ("REPEAT x {", "invalid REPEAT block header"),
        ("REPEAT 0 {\n}", "REPEAT count must be at least 1"),
        ("REPEAT 2 {", "unclosed block"),
        ("}", "unexpected closing brace"),
    ],
)
def test_expand_repeat_blocks_rejects_malformed_input(
    stim_text: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        sample_cli._expand_repeat_blocks(stim_text)
