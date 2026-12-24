"""Plain ACTION blocks, selection, diagnostics, and direct copy-paste validation."""

from dataclasses import replace
from pathlib import Path
import re
import subprocess
import sys

import pytest
from paulimer import SparsePauli
from deqagram import CodeDefinition, GadgetDefinition

from deq.cli.logical_action import logical_action
from deq.circuit.parser import parse, parse_file
from deq.transpiler.jit_library_builder import build_jit_library
from deq.transpiler.loss.model_none import NoLossModel
from deq.transpiler.actions.analysis import gadget_action

QUBIT = "CODE Q [[1,1]] { LOGICAL X0 Z0 }\n"


def _parse_blocks(text):
    matches = list(
        re.finditer(
            r"^# ([^\n]+)\n(ACTION \{\n.*?^\})\n\n", text, re.MULTILINE | re.DOTALL
        )
    )
    assert "".join(match.group() for match in matches) == text
    return [{"name": match[1], "action": match[2]} for match in matches]


def _results(capsys):
    return _parse_blocks(capsys.readouterr().out)


def _run_cli(*arguments, check=True):
    return subprocess.run(
        [sys.executable, "-m", "deq", "logical-action", *arguments],
        cwd=Path(__file__).parents[2],
        capture_output=True,
        text=True,
        check=check,
    )


def test_empty_files_and_code_free_scalar_channels(tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        logical_action()
    assert exit_info.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "at least one .deq file is required\n"
    path = tmp_path / "empty.deq"
    path.write_text("GADGET G { R 0 }", encoding="utf-8")
    logical_action(str(path))
    captured = capsys.readouterr()
    assert captured.out == "# G\nACTION {\n}\n\n"
    assert captured.err == ""


def test_import_selection_explicit_files_and_case_sensitive_filter(tmp_path, capsys):
    shared = tmp_path / "shared.deq"
    shared.write_text(
        QUBIT + "GADGET Imported { INPUT Q 8 H 8 OUTPUT Q 8 }", encoding="utf-8"
    )
    root = tmp_path / "root.deq"
    root.write_text(
        """
        IMPORT "shared.deq"
        GADGET Local { INPUT Q 0 OUTPUT Q 0 }
        COMPOSE Outer { INPUT Q 0 REPEAT 2 { Imported 0 } OUTPUT Q 0 }
        PROGRAM Ignored { Local 0 }
    """,
        encoding="utf-8",
    )
    logical_action(str(root))
    local, outer = _results(capsys)
    assert [local["name"], outer["name"]] == ["Local", "Outer"]
    assert (
        local["action"]
        == outer["action"]
        == "ACTION {\n    INPUT Q 0\n    OUTPUT Q 0\n}"
    )
    logical_action(str(root), gadgets=[" Imported ", "missing"])
    assert [item["name"] for item in _results(capsys)] == ["Imported"]
    logical_action(str(root), gadgets=["Imported", " Outer ", "Imported"])
    assert [item["name"] for item in _results(capsys)] == ["Imported", "Outer"]
    logical_action(str(root), gadgets=["imported"])
    assert _results(capsys) == []
    logical_action(str(root), gadgets=[])
    assert [item["name"] for item in _results(capsys)] == ["Local", "Outer"]
    logical_action(str(shared), str(root))
    assert [item["name"] for item in _results(capsys)] == ["Imported", "Local", "Outer"]


def test_mako_and_signed_mapping(tmp_path, capsys):
    path = tmp_path / "template.deq"
    path.write_text(
        QUBIT + "GADGET G { INPUT Q ${q} S_DAG ${q} OUTPUT Q ${q} }", encoding="utf-8"
    )
    logical_action(str(path), mako=["q=1000000"], skip_mako_warning=True)
    (result,) = _results(capsys)
    document = parse(QUBIT + result["action"].replace("ACTION", "GADGET Candidate", 1))
    code, candidate = document.definitions
    assert isinstance(code, CodeDefinition) and isinstance(candidate, GadgetDefinition)
    assert gadget_action(candidate, {"Q": code}).mapping == {
        SparsePauli.x(0): -SparsePauli("Y0"),
        SparsePauli.z(0): SparsePauli.z(0),
    }


def test_measurements_and_scalar_channels_no_longer_report_internal_flows(
    tmp_path, capsys
):
    path = tmp_path / "measure.deq"
    path.write_text(
        QUBIT + """
        GADGET Measured { INPUT Q 0 M !0 READOUT M0 }
        GADGET NoPorts { R 0 }
        GADGET Missing { INPUT Unknown 0 }
        COMPOSE MissingInner { INPUT Q 0 Unknown 0 OUTPUT Q 0 }
    """,
        encoding="utf-8",
    )
    logical_action(str(path))
    captured = capsys.readouterr()
    measured, scalar = _parse_blocks(captured.out)
    assert measured["action"] == "ACTION {\n    INPUT Q 0\n    MPP !Z0\n}"
    assert scalar["action"] == "ACTION {\n}"
    assert "Missing:" in captured.err
    assert "undefined CODE 'Unknown'" in captured.err
    assert "MissingInner:" in captured.err
    assert "instruction 'Unknown'" in captured.err


def test_invalid_definition_reports_error_and_continues(tmp_path, capsys):
    path = tmp_path / "invalid.deq"
    path.write_text(
        QUBIT + """
        GADGET Bad { INPUT Q 0 OUTPUT Q 0 VIRTUAL OUT2.LX0 }
        GADGET Good { INPUT Q 0 OUTPUT Q 0 }
    """,
        encoding="utf-8",
    )
    logical_action(str(path))
    captured = capsys.readouterr()
    (good,) = _parse_blocks(captured.out)
    assert "Bad:" in captured.err
    assert "port index out of range" in captured.err
    assert good == {
        "name": "Good",
        "action": "ACTION {\n    INPUT Q 0\n    OUTPUT Q 0\n}",
    }


def test_command_is_registered_and_rejects_missing_inputs():
    completed = _run_cli(check=False)
    assert completed.returncode == 1
    assert completed.stdout == ""
    assert completed.stderr == "at least one .deq file is required\n"


def test_duplicate_definitions_report_the_parser_error_and_fail(tmp_path):
    code = (
        "CODE RepetitionCode [[3,1,1]] { LOGICAL X0*X1*X2 Z0*Z1*Z2 "
        "STABILIZER Z0*Z1 Z1*Z2 }\n"
    )
    first = tmp_path / "a.deq"
    second = tmp_path / "b.deq"
    first.write_text(code, encoding="utf-8")
    second.write_text(code, encoding="utf-8")
    completed = _run_cli(str(first), str(second), check=False)
    assert completed.returncode == 1
    assert completed.stdout == ""
    assert "Traceback" not in completed.stderr
    assert "RepetitionCode" in completed.stderr


def test_real_cli_parses_mako_and_name_options(tmp_path):
    source = tmp_path / "input.deq"
    source.write_text(
        QUBIT + """
        GADGET HGate { INPUT Q ${q} H ${q} OUTPUT Q ${q} }
        GADGET Other { INPUT Q 0 OUTPUT Q 0 }
    """,
        encoding="utf-8",
    )
    completed = _run_cli(
        str(source), "--gadgets", " HGate ", "--mako", "q=29", "--skip-mako-warning"
    )
    assert (
        completed.stdout
        == "# HGate\nACTION {\n    INPUT Q 0\n    H 0\n    OUTPUT Q 0\n}\n\n"
    )
    assert completed.stderr == ""


@pytest.mark.parametrize(
    "selection",
    [
        ["--gadgets", " Imported , Outer "],
        ["--gadgets", "Imported", "--gadgets", "Outer"],
        ["--gadgets", "Imported,Outer", "--gadgets", "Imported"],
        [],
    ],
)
def test_cli_selects_multiple_gadgets_and_composes(tmp_path, selection):
    shared = tmp_path / "shared.deq"
    shared.write_text(
        QUBIT + "GADGET Imported { INPUT Q 8 H 8 OUTPUT Q 8 }", encoding="utf-8"
    )
    root = tmp_path / "root.deq"
    root.write_text(
        """
        IMPORT "shared.deq"
        GADGET Local { INPUT Q 0 OUTPUT Q 0 }
        COMPOSE Outer { INPUT Q 0 Imported 0 OUTPUT Q 0 }
    """,
        encoding="utf-8",
    )
    results = _parse_blocks(_run_cli(str(root), *selection).stdout)
    expected = ["Imported", "Outer"] if selection else ["Local", "Outer"]
    assert [result["name"] for result in results] == expected


def test_default_action_output_can_be_pasted_into_the_original_gadget(tmp_path, capsys):
    source = QUBIT + "GADGET G { INPUT Q 8 S_DAG 8 OUTPUT Q 8 }"
    path = tmp_path / "source.deq"
    path.write_text(source, encoding="utf-8")
    logical_action(str(path))
    output = capsys.readouterr().out
    (result,) = _parse_blocks(output)
    assert output == f"# G\n{result['action']}\n\n"
    build_jit_library(parse(source + "\n" + output), loss_model=NoLossModel())
    assert path.read_text(encoding="utf-8") == source


def test_no_action_option_is_removed():
    from inspect import signature

    assert "no_action" not in signature(logical_action).parameters
    with pytest.raises(subprocess.CalledProcessError) as error:
        _run_cli("--no-action")
    assert "unrecognized arguments: --no-action" in error.value.stderr


@pytest.mark.parametrize(
    "body,reason",
    [
        ("INPUT Q 0 @SIMULATE_ONLY T 0 OUTPUT Q 0", "non-Clifford"),
        ("INPUT Q 0 OUTPUT Q 0 PROPAGATE OUT0.LZ0 FROM IN0.LX0", "frame convention"),
        ("INPUT Q 0 MPAD 0 READOUT AUTO OUTPUT Q 0", "READOUT AUTO"),
    ],
)
def test_unavailable_circuit_has_only_an_actionable_error(
    tmp_path, capsys, body, reason
):
    path = tmp_path / "source.deq"
    path.write_text(QUBIT + f"GADGET G {{ {body} }}", encoding="utf-8")
    logical_action(str(path))
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("G: ")
    assert reason in captured.err


def test_general_measured_channels_show_circuits_not_analysis(tmp_path, capsys):
    source = QUBIT + """
        GADGET Teleport {
            INPUT Q 0 R 1 CX 0 1 MX !0 READOUT M0 OUTPUT Q 1
        }
        GADGET Prep { R 0 X 0 OUTPUT Q 0 }
        GADGET Pad { INPUT Q 0 MPAD 1 READOUT M0 OUTPUT Q 0 }
    """
    path = tmp_path / "source.deq"
    path.write_text(source, encoding="utf-8")
    logical_action(str(path))
    results = _results(capsys)
    assert [result["name"] for result in results] == ["Teleport", "Prep", "Pad"]
    document = parse(source)
    for definition, result in zip(document.definitions[1:], results, strict=True):
        assert isinstance(definition, GadgetDefinition)
        assert set(result) == {"name", "action"}
        candidate = parse("GADGET Candidate {} " + result["action"]).definitions[0]
        assert isinstance(candidate, GadgetDefinition)
        build_jit_library(
            replace(
                document,
                definitions=[
                    document.definitions[0],
                    replace(definition, action=candidate.action),
                ],
            ),
            loss_model=NoLossModel(),
        )


def test_renderer_diagnostics_do_not_pollute_action_blocks_and_feedback_is_analyzed(
    tmp_path,
):
    path = tmp_path / "source.deq"
    path.write_text(
        """
        <% print("render diagnostic") %>
        CODE Q [[1,1]] { LOGICAL X0 Z0 }
        GADGET G {
            INPUT Q 0 RX 1 M 1 CX rec[-1] 0 OUTPUT Q 0
        }
    """,
        encoding="utf-8",
    )
    completed = _run_cli(str(path), "--skip-mako-warning")
    (result,) = _parse_blocks(completed.stdout)
    assert set(result) == {"name", "action"}
    assert "render diagnostic" in completed.stderr
    assert "feedback is omitted" not in completed.stderr


@pytest.mark.parametrize(
    "source",
    [
        "CODE Q [[1,1]] { LOGICAL X0 X0 } GADGET G { INPUT Q 0 OUTPUT Q 0 }",
        QUBIT + "GADGET G { INPUT Q 0 INPUT Q 0 OUTPUT Q 0 OUTPUT Q 0 }",
    ],
)
def test_shared_validation_error_matches_transpile(tmp_path, capsys, source):
    from deq.cli.jit import transpile

    path = tmp_path / "source.deq"
    path.write_text(source, encoding="utf-8")
    logical_action(str(path))
    captured = capsys.readouterr()
    assert captured.out == ""
    with pytest.raises(ValueError) as error:
        transpile(
            str(path), out=str(tmp_path / "library.deq.jit"), jobs=1, loss_model="none"
        )
    assert captured.err == f"G: {error.value}\n"


def test_invalid_mako_argument_uses_the_shared_loader_error(tmp_path, capsys):
    from deq.cli.jit import transpile

    path = tmp_path / "source.deq"
    path.write_text(QUBIT, encoding="utf-8")
    with pytest.raises(ValueError) as error:
        transpile(str(path), mako=["invalid"], jobs=1)
    with pytest.raises(SystemExit):
        logical_action(str(path), mako=["invalid"])
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == f"{error.value}\n"


@pytest.mark.parametrize("missing", ["input", "import"])
def test_missing_files_exit_with_a_diagnostic(tmp_path, capsys, missing):
    path = tmp_path / "source.deq"
    if missing == "import":
        path.write_text('IMPORT "absent.deq"\n' + QUBIT, encoding="utf-8")
    with pytest.raises(SystemExit) as exit_info:
        logical_action(str(path))
    assert exit_info.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    expected_name = "absent.deq" if missing == "import" else path.name
    assert expected_name in captured.err
    assert "Traceback" not in captured.err


def test_encoded_measurements_emit_short_copyable_mpp_actions(capsys):
    path = Path(__file__).parents[1] / "circuit/fixtures/code422.deq"
    logical_action(str(path), gadgets=["MeasureXX", "MeasureZZ"])
    results = _results(capsys)
    assert [result["name"] for result in results] == ["MeasureZZ", "MeasureXX"]
    document = parse_file(path)
    codes = [item for item in document.definitions if isinstance(item, CodeDefinition)]
    for result in results:
        name = result["name"]
        axis = "X" if name == "MeasureXX" else "Z"
        assert (
            result["action"]
            == f"ACTION {{\n    INPUT Code422 0 1\n    MPP {axis}0 {axis}1\n}}"
        )
        candidate = parse("GADGET Candidate {} " + result["action"]).definitions[0]
        gadget = next(item for item in document.definitions if item.name == name)
        assert isinstance(candidate, GadgetDefinition) and isinstance(
            gadget, GadgetDefinition
        )
        build_jit_library(
            replace(
                document, definitions=[*codes, replace(gadget, action=candidate.action)]
            ),
            loss_model=NoLossModel(),
        )


@pytest.mark.parametrize("composite", [False, True])
def test_cli_preserves_authored_circuit_structure_and_frame_choice(
    tmp_path, capsys, composite
):
    source = QUBIT + """
        GADGET Child {
            INPUT Q 0 OUTPUT Q 0
            PROPAGATE OUT0.LX0 FROM IN0.LX0 FLIP
        }
    """
    if composite:
        source += " COMPOSE G { INPUT Q 0 Child 0 OUTPUT Q 0 }"
    else:
        source = source.replace("Child", "G")
    source += " ACTION { INPUT Q 7 X 7 REPEAT 2 { H 7 } OUTPUT Q 7 }"
    path = tmp_path / "source.deq"
    path.write_text(source, encoding="utf-8")
    logical_action(str(path), gadgets=["G"])
    output = capsys.readouterr().out
    assert output == (
        "# G\nACTION {\n    INPUT Q 7\n    X 7\n"
        "    REPEAT 2 {\n        H 7\n    }\n    OUTPUT Q 7\n}\n\n"
    )
    emitted = parse(
        "GADGET Candidate {} " + _parse_blocks(output)[0]["action"]
    ).definitions[0]
    original = parse(source).definitions[-1]
    assert [str(statement) for statement in emitted.action] == [
        str(statement) for statement in original.action
    ]


def test_cli_rejects_an_invalid_authored_action_instead_of_printing_a_replacement(
    tmp_path, capsys
):
    path = tmp_path / "invalid.deq"
    path.write_text(
        QUBIT + """
        GADGET G { INPUT Q 0 OUTPUT Q 0 }
        ACTION { INPUT Q 0 M 0 OUTPUT Q 0 }
    """,
        encoding="utf-8",
    )
    logical_action(str(path))
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "G: definition validation failed" in captured.err
    assert "1 logical measurements require 1 READOUTs, got 0" in captured.err


def test_cli_infers_the_child_logical_action_not_its_raw_implementation(
    tmp_path, capsys
):
    path = tmp_path / "source.deq"
    path.write_text(
        QUBIT + """
        GADGET Child { INPUT Q 0 OUTPUT Q 0 }
        ACTION { INPUT Q 0 X 0 OUTPUT Q 0 }
        COMPOSE G { INPUT Q 0 Child 0 OUTPUT Q 0 }
    """,
        encoding="utf-8",
    )
    logical_action(str(path), gadgets=["G"])
    (result,) = _results(capsys)
    assert result["action"] == "ACTION {\n    INPUT Q 0\n    X 0\n    OUTPUT Q 0\n}"
