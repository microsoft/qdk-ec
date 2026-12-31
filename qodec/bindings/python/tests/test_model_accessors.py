"""Derived accessors on codes, circuits, instructions, and encodings.

Covers the values Python computes rather than stores: qubit counts, the
inferred circuit format, observe counts, and the block types an encoding
carries through a load/save round trip.
"""

from __future__ import annotations

import pathlib
import json
import struct
from typing import assert_type

import pytest

import qodec
from qodec.gadgets import Wire

EXAMPLES = pathlib.Path(__file__).resolve().parents[3] / "examples"


def load_c4c6() -> qodec.Qodec:
    return qodec.Qodec.load(str(EXAMPLES / "c4c6" / "qodec.yaml"))


def test_code_reports_its_counts() -> None:
    code = qodec.Code(
        name="repetition3",
        stabilizers=["Z_0 Z_1", "Z_1 Z_2"],
        x=["X_0 X_1 X_2"],
        z=["Z_0"],
    )
    assert code.logical_count == 1
    assert code.physical_qubit_count == 3


def test_physical_qubit_count_follows_the_highest_index() -> None:
    """It is inferred from the operators, so a code whose stabilizer reaches
    qubit 7 acts on eight."""
    code = qodec.Code(
        name="c832",
        stabilizers=["X_0 X_1 X_2 X_3 X_4 X_5 X_6 X_7"],
        x=["X_0 X_1 X_2 X_3"],
        z=["Z_0 Z_4"],
    )
    assert code.physical_qubit_count == 8


@pytest.mark.parametrize("field", ["stabilizers", "x", "z"])
@pytest.mark.parametrize("operator", ["-Z_0", "+Z_0", "-", "+", "X_0\n-Z_1"])
def test_signed_code_paulis_are_rejected(field: str, operator: str, tmp_path: pathlib.Path) -> None:
    operators: dict[str, list[str]] = {"stabilizers": [], "x": [], "z": []}
    operators[field] = [operator]
    with pytest.raises(ValueError, match="code Paulis must not have a sign"):
        qodec.Code("signed", stabilizers=[*operators["stabilizers"]], x=[*operators["x"]], z=[*operators["z"]])
    source = tmp_path / "signed.code.yaml"
    source.write_text(json.dumps({"name": "signed", **operators}), encoding="utf-8")
    with pytest.raises(qodec.QodecLoadError, match="code Paulis must not have a sign"):
        qodec.Code.load(source)
    code = qodec.Code("draft", stabilizers=[], x=[], z=[])
    setattr(code, field, [operator])
    with pytest.raises(qodec.QodecSaveError, match="code Paulis must not have a sign"):
        code.save(tmp_path / "rejected.yaml")
    assert not (tmp_path / "rejected.yaml").exists()
    assert qodec.actions.Observe(["-Z_0"]).observables == ("-Z_0",)


def test_unrepresentable_code_dimension_is_rejected(tmp_path: pathlib.Path) -> None:
    maximum = (1 << (8 * struct.calcsize("P"))) - 1
    code = qodec.Code("boundary", stabilizers=[f"Z_{maximum - 1}"], x=[], z=[])
    assert code.physical_qubit_count == maximum
    with pytest.raises(ValueError, match="exceeds the supported code dimension"):
        qodec.Code("boundary", stabilizers=[f"Z_{maximum}"], x=[], z=[])
    code.stabilizers = [f"Z_{maximum}"]
    assert code.physical_qubit_count == 0
    with pytest.raises(qodec.QodecSaveError, match="exceeds the supported code dimension"):
        code.save(tmp_path / "rejected.yaml")
    assert not (tmp_path / "rejected.yaml").exists()


@pytest.mark.parametrize("field", ["stabilizers", "x", "z"])
def test_physical_qubit_count_uses_declared_pauli_indices(field: str) -> None:
    code = qodec.Code("tokens", stabilizers=[], x=["X_0"], z=["Z_0"])
    for expression, expected in [("I_7", 8), ("X_0", 1), ("Z_02", 3)]:
        setattr(code, field, [expression])
        assert code.physical_qubit_count == expected
        assert getattr(code, field) == [expression]


@pytest.mark.parametrize("invalid", ["Q_7", "outer.inner.X_9", "Z_bad"])
def test_qubit_count_ignores_malformed_tokens_but_save_rejects_them(
    invalid: str, tmp_path: pathlib.Path
) -> None:
    code = qodec.Code("tokens", stabilizers=[], x=[], z=[])
    code.stabilizers = [f"X_2 {invalid}"]
    assert code.physical_qubit_count == 3
    with pytest.raises(qodec.QodecSaveError) as error:
        code.save(tmp_path / "invalid.code.yaml")
    assert invalid in str(error.value)
    assert not (tmp_path / "invalid.code.yaml").exists()


def test_circuit_effective_format_falls_back_to_the_inferred_one() -> None:
    gadget = next(iter(load_c4c6().layers[1].gadgets.values()))
    circuit = gadget.circuit
    assert circuit.effective_format == "stim"
    circuit.format = None
    assert circuit.effective_format == "stim", "an unset tag still resolves to a format"
    circuit.format = "stim"
    assert circuit.effective_format == "stim"


def test_circuit_exposes_ordered_wires_and_block_types() -> None:
    gadget = load_c4c6().layers[1].gadgets["hadamard_all"]
    wires = gadget.circuit.outputs
    assert [wire.label for wire in wires] == ["0", "2", "1", "3"]
    declared = {block.name for block in gadget.circuit.instruction_set.blocks}
    assert all(wire.block in declared for wire in wires)


def test_operand_encodings_share_the_code_not_the_support() -> None:
    layer = load_c4c6().layers[0]
    gadget = layer.gadgets["controlled_x_all"]
    control, target = gadget.outputs
    assert_type(control, qodec.gadgets.OperandEncoding)
    assert_type(control.support, tuple[Wire, ...])
    assert isinstance(control, qodec.Code)
    assert control.physical_qubit_count == 6
    assert control.support == tuple(Wire(str(i), "c4c6_block") for i in range(3))
    assert target.support == tuple(Wire(str(i), "c4c6_block") for i in range(3, 6))
    control.description = "edited"
    assert layer.codes["c4c6_block"].description == target.description == "edited"
    with pytest.raises(AttributeError):
        setattr(control, "support", ())
    with pytest.raises(TypeError):
        getattr(qodec.gadgets, "OperandEncoding")("code", [], [], [])


def test_support_tracks_wire_edits_without_preventing_access_to_draft_codes() -> None:
    gadget = load_c4c6().layers[0].gadgets["controlled_x_all"]
    first = gadget.inputs[0]
    gadget.circuit.inputs.reverse()
    assert [w.label for w in first.support] == ["5", "4", "3"]
    gadget.circuit.inputs.pop()
    assert gadget.inputs[0].physical_qubit_count == 6
    with pytest.raises(ValueError, match="input.*operand 1"):
        _ = first.support
    assert [w.label for w in gadget.outputs[1].support] == ["3", "4", "5"]


def test_rebinding_an_operand_uses_only_its_code_and_not_the_previous_support() -> None:
    layer = load_c4c6().layers[0]
    gadget = layer.gadgets["controlled_x_all"]
    original = gadget.outputs[0]
    layer.codes["c4c6_block"] = original
    assert type(layer.codes["c4c6_block"]) is qodec.Code
    assert gadget.outputs[1].support != original.support
    other = qodec.Gadget(
        gadget.implements,
        qodec.gadgets.Circuit(gadget.circuit.instruction_set, "", outputs=["a", "b", "c", "d", "e", "f"]),
        outputs=gadget.outputs,
    )
    layer.codes["c4c6_block"] = qodec.Code("other", [], ["X_0"], ["Z_0"])
    with pytest.raises(ValueError, match="no longer bound"):
        _ = original.support
    assert [w.label for w in other.outputs[0].support] == ["a", "b", "c"]


def test_circuit_accepts_shorthand_and_typed_wires_on_construction() -> None:
    single = qodec.InstructionSet("single", blocks=[qodec.instructions.Block("qubit", 1)])
    circuit = qodec.gadgets.Circuit(single, "", format="stim", inputs=["0", "2", "1"])
    assert_type(circuit.inputs[0], Wire)
    assert isinstance(circuit.inputs[0], Wire)
    assert circuit.inputs == [("0", "qubit"), ("2", "qubit"), ("1", "qubit")]
    multi = qodec.InstructionSet("multi", blocks=[qodec.instructions.Block("q", 1), qodec.instructions.Block("r", 1)])
    typed = qodec.gadgets.Circuit(multi, "", format="stim", inputs=[{"0": "q"}, {"2": "r"}])
    assert typed.inputs == [Wire(label="0", block="q"), Wire(label="2", block="r")]
    assert dict(typed.inputs) == {"0": "q", "2": "r"}


def test_empty_wire_label_is_one_wire_and_must_be_unique_per_side() -> None:
    target = qodec.InstructionSet("physical", blocks=[qodec.instructions.Block("", 1)])
    circuit = qodec.gadgets.Circuit(target, "", inputs=[""], outputs={"": ""})
    assert circuit.inputs == circuit.outputs == [Wire("", "")]
    with pytest.raises(ValueError, match="duplicate circuit wire label"):
        circuit.inputs.append(Wire("", ""))
    assert circuit.inputs == [Wire("", "")]


def test_manifest_filename_defaults_for_a_constructed_qodec() -> None:
    assert qodec.Qodec(layers=[]).manifest_filename == "qodec.yaml"
