"""``Circuit.readouts``: one entry per measurement-record bit.

A circuit's record is not just its ``observe`` outcomes — a called
instruction's declared flags occupy positions in the same record. These tests
pin that, since counting only observations silently shifts every later
``circuit.readouts[i]`` reference.
"""

from __future__ import annotations

import pathlib
from collections.abc import MutableSequence

import pytest

import qodec
from qodec.gadgets import Flag, Outcome

EXAMPLES = pathlib.Path(__file__).resolve().parents[3] / "examples"


def _gadgets(protocol: qodec.Qodec) -> list[qodec.Gadget]:
    return [gadget for layer in protocol.layers for gadget in layer.gadgets.values()]


@pytest.fixture(scope="module")
def c4c6() -> qodec.Qodec:
    return qodec.Qodec.load(EXAMPLES / "c4c6" / "qodec.yaml")


def test_readouts_reference_existing_calls(c4c6: qodec.Qodec) -> None:
    for gadget in _gadgets(c4c6):
        call_count = len(gadget.circuit.calls())
        for readout in gadget.circuit.readouts:
            assert 0 <= readout.instruction < call_count


def test_flags_occupy_record_positions(c4c6: qodec.Qodec) -> None:
    """A called instruction's flags are bits of the record, not a side channel."""
    idle = c4c6.layers[0].gadgets["idle"].circuit.readouts
    assert len(idle) == 18
    assert sum(isinstance(readout, Flag) for readout in idle) == 6
    assert {readout.name for readout in idle if isinstance(readout, Flag)} == {"reject"}


def test_c6_controlled_x_is_one_call_with_three_c4_pairs(c4c6: qodec.Qodec) -> None:
    circuit = c4c6.layers[0].gadgets["controlled_x_all"].circuit
    (call,) = circuit.calls()
    assert call.mnemonic == "controlled_x_all"
    assert call.stripes(circuit.instruction_set) == [[0, 3], [1, 4], [2, 5]]
    assert not circuit.readouts


def test_select_keys_are_flag_names_not_positions() -> None:
    from qodec.gadgets import Circuit

    probe = qodec.Instruction("probe", flags=["reject"])
    isa = qodec.InstructionSet("example", instructions=[probe])
    assert len(Circuit(isa, "- probe: {select: [{reject: 0}]}").readouts) == 1
    with pytest.raises(ValueError, match=r"unknown flag 'flags\[0\]'"):
        _ = Circuit(isa, "- probe: {select: [{'flags[0]': 0}]}").readouts


def test_a_call_contributes_observations_then_flags(c4c6: qodec.Qodec) -> None:
    for gadget in _gadgets(c4c6):
        seen_flag: set[int] = set()
        for readout in gadget.circuit.readouts:
            if isinstance(readout, Flag):
                seen_flag.add(readout.instruction)
            else:
                assert readout.instruction not in seen_flag


def test_observation_carries_the_declared_pauli(c4c6: qodec.Qodec) -> None:
    for gadget in _gadgets(c4c6):
        for readout in gadget.circuit.readouts:
            if isinstance(readout, Outcome):
                assert readout.observable
                assert set(readout.observable) & set("XYZ")


def test_repetition3_has_no_flags() -> None:
    """The bottom layer measures but declares no flags."""
    protocol = qodec.Qodec.load(EXAMPLES / "repetition3" / "repetition3.qodec.yaml")
    readouts = [
        readout for gadget in _gadgets(protocol) for readout in gadget.circuit.readouts
    ]
    assert readouts
    assert all(isinstance(readout, Outcome) for readout in readouts)


def test_mapped_readouts_use_bound_stripes_not_declaration_count(tmp_path: pathlib.Path) -> None:
    from qodec.actions import Observe
    from qodec.gadgets import Circuit, Encoding
    from qodec.instructions import Block, BlockOperand, InstructionCall

    q = BlockOperand("q", is_variadic=True)
    measure = qodec.Instruction(
        "measure", map=True, inputs=[q], outputs=[q],
        action=[Observe(["Z_0"])], flags=["reject"],
    )
    isa = qodec.InstructionSet("example", blocks=[Block("q", 1)], instructions=[measure])
    path = tmp_path / "isa.yaml"
    isa.save(path)
    restored = qodec.InstructionSet.load(path)
    assert restored.instructions["measure"].map
    source = Circuit(restored, "- measure: {operands: [[a, 2]]}\n- measure: [[]]")
    call = source.calls()[0]
    assert call.operands == [["a", 2]]
    assert call.stripes(restored) == [["a"], [2]]
    assert source.calls()[1].stripes(restored) == []
    assert source.calls(parser=lambda text, target: [InstructionCall("measure", operands=[["a", 2]])]) == [call]
    assert source.blocks == ["a", "2"]
    assert measure.observe_count == 1
    assert [type(r) for r in source.readouts] == [Outcome, Flag, Outcome, Flag]

    encoding = Encoding(qodec.Code("one", [], ["X_0"], ["Z_0"]), support=["a"])
    gadget = qodec.Gadget(measure, source, inputs=[encoding], outputs=[encoding], readouts=[[], []])
    assert [r.is_flag for r in gadget.readouts] == [False, True]


def test_mapped_select_lists_one_pattern_per_stripe() -> None:
    from qodec.gadgets import Circuit
    from qodec.instructions import Block, BlockOperand, InstructionCall

    q = BlockOperand("q", is_variadic=True)
    measure = qodec.Instruction("measure", map=True, inputs=[q], outputs=[q], flags=["reject"])
    isa = qodec.InstructionSet("example", blocks=[Block("q", 1)], instructions=[measure])
    call = Circuit(isa, "- measure: {operands: [[a, b]], select: [[{reject: 0}, {}]]}").calls()[0]
    assert call.select == [[{"reject": 0}, {}]]
    patterns = call.select[0]
    assert isinstance(patterns, MutableSequence)
    patterns[1]["reject"] = 1
    assert call.select == [[{"reject": 0}, {"reject": 1}]]
    assert call.stripes(isa) == [["a"], ["b"]]

    for selection, error in [
        ([{"reject": 0}], "one pattern per stripe"),
        ([[{}]], "expected 2 stripe patterns, got 1"),
    ]:
        invalid = Circuit(
            isa,
            f"- measure: {{operands: [[a, b]], select: {selection!r}}}",
        )
        invalid_call = invalid.calls()[0]
        assert invalid_call.stripes(isa) == [["a"], ["b"]]
        with pytest.raises(ValueError, match=error):
            invalid.readouts
    with pytest.raises(TypeError, match="a mapping or a list of per-stripe mappings"):
        InstructionCall("measure", select=["reject"])  # type: ignore[list-item]
