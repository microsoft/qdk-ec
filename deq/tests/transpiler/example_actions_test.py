"""Clifford examples with logical interfaces declare contracts."""

from dataclasses import replace
from html import unescape
from pathlib import Path
import re

import pytest
from deqagram import (
    CodeDefinition,
    GadgetDefinition,
    Instruction,
    PropagateStatement,
    ReadoutStatement,
)

from deq.circuit.parser import parse_file, render_and_parse_file
from deq.transpiler.circuits.lowering import flatten_body
from deq.transpiler.jit_library_builder import build_jit_library
from deq.transpiler.loss.model_none import NoLossModel
from deq.transpiler.circuits.metadata import NON_CLIFFORD_INSTRUCTIONS, NOISE_INSTRUCTIONS_ALL

DOCUMENTS = Path(__file__).parents[2] / "documents"
INFERENCE_LESSONS = {
    "tutorial/examples/compose-repropagate/01_teleport_logical.deq",
    "tutorial/examples/lattice-surgery/01_mzz_before_conditional.deq",
    "tutorial/examples/lattice-surgery/02_ls_merge_multi_round.deq",
}


def _examples() -> list[Path]:
    result = []
    for root in (DOCUMENTS / "examples", DOCUMENTS / "tutorial/examples"):
        for path in root.rglob("*.deq"):
            if (
                path.name.startswith("snippet_")
                or path.name.endswith((".annotated.deq", ".noisy.deq"))
                or path.relative_to(DOCUMENTS).as_posix() in INFERENCE_LESSONS
            ):
                continue
            if re.search(r"(?m)^GADGET ", path.read_text(encoding="utf-8")):
                result.append(path)
    return sorted(result)


@pytest.mark.parametrize(
    "path", _examples(), ids=lambda path: path.relative_to(DOCUMENTS).as_posix()
)
def test_public_example_actions(path: Path) -> None:
    document = render_and_parse_file(path, mako_defs={})
    if path.name == "manual_idle.deq":
        declarations = parse_file(path.parent / "01_prepare_measure.deq")
        document.definitions[:0] = [
            item
            for item in declarations.definitions
            if isinstance(item, CodeDefinition)
        ]
    for definition in document.definitions:
        if not isinstance(definition, GadgetDefinition):
            continue
        non_clifford = any(
            isinstance(statement, Instruction)
            and statement.name.upper() in NON_CLIFFORD_INSTRUCTIONS
            for for_simulate in (False, True)
            for statement in flatten_body(definition.body, for_simulate=for_simulate)
        )
        is_proxy = any(
            decorator.name == "CLIFFORD_PROXY" for decorator in definition.decorators
        )
        if non_clifford and is_proxy:
            assert (
                definition.action is not None or not definition.output_ports
            ), f"{path}: {definition.name} needs ACTION"
        elif non_clifford:
            assert (
                definition.action is None
            ), f"{path}: {definition.name} cannot use ACTION"
            if definition.output_ports:
                assert any(
                    isinstance(statement, PropagateStatement)
                    for statement in definition.body
                ), f"{path}: {definition.name} needs explicit propagation"
        elif (
            definition.input_ports
            or definition.output_ports
            or any(
                isinstance(statement, ReadoutStatement)
                for statement in flatten_body(definition.body)
            )
        ):
            assert (
                definition.action is not None
            ), f"{path}: {definition.name} needs ACTION"
        if path.parent.name == "beryllium_code":
            # The large hardware schedules need an ideal-channel audit, not a noise benchmark.
            definition.body = [
                (
                    replace(statement, arguments=[])
                    if isinstance(statement, Instruction)
                    else statement
                )
                for statement in flatten_body(definition.body)
                if not isinstance(statement, Instruction)
                or statement.name not in NOISE_INSTRUCTIONS_ALL
            ]
    build_jit_library(document, loss_model=NoLossModel())


@pytest.mark.parametrize("distance", [3, 5, 7])
@pytest.mark.parametrize("replenish", ["0", "1"])
def test_loss_replenishment_contract(distance: int, replenish: str) -> None:
    path = DOCUMENTS / "tutorial/examples/loss-simulation/repetition_code.deq"
    document = render_and_parse_file(
        path, mako_defs={"d": str(distance), "replenish": replenish}
    )
    build_jit_library(document, loss_model=NoLossModel())


@pytest.mark.filterwarnings("error::UserWarning")
def test_private_postselection_example() -> None:
    text = (DOCUMENTS / "tutorial/chapters/compose-gadgets.md").read_text(
        encoding="utf-8"
    )
    block = next(
        match.group(1)
        for match in re.finditer(r"^```deq\n(.*?)^```", text, re.MULTILINE | re.DOTALL)
        if "GADGET FilterZero" in match.group(1)
    )
    from deq.circuit.parser import parse
    from deq.cli.strip_tags import strip_jit_library
    from deq.transpiler.jit_annotate import annotate
    from deq.transpiler.jit_library_builder import build_jit_program
    from deqagram import ComposeDefinition, PreselectStatement

    document = parse(block)
    definitions = {definition.name: definition for definition in document.definitions}
    preparation = definitions["PrepareZero"]
    filtering = definitions["FilterZero"]
    factory = definitions["PrepareFilteredZero"]
    assert isinstance(preparation, GadgetDefinition)
    assert isinstance(filtering, GadgetDefinition)
    assert isinstance(factory, ComposeDefinition)
    assert preparation.action is not None
    assert not preparation.input_ports
    assert [
        statement.name
        for statement in preparation.body
        if isinstance(statement, Instruction)
    ] == ["R"]
    assert filtering.action is None
    assert len(filtering.input_ports) == len(filtering.output_ports) == 1
    assert [
        statement.name
        for statement in filtering.body
        if isinstance(statement, Instruction)
    ] == ["M"]
    assert any(
        isinstance(statement, PreselectStatement) for statement in filtering.body
    )
    assert factory.action is not None
    assert not factory.input_ports
    assert [
        statement.name
        for statement in factory.body
        if isinstance(statement, Instruction)
    ] == ["PrepareZero", "FilterZero"]
    library = build_jit_library(document, loss_model=NoLossModel())
    for compiled in (library, build_jit_program(document)):
        assert [gadget.base.name for gadget in compiled.gadget_types] == [
            "PrepareZero",
            "PrepareFilteredZero",
        ]
    restored = build_jit_library(
        parse(annotate(document, loss_model=NoLossModel())), loss_model=NoLossModel()
    )
    assert strip_jit_library(library)[0] == strip_jit_library(restored)[0]


@pytest.mark.parametrize(
    "relative,name,readouts",
    [
        ("compose-repropagate/02_teleport_action.deq", "Teleport", 1),
        ("conditional-correction/01_teleport_action.deq", "TeleportAction", 2),
    ],
)
def test_composite_action_tutorials(relative, name, readouts):
    document = render_and_parse_file(
        DOCUMENTS / "tutorial/examples" / relative, mako_defs={}
    )
    library = build_jit_library(document, loss_model=NoLossModel())
    gadget = next(g for g in library.gadget_types if g.base.name == name)
    assert len(gadget.base.readouts) == readouts


def test_readme_quick_start_declares_actions() -> None:
    from deq.circuit.parser import parse

    text = (DOCUMENTS.parent / "README.md").read_text(encoding="utf-8")
    match = re.search(r"<pre\b.*?</pre>", text, re.DOTALL)
    assert match is not None
    source = unescape(re.sub(r"<[^>]*>", "", match.group()))
    document = parse(source)
    gadgets = [
        item for item in document.definitions if isinstance(item, GadgetDefinition)
    ]
    assert len(gadgets) == 3
    assert all(gadget.action is not None for gadget in gadgets)
    build_jit_library(document, loss_model=NoLossModel())


def test_floquet_green_basis_change() -> None:
    from paulimer import SparsePauli
    from deq.transpiler.circuits.metadata import pauli_product_as_sparse

    document = render_and_parse_file(
        DOCUMENTS / "tutorial/examples/floquet/floquet.deq", mako_defs={"p": "0"}
    )
    green = next(
        definition
        for definition in document.definitions
        if isinstance(definition, CodeDefinition) and definition.name == "HoneycombG"
    )
    old_x0 = SparsePauli("Y1 Y3 Y6 Y7")
    old_z0 = SparsePauli("X1 X2 X3 X4 Z6 Z11")
    old_x1 = SparsePauli("Y0 Y1 Y6 Y9")
    old_z1 = SparsePauli("X1 X2 X7 X8")
    actual = [
        pauli_product_as_sparse(operator, green.n)
        for logical in green.logicals
        for operator in (logical.x_operator, logical.z_operator)
    ]
    assert actual == [old_x0, old_z0 * old_z1, old_x0 * old_x1, old_z1]


def test_floquet_three_and_six_round_logical_actions() -> None:
    document = render_and_parse_file(
        DOCUMENTS / "tutorial/examples/floquet/floquet.deq", mako_defs={"p": "0"}
    )
    library = build_jit_library(document, loss_model=NoLossModel())
    identity = {(index, index) for index in range(4)}
    h_swap = {(0, 3), (1, 2), (2, 1), (3, 0)}
    expected = {
        "RoundRed": identity,
        "RoundGreen": h_swap,
        "RoundBlue": identity,
        "HalfSyndrome": h_swap,
        "Syndrome": identity,
    }
    for gadget in library.gadget_types:
        if gadget.base.name in expected:
            propagation = gadget.base.correction_propagation
            actual = {
                (row, column)
                for row, column in zip(propagation.i, propagation.j)
                if row < 4 and column < 4
            }
            assert actual == expected.pop(gadget.base.name)
    assert not expected
