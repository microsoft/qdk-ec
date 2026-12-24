"""Tests for friendly error messages from CODE/port validation.

These messages exist to help users locate authoring mistakes in
``.deq`` files (e.g. ``CODE Foo[[1,1,1]]`` whose stabilizers actually
reference qubit indices 1 and 2). Without them, the underlying
problems surface as deep ``IndexError`` / ``KeyError`` exceptions
from the JIT transpiler that give no hint at the offending CODE,
operator, or GADGET.
"""

import dataclasses

import pytest
from paulimer import SparsePauli

from deqagram import (
    CodeDefinition,
    ComposeDefinition,
    GadgetDefinition,
    PauliProduct,
    PauliTerm,
)
from deq.circuit.parser import parse
from deq.transpiler.actions.analysis import compose_action, gadget_action
from deq.transpiler.actions.synthesis import synthesize_action_circuit
from deq.transpiler.code_validation import (
    MissingDefinitionError,
    _pauli_products_commute,
    port_code,
    validate_code,
    validate_gadget_ports,
)
from deq.transpiler.jit_library_builder import build_jit_library, build_jit_program
from deq.transpiler.loss.model_none import NoLossModel


class TestQubitIndexRangeValidation:
    """``validate_code`` rejects stabilizer/logical qubit indices >= n."""

    def test_stabilizer_index_out_of_range_message(self) -> None:
        source = """
        CODE RepetitionCode[[1,1,1]] {
            LOGICAL X0 Z0
            STABILIZER Z0*Z1 Z1*Z2
        }
        """
        qfile = parse(source)
        code = qfile.definitions[0]
        with pytest.raises(ValueError) as exc:
            validate_code(code)
        msg = str(exc.value)
        assert "RepetitionCode" in msg
        assert "STABILIZER" in msg
        assert "out of range" in msg
        assert "[0, 1)" in msg
        assert "n >= 3" in msg

    def test_logical_index_out_of_range_message(self) -> None:
        source = """
        CODE WrongN[[1,1,1]] {
            LOGICAL X0*X1*X2 Z0
        }
        """
        qfile = parse(source)
        code = qfile.definitions[0]
        with pytest.raises(ValueError) as exc:
            validate_code(code)
        msg = str(exc.value)
        assert "WrongN" in msg
        assert "LOGICAL X0" in msg
        assert "out of range" in msg
        assert "n >= 3" in msg

    def test_qubit_index_range_check_raised_via_build_jit_library(self) -> None:
        source = """
        CODE RepetitionCode[[1,1,1]] {
            LOGICAL X0*X1*X2 Z0
            STABILIZER Z0*Z1 Z1*Z2
        }
        """
        qfile = parse(source)
        with pytest.raises(ValueError, match="out of range"):
            build_jit_library(qfile)

    def test_in_range_indices_pass(self) -> None:
        source = """
        CODE RepetitionCode[[3,1,1]] {
            LOGICAL X0*X1*X2 Z0
            STABILIZER Z0*Z1 Z1*Z2
        }
        """
        qfile = parse(source)
        code = qfile.definitions[0]
        validate_code(code)

    def test_error_message_mentions_source_line(self) -> None:
        source = "\n\n\nCODE Tiny[[1,1,1]] {\n    LOGICAL X0 Z0\n    STABILIZER Z0*Z3\n}\n"
        qfile = parse(source)
        code = qfile.definitions[0]
        with pytest.raises(ValueError) as exc:
            validate_code(code)
        msg = str(exc.value)
        assert "line" in msg


class TestUnknownPortCodeName:
    """``_validate_port_qubit_count`` reports a friendly error for unknown CODE."""

    def test_unknown_input_port_lists_known_codes(self) -> None:
        source = """
        CODE Real[[1,1,1]] {
            LOGICAL X0 Z0
        }
        GADGET G {
            INPUT Trivial 0
            OUTPUT Real 0
        }
        """
        qfile = parse(source)
        with pytest.raises(ValueError) as exc:
            build_jit_library(qfile)
        msg = str(exc.value)
        assert "INPUT" in msg
        assert "GADGET 'G'" in msg
        assert "'Trivial'" in msg
        assert "Known CODE names" in msg
        assert "'Real'" in msg

    def test_unknown_output_port_message(self) -> None:
        source = """
        CODE Real[[1,1,1]] {
            LOGICAL X0 Z0
        }
        GADGET G {
            INPUT Real 0
            OUTPUT Missing 0
        }
        """
        qfile = parse(source)
        with pytest.raises(ValueError) as exc:
            build_jit_library(qfile)
        msg = str(exc.value)
        assert "OUTPUT" in msg
        assert "'Missing'" in msg
        assert "Known CODE names" in msg


class TestCommutationValidation:
    """``validate_code`` names the first pair that fails to commute."""

    def test_names_first_anticommuting_stabilizer_pair(self) -> None:
        source = """
        CODE Clash[[3,1,1]] {
            LOGICAL X0*X1*X2 Z0
            STABILIZER Z0*Z1 Z1*Z2 X2 X0
        }
        """
        code = parse(source).definitions[0]
        with pytest.raises(ValueError) as exc:
            validate_code(code)
        assert str(exc.value) == (
            f"CODE Clash: stabilizers {code.stabilizers[0]} and "
            f"{code.stabilizers[3]} do not commute"
        )

    def test_names_first_anticommuting_logical(self) -> None:
        source = """
        CODE Clash[[3,1,1]] {
            LOGICAL X0*X1*X2 Z0
            STABILIZER X0*X1
        }
        """
        code = parse(source).definitions[0]
        with pytest.raises(ValueError) as exc:
            validate_code(code)
        assert str(exc.value) == (
            f"CODE Clash: stabilizer {code.stabilizers[0]} does not commute "
            f"with logical[0].Z ({code.logicals[0].z_operator})"
        )


class TestPauliProductsCommute:
    """``_pauli_products_commute`` reduces repeated indices before comparing."""

    def test_repeated_index_is_reduced(self) -> None:
        """``X0*Z0`` equals ``-iY0`` and so commutes with ``Y0``.

        The dict-based implementation kept only the last term at each index,
        dropping ``X0`` and comparing ``Z0`` with ``Y0``, wrongly reporting
        anticommutation.
        """
        x0_z0 = PauliProduct(terms=(PauliTerm("X", 0), PauliTerm("Z", 0)))
        y0 = PauliProduct(terms=(PauliTerm("Y", 0),))
        assert _pauli_products_commute(x0_z0, y0)

    def test_disjoint_and_single_qubit_cases_unchanged(self) -> None:
        """Products on distinct qubits and single-qubit pairs are unaffected."""
        z0_z1 = PauliProduct(terms=(PauliTerm("Z", 0), PauliTerm("Z", 1)))
        x0_x1 = PauliProduct(terms=(PauliTerm("X", 0), PauliTerm("X", 1)))
        assert _pauli_products_commute(z0_z1, x0_x1)

        x0 = PauliProduct(terms=(PauliTerm("X", 0),))
        z0 = PauliProduct(terms=(PauliTerm("Z", 0),))
        assert not _pauli_products_commute(x0, z0)


def _definitions(source):
    document = parse(source)
    return document, {
        kind: {
            item.name: item for item in document.definitions if isinstance(item, kind)
        }
        for kind in (CodeDefinition, GadgetDefinition, ComposeDefinition)
    }


@pytest.mark.parametrize(
    "source,message",
    [
        (
            "CODE Q [[1,1]] { LOGICAL X0 X0 } GADGET G { INPUT Q 0 OUTPUT Q 0 }",
            "must anticommute",
        ),
        (
            "CODE Q [[1,1]] { LOGICAL X1 Z1 } GADGET G { INPUT Q 0 OUTPUT Q 0 }",
            "out of range",
        ),
        (
            "CODE Q [[1,1]] { LOGICAL X0*Z0 Z0 } GADGET G { INPUT Q 0 OUTPUT Q 0 }",
            "duplicate physical index 0 in LOGICAL X0",
        ),
        (
            "CODE Q [[2,1]] { LOGICAL X0 Z0 STABILIZER X1 Z1 } GADGET G { INPUT Q 0 1 OUTPUT Q 0 1 }",
            "do not commute",
        ),
        (
            "CODE Q [[2,1]] { LOGICAL X0 Z0 } GADGET G { INPUT Q 0 OUTPUT Q 0 }",
            "has n=2",
        ),
        (
            "CODE Q [[1,1]] { LOGICAL X0 Z0 } GADGET G { INPUT Q 0 INPUT Q 0 OUTPUT Q 0 OUTPUT Q 1 }",
            "disjoint physical labels",
        ),
        (
            "CODE Q [[1,1]] { LOGICAL X0 Z0 } GADGET G { INPUT Q 0 INPUT Q 1 OUTPUT Q 0 OUTPUT Q 0 }",
            "disjoint physical labels",
        ),
        (
            "CODE Q [[2,1]] { LOGICAL X0 Z0 } GADGET G { INPUT Q 0 0 OUTPUT Q 0 1 }",
            "disjoint physical labels",
        ),
        (
            "CODE Q [[1,1]] { LOGICAL X0 Z0 } GADGET G { INPUT Unknown 0 OUTPUT Q 0 }",
            "undefined CODE",
        ),
    ],
)
def test_compiler_and_inspector_share_sanity_checks(source, message):
    document, definitions = _definitions(source)
    codes = definitions[CodeDefinition]
    gadget = definitions[GadgetDefinition]["G"]
    diagnostics = []
    for build in (
        lambda: build_jit_library(document, loss_model=NoLossModel()),
        lambda: build_jit_program(document),
        lambda: gadget_action(gadget, codes),
        lambda: synthesize_action_circuit(gadget, codes, {gadget.name: gadget}, {}),
    ):
        with pytest.raises(ValueError, match=message) as error:
            build()
        diagnostics.append(str(error.value))
    assert len(set(diagnostics)) == 1


def test_negative_code_qubit_index_is_rejected():
    code = parse("CODE Q [[1,1]] { LOGICAL X0 Z0 }").definitions[0]
    assert isinstance(code, CodeDefinition)
    code.logicals[0] = dataclasses.replace(
        code.logicals[0], x_operator=PauliProduct(terms=(PauliTerm("X", -1),))
    )
    with pytest.raises(ValueError, match="LOGICAL X0 .* negative qubit index -1"):
        validate_code(code)


def test_identity_terms_do_not_clear_repeated_indices():
    gadget = "GADGET G { INPUT Q 0 OUTPUT Q 0 }"
    plain = parse(f"CODE Q [[1,1]] {{ LOGICAL X0 Z0 }} {gadget}")
    padded, definitions = _definitions(f"CODE Q [[1,1]] {{ LOGICAL X0*I0 Z0 }} {gadget}")
    action = gadget_action(definitions[GadgetDefinition]["G"], definitions[CodeDefinition])
    assert action.mapping == {
        SparsePauli.x(0): SparsePauli.x(0),
        SparsePauli.z(0): SparsePauli.z(0),
    }
    assert (
        build_jit_library(padded, loss_model=NoLossModel()).gadget_types
        == build_jit_library(plain, loss_model=NoLossModel()).gadget_types
    )


def test_negative_physical_port_labels_are_rejected_by_all_consumers():
    document, definitions = _definitions(
        "CODE Q [[1,1]] { LOGICAL X0 Z0 } GADGET G { INPUT Q 0 OUTPUT Q 0 }"
    )
    codes = definitions[CodeDefinition]
    gadget = definitions[GadgetDefinition]["G"]
    gadget.input_ports[0].qubit_indices[0] = -1
    for build in (
        lambda: build_jit_library(document, loss_model=NoLossModel()),
        lambda: build_jit_program(document),
        lambda: gadget_action(gadget, codes),
        lambda: synthesize_action_circuit(gadget, codes, {gadget.name: gadget}, {}),
    ):
        with pytest.raises(ValueError, match="physical qubit labels must be nonnegative"):
            build()


@pytest.mark.parametrize(
    "codes,port,known",
    [
        ({}, "INPUT Missing 0", "(none)"),
        ({"Zeta": None, "Alpha": None}, "OUTPUT Missing 0", "'Alpha', 'Zeta'"),
    ],
)
def test_missing_port_code_names_the_port_and_known_codes(codes, port, known):
    gadget = parse(f"GADGET G {{ {port} }}").definitions[0]
    assert isinstance(gadget, GadgetDefinition)
    (declared,) = gadget.input_ports or gadget.output_ports
    with pytest.raises(MissingDefinitionError) as error:
        port_code(declared, codes, "GADGET 'G'")
    kind = port.split()[0]
    assert str(error.value) == (
        f"{kind} port in GADGET 'G' references undefined CODE 'Missing'. "
        f"Known CODE names: {known}.\n"
        "  Hint: define a 'CODE Missing [[n,k,d]] { ... }' block, "
        f"or change the {kind} port to reference an existing code."
    )


@pytest.mark.parametrize(
    "ports,message",
    [
        ("INPUT Q 0 INPUT Q 0 OUTPUT Q 0 OUTPUT Q 1", "INPUT ports .* disjoint"),
        ("INPUT Q 0 INPUT Q 1 OUTPUT Q 0 OUTPUT Q 0", "OUTPUT ports .* disjoint"),
        ("INPUT P 0 0 OUTPUT P 0 1", "INPUT ports .* disjoint"),
        ("INPUT P 0 1 OUTPUT P 1 1", "OUTPUT ports .* disjoint"),
        ("INPUT P 0 OUTPUT P 0 1", "INPUT port 'P' in GADGET 'G' declares 1 qubit"),
        ("INPUT P 0 1 OUTPUT P 0 1 2", "OUTPUT port 'P' .* declares 3 qubit"),
    ],
)
def test_gadget_ports_need_disjoint_physical_labels(ports, message):
    _, definitions = _definitions(
        "CODE Q [[1,1]] { LOGICAL X0 Z0 } "
        "CODE P [[2,1]] { LOGICAL X0 Z0 } "
        f"GADGET G {{ {ports} }}"
    )
    codes = definitions[CodeDefinition]
    with pytest.raises(ValueError, match=message):
        validate_gadget_ports(definitions[GadgetDefinition]["G"], codes)


def test_input_and_output_ports_may_share_nonnegative_labels():
    _, definitions = _definitions(
        "CODE Q [[1,1]] { LOGICAL X0 Z0 } "
        "CODE P [[2,1]] { LOGICAL X0 Z0 } "
        "GADGET G { INPUT Q 0 INPUT P 1 2 OUTPUT Q 0 OUTPUT P 2 1 }"
    )
    gadget = definitions[GadgetDefinition]["G"]
    codes = definitions[CodeDefinition]
    validate_gadget_ports(gadget, codes)
    for ports in (gadget.input_ports, gadget.output_ports):
        label = ports[1].qubit_indices[1]
        ports[1].qubit_indices[1] = -1
        with pytest.raises(ValueError, match="labels must be nonnegative"):
            validate_gadget_ports(gadget, codes)
        ports[1].qubit_indices[1] = label
    validate_gadget_ports(gadget, codes)


def test_native_composition_validates_internal_code_algebra():
    _, definitions = _definitions('''
        CODE Good [[1,1]] { LOGICAL X0 Z0 }
        CODE Bad [[1,1]] { LOGICAL X0 X0 }
        GADGET Encode { INPUT Good 0 OUTPUT Bad 0 }
        GADGET Decode { INPUT Bad 0 OUTPUT Good 0 }
        COMPOSE G { INPUT Good 0 Encode 0 Decode 0 OUTPUT Good 0 }
    ''')
    composes = definitions[ComposeDefinition]
    with pytest.raises(ValueError, match="CODE Bad.*must anticommute"):
        compose_action(
            composes["G"],
            definitions[CodeDefinition],
            definitions[GadgetDefinition],
            composes,
        )


@pytest.mark.parametrize("stabilizers", ["X0*X1 Y0*Y1 Z0*Z1", "Z0*Z1 Y0*Y1 X0*X1"])
def test_stabilizer_observables_can_have_odd_redundancy(stabilizers):
    from deq.transpiler.jit_transpiler import derive_checks_auto

    document = parse(f"""
        CODE Redundant [[2,0]] {{ STABILIZER {stabilizers} }}
        GADGET G {{ INPUT Redundant 0 1 OUTPUT Redundant 0 1 }}
    """)
    code, gadget = document.definitions
    assert isinstance(code, CodeDefinition) and isinstance(gadget, GadgetDefinition)
    validate_code(code)
    build_jit_library(document, loss_model=NoLossModel())
    build_jit_program(document)
    checks, count = derive_checks_auto(gadget, {code.name: code})
    assert count == 6
    assert any(parity for _, parity in checks)


def test_consistent_redundant_stabilizers_still_validate():
    code = parse(
        "CODE Valid [[3,0]] { STABILIZER Z0*Z1 Z1*Z2 Z0*Z2 Z0*Z1 }"
    ).definitions[0]
    assert isinstance(code, CodeDefinition)
    validate_code(code)
