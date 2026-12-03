"""Tests for friendly error messages from CODE/port validation.

These messages exist to help users locate authoring mistakes in
``.deq`` files (e.g. ``CODE Foo[[1,1,1]]`` whose stabilizers actually
reference qubit indices 1 and 2). Without them, the underlying
problems surface as deep ``IndexError`` / ``KeyError`` exceptions
from the JIT transpiler that give no hint at the offending CODE,
operator, or GADGET.
"""

import pytest

from deqagram import CodeDefinition, GadgetDefinition, PauliProduct, PauliTerm
from deq.circuit.parser import parse
from deq.transpiler.code_validation import _pauli_products_commute, validate_code
from deq.transpiler.jit_library_builder import build_jit_library, build_jit_program
from deq.transpiler.actions.analysis import gadget_action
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
        source = (
            "\n\n\nCODE Tiny[[1,1,1]] {\n    LOGICAL X0 Z0\n    STABILIZER Z0*Z3\n}\n"
        )
        qfile = parse(source)
        code = qfile.definitions[0]
        with pytest.raises(ValueError) as exc:
            validate_code(code)
        msg = str(exc.value)
        assert "line" in msg


class TestUnknownPortCodeName:
    """Shared port validation reports a friendly error for unknown CODE."""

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
            "CODE Q [[1,1]] { LOGICAL X0*X0*X0 Z0 } GADGET G { INPUT Q 0 OUTPUT Q 0 }",
            "duplicate physical index",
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
    document = parse(source)
    codes = {
        item.name: item
        for item in document.definitions
        if isinstance(item, CodeDefinition)
    }
    gadget = next(
        item for item in document.definitions if isinstance(item, GadgetDefinition)
    )
    diagnostics = []
    for build in (
        lambda: build_jit_library(document, loss_model=NoLossModel()),
        lambda: build_jit_program(document),
        lambda: gadget_action(gadget, codes),
    ):
        with pytest.raises(ValueError, match=message) as error:
            build()
        diagnostics.append(str(error.value))
    assert diagnostics[0] == diagnostics[1] == diagnostics[2]


def test_negative_physical_port_labels_are_rejected_by_all_consumers():
    document = parse(
        "CODE Q [[1,1]] { LOGICAL X0 Z0 } GADGET G { INPUT Q 0 OUTPUT Q 0 }"
    )
    code, gadget = document.definitions
    assert isinstance(code, CodeDefinition)
    assert isinstance(gadget, GadgetDefinition)
    gadget.input_ports[0].qubit_indices[0] = -1
    for build in (
        lambda: build_jit_library(document, loss_model=NoLossModel()),
        lambda: build_jit_program(document),
        lambda: gadget_action(gadget, {code.name: code}),
    ):
        with pytest.raises(
            ValueError, match="physical qubit labels must be nonnegative"
        ):
            build()


def test_native_composition_validates_internal_code_algebra():
    from deqagram import ComposeDefinition
    from deq.transpiler.actions.analysis import compose_action

    document = parse("""
        CODE Good [[1,1]] { LOGICAL X0 Z0 }
        CODE Bad [[1,1]] { LOGICAL X0 X0 }
        GADGET Encode { INPUT Good 0 OUTPUT Bad 0 }
        GADGET Decode { INPUT Bad 0 OUTPUT Good 0 }
        COMPOSE G { INPUT Good 0 Encode 0 Decode 0 OUTPUT Good 0 }
    """)
    codes = {
        item.name: item
        for item in document.definitions
        if isinstance(item, CodeDefinition)
    }
    gadgets = {
        item.name: item
        for item in document.definitions
        if isinstance(item, GadgetDefinition)
    }
    composes = {
        item.name: item
        for item in document.definitions
        if isinstance(item, ComposeDefinition)
    }
    with pytest.raises(ValueError, match="CODE Bad.*must anticommute"):
        compose_action(composes["G"], codes, gadgets, composes)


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
