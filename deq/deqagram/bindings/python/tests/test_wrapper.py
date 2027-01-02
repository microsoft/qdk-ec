"""Tests for deqagram's Python API: ``parse`` returns the dataclasses ``deqagram`` exports."""

from __future__ import annotations

import math
from decimal import Decimal

import pytest

import deqagram

_SOURCE = """
IMPORT "other.deq"

CODE RepetitionCode [[3,1,1]] {
LOGICAL X0*X1*X2 Z0*Z1*Z2
STABILIZER Z0*Z1 Z1*Z2
}

GADGET PrepareZ {
@GTYPE(1)
R 0 1 2
REPEAT 2 {
@DEEP
X_ERROR(0.03) 0 1 2
}
INPUT RepetitionCode 0 1 2
CHECK rec[-1] rec[-2] FLIP
}

PROGRAM Sim {
PrepareZ 0
ASSERT_EQ rec[-1] 0
}
"""


def test_file_shape() -> None:
    file = deqagram.parse(_SOURCE)
    assert file.imports == [deqagram.ImportStatement("other.deq")]
    assert [type(d) for d in file.definitions] == [
        deqagram.CodeDefinition,
        deqagram.GadgetDefinition,
        deqagram.ProgramDefinition,
    ]
    assert [d.source_line for d in file.definitions] == [4, 9, 20]


def test_readout_auto_is_distinct_from_constant_parity() -> None:
    gadget = deqagram.parse("GADGET G { READOUT AUTO READOUT _ READOUT _ FLIP }").definitions[0]
    assert gadget.body == [
        deqagram.ReadoutStatement(auto=True),
        deqagram.ReadoutStatement(),
        deqagram.ReadoutStatement(flip=True),
    ]


def test_action_is_separate_from_physical_body() -> None:
    gadget = deqagram.parse("""
GADGET Prep { R 0 1 2 OUTPUT Code 0 1 2 } ACTION {
    R 0
    OUTPUT Code 0
}
""").definitions[0]
    assert isinstance(gadget, deqagram.GadgetDefinition)
    assert len(gadget.body) == 2
    assert gadget.action is not None
    assert [str(statement) for statement in gadget.action] == ["R 0", "OUTPUT Code 0"]
    assert gadget.action[0].source_line == 3
    assert deqagram.parse("GADGET G {}").definitions[0].action is None
    assert deqagram.parse("GADGET G {} ACTION {}").definitions[0].action == []


def test_compose_action_is_separate_from_applications() -> None:
    compose = deqagram.parse("""
COMPOSE C { INPUT Code 0 Move 0 OUTPUT Code 0 } ACTION {
    INPUT Code 0
    R 1
    MX 1
    OUTPUT Code 0
}
""").definitions[0]
    assert isinstance(compose, deqagram.ComposeDefinition)
    assert len(compose.body) == 3
    assert compose.action is not None
    assert [str(statement) for statement in compose.action] == [
        "INPUT Code 0", "R 1", "MX 1", "OUTPUT Code 0",
    ]
    assert compose.action[0].source_line == 3
    assert deqagram.parse("COMPOSE C {}").definitions[0].action is None
    assert deqagram.parse("COMPOSE C {} ACTION {}").definitions[0].action == []


def test_code_fields() -> None:
    code = deqagram.parse(_SOURCE).definitions[0]
    assert (code.name, code.n, code.k, code.d) == ("RepetitionCode", 3, 1, 1)
    assert str(code.logicals[0].x_operator) == "X0*X1*X2"
    assert [str(s) for s in code.stabilizers] == ["Z0*Z1", "Z1*Z2"]

def test_nested_metadata_literals_and_code_records() -> None:
    source = r'''
@METADATA(custom={"items": [true, false, null, 2, 1.5, {"label": "a\"b\nc"}]})
CODE C [[3,1]] {
    @METADATA(logical="data") LOGICAL X0*X1*X2 Z0
    @METADATA(stabilizer={"group": 1}) STABILIZER Z0*Z1 Z1*Z2
}
'''
    code = deqagram.parse(source).definitions[0]
    assert isinstance(code, deqagram.CodeDefinition)
    annotation = code.decorators[0]
    assert annotation.arguments == (deqagram.KeywordArg("custom", {"items": [True, False, None, Decimal(2), Decimal("1.5"), {"label": 'a"b\nc'}]}),)
    repeated = deqagram.parse(f"{annotation}\nGADGET G {{}}").definitions[0]
    assert repeated.decorators == code.decorators
    assert code.logicals[0].decorators == [deqagram.Decorator("METADATA", (deqagram.KeywordArg("logical", "data"),))]
    assert all(product.decorators == (deqagram.Decorator("METADATA", (deqagram.KeywordArg("stabilizer", {"group": Decimal(1)}),)),) for product in code.stabilizers)

def test_identifier_keyword_names_roundtrip() -> None:
    source = '@CUSTOM(tools_label="name", display_name=true, key3=null) GADGET G {}'
    decorators = deqagram.parse(source).definitions[0].decorators
    assert decorators[0].arguments == (
        deqagram.KeywordArg("tools_label", "name"),
        deqagram.KeywordArg("display_name", True),
        deqagram.KeywordArg("key3", None),
    )
    assert deqagram.parse(f"{decorators[0]} GADGET G {{}}").definitions[0].decorators == decorators


@pytest.mark.parametrize("key", ["tools.label", '"label"', '"display name"', "_label", "1label", "label-name"])
def test_keyword_names_require_identifiers(key: str) -> None:
    with pytest.raises(ValueError):
        deqagram.parse(f"@CUSTOM({key}=true) GADGET G {{}}")



def test_decorators_attach_through_repeat() -> None:
    gadget = deqagram.parse(_SOURCE).definitions[1]
    reset, repeat = gadget.body[:2]
    assert reset.decorators == [deqagram.Decorator("GTYPE", (Decimal(1),))]
    assert isinstance(repeat, deqagram.RepeatBlock)
    assert (repeat.count, repeat.decorators, repeat.source_line) == (2, [], 12)
    assert repeat.body == [
        deqagram.Instruction(
            name="X_ERROR",
            arguments=[0.03],
            targets=[deqagram.QubitTarget(0), deqagram.QubitTarget(1), deqagram.QubitTarget(2)],
            decorators=[deqagram.Decorator("DEEP")],
            source_line=14,
        )
    ]


def test_check_statement_flip() -> None:
    check = deqagram.parse(_SOURCE).definitions[1].body[-1]
    assert check == deqagram.CheckStatement(
        targets=[deqagram.MeasurementRecordTarget(1), deqagram.MeasurementRecordTarget(2)], flip=True
    )


def test_statements_render_as_deq() -> None:
    program = deqagram.parse(_SOURCE).definitions[2]
    assert [str(s) for s in program.body] == ["PrepareZ 0", "ASSERT_EQ rec[-1] 0"]


@pytest.mark.parametrize(
    "terms",
    [
        "rec[-1] 0",
        "rec[-1] 1",
        "rec[-3] rec[-2] rec[-1] 1",
        "rec[-2] rec[-1]",
        "rec[-1]",
        "1 rec[-2] 0 rec[-1] 1",
        "rec[-1] rec[-1]",
        "0",
        "1 1",
    ],
)
def test_assert_eq_targets_roundtrip(terms: str) -> None:
    statement = deqagram.parse(f"PROGRAM P {{ ASSERT_EQ {terms} }}").definitions[0].body[0]
    assert isinstance(statement, deqagram.AssertStatement)
    assert [str(target) for target in statement.targets] == terms.split()
    assert str(statement) == f"ASSERT_EQ {terms}"
    assert deqagram.parse(f"PROGRAM P {{ {statement} }}").definitions[0].body[0] == statement


def test_empty_assert_eq_is_rejected() -> None:
    with pytest.raises(ValueError):
        deqagram.parse("PROGRAM P { ASSERT_EQ }")


@pytest.mark.parametrize("target", ["sweep[0]", "IN0.S0", "OUT0.S0", "M0", "L0", "X0", "!X0", "*"])
def test_assert_eq_rejects_other_target_types(target: str) -> None:
    with pytest.raises(ValueError):
        deqagram.parse(f"PROGRAM P {{ ASSERT_EQ {target} }}")


def test_value_equality() -> None:
    assert deqagram.parse(_SOURCE) == deqagram.parse(_SOURCE)


def test_decorator_arguments() -> None:
    gadget = deqagram.parse('@A(1, 2.5, "s", key="v")\nGADGET G {\n}\n').definitions[0]
    assert gadget.decorators == [deqagram.Decorator("A", (Decimal(1), Decimal("2.5"), "s", deqagram.KeywordArg("key", "v")))]


@pytest.mark.parametrize("name", ["custom", "GTYPE", "METADATA", "START", "DELAY"])
def test_numeric_literals_have_one_exact_representation(name: str) -> None:
    source = f'@{name}(1, 0.100000000000000000001, value={{"nested": [1e-999, 99999999999999999999999]}}, quoted="0.1") GADGET G {{}}'
    gadget = deqagram.parse(source).definitions[0]
    arguments = gadget.decorators[0].arguments
    assert isinstance(arguments[0], Decimal)
    assert arguments[1] == Decimal("0.100000000000000000001")
    nested = arguments[2]
    assert isinstance(nested, deqagram.KeywordArg)
    assert nested.value == {"nested": [Decimal("1e-999"), Decimal("99999999999999999999999")]}
    assert arguments[3] == deqagram.KeywordArg("quoted", "0.1")
    rendered = str(gadget.decorators[0])
    assert deqagram.parse(f"{rendered} GADGET G {{}}").definitions[0].decorators == gadget.decorators


@pytest.mark.parametrize(
    "block,statement",
    [
        ("COMPOSE", "CONDITIONAL rec[-1] X0 0"),
        ("PROGRAM", "CONDITIONAL rec[-1] X0 0"),
        ("PROGRAM", "VIRTUAL X0 0"),
    ],
)
@pytest.mark.parametrize("name", ["CUSTOM", "START", "DELAY", "METADATA"])
def test_correction_decorators_are_opaque_and_roundtrip(block: str, statement: str, name: str) -> None:
    source = f'''{block} B {{
    REPEAT 2 {{
        @{name}(value=[1, true, null, {{"nested": "data"}}])
        @SECOND
        {statement}
    }}
}}'''
    definition = deqagram.parse(source).definitions[0]
    assert isinstance(definition, (deqagram.ComposeDefinition, deqagram.ProgramDefinition))
    repeat = definition.body[0]
    assert isinstance(repeat, deqagram.RepeatBlock)
    correction = repeat.body[0]
    assert isinstance(correction, (deqagram.VirtualCorrection, deqagram.ConditionalCorrection))
    assert correction.decorators == [
        deqagram.Decorator(name, (deqagram.KeywordArg("value", [Decimal(1), True, None, {"nested": "data"}]),)),
        deqagram.Decorator("SECOND"),
    ]
    repeated = deqagram.parse(f"{block} B {{ {repeat} }}").definitions[0]
    assert isinstance(repeated, (deqagram.ComposeDefinition, deqagram.ProgramDefinition))
    repeated_body = repeated.body[0]
    assert isinstance(repeated_body, deqagram.RepeatBlock)
    assert repeated_body.body[0] == correction


@pytest.mark.parametrize("name", ["CUSTOM", "START", "DELAY", "METADATA"])
@pytest.mark.parametrize("block", ["GADGET", "COMPOSE", "PROGRAM", "ACTION"])
@pytest.mark.parametrize("nested", [False, True])
def test_dangling_decorators_are_rejected_uniformly(name: str, block: str, nested: bool) -> None:
    body = f"@{name}"
    if nested:
        body = f"REPEAT 2 {{\n{body}\n}}\nG 0"
    line = 3 if nested else 2
    header = "GADGET B {} ACTION" if block == "ACTION" else f"{block} B"
    with pytest.raises(ValueError, match=f"@{name} at line {line} has no following statement"):
        deqagram.parse(f"{header} {{\n{body}\n}}")


def test_identity_product_has_no_terms() -> None:
    code = deqagram.parse("CODE C [[1,1]] {\nLOGICAL _ Z0\n}\n").definitions[0]
    assert code.logicals[0].x_operator == deqagram.PauliProduct(terms=())


def test_parse_error_raises_value_error() -> None:
    with pytest.raises(ValueError):
        deqagram.parse("CODE oops {")


def test_rotation_radians_normalize_to_half_turns() -> None:
    instruction = deqagram.parse("GADGET G { U3(0.5rad, 0.25, -1rad) 0 }").definitions[0].body[0]
    assert instruction.arguments == pytest.approx([0.5 / math.pi, 0.25, -1 / math.pi])


@pytest.mark.parametrize("instruction", ["X_ERROR(0.1rad) 0", "T(0.25rad) 0"])
def test_radian_suffix_requires_rotation(instruction: str) -> None:
    with pytest.raises(ValueError, match="only supported for rotation angles"):
        deqagram.parse(f"GADGET G {{ {instruction} }}")


def test_instruction_formats_full_float_precision() -> None:
    rate = 0.012897034314130335
    instruction = deqagram.Instruction(
        name="Y_ERROR",
        arguments=[rate],
        targets=[deqagram.QubitTarget(0)],
    )
    rendered = str(instruction)
    assert rendered == "Y_ERROR(0.012897034314130335) 0"
    reparsed = deqagram.parse(f"GADGET G {{ {rendered} }}").definitions[0].body[0]
    assert reparsed.arguments == [rate]

    clean_decimal = deqagram.Instruction(
        name="X_ERROR",
        arguments=[0.3],
        targets=[deqagram.QubitTarget(0)],
    )
    assert str(clean_decimal) == "X_ERROR(0.3) 0"

    integer_rate = deqagram.Instruction(
        name="X_ERROR",
        arguments=[1.0],
        targets=[deqagram.QubitTarget(0)],
    )
    assert str(integer_rate) == "X_ERROR(1) 0"


def test_all_exports_every_public_class() -> None:
    from deqagram import _nodes

    classes = {
        name
        for name, value in vars(_nodes).items()
        if isinstance(value, type) and value.__module__ == _nodes.__name__ and not name.startswith("_")
    }
    assert classes <= set(deqagram.__all__)
