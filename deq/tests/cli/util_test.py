from enum import Enum
import pytest
from deq.cli.util import (
    kwargs_of_qs,
    named_kwargs_of,
    params_of_func_or_cls,
    bool_constructor,
    enum_constructor_of,
    load_deq_files,
)


def test_kwargs_of() -> None:
    expected = {"a": "1", "b": "2", "c": "3"}

    # different separators
    assert kwargs_of_qs("a=1,b=2,c=3") == expected
    assert kwargs_of_qs("a=1;b=2;c=3") == expected
    assert kwargs_of_qs("a=1&b=2&c=3") == expected

    #
    assert named_kwargs_of("MWPF(c=100)") == ("MWPF", {"c": "100"})
    assert named_kwargs_of("MWPF") == ("MWPF", {})


def test_params_of_func() -> None:

    # pylint: disable=unused-argument
    def example(
        a: int,
        b: str = "default",
        c: float = 1.0,
        d: float | None = None,
    ) -> None: ...

    expected = {"a": int, "b": str, "c": float, "d": float}
    assert params_of_func_or_cls(example) == expected


def test_bool_constructor() -> None:
    assert bool_constructor("true") is True
    assert bool_constructor("True") is True
    assert bool_constructor("1") is True
    assert bool_constructor("false") is False
    assert bool_constructor("False") is False
    assert bool_constructor("0") is False

    with pytest.raises(
        ValueError,
        match=r"cannot convert 'yes' to bool",
    ):
        bool_constructor("yes")

    # pylint: disable=unused-argument
    def example(
        flag: bool,
    ) -> None: ...

    params = params_of_func_or_cls(example)
    assert params["flag"]("true") is True
    assert params["flag"]("0") is False


def test_enum_constructor() -> None:

    class ColorEnum(Enum):
        red = "red"
        green = "green"
        blue = "blue"

    constructor = enum_constructor_of(ColorEnum)
    assert constructor("red") == ColorEnum.red
    assert constructor("green") == ColorEnum.green
    assert constructor("blue") == ColorEnum.blue

    with pytest.raises(
        ValueError,
        match=r"enum name yes not in supported names",
    ):
        constructor("yes")

    # pylint: disable=unused-argument
    def example(
        color: ColorEnum,
    ) -> None: ...

    params = params_of_func_or_cls(example)
    assert params["color"]("red") == ColorEnum.red
    assert params["color"]("blue") == ColorEnum.blue


def test_load_deq_files_requires_input():
    with pytest.raises(ValueError, match="at least one .deq file is required"):
        load_deq_files([])


def test_load_deq_files_renders_string_variables_and_deduplicates_imports(tmp_path):
    from deq.circuit.parser import DefinitionIndex

    codes = tmp_path / "codes.deq"
    codes.write_text("CODE Q [[1,1]] { LOGICAL X0 Z0 }", encoding="utf-8")
    gadgets = tmp_path / "gadgets.deq"
    gadgets.write_text(
        """
        <% assert isinstance(q, str) %>
        IMPORT "codes.deq"
        GADGET G { INPUT Q ${q} OUTPUT Q ${q} }
        COMPOSE C { INPUT Q 0 G 0 OUTPUT Q 0 }
        PROGRAM P { G 0 }
    """,
        encoding="utf-8",
    )
    document = load_deq_files([codes, gadgets], mako=["q=17"])
    index = DefinitionIndex.from_file(document)
    assert list(index.codes) == ["Q"]
    assert list(index.gadgets) == ["G"]
    assert list(index.composes) == ["C"]
    assert list(index.programs) == ["P"]
    assert index.gadgets["G"].input_ports[0].qubit_indices == [17]
    assert index.gadgets["G"].source_file == str(gadgets.resolve())
    assert len(document.definitions) == 4


def test_definition_index_does_not_silently_overwrite_duplicate_names():
    from deq.circuit.parser import DefinitionIndex, parse
    from deqagram import DeqFile

    first = parse("CODE Duplicate [[1,1]] { LOGICAL X0 Z0 }")
    second = parse("GADGET Duplicate {}")
    with pytest.raises(SyntaxError, match="defined more than once"):
        DefinitionIndex.from_file(
            DeqFile(definitions=first.definitions + second.definitions)
        )


@pytest.mark.parametrize("mako", [["missing-equals"], ["=missing-name"]])
def test_load_deq_files_validates_mako_before_reading_sources(mako):
    with pytest.raises(ValueError, match="invalid --mako argument"):
        load_deq_files(["file-not-needed.deq"], mako=mako)
