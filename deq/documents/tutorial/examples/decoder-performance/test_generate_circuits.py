"""Check that the published circuits share one layout and compile like the evaluated source."""

from pathlib import Path

from deq.circuit.parser import parse
from deqagram import Instruction, ProgramDefinition
from generate_circuits import expand, generate
from lattice_surgery import circuit_source
from run import Settings


def test_generated_circuits_share_the_interleaved_layout(tmp_path: Path):
    original, expanded = generate(
        6, tmp_path, Settings(threads=1, distance=3, layers=3)
    )
    original_text = original.read_text()
    expanded_text = expanded.read_text()
    assert "    CNOT 0 2\n" in original_text and "    CNOT 2 4\n" in original_text
    assert "    MeasureZ 10\n" in original_text
    assert "    RX1_MZZ 0 2\n" in original_text
    assert "PROGRAM CNOT" not in expanded_text
    for control in (0, 2, 4, 6, 8):
        assert f"    RX1_MZZ {control} {control + 1}\n" in expanded_text
        assert f"    MXX_MZ0 IN({control + 1} {control + 2}) OUT({control + 2})\n" in expanded_text
    program = next(
        item for item in parse(expanded_text).definitions if isinstance(item, ProgramDefinition)
    )
    assert sum(isinstance(item, Instruction) and item.name == "RX1_MZZ" for item in program.body) == 15
    for text in (original_text, expanded_text):
        assert all(
            line.lstrip().startswith("MXX_MZ0 ")
            for line in text.splitlines()
            if "IN(" in line or "OUT(" in line
        )


def test_expansion_keeps_explicit_bindings_only_where_positional_ones_differ():
    from deqagram import GadgetApplication, Instruction

    source = circuit_source(3, 0.001, 4, 2, "Z", 42, wire_stride=2, circuit="ladder")
    statements = expand(source, {0, 2, 4, 6})
    explicit = [statement for statement in statements if isinstance(statement, GadgetApplication)]
    assert {statement.gadget_name for statement in explicit} == {"MXX_MZ0"}
    assert all(statement.out_indices == statement.in_indices[1:] for statement in explicit)
    assert any(
        isinstance(statement, Instruction) and statement.name == "RX1_MZZ"
        and [target.index for target in statement.targets] == [0, 1]
        for statement in statements
    )


def test_circuit_diagrams_are_png_only(tmp_path: Path):
    from matplotlib import image
    from draw_circuits import draw

    diagrams = draw(tmp_path)
    assert {path.name for path in diagrams} == {
        "ladder-circuit.png",
        "lattice-surgery-cnot.png",
    }
    for path in diagrams:
        pixels = image.imread(path)
        assert pixels.shape[0] > 300 and pixels.shape[1] > 1000
        assert pixels.min() < 0.5
    assert not list(tmp_path.glob("*.svg"))
