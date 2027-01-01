"""The toy operating system in Python, and what both versions of it assume about toy.deq."""

from pathlib import Path

import deq_runtime
import pytest
from toy_operating_system import count_wrong_results

from deq.circuit.parser import render_and_parse_file
from deq.transpiler.jit_library_builder import build_jit_library

TOY = Path(__file__).parent / "toy.deq"


def compile_toy(p: float):
    return build_jit_library(render_and_parse_file(str(TOY), mako_defs={"p": str(p)}))


def test_gadgets_have_the_outcomes_that_the_example_describes() -> None:
    library = compile_toy(0.001)
    outcomes = {
        gadget.base.name: len(gadget.base.measurements)
        for gadget in library.gadget_types
    }
    assert outcomes == {
        "PrepareZ": 6,
        "Idle": 6,
        "H": 6,
        "S": 6,
        "Cultivate": 12 + 6,
        "Merge": 13 + 13 + 20,
        "MeasureZ": 7,
    }


@pytest.mark.parametrize(("p", "least", "most"), [(0, 1.0, 1.0), (0.01, 0.3, 0.9)])
def test_noise_makes_the_factory_fail(tmp_path, p, least, most) -> None:
    path = tmp_path / "toy.deq.jit"
    path.write_bytes(compile_toy(p).SerializeToString())
    survivors = deq_runtime.sample_survivors(str(path), "Cultivate", attempts=10_000)
    accepted = sum(count for *_, count in survivors) / 10_000
    assert least <= accepted <= most


def test_the_operating_system_is_right_without_noise() -> None:
    assert count_wrong_results(0, runs=10) == 0


def test_the_operating_system_corrects_most_errors() -> None:
    # Without decoding, more than half of the runs have an error.
    assert count_wrong_results(0.002, runs=20) <= 3
