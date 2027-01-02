"""Circuits and parity equations for :class:`qodec.Gadget`.

Use :class:`Circuit` for parsed calls, input and output wires, and output bits,
and :class:`Readout` for gadget output equations. Use :class:`qodec.Reference`
for path syntax or :data:`circuit`, :data:`inputs`, :data:`outputs`, and
:data:`readouts` to construct typed parity references.
"""
from collections.abc import Mapping, Sequence
from typing import Literal, NamedTuple, Union, final
from . import Reference as _Reference, ReferenceLike as _ReferenceLike

from ._native import (
    Circuit,
    Flag,
    Gadget,
    OperandEncoding,
    Outcome,
    Readout,
)


class Wire(NamedTuple):
    """An input or output wire with its circuit label and resolved block type."""

    label: str
    block: str


def _require_index(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"reference position must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"reference position must be non-negative, got {value}")
    return value


def _format_selector(selector: object) -> str:
    if isinstance(selector, bool):
        raise TypeError("reference position must be an int, got bool")
    if isinstance(selector, int):
        return str(_require_index(selector))
    if isinstance(selector, slice):
        if selector.start is None or selector.stop is None:
            raise ValueError("slice selector must specify explicit start and stop bounds")
        start = _require_index(selector.start)
        stop = _require_index(selector.stop)
        step = 1 if selector.step is None else _require_index(selector.step)
        if step <= 0:
            raise ValueError(f"slice step must be positive, got {step}")
        return f"{start}:{stop}" if step == 1 else f"{start}:{stop}:{step}"
    if isinstance(selector, tuple):
        if not selector:
            raise ValueError("tuple selector must not be empty")
        return ",".join(str(_require_index(item)) for item in selector)
    raise TypeError(f"selector must be an int, slice, or tuple of ints, got {type(selector).__name__}")


@final
class _ParityField:
    __slots__ = ("_prefix",)

    def __init__(self, prefix: str) -> None:
        self._prefix = prefix

    def __getitem__(self, selector: Union[int, slice, tuple[int, ...]], /) -> _Reference:
        return _Reference(f"{self._prefix}[{_format_selector(selector)}]")


@final
class _OperandBuilder:
    __slots__ = ("_prefix",)

    def __init__(self, prefix: str) -> None:
        self._prefix = prefix

    @property
    def stabilizers(self) -> _ParityField:
        """Select stabilizer generator signs for this operand's code."""
        return _ParityField(f"{self._prefix}.stabilizers")

    @property
    def x(self) -> _ParityField:
        """Select logical X operator signs for this operand's code."""
        return _ParityField(f"{self._prefix}.x")

    @property
    def z(self) -> _ParityField:
        """Select logical Z operator signs for this operand's code."""
        return _ParityField(f"{self._prefix}.z")


@final
class _BoundaryBuilder:
    __slots__ = ("_boundary",)

    def __init__(self, boundary: str) -> None:
        self._boundary = boundary

    def __getitem__(self, index: int, /) -> _OperandBuilder:
        return _OperandBuilder(f"{self._boundary}[{_require_index(index)}]")


@final
class _CircuitBuilder:
    __slots__ = ()

    @property
    def readouts(self) -> _ParityField:
        """Select physical measurement outcomes from the gadget circuit."""
        return _ParityField("circuit.readouts")


#: Typed builder for circuit readout parity references (``circuit.readouts[...]``).
circuit = _CircuitBuilder()

#: Typed builder for input operand parity references (``in[i].{stabilizers,x,z}[...]``).
inputs = _BoundaryBuilder("in")

#: Typed builder for output operand parity references (``out[i].{stabilizers,x,z}[...]``).
outputs = _BoundaryBuilder("out")

#: Typed builder for gadget readout parity references (``readouts[...]``).
readouts = _ParityField("readouts")

#: Runtime alias for an immutable parity equation returned by :attr:`qodec.Gadget.checks`.
Check = tuple[Union[_Reference, Literal[0, 1]], ...]

#: Runtime alias for an input readout: a returned :class:`Readout`, a parity
#: sequence, or a single-key ``{name: equation}`` mapping.
ReadoutLike = Union[Readout, Sequence[Union[_ReferenceLike, Literal[0, 1]]], Mapping[str, Sequence[Union[_ReferenceLike, Literal[0, 1]]]]]


__all__ = [
    "Check",
    "Circuit",
    "Flag",
    "Gadget",
    "OperandEncoding",
    "Outcome",
    "Readout",
    "ReadoutLike",
    "Wire",
    "circuit",
    "inputs",
    "outputs",
    "readouts",
]
