"""Validated, tool-owned annotations shared by source expansion and lowering."""

from collections.abc import Sequence
from decimal import Decimal
import math
from typing import Union
from deqagram import Decorator, KeywordArg, RepeatBlock
from deqagram import DecoratorArgValue
from google.protobuf.json_format import MessageToDict
from google.protobuf.struct_pb2 import Struct

MetadataValue = Union[None, bool, str, int, float, list["MetadataValue"], dict[str, "MetadataValue"]]
METADATA_DECORATORS = frozenset({"METADATA", "METADATA_OVERRIDE"})
COMPILER_METADATA_KEYS = frozenset({"loss_strategy", "private_gadgets"})
#: Links an error row or a loss to the next mutually exclusive alternative of the same fault.
EXCLUSIVE_LINK_KEY = "co"
#: Names the error row that happens together with a loss, in a branch such as ``E(p) L0 X1``.
EXCLUSIVE_COMPANION_PAULI_KEY = "co_pauli"
#: Lists the ``source_errors`` of a loss that only its companion Pauli contributes.
EXCLUSIVE_SKIP_SOURCES_KEY = "co_skip"
#: Lists the ``@CLIFFORD_PROXY`` rotations that an error row inverts.
INVERTED_ROTATIONS_KEY = "inverted_rotations"
#: Gadget data from which ``sample_jit`` draws the native outcomes of inverted rotations.
PROXY_ROTATIONS_KEY = "proxy_rotations"
PROXY_OUTPUT_KEY = "proxy_output"
#: Keys that regular ``@METADATA`` rejects; annotation renders them with ``@METADATA_OVERRIDE``.
PROTECTED_METADATA_KEYS = COMPILER_METADATA_KEYS | {
    EXCLUSIVE_LINK_KEY, EXCLUSIVE_COMPANION_PAULI_KEY, EXCLUSIVE_SKIP_SOURCES_KEY,
    INVERTED_ROTATIONS_KEY, PROXY_ROTATIONS_KEY, PROXY_OUTPUT_KEY,
}
_UNQUOTED_INTEGER_ERROR = "@METADATA integers beyond 2**53 must be quoted to preserve precision"


def _binary64(value: float) -> float:
    # Every binary64 value beyond 2**53 is integral, so it must satisfy the
    # integer rule or a later round-trip through source text rejects it.
    if abs(value) > 2**53:
        raise ValueError(_UNQUOTED_INTEGER_ERROR)
    return value


def _value(value: object) -> MetadataValue:
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("@METADATA requires finite JSON-compatible values")
        if value == value.to_integral_value():
            if value.copy_abs() > 2**53:
                raise ValueError(_UNQUOTED_INTEGER_ERROR)
            return int(value)
        converted = float(value)
        if not math.isfinite(converted) or (value != 0 and converted == 0):
            raise ValueError("@METADATA number is outside the finite binary64 range")
        return _binary64(converted)
    if isinstance(value, int):
        if abs(value) > 2**53:
            raise ValueError(_UNQUOTED_INTEGER_ERROR)
        return value
    if isinstance(value, float) and math.isfinite(value):
        return _binary64(value)
    if isinstance(value, list):
        return [_value(item) for item in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: _value(item) for key, item in value.items()}
    raise ValueError("@METADATA requires finite JSON-compatible values")


def _literal(value: MetadataValue) -> DecoratorArgValue:
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, float) and value.is_integer():
        return Decimal(int(value))  # Protobuf stores every number as a double.
    if isinstance(value, (int, float)):
        return Decimal(str(value))
    if isinstance(value, list):
        return [_literal(item) for item in value]
    return {key: _literal(item) for key, item in value.items()}


def metadata_from(decorators: Sequence[Decorator]) -> dict[str, MetadataValue]:
    result: dict[str, MetadataValue] = {}
    for decorator in decorators:
        if decorator.name not in METADATA_DECORATORS:
            continue
        if not decorator.arguments:
            raise ValueError(f"@{decorator.name} requires at least one keyword argument: key=value")
        for argument in decorator.arguments:
            if not isinstance(argument, KeywordArg):
                raise ValueError("@METADATA accepts only keyword arguments: key=value")
            key = argument.key
            if not isinstance(key, str) or not key:
                raise ValueError("@METADATA requires a nonempty string key")
            if decorator.name == "METADATA" and key in PROTECTED_METADATA_KEYS:
                raise ValueError(
                    f"@METADATA key {key!r} is compiler-owned; use @METADATA_OVERRIDE "
                    "only to intentionally replace compiler configuration"
                )
            if key in result:
                raise ValueError(f"duplicate @METADATA key {key!r} on the same target")
            result[key] = _value(argument.value)
    return result


def _decorators(values: dict[str, MetadataValue]) -> list[Decorator]:
    return [
        Decorator(
            "METADATA_OVERRIDE" if key in PROTECTED_METADATA_KEYS else "METADATA",
            (KeywordArg(key, _literal(value)),),
        )
        for key, value in values.items()
    ]


def inherited_decorators(
    decorators: Sequence[Decorator], defaults: dict[str, MetadataValue]
) -> list[Decorator]:
    values = defaults | metadata_from(decorators)
    return [
        *(decorator for decorator in decorators if decorator.name not in METADATA_DECORATORS),
        *_decorators(values),
    ]


def has_metadata(body: Sequence[object]) -> bool:
    # pytestmut: skip[call.anyall] -- semantics require "any metadata exists", not "all items have metadata"
    return any(
        any(decorator.name in METADATA_DECORATORS for decorator in getattr(item, "decorators", ()))
        or isinstance(item, RepeatBlock) and has_metadata(item.body)
        for item in body
    )


def decorators_from_metadata(metadata: Struct) -> list[Decorator]:
    return _decorators(MessageToDict(metadata))
