"""Validated, tool-owned annotations shared by source expansion and lowering."""

from collections.abc import Sequence
from decimal import Decimal
import math
from typing import TYPE_CHECKING, Union
from deqagram import Decorator, KeywordArg, RepeatBlock
from deqagram import DecoratorArgValue
from google.protobuf.json_format import MessageToDict
from google.protobuf.struct_pb2 import Struct

if TYPE_CHECKING:
    from deq.proto.deq_jit_pb2 import JitLibrary

MetadataValue = Union[None, bool, str, int, float, list["MetadataValue"], dict[str, "MetadataValue"]]
METADATA_DECORATORS = frozenset({"METADATA", "METADATA_OVERRIDE"})
COMPILER_METADATA_KEYS = frozenset({"loss_strategy", "private_gadgets"})


def _value(value: object) -> MetadataValue:
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("@METADATA requires finite JSON-compatible values")
        if value == value.to_integral_value():
            if value.copy_abs() > 2**53:
                raise ValueError("@METADATA integers beyond 2**53 must be quoted to preserve precision")
            return int(value)
        converted = float(value)
        if not math.isfinite(converted) or (value != 0 and converted == 0):
            raise ValueError("@METADATA number is outside the finite binary64 range")
        return converted
    if isinstance(value, int):
        if abs(value) > 2**53:
            raise ValueError("@METADATA integers beyond 2**53 must be quoted to preserve precision")
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    if isinstance(value, list):
        return [_value(item) for item in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: _value(item) for key, item in value.items()}
    raise ValueError("@METADATA requires finite JSON-compatible values")


def _literal(value: MetadataValue) -> DecoratorArgValue:
    if value is None or isinstance(value, (str, bool)):
        return value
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
            if decorator.name == "METADATA" and key in COMPILER_METADATA_KEYS:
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
            "METADATA_OVERRIDE" if key in COMPILER_METADATA_KEYS else "METADATA",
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
    return any(
        any(decorator.name in METADATA_DECORATORS for decorator in getattr(item, "decorators", ()))
        or isinstance(item, RepeatBlock) and has_metadata(item.body)
        for item in body
    )


def decorators_from_metadata(metadata: Struct) -> list[Decorator]:
    return _decorators(MessageToDict(metadata))


def metadata_without_program(library: "JitLibrary") -> Struct:
    """Restore shadowed values only where the previous PROGRAM still owns them."""
    metadata = Struct()
    metadata.CopyFrom(library.metadata)
    owned = library.selected_program_metadata
    for key, value in owned.values.fields.items():
        if key in metadata.fields and metadata.fields[key] == value:
            if key in owned.previous.fields:
                metadata.fields[key].CopyFrom(owned.previous.fields[key])
            else:
                del metadata.fields[key]
    return metadata


def replace_program_metadata(
    library: "JitLibrary", baseline: Struct, values: dict[str, MetadataValue]
) -> None:
    """Persist ownership separately from the flat metadata consumed at runtime."""
    library.ClearField("selected_program_metadata")
    if values:
        owned = library.selected_program_metadata
        owned.values.update(values)
        for key in values:
            if key in baseline.fields:
                owned.previous.fields[key].CopyFrom(baseline.fields[key])
    library.metadata.CopyFrom(baseline)
    library.metadata.update(values)
