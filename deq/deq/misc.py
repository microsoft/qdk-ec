"""Shared bit-vector conversion and decoder transport utilities.

DEQ protobufs and hex records use MSB-first bits within each byte. This is not
binar's native-endian, block-padded ``BitVector._to_bytes()`` representation.
"""

from collections.abc import Sequence

from deq.proto.coordinator_pb2 import Outcomes
from deq.proto.simulator_pb2 import ShotSample
from deq.proto.util_pb2 import BitVector


def pack_bits(bits: Sequence[bool | int]) -> BitVector:
    """Pack zero/one values into a protobuf BitVector, padding the last byte."""
    data = bytearray((len(bits) + 7) // 8)
    for index, bit in enumerate(bits):
        if bit not in (0, 1):
            raise ValueError(f"expected a zero/one bit at index {index}, got {bit!r}")
        if bit:
            data[index >> 3] |= 1 << (7 - (index & 7))
    return BitVector(size=len(bits), data=bytes(data))


def unpack_bits(bit_vector: BitVector) -> list[int]:
    """Unpack exactly ``size`` bits, excluding byte padding."""
    data = bit_vector.data
    if len(data) * 8 < bit_vector.size:
        raise ValueError("BitVector data is shorter than its declared size")
    return [
        (data[index >> 3] >> (7 - (index & 7))) & 1 for index in range(bit_vector.size)
    ]


def split_bit_vector(
    bit_vector: BitVector, partition: Sequence[int]
) -> list[BitVector]:
    """Split packed bits without expanding the full record into Python values."""
    if any(count < 0 for count in partition):
        raise ValueError("measurement partition sizes must be nonnegative")
    total = sum(partition)
    if total != bit_vector.size:
        raise ValueError(
            f"BitVector size {bit_vector.size} does not match partition "
            f"sum {total}; check that the BitVector came from this sampler"
        )
    data = bit_vector.data
    if len(data) * 8 < total:
        raise ValueError("BitVector data is shorter than its declared size")
    chunks: list[BitVector] = []
    offset = 0
    for count in partition:
        chunk_bytes = bytearray((count + 7) // 8)
        for index in range(count):
            source_index = offset + index
            if (data[source_index >> 3] >> (7 - (source_index & 7))) & 1:
                chunk_bytes[index >> 3] |= 1 << (7 - (index & 7))
        chunks.append(BitVector(size=count, data=bytes(chunk_bytes)))
        offset += count
    return chunks


def split_sample(
    shot: ShotSample, partition: Sequence[int], gids: Sequence[int]
) -> list[Outcomes]:
    """Build per-gadget decoder requests without dropping measurement loss.

    ``partition`` gives measurement counts in circuit order, and ``gids`` gives
    the corresponding executed gadget IDs. Loss placeholders are not imputed
    here: the coordinator owns that policy.
    """
    if len(partition) != len(gids):
        raise ValueError("measurement partition and gadget IDs must have equal lengths")
    outcomes = split_bit_vector(shot.outcomes, partition)
    losses = (
        split_bit_vector(shot.loss_mask, partition)
        if shot.HasField("loss_mask") and shot.loss_mask.size
        else None
    )
    messages = []
    for index, (gid, chunk) in enumerate(zip(gids, outcomes, strict=True)):
        message = Outcomes(gid=gid, outcomes=chunk)
        if losses is not None:
            message.loss_mask.CopyFrom(losses[index])
        if shot.HasField("shot"):
            message.shot = shot.shot
        messages.append(message)
    return messages


def hex_to_bits(hex_str: str, num_bits: int) -> list[int]:
    """Convert unprefixed MSB-first hex to exactly ``num_bits`` zero/one values."""
    if num_bits < 0:
        raise ValueError("number of bits must be nonnegative")
    raw = bytes.fromhex(hex_str)
    if len(raw) * 8 < num_bits:
        raise ValueError(
            f"Hex string '{hex_str}' provides {len(raw) * 8} bits, "
            f"but {num_bits} measurements expected"
        )
    return unpack_bits(BitVector(size=num_bits, data=raw))


def parse_bits(value: str, num_bits: int) -> list[int]:
    """Parse ``0b`` or ``0x`` prefixed bits, allowing trailing byte padding."""
    if num_bits < 0:
        raise ValueError("number of bits must be nonnegative")
    if value.startswith(("0b", "0B")):
        digits = value[2:]
        if not all(character in "01" for character in digits):
            raise ValueError(f"Invalid binary string: {value!r}")
        bits = [int(character) for character in digits]
        if len(bits) < num_bits:
            raise ValueError(
                f"Binary string '{value}' provides {len(bits)} bits, "
                f"but {num_bits} measurements expected"
            )
        return bits[:num_bits]
    if value.startswith(("0x", "0X")):
        return hex_to_bits(value[2:], num_bits)
    raise ValueError(f"Bit-vector string must start with '0x' or '0b', got: {value!r}")


def bits_to_hex(bits: Sequence[bool | int]) -> str:
    """Format bits as ``0x``-prefixed MSB-first hex."""
    return "0x" + pack_bits(bits).data.hex()


def bits_to_str(bits: Sequence[bool | int | None]) -> str:
    """Format ``0b``-prefixed bits; ``None`` denotes an unknown diagnostic bit."""
    if any(bit not in (0, 1, None) for bit in bits):
        raise ValueError("bits must be zero, one, or None")
    return "0b" + "".join("?" if bit is None else str(int(bit)) for bit in bits)
