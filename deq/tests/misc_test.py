"""Shared bit-vector helpers use DEQ's portable MSB-first wire encoding."""

import pytest

from deq.misc import (
    bits_to_hex,
    bits_to_str,
    pack_bits,
    parse_bits,
    split_bit_vector,
    unpack_bits,
)
from deq.proto.util_pb2 import BitVector


@pytest.mark.parametrize(
    "bits,encoded",
    [([], b""), ([1, 0, 1], b"\xa0"), ([1, 0, 0, 0, 0, 0, 0, 1, 1], b"\x81\x80")],
)
def test_bit_conversions_agree_with_wire_bytes(bits, encoded):
    packed = pack_bits(bits)
    assert packed.size == len(bits)
    assert packed.data == encoded
    assert unpack_bits(packed) == bits
    assert bits_to_hex(bits) == "0x" + encoded.hex()
    assert parse_bits(bits_to_hex(bits), len(bits)) == bits
    assert parse_bits(bits_to_str(bits), len(bits)) == bits


def test_split_crosses_byte_boundaries_and_retains_empty_chunks():
    packed = BitVector(size=10, data=b"\x9c\x80")
    chunks = split_bit_vector(packed, [3, 0, 7])
    assert [(chunk.size, chunk.data) for chunk in chunks] == [
        (3, b"\x80"),
        (0, b""),
        (7, b"\xe4"),
    ]


def test_bit_helpers_reject_invalid_wire_inputs():
    with pytest.raises(ValueError, match="zero/one bit"):
        pack_bits([0, 2])
    with pytest.raises(ValueError, match="shorter than its declared size"):
        unpack_bits(BitVector(size=9, data=b"\x00"))
    with pytest.raises(ValueError, match="nonnegative"):
        split_bit_vector(BitVector(), [-1, 1])
