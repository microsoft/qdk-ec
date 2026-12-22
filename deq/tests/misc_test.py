"""Shared bit-vector helpers use DEQ's portable MSB-first wire encoding."""

import pytest

from deq.misc import (
    bits_to_hex,
    bits_to_str,
    hex_to_bits,
    pack_bits,
    parse_bits,
    split_bit_vector,
    unpack_bits,
)
from deq.proto.util_pb2 import BitVector


@pytest.mark.parametrize(
    "bits,encoded",
    [
        ([], b""),
        ([1, 0, 1], b"\xa0"),
        ([1, 0, 0, 0, 0, 0, 0, 1, 1], b"\x81\x80"),
        ([0, 0, 0, 0, 0, 0, 0, 0, 1], b"\x00\x80"),
    ],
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


def test_split_matches_unpacked_bits_across_three_full_bytes():
    bits = [int(character) for character in "101100111000111100001011"]
    chunks = split_bit_vector(pack_bits(bits), [9, 8, 7])
    assert [unpack_bits(chunk) for chunk in chunks] == [
        bits[:9],
        bits[9:17],
        bits[17:],
    ]


def test_bit_helpers_reject_invalid_wire_inputs():
    with pytest.raises(ValueError, match="zero/one bit"):
        pack_bits([0, 2])
    with pytest.raises(ValueError, match="shorter than its declared size"):
        unpack_bits(BitVector(size=9, data=b"\x00"))
    with pytest.raises(ValueError, match="nonnegative"):
        split_bit_vector(BitVector(), [-1, 1])
    with pytest.raises(ValueError, match="does not match partition sum 2"):
        split_bit_vector(BitVector(size=3, data=b"\x00"), [1, 1])
    with pytest.raises(ValueError, match="shorter than its declared size"):
        split_bit_vector(BitVector(size=9, data=b"\x00"), [9])


def test_bit_parsers_accept_padding_and_reject_short_or_malformed_input():
    assert parse_bits("0B1101", 3) == [1, 1, 0]
    assert parse_bits("0Xa0", 3) == [1, 0, 1]
    assert hex_to_bits("ff", 0) == []
    with pytest.raises(ValueError, match="provides 8 bits, but 9"):
        hex_to_bits("ff", 9)
    with pytest.raises(ValueError, match="provides 2 bits, but 3"):
        parse_bits("0b10", 3)
    with pytest.raises(ValueError, match="Invalid binary string"):
        parse_bits("0b102", 3)
    with pytest.raises(ValueError, match="must start with '0x' or '0b'"):
        parse_bits("101", 3)
    with pytest.raises(ValueError, match="nonnegative"):
        hex_to_bits("00", -1)
    with pytest.raises(ValueError, match="nonnegative"):
        parse_bits("0b0", -1)


def test_bits_to_str_marks_unknown_bits_and_rejects_other_values():
    assert bits_to_str([True, None, 0]) == "0b1?0"
    with pytest.raises(ValueError, match="zero, one, or None"):
        bits_to_str([2])
