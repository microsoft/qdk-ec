"""Exact sums of ``i**q(x)`` for quadratic functions ``q`` of bit vectors."""

from collections.abc import Sequence


def gauss_sum(phases: Sequence[int], couplings: Sequence[int]) -> tuple[int, int] | None:
    """Return ``(a, b)`` such that ``sum(i**q(x)) == exp(i*pi/4 * a) * 2**(b/2)``, or ``None`` if the sum is zero.

    ``q(x) = sum(phases[j] x_j) + 2 sum(couplings[j]>>k & 1 for j < k with x_j = x_k = 1)``
    over all bit vectors ``x``. Each step sums over one or two variables exactly.
    """
    phases, couplings = [phase % 4 for phase in phases], list(couplings)
    remaining = set(range(len(phases)))
    eighth_turns = half_power = 0
    while remaining:
        first = max(remaining, key=lambda index: phases[index] % 2)
        remaining.remove(first)
        if phases[first] % 2:
            turn = 1 if phases[first] == 1 else -1
            half_power += 1
            eighth_turns += turn
            neighbors = couplings[first]
            for index in bits(neighbors):
                phases[index] = (phases[index] - turn) % 4
                couplings[index] ^= neighbors ^ (1 << index) ^ (1 << first)
            continue
        half_power += 2
        if not couplings[first]:
            if phases[first]:
                return None
            continue
        second = couplings[first].bit_length() - 1
        remaining.remove(second)
        # Both phases are 0 or 2 here, so that adding them is an XOR.
        first_phase, second_phase = phases[first], phases[second]
        first_neighbors, second_neighbors = couplings[first], couplings[second]
        eighth_turns ^= first_phase * second_phase
        for index in bits(first_neighbors | second_neighbors):
            in_first, in_second = first_neighbors >> index & 1, second_neighbors >> index & 1
            phases[index] ^= in_second * first_phase ^ in_first * second_phase ^ 2 * in_first * in_second
            couplings[index] ^= in_first * second_neighbors ^ in_second * first_neighbors
    return eighth_turns % 8, half_power


def bits(mask: int) -> list[int]:
    """Return the indices of the set bits of ``mask``."""
    return [index for index in range(mask.bit_length()) if mask >> index & 1]
