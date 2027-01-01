"""Unit tests for :mod:`deq.transpiler.check_optimizer`."""

import pytest

from deq.transpiler import check_optimizer
from deq.transpiler.check_optimizer import (
    RowSpaceTester,
    checks_to_bitmatrix,
    filter_input_virtual_only,
    optimize_checks,
    reduce_physical_cosets,
    rref_reduce_check_targets,
    rref_reduce_with_priority,
)
from deq.transpiler.jit_transpiler import Check


# Helpers --------------------------------------------------------------


def C(*indices: int, parity: bool = False) -> Check:
    return frozenset(indices), parity


def _row_in_span(
    row: Check,
    basis: list[Check],
) -> bool:
    """Brute-force check that ``row`` is in the GF(2) span of ``basis``."""
    n = len(basis)
    for mask in range(1 << n):
        members: set[int] = set()
        parity = False
        for i in range(n):
            if mask & (1 << i):
                members ^= basis[i][0]
                parity ^= basis[i][1]
        if frozenset(members) == row[0] and parity == row[1]:
            return True
    return False


# Tests ----------------------------------------------------------------


def test_no_op_when_already_minimal() -> None:
    # iv = [0,1], physical = [2,3], ov = [4,5].
    finished = [C(0, 2)]
    unfinished = [C(0, 2, 4), C(1, 3, 5)]
    finished_out, unfinished_out = optimize_checks(
        finished, unfinished, input_virtual_count=2, ov_start=4
    )
    # The optimizer can replace unfinished[0] with (4,) because
    # (0,2,4) XOR (0,2) = (4,). That IS strictly less weight, so this
    # case actually exercises elimination too.
    assert unfinished_out[0] == C(4)
    assert unfinished_out[1] == C(1, 3, 5)
    assert finished_out == finished


def test_unfinished_iv_eliminated_by_xor_with_finished() -> None:
    # iv=[0], physical=[1], ov=[2]. Finished ties iv to physical, so
    # the unfinished row can eliminate its iv member via XOR.
    finished = [C(0, 1)]
    unfinished = [C(0, 2)]
    finished_out, unfinished_out = optimize_checks(
        finished, unfinished, input_virtual_count=1, ov_start=2
    )
    # Unfinished now has just (1, 2) -- iv eliminated.
    assert unfinished_out == [C(1, 2)]
    assert finished_out == finished


def test_finished_basis_minimized_pairwise() -> None:
    # iv=[0,1], physical=[2,3], no ov.
    # Two finished rows where row1 XOR row0 has lower physical weight.
    finished = [C(0, 2), C(0, 2, 3)]
    unfinished: list[Check] = []
    finished_out, _ = optimize_checks(
        finished, unfinished, input_virtual_count=2, ov_start=4
    )
    weights = sorted(
        (
            sum(1 for x in m if x < 2),
            sum(1 for x in m if 2 <= x < 4),
        )
        for m, _ in finished_out
    )
    # Ideal: rows become C(0, 2) and C(3,) -- iv 1+0, physical 1+1.
    assert weights == [(0, 1), (1, 1)]


def test_ov_pivot_preserved() -> None:
    # iv=[0], physical=[1,2], ov=[3,4].
    finished = [C(0, 1, 2)]
    unfinished = [C(0, 1, 3), C(2, 4)]
    _, unfinished_out = optimize_checks(
        finished, unfinished, input_virtual_count=1, ov_start=3
    )
    # First unfinished must still pivot ov=3, second ov=4.
    assert 3 in unfinished_out[0][0] and 4 not in unfinished_out[0][0]
    assert 4 in unfinished_out[1][0] and 3 not in unfinished_out[1][0]


def test_row_space_preserved() -> None:
    finished = [C(0, 1), C(0, 2, 3)]
    unfinished = [C(0, 1, 4), C(1, 2, 5)]
    finished_out, unfinished_out = optimize_checks(
        finished, unfinished, input_virtual_count=2, ov_start=4
    )
    new_basis = list(finished_out) + list(unfinished_out)
    for original in list(finished) + list(unfinished):
        assert _row_in_span(original, new_basis), f"{original} no longer in span"


def test_parity_bit_propagates_through_xor() -> None:
    # iv=[0], physical=[1], ov=[2].
    finished = [(frozenset({0, 1}), True)]
    unfinished = [(frozenset({0, 2}), False)]
    _, unfinished_out = optimize_checks(
        finished, unfinished, input_virtual_count=1, ov_start=2
    )
    # Unfinished XORed with finished gets parity True.
    assert unfinished_out == [(frozenset({1, 2}), True)]


def test_no_unfinished_no_iv_in_finished_is_noop() -> None:
    finished = [C(2), C(3)]
    finished_out, unfinished_out = optimize_checks(
        finished, [], input_virtual_count=2, ov_start=4
    )
    assert finished_out == finished
    assert unfinished_out == []


@pytest.mark.parametrize(
    "input_virtual_count,ov_start",
    [(0, 3), (3, 3)],
)
def test_handles_empty_basis(input_virtual_count: int, ov_start: int) -> None:
    finished_out, unfinished_out = optimize_checks(
        [], [], input_virtual_count=input_virtual_count, ov_start=ov_start
    )
    assert finished_out == []
    assert unfinished_out == []


def test_checks_to_bitmatrix_maps_and_filters_columns() -> None:
    columns = {0: 2, 1: None, 2: -1, 3: 4}
    matrix = checks_to_bitmatrix(
        [C(0, 1, 2, 3, parity=True), C(0)],
        4,
        col_of=columns.get,
        parity_col=3,
    )

    assert set(matrix.rows[0].support) == {2, 3}
    assert set(matrix.rows[1].support) == {2}


def test_empty_finished_donor_is_ignored() -> None:
    finished = [C(), C(0, 1)]

    finished_out, unfinished_out = optimize_checks(
        finished, [C(0, 2)], input_virtual_count=1, ov_start=2
    )

    assert finished_out == finished
    assert unfinished_out == [C(1, 2)]


def test_rref_finds_multi_donor_reduction_missed_by_pairwise_descent() -> None:
    finished = [C(0, 3), C(1, 3)]
    unfinished = [C(0, 1, 2, 4)]

    finished_out, unfinished_out = optimize_checks(
        finished, unfinished, input_virtual_count=4, ov_start=4
    )

    assert finished_out == finished
    assert unfinished_out == [C(2, 4)]


# iv = [0], physical = [1, 7], ov = [8].  The two metachecks share
# physical members, so a row that echelonization folded both into
# needs both at once: either one alone leaves five physical members.
METACHECKS = [C(2, 3, 4, 5, parity=True), C(4, 5, 6, 7)]


def test_unfinished_row_drops_metachecks_needing_several_donors() -> None:
    _, unfinished_out = optimize_checks(
        METACHECKS,
        [C(1, 2, 3, 6, 7, 8)],
        input_virtual_count=1,
        ov_start=8,
    )

    assert unfinished_out == [C(1, 8, parity=True)]


def test_unfinished_row_takes_single_representative_missed_by_rref() -> None:
    # RREF pivots on the target's own columns 1 and 3 and stops at
    # weight 2; only the coset lookup reaches {2}.
    _, unfinished_out = optimize_checks(
        [C(2, 3, 4), C(1, 4)],
        [C(1, 3, 5)],
        input_virtual_count=1,
        ov_start=5,
    )

    assert unfinished_out == [C(2, 5)]


def test_rref_reduces_a_row_with_two_input_virtual_members() -> None:
    _, unfinished_out = optimize_checks(
        [C(0, 1), C(1, 2)],
        [C(0, 2, 3)],
        input_virtual_count=3,
        ov_start=3,
    )

    assert unfinished_out == [C(3)]


def test_rref_reduces_a_row_with_two_physical_members() -> None:
    # The physical pair {3, 4} is a combination of all three finished
    # rows, none of which is physical-only.
    _, unfinished_out = optimize_checks(
        [C(0, 1, 3), C(1, 2, 4), C(0, 2)],
        [C(3, 4, 5)],
        input_virtual_count=3,
        ov_start=5,
    )

    assert unfinished_out == [C(5)]


def test_rref_reduces_a_weight_two_row_to_a_single_member() -> None:
    _, unfinished_out = optimize_checks(
        [C(0, 2, 3), C(1, 2)],
        [C(1, 3, 4)],
        input_virtual_count=3,
        ov_start=4,
    )

    assert unfinished_out == [C(0, 4)]


@pytest.mark.parametrize("input_virtual_count", [3, 4])
def test_rref_removes_a_single_member_spanned_by_several_rows(
    input_virtual_count: int,
) -> None:
    # Member 3, physical or input-virtual, is the sum of all three
    # finished rows.
    _, unfinished_out = optimize_checks(
        [C(0, 1, 3), C(1, 2), C(0, 2)],
        [C(3, 4)],
        input_virtual_count=input_virtual_count,
        ov_start=4,
    )

    assert unfinished_out == [C(4)]


def test_physical_coset_reduction_tracks_parity_through_dependent_donors() -> None:
    targets = [({0, 1, 2}, False)]

    reduce_physical_cosets(
        targets,
        donors=[({1, 2}, True), ({1, 2}, True)],
        input_virtual_count=1,
        ov_start=3,
    )

    assert targets == [({0}, True)]


def test_physical_coset_reduction_picks_the_lowest_single_measurement() -> None:
    # The first two targets' cosets hold only {0} and {3}; the third's
    # holds {1} and {2}.
    targets = [({0, 1, 2, 6}, False), ({1, 2, 3, 6}, False), ({1, 4, 5, 6}, False)]

    reduce_physical_cosets(
        targets,
        donors=[({1, 2}, False), ({4, 5}, False)],
        input_virtual_count=0,
        ov_start=6,
    )

    assert targets == [({0, 6}, False), ({3, 6}, False), ({1, 6}, False)]


def test_time_like_row_drops_metachecks_needing_several_donors() -> None:
    finished_out, _ = optimize_checks(
        [*METACHECKS, C(0, 1, 2, 3, 6, 7)],
        [],
        input_virtual_count=1,
        ov_start=8,
    )

    assert finished_out == [*METACHECKS, C(0, 1, parity=True)]


def test_rref_reduces_rows_against_each_other_without_losing_rank() -> None:
    rows = [({0, 1, 2, 3}, False), ({0, 1, 2, 4}, True)]

    rref_reduce_check_targets(
        rows, donors=rows, input_virtual_count=0, ov_start=5
    )

    assert rows == [({3, 4}, True), ({0, 1, 2, 4}, True)]


def test_rref_priority_remaps_columns_and_propagates_parity() -> None:
    parity_col = 3
    marker_col = 4
    result = rref_reduce_with_priority(
        [0, (1 << 2) | (1 << parity_col)],
        (1 << marker_col) | (1 << 2) | (1 << 0),
        col_order=[2, 0, 1],
        parity_col=parity_col,
        marker_col=marker_col,
    )

    assert result == (1 << 0) | (1 << parity_col)


def test_filter_input_virtual_only_checks() -> None:
    checks = [C(), C(0, 1), C(1, 2), C(3)]

    assert filter_input_virtual_only(checks, input_virtual_count=0) == checks
    assert filter_input_virtual_only(checks, input_virtual_count=2) == [
        C(1, 2),
        C(3),
    ]


def test_row_space_tester_handles_dependencies_parity_and_combinations() -> None:
    tester = RowSpaceTester(
        [C(0, 1), C(0, 1), C(2, parity=True)],
        total_measurements=3,
    )

    assert tester.test(C())
    assert tester.test(C(0, 1))
    assert tester.test(C(0, 1, 2, parity=True))
    assert not tester.test(C(2))
    assert not tester.test(C(0, 1, parity=True))


def test_rref_removes_every_member_of_an_odd_check() -> None:
    targets = [({0, 1, 2}, False)]
    rref_reduce_check_targets(
        targets, donors=[({0}, True), ({1}, False)], input_virtual_count=1, ov_start=2
    )
    assert targets == [({2}, True)]


def test_rref_eliminates_only_donors_connected_to_the_target(monkeypatch: pytest.MonkeyPatch) -> None:
    # Columns 0-3 are connected through three donors, and columns 4 and 5 through another. Column 6 does not count.
    donors = [({0, 1, 6}, False), ({1, 2}, True), ({4, 5, 6}, True), ({2, 3}, False)]
    targets = [({0, 3, 6}, False), ({5, 7}, True), ({0, 3, 4, 8}, False)]
    donor_counts = []

    def reduce(donor_masks: list[int], *args: int, **kwargs: int) -> int | None:
        donor_counts.append(len(donor_masks))
        return rref_reduce_with_priority(donor_masks, *args, **kwargs)

    monkeypatch.setattr(check_optimizer, "rref_reduce_with_priority", reduce)
    rref_reduce_check_targets(targets, donors=donors, input_virtual_count=0, ov_start=6)
    assert donor_counts == [3, 1, 4]
    # 0 + 3 is odd; neither 5 nor 4 has a lighter form.
    assert targets == [({6}, True), ({5, 7}, True), ({4, 8}, True)]


def test_rref_replaces_an_input_member_by_a_physical_one() -> None:
    targets = [({0, 2, 3}, False)]
    rref_reduce_check_targets(targets, donors=[({0, 1}, False)], input_virtual_count=1, ov_start=3)
    assert targets == [({1, 2, 3}, False)]
