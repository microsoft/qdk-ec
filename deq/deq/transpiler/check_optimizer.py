"""Greedy check-basis optimizer.

After :func:`deq.transpiler.jit_transpiler.regroup_checks` produces
the ``(finished, unfinished)`` partition of a gadget's outcome code,
the resulting basis rows often contain unnecessarily many input-virtual
or physical (real / internal) measurements: any XOR with another row
in the same row space yields an equivalent check, so we are free to
substitute lower-weight representatives.

This module implements a small greedy descent that, for each row,
tries every legal XOR-donor and accepts strict lexicographic
decreases of ``(input_virtual_count, physical_count)``.  Two
multi-donor passes follow it: an exact weight-0/weight-1 reduction of
each row's physical part modulo the physical-only finished rows, and a
per-row RREF reduction against all finished rows.

Index layout (matches the rest of the JIT pipeline):

- input-virtual measurements: ``[0, input_virtual_count)``
- physical / real / internal measurements:
  ``[input_virtual_count, ov_start)``
- output-virtual measurements: ``[ov_start, total_measurements)``

Constraints honoured by the optimizer:

- **Row-space invariant**: rows are only XOR-combined, never replaced
  by anything outside the original GF(2) row space.
- **OV pivot invariant**: ``unfinished[k]`` must contain the
  output-virtual column ``ov_start + k`` and **no other** OV column.
  So an unfinished row may only receive XOR donations from finished
  rows (which contain zero OV columns by definition); never from
  another unfinished row (that would inject a second OV bit).
"""

from typing import Callable, Iterable, Sequence

from binar import BitMatrix

from deq.transpiler.jit_transpiler import Check


def checks_to_bitmatrix(
    checks: Sequence[tuple[Iterable[int], bool]],
    width: int,
    *,
    col_of: Callable[[int], int | None] = lambda idx: idx,
    parity_col: int | None = None,
) -> BitMatrix:
    """Build a ``BitMatrix`` of shape ``(len(checks), width)`` from *checks*.

    Each member index ``idx`` of each check is mapped through ``col_of``;
    if the result is ``None`` or outside ``[0, width)`` the bit is skipped.
    The parity bit is placed at ``parity_col`` (default ``width - 1``).

    All call sites that build per-check incidence matrices should funnel
    through this helper so that column-ordering policies stay obvious
    and don't get reimplemented.
    """
    if parity_col is None:
        parity_col = width - 1
    mat = BitMatrix.zeros(len(checks), width)
    for ri, (members, parity) in enumerate(checks):
        for idx in members:
            col = col_of(idx)
            if col is None or col < 0 or col >= width:
                continue
            mat[ri, col] = True
        if parity:
            mat[ri, parity_col] = True
    return mat


def optimize_checks(
    finished: Sequence[Check],
    unfinished: Sequence[Check],
    *,
    input_virtual_count: int,
    ov_start: int,
) -> tuple[list[Check], list[Check]]:
    """Return an equivalent ``(finished, unfinished)`` basis with
    minimized ``(iv_count, physical_count)`` per row.

    The OV-pivot ordering of ``unfinished`` is preserved: the output
    rows come back in the same order, with ``unfinished_out[k]``
    pivoting the same OV column as ``unfinished[k]``.
    """
    finished_rows: list[tuple[set[int], bool]] = [
        (set(members), parity) for members, parity in finished
    ]
    unfinished_rows: list[tuple[set[int], bool]] = [
        (set(members), parity) for members, parity in unfinished
    ]

    # Phase A: optimize finished basis using only finished donors.
    greedy_minimize_checks(
        finished_rows,
        donors=finished_rows,
        input_virtual_count=input_virtual_count,
        ov_start=ov_start,
        forbid_self=True,
    )

    # Phase B: optimize unfinished rows using only finished donors
    # (a finished donor has zero OV bits, so the OV pivot invariant
    # of the unfinished target is preserved).
    greedy_minimize_checks(
        unfinished_rows,
        donors=finished_rows,
        input_virtual_count=input_virtual_count,
        ov_start=ov_start,
        forbid_self=False,
    )

    # Phase B.5: pairwise descent cannot reach a physical part that
    # needs several metacheck donors at once, as when echelonization
    # folds a dense combination of redundant checks into a time-like
    # or output check.  Replace each such physical part with a weight-0
    # or weight-1 representative modulo the physical-only finished
    # checks whenever one exists.
    reduce_physical_cosets(
        finished_rows,
        donors=finished_rows,
        input_virtual_count=input_virtual_count,
        ov_start=ov_start,
    )
    reduce_physical_cosets(
        unfinished_rows,
        donors=finished_rows,
        input_virtual_count=input_virtual_count,
        ov_start=ov_start,
    )

    # Phase C: per-target RREF reduction against finished donors.
    # For each unfinished row with any input-virtual or physical
    # member, build the finished donor space as int bitmasks
    # and RREF-reduce the target with input-virtual columns, then its
    # own physical columns, prioritized as pivots.
    rref_reduce_check_targets(
        unfinished_rows,
        donors=finished_rows,
        input_virtual_count=input_virtual_count,
        ov_start=ov_start,
    )

    return (
        [(frozenset(members), parity) for members, parity in finished_rows],
        [(frozenset(members), parity) for members, parity in unfinished_rows],
    )


def greedy_minimize_checks(
    targets: list[tuple[set[int], bool]],
    *,
    donors: list[tuple[set[int], bool]],
    input_virtual_count: int,
    ov_start: int,
    forbid_self: bool,
) -> None:
    """In-place pairwise-XOR descent on ``targets`` using ``donors``.

    Each iteration scans every target and tries XOR-ing it with every
    donor, accepting the first strict lexicographic decrease of the
    target's weight tuple. Loops until no target improves.

    Only donors that share a non-OV member with the target can decrease
    its weight, so the scan visits just those, in list order, through an
    index from each non-OV member to the donors containing it.

    Public API: deterministic — iterates targets/donors in their list
    order with no RNG, so output is byte-identical across runs.
    """
    donors_are_targets = donors is targets
    donors_by_member: dict[int, set[int]] = {}
    for d_idx, (d_members, _d_parity) in enumerate(donors):
        for idx in d_members:
            if idx < ov_start:
                donors_by_member.setdefault(idx, set()).add(d_idx)

    improved = True
    while improved:
        improved = False
        for t_idx, (t_members, t_parity) in enumerate(targets):
            t_weight = _weight(t_members, input_virtual_count, ov_start)
            candidates: set[int] = set()
            for idx in t_members:
                if idx < ov_start:
                    candidates.update(donors_by_member.get(idx, ()))
            for d_idx in sorted(candidates):
                if forbid_self and donors_are_targets and d_idx == t_idx:
                    continue
                d_members, d_parity = donors[d_idx]
                new_members = t_members ^ d_members
                new_weight = _weight(new_members, input_virtual_count, ov_start)
                if new_weight < t_weight:
                    targets[t_idx] = (new_members, t_parity ^ d_parity)
                    if donors_are_targets:
                        for idx in d_members:
                            if idx >= ov_start:
                                continue
                            if idx in t_members:
                                donors_by_member[idx].discard(t_idx)
                            else:
                                donors_by_member.setdefault(idx, set()).add(t_idx)
                    improved = True
                    break


def rref_reduce_with_priority(
    donor_masks: Sequence[int],
    target_mask: int,
    *,
    col_order: Sequence[int],
    parity_col: int,
    marker_col: int,
) -> int | None:
    """RREF-reduce *target_mask* against *donor_masks*, prioritizing columns
    listed in *col_order* as pivots.

    Bit ``col_order[i]`` of every input mask is moved to position ``i``
    before RREF; ``parity_col`` and ``marker_col`` are positional bits
    that are NOT in *col_order* (they pass through unchanged).  The
    returned mask is back in the original column space (target's
    marker bit stripped), or ``None`` if the target reduces to zero.

    Used by both :func:`rref_reduce_check_targets` (non-OV donors only)
    and the transversal plugin (full donors with OV-bit filtering done
    by the caller).
    """
    remap = [0] * (max(col_order) + 1 if col_order else 0)
    for pos, orig in enumerate(col_order):
        remap[orig] = pos

    def _remap(mask: int) -> int:
        out = mask & ((1 << parity_col) | (1 << marker_col))
        for orig in col_order:
            if mask & (1 << orig):
                out |= 1 << remap[orig]
        return out

    remapped_donors = [_remap(m) for m in donor_masks if m]
    result = rref_reduce_with_marker(
        remapped_donors, _remap(target_mask), 1 << marker_col
    )
    if result is None:
        return None

    # Unmap: bit at position `pos` came from original col `col_order[pos]`.
    out = result & ((1 << parity_col) | (1 << marker_col))
    out &= ~(1 << marker_col)  # strip marker
    for pos, orig in enumerate(col_order):
        if result & (1 << pos):
            out |= 1 << orig
    return out


def rref_reduce_with_marker(
    donor_masks: list[int],
    target_mask: int,
    marker_bit: int,
) -> int | None:
    """RREF-reduce a *target* row against *donor_masks* using GF(2) elimination.

    Returns the reduced bitmask of the target row (with the marker bit
    stripped) if the target row survives elimination, or ``None`` if the
    target is in the row space of the donors (and thus reduces to zero
    after stripping the marker).

    ``target_mask`` must have ``marker_bit`` set.  Donors must **not**
    have ``marker_bit`` set.

    The caller is responsible for column remapping (to control column
    ordering) and for interpreting the result bitmask back into
    domain-specific indices.
    """
    rows = list(donor_masks) + [target_mask]
    pivots: dict[int, int] = {}
    for ri, _ in enumerate(rows):
        r = rows[ri]
        if r == 0:
            continue
        for col in sorted(pivots):
            if r & (1 << col):
                r ^= rows[pivots[col]]
        if r == 0:
            rows[ri] = 0
            continue
        lead = (r & -r).bit_length() - 1
        rows[ri] = r
        for col, pri in list(pivots.items()):
            if rows[pri] & (1 << lead):
                rows[pri] ^= r
        pivots[lead] = ri

    for row in rows:
        if row & marker_bit:
            return row & ~marker_bit
    return None


class _DonorBlocks:
    """Groups of donors connected through shared non-output-virtual members.

    Replacing a donor by its sum with others of its block keeps the grouping
    valid, although it may then be coarser than necessary.
    """

    def __init__(self, donors: Sequence[tuple[set[int], bool]], ov_start: int) -> None:
        self._parent: dict[int, int] = {}
        member_of: list[int | None] = []
        for members, _parity in donors:
            columns = [idx for idx in members if idx < ov_start]
            for idx in columns:
                self._parent.setdefault(idx, idx)
            for idx in columns[1:]:
                self._parent[self._root(idx)] = self._root(columns[0])
            member_of.append(columns[0] if columns else None)
        self._columns: dict[int, set[int]] = {}
        for idx in self._parent:
            self._columns.setdefault(self._root(idx), set()).add(idx)
        self._donors: dict[int, list[int]] = {}
        for d_idx, member in enumerate(member_of):
            if member is not None:
                self._donors.setdefault(self._root(member), []).append(d_idx)

    def _root(self, idx: int) -> int:
        while self._parent[idx] != idx:
            self._parent[idx] = self._parent[self._parent[idx]]
            idx = self._parent[idx]
        return idx

    def touching(self, columns: Iterable[int]) -> tuple[list[int], set[int]]:
        """Donors, in list order, and columns of every block that contains one of *columns*."""
        roots = {self._root(idx) for idx in columns if idx in self._parent}
        donors = sorted(d_idx for root in roots for d_idx in self._donors[root])
        return donors, set().union(*(self._columns[root] for root in roots))


def rref_reduce_check_targets(
    targets: list[tuple[set[int], bool]],
    *,
    donors: list[tuple[set[int], bool]],
    input_virtual_count: int,
    ov_start: int,
) -> None:
    """Per-target RREF reduction using int bitmasks for speed.

    For each target with any input-virtual or physical member, builds
    the donor space as bitmasks (restricted to non-OV
    columns), then RREF-reduces the target row.  Input-virtual columns
    are prioritized as pivots so reducing physical members never trades
    them for extra input-virtual members; the target's own physical
    columns come next.  The result replaces the target only when it
    strictly lowers its weight.

    When ``donors is targets``, each target is reduced against the
    other rows only, so the basis keeps its rank.

    Elimination splits into independent blocks of donors that share no
    column, so each target is reduced only against the blocks it touches.

    Public API: deterministic — column ordering is fixed by sorted
    iteration over the target's set bits.
    """
    if not donors:
        return

    # Pre-build donor bitmasks (non-OV columns only + parity).
    parity_col = ov_start
    marker_col = ov_start + 1
    parity_bit = 1 << parity_col
    donors_are_targets = donors is targets

    def _nonov_mask(members: set[int], parity: bool) -> int:
        mask = parity_bit if parity else 0
        for idx in members:
            if idx < ov_start:
                mask |= 1 << idx
        return mask

    donor_masks = [_nonov_mask(members, parity) for members, parity in donors]

    blocks = _DonorBlocks(donors, ov_start)

    for t_idx, (t_members, t_parity) in enumerate(targets):
        t_w = _weight(t_members, input_virtual_count, ov_start)
        if t_w == (0, 0):
            continue

        t_ov = {idx for idx in t_members if idx >= ov_start}
        t_nonov = sorted(idx for idx in t_members if idx < ov_start)
        t_iv = [idx for idx in t_nonov if idx < input_virtual_count]
        t_physical = [idx for idx in t_nonov if idx >= input_virtual_count]

        near_donors, near_cols = blocks.touching(t_nonov)
        if donors_are_targets:
            near_donors = [d_idx for d_idx in near_donors if d_idx != t_idx]
        rest = sorted(near_cols.difference(t_nonov))
        col_order = (
            t_iv
            + [idx for idx in rest if idx < input_virtual_count]
            + t_physical
            + [idx for idx in rest if idx >= input_virtual_count]
        )

        t_mask = 1 << marker_col
        for idx in t_nonov:
            t_mask |= 1 << idx
        if t_parity:
            t_mask |= parity_bit

        result_mask = rref_reduce_with_priority(
            [donor_masks[d_idx] for d_idx in near_donors],
            t_mask,
            col_order=col_order,
            parity_col=parity_col,
            marker_col=marker_col,
        )
        if result_mask is not None:
            new_nonov = {idx for idx in col_order if result_mask & (1 << idx)}
            new_parity = bool(result_mask & parity_bit)
            new_members = new_nonov | t_ov
            new_w = _weight(new_members, input_virtual_count, ov_start)
            if new_w < t_w:
                targets[t_idx] = (new_members, new_parity)
                if donors_are_targets:
                    donor_masks[t_idx] = _nonov_mask(new_members, new_parity)


def reduce_physical_cosets(
    targets: list[tuple[set[int], bool]],
    *,
    donors: Sequence[tuple[set[int], bool]],
    input_virtual_count: int,
    ov_start: int,
) -> None:
    """Shrink each target's physical part to weight 0 or 1 when possible.

    The physical-only donors span a space of redundancies among the
    physical measurements (for example, spatial metachecks of
    redundant stabilizer measurements).  Adding any member of that span
    preserves a target's row space, input-virtual and output-virtual
    members.  This pass computes the RREF of the span once, then for
    each target looks up whether the coset of its physical part
    contains the empty set or a single measurement, and substitutes it
    with the matching parity.  Unlike pairwise descent, this finds
    representatives that need many donors at once.

    Targets without input-virtual or output-virtual members are skipped:
    they are physical-only rows, which in the finished basis are the
    donors themselves.  Donors must be finished checks, which have no
    output-virtual members.

    Public API: deterministic — ties among weight-1 representatives
    resolve to the lowest measurement index.
    """
    reducible: list[tuple[int, list[int]]] = []
    for t_idx, (t_members, _t_parity) in enumerate(targets):
        physical = [
            idx for idx in t_members if input_virtual_count <= idx < ov_start
        ]
        if physical and len(physical) < len(t_members):
            reducible.append((t_idx, physical))
    physical_donors = [
        (members, parity)
        for members, parity in donors
        if members and min(members) >= input_virtual_count
    ]
    if not reducible or not physical_donors:  # pytestmut: skip[bool.and_or] -- early exit only; without targets or donors the loop below changes nothing
        return

    matrix = checks_to_bitmatrix(physical_donors, ov_start + 1)
    matrix.echelonize()

    # Rows are fully reduced, so a unit vector at a non-pivot column is
    # its own residue, and one at a pivot column has the residue of its
    # pivot row without the pivot bit.  A pivot always precedes the
    # columns of its residue, so a pivot entry wins lowest-index ties.
    pivot_rows: dict[int, tuple[int, bool]] = {}
    pivot_by_residue: dict[int, tuple[int, bool]] = {}
    for row in matrix.sparse_rows():
        if not row or row[0] == ov_start:
            break
        mask = 0
        for col in row:
            if col < ov_start:
                mask |= 1 << col
        parity = row[-1] == ov_start
        pivot_rows[row[0]] = (mask, parity)
        pivot_by_residue.setdefault(mask ^ (1 << row[0]), (row[0], parity))

    for t_idx, physical in reducible:
        t_members, t_parity = targets[t_idx]
        residue = 0
        parity = False
        for idx in physical:
            residue ^= 1 << idx
            pivot = pivot_rows.get(idx)
            if pivot is not None:
                residue ^= pivot[0]
                parity ^= pivot[1]
        kept = t_members.difference(physical)
        if residue == 0:
            targets[t_idx] = (kept, t_parity ^ parity)
            continue
        if len(physical) == 1:
            continue
        single = pivot_by_residue.get(residue)
        if single is None and residue & (residue - 1) == 0:
            single = (residue.bit_length() - 1, False)
        if single is not None:
            idx, single_parity = single
            targets[t_idx] = (kept | {idx}, t_parity ^ parity ^ single_parity)


def _weight(
    members: set[int], input_virtual_count: int, ov_start: int
) -> tuple[int, int]:
    """Return ``(input_virtual_count, physical_count)`` for a row.

    OV indices are ignored — they pivot the unfinished rows and are
    never reduced by the greedy step.
    """
    iv = 0
    physical = 0
    for idx in members:
        if idx < input_virtual_count:
            iv += 1
        elif idx < ov_start:
            physical += 1
    return iv, physical


def filter_input_virtual_only(
    finished: Sequence[Check],
    *,
    input_virtual_count: int,
) -> list[Check]:
    """Remove finished checks that contain only input-virtual indices.

    These are CODE-level stabilizer redundancy relations that get
    recreated by regroup echelonization from output-virtual-only rows.
    They should be stripped after optimization so the optimizer can
    use them as donors first.
    """
    if input_virtual_count <= 0:
        return list(finished)
    return [
        (members, parity)
        for members, parity in finished
        if not all(idx < input_virtual_count for idx in members)
    ]


class RowSpaceTester:
    """Efficient repeated membership tests against a fixed GF(2) row space.

    Pre-computes the RREF and stores each pivot row as a Python ``int``
    bitmask.  Each :meth:`test` call reduces a candidate bitmask against
    the stored pivots — a single XOR per pivot, O(num_pivots) total.
    """

    def __init__(
        self,
        row_space: Sequence[Check],
        total_measurements: int,
    ) -> None:
        width = total_measurements + 1
        self._total = total_measurements

        mat = checks_to_bitmatrix(row_space, width)
        mat.echelonize()

        # Store each pivot row as (pivot_bit, bitmask_int).  Reading
        # the row's `support` (set-bit indices) is much faster than
        # probing each column with __getitem__.
        self._pivot_rows: list[tuple[int, int]] = []
        for row in mat.rows:
            support = row.support
            if not support:
                break  # all-zero row → done (echelonized)
            bitmask = 0
            for col in support:
                bitmask |= 1 << col
            self._pivot_rows.append((1 << support[0], bitmask))

    def test(self, candidate: Check) -> bool:
        """Return True if *candidate* is in the pre-computed row space."""
        members, parity = candidate
        bitmask = 0
        for idx in members:
            bitmask |= 1 << idx
        if parity:
            bitmask |= 1 << self._total
        for pivot_bit, pivot_mask in self._pivot_rows:
            if bitmask & pivot_bit:
                bitmask ^= pivot_mask
        return bitmask == 0
