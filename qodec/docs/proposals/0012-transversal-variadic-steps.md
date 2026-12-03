# 0012 - Actions over variadic block groups

**Status:** proposed; `map` selected, `batch` and `over` declined.

## Context

Consider one instruction, `pairwise_xz`, that applies X to the left qubit and
Z to the right qubit of each pair. The block types `left` and `right` each
encode one logical qubit. A call with groups `[a, b, c]` and `[u, v, w]`
acts on the pairs `(a,u)`, `(b,v)`, and `(c,w)`. The selected `map` design
applies the whole action once to each pair. It does not specify timing.

The distinction matters for measurements. An MPP instruction with one
variadic group measures one caller-supplied Pauli product and returns one bit.
Applying a measurement once per block returns a variable number of bits.

## Map input/output alignment

At each position present in both `in` and `out`, the groups must have the same
block width, variadic status, bound length, and flat start. This keeps each
surviving group's local indices aligned on both sides. An output group without
an input group at that position is newly prepared; an input group without an
output group is consumed.

This rule prevents a group at a shared position from changing width, variadic
status, length, or flat start. All variadic groups must have equal lengths for
`map`.

## Chosen design: `map` — repeat the whole action over zipped rows

`map: true` applies the whole action once to each zipped row of the variadic
groups. Omitted or false preserves the current whole-call action over the flat,
group-major index space. All variadic groups must have equal lengths.

```yaml
mnemonic: pairwise_xz
in:  [[left], [right]]
out: [[left], [right]]
map: true
action:
  - pauli: X_0 Z_1
```

Indices 0 and 1 are local to each pair. The action runs in row order. Guards
see only outcomes from the current row, and temporary qubits are local to that
row; parameters are shared by all rows. A call remains one instruction; `map`
does not describe timing or physical overlap.

Each row raises its own flags. The call's record is, for each row in order,
that row's outcomes and then that row's flags. With empty groups there are no
rows, so the call records nothing. A gadget for a mapped instruction implements
one row: its readouts are one row's outcomes and flags, and `observe_count`
counts one row. So every readout's role is known from the declaration.

A mapped call's `select` keeps the outer OR list, but each entry lists one
pattern per row, in row order. An entry matches when every row matches its
pattern; `{}` puts no constraint on its row. For a mapped `pair_parity` that
observes `Z_0 Z_1` and declares `flags: [reject]`:

```yaml
- pair_parity:
    operands: [[a, b, c], [u, v, w]]
    select: [[{reject: 0}, {}, {reject: 0}]]
```

Rows 0 and 2 must not reject; row 1 is free. A bare pattern on a mapped call,
a per-row entry on an unmapped call, or the wrong number of row patterns is an
error when the call is bound to its rows.

**Benefits**

- One field selects zipped indexing and repetition across pairs.
- The action remains an ordinary list. Repeating the whole list keeps each
  row's measurement outcomes, guards, and temporary qubits together.

**Tradeoffs**

- Mapping requires grouped call operands and strict shape checks. Fixed
  operands must not be silently broadcast.
- If an action observes or the instruction declares flags, the call's bit
  count depends on its row count. Consumers count bits per call. Gadget
  readout roles stay static, because a gadget implements one row.
- Per-row flags keep which row rejected. The cost is that patterns combine by
  OR only across whole entries: allowing any one of N rows to reject needs one
  entry per allowed combination. This is acceptable because mapped
  instructions rarely declare flags.
- Mapping applies the action once per row; it cannot express one joint action
  over multiple zipped rows.

## Declined alternative: step-level `batch`

`batch: true` is attached to an action step. That step applies to corresponding
members of the variadic operand groups it uses. The template numbers one block
from each group. Expansion maps those local indices into the call's flat order
`(a,b,c,u,v,w)`: `X_0 Z_1` becomes `X_0 Z_3`, `X_1 Z_4`, and `X_2 Z_5`.

```yaml
mnemonic: pairwise_xz
in:  [[left], [right]]
out: [[left], [right]]
action:
  - pauli: X_0 Z_1
    batch: true
```

Only variadic groups used by the step participate, and they must have equal
lengths. A fixed operand is not broadcast. A batched observation emits its
outcomes in member order, before the call's flags.

**Tradeoffs**

- The marker is local to each step. An action can mix batched and ordinary
  steps.
- Batched `observe` and `stabilize` steps support patterns such as measuring
  each qubit and then resetting each qubit.
- Expanded steps use ordinary flat indices.
- Authors must mark every step that should repeat. Omitting a marker on one
  step changes the instruction's meaning.
- Expansion is step-major, not whole-action-per-member. All members run the
  first batched step before the next action step.
- Guards and parameters are shared across members; a result from one member
  cannot directly guard a correction on that same member.
- Batched observations have call-dependent counts. Unlike `map`, a gadget
  cannot implement one member, so its readout roles need the bound group
  lengths.

This was declined because repetition applies step by step, not to one complete
action per row. That makes row-local outcomes, guards, and temporary qubits
harder to keep together.

## Declined alternative: step-level `over`

`over` names the variadic group or groups over which one step repeats. The
operator describes one block from each selected group. For multiple groups,
corresponding blocks advance together. The proposal limits this to unitary
steps and `stabilize`, so it does not introduce variable observation counts.

```yaml
mnemonic: pairwise_xz
in:  [[left], [right]]
out: [[left], [right]]
action:
  - pauli: X_0 Z_1
    over: [left, right]
```

Local indices number those blocks in `over` order: index 0 is the qubit in the
current `left` block and index 1 the qubit in the current `right` block. This
is the same template as `batch` and `map: true`. `over` could select groups by
block type or operand position. Selecting by type is ambiguous when the same
type occurs at multiple positions, as in
`in: [[foo], [foo]]`.

**Tradeoffs**

- The repeated groups are explicit at each step. Unrelated variadic groups
  need not participate.
- It supports different-length groups when a step selects only one group.
- Excluding `observe` keeps outcome counts fixed by the instruction definition.
- It adds a selector to individual steps, like `batch`, and restricts which
  steps may use it.
- It cannot describe repeated measurement, and its interaction with guards
  remains to be specified.

This was declined because it needs per-step selectors and restricts which
actions may repeat. `map` uses one repetition rule for the whole action,
including observations.

## Other alternatives

- **Generate fixed-count instructions:** no new semantics or consumer support,
  but definitions multiply with operand counts.
- **Repeat calls in the source generator:** simple when separate calls are
  acceptable, but the instruction set no longer declares one call on both groups.
- **Add a general `foreach`:** permits per-member variation, but requires a
  loop variable and a larger expression language.
