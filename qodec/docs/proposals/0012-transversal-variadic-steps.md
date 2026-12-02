# 0012 - Actions over variadic block groups

**Status:** proposed

## Context

Consider one instruction, `pairwise_xz`, that applies X to the left qubit and
Z to the right qubit of each pair. The block types `left` and `right` each
encode one logical qubit. A call with groups `[a, b, c]` and `[u, v, w]`
acts on the pairs `(a,u)`, `(b,v)`, and `(c,w)`. All three options below
describe this same call; none specifies timing.

The distinction matters for measurements. An MPP instruction with one
variadic group measures one caller-supplied Pauli product and returns one bit.
Applying a measurement once per block returns a variable number of bits.

## Shared input/output alignment

All three options use the same positional rule to match input and output
groups. For each position present in both `in` and `out`, the groups must have
the same block width, variadic status, bound length, and flat start. This keeps
each surviving group's local indices aligned on both sides. An output group
without an input group at that position is newly prepared; an input group
without an output group is consumed.

This rule prevents a group at a shared position from changing width, variadic
status, length, or flat start. The options still differ in which variadic
groups must have equal lengths for their repetition.

## Option 1: `pack` — repeat the whole action on zipped packs

`pack` is a non-negative integer. Omitted or zero preserves the current
whole-call action over the flat, group-major index space. A positive value is
the number of zipped rows in one pack. The full action runs once per pack.

```yaml
mnemonic: pairwise_xz
in:  [[left], [right]]
out: [[left], [right]]
pack: 1
action:
  - pauli: X_0 Z_1
```

With `pack: 1`, indices 0 and 1 are local to each pair. With `pack: 2`, the
first pack would be `(a,u,b,v)` and the step would need `X_0 Z_1 X_2 Z_3`
to act on both pairs. The example's three pairs are valid for `pack: 1` but
not `pack: 2`: require equal group lengths and reject a length
not divisible by `pack`. Within each pack, guards see that pack's prior
outcomes and temporary qubits are local to it; parameters are shared by all
packs. Outcomes are concatenated pack by pack before the call's flags. A call
remains one instruction; `pack` does not describe timing or physical overlap.

**Benefits**

- One field selects both zipped indexing and repetition across pairs.
- The action remains an ordinary list. Repeating the whole list keeps each
  pack's measurement outcomes, guards, and temporary qubits together.
- Values above one express joint operations on a fixed number of zipped rows.

**Costs**

- The integer's unit needs a clear definition: it counts zipped rows per action
  application, not blocks per call or hardware operations.
- Positive values require grouped call operands, strict shape checks, and
  expansion over packs. Fixed operands must not be silently broadcast.
- If an action observes, its outcome count depends on the concrete call size.
  Consumers must count outcomes per call; gadgets cannot resolve declaration-
  only readout roles without the bound group lengths.
- Zero keeps today's flat, group-major interpretation; it does not express a
  single joint action over all zipped rows.

## Option 2: `batch` — repeat selected steps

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

**Benefits**

- The marker is local to each step. An action can mix batched and ordinary
  steps.
- Batched `observe` and `stabilize` steps support patterns such as measuring
  each qubit and then resetting each qubit.
- Expanded steps use ordinary flat indices.

**Costs**

- Authors must mark every step that should repeat. Omitting a marker on one
  step changes the instruction's meaning.
- Expansion is step-major, not whole-action-per-member. All members run the
  first batched step before the next action step.
- Guards and parameters are shared across members; a result from one member
  cannot directly guard a correction on that same member.
- Batched observations have call-dependent counts, with the same gadget
  readout-role limitation as `pack`.

## Option 3: `over` — repeat selected unitary or preparation steps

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
is the same template as `batch` and `pack: 1`. `over` could select groups by
block type or operand position; that choice remains open. Selecting by type is
ambiguous when the same type occurs at multiple positions, as in
`in: [[foo], [foo]]`.

**Benefits**

- The repeated groups are explicit at each step. Unrelated variadic groups
  need not participate.
- It supports different-length groups when a step selects only one group.
- Excluding `observe` keeps outcome counts fixed by the instruction definition.

**Costs**

- It adds a selector to individual steps, like `batch`, and restricts which
  steps may use it.
- It cannot describe repeated measurement, and its interaction with guards
  remains to be specified.

## Comparison

| Property | `pack` | `batch` | `over` |
|---|---|---|---|
| Repetition unit | Whole action per pack | Selected step per member | Selected step per member |
| Indexing | Local, zipped row order | Local, one block per used group | Local, one block per selected group |
| Repeated observations | Yes; count depends on call | Yes; count depends on call | No |
| Mixed repeated and ordinary steps | No | Yes | Yes |
| Variable observations in gadgets | Requires call-specific counts | Requires call-specific counts | Avoided by restriction |

All three avoid generated fixed-count instruction families. They require
consumers to bind concrete variadic group lengths, apply the shared input/output
alignment rule, and reject incompatible shapes. They differ in whether
repetition belongs to the whole action or an individual step, how participating
groups are chosen, and whether observations may repeat.

## Other alternatives

- **Generate fixed-count instructions:** no new semantics or consumer support,
  but definitions multiply with operand counts.
- **Repeat calls in the source generator:** simple when separate calls are
  acceptable, but the instruction set no longer declares one call on both groups.
- **Add a general `foreach`:** permits per-member variation, but requires a
  loop variable and a larger expression language.

## Open questions

- Should the proposal use whole-action `pack`, step-level `batch`, step-level
  `over`, or another model?
- For `pack`, should v1 support values greater than one, or reserve them and
  begin with only `pack: 1`?
- How should each model define empty groups and temporary qubits?
- Should `over` select groups by block type or operand position?
- If `over` selects by position, are positions relative to inputs, outputs, or
  their aligned shared positions?
- Which models should allow guards, and should guards refer to outcomes local
  to one member or shared across the call?
- Should declaration-only `observe_count` remain available for instructions
  with repeated observations, or must counts be computed from each call?
