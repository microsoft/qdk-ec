# 0012 - Actions over variadic block groups

**Status:** proposed; `map` selected, `batch` and `over` declined.

## Context

Consider one instruction, `pairwise_xz`, that applies X to the left qubit and
Z to the right qubit of each pair. The block types `left` and `right` each
encode one logical qubit. A call with groups `[a, b, c]` and `[u, v, w]`
acts on the pairs `(a,u)`, `(b,v)`, and `(c,w)`. Each pair is a **stripe**:
it contains the block at the same position in each operand group. The selected
`map` design applies the whole action once to each stripe. It does not specify
timing.

The distinction matters for measurements. An MPP instruction with one
variadic group measures one caller-supplied Pauli product and returns one bit.
Applying a measurement once per block returns a variable number of bits.

## Map input/output positions

At each position present in both `in` and `out`, a call passes the same block
label through the stripe. Its block type may change, including its width. For
example, `in: [[foo]]` and `out: [[bar]]` are valid when `foo` encodes one
logical qubit and `bar` encodes two; the action can prepare the additional
output qubit. As in an unmapped call, input indices use the widths of input
blocks, while output indices use output block widths. A width change can shift
the indices of later operand positions between those layouts.

An output position without an input position is newly prepared; an input
position without an output position is consumed. All declared map operands are
variadic, and every group in a call has the same length.

## Chosen design: `map` — repeat the whole action over stripes

`map: true` applies the whole action once to each stripe of the variadic groups.
Omitted or false preserves the current whole-call action over the flat,
group-major index space. All variadic groups must have equal lengths.

```yaml
mnemonic: pairwise_xz
in:  [[left], [right]]
out: [[left], [right]]
map: true
action:
  - pauli: X_0 Z_1
```

Indices 0 and 1 are local to each stripe. The action runs in stripe order.
Guards see only outcomes from the current application, and temporary qubits
are local to that application; parameters are shared by all stripes. A call
remains one instruction; `map` does not describe timing or physical overlap.

Each application raises its own flags. The call's record is, for each stripe
in order, its outcomes and then its flags. With empty groups there are no
stripes, so the call records nothing. A gadget for a mapped instruction
implements one application: its readouts are one stripe's outcomes and flags,
and `observe_count` counts outcomes for one application. So every readout's
role is known from the declaration.

A mapped call's `select` keeps the outer OR list, but each entry lists one
pattern per stripe, in stripe order. An entry matches when every stripe's flags
match its pattern; `{}` puts no constraint on that stripe. For a mapped
`pair_parity` that observes `Z_0 Z_1` and declares `flags: [reject]`:

```yaml
- pair_parity:
    operands: [[a, b, c], [u, v, w]]
    select: [[{reject: 0}, {}, {reject: 0}]]
```

Stripes 0 and 2 must not reject; stripe 1 is free. A bare pattern on a mapped
call, a per-stripe entry on an unmapped call, or the wrong number of stripe
patterns is an error when the call is bound to its stripes.

**Benefits**

- One field selects zipped indexing and repetition across pairs.
- The action remains an ordinary list. Repeating the whole list keeps each
  application's measurement outcomes, guards, and temporary qubits together.

**Tradeoffs**

- Mapping requires grouped call operands and strict shape checks. Fixed
  operands must not be silently broadcast.
- If an action observes or the instruction declares flags, the call's bit
  count depends on its stripe count. Consumers count bits per call. Gadget
  readout roles stay static, because a gadget implements one application.
- Per-stripe flags show which stripe rejected. Patterns combine by OR only
  across whole entries, so allowing each of N stripes to match one of k
  patterns can require k^N entries. This is acceptable because mapped
  instructions rarely declare flags.
- Mapping applies the action once per stripe; it cannot express one joint action
  over multiple stripes.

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
action per stripe. That makes each application's outcomes, guards, and
temporary qubits harder to keep together.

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
