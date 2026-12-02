# 0012 - Actions over variadic block groups

**Status:** proposed

## Context

A variadic operand accepts a variable number of blocks, but the action is a
fixed list of steps. A caller who wants the same operation on each block needs
either a generated family of fixed-size instructions, repeated calls, or a way
to declare how the action relates to the variadic operands.

The distinction matters for measurements. An MPP instruction with one
variadic group measures one caller-supplied Pauli product and returns one bit.
Applying a measurement once per block returns a variable number of bits.

For example, `move` should be one hardware instruction that moves each atom in
one group to the corresponding site in another:

```yaml
mnemonic: move
in:  [[held], [site]]
out: [[site], [held]]
```

This proposal compares three ways to define that repetition.

## Option 1: `pack` — repeat the whole action on zipped packs

`pack` is a non-negative integer. Omitted or zero preserves the current
whole-call action over the flat, group-major index space. A positive value is
the number of zipped rows in one pack. The full action runs once per pack.

```yaml
mnemonic: move
in:  [[held], [site]]
out: [[site], [held]]
pack: 1
action:
  - clifford: {X_0: X_1, Z_0: Z_1, X_1: X_0, Z_1: Z_0}
```

For `move: [[a, b, c], [u, v, w]]`, `pack: 1` applies the action to
`(a,u)`, then `(b,v)`, then `(c,w)`. With four pairs and `pack: 2`, the action
runs once on `(a,u,b,v)`, then once on `(c,w,d,x)`; its template must describe
both pairs in each pack. Indices start at zero within each pack; blocks are
laid out in zipped row order. Require equal group lengths and reject a length
not divisible by `pack`. Within each pack, guards see that pack's prior
outcomes and temporary qubits are local to it; parameters are shared by all
packs. Outcomes are concatenated pack by pack before the call's flags. A call
remains one instruction; `pack` does not describe timing or physical overlap.

**Benefits**

- One field selects both zipped indexing and repetition; `pack: 1` directly
  expresses pairwise `move`.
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

## Option 2: Yarin's `batch` — repeat selected steps

`batch: true` is attached to an action step. That step applies to corresponding
members of the variadic operand groups it uses. Each step is expanded in action
order, then over members. The template retains the existing flat indices:
with two one-qubit groups of length three, `X_0 Z_1` expands to
`X_0 Z_3`, `X_1 Z_4`, and `X_2 Z_5`.

```yaml
mnemonic: pairwise_xz
in:  [[qubit], [qubit]]
out: [[qubit], [qubit]]
action:
  - pauli: X_0 Z_1
    batch: true
```

Only variadic groups used by the step participate, and they must have equal
lengths. A fixed operand is not broadcast. Batched observations emit one
outcome per member, in member order, before the call's flags.

**Benefits**

- The marker is local to each step. An action can mix batched and ordinary
  steps.
- Batched `observe` and `stabilize` steps support patterns such as measuring
  each atom and then resetting each atom.
- The template uses the existing flat index space; no new local indexing rule
  is needed.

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
mnemonic: move_rows
in:  [[register_row], [interaction_row]]
out: [[register_row], [interaction_row]]
action:
  - clifford:
      in[0].X_0: out[1].X_0
      in[0].Z_0: out[1].Z_0
      in[1].X_0: out[0].X_0
      in[1].Z_0: out[0].Z_0
    over: [register_row, interaction_row]
```

The example uses operand-relative indices from
[0011](0011-parameterized-pauli-indices.md). `over` could select groups by
block type or operand position; that choice remains open.

**Benefits**

- The repeated groups are explicit at each step. Unrelated variadic groups
  need not participate.
- It supports different-length groups when a step selects only one group.
- Excluding `observe` keeps outcome counts fixed by the instruction definition.

**Costs**

- It adds a selector to individual steps, like `batch`, and restricts which
  steps may use it.
- Multi-group actions need operand-relative indices or another way to identify
  each group's index space.
- It cannot describe repeated measurement, and its interaction with guards
  remains to be specified.

## Comparison

| Property | `pack` | `batch` | `over` |
|---|---|---|---|
| Repetition unit | Whole action per pack | Selected step per member | Selected step per member |
| Indexing | Local, zipped row order | Existing flat indices | One block per selected group |
| Repeated observations | Yes; count depends on call | Yes; count depends on call | No |
| Mixed repeated and ordinary steps | No | Yes | Yes |
| Variable observations in gadgets | Requires call-specific counts | Requires call-specific counts | Avoided by restriction |

All three avoid generated fixed-count instruction families. They require
consumers to bind concrete variadic group lengths and reject incompatible
shapes. They differ in whether repetition belongs to the whole action or an
individual step, how the action indexes a repeated member, and whether
observations may repeat.

## Other alternatives

- **Generate fixed-count instructions:** no new semantics or consumer support,
  but definitions multiply with operand counts.
- **Repeat calls in the source generator:** simple when repetition is not part
  of the hardware instruction contract, but the instruction set cannot express
  the one-call multi-atom operation.
- **Add a general `foreach`:** permits per-member variation, but requires a
  loop variable and a larger expression language.

## Open questions

- Should the proposal use whole-action `pack`, step-level `batch`, step-level
  `over`, or another model?
- For `pack`, should v1 support values greater than one, or reserve them and
  begin with only `pack: 1`?
- How should each model define empty groups, output/input group correspondence,
  and temporary qubits?
- Which models should allow guards, and should guards refer to outcomes local
  to one member or shared across the call?
- Should declaration-only `observe_count` remain available for instructions
  with repeated observations, or must counts be computed from each call?
