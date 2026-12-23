# Logical Actions for COMPOSE

`COMPOSE` lets you build a larger operation from smaller gadgets. An `ACTION`
block specifies what that operation should do to its logical inputs and which
classical measurement results it should return. deq then checks that the
implementation, together with its Pauli-frame corrections, realizes that
specification.

This chapter builds a teleportation operation step by step, explains how to
describe its random readout, and shows how to verify the result. It builds on
the wiring rules in [Composing Gadgets with COMPOSE](compose-gadgets.md).

## Separate the Implementation from Its Logical Action

The `COMPOSE` body selects child gadgets and connects their code-block wires.
The `ACTION` body is an ideal circuit on logical qubits. It describes the
operation's meaning without repeating its physical implementation.

Without an outer `ACTION`, composition preserves the children's existing
propagation and corrections. With one, deq analyzes the complete physical
implementation and synthesizes propagation satisfying the composite contract.
It preserves the merged check structure and the complete child readout stream.

For measurement-based operations, specify both the reported result and the
state left on the output. For example, a physical joint-Z measurement can
support either of these logical actions:

| Intended behavior | Logical instructions in ACTION |
| ----------------- | ------------------------------ |
| Measure parity and retain the measured output branch | `MZZ 0 1` |
| Measure parity, then correct the output to the positive-parity branch | `MZZ 0 1` followed by `CX rec[-1] 1` |

Both report a parity measurement, but their output states have different
correlations with that result. The author chooses the intended behavior by
writing its action. The [lattice-surgery chapter](lattice-surgery.md#declare-the-operation-with-action)
develops this example in detail.

To specify a composite operation:

1. The author declares the quantum operation and classical results.
2. deq synthesizes compatible propagation and frame corrections.
3. deq checks the corrected joint channel, including signs, output stabilizers,
   and readout correlations.
4. An incompatible implementation fails instead of silently adopting a
   different logical operation.

## Example: Teleport a Logical State

The runnable [teleportation example](../examples/compose-repropagate/02_teleport_action.deq)
uses a `[[4,1,2]]` code. It prepares a second block in logical
$|0\rangle$, applies a transversal CNOT from the input to that block, then
measures the input block in X.

The output contains the input state up to a logical Z correction conditioned
on the measurement result. Simply composing preparation, CNOT, and measurement
does not specify that additional correction.

[Plain composition, intentionally without an outer contract](../examples/compose-repropagate/snippet_teleport_compose.deq)
<!-- deq-highlight-begin: ../examples/compose-repropagate/snippet_teleport_compose.deq -->
```deq
COMPOSE Teleport {
    INPUT Code 0
    PrepareZero 1
    CNOT 0 1
    MeasureX 0
    OUTPUT Code 1
}
```
<!-- deq-highlight-end: ../examples/compose-repropagate/snippet_teleport_compose.deq -->

The children's own `ACTION` blocks remain valid, but they do not assert that
the whole protocol is identity. To see the missing correction, prepare logical
$|+\rangle$ and measure X after teleportation. A Z byproduct changes
$|+\rangle$ to $|-\rangle$, so the expected-zero assertion can fail even without
noise. The [uncontracted example](../examples/compose-repropagate/01_teleport_logical.deq)
includes this test in its `Simulation` program.

Declare the intended channel instead:

[Identity with the retained random readout](../examples/compose-repropagate/snippet_teleport_compose_action.deq)
<!-- deq-highlight-begin: ../examples/compose-repropagate/snippet_teleport_compose_action.deq -->
```deq
COMPOSE Teleport {
    INPUT Code 0
    PrepareZero 1
    CNOT 0 1
    MeasureX 0
    OUTPUT Code 1
} ACTION {
    INPUT Code 0
    RX 1
    M 1
    OUTPUT Code 0
}
```
<!-- deq-highlight-end: ../examples/compose-repropagate/snippet_teleport_compose_action.deq -->

Here `RX 1; M 1` produces one fair random bit on an auxiliary qubit. It
describes the classical result of the child `MeasureX`, while input and output
logical qubit 0 have identity action. The auxiliary is part of the
specification, not an extra physical operation.

The two bodies use different index spaces. `OUTPUT Code 1` in the composition
selects the second code-block wire, where the teleported state ends up.
`OUTPUT Code 0` in the action names the same logical qubit that entered its
`INPUT Code 0`: the contract is identity, independent of the physical route.
For a `[[n,k]]` code, each action port binds k logical indices, not n physical
indices or a COMPOSE wire label.

deq finds the required measurement-dependent Pauli-frame correction and checks
the full quantum/classical channel. If the physical implementation cannot
satisfy the declaration, compilation fails rather than selecting another
logical operation.

## Specify Random Results as Part of the Operation

The teleportation contract is unambiguous even though its readout is random.
It specifies **identity on the data together with a fair random classical bit
independent of that data**. The measurement results may vary from shot to shot;
the intended quantum/classical behavior does not depend on a solver's default
propagation choice.

Nor does a contract necessarily select a unique matrix representation.
Different physical parities or frame formulas can implement the same ideal
channel, for example when they differ by a valid check parity. `ACTION`
constrains the semantics; active `PROPAGATE` rows in the annotated gadget pin
the selected frame formulas and are checked against that action on recompilation.
An authored `READOUT` pins its parity apart from a possible constant sign
correction; `READOUT AUTO` explicitly asks the tool to find one.

This separation is intentional: write the action to describe what the gadget
or composition means, and pin lower-level equations when you need control over
the particular implementation.

## Readout Count and Order Do Not Change

`COMPOSE` returns all child readouts in their existing order, with or without
an `ACTION`. The outer action must produce the same number of measurement
results. It does not hide readouts or change `rec[-k]` indexing.

A child may use [`READOUT AUTO`](language-basics.md#choosing-or-inferring-a-readout)
to infer its local equation from its own action. That equation is resolved
before composition. The parent retains it, including earlier frame dependencies,
rather than treating the child placeholder as a fresh inference request.

Inherited linear readout equations are preserved as well. A later child's logical
readout may include physical outcomes from an earlier child's frame update;
it is not necessarily just the later child's local measurement parity.
As with gadget actions, constant frame and readout sign corrections may change
to implement the declared outer channel.

Use the action circuit to describe the actual joint behavior:

| Classical results | Action on an unused auxiliary qubit |
| ----------------- | ------------------------------------ |
| One deterministic zero | `MPAD 0` |
| One fair random bit | `RX 6; M 6` |
| Two independent fair bits | `REPEAT 2 { R 6 MX 6 }` |
| Two equal fair bits | `RX 6; M 6; M 6` |
| Three results `(a, b, b)` with independent fair `a, b` | `R 6; MX 6; M 6; M 6` |

These are contracts, not padding. The verifier rejects equal readout counts
with incorrect correlations. A measurement carrying information about logical
data, such as `MZZ`, must be modeled as that measurement rather than an
independent random bit.

For Bell-pair teleportation, the corrected quantum channel is identity and the
two Bell outcomes are independent fair bits:

```deq
ACTION {
    INPUT SurfaceCode 0
    REPEAT 2 {
        R 1
        MX 1
    }
    OUTPUT SurfaceCode 0
}
```

Port declarations use logical qubit indices, just as in gadget actions.
Auxiliary indices must not collide with data indices.

## Understand the Composite Boundary

| Aspect | Plain `COMPOSE` | `COMPOSE` with `ACTION` |
| ------ | --------------- | ---------------------- |
| Physical circuit and port wiring | Child implementations | Same |
| Finished and unfinished checks | Merged child checks | Same merged check basis |
| Readout number, order, and inherited linear equations | Preserved | Preserved and checked against the contract |
| Propagation and frame corrections | Matrix composition | Synthesized for the whole contract |
| Circuit-noise and loss footprints | Composed child models | Reprojected using the new propagation |

Children may have their own actions, and compositions may nest. Child contracts
are still checked. An outer contract is authoritative at its own boundary:
it can choose additional or different frame corrections, rather than pinning
every child propagation row. This is how it expresses teleportation identity
without requiring a manual `CONDITIONAL`.

Explicit `ERROR` and `LOSS` models lack physical fault-site information.
They can be retained when synthesis leaves the linear propagation unchanged
(constant frame shifts are harmless). If they would need reprojection, deq
reports an error instead of silently dropping them. Use circuit-level noise
for that synthesis, or plain composition to retain the abstract model.

## Verify the Contract and Inspect the Frame

Use a full decoder build (`deq transpile`, `deq annotate`, or
`build_jit_library`) to check logical contracts. Program-only construction
and raw `Sampler` initialization export the physical circuit without ACTION
analysis. Accessing `sampler.library` performs the deferred full build.
Successful raw sampling alone is not evidence that an action was verified.

From `examples/compose-repropagate/`:

```sh
deq transpile 02_teleport_action.deq --program Simulation
deq annotate 02_teleport_action.deq
deq simulate ler 02_teleport_action.deq --program Simulation \
    --simulator qdk --shots 32 --batch-size 32 --jobs 1
```

The noiseless simulation should report zero logical errors. Its logical
$|+\rangle$ input and X readout are important: testing only $|0\rangle$ with
a Z readout would miss the absent Z-frame correction. Use assertions that
exercise the intended logical operation, alongside noisy error-rate experiments.

Annotation renders the composition as a flat gadget, retains its `ACTION`,
and emits active `PROPAGATE` rows. Those rows pin the chosen implementation;
recompilation checks them against the action:

[Annotated composite contract](../examples/compose-repropagate/snippet_teleport_annotated.deq)
<!-- deq-highlight-begin: ../examples/compose-repropagate/snippet_teleport_annotated.deq -->
```deq
@GTYPE(5)
@CHECKS("manual", verify=0)
GADGET Teleport {
    INPUT Code 0 1 2 3
    R 4 5 6 7
    MPP X4*X5*X6*X7
    CX 0 4 1 5 2 6 3 7
    MX 0 1 2 3
    READOUT M1 M3  # IN0.LZ0
    CHECK M4 M3 M2 M1 M0 IN0.S2
    OUTPUT Code 4 5 6 7
    CHECK OUT0.S0 IN0.S0
    CHECK OUT0.S1 IN0.S1
    CHECK OUT0.S2 M0
    PROPAGATE OUT0.LZ0 FROM IN0.LZ0 M1 M3
    PROPAGATE OUT0.LX0 FROM IN0.LX0

    # --- statistics ---
    # finished checks: 1
    #   weight distribution: { 6:1 }
    # unfinished checks: 3
    #   weight distribution: { 2:3 }
    # errors: 0
} ACTION {
    INPUT Code 0
    RX 1
    M 1
    OUTPUT Code 0
}
```
<!-- deq-highlight-end: ../examples/compose-repropagate/snippet_teleport_annotated.deq -->

The generated checks retain their original indices and round-to-round
structure. Recompiling the annotated file verifies the same contract and
preserves its decoding model.

For deliberately explicit frame updates, `CONDITIONAL` remains available in
plain compositions and programs. See the
[conditional-correction chapter](conditional-correction.md) for that style and
[lattice surgery](lattice-surgery.md#declare-the-operation-with-action) for
distinguishing measurement from measure-and-reset.

## Migrating from `@REPROPAGATE`

For an older composition using the removed decorator:

1. Remove `@REPROPAGATE`, keeping the child calls and port wiring.
2. Add an `ACTION` after the closing brace that describes the intended logical
   operation and every child readout in order, including their correlations.
3. Rebuild, inspect the annotation, and run a noiseless program with assertions
   for that operation.

Choose the action from the protocol's intended behavior; there is no universal
replacement action for the decorator.
