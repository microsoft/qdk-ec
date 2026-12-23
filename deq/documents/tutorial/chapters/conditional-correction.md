# Conditional Pauli Corrections: the `CONDITIONAL` Statement

A decoded measurement can determine which logical Pauli correction a protocol
needs. `CONDITIONAL` expresses that correction explicitly as a Pauli-frame
update inside a `COMPOSE` or `PROGRAM` body:

```
CONDITIONAL rec[-2] Z0 2   # apply logical Z on wire 2 if logical readout rec[-2] = 1
```

Here `rec[-2]` refers to a decoded logical readout, and `Z0 2` selects logical
qubit 0 of code-block wire 2. The correction updates the Pauli frame; it does
not add a physical Z gate.

Alternatively, an [`ACTION` contract](compose-repropagate.md) describes the
intended operation and lets deq solve for the necessary frame updates. The
explicit-correction examples in this chapter omit an outer action so that you
can inspect and control those updates directly.

This chapter walks through Bell-pair logical teleportation — the canonical
measurement-based logical operation — and shows three equivalent ways to express
its Pauli frame correction: composite `ACTION`, COMPOSE-level `CONDITIONAL`, and
PROGRAM-level `CONDITIONAL`.  We then quantify each variant against physical noise
to show that the choice is purely about *how the correction is expressed in source*;
the runtime behavior is identical.

---

## Bell-pair logical teleportation in one figure

Three distance-3 rotated surface-code patches — the input patch carrying
$|\psi\rangle_L$ on wire 0 plus two ancillary patches on wires 1 and 2 — interact
as follows:

![Stim timeline of the Bell-pair teleportation: Bell prep on q1/q2, transversal CNOT and H on q0/q1, two measurements, then `X rec[1]` and `Z rec[0]` feedforward on q2](../examples/conditional-correction/teleport_timeline.png)

Each `q0` / `q1` / `q2` line in the diagram stands in for a full 9-qubit
distance-3 surface-code patch; the diagram is rendered at the logical-qubit
level so the Bell-pair preparation, Bell-basis measurement, and feedforward
corrections dominate the view rather than the syndrome-extraction noise inside
each patch.

In words:

1. The input patch `|ψ⟩_A` is on wire 0.
2. `PrepareBell 1 2` puts wires 1 and 2 into the logical Bell state
   $|\Phi^+\rangle_L = (|0_L 0_L\rangle + |1_L 1_L\rangle)/\sqrt{2}$ by preparing wire 1 in
   $|+_L\rangle$, wire 2 in $|0_L\rangle$, and applying a transversal logical CNOT
   from wire 1 to wire 2.
3. `MeasureBell 0 1` destructively measures wires 0 and 1 in the logical Bell basis
   by applying another transversal CNOT and then measuring wire 0 in X (giving
   $m_{XX} = \langle \bar X_0 \bar X_1\rangle$) and wire 1 in Z (giving
   $m_{ZZ} = \langle \bar Z_0 \bar Z_1\rangle$).
4. The post-measurement state on wire 2 is $X^{m_{ZZ}} Z^{m_{XX}} |\psi\rangle_L$ —
   the input state up to a Pauli frame that depends on the random Bell-measurement
   outcomes.

Step 4 is the measurement-conditioned Pauli frame: we need to apply $Z$ on wire 2
if $m_{XX} = 1$ and $X$ on wire 2 if $m_{ZZ} = 1$ for the gadget to act as logical
identity (i.e. wire 2 carries the same logical state that wire 0 had on input).

The Bell-pair building blocks are reusable, so we factor them out into the chapter's
shared library:

[`PrepareBell` and `MeasureBell` in the shared library](../examples/conditional-correction/snippet_prepare_bell.deq)
<!-- deq-highlight-begin: ../examples/conditional-correction/snippet_prepare_bell.deq -->
```deq
COMPOSE PrepareBell {
    PrepareX 0
    PrepareZ 1
    TransversalCNOT 0 1
    OUTPUT SurfaceCode 0
    OUTPUT SurfaceCode 1
} ACTION {
    RX 0
    R 1
    CX 0 1
    OUTPUT SurfaceCode 0
    OUTPUT SurfaceCode 1
}
```
<!-- deq-highlight-end: ../examples/conditional-correction/snippet_prepare_bell.deq -->

[`MeasureBell` destructively reads the Bell basis](../examples/conditional-correction/snippet_measure_bell.deq)
<!-- deq-highlight-begin: ../examples/conditional-correction/snippet_measure_bell.deq -->
```deq
COMPOSE MeasureBell {
    INPUT SurfaceCode 0
    INPUT SurfaceCode 1
    TransversalCNOT 0 1
    MeasureX 0
    MeasureZ 1
} ACTION {
    INPUT SurfaceCode 0
    INPUT SurfaceCode 1
    CX 0 1
    MX 0
    M 1
}
```
<!-- deq-highlight-end: ../examples/conditional-correction/snippet_measure_bell.deq -->

---

## Three ways to express the correction

Once the frame-correction bits are available, there are three idiomatic ways to absorb
them into the gadget so downstream code sees a clean logical-identity teleport.

All three variants below rely on a small but crucial deq feature — **concatenated
COMPOSE**: once you have declared a `COMPOSE` block, its name becomes callable from
inside any *later* `COMPOSE` (or `PROGRAM`) body just like a `GADGET`, so you can
build layered abstractions without inlining everything by hand. For example,
`PrepareBell` and `MeasureBell` are themselves `COMPOSE` blocks assembled
from lower-level gadgets, and the three teleport variants below invoke them by name
in the same way you would invoke a hand-written GADGET.  This lets each teleport
variant express the *whole* logical operation in five lines while the underlying
Bell-pair mechanics live once in the shared library.

### Variant 1 — ACTION: declare logical identity and the two Bell readouts

The composite contract requests logical identity on the data and two independent fair
classical outcomes. `REPEAT 2 { R 1 MX 1 }` specifies those Bell readouts on an
unused auxiliary; it adds no physical operations. deq derives the required
Pauli corrections from the whole implementation and checks the joint channel.

[`TeleportAction` with its joint-channel contract](../examples/conditional-correction/snippet_teleport_action.deq)
<!-- deq-highlight-begin: ../examples/conditional-correction/snippet_teleport_action.deq -->
```deq
COMPOSE TeleportAction {
    INPUT SurfaceCode 0
    PrepareBell 1 2
    MeasureBell 0 1
    OUTPUT SurfaceCode 2
} ACTION {
    INPUT SurfaceCode 0
    REPEAT 2 { R 1 MX 1 }
    OUTPUT SurfaceCode 0
}
```
<!-- deq-highlight-end: ../examples/conditional-correction/snippet_teleport_action.deq -->

This declares the intended operation rather than asking the transpiler to
choose one. All child readouts remain available in the same order. Their
correlations must match the action; matching counts alone is insufficient.
The same principle distinguishes the lattice-surgery joint measurement `MZZ`
from measure-and-reset, as shown in the
[lattice-surgery chapter](lattice-surgery.md#declare-the-operation-with-action).

### Variant 2 — COMPOSE-level `CONDITIONAL`

The `CONDITIONAL` statement applies a logical Pauli on a wire of the COMPOSE block,
conditioned on a previous logical readout:

[`TeleportConditional` with COMPOSE-level `CONDITIONAL`](../examples/conditional-correction/snippet_teleport_conditional.deq)
<!-- deq-highlight-begin: ../examples/conditional-correction/snippet_teleport_conditional.deq -->
```deq
COMPOSE TeleportConditional {
    INPUT SurfaceCode 0
    PrepareBell 1 2
    MeasureBell 0 1
    CONDITIONAL rec[-2] Z0 2
    CONDITIONAL rec[-1] X0 2
    OUTPUT SurfaceCode 2
}
```
<!-- deq-highlight-end: ../examples/conditional-correction/snippet_teleport_conditional.deq -->

Reading the body line by line:

| Line                              | Effect                                                                                                                  |
| --------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| `PrepareBell 1 2`                 | prepare $|\Phi^+\rangle_L$ on wires 1 and 2                                                                              |
| `MeasureBell 0 1`                 | destructively measure wires 0 and 1 in the Bell basis (2 logical readouts: $m_{XX}$, $m_{ZZ}$)                          |
| `CONDITIONAL rec[-2] Z0 2`        | apply logical $Z$ on logical qubit 0 of wire 2 iff $m_{XX} = 1$                                                          |
| `CONDITIONAL rec[-1] X0 2`        | apply logical $X$ on logical qubit 0 of wire 2 iff $m_{ZZ} = 1$                                                          |
| `OUTPUT SurfaceCode 2`            | wire 2 carries the teleported logical state                                                                              |

There is no mention of physical qubits anywhere in the body — the correction is
expressed purely at the logical level (which Pauli, which logical qubit, which wire).
The transpiler synthesizes a one-port identity gadget carrying a
`remote_conditional_correction` modifier for each CONDITIONAL; the canonicalizer then
folds each readout's measurement set into the affected output observable's
measurement deps.  The merged `logical_correction` matrix ends up empty (every
conditional contribution has been absorbed into `correction_propagation` /
`physical_correction`), and the runtime decoder still sees the readouts it needs to
apply the actual frame correction at decode time.

### Variant 3 — PROGRAM-level `CONDITIONAL`

The exact same statements can also live directly in a `PROGRAM` body, without a
wrapping `COMPOSE`:

[PROGRAM-level CONDITIONAL inline](../examples/conditional-correction/snippet_teleport_program_conditional.deq)
<!-- deq-highlight-begin: ../examples/conditional-correction/snippet_teleport_program_conditional.deq -->
```deq
PROGRAM TeleportProgramConditionalMemoryZ {
    PrepareZ 0
    PrepareBell 1 2
    MeasureBell 0 1
    CONDITIONAL rec[-2] Z0 2
    CONDITIONAL rec[-1] X0 2
    MeasureZ 2
    ASSERT_EQ rec[-1] 0
}
```
<!-- deq-highlight-end: ../examples/conditional-correction/snippet_teleport_program_conditional.deq -->

This is convenient for one-off circuits or for orchestrating conditional Pauli fix-ups
between unrelated gadgets, where you don't want to introduce a new named COMPOSE for
the sole purpose of carrying the correction.  Operationally, however, a PROGRAM-level
CONDITIONAL is *not* equivalent to its COMPOSE-level cousin: COMPOSE behaves like a
gadget body and the transpiler flattens each CONDITIONAL into the merged gadget's
propagation matrix offline, whereas PROGRAM keeps each gadget invocation as a separate
instruction and dispatches the conditional through the runtime system rather than
folding it into a matrix at transpile time.  See the
[`compose-gadgets`](compose-gadgets.md) chapter for the full COMPOSE vs PROGRAM
distinction.

---

## How the three variants compare

| Aspect                                | `ACTION` (Variant 1)                                  | COMPOSE-level `CONDITIONAL` (Variant 2) | PROGRAM-level `CONDITIONAL` (Variant 3) |
| ------------------------------------- | ----------------------------------------------------------- | --------------------------------------- | --------------------------------------- |
| Where the correction is declared      | Synthesized against an explicit joint-channel contract      | Inside the `COMPOSE` body                | Inside the `PROGRAM` body                |
| Source declaration | Quantum identity plus two random readouts                          | Two `CONDITIONAL` statements              | Two `CONDITIONAL` statements             |
| Does the user name physical qubits?  | No                                                          | No                                        | No                                       |
| Reusable as a sub-gadget?             | Yes, via the wrapping COMPOSE                                | Yes, via the wrapping COMPOSE             | No — lives at the top of the program     |
| Verification | Full corrected quantum/classical channel must match | Explicit frame update is preserved | Explicit frame update is executed |
| Where the correction is resolved | Whole-circuit synthesis | `merge()` absorption | Runtime dispatch |

All three produce a COMPOSE or PROGRAM that acts as logical identity on the teleported
state once the runtime applies the frame correction.  Variants 1 and 2 are merged
offline into verified/equivalent decoding behavior, while Variant 3 keeps
the conditional as a runtime instruction; the *logical-level* end-to-end behavior is
the same across all three.

---

## End-to-end verification

The COMPOSE-level CONDITIONAL fixture comes with a memory program that prepares the
input patch in $|0_L\rangle$, teleports it, then measures the output patch in the Z
basis:

[`TeleportConditionalMemoryZ` PROGRAM](../examples/conditional-correction/02_teleport_compose_conditional.deq)
<!-- deq-highlight-begin: ../examples/conditional-correction/02_teleport_compose_conditional.deq -->
```deq
# Variant 2 — COMPOSE-level CONDITIONAL.
#
# Same Bell-pair teleportation, but the Pauli frame correction is
# expressed as an explicit pair of ``CONDITIONAL`` statements at the
# logical level:
#
#     CONDITIONAL rec[-2] Z0 2   # if m_XX = 1, apply Z to output patch
#     CONDITIONAL rec[-1] X0 2   # if m_ZZ = 1, apply X to output patch
#
# No outer ACTION is needed for this explicit-correction variant. The transpiler injects a
# synthesized identity gadget carrying a
# ``remote_conditional_correction`` modifier for each statement; the
# canonicalizer folds the readout's measurement set into the affected
# output observable's measurement deps, yielding the same
# ``correction_propagation`` / ``physical_correction`` matrices as
# ``TeleportAction``.

IMPORT "00_teleportation_library.deq"

COMPOSE TeleportConditional {
    INPUT SurfaceCode 0
    PrepareBell 1 2
    MeasureBell 0 1
    CONDITIONAL rec[-2] Z0 2
    CONDITIONAL rec[-1] X0 2
    OUTPUT SurfaceCode 2
}

PROGRAM TeleportConditionalMemoryZ {
    PrepareZ 0
    TeleportConditional 0
    MeasureZ 0
    ASSERT_EQ rec[-1] 0
}
```
<!-- deq-highlight-end: ../examples/conditional-correction/02_teleport_compose_conditional.deq -->

After applying the conditional correction the teleport is logical identity on Z, so
the final `MeasureZ` reads `0` deterministically.  Running 20 noiseless shots
captures the random Bell-measurement outcomes and the always-zero terminal
measurement:

```sh
deq sample 02_teleport_compose_conditional.deq \
    --program TeleportConditionalMemoryZ \
    --shots 20 --noiseless --interpret --seed 42
```

The first few shots of `teleport_conditional_sample.txt` (excerpted):

```text
Readouts:
  TeleportConditional: READOUT m0 m1 m2 = 0  (m24 ⊕ m25 ⊕ m26)
  TeleportConditional: READOUT m0 m3 m6 = 1  (m33 ⊕ m36 ⊕ m39)
  MeasureZ: READOUT m0 m3 m6 = 0  (m33 ⊕ m36 ⊕ m39 ⊕ m42 ⊕ m45 ⊕ m48)
```

The two `TeleportConditional` readouts ($m_{XX}$ and $m_{ZZ}$ from `MeasureBell`)
flip randomly across shots, but the final `MeasureZ` reads `0` on every single shot:
the CONDITIONAL absorbed the frame correction into the canonical readout's
measurement set, so the deterministic logical bit comes out unchanged regardless of
which way the random bits fell.

The end-to-end runtime check is `deq simulate ler` (decoder + classical correction
applied for real):

```sh
deq simulate ler 02_teleport_compose_conditional.deq \
    --program TeleportConditionalMemoryZ \
    --shots 20 --batch-size 20 --seed 42
```

Output (excerpt of `teleport_conditional_simulate.txt`):

```text
=== Simulation Results ===
  Shots:          20
  Logical errors: 0
```

Zero logical errors over 20 noiseless shots — the runtime side of the pipeline
agrees with the canonicalizer-side absorption.

---

## Logical error rate under noise

The noiseless run above proves the gadget is *semantically* correct.  To show it is
also a useful *error-correcting* operation, we sweep the physical error rate of a
Stim SI1000 noise model and measure the surviving logical error rate (LER) of the
same `TeleportConditionalMemoryZ` program.

### One-command pipeline

`deq inject si1000` adds depolarizing/measurement noise of strength `p` to every
gate in a `.deq` file; `deq simulate ler` then runs the full transpile → compile →
runtime pipeline against a black-box relay-BP decoder:

```sh
# 1) Inject noise into the primitives fixture — the only file that
#    actually contains physical gates.  ``00_teleportation_library.deq``
#    and ``02_teleport_compose_conditional.deq`` contain only GADGET /
#    COMPOSE / PROGRAM invocations, so `deq inject si1000` has nothing
#    to attach noise to; we just ``cp`` them and rewrite the IMPORT
#    chain to redirect to the noisy fixture.  All three ``*.noisy.deq``
#    outputs are gitignored — regenerate them on demand.
deq inject si1000 ../../../../tests/circuit/surface_code/surface_code_d3.deq \
    --p 1e-4 --out surface_code_d3.noisy.deq
cp 00_teleportation_library.deq        00_teleportation_library.noisy.deq
cp 02_teleport_compose_conditional.deq 02_teleport_compose_conditional.noisy.deq
sed -i 's|"../../../../tests/circuit/surface_code/surface_code_d3.deq"|"surface_code_d3.noisy.deq"|' \
    00_teleportation_library.noisy.deq
sed -i 's|"00_teleportation_library.deq"|"00_teleportation_library.noisy.deq"|' \
    02_teleport_compose_conditional.noisy.deq

# 2) Run the LER simulator.
deq simulate ler 02_teleport_compose_conditional.noisy.deq \
    --program TeleportConditionalMemoryZ \
    --shots 3000000 --errors 200 --batch-size 5000 --seed 42
```

At physical error rate $p = 1 \times 10^{-4}$ this prints:

```text
=== Simulation Results ===
  Shots:          3000000
  Logical errors: 22
  Error rate:     7.333333e-06
```

so the gadget's surviving LER is $\approx 7.3 \times 10^{-6}$ — **a factor of ≈14
below the physical error rate**, comfortably more than one order of magnitude.

### LER vs. physical error rate sweep

Repeating the sweep over five noise rates traces out the standard sub-threshold
scaling for the rotated $d=3$ surface code under SI1000:

| Physical rate $p$ | LER $(\bar Z$-basis memory) | $\mathrm{LER}/p$ |
| ----------------- | --------------------------- | ----------------- |
| $1.0\times 10^{-3}$ | $7.85 \times 10^{-4}$  | $0.79$            |
| $5.0\times 10^{-4}$ | $1.98 \times 10^{-4}$  | $0.40$            |
| $3.0\times 10^{-4}$ | $7.09 \times 10^{-5}$  | $0.24$            |
| $2.0\times 10^{-4}$ | $3.17 \times 10^{-5}$  | $0.16$            |
| $1.0\times 10^{-4}$ | $7.33 \times 10^{-6}$  | $0.07$            |

(3 M shots per row, `--seed 42`, with `--errors 200` early-stop.)

At $p \approx 10^{-3}$ we are close to the SI1000 threshold and the protection is
weak; halving the noise to $5 \times 10^{-4}$ already brings the LER below physical;
by $10^{-4}$ the gap is over an order of magnitude. The ACTION, COMPOSE-level
CONDITIONAL, and PROGRAM-level CONDITIONAL variants implement equivalent
decoding problems for this teleportation protocol.

---

## Where `CONDITIONAL` isn't enough

Explicit corrections require the author to derive the intended byproducts.
When the same physical body admits different logical interpretations, it is
clearer to state the intended channel directly. The
[lattice-surgery ACTION example](lattice-surgery.md#declare-the-operation-with-action)
declares a joint-Z measurement, rather than maintaining manual propagation
rows to distinguish it from measure-and-reset.

---

## When to Use CONDITIONAL or ACTION

Use `ACTION` when the whole logical operation is known and you want deq to
find and verify its corrections. Use `CONDITIONAL` when the correction itself
is part of the program or protocol you want to write explicitly.

| Requirement | Choose |
| ----------- | ------ |
| State the whole quantum/classical channel and verify it | `COMPOSE ... ACTION { ... }` |
| Spell out a Pauli update using an earlier decoded result | `CONDITIONAL` |
| Choose later operations interactively from decoded results | PROGRAM-level or runtime control |
| Preserve child propagation and an abstract noise model unchanged | Plain `COMPOSE` |

These approaches can implement the same channel without choosing identical
matrix representatives. Annotation shows the resulting formulas, and
end-to-end tests compare the decoded behavior.

An outer action is authoritative for the composite boundary. Child actions
remain checked, but their frame choices are not fixed constraints on the outer
synthesis. Existing readout dependencies, including those introduced by
conditional corrections, remain part of the readout stream.

---

## Summary

| Concept                                                | Purpose                                                                                                              |
| ------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| Pauli frame correction in measurement-based logical operations | A bit derived from mid-circuit measurements that must be applied to a downstream logical observable           |
| `COMPOSE ... ACTION { ... }`                           | Declare the full logical channel and synthesize verified corrections                                                |
| `CONDITIONAL rec[-k] <paulis> <wire>` in `COMPOSE`     | Logical-level intent; wraps a sub-gadget that exposes the readout, no physical-qubit names at the call site         |
| `CONDITIONAL rec[-k] <paulis> <wire>` in `PROGRAM`     | Same expression inline in the program body, no wrapping COMPOSE needed                                                |
| What changes in the merged matrices                    | The conditional readout's measurement set is folded into the affected logical row of `correction_propagation` / `physical_correction` |
| What stays the same                                    | The readout itself is preserved — the decoder needs it to apply the frame correction at runtime                       |
| When you reach for `CONDITIONAL`                       | When you want the correction visible in source or controlled at program level |
| LER at $d = 3$, $p = 10^{-4}$                          | Bell-pair teleport gets $\approx 7 \times 10^{-6}$ — over an order of magnitude below physical                        |

Related chapters:

- [Lattice Surgery: The Joint-$\bar Z$ Measurement](lattice-surgery.md) — the follow-on chapter where a joint-parity merge forces `CONDITIONAL` *and* hand-written `PROPAGATE` rows, and where restructuring the merge into single-SE-round GADGETs is what recovers fault tolerance.
- [Composite ACTION](compose-repropagate.md) — verified quantum and classical contracts without changing the child readout interface.
