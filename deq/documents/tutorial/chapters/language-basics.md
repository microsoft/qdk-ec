# deq Language Basics

The deq language is a domain-specific language (DSL) for defining quantum error correction
codes, logical gadgets, and logical programs. Its key promise: **you declare the logical
action and its physical circuit, and deq derives the detector checks, classical
Pauli-frame corrections, and decoding hypergraph**.

If you've used [Stim](https://github.com/quantumlib/Stim) to build custom QEC
circuits, two recurring tasks will be familiar: finding the measurement parities
to annotate as `DETECTOR`s, and working out the measurement-dependent Pauli
corrections that make a gadget implement the intended logical operation.
Both require careful bookkeeping of stabilizer propagation, round boundaries,
and measurement records. Maintaining that bookkeeping becomes harder as circuits
grow or their schedules and logical operations change.

deq automates both tasks for Clifford gadgets:

1. **Detector discovery.** Declare the input and output codes and write the
   physical circuit. deq derives the checks and analyzes which faults flip them.
2. **Classical Pauli-frame corrections.** Declare the intended logical operation
   in an [`ACTION` block](#declaring-the-logical-action). deq finds compatible
   frame-update equations and verifies the corrected logical channel, including
   its readouts. If no compatible correction exists, compilation reports an error.

You specify the operation you want, rather than deriving and maintaining its
detector parities and byproduct-correction formulas by hand.

A **check** is a parity of measurement results with a known value in the absence
of noise. A deviation from that value is a syndrome bit that helps the decoder
locate errors. deq derives these checks from a gadget's physical circuit and its
declared input and output codes, then determines which faults can flip them.

Physical instructions use familiar Stim-compatible syntax. Start with small
gadgets, such as preparation, one syndrome-extraction round, and measurement.
The physical Clifford analysis runs offline for each gadget. The
[JIT compiler](jit-basics.md) connects their decoding models as the logical
program is assembled.

For repeated syndrome extraction, use `COMPOSE` to connect per-round gadgets.
This preserves the round boundaries in the decoding model and reuses the same
gadget definitions in both offline compilation and runtime stream decoding.
Large logical programs can therefore be assembled from verified building blocks,
without manually reconstructing their detector annotations and frame corrections
for every circuit.

This chapter walks through the language from the simplest example to the full feature set.

---

## Setting Up: Syntax Highlighting

Before writing `.deq` files, install a syntax-highlighting extension for your editor.
It makes `.deq` files much more readable — keywords, Pauli operators, measurement
references, and code parameters are all color-coded.

### VS Code

The [Microsoft Quantum Development Kit (QDK)](https://marketplace.visualstudio.com/items?itemName=quantum.qsharp-lang-vscode)
extension includes `.deq` language support. Install it from the VS Code
Extensions view, or from the command line:

```sh
code --install-extension quantum.qsharp-lang-vscode
```

After installation, any `.deq` file opened in VS Code has syntax highlighting
automatically.

To use the newest syntax highlighting from a local qdk-ec checkout, install the
standalone DEQ extension from source instead. From the repository root:

```sh
cd deq/deq/circuit/vscode-deq
npx --yes @vscode/vsce package
code --install-extension vscode-deq-0.1.0.vsix --force
```

Reload VS Code after installing the generated VSIX. This source-install path is
preferred when testing language changes that have not reached the published QDK
extension yet.

### Emacs

Requires Emacs 30.1 or later. Install by:

```elisp
(use-package deq-mode
  :load-path "/path/to/deq/deq/circuit/emacs-deq"
  :mode ("\\.deq\\'" . deq-mode))
```

Any file ending in `.deq` will then open in `deq-mode` automatically.

---

## Defining a QEC Code

Every `.deq` file starts with a `CODE` definition — the mathematical specification of a
quantum error correction code:

[A minimal repetition code definition](../examples/language/01_prepare_measure.deq)
<!-- deq-highlight-begin: ../examples/language/01_prepare_measure.deq -->
```deq
# A minimal example: prepare and measure a repetition code
# No noise, no syndrome extraction — just the simplest possible circuit

CODE RepetitionCode [[3,1,1]] {
    LOGICAL X0*X1*X2 Z0*Z1*Z2
    STABILIZER Z0*Z1 Z1*Z2
}

GADGET PrepareZ {
    R 0 1 2
    OUTPUT RepetitionCode 0 1 2
} ACTION {
    RZ 0
    OUTPUT RepetitionCode 0
}

GADGET MeasureZ {
    INPUT RepetitionCode 0 1 2
    M 0 1 2
    READOUT rec[-3] rec[-2] rec[-1]
} ACTION {
    INPUT RepetitionCode 0
    MZ 0
}

PROGRAM Simulation {
    PrepareZ 0
    MeasureZ 0
    ASSERT_EQ rec[-1] 0
}
```
<!-- deq-highlight-end: ../examples/language/01_prepare_measure.deq -->

The `CODE` block has three parts:

| Keyword                         | Purpose                                                                                                                                                                                    |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `CODE RepetitionCode [[3,1,1]]` | Declares a code named `RepetitionCode` with parameters $[[n, k, d]] = [[3, 1, 1]]$. The distance $d$ is optional and not used by the system — it's for documentation                       |
| `LOGICAL X0*X1*X2 Z0*Z1*Z2`     | Specifies the logical operators. Each space-separated entry is one logical operator pair (X and Z for each logical qubit). Pauli products use `*` notation: `X0*X1*X2` means $X_0 X_1 X_2$ |
| `STABILIZER Z0*Z1 Z1*Z2`        | Lists the stabilizer generators, space-separated. `Z0*Z1` means $Z_0 Z_1$                                                                                                                  |

The `CODE` definition is pure mathematics — no physical circuit, no noise, no
implementation details. It tells the transpiler what stabilizers to track at port boundaries
(these become the virtual stabilizer measurements described in the
[JIT chapter](jit-basics.md)).

---

## Your First Gadgets: PrepareZ and MeasureZ

A `GADGET` pairs a physical circuit with an `ACTION` describing the logical operation.
The transpiler finds propagation rules satisfying that action or reports a mismatch.
The physical circuit syntax is
**Stim-compatible** — if you have existing Stim circuits, you can paste them directly into
a `GADGET` block.

The file shown above contains both gadgets and a program. Let's break down each part:

### PrepareZ

[PrepareZ gadget](../examples/language/snippet_prepare.deq)
<!-- deq-highlight-begin: ../examples/language/snippet_prepare.deq -->
```deq
GADGET PrepareZ {
    R 0 1 2
    OUTPUT RepetitionCode 0 1 2
} ACTION {
    RZ 0
    OUTPUT RepetitionCode 0
}
```
<!-- deq-highlight-end: ../examples/language/snippet_prepare.deq -->

| Line                          | Meaning                                                                                                                                                            |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `GADGET PrepareZ {`           | Declares a gadget named `PrepareZ`                                                                                                                                 |
| `R 0 1 2`                     | Reset qubits 0, 1, 2 to $\lvert 0 \rangle$ (Stim instruction)                                                                                                      |
| `OUTPUT RepetitionCode 0 1 2` | Declares an output port of type `RepetitionCode`, mapping physical qubits 0, 1, 2 to the code's logical qubits. This is how the gadget "exports" the encoded state |
| `ACTION { RZ 0 OUTPUT RepetitionCode 0 }` | Declares preparation of logical $\lvert 0 \rangle$; the action uses one logical qubit rather than three physical qubits |

PrepareZ has **no input ports** (it creates a fresh state) and **no measurements** (reset
is not a measurement). It has one output port.

### MeasureZ

[MeasureZ gadget](../examples/language/snippet_measure.deq)
<!-- deq-highlight-begin: ../examples/language/snippet_measure.deq -->
```deq
GADGET MeasureZ {
    INPUT RepetitionCode 0 1 2
    M 0 1 2
    READOUT rec[-3] rec[-2] rec[-1]
} ACTION {
    INPUT RepetitionCode 0
    MZ 0
}
```
<!-- deq-highlight-end: ../examples/language/snippet_measure.deq -->

| Line                              | Meaning                                                                                                                                |
| --------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `INPUT RepetitionCode 0 1 2`      | Declares an input port: the gadget receives an encoded state on physical qubits 0, 1, 2                                                |
| `M 0 1 2`                         | Measure all 3 data qubits (Stim instruction)                                                                                           |
| `READOUT rec[-3] rec[-2] rec[-1]` | Defines a logical readout as the XOR of the 3 most recent measurements. `rec[-k]` references the $k$-th most recent measurement record |
| `ACTION { INPUT RepetitionCode 0 MZ 0 }` | Declares a destructive logical Z measurement; its outcome is bound to the physical `READOUT` |

MeasureZ has **one input port** and **no output ports** (the encoded state is consumed by
measurement).

### The PROGRAM Block

[Program block](../examples/language/snippet_program.deq)
<!-- deq-highlight-begin: ../examples/language/snippet_program.deq -->
```deq
PROGRAM Simulation {
    PrepareZ 0
    MeasureZ 0
    ASSERT_EQ rec[-1] 0
}
```
<!-- deq-highlight-end: ../examples/language/snippet_program.deq -->

A `PROGRAM` defines a sequence of gadget applications at the **logical level**. The
numbers after gadget names are code block indices (not physical qubit indices) — each
code block is an instance of a `CODE` type that may contain multiple logical qubits
(this distinction is irrelevant for $k = 1$ codes but essential for qLDPC codes with
$k > 1$; see [codes with multiple logical qubits](codes-multi-logical.md)):

| Line                  | Meaning                                                                                                                                                                    |
| --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `PrepareZ 0`          | Instantiate PrepareZ on code block 0                                                                                                                                       |
| `MeasureZ 0`          | Instantiate MeasureZ on code block 0, connecting its input to PrepareZ's output                                                                                            |
| `ASSERT_EQ rec[-1] 0` | Assert that the most recent logical readout equals 0 (preparing $\lvert 0 \rangle$ and measuring Z should give 0). This defines the logical error criterion for simulation |

Reusable subprograms must declare every external boundary using
`INPUT CodeName wire` and `OUTPUT CodeName wire`. Each declaration names one
code-block wire; declaration order determines the call's argument order.
The compiler checks both wiring and code types, including pass-through calls.
Missing declarations mean **zero ports**, never inferred ports: using an
undeclared input or leaving an undeclared live output raises `ValueError`.

The simulation entry program is closed: it prepares its own inputs and consumes
all outputs, so it needs no port declarations. Invoke an open subprogram from
such a closed entry program. See the [CNOT example](decoder-performance.md#what-one-cnot-becomes)
for a two-input, two-output subprogram with an internal ancilla.

PROGRAM calls can also carry a wall-clock schedule (`@START`, `@DELAY`); see
[timed simulation for decoder speed evaluation](timed-simulation.md).

### Custom metadata

Metadata is an extension point for tools and custom coordinators. It carries
tool- and user-defined information from DEQ source into `.deq.jit` and
`.deq.bin`, so a new coordinator can use that information without modifying
the DEQ transpiler frontend. The frontend preserves the data; its consumer
defines its meaning.

`@METADATA(key=value, ...)` attaches information for your own tools to the
following definition or statement. Values are JSON-like: strings, numbers,
`true`, `false`, `null`, arrays, and objects with quoted keys:

```deq
@METADATA(mytool_code={"family": "repetition", "tags": ["demo", null]})
CODE Bit [[1,1]] {
    @METADATA(mytool_logical={"label": "data"})
    LOGICAL X0 Z0
}

@METADATA(mytool_type={"calibration": {"revision": 3}}, label="readout")
# @METADATA(notes="temporarily disabled")
@METADATA(enabled=true)
GADGET Read {
    INPUT Bit 0
    @METADATA(mytool_measurement={"basis": "Z"})
    M 0
    @METADATA(mytool_readout={"label": "result"})
    READOUT M0
}
```

Several decorators can annotate one target, which makes it easy to comment one
out. The annotations survive into `.deq.jit` and `.deq.bin` files:

| Source target | Metadata destination |
| --- | --- |
| CODE | Port type |
| LOGICAL | Both logical observables of that declaration |
| STABILIZER | Each declared JIT stabilizer and its selected observable |
| GADGET / COMPOSE | Gadget type |
| INPUT / OUTPUT inside GADGET or COMPOSE | Gadget-type port |
| Measurement instruction | Each measurement it produces |
| CHECK / READOUT / ERROR / LOSS | Corresponding check, readout, error, or loss record |
| Selected PROGRAM definition | Output library |
| GADGET / COMPOSE call inside PROGRAM | Gadget instance |

Metadata on a PROGRAM call or REPEAT block is inherited by the gadget calls
inside it, and an inner annotation overrides an outer one with the same key.
COMPOSE boundary ports inherit metadata from their constituent ports; explicit
annotations on the COMPOSE's INPUT/OUTPUT override matching keys. Annotation
output preserves these effective port values, including through nested COMPOSEs.
Statements without a record to carry metadata, such as corrections and
assertions, reject it. Keys must be identifiers; prefix yours with your tool's
name to avoid collisions with other tools.

The compiler-owned keys `loss_strategy` and `private_gadgets`, and `co`,
`co_pauli` and `co_skip`, which describe mutually exclusive errors and losses,
are protected: regular `@METADATA` rejects
them on every target, including programmatically constructed definitions. Other
keys stay flat in the destination metadata; they are not moved into a namespace.

The gadget-instance key `timing` holds the schedule written from `@START` and
`@DELAY`. It is reserved for them: a PROGRAM call rejects `timing` from
`@METADATA` or `@METADATA_OVERRIDE`, including inherited metadata.

Use `@METADATA_OVERRIDE(key=value, ...)` only when intentionally replacing
compiler-owned data, for example for a custom consumer with configuration the
current compiler does not support:

```deq
@METADATA_OVERRIDE(loss_strategy={"custom_consumer": "future_strategy"})
PROGRAM CustomRun {}
```

This opt-in writes the supplied value unchanged (replacing the entire value at
that key), including unsupported configuration. It does **not** make the current
runtime support that configuration: built-in consumers may reject it. Both
decorators use the same value validation and inheritance rules; duplicate keys
on one target are rejected even across the two forms. Explicit overrides survive
inheritance and annotation/reparse, with compiler-owned keys rendered using
`@METADATA_OVERRIDE`.

Selecting a PROGRAM against an existing JIT library replaces its instructions
and root metadata rather than appending to the previous program. Only the
compiler-owned root keys `loss_strategy` and `private_gadgets` are retained;
the selected PROGRAM's annotations are then applied, including explicit
overrides. Gadget, type, and port metadata is unaffected. Other root metadata,
including data added by external tools, must be supplied again for the selected
program or added after compilation.

Overrides are destructive: the library does not retain previous values. A
compiler-owned value explicitly overwritten by an earlier PROGRAM remains the
baseline for subsequent compilation unless overridden again. To recover the
original compiler configuration, use the original library or rebuild it from
source. Built-in simulation validates the effective loss configuration after
PROGRAM selection and rejects unsupported values.

### What the Transpiler Produces

Run the JIT transpiler:
```sh
deq transpile 01_prepare_measure.deq --out 01_prepare_measure.deq.jit --program Simulation
```

The transpiler produces a `.deq.jit` binary (for the runtime) and a `.deq.jit.txt`
human-readable dump. The rest of this section walks through the output format — if you
haven't read the [JIT chapter](jit-basics.md) yet, feel free to skip ahead to
[Adding Noise](#adding-noise) and come back later.

**Port type** — the transpiler extracted the stabilizers from the `CODE` definition:
```protobuf
port_types {
  base { ptype: 1, name: "RepetitionCode"
    observables { tag: "X0*X1*X2" }
    observables { tag: "Z0*Z1*Z2" }
  }
  stabilizers { tag: "Z0*Z1" }
  stabilizers { tag: "Z1*Z2" }
}
```

**PrepareZ** — no measurements, no finished checks, but 2 unfinished checks (one per
stabilizer). No errors because there's no noise:
```protobuf
gadget_types {
  base { gtype: 1, name: "PrepareZ"
    outputs { ptype: 1 }
    # ... matrices omitted ...
  }
  unfinished_checks { base { tag: "CHECK m0" } }
  unfinished_checks { base { tag: "CHECK m1" } }
  # no errors — no noise in this example
}
```

**MeasureZ** — 3 physical measurements, 2 finished checks (auto-derived from the
stabilizers), no unfinished checks (no output port):
```protobuf
gadget_types {
  base { gtype: 2, name: "MeasureZ"
    measurements { tag: "M 0" }
    measurements { tag: "M 1" }
    measurements { tag: "M 2" }
    inputs { ptype: 1 }
    readouts { tag: "READOUT m0 m1 m2"
      measurement_indices: 0  measurement_indices: 1  measurement_indices: 2
    }
    # ... matrices omitted ...
  }
  finished_checks {
    base { tag: "CHECK m0 m2 m3" }
    measurements { input_port: 0 }                    # v₀ⁱⁿ (virtual)
    measurements { }                                  # physical measurement 0
    measurements { measurement_index: 1 }             # physical measurement 1
  }
  finished_checks {
    base { tag: "CHECK m1 m3 m4" }
    measurements { input_port: 0  measurement_index: 1 }  # v₁ⁱⁿ (virtual)
    measurements { measurement_index: 1 }             # physical measurement 1
    measurements { measurement_index: 2 }             # physical measurement 2
  }
  # no errors — no noise
}
```

> **Reading protobuf text format:** In protobuf's text format, fields with default values
> (0 for integers, empty for strings) are omitted. For example,
> `measurements { }` means `measurement_index: 0` and no `input_port` — i.e., physical
> measurement 0. Similarly, `measurements { measurement_index: 1 }` means physical
> measurement 1. When you see `measurements { input_port: 0 }`, it means input port 0,
> stabilizer 0 (since `measurement_index` defaults to 0).

The transpiler **automatically discovered** the checks $c_0 = v_0^{\text{in}} \oplus m_0
\oplus m_1$ and $c_1 = v_1^{\text{in}} \oplus m_1 \oplus m_2$ — these are exactly the
stabilizer parity checks from the [deq-bin chapter](bin-basics.md). You didn't have
to write a single `DETECTOR` annotation.

---

## Declaring the Logical Action

The physical circuit alone does not always determine which logical operation
you intend. Measurements can leave several valid Pauli-frame conventions,
and absorbing a measurement result can turn a measurement into a
measure-and-reset operation. State-preparation signs matter too: preparing
logical `|1>` is not the same contract as preparing `|0>`.

Write the logical contract after the physical body:

```deq
GADGET PrepareOne {
    R 0 1 2
    X 0 1 2
    OUTPUT RepetitionCode 0 1 2
} ACTION {
    R 0
    X 0
    OUTPUT RepetitionCode 0
}
```

**What if we remove `X 0 1 2` from the physical body?** Surprisingly, this
gadget still prepares logical $|1\rangle_L$ as specified by its ACTION.
The physical register is then $|000\rangle$, not $|111\rangle$, but deq
supplies a logical X correction in the **Pauli frame**. The frame records a
correction to account for when propagating the logical state and interpreting
later measurements; it does not insert a physical X gate.

All four combinations are valid. Keeping the resets and output declarations
above, and assuming no noise:

| Physical `X 0 1 2` | ACTION `X 0` | Physical state | Output Pauli frame | Corrected logical state |
| --- | --- | --- | --- | --- |
| Absent | Absent | $\lvert000\rangle$ | Identity | $\lvert0\rangle_L$ |
| Absent | Present | $\lvert000\rangle$ | Logical X | $\lvert1\rangle_L$ |
| Present | Absent | $\lvert111\rangle$ | Logical X | $\lvert0\rangle_L$ |
| Present | Present | $\lvert111\rangle$ | Identity | $\lvert1\rangle_L$ |

Thus **ACTION selects the logical state; the physical circuit determines which
frame correction is needed**. A raw Z measurement distinguishes $|000\rangle$
from $|111\rangle$, but the frame-corrected logical Z readout is determined by
the ACTION: zero without its `X 0`, one with it.

This works because the two preparations differ by a logical Pauli. ACTION
cannot turn an arbitrary physical circuit into any requested operation: if no
compatible Pauli-frame correction exists, deq rejects the contract.

The gadget body describes physical qubits. The action describes logical
qubits: an `INPUT` or `OUTPUT` of a `[[n,k]]` code takes **k indices** in
`ACTION`, rather than the physical body's n indices. Port codes and their
order must match the corresponding physical ports. Input indices must be
disjoint across input ports, as must output indices across output ports.
An identity action contains only its input and output ports; preparation has
no input, and destructive measurement has no output.

Use ideal Clifford gates, resets, measurements, measurement-controlled Pauli
gates, and `REPEAT` in the action. Each measurement result in the action
corresponds, in order, to one physical `READOUT` declaration. Internal syndrome
measurements need no counterpart in `ACTION`.

For example, the lattice-surgery merge ends with:

```deq
} ACTION {
    INPUT SurfaceCode 0
    INPUT SurfaceCode 1
    MZZ 0 1
    OUTPUT SurfaceCode 0
    OUTPUT SurfaceCode 1
}
```

Its physical body supplies one `READOUT` for the joint parity. The action
explicitly says to **retain the measured branch**, not reset its parity.

deq synthesizes input-frame propagation, measurement-dependent output
corrections, and constant sign corrections, including readout signs. It then
compares the corrected joint channel with the declaration, including the
output stabilizers and correlations between readouts. Both decode and
simulation views must satisfy the contract. An incompatible circuit raises
an error naming the gadget instead of silently adopting another action.
Pauli differences can be realized virtually; a missing logical Hadamard, for
example, cannot be repaired by a Pauli frame.

`deq annotate` retains an authored `ACTION` and emits active `PROPAGATE`
statements for its chosen frame formulas. Recompiling checks that those
specific rows satisfy the action, rather than choosing new rows. This also
keeps the annotation's explicit error metadata in the same frame convention.
Without an authored action, annotation emits propagation but does not invent
an `ACTION` declaration. Noise injection modifies only the physical body.

To inspect a gadget's compiled logical operation or obtain a candidate ACTION
for a gadget without one, see
[Inspecting and Inferring Logical Actions](logical-action.md).

### Choosing or Inferring a Readout

The action can invert a logical measurement without changing the physical
measurement or hand-writing a sign correction. For example, `M !0` in the
action asks for the inverted logical Z result. If the physical body says
`M 0; READOUT M0`, deq preserves `M0` and adds the required virtual sign flip.
Annotation emits that correction as executable `READOUT M0 FLIP`, not only
as a comment.

Use `READOUT AUTO` when you want deq to find the physical measurement parity:

[Inferred, inverted logical X measurement](../examples/language/06_auto_readout.deq)
<!-- deq-highlight-begin: ../examples/language/06_auto_readout.deq -->
```deq
CODE RepetitionCode [[3,1,1]] {
    LOGICAL X0*X1*X2 Z0
    STABILIZER Z0*Z1 Z1*Z2
}

GADGET PreparePlus {
    R 0 1 2
    H 0
    CX 0 1 0 2
    OUTPUT RepetitionCode 0 1 2
} ACTION {
    RX 0
    OUTPUT RepetitionCode 0
}

GADGET MeasureInvertedX {
    INPUT RepetitionCode 0 1 2
    MX 0 1 2
    READOUT AUTO
} ACTION {
    INPUT RepetitionCode 0
    MX !0
}

PROGRAM Simulation {
    PreparePlus 0
    MeasureInvertedX 0
    ASSERT_EQ rec[-1] 1
}
```
<!-- deq-highlight-end: ../examples/language/06_auto_readout.deq -->

For this code, the logical X observable is `X0*X1*X2`. The resolved equation is
`READOUT M0 M1 M2 FLIP`: the three physical X measurements are XORed, then
inverted as requested. `Simulation` prepares logical `|+>` and therefore
expects decoded result 1.

| Declaration | Meaning with ACTION |
| ----------- | ------------------- |
| `READOUT M0 M2` | Keep this physical parity and any authored frame terms; only the constant sign may be corrected |
| `READOUT AUTO` | Infer the physical parity, input-frame terms, and sign |
| `READOUT _` | Explicit constant-zero parity; `_ FLIP` specifies one |
| No `READOUT` declaration | No exported result; the tool does not invent an output slot |

Declarations correspond to action measurements in order. Explicit and automatic
readouts can be mixed; `AUTO` requires an action and cannot be combined with
targets or `FLIP`. `_` is a known empty parity, not a request for inference.
Each declaration still creates exactly one readout.

Inference checks the joint channel, including correlations and available
randomness. Two copies of one random bit cannot implement two independent
random readouts. If there is no compatible solution, compilation reports the
gadget and automatic readout slots. Multiple valid parities may exist; selection
is deterministic but is not guaranteed to minimize weight or optimize decoding.
An independent fair bit and its inversion describe the same ideal channel, so
an action alone need not select a unique raw-bit labeling.

`deq annotate` replaces every `AUTO` with a concrete executable equation and
retains `ACTION`. Recompilation validates that chosen parity instead of inferring
another one. Noise and loss effects are computed using the resolved equations.
`COMPOSE` retains the children's resolved readout stream in the same order;
an outer action does not silently replace those parities.

This inference currently supports the Clifford verification path, including
accepted `PRESELECT` branches. Non-Clifford automatic readouts are rejected
explicitly rather than approximated by a dephased circuit.

### Pinning Propagation While Keeping the Logical Contract

You may supply some or all of a gadget's `PROPAGATE` rows alongside `ACTION`:

```deq
GADGET Idle {
    INPUT RepetitionCode 0 1 2
    OUTPUT RepetitionCode 0 1 2
    PROPAGATE OUT0.LZ0 FROM IN0.LZ0
} ACTION {
    INPUT RepetitionCode 0
    OUTPUT RepetitionCode 0
}
```

The supplied row is fixed; deq solves the other logical row. If every row is
supplied, deq validates that particular implementation against the action.
Rows may include input frames, input destabilizers, physical measurement bits,
decoded `R<i>` readouts, and `FLIP`.

The check is semantic, not textual equality with the solver's preferred
answer. Adding a valid check parity can produce a different formula for the
same ideal channel. Multiple fixed rows must be jointly consistent, including
their signs and readout correlations. Incompatible rows produce an error
naming the gadget and declarations, not a silent override.

Do not combine `ACTION` with gadget-level `VIRTUAL` or `CONDITIONAL`
shortcuts; put explicit corrections in the logical action or use constrained
`PROPAGATE` rows. Without `ACTION`, the existing override behavior remains.

A plain `COMPOSE` preserves the child matrices.
An outer `COMPOSE ... ACTION { ... }` instead specifies and verifies the whole
logical channel, including every child readout in its original order.
Children may have their own actions. Auxiliary measurements can describe
independent or correlated classical results without hiding any readouts; see
[Logical Actions for COMPOSE](compose-repropagate.md).
Clifford `PRESELECT` factories are checked on their
accepted branches; an impossible noiseless selection is rejected.
`ACTION` requires Clifford circuits, except for the preparation of a magic state by a
gadget marked [`@CLIFFORD_PROXY`](non-clifford-gates.md#can-deq-keep-checks-that-need-the-exact-angle).
Any other non-Clifford instructions in either the physical implementation or the
action are rejected, including those in children of a `COMPOSE ACTION`.
Omit `ACTION` for these gadgets and supply the required `PROPAGATE` rules
explicitly. Those rules are author-specified, not verified logical contracts.
Parameterized rotation instructions use the non-Clifford analysis path even
at Clifford-valued angles; use the corresponding Clifford gate, such as `S`,
when an `ACTION` contract is wanted.
The [non-Clifford chapter](non-clifford-gates.md) demonstrates manual resource
frames, verified Clifford couplings, and adaptive corrections.

`ACTION` is optional: without it, deq infers a default frame convention or uses
explicit propagation rules. Declare it when you want the
compiler to verify the intended logical operation.

---

## Adding Noise

To see how the transpiler analyzes error effects, add `X_ERROR` instructions to the
circuit. The transpiler propagates each error through the Clifford circuit offline to
determine which checks it triggers and which observables it flips — so the runtime never
needs to repeat this expensive analysis:

[Prepare and measure with noise](../examples/language/02_noisy.deq)
<!-- deq-highlight-begin: ../examples/language/02_noisy.deq -->
```deq
# Adding noise to see how error effects are analyzed offline by the transpiler

CODE RepetitionCode [[3,1,1]] {
    LOGICAL X0*X1*X2 Z0*Z1*Z2
    STABILIZER Z0*Z1 Z1*Z2
}

GADGET PrepareZ {
    R 0 1 2
    X_ERROR(0.01) 0 1 2
    OUTPUT RepetitionCode 0 1 2
} ACTION {
    RZ 0
    OUTPUT RepetitionCode 0
}

GADGET MeasureZ {
    INPUT RepetitionCode 0 1 2
    M(0.01) 0 1 2
    READOUT rec[-3] rec[-2] rec[-1]
} ACTION {
    INPUT RepetitionCode 0
    MZ 0
}

PROGRAM Simulation {
    PrepareZ 0
    MeasureZ 0
    ASSERT_EQ rec[-1] 0
}
```
<!-- deq-highlight-end: ../examples/language/02_noisy.deq -->

The only change is adding `X_ERROR(0.01)` after the resets. The transpiler now analyzes
each error's effect — propagating it through the Clifford circuit to determine which
checks it triggers and which observables it flips. Here's what appears in the PrepareZ
output:

```protobuf
# PrepareZ errors — effects analyzed from X_ERROR(0.01) 0 1 2
errors {
  base { tag: "X_ERROR X0"  residual: 1  probability: 0.01 }
  unfinished_checks: 0
}
errors {
  base { tag: "X_ERROR X1"  residual: 1  probability: 0.01 }
  unfinished_checks: 0  unfinished_checks: 1
}
errors {
  base { tag: "X_ERROR X2"  residual: 1  probability: 0.01 }
  unfinished_checks: 1
}
```

The transpiler determined that:
- An X error on qubit 0 anti-commutes with stabilizer $Z_0 Z_1$ → triggers unfinished
  check 0 and flips the $Z_0Z_1Z_2$ logical observable (`residual: 1`)
- An X error on qubit 1 anti-commutes with **both** stabilizers → triggers unfinished
  checks 0 and 1, and flips the logical observable
- An X error on qubit 2 anti-commutes with stabilizer $Z_1 Z_2$ → triggers unfinished
  check 1 and flips the logical observable

And in MeasureZ:
```protobuf
errors {
  base { tag: "X_ERROR X0"  readout_flips: 0  probability: 0.01 }
  finished_checks: 0
}
errors {
  base { tag: "X_ERROR X1"  readout_flips: 0  probability: 0.01 }
  finished_checks: 0  finished_checks: 1
}
errors {
  base { tag: "X_ERROR X2"  readout_flips: 0  probability: 0.01 }
  finished_checks: 1
}
```

Notice the difference: PrepareZ errors have `residual` (they propagate through the Pauli
frame to downstream gadgets), while MeasureZ errors have `readout_flips` (they directly
affect the final measurement). This matches exactly the discussion of `residual` vs
`readout_flips` in the [deq-bin chapter](bin-basics.md).

All of this was analyzed **automatically** and **offline** from the Clifford circuit — you
only wrote the physical gates and noise instructions, and the transpiler determined every
error's effect on checks and observables so the runtime doesn't have to.

---

## Syndrome Extraction: The Idle Gadget

Now let's add a syndrome extraction round between preparation and measurement:

[Full example with Idle gadget](../examples/language/03_with_idle.deq)
<!-- deq-highlight-begin: ../examples/language/03_with_idle.deq -->
```deq
# Full example with syndrome extraction (Idle gadget)

CODE RepetitionCode [[3,1,1]] {
    LOGICAL X0*X1*X2 Z0*Z1*Z2
    STABILIZER Z0*Z1 Z1*Z2
}

GADGET PrepareZ {
    R 0 1 2
    X_ERROR(0.01) 0 1 2
    OUTPUT RepetitionCode 0 1 2
} ACTION {
    RZ 0
    OUTPUT RepetitionCode 0
}

GADGET Idle {
    INPUT RepetitionCode 0 2 4
    X_ERROR(0.01) 0 2 4  # data qubit error
    R 1 3
    CX 0 1 2 3
    CX 2 1 4 3
    M(0.01) 1 3  # measurement error
    OUTPUT RepetitionCode 0 2 4
} ACTION {
    INPUT RepetitionCode 0
    OUTPUT RepetitionCode 0
}

GADGET MeasureZ {
    INPUT RepetitionCode 0 1 2
    M(0.01) 0 1 2
    READOUT rec[-3] rec[-2] rec[-1]
} ACTION {
    INPUT RepetitionCode 0
    MZ 0
}

PROGRAM Simulation {
    PrepareZ 0
    Idle 0
    MeasureZ 0
    ASSERT_EQ rec[-1] 0
}
```
<!-- deq-highlight-end: ../examples/language/03_with_idle.deq -->

The Idle gadget is the most interesting:

[Idle gadget](../examples/language/snippet_idle.deq)
<!-- deq-highlight-begin: ../examples/language/snippet_idle.deq -->
```deq
GADGET Idle {
    INPUT RepetitionCode 0 2 4
    X_ERROR(0.01) 0 2 4  # data qubit error
    R 1 3
    CX 0 1 2 3
    CX 2 1 4 3
    M(0.01) 1 3  # measurement error
    OUTPUT RepetitionCode 0 2 4
} ACTION {
    INPUT RepetitionCode 0
    OUTPUT RepetitionCode 0
}
```
<!-- deq-highlight-end: ../examples/language/snippet_idle.deq -->

Note the physical qubit layout: data qubits are at indices 0, 2, 4 and ancilla qubits at
1, 3. The `INPUT` and `OUTPUT` statements both specify `RepetitionCode 0 2 4` — the same
data qubits carry the code through the gadget. The ancillas (1, 3) are internal to the
gadget — they're reset, used for stabilizer measurement, and measured.

The transpiler output for Idle is:

```protobuf
gadget_types {
  base { gtype: 2, name: "Idle"
    measurements { tag: "M 1" }
    measurements { tag: "M 3" }
    inputs { ptype: 1 }
    outputs { ptype: 1 }
    # Pauli frame matrices: both logical observables pass through unchanged
    correction_propagation { rows: 4, cols: 5, i: [0, 1], j: [0, 1] }  # logical obs pass through
    readout_propagation { cols: 5 }                                      # 0×5 — no readouts
    logical_correction { rows: 4 }                                       # 4×0 — no readouts
    physical_correction { rows: 4, cols: 2, i: [2, 3], j: [0, 1] }      # syndrome → stabilizer frame
  }
  # Finished checks: time-like (compare with predecessor)
  finished_checks {
    base { tag: "CHECK m0 m2" }
    measurements { input_port: 0 }           # v₀ⁱⁿ
    measurements { }                         # physical measurement 0 (M 1)
  }
  finished_checks {
    base { tag: "CHECK m1 m3" }
    measurements { input_port: 0  measurement_index: 1 }  # v₁ⁱⁿ
    measurements { measurement_index: 1 }    # physical measurement 1 (M 3)
  }
  # Unfinished checks: record output stabilizer
  unfinished_checks {
    base { tag: "CHECK m2 m4" }
    measurements { }                         # physical measurement 0
  }
  unfinished_checks {
    base { tag: "CHECK m3 m5" }
    measurements { measurement_index: 1 }    # physical measurement 1
  }
  # Errors
  errors {
    # Data qubit errors: trigger finished checks only (+ residual)
    base { tag: "X_ERROR X0"  residual: 1  probability: 0.01 }
    finished_checks: 0
  }
  errors {
    base { tag: "X_ERROR X2"  residual: 1  probability: 0.01 }
    finished_checks: 0  finished_checks: 1
  }
  errors {
    base { tag: "X_ERROR X4"  residual: 1  probability: 0.01 }
    finished_checks: 1
  }
  errors {
    # Measurement errors: trigger both finished AND unfinished checks
    base { tag: "X_ERROR X1"  probability: 0.01 }
    finished_checks: 0  unfinished_checks: 0
  }
  errors {
    base { tag: "X_ERROR X3"  probability: 0.01 }
    finished_checks: 1  unfinished_checks: 1
  }
}
```

Note the `correction_propagation` matrix: it is a $4 \times 5$ matrix (4 output observables
$\times$ (4 input observables + 1 constant column)) with entries only at rows 0 and 1
(the logical observables). The stabilizer-tracking rows (2, 3) are zero in
`correction_propagation` — their updates come from `physical_correction` instead, which
maps syndrome measurements to the stabilizer frame columns. This means both logical
observable corrections pass through the Idle gadget unchanged — exactly what you'd expect
for a syndrome extraction round that doesn't apply any logical gate.

The transpiler automatically derived:

1. **2 finished checks** — time-like checks comparing the current syndrome measurement with
   the input virtual stabilizer: $s_0 \oplus v_0^{\text{in}}$ and $s_1 \oplus v_1^{\text{in}}$

2. **2 unfinished checks** — recording the output stabilizer equals the current measurement:
   $s_0 \oplus v_0^{\text{out}}$ and $s_1 \oplus v_1^{\text{out}}$

3. **5 errors** with their effects analyzed offline:
   - Data qubit errors trigger **only finished checks** (not unfinished — because both the
     physical measurement and the output virtual stabilizer flip, canceling in the
     unfinished check)
   - Measurement errors trigger **both finished and unfinished checks** (only the recorded
     measurement flips, not the actual stabilizer)

This matches the analysis in the [JIT chapter](jit-basics.md).

---

## Port Ordering Rule

deq enforces a strict ordering of `INPUT`, circuit instructions, and `OUTPUT` within a
gadget body:

```
GADGET Example {
    INPUT  ...     ← all INPUT ports first
    R 0            ← then all circuit instructions
    CX 0 1         ← (including REPEAT blocks and noise)
    M 1
    OUTPUT ...     ← all OUTPUT ports last
}
```

This ordering is **required** — the parser will reject any gadget that violates it.
Gate instructions, noise instructions (like `DEPOLARIZE1`, `X_ERROR`), and `REPEAT` blocks
must all appear between `INPUT` and `OUTPUT`.

**Why?** The transpiler assigns measurement indices in a flat global layout:
`[input-virtual | internal | output-virtual]`. Input virtual measurements (one per
stabilizer of each INPUT port) occupy the lowest indices, physical measurements come next,
and output virtual measurements occupy the highest indices. If an OUTPUT appeared before a
physical measurement, the indices would be interleaved and the transpiler would produce
incorrect check and error models.

There's also a semantic reason: once a qubit is declared in an `OUTPUT` port, it's part of
the output code state. Any gate applied to it afterward would be ambiguous — is it modifying
the output state, or is it an ancilla operation? By enforcing OUTPUT-last ordering, the
circuit's intent is always clear.

> **Note:** `CHECK`, `READOUT`, `ERROR`, `CONDITIONAL`, and `VIRTUAL` statements are
> declarations, not circuit operations. They can appear after `OUTPUT`.
> Use `ERROR` statements after `OUTPUT` to directly associate error probabilities
> with checks.

---

## IMPORT: Splitting Definitions Across Files

For larger projects, you can split `CODE` and `GADGET` definitions into a library file and
reference them with `IMPORT`. Such a library file is, in effect, a reusable [qodec](../README.md#the-quantum-codec-qodec) — a 
self-contained encode/decode description that programs can share.

[Import example](../examples/language/05_import.deq)
<!-- deq-highlight-begin: ../examples/language/05_import.deq -->
```deq
IMPORT "05_library.deq"

PROGRAM Simulation {
    PrepareZ 0
    Idle 0
    MeasureZ 0
    ASSERT_EQ rec[-1] 0
}
```
<!-- deq-highlight-end: ../examples/language/05_import.deq -->

`IMPORT` brings all `CODE`, `GADGET`, and `COMPOSE` definitions from the referenced file
into scope. The imported file's path is relative to the importing file.

---

## Taking Control: Manual Checks

By default, the transpiler uses `@CHECKS("auto")` mode: it derives checks automatically
via paulimer simulation. If you also write `CHECK` statements in the gadget body, the
transpiler validates them against the auto-derived row space and emits them first, then
fills in any remaining independent checks. For full control, use `@CHECKS("manual")` —
here the transpiler uses **only** your annotations and generates no checks of its own:

[Manual Idle gadget](../examples/language/manual_idle.deq)
<!-- deq-highlight-begin: ../examples/language/manual_idle.deq -->
```deq
@CHECKS("manual")
GADGET Idle {
    INPUT RepetitionCode 0 2 4
    X_ERROR(0.01) 0 2 4
    R 1 3
    CX 0 1 2 3
    CX 2 1 4 3
    M(0.01) 1 3
    # finished checks: compare current syndrome with input virtual stabilizer
    CHECK rec[-2] rec[-4]
    CHECK rec[-1] rec[-3]

    OUTPUT RepetitionCode 0 2 4
    # unfinished checks: record output stabilizer = current measurement
    CHECK rec[-2] rec[-4]
    CHECK rec[-1] rec[-3]
} ACTION {
    INPUT RepetitionCode 0
    OUTPUT RepetitionCode 0
}
```
<!-- deq-highlight-end: ../examples/language/manual_idle.deq -->

**How `CHECK` works with virtual measurements:**

Each `INPUT` and `OUTPUT` statement introduces virtual stabilizer measurements (one per
stabilizer in the code). These virtual measurements can be referenced with `rec[-k]` just
like physical measurements — they are simply appended to the measurement record at the
point where `INPUT` or `OUTPUT` appears.

Checks must be declared after all of its measurements, because they refer to measurements using relative indices like `rec[-i]`.
- Each unfinished check must involve **exactly one** output virtual measurement
- In manual mode, every output virtual measurement must appear in **exactly one** unfinished
  check (see the [JIT chapter](jit-basics.md) for why)

In this example, the first `rec[-2]` and `rec[-4]` reference the physical measurement `M 1` and the
input virtual stabilizer for $Z_0 Z_1$ respectively.

The transpiler produces **identical output** for manual and auto mode in this case — which
is a good verification that the manual checks are correct.

### Naturally Flipped Checks (`FLIP`)

Some checks have an expected parity of 1 rather than 0 in the noiseless case — these are
called **naturally flipped** checks. This happens when:

- A measurement uses the inverted syntax `M !q` (the result is negated)
- The circuit's stabilizer algebra produces an odd-parity correlation by construction

[Naturally flipped check example](../examples/language/flip_check.deq)
<!-- deq-highlight-begin: ../examples/language/flip_check.deq -->
```deq
CODE Trivial [[1,1,1]] {
    LOGICAL X0 Z0
}

@CHECKS("manual")
GADGET PrepareOne {
    R 0
    X 0
    M 0
    CHECK rec[-1] FLIP
    OUTPUT Trivial 0
} ACTION {
    RZ 0
    X 0
    OUTPUT Trivial 0
}
```
<!-- deq-highlight-end: ../examples/language/flip_check.deq -->

The `R 0` followed by `X 0` prepares $\lvert 1\rangle$, so `M 0` has noiseless value 1. The
`CHECK rec[-1] FLIP` declares that this measurement is expected to be 1, not 0. Without
`FLIP`, the transpiler would reject this manual check.

### When to Use Each Mode

| Mode                     | Behavior                                                                                |
| ------------------------ | --------------------------------------------------------------------------------------- |
| `@CHECKS("auto")`        | **Default.** Auto-derives checks; your `CHECK` annotations are validated and kept first |
| `@CHECKS("manual")`      | Only your `CHECK` annotations are used; the transpiler adds nothing                     |
| `@CHECKS("syndrome")`    | Per-stabilizer minimal-weight checks; excludes metachecks                               |
| `@CHECKS("transversal")` | Optimized for transversal gates; accepts `max_weight` parameter                         |

Use cases:
- **Non-Clifford gadgets:** The automatic check and error derivation only works for
  Clifford circuits. Gadgets containing T gates (e.g., magic state distillation) require
  the user to manually decide how to decode them by declaring `CHECK` and `ERROR` directly
  with `@CHECKS("manual")`, or to mark the gadget with
  [`@CLIFFORD_PROXY`](non-clifford-gates.md#can-deq-keep-checks-that-need-the-exact-angle)
- **Syndrome extraction:** Use `@CHECKS("syndrome")` for clean weight-2 time-like checks
  without metachecks (see [codes with redundant stabilizers](codes-redundant-stabilizers.md)
  for what metachecks are and when to exclude them)
- **Transversal and automorphism gates:** Use `@CHECKS("transversal", max_weight=3)` for
  optimal low-weight checks on transversal gates and automorphism gates that don't involve
  syndrome extraction
- **Verification:** Verify if your checks are correct and complete: write `CHECK` 
statements in the default mode (equivalent to adding `@CHECK("auto")` at the top), and 
then run `deq annotate` to see if it reports any error or add new checks — if not, then 
your checks are valid and complete.

---

## Running a Simulation

The full pipeline from `.deq` to logical error rates:

```sh
# Step 1: Transpile to JIT format
deq transpile 03_with_idle.deq \
    --out 03_with_idle.deq.jit \
    --program Simulation

# Step 2: Run the decoder server with simulation
deq server \
    --decoder black-box-relay-bp \
    --coordinator window \
    --coordinator-config '{"buffer_radius":3}' \
    --controller jit \
    --controller-config '{"filepath":"03_with_idle.deq.jit"}' \
    --simulator jit-static \
    --simulator-config '{
        "filepath":"03_with_idle.stim",
        "jit_library_filepath":"03_with_idle.deq.jit",
        "shots": 100000,
        "seed": 123
    }'
```

The transpiler produces two files:
- `.deq.jit` — the JIT library (loaded by the JIT compiler at runtime)
- `.stim` — the physical circuit (used by the simulator to sample errors)

The server loads both, runs the simulation, and reports logical error rates.

---

## Reading the .deq.jit.txt Output

The `.deq.jit.txt` file is a human-readable dump of the `JitLibrary` protobuf. It has
three sections that map directly to the concepts from the
[JIT chapter](jit-basics.md):

| Section        | JIT Concept             | Content                                                                                                                                                               |
| -------------- | ----------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `port_types`   | `JitPortType`           | Code definitions with stabilizer lists. The `base` carries the `PortType` (observables), and `stabilizers` lists the virtual stabilizer measurements                  |
| `gadget_types` | `JitGadgetType`         | Offline analysis results for each gadget. Contains `base` (the `GadgetType` with measurements, ports, matrices), `finished_checks`, `unfinished_checks`, and `errors` |
| `program`      | `JitInstruction` stream | The sequence of gadget instantiations with port connectivity (`connectors`). Each entry specifies `gtype` and `gid`                                                   |

The relationship between the `.deq` source and the `.deq.jit.txt` output:

| `.deq` source                                             | `.deq.jit.txt` output                                                                                    |
| ---------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `CODE RepetitionCode [[3,1,1]] { STABILIZER Z0*Z1 Z1*Z2 }` | `port_types { stabilizers { tag: "Z0*Z1" } stabilizers { tag: "Z1*Z2" } }`                                |
| `GADGET Idle { ... M 1 3 ... }`                            | `gadget_types { base { measurements { tag: "M 1" } measurements { tag: "M 3" } } ... }`                   |
| `INPUT RepetitionCode 0 2 4`                               | `inputs { ptype: 1 }` in the gadget's base                                                                |
| `OUTPUT RepetitionCode 0 2 4`                              | `outputs { ptype: 1 }` in the gadget's base                                                               |
| `READOUT rec[-3] rec[-2] rec[-1]`                          | `readouts { measurement_indices: 0 measurement_indices: 1 measurement_indices: 2 }`                       |
| `X_ERROR(0.01) 0 2 4`                                      | `errors { base { tag: "X_ERROR X0" probability: 0.01 } ... }` (one per error source)                      |
| `PROGRAM Simulation { PrepareZ 0  Idle 0  MeasureZ 0 }`    | `program { gadget { gtype: 1 gid: 1 } } program { gadget { gtype: 2 connectors { gid: 1 } gid: 2 } } ...` |

---

## Summary

The deq language provides three definition types covered in this chapter:

1. **`CODE`** — Pure mathematical specification of a QEC code (stabilizers, logical
   operators). Becomes a `JitPortType` with virtual stabilizer measurements.
2. **`GADGET`** — Physical circuit using Stim-compatible syntax, with `INPUT`/`OUTPUT` port
   bindings. The transpiler automatically derives checks and errors from Clifford circuit
   analysis. Use `@CHECKS("manual")` for full control.
3. **`PROGRAM`** — Logical circuit at the gadget level, with `ASSERT_EQ` for error
   criteria. Becomes a `JitInstruction` stream.

Taken together, a file's `CODE` and `GADGET` definitions form a
[qodec](../README.md#the-quantum-codec-qodec) — the encode/decode description
introduced in the tutorial overview. A `PROGRAM` is then a logical circuit
expressed in terms of that qodec.

The transpiler (`transpile`) converts `.deq` → `.deq.jit` (the JIT intermediate
data), performing all the expensive stabilizer simulation and error propagation offline. At
runtime, the JIT compiler uses this data to dynamically construct the deq-bin decoding
hypergraph.

For hierarchical composition of gadgets (`COMPOSE`) and the `REPEAT` construct — which
enable well-structured decoding hypergraphs for multi-round circuits without global
optimization — see the [COMPOSE chapter](compose-gadgets.md).