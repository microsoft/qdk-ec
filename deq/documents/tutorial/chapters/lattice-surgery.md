# Lattice Surgery: The Joint-$\bar Z$ Measurement

Lattice surgery measures a joint logical observable by temporarily joining two
code patches. Here we measure the parity $\bar Z_A \bar Z_B$ of two surface-code
patches and then separate them again.

A complete specification must say both **which result is reported** and
**which state is left on the outputs**. The example uses an `ACTION` contract
to request a joint-Z measurement that preserves its measured parity branch.
We will build that contract, inspect its frame equations, and add repeated
syndrome extraction to study error suppression.

Two useful output conventions illustrate why the contract matters:

* `MZZ`: read $\bar Z_A \bar Z_B$; leave the individual $\bar Z_A$, $\bar Z_B$
  frames alone so the post-merge state stays in whichever $\bar Z_A
  \bar Z_B = \pm 1$ branch the measurement projected onto.
* `MRZZ`: read $\bar Z_A \bar Z_B$; then classically flip patch B's $\bar Z$
  frame whenever the readout is $1$ so the post-merge state is always in the
  $+1$ eigenspace — equivalently, patch B's post-merge $\bar Z$ frame is
  always forced to agree with patch A's.

`MRZZ` is shorthand in this chapter, not a separate instruction: its logical
circuit is `MZZ 0 1` followed by `CX rec[-1] 1`. The same physical merge can
support either convention through different Pauli-frame corrections.
An ACTION selects the intended one and checks its correlations with the output
state.

Correct logical behavior and fault tolerance are separate requirements. A
single-round merge can realize the declared action while remaining vulnerable
to measurement errors. Repeating syndrome extraction provides the additional
evidence needed to detect those errors.

**Prerequisites.** Familiarity with [code ports and ACTION](language-basics.md)
and [composition](compose-repropagate.md) is sufficient. The optional
frame-control walkthrough also uses [`CONDITIONAL`](conditional-correction.md)
and explicit `PROPAGATE` rows.

---

## The MZZ merge in one figure

![Stim `detslice-svg` snapshot of the merged-code stabilizer group before and after the MZZ merge. Left: two independent distance-3 rotated surface-code patches with 16 stabilizers (red = X-type, blue = Z-type); the seam column sits bare between them.  Right: after the six merge measurements the same 21 qubits form one merged code with 20 stabilizers — four new bulk plaquettes span the seam and two new Z 2-body boundary plaquettes complete the checkerboard at the top and bottom, while the previously-independent X 2-body edge stabs (patch A's `X5*X8` and patch B's `X9*X12`) get absorbed into the new bulk plaquettes. Regenerate with [`stabilizer_flow.py`](../examples/lattice-surgery/stabilizer_flow.py).](../examples/lattice-surgery/mzz_stabilizer_flow.png)

Two distance-3 rotated surface-code patches sit horizontally side-by-side with
an intermediate column of three data qubits between them.  The single-shot
merge does three things:

1. Initialize the seam column in $|+\rangle$ (`RX 18 19 20`), pinning the
   seam-X stabilizers.
2. Measure six new merge stabilizers on the seam (four bulk plaquettes plus
   two Z-type boundary 2-bodies) — call the outcomes $M_0 \dots M_5$.
3. Destructively measure the seam column in the X basis (`MX 18 19 20`) to
   split the patches back apart — outcomes $M_6, M_7, M_8$.

The joint $\bar Z_A \bar Z_B$ parity comes out of the Z-type merge
measurements as $M_0 \oplus M_3 \oplus M_4 \oplus M_5$; that XOR is exposed as
the merge's single-bit `READOUT R0`.  The full gadget lives in the
lattice-surgery library:

[`MZZ` and its `ComposeMZZ` wrapper (single-shot merge)](../examples/lattice-surgery/00_lattice_surgery_library.deq)
<!-- deq-highlight-begin: ../examples/lattice-surgery/00_lattice_surgery_library.deq -->
```deq
# Shared library for the lattice-surgery chapter.
#
# The physical mechanics of the joint-Z merge (geometry, stabilizer
# derivation, byproduct semantics) are documented in
# ``documents/tutorial/chapters/lattice-surgery.md`` and in the
# annotated fixture at ``tests/circuit/surface_code/lattice_surgery_d3.deq``.

CODE SurfaceCode [[9,1,3]] {
    LOGICAL X0*X1*X2 Z0*Z3*Z6
    STABILIZER Z1*Z2 X0*X3 Z0*Z1*Z3*Z4 X1*X2*X4*X5 X3*X4*X6*X7 Z4*Z5*Z7*Z8 X5*X8 Z6*Z7
}

GADGET PrepareZ {
    RZ 0 1 2 3 4 5 6 7 8
    I 0 1 2 3 4 5 6 7 8  # so that data-qubit error can be injected

    # Single round of syndrome extraction to project into the code space.
    MPP Z1*Z2
    MPP X0*X3
    MPP Z0*Z1*Z3*Z4
    MPP X1*X2*X4*X5
    MPP X3*X4*X6*X7
    MPP Z4*Z5*Z7*Z8
    MPP X5*X8
    MPP Z6*Z7

    OUTPUT SurfaceCode 0 1 2 3 4 5 6 7 8
} ACTION {
    R 0
    OUTPUT SurfaceCode 0
}

GADGET MeasureZ {
    INPUT SurfaceCode 0 1 2 3 4 5 6 7 8
    I 0 1 2 3 4 5 6 7 8  # so that data-qubit error can be injected
    MZ 0 1 2 3 4 5 6 7 8
    READOUT rec[-9] rec[-6] rec[-3]
} ACTION {
    INPUT SurfaceCode 0
    M 0
}

GADGET MZZ {
    INPUT SurfaceCode 0 1 2 3 4 5 6 7 8
    INPUT SurfaceCode 9 10 11 12 13 14 15 16 17

    I 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17  # so that data-qubit error can be injected
    RX 18 19 20

    MPP Z2*Z5*Z18*Z19       # M0
    MPP X5*X8*X19*X20       # M1
    MPP X9*X12*X18*X19      # M2
    MPP Z12*Z15*Z19*Z20     # M3
    MPP Z9*Z18              # M4
    MPP Z8*Z20              # M5

    MX 18 19 20             # M6 M7 M8

    READOUT M0 M3 M4 M5

    OUTPUT SurfaceCode 0 1 2 3 4 5 6 7 8
    OUTPUT SurfaceCode 9 10 11 12 13 14 15 16 17

} ACTION {
    INPUT SurfaceCode 0
    INPUT SurfaceCode 1
    MZZ 0 1
    OUTPUT SurfaceCode 0
    OUTPUT SurfaceCode 1
}

COMPOSE ComposeMZZ {
    INPUT SurfaceCode 0
    INPUT SurfaceCode 1
    MZZ 0 1
    OUTPUT SurfaceCode 0
    OUTPUT SurfaceCode 1
}

PROGRAM ComposeMZZMemoryZ {
    PrepareZ 0
    PrepareZ 1
    ComposeMZZ 0 1
    MeasureZ 0
    MeasureZ 1
    ASSERT_EQ rec[-3] 0   # joint LZ_A*LZ_B parity = +1
    ASSERT_EQ rec[-2] 0   # MeasureZ patch A
    ASSERT_EQ rec[-1] 0   # MeasureZ patch B
}
```
<!-- deq-highlight-end: ../examples/lattice-surgery/00_lattice_surgery_library.deq -->

The physical body is followed by the logical contract:

```deq
    READOUT M0 M3 M4 M5

    OUTPUT SurfaceCode 0 1 2 3 4 5 6 7 8
    OUTPUT SurfaceCode 9 10 11 12 13 14 15 16 17
} ACTION {
    INPUT SurfaceCode 0
    INPUT SurfaceCode 1
    MZZ 0 1
    OUTPUT SurfaceCode 0
    OUTPUT SurfaceCode 1
}
```

This states *which logical action* the merge must represent. The physical
readout binds the `MZZ` result; deq finds the frame corrections needed to keep
that result correlated with the output state. No handwritten propagation
override is needed.

The next section is an optional walkthrough of the frame equations. It omits
ACTION to expose the inferred convention, then shows how explicit propagation
rules express the same choice. For the contract-based workflow, continue with
[declaring the operation](#declare-the-operation-with-action) and
[error suppression](#error-suppression-making-the-mzz-fault-tolerant).

---

## The ambiguity: `MRZZ` versus `MZZ`

### Inspecting the frame without an ACTION

Remove the `ACTION` block (and any handwritten `PROPAGATE` rows) and let
`deq annotate` derive everything from the physical body alone.  A minimal
self-contained copy of that stripped body lives at
[`01_mzz_before_conditional.deq`](../examples/lattice-surgery/01_mzz_before_conditional.deq),
and running the annotator on it produces
[`01_mzz_before_conditional.annotated.deq`](../examples/lattice-surgery/01_mzz_before_conditional.annotated.deq).
Two pieces of that output matter for what follows.

**Piece 1** — the `READOUT` line, which carries a `#` comment listing the
input-frame bits that (XOR'd with anything already on the line) give the
full flip set of the raw merge readout `R0 = M0 ⊕ M3 ⊕ M4 ⊕ M5` relative
to the input observables (this is what `readout_propagation` computed for
R0):

[the annotator's READOUT line for the un-fixed `MZZ` gadget](../examples/lattice-surgery/01_mzz_before_conditional.annotated.deq#L27)
<!-- deq-highlight-begin: ../examples/lattice-surgery/01_mzz_before_conditional.annotated.deq#L27 -->
```deq
    READOUT M0 M3 M4 M5  # IN0.LX0 IN1.LX0 IN0.DS0 IN0.DS2 IN0.DS5 IN0.DS7
```
<!-- deq-highlight-end: ../examples/lattice-surgery/01_mzz_before_conditional.annotated.deq#L27 -->

That comment reflects a division of labour.  The user's `READOUT M0
M3 M4 M5` line declares which physical measurement bits make up
`R0`'s raw value:

$$R_0^{\text{raw}} \;=\; M_0 \oplus M_3 \oplus M_4 \oplus M_5.$$

The transpiler analyzes what those physical measurements actually
measure on the two-patch pre-merge state and reports which input
observables' values would flip `R0`'s raw value if they were flipped
in the pre-merge frame — that's the `#` comment's XOR list, and it's
stored on the compiled binary as `readout_propagation`.  At runtime,
the framework combines the two to produce the value of `R0` in the
input frame:

$$R_0 \;=\; R_0^{\text{raw}} \;\oplus\; \bigl(\text{IN0.LX0} \oplus
\text{IN1.LX0} \oplus \text{IN0.DS0} \oplus \text{IN0.DS2} \oplus
\text{IN0.DS5} \oplus \text{IN0.DS7}\bigr).$$

(In the noiseless case this equals the true joint parity $\bar Z_A
\bar Z_B$, evaluated on the pre-merge input observables plus their
stabilizer-syndrome bits.  The runtime uses exactly this combined
expression whenever it substitutes `R0` into a downstream frame
formula.)

Two kinds of input bits appear in the comment's XOR list, each with a
distinct physical meaning.

**The two logical bits (`IN0.LX0`, `IN1.LX0`).**  `R0` measures the
joint Z observable $\bar Z_A \bar Z_B$, and applying an X on either
patch's logical qubit anti-commutes with that patch's Z observable —
so of course either patch's X flips R0.  In the framework's PROPAGATE
convention `LX<i>` names the row that tracks the Z-observable value
(an X error is what flips a Z outcome), so both input LX rows appear:
one X on either patch is enough to flip R0.

**The four destabilizer bits (`IN0.DS0`, `IN0.DS2`, `IN0.DS5`,
`IN0.DS7`).**  These appear because `R0`'s physical operator on patch A
is *not* the code's natural $\bar Z_A$ representative.  Cancelling the
seam-qubit factors from $M_0 \oplus M_3 \oplus M_4 \oplus M_5$ leaves

$$
Z_2 Z_5 Z_{18} Z_{19} \cdot Z_{12} Z_{15} Z_{19} Z_{20} \cdot Z_9 Z_{18} \cdot Z_8 Z_{20}
\;=\; \underbrace{Z_2 Z_5 Z_8}_{\text{patch A, right column}}
\cdot \underbrace{Z_9 Z_{12} Z_{15}}_{\text{patch B, left column}}
$$

On patch B this is already the code's natural $\bar Z$ representative
— the code declares `LOGICAL ... Z0*Z3*Z6`, which on patch B's qubit
range 9–17 is $Z_9 Z_{12} Z_{15}$ (the left column) — so no shift is
needed and no `IN1.DS*` bits appear.  On patch A the code's natural
representative is $Z_0 Z_3 Z_6$ (the left column), but $R_0$ measured
$Z_2 Z_5 Z_8$ (the right column) instead.  To translate R0's flip
condition into the natural input frame, the transpiler shifts the
right column back to the left via stabilizers:

$$
Z_2 Z_5 Z_8 \;=\; \underbrace{Z_0 Z_3 Z_6}_{\text{LZ}_A}
\;\oplus\; \underbrace{Z_1 Z_2}_{S_0}
\;\oplus\; \underbrace{Z_0 Z_1 Z_3 Z_4}_{S_2}
\;\oplus\; \underbrace{Z_4 Z_5 Z_7 Z_8}_{S_5}
\;\oplus\; \underbrace{Z_6 Z_7}_{S_7}.
$$

Every qubit index appears an even number of times on the right except
$\{2, 5, 8\}$, which appear once each — verifying the shift.  The
four stabilizers ($S_0, S_2, S_5, S_7$) needed for the shift show up
as the four destabilizer references `IN0.DS0`, `IN0.DS2`, `IN0.DS5`,
`IN0.DS7` in the comment's XOR list.  (In the framework's PROPAGATE
algebra, an input stabilizer's measurement-outcome bit is XOR'd in via
the destabilizer column `IN<p>.DS<s>` of `correction_propagation`.)

**Piece 2** — the four auto-derived `PROPAGATE` rows at the tail of the
file:

[the auto-derived `PROPAGATE` rows of the un-fixed `MZZ` gadget](../examples/lattice-surgery/01_mzz_before_conditional.annotated.deq#L48-L52)
<!-- deq-highlight-begin: ../examples/lattice-surgery/01_mzz_before_conditional.annotated.deq#L48-L52 -->
```deq
    PROPAGATE OUT0.LZ0 FROM IN0.LZ0 IN1.LZ0 M6
    PROPAGATE OUT0.LX0 FROM IN0.LX0
    PROPAGATE OUT1.LZ0 FROM
    PROPAGATE OUT1.LX0 FROM IN0.LX0 IN0.DS0 IN0.DS2 IN0.DS5 IN0.DS7 M0 M3 M4 M5

```
<!-- deq-highlight-end: ../examples/lattice-surgery/01_mzz_before_conditional.annotated.deq#L48-L52 -->

Stare at those four rows for a moment.  Three of them look sensible:

* `OUT0.LX0 FROM IN0.LX0` — patch A's pre-merge Z frame propagates to
  OUT0's post-merge Z frame untouched.
* `OUT0.LZ0 FROM IN0.LZ0 IN1.LZ0 M6` — the auto-derived anchor for the
  joint logical-X invariant $\bar X_A \bar X_B$ that the merge preserves
  (with the seam-MX outcome $M_6$ absorbing the measurement-induced
  sign).  The flow solver notices that neither individual $\bar X$
  survives, but their product does, and it charges the surviving joint
  observable to the `OUT0.LZ0` anchor — mathematically arbitrary, but
  consistent.
* `OUT1.LZ0 FROM` — the mirror empty row that goes with the
  `OUT0.LZ0` joint-$\bar X$ anchor above (charging it here instead
  would be an equivalent choice — they differ by the projected
  $\bar Z_A \bar Z_B$ stabilizer).

But then `OUT1.LX0`, by symmetry with `OUT0.LX0`, ought to read
`FROM IN1.LX0` — patch B's pre-merge Z frame propagates to OUT1's
post-merge Z frame untouched.  Instead the annotator produced:

```text
PROPAGATE OUT1.LX0 FROM IN0.LX0 IN0.DS0 IN0.DS2 IN0.DS5 IN0.DS7 M0 M3 M4 M5
```

**`IN1.LX0` is nowhere in the file.**  Patch B's own Z tracker has
vanished from the annotated propagation; patch A's tracker plus a pile
of merge bits and patch-A destabilizers has taken its place.  Where did
patch B's Z frame go?

### Why deq's Heisenberg picks patch A's frame

The natural-Heisenberg row for `OUT1.LX0` is the flow solver's answer
to *"expressed as an XOR of input observables, destabilizers, and body
measurements, what is a propagated version of patch B's post-merge Z
string $Z_9 Z_{12} Z_{15}$?"*.  Two things pin the specific answer down.

First, **the merge projects the two-patch state onto the joint-Z
eigenspace, so patch A's $\bar Z_A$ and patch B's $\bar Z_B$ are no
longer independent observables of the merged system** — they're equal
modulo the four Z-type merge measurements plus a handful of patch-A
destabilizers, which is exactly the identity from Piece 1 above.  In
deq's frame-column convention `LX<i>` names the row that tracks the
$\bar Z$-observable value (an X error is what flips a Z outcome).  The solver therefore
has *GF(2) freedom* in which pre-merge $\bar Z$ frame to charge the
row against: `IN0.LX0 ⊕ (merge bits) ⊕ (destabilizer bits)` and
`IN1.LX0` produce the same physical observable on the output.

Second, `_compute_pc_logical_via_flows` builds a single GF(2) linear
system whose columns are ordered `[flow_generators, port_0's
observables + destabilizers, port_1's observables + destabilizers,
...]` and solves it via reduced row-echelon form.  RREF picks pivots
strictly left-to-right, so patch A's `IN0.LX0` column — which precedes
patch B's `IN1.LX0` — becomes a pivot; by the time RREF reaches
`IN1.LX0` it is already GF(2)-dependent on the columns to its left
(exactly the merge identity above) and gets classified as a free
column, which the solver fixes to zero.  The result is the
`IN0.LX0 + destabilizer bits + measurement bits` row above, and a
different port ordering would have picked the mirror.

**Semantic reading**: deq's naive interpretation is *"patch B's
post-merge Z frame equals patch A's pre-merge Z frame ⊕ the joint-parity
readout"* — patch B has been silently rewritten to agree with patch A
up to R0.  That's the `MRZZ` measure-and-reset behaviour from the
chapter intro.  It's a self-consistent logical map, but it's the wrong
one for the joint-measurement gadget we're trying to build; an honest
`MZZ` should leave both individual Z frames alone and expose the joint
parity as a *separate* readout.

### Two equivalent fixes

The gadget author has two clean ways to restore `OUT1.LX0 = IN1.LX0`.

**Fix A: `CONDITIONAL R0 OUT1.LX0`.**  Leave the naive `PROPAGATE` row
alone; add an R0 XOR on top via a `CONDITIONAL` statement.  At runtime
the framework evaluates

$$\text{residual}[\text{OUT1.LX0}]
\;=\; \underbrace{cp \cdot \text{inputs} \;\oplus\; pc \cdot \text{raw}}_{\text{the naive PROPAGATE row}}
\;\oplus\; \underbrace{lc \cdot \text{readouts}}_{= \;R_0}.$$

**Fix B: `PROPAGATE OUT1.LX0 FROM IN1.LX0`.**  Overwrite the residual
directly.  Since `PROPAGATE` is authoritative, this replaces the naive
row wholesale — same shape as the auto-derived `OUT0.LX0 FROM IN0.LX0`,
just mirrored to patch B.  No `CONDITIONAL`, no R0 arithmetic to
reason about.

Neither fix changes any physical instruction; both change only the
*logical interpretation* the framework installs.

### Why the two fixes are equivalent

We can derive that they produce identical runtime residuals without
running a single shot, using the R0-identity from Piece 1.  Start with
the naive row:

$$\text{naive row for OUT1.LX0}
\;=\; \text{IN0.LX0} \oplus \text{IN0.DS0} \oplus \text{IN0.DS2}
\oplus \text{IN0.DS5} \oplus \text{IN0.DS7} \oplus M_0 \oplus M_3 \oplus M_4 \oplus M_5.$$

Fix A instructs the runtime to XOR `R0`'s value on top.  Substituting
`R0`'s two-part form ($R_0 = R_0^{\text{raw}} \oplus \text{(input-frame
contribution)}$ from Piece 1):

$$
\begin{aligned}
\text{OUT1.LX0} &\;=\; \text{naive row} \;\oplus\; R_0 \\
&\;=\; \bigl(\text{IN0.LX0} \oplus \text{IN0.DS0} \oplus \dots
\oplus \text{IN0.DS7} \oplus M_0 \oplus M_3 \oplus M_4 \oplus M_5\bigr) \\
&\phantom{\;=\;} \oplus\; \underbrace{\bigl(M_0 \oplus M_3 \oplus M_4 \oplus M_5\bigr)}_{R_0^{\text{raw}}} \\
&\phantom{\;=\;} \oplus\; \underbrace{\bigl(\text{IN0.LX0} \oplus \text{IN1.LX0}
\oplus \text{IN0.DS0} \oplus \dots \oplus \text{IN0.DS7}\bigr)}_{\text{readout\_propagation}[R_0] \,\cdot\, \text{inputs}} \\
&\;=\; \text{IN1.LX0}.
\end{aligned}
$$

Every term of the naive row is XOR-cancelled by its counterpart in
`R0`'s two parts, except the single `IN1.LX0` bit that R0's
input-frame contribution carries but the naive row doesn't — that
survives and becomes the final residual.  Fix B installs `IN1.LX0`
directly.  Same value, at the level the runtime evaluates.

**Compiled-binary side effect.**  The two fixes are not byte-identical
in the compiled matrices: Fix A leaves `cp[OUT1.LX0]` and `pc[OUT1.LX0]`
as the naive row and sets `logical_correction[OUT1.LX0, R0] = 1`; Fix B
pushes `cp[OUT1.LX0]` to `IN1.LX0` and leaves `logical_correction`
empty.  The final residual is the same either way — the runtime
evaluates `residual ^= lc · readouts` unconditionally, so Fix A's
`R0` contribution enters at runtime while Fix B pre-computes the same
final residual in `cp` — but the matrices carrying it are different.

### Choosing an explicit propagation formula

Prefer an ACTION when the goal is to specify and verify the logical operation.
When you need to choose the frame equations explicitly, both formulas above
are valid. For this gadget, **Fix B (direct `PROPAGATE` rewrite)** is easier
to inspect:

* The mirror-symmetric shape (`OUT0.LX0 FROM IN0.LX0` /
  `OUT1.LX0 FROM IN1.LX0`) is self-explanatory: patch A's Z frame
  passes to OUT0, patch B's to OUT1.
* No cross-reference to R0's own definition is needed to read the row.
* The correction lives entirely in the static `cp` matrix — no
  runtime `lc · readouts` evaluation is needed for this row.

### Empirical validation

Both fixes pass the same anti-correlation sanity check, and both
un-fixed variants fail it.  With `LogicalX = VIRTUAL LX0` applied to
patch A, the corrected-frame state is
$|\Psi^+\rangle = (|1_L 0_L\rangle + |0_L 1_L\rangle)/\sqrt 2$; the
branch-preserving joint measurement predicts anti-correlated individual outcomes
$(joint, A, B) \in \{(1, 0, 1), (1, 1, 0)\}$.
[`PROGRAM BellPairWithLogicalXJointZZ`](../../../tests/circuit/surface_code/lattice_surgery_d3.deq#L271-L281) produces
exactly that pattern under either fix, and produces the
*correlated* pattern $\{(1, 0, 0), (1, 1, 1)\}$ when both are absent
(the joint readout is right but the individual outcomes agree instead
of disagreeing, exposing the silent patch-B rewrite).

---

## Declare the Operation with ACTION

To request the branch-preserving joint measurement, place this contract after
the physical merge circuit and its `READOUT M0 M3 M4 M5`:

```deq
} ACTION {
    INPUT SurfaceCode 0
    INPUT SurfaceCode 1
    MZZ 0 1
    OUTPUT SurfaceCode 0
    OUTPUT SurfaceCode 1
}
```

These are logical qubit indices, not the eighteen physical data-qubit indices.
The action's one measurement is bound to the physical gadget's one `READOUT`.
It specifies a measurement that retains its parity branch: both the `+1` and
`-1` outcomes remain correlated with the output state.

deq solves the syndrome-dependent frame corrections and verifies the resulting
joint channel against this declaration. A measure-and-reset interpretation
does not satisfy this contract. If the physical circuit cannot implement the
requested action, compilation names the gadget and reports the mismatch.

The runnable `00_lattice_surgery_library.deq` uses this form.
`deq annotate` retains `ACTION` and emits active synthesized `PROPAGATE`
statements, so recompiling checks the chosen frame formulas against the
intended operation. The `01_mzz_before_conditional.deq` example intentionally has
no action so readers can inspect the unconstrained frame choice.

For comparison, a deliberate measure-and-reset action would add
`CX rec[-1] 1` after `MZZ 0 1`. That is a different declared operation, not a
change the transpiler is allowed to make silently.

## Error suppression: making the MZZ fault-tolerant

Getting the byproducts right makes `MZZ` *semantically* the correct joint-$\bar
Z$ measurement.  It does not yet make it a good *fault-tolerant* joint
measurement — that is a separate question about the underlying physical
circuit.

### Single-round MZZ is inherently non-fault-tolerant

`deq inject si1000` layers depolarizing/measurement noise onto the physical
gates in `00_lattice_surgery_library.deq`; `deq simulate ler` then runs the
compiled `ComposeMZZMemoryZ` under a black-box relay-BP decoder.  Repeat
one command per noise rate:

```sh
# Regenerate the noisy library for a given p (both *.noisy.deq are gitignored).
deq inject si1000 00_lattice_surgery_library.deq --p 1e-4 \
    --out 00_lattice_surgery_library.noisy.deq

deq simulate ler 00_lattice_surgery_library.noisy.deq \
    --program ComposeMZZMemoryZ \
    --shots 30000000 --errors 1000 --batch-size 5000 --seed 42
```

Sweeping $p \in \{1{\times}10^{-3},\, 5{\times}10^{-4},\, 3{\times}10^{-4},\,
2{\times}10^{-4},\, 1{\times}10^{-4}\}$ produces:

| Physical rate $p$   | LER `ComposeMZZMemoryZ` |
| ------------------- | ----------------------- |
| $1.0\times 10^{-3}$ | $7.44 \times 10^{-3}$   |
| $5.0\times 10^{-4}$ | $3.60 \times 10^{-3}$   |
| $3.0\times 10^{-4}$ | $2.07 \times 10^{-3}$   |
| $2.0\times 10^{-4}$ | $1.32 \times 10^{-3}$   |
| $1.0\times 10^{-4}$ | $6.57 \times 10^{-4}$   |

`ComposeMZZMemoryZ` stays at $\mathrm{LER} \approx 7 p$ across the
whole range — the log-log slope is $1$, not the $(d+1)/2 = 2$ expected of a
fault-tolerant $d = 3$ protocol.  This is not a threshold-crossing problem
that lowering $p$ (or raising $d$) would fix: a single-shot merge cannot
produce round-to-round comparison syndromes at all, so every measurement
error on a merge MPP feeds straight into the logical readout regardless of
code distance. An ACTION verifies the intended logical behavior, but the
*structure* of the physical
circuit is what determines whether it is fault-tolerant.

### Recovering fault tolerance with repeated merge rounds

The single-round joint merge can be turned into a multi-round one by
repeating the six MPP measurements before the destructive split.  Each
repeated measurement gives the decoder a *time-edge* syndrome: round $k$'s
outcome XORed against round $k+1$'s outcome equals zero in the absence of
measurement error, so the decoder can localize and correct a faulty MPP
rather than letting it slip straight into the logical readout.

Repeating the merge measurements requires the same GADGET / COMPOSE
factoring that turns a single SE round into a fault-tolerant memory: one
GADGET per merged-code SE round, and a COMPOSE-level `REPEAT` around them.
See [Composing Gadgets with COMPOSE](compose-gadgets.md) for the mechanics.
Concretely we factor the merge into three GADGETs operating on a dedicated
`MergedSurface [[21, 1]]` code:

* `MergeBegin` initializes the seam in $|+\rangle$, measures the six new
  merge stabilizers once (their XOR is the joint-parity readout `R0`), and
  lifts the two input `SurfaceCode` patches into the merged code.
* `MergedSE` performs a single SE round on the merged code, measuring all
  20 stabilizers.  Repeating it gives the decoder round-to-round time
  edges on the joint-Z stabilizer.
* `MergeEnd` is just the destructive `MX 18 19 20` of the seam column
  that splits the merged code back into two `SurfaceCode` patches; it does
  not re-measure any stabilizer (that job belongs to `MergedSE`).

The example file Mako-parametrizes the SE-round count `r` ($r \geq 0$)
via a COMPOSE-level `REPEAT ${r} { MergedSE }`.  Because `MergeBegin`'s
measurements are consumed by the readout, the earliest time edge on the
joint stabilizer is between `MergedSE` rounds — recovering the
$\mathrm{LER} \propto p^2$ scaling requires $r \geq 3$:

[`MergedSurface` / `MergeBegin` / `MergedSE` / `MergeEnd` / `ComposeMZZR` (Mako-parametric)](../examples/lattice-surgery/02_ls_merge_multi_round.deq)
<!-- deq-highlight-begin: ../examples/lattice-surgery/02_ls_merge_multi_round.deq -->
```deq
<%
r = int(context.get('r', 3))
assert r >= 0, "r must be >= 0 (r is the number of MergedSE rounds between MergeBegin and MergeEnd)"
inner_rounds = r
%>
# Multi-round joint-Z lattice surgery: MergeBegin, MergedSE, MergeEnd
# on a MergedSurface [[21,1]] code, with COMPOSE-level REPEAT driving
# the round count.
#
# MergeBegin measures the six merge stabilizers once (this defines the
# joint-parity readout R0) and merges the two input SurfaceCode patches
# into the merged code.  MergedSE performs one SE round on the merged
# code; repeating it gives the decoder temporally local edges that
# catch measurement errors on the joint stabilizer between the merge
# and the split.  MergeEnd is just the destructive MX of the seam
# column that splits the merged code back into two SurfaceCode patches;
# it does not re-measure any stabilizer (that job belongs to
# MergedSE).  See the "Recovering fault tolerance with repeated merge
# rounds" section of
# ``documents/tutorial/chapters/lattice-surgery.md`` for the
# rationale.

IMPORT "00_lattice_surgery_library.deq"

CODE MergedSurface [[21, 1]] {
    LOGICAL X3*X4*X5*X19*X12*X13*X14 Z0*Z3*Z6
    STABILIZER
        # Patch A (right-edge X 2-body X5*X8 absorbed into new bulk X5*X8*X19*X20).
        Z1*Z2           X0*X3           Z0*Z1*Z3*Z4    X1*X2*X4*X5
        X3*X4*X6*X7     Z4*Z5*Z7*Z8     Z6*Z7
        # Patch B (left-edge X 2-body X9*X12 absorbed into new bulk X9*X12*X18*X19).
        Z10*Z11         Z9*Z10*Z12*Z13  X10*X11*X13*X14 X12*X13*X15*X16
        Z13*Z14*Z16*Z17 X14*X17         Z15*Z16
        # Four new bulk plaquettes spanning the seam.
        Z2*Z5*Z18*Z19   X5*X8*X19*X20   X9*X12*X18*X19  Z12*Z15*Z19*Z20
        # Two new Z 2-body boundary plaquettes at top and bottom of seam.
        Z9*Z18          Z8*Z20
}

GADGET MergeBegin {
    INPUT SurfaceCode 0 1 2 3 4 5 6 7 8
    INPUT SurfaceCode 9 10 11 12 13 14 15 16 17

    I 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17  # so that data-qubit error can be injected
    RX 18 19 20

    MPP Z2*Z5*Z18*Z19       # M0
    MPP X5*X8*X19*X20       # M1
    MPP X9*X12*X18*X19      # M2
    MPP Z12*Z15*Z19*Z20     # M3
    MPP Z9*Z18              # M4
    MPP Z8*Z20              # M5

    READOUT M0 M3 M4 M5

    OUTPUT MergedSurface 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20
}

GADGET MergedSE {
    INPUT MergedSurface 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20

    I 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20  # so that data-qubit error can be injected

    MPP Z1*Z2
    MPP X0*X3
    MPP Z0*Z1*Z3*Z4
    MPP X1*X2*X4*X5
    MPP X3*X4*X6*X7
    MPP Z4*Z5*Z7*Z8
    MPP Z6*Z7
    MPP Z10*Z11
    MPP Z9*Z10*Z12*Z13
    MPP X10*X11*X13*X14
    MPP X12*X13*X15*X16
    MPP Z13*Z14*Z16*Z17
    MPP X14*X17
    MPP Z15*Z16
    MPP Z2*Z5*Z18*Z19
    MPP X5*X8*X19*X20
    MPP X9*X12*X18*X19
    MPP Z12*Z15*Z19*Z20
    MPP Z9*Z18
    MPP Z8*Z20

    OUTPUT MergedSurface 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20
}

GADGET MergeEnd {
    INPUT MergedSurface 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20

    I 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17  # so that data-qubit error can be injected
    MX 18 19 20     # M0 M1 M2

    OUTPUT SurfaceCode 0 1 2 3 4 5 6 7 8
    OUTPUT SurfaceCode 9 10 11 12 13 14 15 16 17
}

COMPOSE ComposeMZZR {
    INPUT SurfaceCode 0
    INPUT SurfaceCode 1
    MergeBegin IN(0 1) OUT(0)
% if inner_rounds > 0:
    REPEAT ${inner_rounds} {
        MergedSE 0
    }
% endif
    MergeEnd IN(0) OUT(0 1)
    # MRZZ → MZZ correction: flip patch B's logical-Z frame whenever
    # the joint-parity readout R0 (from MergeBegin, at rec[-1] here)
    # is 1.  Same role as the CONDITIONAL R0 OUT1.LX0 byproduct
    # inside the single-round MZZ.
    CONDITIONAL rec[-1] X0 1
    OUTPUT SurfaceCode 0
    OUTPUT SurfaceCode 1
}

PROGRAM ComposeMZZRMemoryZ {
    PrepareZ 0
    PrepareZ 1
    ComposeMZZR 0 1
    MeasureZ 0
    MeasureZ 1
    ASSERT_EQ rec[-3] 0   # joint LZ_A*LZ_B parity = +1
    ASSERT_EQ rec[-2] 0   # MeasureZ patch A
    ASSERT_EQ rec[-1] 0   # MeasureZ patch B
}
```
<!-- deq-highlight-end: ../examples/lattice-surgery/02_ls_merge_multi_round.deq -->

Because `02_ls_merge_multi_round.deq` `IMPORT`s
`00_lattice_surgery_library.deq`, both files must be noise-injected at the
same $p$ and the noisy multi-round file's `IMPORT` rewired to the noisy
library:

```sh
deq inject si1000 00_lattice_surgery_library.deq --p 1e-4 \
    --out 00_lattice_surgery_library.noisy.deq
deq inject si1000 02_ls_merge_multi_round.deq --p 1e-4 --mako r=3 \
    --out 02_ls_merge_multi_round.r3.noisy.deq
sed -i 's|"00_lattice_surgery_library.deq"|"00_lattice_surgery_library.noisy.deq"|' \
    02_ls_merge_multi_round.r3.noisy.deq

deq simulate ler 02_ls_merge_multi_round.r3.noisy.deq \
    --program ComposeMZZRMemoryZ \
    --shots 30000000 --errors 1000 --batch-size 5000 --seed 42
```

Sweeping the round count $r$ against the single-round baseline
($r = 1$, from `ComposeMZZ` in `00_lattice_surgery_library.deq`) at five
noise rates:

| Physical rate $p$   | LER ($r = 1$, single-round) | LER ($r = 3$)         | LER ($r = 5$)         |
| ------------------- | --------------------------- | --------------------- | --------------------- |
| $1.0\times 10^{-3}$ | $7.44 \times 10^{-3}$       | $4.59 \times 10^{-4}$ | $4.62 \times 10^{-4}$ |
| $5.0\times 10^{-4}$ | $3.60 \times 10^{-3}$       | $1.13 \times 10^{-4}$ | $1.11 \times 10^{-4}$ |
| $3.0\times 10^{-4}$ | $2.07 \times 10^{-3}$       | $4.47 \times 10^{-5}$ | $4.17 \times 10^{-5}$ |
| $2.0\times 10^{-4}$ | $1.32 \times 10^{-3}$       | $1.75 \times 10^{-5}$ | $1.90 \times 10^{-5}$ |
| $1.0\times 10^{-4}$ | $6.57 \times 10^{-4}$       | $4.74 \times 10^{-6}$ | $4.44 \times 10^{-6}$ |

(Target of 1000 logical errors per row with `--errors 1000` and
`--seed 42`; per-row shot counts range from $\sim 2 \times 10^5$ at the
highest noise rate up to $\sim 2 \times 10^8$ at the lowest.)

The $r = 1$ column reproduces the non-FT result: $\mathrm{LER} \approx 7 p$
across the whole range.  The $r = 3$ column instead scales as $\mathrm{LER}
\propto p^2$ — the classic $d = 3$ surface-code suppression restored.  At
$p = 10^{-4}$ the $r = 3$ merge reaches $\approx 5 \times 10^{-6}$, **more
than an order of magnitude below physical** — the same regime the
single-patch FT memory in `surface_code_d3_noisy.deq` achieves, and the
strongest signature that the merge is now genuinely fault-tolerant.

---

## Summary

| Concept                                                | Purpose                                                                                                              |
| ------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| Physical/logical ambiguity                             | A single physical body (six MPPs + MX seam) is consistent with two inequivalent logical actions (`MZZ` vs `MRZZ`); deq's auto-derivation silently picks the `MRZZ` reading unless the user overrides it |
| `PROPAGATE OUT1.LX0 FROM IN1.LX0`                      | Pins the branch-dependent frame flip, selecting the honest `MZZ` reading (individual $\bar Z$ frames left alone).  Equivalent to `CONDITIONAL R0 OUT1.LX0`, chosen here because it matches the compiled form directly |
| Auto-derived joint $\bar X_A \bar X_B$ preservation     | The flow solver finds the joint-XX invariant on its own and anchors it on `OUT0.LZ0` (with the mirror empty `OUT1.LZ0` row) — no user-written `PROPAGATE` needed |
| Empirical calibration for the fixed-port choice        | Product-state discriminators (`ProductZZ_VirtualXA`, `ProductZZ_VirtualXB`) with deterministic outcomes falsify the wrong port |
| Single-round MZZ                                       | Structurally correct after the byproduct, but $\mathrm{LER} \approx 7 p$ across all noise rates — not fault-tolerant |
| `MergeBegin` / `MergedSE` / `MergeEnd` refactor        | Repeated merge measurements give the decoder temporally local edges, restoring $\mathrm{LER} \propto p^2$ at $d = 3$ (see [Composing Gadgets with COMPOSE](compose-gadgets.md) for the REPEAT mechanics) |
| LER at $d = 3$, $p = 10^{-4}$                          | $r = 1$: $\approx 7 \times 10^{-4}$ (above physical); $r = 3$: $\approx 5 \times 10^{-6}$ (more than an order of magnitude below physical) |

Related chapters:

- [Conditional Pauli Corrections: the `CONDITIONAL` Statement](conditional-correction.md) — the CONDITIONAL mechanic itself; this chapter builds on it.
- [Logical operations with multiple inputs and outputs](multi-port-gadgets.md) — the general multi-port framework that MZZ instantiates.
