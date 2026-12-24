# Inspecting and Inferring Logical Actions

An `ACTION` describes a gadget's intended logical operation, including the
measurement results it returns. When inspecting a gadget library, you may want
to see that operation as a small logical circuit rather than work through its
physical gates and frame equations.

The `deq logical-action` command prints the ideal, noiseless operation of each
selected gadget or composition after Pauli-frame corrections.
It validates and preserves an authored ACTION;
when no action is declared, it infers a circuit from the compiled convention.
An inferred action describes the implementation's ideal behavior, not necessarily
what its author intended. Review it before adopting it as a contract.

This chapter builds on [declaring the logical action](language-basics.md#declaring-the-logical-action)
and [logical actions for COMPOSE](compose-repropagate.md). We will inspect the
command's output, select definitions from a library, and distinguish authored
contracts from inferred behavior.

## Run the command

```sh
deq logical-action circuit.deq
deq logical-action codes.deq gadgets.deq --gadgets MeasureXX,MeasureZZ
deq logical-action circuit.deq --gadgets CxAll --gadgets PrepareZAll
deq logical-action template.deq --mako "d=3" --skip-mako-warning
```

The analysis uses native `paulimer` algebra and shared circuit lowering; no
Stim installation is required.

## Output

Stdout contains plain ACTION blocks, each preceded by a definition-name comment:

```deq
# MeasureZZ
ACTION {
    INPUT Code422 0 1
    MPP Z0 Z1
}

# MeasureXX
ACTION {
    INPUT Code422 0 1
    MPP X0 X1
}
```

Copy each `ACTION { ... }` block immediately after the corresponding gadget or
compose's closing brace. The name comment can be copied too. Replace any previous
action rather than appending a second one. No wrapper removal, newline unescaping,
or extraction tool is needed. Files are not modified.

`INPUT` and `OUTPUT` inside the circuit preserve port code names and ordering,
using **logical indices**, not physical qubit labels. Separate port metadata,
Pauli flows, intermediate matrices, and status fields are not printed.

`MPP X0 X1` measures two observables and emits two outcomes. `MPP X0*X1`
measures one joint observable and emits one outcome. The emitted measurements
match the declared READOUT stream in its existing order.

When synthesis is unavailable or validation fails, a diagnostic naming the
definition goes to stderr, and no block is emitted for it. Other selected
definitions are still processed. Code-free scalar circuits can be reported
without CODE definitions.
Unmatched names emit nothing. Input that cannot be loaded, such as no files,
invalid Mako arguments, or parsing errors like duplicate definitions, produces
a diagnostic on stderr, no stdout output, and exit status 1.
Warnings and renderer diagnostics also go to stderr, keeping stdout copyable.
Per-definition diagnostics do not change the exit status, so this is not a
verification gate: check stderr for diagnostics.

## Selection

Without `--gadgets`, only definitions originating in explicitly listed files are
reported. Imports remain available as dependencies. `--gadgets` accepts
comma-separated names and repeated options; all values are combined.
Names are case-sensitive and surrounding whitespace is ignored. Imported
definitions can be selected. Duplicates are reported once; unmatched names are
ignored. Gadgets precede composes. `PROGRAM` definitions are not analyzed.

Python CLI calls use `gadgets=["MeasureXX", "MeasureZZ"]`. `None` and an empty
list select local definitions. `--mako` supplies string-valued `key=value`
variables through the shared renderer and implies `--skip-mako-warning`.
Logical-channel and code-algebra validation is limited to selected definitions
and their required dependencies. Parsing, duplicate-name checks, and structural
validation apply to all loaded definitions, including imports. An invalid
unselected definition can therefore prevent the command from reaching analysis.

## Authored contracts take precedence

If a selected `GADGET` or `COMPOSE` already has an `ACTION`, the command validates
that definition and its dependencies **without replacing the action**, then
prints the authored circuit. Its gate sequence, logical labels, and `REPEAT`
structure are preserved; formatting is regenerated and source comments are not
retained. An invalid contract produces an error, never a substitute circuit.
An explicitly empty `ACTION {}` is a contract too, not a request for inference.
Supported `READOUT AUTO` and Clifford `PRESELECT` contracts follow the normal
validator rather than the more restrictive inference path.

The logical operation is the ideal physical implementation **with its compiled
Pauli frame**, not the raw physical channel. For example, an empty physical body can
implement logical X through its outgoing frame:

```deq
GADGET LogicalX {
    INPUT Code 0
    OUTPUT Code 0
} ACTION {
    INPUT Code 7
    X 7
    OUTPUT Code 7
}
```

For a one-physical-qubit code, this is a valid logical-X contract. The command
retains `X 7`; it does not replace it with physical identity.

If no ACTION exists, inference uses the already compiled output-frame
corrections and resolved readout equations, including explicit `PROPAGATE`
rows. It verifies the inferred channel with those frame rows fixed, so the
reporting operation cannot silently choose a different convention. For example,
the default compiler may absorb a physical Pauli or measurement byproduct into
the frame; its corrected action can therefore differ from the raw gates.

An outer composite ACTION is authoritative. With no outer ACTION, the merged
child contracts and corrections determine the inferred channel. A child may
use `READOUT AUTO` when its own validated ACTION supplies the contract.
ACTION fixes the logical channel; it need not uniquely fix every propagation
matrix entry. Explicit PROPAGATE rows retain their role in pinning those choices.

## Default propagation and full-channel audit

Without an ACTION, default logical-frame inference uses a code-relative Choi
simulation: physical qubits have unspecified initial states, and only the input
logical qubits receive reference qubits. It solves the input/output frame
relations directly instead of constructing the entire physical flow space.
Signed measurements and feedback use the same primitive execution as ACTION
analysis; reset outcomes remain hidden.

ACTION synthesis and audit use the full signed ideal channel, including output
stabilizers and ordered readout correlations. Default-row inference alone does
not verify those contracts. Authored ACTIONs bypass default logical-row inference
and constrain the channel directly.

For underdetermined channels, different inference algorithms can choose different
valid frame conventions. Use ACTION to pin the logical behavior, and explicit
PROPAGATE rows as well when the exact frame matrix matters.

## Supported circuits and guarantees

Synthesis covers Clifford unitaries, stabilizer preparations, destructive and
nondestructive Pauli measurements, resets, hidden outcomes, ordered affine
readouts, and physical Pauli feedback such as `CX rec[-1] 0`. Signed and
correlated readouts are preserved, including duplicate, constant, and random
bits. Compositions use the shared inliner and resolved-readout binder, retaining
inherited frame contributions rather than concatenating local readout equations.

Simple measurements use short `MPP`/`MPAD` circuits. Pure preparations use resets
and a signed Clifford encoder. Unitaries use signed-tableau elimination. More
general channels use a stabilizer Choi resource with coherent teleportation:
discarded registers are reset, and only the declared classical outputs are
measured. Internal reset outcomes do not become extra ACTION measurements.
This general construction prioritizes correctness and can use more auxiliary
qubits and gates than a hand-written circuit.

For retained quantum outputs, the complete channel is checked before selecting a
short measurement circuit. Measuring Z individually and publishing their parity
is **not** replaced by joint ZZ measurement: these operations have different
effects on coherence within a parity subspace.

Every inferred candidate passes the existing full ACTION validation before emission,
including its output code, declared READOUTs, explicit `PROPAGATE` constraints,
and child contracts. Both decode and simulation instruction views are audited. Inference also checks
the existing frame convention without allowing frame or readout-sign changes.

This validation concerns the **noiseless logical channel**. Noise instructions
and measurement-error probabilities are excluded from that channel comparison.
For example, physical `M(0.5) 0` can yield an ideal logical Z measurement even
though its sampled result has a 50% error probability. A validated ACTION does
not certify error suppression, noisy performance, or loss recovery.

Physical labels are compacted in the in-memory verification copy; loss analysis
is disabled only for that verification build. Physical source noise is not
rewritten.

An ACTION's own auxiliary qubits, those not declared by an `INPUT` port, start
in an **unspecified** state, not a maximally mixed one. The audit rejects an
ACTION whose ideal channel depends on that state, so reset each auxiliary qubit
before using it, as the four-CX example in
[Pauli-envelope loss decoding](pauli-envelope-loss-decoding.md) does with `RX 5`.
When a gadget's simulation view differs from its decode view, either in its
lowered gates or in the measurements its `PRESELECT` statements resolve to,
both views are audited against the same ACTION.

Inference checks that retained logical outputs and readouts are independent of
unspecified input gauge degrees and uninitialized ancillas. It rejects a
gauge-dependent channel rather than presenting a maximally-mixed-gauge average
as universally equivalent. This check is applied after compiled frame corrections.
Unused, reset, or frame-corrected gauge qubits do not prevent inference.
Authored contracts use the existing full ACTION validator.

Currently unsupported:

- Non-Clifford instructions, including parameterized rotation instructions on
  the non-Clifford analysis path. A dephasing approximation is never emitted as
  an exact logical rotation.
- Inference through `PRESELECT`: accepted-branch synthesis needs explicit
  postselection semantics. An existing valid Clifford ACTION is still returned.
- `READOUT AUTO`: without an authored contract, the intended classical interface
  is not specified.
- Adding ACTION directly to a gadget with `VIRTUAL`/`CONDITIONAL` declarations:
  migrate those shortcuts to `PROPAGATE` first. Corrections on children and
  compose-level `CONDITIONAL` statements are included in an inferred outer action.
- Arbitrary conditional Clifford gates and nonlinear classical feedback.

An inferred circuit describes the current implementation's ideal behavior, not independent
evidence of the author's intent. Review it before adopting it as a regression
contract.

## Python APIs

```python
from deq.circuit.parser import DefinitionIndex, render_and_parse_file
from deq.transpiler.actions.synthesis import synthesize_action_circuit

document = render_and_parse_file("circuit.deq")
definitions = DefinitionIndex.from_file(document)
circuit = synthesize_action_circuit(
    definitions.gadgets["MeasureXX"],
    definitions.codes,
    definitions.gadgets,
    definitions.composes,
)
```

The result is an ACTION body expressed as deqagram statements: a copy of the
validated authored body if present, or a newly synthesized body otherwise. Unsupported
synthesis raises `UnsupportedActionSynthesis`; malformed sources can raise
`ValueError`. `deq.transpiler.circuits.clifford.synthesize_clifford` exposes the
signed-tableau-to-gates step independently.

Detailed Pauli-flow inspection remains available through
`deq.transpiler.actions.analysis.gadget_action` and `compose_action`. Those
lower-level inspection APIs retain their documented legacy correction omissions
and conservative non-Clifford analysis; the CLI no longer uses their abbreviated
report as the target channel for synthesis.

## Foundations and validation evidence

[Stabilizer circuit verification](https://arxiv.org/abs/2309.08676), Theorem 4.2,
Algorithm 6.2 and Section 8, gives constructive general forms and affine outcome
maps for stabilizer circuits and their encoded actions.
[Characterization of non-adaptive Clifford channels](https://arxiv.org/abs/2311.06133),
Theorem 1, relates mixed stabilizer Choi states to Clifford dilations. Classical
readout registers must be retained in the Choi description to specify the
instrument, not just its unconditional quantum channel.

The production channel implementation is in
[`actions/channels.py`](../../../deq/transpiler/actions/channels.py).
The independent branch-density oracle in
[`channel_reference.py`](../../../tests/transpiler/actions/channel_reference.py)
and the
[`channel_synthesis_test.py`](../../../tests/transpiler/actions/channel_synthesis_test.py)
tests compare full quantum/classical Choi matrices, including outcome
probabilities and conditional maps on entangled references. They also validate
emitted ACTIONs. Cases cover signed measurements, lost coherence, hidden records,
affine readout correlations, resets, feedback, teleportation, encoded `MeasureXX`,
multiple code ports, compositions, and gauge/conditional-Clifford counterexamples.
These bounded numerical tests supplement the signed algebraic audits; they are
not a formal completeness proof of the implementation.

## Summary

- Use `deq logical-action` to inspect a gadget's or composition's ideal,
  frame-corrected operation in its logical basis.
- Authored ACTIONs are validated and preserved; missing actions are inferred
  without changing the compiled frame convention.
- Review inferred circuits before adopting them as contracts, and check stderr
  for definitions that could not be analyzed.
- To inspect the physical checks, error model, and frame equations alongside the
  action, continue with [Debugging Your .deq Program](debug-deq-program.md).
