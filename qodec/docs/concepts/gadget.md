# Gadget

A **gadget** is the per-instruction lowering rule. A [code](code.md) gives you the algebra of one QEC code, and an [instruction set](instruction-set.md) gives you the operations on it. A gadget says how one of those operations runs, by pairing it with a circuit that implements it.

A gadget also records parity **checks** for a decoder, the **readouts** it exposes
(logical observables followed by flags), and any additional output **frame**
corrections. Loading preserves these declarations; audit checks whether they
agree with the circuit.

> **Representations.** See [YAML](../representations/yaml.md) for the file format and the [language APIs](model.md#representations) for in-memory access.

The term *gadget* is used for encoded-operation circuits in Aliferis,
Gottesman, and Preskill's [fault-tolerance analysis](https://arxiv.org/abs/quant-ph/0504218).
In qodec, declaring a gadget does not establish its fault tolerance.

## Quick Start

```yaml
# measure_z.gadget.yaml
circuit: {format: stim, source: "M 0 1 2"}
checks:
  - ["circuit.readouts[0]", "circuit.readouts[1]", "in[0].stabilizers[0]"]
  - ["circuit.readouts[1]", "circuit.readouts[2]", "in[0].stabilizers[1]"]
readouts:
  - ["circuit.readouts[0]", "in[0].z[0]"]
```

Only `circuit` is required. The layer supplies the implemented instruction and its operand codes, so the example can refer to `in[0]` without writing `in:`. The circuit uses the default wire order.

| Field         | Required | Meaning                                                                                |
| ------------- | -------- | -------------------------------------------------------------------------------------- |
| `circuit`     | yes      | The implementation in the target ISA: `source`, optional `instruction_set`, ordered `in`/`out` boundary wires, and `format`. See [Circuit object](#circuit-object) for fields and shorthands. |
| `implements`  | no       | The instruction this gadget realizes: `<instruction_set>#<mnemonic>`. Optional — when omitted, the layer that lists the gadget supplies the source ISA and mnemonic; when present, it is checked against the layer. |
| `in`          | no       | Code document paths in input operand order. Each must agree with the layer's `codes` map. |
| `out`         | no       | Code document paths in output operand order. Each must agree with the layer's `codes` map. |
| `checks`      | no       | Parity equations, containing reference strings and integer bits, that XOR to zero on noiseless execution. |
| `readouts`    | no       | The readouts the gadget exposes, as one positional list: the implemented instruction's `observe` outcomes first, then its `flags:` flags. A caller receives these bits in its `circuit.readouts` record. Each entry is one parity equation: a bare array (anonymous) or a single-key `{name: array}` map (named). See [Readouts](#readouts). |
| `parameter_bindings` | no  | Maps instruction parameter names to circuit-source parameter names: `{<parameter>: circuit.source.<name>}`. The `circuit.source.` prefix is on-disk only; the Rust and Python APIs store and return the bare source parameter name. Include only parameters whose supplied values are forwarded. See [Parameterized gadgets](#parameterized-gadgets). |
| `frames` | no | Sparse map from output logical-sign references to additional correction parities. See [Frames](#frames). |
| `metadata`    | no       | [Annotations](model.md#metadata). |

The `implements` field names the instruction this gadget delivers: an ISA path and a mnemonic joined by `#`, pointing at one instruction declared by the source ISA. It is optional, because the manifest already binds a gadget's ISAs and mnemonic. Include it anyway if you want the gadget to be readable on its own; it is then checked against the manifest.

The remaining fields connect that instruction to its implementation:

- **The circuit** (`circuit`) calls instructions in the layer below. Its `in` and `out` list wires, not codes. See [Circuit object](#circuit-object).
- **Parameter bindings** (`parameter_bindings`) forward classical instruction parameters into the circuit source.
- **Checks, readouts, and frames** provide error-detection parities, declared
  classical outputs, and additional output-sign corrections.

## Operand codes and circuit wires

A gadget straddles two layers. The instruction it implements acts on blocks at the layer above; the circuit that realizes it acts on blocks at the layer below. One block above sits on several blocks below, and `circuit.in` / `circuit.out` list those lower blocks in order.

```text
operands, layer above  ──consume in order──▶  circuit.in / circuit.out wires, layer below
```

Three declarations work together:

| piece | said where | what it says |
| ----- | ---------- | ------------ |
| **operands** | on `implements` (`in:` / `out:`) | which upper-level block types enter and leave the instruction |
| **code** | on the layer, in `codes:` | which code each upper-level block type uses (giving its qubit count $N_i$) |
| **wires** | on `circuit`, in `in:` / `out:` | the labels and block types of the lower-level blocks, in order |

For example, the [C4 Hadamard gadget](../../examples/c4c6/c4/hadamard_all.gadget.yaml)
has one input code and one output code. Its circuit swaps the two middle wires
on exit so the logical qubits stay unswapped:

```yaml
in: [../c4.code.yaml]
out: [../c4.code.yaml]
circuit:
  source: ./hadamard_all.stim
  out: [0, 2, 1, 3]
checks:
  - ["out[0].stabilizers[0]", "in[0].stabilizers[1]"]
  - ["out[0].stabilizers[1]", "in[0].stabilizers[0]"]
```

Here `out[0]` is the C4 code, while `circuit.out` lists four wires.
You can omit either top-level list independently. If present, it must give
one path per operand, repeating the path for repeated operands. `[]` means
zero operands, not "infer this list". `null` is not a list and is rejected.
Paths are relative to the gadget document and must resolve to the same code
documents as the layer's bindings.
They cannot supply a missing binding. Saving a loaded gadget preserves which
lists were written and updates their paths if the files move.

When `circuit.instruction_set` declares more than one block type, each wire names its block type explicitly as a single-key map:

```yaml
circuit:
  instruction_set: ./mixed.isa.yaml
  source: ./gadget.yaml
  in:  ["0": qubit, "1": qubit, "2": rebit]
  out: ["0": qubit, "1": qubit, "2": rebit]
```

Each resolved `Wire` has a `label` and a `block`. For example, if `qubit`
is the only declared block type, the input list `[2, 0]` gives two wires:
`("2", "qubit")` followed by `("0", "qubit")`. Each wire can carry more than
one qubit if its block type does.

Operands consume wires from left to right according to their layer-bound code widths:

- **Order matters.** The list sets the qubit order within each codeword (such as `[0, 2, 1, 3]`) and the order of the operands.
- **Widths slice multiple operands.** Upper operand $i$ needs $N_i$ code qubits from `layer.codes[operand_i.block]`; each lower wire supplies `encodes` qubits from `circuit.instruction_set`. For example, if `implements.in` is `[c4c6_block, c4c6_block]` with C6 ($N_0 = N_1 = 6$) over lower `c4c6_block`s (`encodes = 2`), six wires `0..5` slice into `0, 1, 2` for `in[0]` and `3, 4, 5` for `in[1]`.
- **Single-type shorthand.** When `circuit.instruction_set` declares one block type, bare labels `[0, 2, 1, 3]` infer that block type automatically.
- **`in[i]` and `out[i]` address operand codes.** Parity equations and model paths write `in[0].stabilizers[0]` and `out[0].z[1]`, indexing the operand codes bound by the layer.

Omit `circuit.in` or `circuit.out` to infer wires. An explicit `[]` declares
zero wires. `[""]` declares one wire with an empty label, and `[{"": qubit}]`
also specifies its block type. `null` is not a wire list and is rejected.

Loading and saving check that wire labels are unique per side and that wire block types are declared in `circuit.instruction_set`. Audit checks whether the wires have the exact capacity required by the operand codes.

**Eliding `circuit.in` / `circuit.out` at the default layout.** When `circuit.instruction_set` declares a single block type whose `encodes` width divides each operand code's qubit count, and the wires are `0 .. M - 1` in order, `circuit.in` or `circuit.out` may be omitted on disk and is inferred on load (and re-elided on save). Write `in` or `out` on `circuit` only when wires are permuted, non-contiguous (such as skipping ancilla or seam wires), non-numeric, or multi-typed.

Ancilla wires used inside `circuit.source` but absent from `circuit.in` and `circuit.out` are local to the gadget circuit.

## Circuit object

The `circuit` field has `source` and optional `instruction_set`, `format`, `in`,
and `out` fields. A circuit needing only its source may use a bare path string
or an inline call list; see [shorthands and alternative forms](../representations/yaml.md#shorthands-and-alternative-forms).

| Circuit object field | Required | Meaning                                                                                          |
| -------------------- | -------- | ------------------------------------------------------------------------------------------------ |
| `instruction_set`                | no       | The ISA the circuit's source calls into. Block-type names in `in:`/`out:` are interpreted in this ISA's `blocks:` table. When omitted, the layer that lists the gadget supplies the target ISA (the layer below's); when present, it is checked against that layer. |
| `source`             | yes      | The circuit source: a path string (e.g. `./foo.stim`), inline Stim/OpenQASM content (a string, requires `format`), or an inline-YAML call list (a sequence) |
| `format`             | no       | Tags a string `source` as inline content, for example `stim`, `yaml`, or `openqasm`. A tag can name a language without a qodec parser. Without a tag, a string source is a file reference. Inline call lists need no tag. |
| `in`                 | no       | Ordered input wires: list of `{<label>: <block-type>}` entries (written `"0": qubit` in flow style), or bare labels `[0, 1, 2]` when `circuit.instruction_set` declares one block type. Elidable at the sequential `0 .. M - 1` layout. |
| `out`                | no       | Ordered output wires (same shape as `in`).                                                       |

Use the object form when the circuit needs fields beyond its source, such as inline `format` or non-default `in:`/`out:` wires.

Circuit bits are addressed as `circuit.readouts[<i>]`. Each call contributes its
`observe` outcomes first, then its declared flags. Both count toward the next
call's readout indices; hidden reset outcomes do not.

```yaml
circuit:
  instruction_set: ./stim.isa.yaml
  source: ./measure_zz.stim
  in: [0, 3, 1, 2]
checks:
  - ["circuit.readouts[0]", "in[0].stabilizers[1]"]
```

qodec parses supported circuit sources to identify calls, block labels, and readouts.
It does not derive the circuit's quantum behavior from these declarations.
See [validation](validation.md) for the checks it performs.

## Parameterized gadgets

An instruction declares classical parameters; a call supplies arguments for them. The gadget can forward those arguments to parameters of its circuit source:

`parameter_bindings: {<param>: circuit.source.<source_name>}` maps an instruction parameter to a circuit-source parameter. See [forwarded parameters](../representations/yaml.md#forwarded-parameters) for the call syntax.

Example: a logical `rotate_z(theta)` that lowers to a single physical `rotate_z` on the data qubit. Its `in`/`out` boundary takes the default layout and is inferred, so only the circuit and the binding map remain:

```yaml
implements: ./repetition3.isa.yaml#rotate_z   # declares parameters: {theta: number}
circuit:
  source:
  - rotate_z: [0, theta: theta]   # operand 0, then the theta argument (bare name → reference)
parameter_bindings:
  theta: circuit.source.theta  # the instruction's theta -> the source's `theta` parameter
```

The names on the two sides need not match: `parameter_bindings: {theta: circuit.source.angle}` is equally valid. Arguments for `bit` parameters are forwarded the same way.

Values fixed in the circuit can be written as literal arguments and need no
forwarding entry. Audit checks whether each `parameter_bindings` key names a
parameter declared by the implemented instruction. Loading preserves these
bindings without checking their uses or interpreting circuit-source parameters.

## Sourcing

`checks` and `readouts` may each be inline or held in an external sibling file: inline suits small gadgets, external suits machine-generated artifacts. The schema is identical either way, and `circuit`, `in`, and `out` are always inline. See [the YAML representation](../representations/yaml.md#loading) for how a gadget names a sidecar file.

Both are **optional**. Omitting `checks` or `readouts` declares no equations;
it does not assert that the circuit has no such relations. Downstream tools may
derive them from the circuit and code. qodec stores the authored equations.

Circuit source formats and call syntax, including per-call `select` annotations, are documented in [the YAML representation](../representations/yaml.md#circuit-sources).

## Parity equations: property-path references

Checks, readouts, and frame values use the same XOR expressions. A term is a
reference string or the integer bit `0` or `1`. For example,
`["circuit.readouts[0]", 1]` complements the first circuit bit. Reference strings
address circuit bits, declared readouts, or encoding signs relative to the
gadget. Frame values have the narrower input rules described in [Frames](#frames).

`circuit.readouts[i]` names a circuit output bit. `readouts[i]` names the gadget's
own declared output bit, defined by its readout equation. Neither is an external
file reference.

**Reference grammar.** The supported path forms are listed below. The encoding
entry is required: `in[0].stabilizers[0]` addresses stabilizer 0 of the first
input block, and `in[1].stabilizers[0]` addresses stabilizer 0 of the second.
This is a closed grammar, not a general JSONPath evaluator.

Take the destructive `measure_zz` gadget. Its analytical surface is three parity equations, each a flat list of terms:

- **`check 0`**: `circuit.readouts[0]`, `circuit.readouts[1]`, `circuit.readouts[2]`, `circuit.readouts[3]`, together with `in[0].stabilizers[1]`. Those five signs XOR to zero on a clean run.
- **`readouts[0]`**: `circuit.readouts[0]`, `circuit.readouts[2]`, and `in[0].z[0]`. Their XOR defines the logical bit at observable position 0 (the instruction's first `observe` outcome).
- **`readouts[1]`**: `circuit.readouts[0]`, `circuit.readouts[1]`, and `in[0].z[1]`. Their XOR defines the logical bit at position 1.

![One check combines four circuit bits with an input stabilizer sign; two readouts each combine two circuit bits with their logical Z sign.](../images/gadget-references.svg)

Flags use the same reference paths and the same XOR combinator as observables. A called gadget's flag is just another bit in the one measurement record (it emits as a plain `circuit.readouts[<i>]`), so a higher gadget references it like any measurement. See [Readouts](#readouts).

In the hand-authored default, **each list element is exactly one term**, so the list length is the term count. The positional grammar:

| term shape                                          | What it names                                                                  |
| --------------------------------------------------- | ------------------------------------------------------------------------------ |
| `circuit.readouts[<i>]`                             | A measurement outcome from the gadget's circuit. |
| `readouts[<i>]`                                    | A gadget readout defined by another equation. |
| `in[<entry>].stabilizers[<i>]`                      | A stabilizer sign of the input encoding at positional `<entry>` |
| `in[<entry>].x[<i>]` / `…z[<i>]`                    | A logical $X$ / $Z$ sign of input encoding `<entry>`                 |
| `out[<entry>].stabilizers[<i>]` / `…x` / `…z`       | Same, but for the output encoding                                              |

**Selector slices and unions.** One expression can select several bits: a slice
`circuit.readouts[0:4]` selects `0, 1, 2, 3` (stop exclusive), a strided slice
`[0:6:2]` selects `0, 2, 4`, and a union `[3,1,3]` selects those indices in that
order, including duplicates. An equation with two expressions,
`["circuit.readouts[0:4]", "in[0].stabilizers[1]"]`, therefore XORs five bits.
Empty or reversed slices and zero strides are rejected. Only the final brackets
accept selectors; an encoding entry such as `in[0]` is always a single index.

Loading stores each reference as a parsed `Reference`, with its original path
text. Slices stay compact; expansion is requested by the consumer, not performed
during parsing. Rust and Python expose `segments` and `expand()` to inspect
the path without parsing the text again.
Saving retains the authored spelling, including leading zeroes and spaces in
unions. Reference equality and hashing ignore spelling differences while keeping
selection shape, order, and duplicates significant. Compare with another
`Reference`, not a raw string. See [model paths](paths.md#reference-structure).

## Checks

A **check** asserts that the XOR of the terms in its equation is deterministically zero under noiseless execution. Checks are the primary error-detection signal a decoder consumes.

[deq](https://github.com/microsoft/qdk-ec/tree/main/deq) calls these *detectors*, and can either derive them by analyzing the Clifford circuit or take them as declared. qodec's `checks` are optional in the same way: a gadget's circuit may be written in a format qodec does not interpret, and an author may want to state fewer or different checks than a circuit admits. A tool that derives checks can write them into a gadget, and one that reads a gadget need not derive them.

`checks:` is a list of parity equations. Each term is a reference string or the
integer literal `0` or `1`. Constants combine by XOR: `[1, 1]` and `[]` both
evaluate to zero. Booleans, floating-point numbers, and other integers are not
parity terms. Checks, readouts, and frames share this expression format.

The one-check example from `measure_zz`, the four measurement outcomes XORed with one input stabilizer sign (one term per element):

```yaml
checks:
  - ["circuit.readouts[0]", "circuit.readouts[1]", "circuit.readouts[2]", "circuit.readouts[3]", "in[0].stabilizers[1]"]
```

A check can relate an input stabilizer sign to an output sign:

```yaml
checks:
  - ["in[0].stabilizers[0]", "out[0].stabilizers[0]"]
```

For a per-stabilizer idle round on a `[[4,2,2]]` block, each measurement outcome equals its matching input stabilizer sign, and the output stabilizers equal the input ones:

```yaml
checks:
  - ["circuit.readouts[0]", "in[0].stabilizers[0]"]
  - ["circuit.readouts[1]", "in[0].stabilizers[1]"]
  - ["circuit.readouts[0]", "out[0].stabilizers[0]"]
  - ["circuit.readouts[1]", "out[0].stabilizers[1]"]
```

### Carry-forward across gadgets

Consecutive gadgets share a boundary: an output stabilizer sign is the next gadget's input sign on the same block. The `<entry>` indices are local to each gadget.

By default, a gadget declares nothing about how its input stabilizer signs relate to its output signs. An unmentioned stabilizer is not assumed to pass through unchanged. The model allows this information to be left out so tools can derive it from the circuit and add it to the gadget.

## Frames

A measurement-based preparation can leave a known logical Pauli correction on
its output. Record that correction without adding physical gates:

```yaml
frames:
  "out[0].z[0]": ["circuit.readouts[6]", "circuit.readouts[8]"]
  "out[0].z[1]": ["circuit.readouts[6]", "circuit.readouts[7]",
                   "circuit.readouts[8]", "circuit.readouts[9]"]
```

These are the C6 Z-preparation corrections. The first entry flips the first
output logical Z sign when measurement bits 6 and 8 differ. A Z-sign correction
is a logical X Pauli; an X-sign correction is a logical Z Pauli. The keys address
the output encoding and its logical operator list, not circuit qubits.

`frames` is a sparse map. Missing entries and `[]` mean no additional correction;
omitting the field is equivalent to `{}`. Ordinary incoming-frame transport is
not reset. No correction is inferred from checks. Each key must identify one
output logical X or Z sign; aliases for the same target are ambiguous.

Values are XOR expressions, not assertions that their result is zero. Literal
`1` complements a parity, and `[1]` specifies a constant correction. Available
inputs are `circuit.readouts[...]`, integer bits `0` and `1`, and `readouts[...]`
aliases whose definitions resolve entirely to those terms. Neither `in[...]`
nor `out[...]` encoding signs may appear in a value, directly or through an
alias. This remains invalid even if repeated forbidden terms would cancel.
Cyclic aliases are also invalid. These restrictions are specific to frame
deltas; checks and readout equations still permit encoding-sign references.
Loading preserves drafts; audit reports invalid frame declarations as errors.

A consumer evaluates this exact map and carries the corrected frame to the next
gadget. Action audit compares the interpreted circuit with the instruction's
independent action. Fault analysis must retain the map: a recorded-bit error can
change a logical correction without changing the physical state. Incoming
frames can also flip circuit measurement bits; normal propagation accounts for
their effect on this delta rather than assuming zero incoming signs.
Non-Clifford and selected-call fault analysis retain their own limits.

## Readouts

A gadget's `readouts` expose one bit per implemented `observe` outcome, followed
by one bit per declared flag. An entry is a bare parity array or a single-key
`{name: array}` map. Its position determines its role and identity; a name is
only a label. Inside the gadget, entry `i` is `readouts[i]`. A calling circuit
receives it at that call's offset in the caller's `circuit.readouts` record.

A gadget for a [mapped](instruction-set.md#map-the-whole-action-over-groups)
instruction implements one application of the action. Its readouts are that
application's outcomes, then its flags. A caller receives one copy per stripe,
in stripe order.

[deq](https://github.com/microsoft/qdk-ec/tree/main/deq) uses the same word for
the same thing: its `READOUT` names the measurement-record bits a gadget hands
back. qodec's entry is a parity equation rather than a bare bit list, because a
logical readout usually XORs several measurements with a logical-operator sign.

```yaml
readouts:
  - ["circuit.readouts[0]", "in[0].z[0]"]                    # observable: observe outcome 0
  - reject: ["circuit.readouts[1]", "circuit.readouts[3]"]   # flag
```

**Observables.** The first equation above defines the logical Z measurement
result as circuit bit 0 XOR the incoming logical-Z frame sign. The frame term
is needed even for a destructive measurement: destroying the block does not
remove the correction needed to interpret the recorded result.

**Flags.** A flag is a check the gadget publishes rather than keeps. Like a check it is a parity that reads zero whenever execution was faultless. Unlike a check, which stays decoder-internal and is spent on working out the correction, a flag is handed to the caller to act on. The `reject` from a fault-tolerant preparation is a typical case, an erasure herald another.

A flag is opaque from above and explicit from below. The instruction declares only a name in its [`flags:` list](instruction-set.md#instruction-structure), so a caller sees a bit called `reject` and nothing about where it came from. The gadget supplies the equation behind it, in its `readouts:` list after the observe outcomes.
The caller decides whether to use the flag for decoding, selection, or another
policy; qodec does not require discarding the shot.

**Combining flags (the OR lives in `select`).** A flag is a *single* parity. Where a protocol needs "reject if *any* of several checks fired," it declares several flags (in the instruction's `flags:` field) and the consumer post-selects over them with `select` (accept iff all are zero). The one nonlinear step, the OR, lives in the consumer's accept/reject policy, never in a gadget equation, so the decoding surface stays linear.

**Completeness.** Audit requires one equation per observe outcome and declared
flag, in that order. Missing or partial equations are undefined and produce
audit errors, although qodec can preserve such drafts. A tool may derive missing
equations when its analysis supports the gadget; omission does not promise that
derivation will succeed. An explicit `[]` declares zero and is checked as such.
Use it for a flag only when zero is the intended value.

### Outputs of an instruction: observables, flags, and checks

Three related concepts:

| Concept        | Where declared                                   | What it tells the decoder                                                                 | Decoder action                                |
| -------------- | ------------------------------------------------ | ----------------------------------------------------------------------------------------- | --------------------------------------------- |
| **Observable** | Gadget `readouts:` (an `observe`-outcome position)| A logical result, returned in the caller's circuit readout record | Correct using the decoder                     |
| **Flag**       | Gadget `readouts:` (a `flags:`-field position)| A parity published to the caller (e.g. a "preparation failed" bit) | Pass through unchanged, no correction |
| **Check**      | Gadget `checks:` field                           | A parity equation that should be deterministically zero in the absence of errors           | Treat non-zero as an error syndrome and decode|

See [Gadget verification](validation.md#gadget-verification) for the conditions a verifier should check.
