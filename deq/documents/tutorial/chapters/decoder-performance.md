# Decoder performance: more than a fast solver

A decoding system must keep up with a stream of measurements, not just solve one graph
quickly. Compilation, graph preparation, and scheduling all contribute to the
time before a logical result is available. This chapter uses a growing
lattice-surgery circuit to show where those costs matter.

## The workload: a ladder of logical CNOTs

Imagine a row of surface-code patches. Every layer applies the same ladder of
CNOTs, `CX 0 1, CX 1 2, CX 2 3, ...`, where each patch controls the next:

![Three CNOT-ladder layers on four logical patches, each CNOT skewed from its control to its target](../examples/decoder-performance/ladder-circuit.png)

Filled dots mark controls and circled plus signs mark targets. Each wire represents a **logical
patch**, not a physical qubit. The CNOTs are drawn slightly skewed: on every
patch, the control (dot) comes before the target (⊕). A layer therefore applies
its CNOTs from the last pair to the first, so every target receives its
control's value from *before* the layer. W patches have W−1 CNOTs per layer.

This small DEQ program shows two layers on four patches. It uses the
gadget definitions from the [workload library](../examples/jit-basics/lattice_surgery.py):

```deq
PROGRAM Ladder {
    @START(at=0,duration=0.07)
    PrepareZ0 0
    @START(at=0,duration=0.07)
    PrepareZ0 1
    @START(at=0,duration=0.07)
    PrepareZ0 2
    @START(at=0,duration=0.07)
    PrepareZ0 3

    # Layer 1: the ZZ merges take 0.07-0.14 s, the XX merges 0.14-0.21 s.
    @START(at=0.07,duration=0.07)
    Syndrome 3
    @START(at=0.07,duration=0.14)
    CNOT 2 3
    @START(at=0.07,duration=0.14)
    CNOT 1 2
    @START(at=0.07,duration=0.14)
    CNOT 0 1
    @START(at=0.14,duration=0.07)
    Syndrome 0

    # Layer 2
    @START(at=0.21,duration=0.07)
    Syndrome 3
    @START(at=0.21,duration=0.14)
    CNOT 2 3
    @START(at=0.21,duration=0.14)
    CNOT 1 2
    @START(at=0.21,duration=0.14)
    CNOT 0 1
    @START(at=0.28,duration=0.07)
    Syndrome 0

    @START(at=0.35,duration=0.01)
    MeasureZ 0
    @START(at=0.35,duration=0.01)
    MeasureZ 1
    @START(at=0.35,duration=0.01)
    MeasureZ 2
    @START(at=0.35,duration=0.01)
    MeasureZ 3
}
```

Because each patch is a control before it is a target, the CNOTs of a layer are
listed from the last pair to the first: the source order is the order in which
each patch is used. The two `Syndrome` calls cover the ends of the ladder, which
have only one neighbor each.

The evaluation scales this to **W data patches and 50 layers**, with random
computational-basis inputs. Ancilla patches used during surgery are additional
to W.

## What one CNOT becomes

Lattice surgery implements the logical CNOT through joint measurements: an
ancilla is prepared in `|+>`, coupled first to the control through a ZZ
measurement, then to the target through an XX measurement, and finally measured
in Z. The ladder folds the ancilla's preparation and readout into the merges, so
a CNOT is just two gadgets:

- **`RX1_MZZ`** prepares the ancilla (port 1) in `|+>` as part of the ZZ merge,
  just like the seam qubits between the patches.
- **`MXX_MZ0`** measures the ancilla (port 0) in Z as part of the XX split,
  just as the split measures out the seam qubits.

![A ladder CNOT: a ZZ merge that prepares the ancilla, then an XX merge that measures it](../examples/decoder-performance/lattice-surgery-cnot.png)

Each merge and split lasts **d rounds**. While the control merges with its
ancilla, the target merges with *its* next ancilla; while the target merges with
its ancilla, the control merges with its previous one. Apart from the two ends of
the ladder, no patch is ever idle, and a layer takes 2d rounds (14 for d=7).
The library keeps the separate `PrepareXNonFT`, `MZZ`, `MXX`, and `MeasureZ`
gadgets as well.

Every gadget and composition in the generated library declares an ACTION.
Preparations specify their logical basis and sign, syndrome rounds preserve the
state, and `MZZ`/`MXX` preserve the parity branch reported by their readout.
The integrated ladder contracts include ancilla preparation or destruction;
`MXX_MZ0` also supplies the target's correction from the ancilla-Z result.
The compiler verifies these contracts and derives the required frame updates
before the timed run; no manual frame overrides are needed inside those gadgets.

The library expresses the CNOT as a reusable DEQ subprogram:

```deq
PROGRAM CNOT {
    INPUT SurfaceCode 0
    INPUT SurfaceCode 1
    @START(at=0,duration=0.07)
    RX1_MZZ 0 2
    @START(at=0.07,duration=0.07)
    MXX_MZ0 IN(2 1) OUT(1)
    # MXX_MZ0 already applies the ancilla's Z readout to the target's frame.
    CONDITIONAL rec[-2] Z0 0
    CONDITIONAL rec[-3] X0 1
    OUTPUT SurfaceCode 0
    OUTPUT SurfaceCode 1
}
```

`INPUT` and `OUTPUT` explicitly declare the subprogram's interface, in call
argument order. The numbers name patch wires: `RX1_MZZ 0 2` creates the
temporary ancilla on wire 2 and measures the joint Z parity of wires 0 and 2.
`MXX_MZ0` consumes the ancilla, so its explicit `IN(2 1) OUT(1)` binding keeps
the target on wire 1.

The two `CONDITIONAL` statements use the decoded XX and ZZ readouts to update
the Pauli frame; they need no physical gates. The control's correction depends
on the XX readout, which arrives only when the control is already in its next
merge. That merge does not wait: a correction completes at its latest
dependency, and the next gadget on its wire may run meanwhile, because the
decoder propagates the pending correction through it.

These program-level corrections are intentional: PROGRAM has no ACTION block,
and keeping the surgery calls separate preserves their timing and decoding
boundaries.

Both corrections are Paulis and the circuit is Clifford, so they need not be
applied during the program at all: a client can track them as a Pauli frame and
apply it to the readouts afterwards. The latency evaluation does so. Its ladder
calls the two merges directly, without the `CONDITIONAL` statements, and lists
each layer's ZZ merges, then its XX merges, with even controls before odd ones.
This only works for Pauli corrections; a non-Pauli correction, such as the S
correction of a T gate by teleportation, changes later operations and must be
fed forward in the middle of the circuit.

These annotations author the physical schedule, not a post-export timing pass.
`@START` sets the local source cursor and the duration of that call only.
`@DELAY(seconds)` advances that cursor for following source statements.
An omitted duration is zero; definitions do not provide timing defaults.
Each subprogram has an independent clock relative to its invocation origin.
The native compiler sorts by completion time with source-order ties, remapping
logical references and physical measurement order together. See
[timed simulation](timed-simulation.md#scheduling-a-program) for the full rules.

For W patches and L layers, the program has (W−1)·L CNOTs, so (W−1)·L
`RX1_MZZ` and (W−1)·L `MXX_MZ0` gadgets. Every CNOT produces three
**intermediate readouts** (ZZ, XX, and the ancilla's Z), and each patch has a
**final readout**. With initial data preparation and final measurement, 50
layers produce **102 blocks** of d rounds.

## Nine decoder configurations to run the same circuit

Three execution configurations each run three decoders:

| Configuration | Details |
| --- | --- |
| JIT | Runtime JIT compilation; the window coordinator builds a solver for each window |
| Static + persistent | Compile the static program ahead of time; reuse loaded graphs and solver instances |
| Block | The static program on the `block` coordinator: windows, dependencies, and frame transforms are compiled as the program arrives, and windows decode asynchronously on the decoder pools |

| Decoder | Details |
| --- | --- |
| MWPF c=10 | A hypergraph decoder with `cluster_node_limit=10` |
| MWPM | Fusion Blossom's matching on graphlike errors (`--decoder mwpm`) |
| PyMatching | PyMatching's sparse-blossom matching on the same graph (`--decoder pymatching`) |

MWPF can represent errors involving more than two checks; both matching
decoders filter out unsupported hyperedges, so they find corrections of the
same weight. The MWPF search limit controls work, not elapsed time. Decoder
choice can therefore affect accuracy as well as speed.

All nine share immutable graph preparation where possible. Persistence goes
further by reusing mutable solver instances. Static execution also removes JIT
compilation from the online path, making it attractive for known, repetitive
programs. The compiled coordinator additionally removes dynamic window discovery
and per-gadget async tasks: its window plans are fixed before inputs arrive.

## Measuring latency

How long does a logical readout wait for its decoder? We run each configuration
on ladders of growing width W = 1, 2, 4, ..., with physical measurements
delivered at their scheduled times (70 ms per block of d=7 rounds, `p=0.001`).
The fast-DEM samples fix every random outcome to 0, so the program's assertions
hold without the postponed corrections. A readout's latency is the time from its
last scheduled input to the moment its window commits, so it counts queueing,
compilation, and graph preparation as well as the solver. Each curve stops once
its mean latency exceeds 1 s or W reaches 1024. The measurements ran on a
48-CPU, two-node Xeon 6973P-C VM: the window coordinator with 24 decoder
threads, and the block coordinator with six workers on one node and a decoder
pool of 23 CPUs on the other (see the
[evaluation guide](../examples/decoder-performance/README.md#latency-sweep)).

![Native PROGRAM timing latency through overload or the W=1024 width limit](../examples/decoder-performance/performance.png)

Three lessons stand out. First, the solver is not the whole story: the same MWPM
solver overloads at W=8 with JIT compilation and at W=512 with a static program,
but reaches W=1024 on the block coordinator, which moves compilation and window
bookkeeping off the critical path. MWPF's more expensive search overloads earlier
in every configuration: at W=4, W=128, and W=512.

Second, readouts that wait for each other cost latency even when the decoders
keep up. With the `CONDITIONAL` corrections, each XX readout needs the Pauli
frame of its target, which depends on the decoded XX readout of the next CNOT
along the ladder, and so on to its end; on the block coordinator, median
latency then grew from 0.4 ms at W=2 to about 350 ms at W=1024. Without them,
and with each layer's merges in even-then-odd order, no window waits for a
chain of windows along the ladder. The block coordinator's median intermediate
latency is then almost flat, 0.37 to 0.51 ms from W=2 to W=16. Beyond that, a
layer's 2(W−1) merges, which all complete together, share the decoder pool, and
latency grows to 1.9 ms at W=128 and 12 ms at W=1024.

Third, a faster solver pays off only where solving takes most of the time.
PyMatching cuts the block coordinator's median intermediate latency about
fourfold: 0.078 ms at W=2, 0.14 ms at W=16, and 3.2 ms at W=1024, against
0.37, 0.51, and 12 ms with MWPM. With a static program on the window
coordinator it is faster only at small widths (0.78 against 1.12 ms at W=2),
and both decoders overload at W=512. With JIT compilation, which builds a new
solver for every window, setting up PyMatching's graph costs more than its
search saves: 10.5 against 3.4 ms at W=2, and both overload at W=8.

### What if an answer is late?

The search for a minimum-weight correction takes much longer for some syndromes
than for most. `--decoder deadline` wraps another decoder and gives up after
`deadline_us`, for example with
`{"decoder": "pymatching", "decoder_config": {"pools": "auto", "prebuild": true}, "deadline_us": 500}`.
The window then counts as free of errors, and the coordinator reports its
gadgets as `uncorrected`, so that a program can start over instead of going on
with a frame that is probably wrong. `deq simulate ler` and `deq simulate timing`
count the shots in which this happens, since an early answer without a correction
does not make a decoder fast. With `"prebuild": true`, here or in each pool, every
worker has its solvers from the beginning, and no window misses its deadline
because a solver had to be built.

The deadline has some limits:

- The coordinator goes on soon after the deadline, not exactly at it: usually
  within microseconds on Linux, but up to 16 ms later on Windows. A correction
  that arrives in this time is still used.
- The search itself cannot be interrupted. It keeps its worker busy until it is
  done, and a reset between shots waits for it.
- Only the gadgets whose own correction is missing are `uncorrected`. The frames of
  later gadgets can depend on it, so a program that starts over has to look at all
  earlier gadgets.
- After the decoder gave up on a window, an internal error of the decoder on a
  later window that is connected to it also counts as `uncorrected`, since checks
  are left that may have no explanation. The runtime prints a warning with the
  error.
- `forced_gap` cannot be combined with a deadline, since a missing correction has
  no confidence.

## Logical error rate

Speed is only useful if the answers are right. `deq simulate ler` runs the same
program without wall-clock delays until each width collects 50 logical errors.
Each decoder decodes two kinds of samples: Stim's, from simulating the physical
circuit, and fast-DEM's, drawn from the program's error model with the
assertions as the noiseless reference. A third curve per decoder decodes
fast-DEM samples with the block coordinator, checking that its fixed windows
are as accurate as the window coordinator's. Stim's samples have random
outcomes, so this sweep keeps the `CONDITIONAL` corrections. Widths stop at W=32
to bound the sweep's time.

![Whole-program logical error rate versus width for MWPM and MWPF, with Stim and fast-DEM samples and with the block coordinator](../examples/decoder-performance/logical-error-rate.png)

The plotted rate is the probability that *any* assertion in the whole program
fails, so it grows with width simply because there are more patches and gates.
Compare decoders at the same width instead: MWPF, which also corrects the
hyperedge errors that MWPM drops, has about half MWPM's rate at most widths.
The two samplers agree within their error bars, so fast-DEM samples, which also
scale to programs far beyond Stim's reach, measure the same error rates. The
block coordinator matches the window coordinator at every width.

## Explore further

- [Evaluation guide](../examples/decoder-performance/README.md) explains setup,
  rerunning the sweep, and generating the full brickwall and surgery programs.
