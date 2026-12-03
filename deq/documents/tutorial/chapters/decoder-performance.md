# Decoder performance: more than a fast solver

A decoding system must keep up with a stream of measurements, not just solve one graph
quickly. Compilation, graph preparation, and scheduling all contribute to the
time before a logical result is available. This chapter uses a growing
lattice-surgery circuit to show where those costs matter.

## The workload: a brickwall of logical CNOTs

Imagine a row of surface-code patches. One layer applies CNOTs to pairs
`(0,1), (2,3), ...`; the next shifts the pairs to `(1,2), (3,4), ...`.
The alternating pattern looks like a brick wall:

![Two brickwall layers on four logical patches, with CNOTs alternating between neighboring pairs](../examples/decoder-performance/brickwall-circuit.png)

Filled dots mark controls and circled plus signs mark targets. Each wire represents a **logical
patch**, not a physical qubit. Idle patches still perform syndrome extraction
so that errors remain detectable.

This small DEQ program illustrates two layers on four patches. It uses the
gadget definitions from the [workload library](../examples/jit-basics/lattice_surgery.py):

```deq
PROGRAM Brickwall {
    @START(at=0,duration=0.07)
    PrepareZ0 0
    @START(at=0,duration=0.07)
    PrepareZ0 1
    @START(at=0,duration=0.07)
    PrepareZ0 2
    @START(at=0,duration=0.07)
    PrepareZ0 3

    # Ancilla preparation overlaps the preceding data block.
    @START(at=0.06,duration=0.22)
    CNOT 0 1
    @START(at=0.06,duration=0.22)
    CNOT 2 3

    @START(at=0.27,duration=0.22)
    CNOT 1 2
    @START(at=0.28)
    REPEAT 3 {
        @DELAY(0.07)
        Syndrome 0
    }
    @START(at=0.28)
    REPEAT 3 {
        @DELAY(0.07)
        Syndrome 3
    }

    @START(at=0.49,duration=0.01)
    MeasureZ 0
    @START(at=0.49,duration=0.01)
    MeasureZ 1
    @START(at=0.49,duration=0.01)
    MeasureZ 2
    @START(at=0.49,duration=0.01)
    MeasureZ 3
}
```

Each REPEAT sets the PROGRAM cursor to 0.28 s once, then advances it by 0.07 s
before each syndrome call. These zero-duration calls deliver at 0.35, 0.42,
and 0.49 s. Use explicit call durations when execution intervals, rather than
only measurement delivery times, need to be modeled.

The evaluation scales this to **W data patches and 50 layers**, with random
computational-basis inputs. Ancilla patches used during surgery are additional
to W.

## What one CNOT becomes

Lattice surgery implements the logical CNOT through joint measurements.
An ancilla is prepared in `|+>`, coupled first to the control through a ZZ
measurement, then to the target through an XX measurement, and finally measured
in Z. Each stage includes syndrome extraction:

![A logical CNOT expanded into ancilla preparation, ZZ surgery, XX surgery, and ancilla measurement](../examples/decoder-performance/lattice-surgery-cnot.png)

The ancilla's **PrepareXNonFT uses one SE round**, overlapped with the final round
of the preceding data block. It does not add a separate time block.
Every idle **SE block lasts d rounds**. The ZZ and XX gadgets merge neighboring
patches, measure their joint parity for d rounds, and split them again.
The readout **MeasureZ is a single transversal measurement layer**, timed as
one round: its checks compare the measured data with the last syndrome round.
Initial data-patch preparation is unchanged and still takes d rounds.
`NonFT` makes explicit that this preparation is not independently fault-tolerant;
the following merge supplies the additional syndrome history.

Every gadget and composition in the generated library declares an ACTION.
Preparations specify their logical basis and sign, syndrome rounds preserve the
state, and `MZZ`/`MXX` preserve the parity branch reported by their readout.
The compiler verifies these contracts and derives the required frame updates
before the timed run; no manual frame overrides are needed inside those gadgets.

The library expresses that expansion as a reusable DEQ subprogram:

```deq
PROGRAM CNOT {
    INPUT SurfaceCode 0
    INPUT SurfaceCode 1
    @START(at=0,duration=0.01)
    PrepareXNonFT 2
    @START(at=0.01,duration=0.07)
    MZZ 0 2
    @START(at=0.01,duration=0.07)
    Syndrome 1
    @START(at=0.08,duration=0.07)
    MXX 2 1
    @START(at=0.08,duration=0.07)
    Syndrome 0
    @START(at=0.15,duration=0.01)
    MeasureZ 2
    @START(at=0.15,duration=0.07)
    Syndrome 0
    @START(at=0.15,duration=0.07)
    Syndrome 1
    CONDITIONAL rec[-2] Z0 0
    CONDITIONAL rec[-3] X0 1
    CONDITIONAL rec[-1] X0 1
    OUTPUT SurfaceCode 0
    OUTPUT SurfaceCode 1
}
```

`INPUT` and `OUTPUT` explicitly declare the subprogram's interface, in call
argument order.
The numbers name patch wires: `PrepareXNonFT 2` creates the temporary ancilla on wire 2. `MZZ 0 2` measures the joint Z parity of wires
0 and 2.
The three `CONDITIONAL` statements use the
decoded XX, ZZ, and ancilla-Z readouts to update the Pauli frame; they do not
require extra physical correction gates but are just virtual Pauli frame corrections.
They complete automatically at the latest required dependency time, with zero
duration; do not annotate corrections directly.

These program-level corrections are intentional: PROGRAM has no ACTION block,
and keeping the surgery calls separate preserves their timing and decoding
boundaries.

These annotations author the physical schedule, not a post-export timing pass.
`@START` sets the local source cursor and the duration of that call only.
`@DELAY(seconds)` advances that cursor for following source statements.
An omitted duration is zero; definitions do not provide timing defaults.
Each subprogram has an independent clock relative to its invocation origin.
The native compiler sorts by completion time with source-order ties, remapping
logical references and physical measurement order together. See
[timed simulation](timed-simulation.md#scheduling-a-program) for the full rules.

This explains two features of the benchmark: there are **intermediate readouts**
during surgery as well as **final readouts** of the data patches, and each
logical layer now occupies three timed blocks. With initial data preparation
and final measurement, 50 layers therefore produce **152 blocks**.

## Six decoder configurations to run the same circuit

| Configuration | Details |
| --- | --- |
| MWPF c=10 | runtime JIT compilation; a hypergraph decoder with `cluster_node_limit=10` |
| MWPM | runtime JIT compilation; matching on graphlike errors |
| Static + persistent MWPM | Compile the static program ahead of time; reuse loaded graphs and solver instances |
| Static + persistent MWPF c=10 | The same static execution and persistence, with MWPF and `cluster_node_limit=10` |
| Block MWPM | The static program on the `block` coordinator: windows, dependencies, and frame transforms are compiled as the program arrives, and windows decode asynchronously on the decoder pools |
| Block MWPF c=10 | The same block coordinator with MWPF and `cluster_node_limit=10` |

MWPF can represent errors involving more than two checks; MWPM filters out
unsupported hyperedges. The MWPF search limit controls work, not elapsed time.
Decoder choice can therefore affect accuracy as well as speed.

All six share immutable graph preparation where possible. Persistence goes
further by reusing mutable solver instances. Static execution also removes JIT
compilation from the online path, making it attractive for known, repetitive
programs. The compiled coordinator additionally removes dynamic window discovery
and per-gadget async tasks: its window plans are fixed before inputs arrive.

## Measuring latency

How long does a logical readout wait for its decoder? We run each configuration
on brickwalls of growing width W = 1, 2, 4, ..., with physical measurements
delivered at their scheduled times (70 ms per block of d=7 rounds, `p=0.001`).
A readout's latency is the time from its last scheduled input to the moment its
window commits, so it counts queueing, compilation, and graph preparation as
well as the solver. Each curve stops once its mean latency exceeds a threshold
(10 s for this figure) or W reaches 1024.

![Native PROGRAM timing latency through overload or the W=1024 width limit](../examples/decoder-performance/performance.png)

Two lessons stand out. First, the solver is not the whole story: the same MWPM
solver overloads at W=512 with JIT compilation, but stays near 17 ms at W=1024
on the block coordinator, which moves compilation and window bookkeeping off
the critical path. Second, once that overhead is gone, the solver decides: MWPF's
more expensive search saturates the decoder pools from W=256 even there.

## Logical error rate

Speed is only useful if the answers are right. `deq simulate ler` runs the same
program without wall-clock delays until each width collects 20 logical errors.

![Whole-program logical error rate versus width for MWPM and MWPF, both measured through the 80% stopping threshold](../examples/decoder-performance/logical-error-rate.png)

The plotted rate is the probability that *any* assertion in the whole program
fails, so it grows with width simply because there are more patches and gates.
Compare decoders at the same width instead: MWPF, which also corrects the
hyperedge errors that MWPM drops, has the lower rate at every width.

## Explore further

- [Evaluation guide](../examples/decoder-performance/README.md) explains setup,
  rerunning the sweep, and generating the full brickwall and surgery programs.
