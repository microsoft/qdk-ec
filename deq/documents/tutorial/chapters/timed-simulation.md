# Timed simulation for decoder speed evaluation

A logical-error-rate simulation asks whether the decoder is *correct*. A speed
evaluation also asks whether its answers arrive *in time*: the hardware produces
measurements at a fixed pace, and the program cannot continue past a logical
readout until it is decoded. Answering that needs three things:

1. a **schedule** saying when each gadget runs (`@START` and `@DELAY`);
2. a simulator that **delivers measurements on that schedule** and times the
   readouts (`--strict-timing`);
3. for very long programs, **samples that do not require simulating the whole
   circuit** (`deq sample --simulator jit`).

This chapter takes them in turn, then lists the metadata keys deq tools read.
Measured results are in [decoder performance](decoder-performance.md).

## Scheduling a PROGRAM

`@START` places a call on the program's clock, in seconds; its measurements
become available when it completes:

```deq
@START(at=0.003, duration=0.001)
Read 0
@DELAY(0.002)
Read 1
```

The first call runs from 3 ms to 4 ms. `@DELAY` moves the start cursor, so the
second call starts at 5 ms. A call without a duration takes no time, and a call
without `@START` starts at the current cursor.

Each PROGRAM call has its own clock: times inside a subprogram are relative to
the call's start. `@START` on a REPEAT sets the cursor once, and `@DELAY` inside
the body advances it on every iteration:

```deq
@START(at=0.28)
REPEAT 3 {
    @DELAY(0.07)
    Syndrome 0
}
```

The three calls run at 0.35, 0.42, and 0.49 seconds. The compiler emits gadgets
in order of completion time, and rejects schedules that overlap on a wire or run
a gadget before its inputs. A `CONDITIONAL` correction only updates the Pauli
frame, so the next gadget on its wire may start before the readout that decides
the correction arrives; it must not finish earlier. Timing does not add noise: idle errors must still be
written in the gadgets. The
[CNOT-ladder workload](decoder-performance.md#the-workload-a-ladder-of-logical-cnots)
is a complete timed lattice-surgery program.

## Running a timed simulation

Take the repetition code from the
[Idle example](../examples/language/03_with_idle.deq), and replace its PROGRAM
with one that extracts a syndrome every millisecond:

```deq
PROGRAM Timed {
    @START(at=0, duration=0.001)
    PrepareZ 0
    @START(at=0.001)
    REPEAT 100 {
        @DELAY(0.001)
        Idle 0
    }
    @START(at=0.101, duration=0.001)
    MeasureZ 0
    ASSERT_EQ rec[-1] 0
}
```

Run it with `--strict-timing` and the `static` or `jit-static` simulator:

```sh
deq simulate ler timed.deq --program Timed --simulator static \
    --strict-timing --registration-lead-seconds 0.002 --shots 20
```

The simulator samples each shot first, then delivers every gadget's measurements
at its scheduled completion. If the decoder falls behind, later deliveries are
not postponed, so each shot takes at least the program's length (0.102 s here)
and longer when decoding lags. `--registration-lead-seconds` tells the decoder
about each gadget that long before its measurements arrive, as a controller that
knows its program would, so it can prepare its windows in advance. Add
`--trace timing.pb` to record every readout's latency. Without
`--strict-timing`, the program is decoded as fast as possible.

## Sampling programs too large for circuit simulation

`deq simulate ler` simulates the whole circuit for every shot, with QDK by
default or with Stim (`--sampler stim`), which first simulates it once to find a
noiseless reference. Beyond a few thousand logical gates, that no longer
fits in time or memory. `deq sample --simulator jit` samples directly from the
`.deq.jit` program instead:

```sh
deq transpile timed.deq --out timed.deq.jit --program Timed
deq sample timed.deq.jit --simulator jit --b8 samples.b8 --shots 20 --seed 1
deq simulate timing timed.deq.jit samples.b8 --registration-lead-seconds 0.002
```

The sampler reads the program one gadget at a time and writes its measurements
as soon as they are known, so its memory does not grow with the program's
length. It samples gadgets on every CPU as soon as their inputs are ready
(`--jobs` sets the number of threads); each gadget draws from its own random
stream, so the samples of a seed do not depend on the thread count. For each
gadget, it:

- samples which of the gadget's errors occur. Errors linked by the `co` metadata
  (see [below](#metadata-interpreted-by-deq-tools)) are alternatives of one
  fault, and the rest are independent;
- if it was compiled with a `--loss-model`, samples which qubits are lost,
  follows each loss into later gadgets, and applies a uniformly random element
  of the loss's [Pauli envelope](pauli-envelope-loss-decoding.md);
- picks each logical readout: the value an `ASSERT_EQ` fixes, or a random bit;
- solves for measurement values that flip exactly the sampled checks and
  produce those readouts, choosing every remaining free bit at random.

> **Limitation: the noiseless reference comes from the `ASSERT_EQ` statements,
> not from a simulation.** A wrong assertion produces samples that no circuit
> can produce, and the decoder then reports logical errors that do not exist.
> Check the assertions of a small instance with `deq simulate ler` first.

A [program that decides as it runs](live-machine.md) has no `ASSERT_EQ`. There, the caller of
`deq_runtime.JitSamplerSession` passes the values it knows with each gadget, as
`apply(..., readouts=[...])`, with `None` for a random bit. The `readouts` of the
result are the noiseless values: assumed, determined by the gadget's checks, or
random. To count logical errors, compare
parities that the program determines, as an `ASSERT_EQ` would: a decoder may
answer differently about a single random readout without any harm.

The output is Stim's `b8` format, gzip-compressed if its name ends in `.gz`.
Lost measurements are written as 0, and `--loss-b8` writes which ones were lost
to a second `b8` file, which `deq simulate timing --loss-b8` reads. Both commands
refuse a program that can lose qubits without it, because a lost measurement would
count as an outcome of 0.

> **Limitation: losses are approximate.** Which measurements are lost follows the
> exact distribution. The other outcomes follow the Pauli envelope, which applies each
> of a loss's errors with probability 1/2, whatever the state of the lost qubit.
> Where these outcomes matter, compare with `deq simulate ler`, which simulates the
> circuit.

Random free bits make samples incompressible; `--fixed-gauge` sets them to 0
without changing the detection events or logical outcomes, and shrinks a
10-million-CNOT shot from 40 GB to 1.5 GB. The sampler is also available in
Python as `deq.sampler.JitCompiledSampler` and `deq_runtime.sample_jit`, and as
`deq-runtime-cli sample-jit`. The former spelling `deq sample --fast-dem` is a
deprecated alias of `--simulator jit`.

`deq simulate ler --fast-dem` samples each batch this way, losses included,
instead of with its circuit sampler, which makes timed runs of wide programs
practical. `deq simulate timing` streams the program and samples (a file or a FIFO) into
the decoder on the program's schedule, or as fast as possible with `--untimed`,
and reports how late each shot's readouts were. The
[large-circuit guide](../examples/decoder-performance/README.md#programs-with-millions-of-logical-gates)
runs this for programs of millions of logical gates.

## Metadata interpreted by deq tools

Decoders never read metadata. The simulators and the sampler read these keys
that the transpiler writes:

| Key | On | Written from | Read by |
| --- | --- | --- | --- |
| `timing` | Gadget instances | `@START` / `@DELAY`, [recorded live runs](live-machine.md#compare-decoders-on-the-same-run) | Timed simulators and replays |
| `assertions` | Gadget instances | `ASSERT_EQ` | JIT sampler |
| `co` | Error rows and losses | `PAULI_CHANNEL_1/2` targets and `E` / `ELSE_CORRELATED_ERROR` chains | JIT sampler |
| `co_pauli`, `co_skip` | Losses | Correlated branches that combine losses and Paulis, such as `E(p) L0 X1` | JIT sampler |
| `inverted_rotations` | Error rows | Errors that invert `@CLIFFORD_PROXY` rotations | JIT sampler |
| `proxy_rotations`, `proxy_output` | Gadget types | `@CLIFFORD_PROXY` | JIT sampler |

- `timing` holds each gadget's start and duration in nanoseconds. The transpiler
  writes it only from `@START` and `@DELAY`; it is reserved, see
  [custom metadata](language-basics.md#custom-metadata).
- `assertions` stores each `ASSERT_EQ` on the gadget producing its last readout,
  so a streaming sampler can fix that readout when it reaches the gadget.
- `co` links an error row or loss to the next alternative of the same fault: an
  index into the same list, or `"E<k>"` / `"L<k>"` for an error row or loss when
  the fault has both. Without links, each is sampled independently, which is
  exact for `DEPOLARIZE1/2` but not for general Pauli channels or
  correlated-error chains. `deq annotate` writes the links back as
  `@METADATA_OVERRIDE(co=...)` on `ERROR` and `LOSS` lines, so an annotated source
  keeps its correlations. Tools that reorder rows must rewrite or drop the links;
  dropping them affects only JIT sampling.
- `co_pauli` names the error row that happens together with a loss, and `co_skip`
  lists the rows of the loss's `source_errors` that exist only because of it.
- `inverted_rotations`, `proxy_rotations`, and `proxy_output` let the sampler draw
  [native T-gate outcomes](non-clifford-gates.md#can-deq-keep-checks-that-need-the-exact-angle).
