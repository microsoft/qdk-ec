# Timed simulation for decoder speed evaluation

A logical-error-rate simulation asks whether the decoder is *correct*. A speed
evaluation also asks whether its answers arrive *in time*: the hardware produces
measurements at a fixed pace, and the program cannot continue past a logical
readout until it is decoded. Answering that needs three things:

1. a **schedule** saying when each gadget runs (`@START` and `@DELAY`);
2. a simulator that **delivers measurements on that schedule** and times the
   readouts (`--strict-timing`);
3. for very long programs, **samples that do not require simulating the whole
   circuit** (`deq sample --fast-dem`).

This chapter takes them in turn, then shows how `@METADATA` carries such
information through compilation. Measured results are in
[decoder performance](decoder-performance.md).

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

## Sampling programs too large for Stim

`deq simulate ler` samples with Stim, which first simulates the whole circuit to
find a noiseless reference. Beyond a few thousand logical gates, that no longer
fits in time or memory. `deq sample --fast-dem` samples directly from the
`.deq.jit` program instead:

```sh
deq transpile timed.deq --out timed.deq.jit --program Timed
deq sample timed.deq.jit --fast-dem --b8 samples.b8 --shots 20 --seed 1
deq simulate timing timed.deq.jit samples.b8 --registration-lead-seconds 0.002
```

The sampler reads the program one gadget at a time and writes its measurements
as soon as they are known, so its memory does not grow with the program's
length. It samples gadgets on every CPU as soon as their inputs are ready
(`--jobs` sets the number of threads); each gadget draws from its own random
stream, so the samples of a seed do not depend on the thread count. For each
gadget, it:

[TODO]: double check probability in correlated entries. My worry is when converting the error probabilities to independent errors, they are no longer the same value claimed in the stim file. Does the sampler accurately represent it?

- samples which of the gadget's errors occur. Errors linked by the `co` metadata
  (see [below](#metadata-interpreted-by-deq-tools)) are alternatives of one
  fault, and the rest are independent;
- picks each logical readout: the value an `ASSERT_EQ` fixes, or a random bit;
- solves for measurement values that flip exactly the sampled checks and
  produce those readouts, choosing every remaining free bit at random.

> **Limitation: the noiseless reference comes from the `ASSERT_EQ` statements,
> not from a simulation.** A wrong assertion produces samples that no circuit
> can produce, and the decoder then reports logical errors that do not exist.
> Check the assertions of a small instance with `deq simulate ler` first.
> Loss models are ignored.

The output is Stim's `b8` format, gzip-compressed if its name ends in `.gz`.
Random free bits make samples incompressible; `--fixed-gauge` sets them to 0
without changing the detection events or logical outcomes, and shrinks a
10-million-CNOT shot from 40 GB to 1.5 GB. The sampler is also available as
`deq_runtime.sample_jit` in Python and `deq-runtime-cli sample-jit`.

`deq simulate ler --fast-dem` samples each batch this way instead of with Stim,
which makes timed runs of wide programs practical. `deq simulate timing`
streams the program and samples (a file or a FIFO) into
the decoder on the program's schedule, or as fast as possible with `--untimed`,
and reports how late each shot's readouts were. The
[large-circuit guide](../examples/decoder-performance/README.md#programs-with-millions-of-logical-gates)
runs this for programs of millions of logical gates.

## Custom metadata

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
name to avoid the keys below.

The compiler-owned keys `loss_strategy` and `private_gadgets`, and `co`, which
links mutually exclusive error rows, are protected: regular `@METADATA` rejects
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

### Metadata interpreted by deq tools

Decoders never read metadata. The simulators and the sampler read three keys
that the transpiler writes:

| Key | On | Written from | Read by |
| --- | --- | --- | --- |
| `timing` | Gadget instances | `@START` / `@DELAY` | Timed simulators and replays |
| `assertions` | Gadget instances | `ASSERT_EQ` | `--fast-dem` sampler |
| `co` | Error rows | `PAULI_CHANNEL_1/2` targets and `E` / `ELSE_CORRELATED_ERROR` chains | `--fast-dem` sampler |

- `timing` holds each gadget's start and duration in nanoseconds, written only
  from `@START` and `@DELAY` (see above).
- `assertions` stores each `ASSERT_EQ` on the gadget producing its last readout,
  so a streaming sampler can fix that readout when it reaches the gadget.
- `co` links an error row to the next row of the same fault. Without links,
  every row is sampled independently, which is exact for `DEPOLARIZE1/2` but
  not for general Pauli channels or correlated-error chains. `deq annotate`
  writes the links back as `@METADATA_OVERRIDE(co=...)` on `ERROR` lines, so an
  annotated source keeps its correlations. Tools that reorder error rows must
  rewrite or drop the links; dropping them affects only `--fast-dem` sampling.
