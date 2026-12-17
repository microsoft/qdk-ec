# Timed simulation for decoder speed evaluation

A logical-error-rate simulation asks whether the decoder is *correct*. A speed
evaluation also asks whether its answers arrive *in time*: the hardware produces
measurements at a fixed pace, and the program cannot continue past a logical
readout until it is decoded. Answering that needs two things:

1. a **schedule** saying when each gadget runs (`@START` and `@DELAY`);
2. a simulator that **delivers measurements on that schedule** and times the
   readouts (`--strict-timing`).

This chapter takes them in turn.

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
written in the gadgets.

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
