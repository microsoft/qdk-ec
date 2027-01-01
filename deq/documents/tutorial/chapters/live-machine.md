# A Program That Decides as It Runs

Every other chapter starts from a program that is complete: deq samples or decodes
it from the first gadget to the last. An operating system for a quantum computer
has no such program. It decides what to do next from outcomes that it has just
received, for example to try again when a magic state fails its checks, or to
apply an S gate because a decoded parity is odd. While it thinks, and while the
decoder works, the qubits have to go on.

The Rust module `deq_runtime::live` simulates the quantum computer for such a
program. A *live machine* accepts one gadget at a time, runs at the pace of a
clock, and returns the outcomes of a gadget when its last cycle is over, never
earlier. The program does not have to know that it talks to a simulator.

> **Unstable:** the module needs the feature `live`, and its interface may still
> change in any release.

This chapter tests a toy operating system for one logical qubit. The complete
program is
[`toy_operating_system.rs`](../../../deq_runtime/examples/toy_operating_system.rs), and there is
a [version in Python](#in-python).

## The gadgets

The logical qubit is a patch of the $[[7,1,3]]$ Steane code, in which H and S act
on every qubit separately. A second patch holds magic states. This gadget stands
for a factory: it prepares a T state and measures all stabilizers twice, and the
state is thrown away unless every check passes.

[A T state with checks](../examples/live-machine/toy.deq#L69-L85)
<!-- deq-highlight-begin: ../examples/live-machine/toy.deq#L69-L85 -->
```deq
# Stands for a real factory: a T state that is thrown away unless all of its checks pass.
@CLIFFORD_PROXY
GADGET Cultivate {
    RX ${block(0)}
    MPP ${stabilizers(0)}
    CX rec[-6] 3
    CX rec[-5] 3 rec[-5] 5
    CX rec[-4] 3 rec[-4] 4
    TPP Z0*Z1*Z2
    ${round(0)}
    ${round(0)}
    OUTPUT Steane ${block(0)}
} ACTION {
    RX 0
    T 0
    OUTPUT Steane 0
}
```
<!-- deq-highlight-end: ../examples/live-machine/toy.deq#L69-L85 -->

`@CLIFFORD_PROXY` keeps the checks of a gadget with a T gate, as the chapter on
[non-Clifford gates](non-clifford-gates.md#can-deq-keep-checks-that-need-the-exact-angle)
explains. The next gadget consumes the state. It measures the joint parity of the
two patches three times, and then the second patch in the X basis. Its `ACTION`
says what it does to the logical qubits, and deq verifies that.

[Teleport a T gate](../examples/live-machine/toy.deq#L87-L106)
<!-- deq-highlight-begin: ../examples/live-machine/toy.deq#L87-L106 -->
```deq
# Teleports a T gate from the second patch to the first one, which then still needs an S if the first readout is 1.
GADGET Merge {
    INPUT Steane ${block(0)}
    INPUT Steane ${block(7)}
%for _ in range(3):
    MPP(${p}) ${product("Z", 0)}*${product("Z", 7)}
    ${round(0, 7)}
%endfor
    MX(${p}) ${block(7)}
    READOUT rec[-46]
    READOUT rec[-7] rec[-6] rec[-5]
    OUTPUT Steane ${block(0)}
} ACTION {
    INPUT Steane 0
    INPUT Steane 1
    MZZ 0 1
    MX 1
    CZ rec[-1] 0
    OUTPUT Steane 0
}
```
<!-- deq-highlight-end: ../examples/live-machine/toy.deq#L87-L106 -->

If the parity is 0, the logical qubit now has a T gate. If it is 1, it has the
inverse, and still needs an S gate. The program has to ask the decoder before it
knows.

## The machine

A machine needs the compiled gadgets, a clock, and a few facts that a `.deq` file
does not have. By default, a gadget takes one cycle, in which all of its outcomes
arrive. Longer ones are described by the number of outcomes at the end of each
cycle, and by the qubits on which their output patches are:

```rust
let mut library = GadgetLibrary::new(&jit, seed)?;
library.describe("Cultivate", &[12, 6], &[0])?;
// The first patch stays, and the second one is measured.
library.describe("Merge", &[13, 13, 20], &[0])?;
library.idle_with("Idle")?;

let clock = Clock::stopped(Duration::from_micros(200));
let machine = Machine::start(Arc::new(library), clock, &MachineOptions::new(2))?;
// ... prepare the decoder and everything else, and then:
machine.clock().start(Instant::now());
```

The clock stands still until `start`, and from then on it never waits for the program. If the program asks for a gadget too late,
the patch has been waiting, and a real patch would collect errors meanwhile.
`idle_with` names the gadget with which the machine fills this time. Its outcomes
come with those of the gadget that takes the patch, so that a decoder
misses nothing. Without it, waiting would be free of errors, which flatters the
program under test. The machine inserts these gadgets when somebody asks for the patch
again. After a long time it has to catch up, so its outcomes are late. A program that
keeps a patch should therefore ask for idling itself.

## The operating system

`machine.apply` gives a gadget its place in the program at once, and returns a
future for its outcomes. `LiveDecoder` passes outcomes to the
[window coordinator](window-decoding.md) through the JIT controller. Together, they
start a gadget and submit its outcomes when they are there, without waiting for the
answer of the decoder:

```rust
let run = |gadget: &str, qubits: &[Qubit]| {
    let (outcomes, decoder) = (machine.apply(gadget, qubits), decoder.clone());
    async move { Result::Ok(decoder.submit(outcomes?.await?)) }
};
```

Nothing depends on the result of a Clifford gate, so the program spawns it and goes
on. For a T gate, a factory runs on the second patch until its checks pass.
Meanwhile, and again while the decoder works on the parity, the logical qubit needs
error correction:

```rust
let factory = spawn(async move {
    loop {
        let outcomes = machine.apply("Cultivate", &[M])?.await?;
        if passes(&checks, machine.library(), &outcomes)? {
            decoder.submit(outcomes);
            return Result::Ok(());
        }
    }
});
while !factory.is_finished() {
    run("Idle", &[Q]).await?;
}
factory.await??;
let parity = run("Merge", &[Q, M]).await?;
while !parity.is_finished() {
    run("Idle", &[Q]).await?;
}
if is_odd(&parity.await??) {
    drop(spawn(run("S", &[Q])));
}
```

Three details matter in practice:

- The factory does not ask the decoder. `CheckPlans` computes from the outcomes alone
  which checks have fired, so the factory can go on at once.
- A failed attempt is never submitted. The next attempt replaces the patch, and the
  decoder never hears of it.
- Gadgets can be submitted in any order. `LiveDecoder` registers each of them after
  those whose patches it has taken.

## Who knows the right answer?

The sampler does not simulate the logical qubit. It draws logical readouts at random
unless somebody states them, just as `ASSERT_EQ` does for a
[written program](timed-simulation.md#sampling-programs-too-large-for-circuit-simulation).
For one logical qubit this is easy: a *tester* follows its two amplitudes. The
machine tells it every gadget in the order of the program, and it returns the true
values of the readouts:

```rust
let tester: Tester = Box::new(move |placed: &Placed| {
    match library.name(placed.gadget) {
        "H" => qubit.hadamard(),
        "S" => qubit.turn(FRAC_PI_2),
        "Merge" => {
            let (is_inverse, other) = (rng.random(), rng.random());
            qubit.turn(if is_inverse { -FRAC_PI_4 } else { FRAC_PI_4 });
            return vec![Some(is_inverse), Some(other)];
        }
        "MeasureZ" => return vec![Some(rng.random::<f64>() < qubit.probability())],
        _ => {}
    }
    vec![]
});
let machine = Machine::start_tested(library, clock, &options, tester)?;
```

The tester follows the gates that the operating system has really applied. If the
decoder gets a parity wrong, the S gate is missing, and the final readout becomes
random. The operating system never sees the tester, so it cannot use what a real one
would not know.

## Run it

The program is $H\,T^4 H$, which is an X gate, so the right result is always 1.

```sh
cd deq/documents/tutorial/examples/live-machine
deq transpile toy.deq --mako p=0.001 --out toy.deq.jit
cargo run --release --features live,mwpf --example toy_operating_system -- toy.deq.jit 2000
```

| Error rate $p$ | Wrong results in 2,000 runs |
| ---: | ---: |
| 0 | 0 |
| 0.001 | 7 |
| 0.003 | 48 |

These runs are in real time, so the number of idle cycles depends on the speed of the
decoder and of the computer, and your numbers will differ a little.

## Compare decoders on the same run

No two runs are alike, because the program reacts to the time at which answers come. To
compare decoders, give each of them the same work: a `Recording` keeps the gadgets that
were submitted, with their times and outcomes, and exports them as a
[timed program](timed-simulation.md) with a sample. The example does this for its last
run if it gets a name for the files:

```sh
cargo run --release --features live,mwpf --example toy_operating_system -- toy.deq.jit 1 run
deq simulate timing run.deq.jit run.b8 --decoder mwpf --decoder-config '{"cluster_node_limit": 10}'
deq simulate timing run.deq.jit run.b8 --decoder mwpm
```

Each command reports how late the readouts were. The program is fixed now: a slower
decoder is late more often, but no longer causes more idle cycles.

## In Python

`deq_runtime.LiveMachine` and `LiveDecoder` offer the same to a Python program, and
[`toy_operating_system.py`](../examples/live-machine/toy_operating_system.py) is the same
operating system with `asyncio`:

```python
machine = LiveMachine("toy.deq.jit", qubits=2, cycle_seconds=0.002, idle=["Idle"],
                      cycles={"Cultivate": [12, 6], "Merge": [13, 13, 20]}, tester=tester)
outcomes = await machine.apply("Cultivate", [1])
if not outcomes.fired_checks():
    readouts = await decoder.submit(outcomes)
```

Python is slower to react, so this version has cycles of 2 ms.

## Faster machines

A program that `await`s its outcomes needs some microseconds to wake up. With cycles of
a few microseconds or less, the program has to run on the same thread as the simulator.
`deq_runtime::live::Partition` is made for that: its thread calls `apply`, `turn` and
`receive` in a loop.

Several partitions run on a thread each and hand qubits over to each other. In the example
[`live_partitions.rs`](../../../deq_runtime/examples/live_partitions.rs), the factory has
a partition of its own, and hands the second patch over whenever a magic state has passed
its checks. The documentation of the module describes how such a program stays
deterministic, whichever thread is faster.
