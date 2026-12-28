# Decoder performance evaluation

These tools measure how quickly and how accurately deq decodes the CNOT-ladder
workload of the [decoder performance chapter](../../chapters/decoder-performance.md).
They cover a latency sweep over circuit width, a logical-error-rate sweep,
programs of millions of logical gates, and how to tune a host for low latency.

## Setup

Use one [source-installed Python environment](../../../../README.md#install-from-source).
From the repository root:

```bash
export RUSTFLAGS="-C target-cpu=native"
(cd deq/deqagram/bindings/python && python -m maturin develop --release)
(cd deq/deq_runtime && python -m maturin develop --release --features python_wheel,stim,pymatching)
python -m pip install -e './deq[benchmark,grpc]'
python deq/deq/proto/compile.py
```

`target-cpu=native` tunes the build to this machine; rebuild on every host you
measure rather than copying binaries. Do not run builds or other heavy work
during a measurement.

## Latency sweep

The figure combines two runs on the same workload: the window-coordinator
configurations, and the block-coordinator ones placed on the host by a tuning
file. On the 48-CPU, two-node Xeon 6973P-C VM, with the rest of the host
confined to CPU 47 as described in
[`run-block-latency-timeline/run.py`](run-block-latency-timeline/run.py):

```bash
python deq/documents/tutorial/examples/decoder-performance/run.py \
    --threads 24 --memory-gib 48 --max-width 1024 \
    --series mwpf mwpm persistent persistent_mwpf pymatching persistent_pymatching \
    --results target/decoder-performance/window/results.json
python deq/documents/tutorial/examples/decoder-performance/run.py \
    --threads 24 --memory-gib 48 --max-width 1024 \
    --series block block_mwpf block_pymatching \
    --tuning @deq/documents/tutorial/examples/decoder-performance/tuning-xeon-6973p.json \
    --results target/decoder-performance/block/results.json
python deq/documents/tutorial/examples/decoder-performance/plot.py \
    --data target/decoder-performance/window/performance-data.json \
    target/decoder-performance/block/performance-data.json \
    --output deq/documents/tutorial/examples/decoder-performance/performance.png
```

Each decoder configuration (`--series`: `mwpf`, `mwpm`, `pymatching`,
`persistent`, `persistent_mwpf`, `persistent_pymatching`, `block`,
`block_mwpf`, `block_pymatching`) runs `deq simulate ler --strict-timing` on
ladders of width 1, 2, 4, ... with distance 7, `p=0.001`, and 50 layers. The
PyMatching series need a runtime built with the `pymatching` feature
(`deq_runtime.HAS_PYMATCHING`, not on Windows ARM64), so they run only when
selected.
The ladder applies no classical feedforward: its CNOTs' corrections are Paulis,
which a client can apply to the readouts in post-processing, and each layer
calls its merges with even controls before odd ones, so no readout waits for
another along the ladder (`--feedforward` restores the `CONDITIONAL`
corrections). `--fast-dem --fixed-gauge` draws fresh samples for every run from
the program's error model, with every random outcome fixed to 0 so that the
assertions hold without the corrections, on every CPU before the shot's clock
starts; no Stim circuit is built. Each gadget is announced two blocks before its
measurements arrive. A readout's latency runs from its last scheduled input to
the moment its window commits. Each run starts with one extra shot that is not
measured: a program's final windows occur once per shot, so the first shot
builds their decoders while its final readouts wait. A configuration stops after its first width with
a mean latency above one second, or at W=1024. Every task runs in its own process under
memory and time limits; `--resume` continues an interrupted sweep.

`--tuning` places only the block-coordinator runs; the window coordinator uses
`--threads` decoder workers. The tuning file for this VM follows the
[timeline's placement](run-block-latency-timeline/run.py): six block workers,
the owner, and the planner on CPUs 0-7; the CLI, the simulator, and the other
runtime threads on 8-23, which idle-priority busy loops keep from halting
(`keep_awake`); a decoder pool on the other node's CPUs 24-46; and jemalloc
preloaded. Copy and adjust it for another host (see
[tuning the host](#tuning-the-host)).

`plot.py` combines data files measured on the same workload. The JSON outputs
stay with the run; only the figures are checked in. On a larger machine, scale
`--threads` and `--memory-gib` and write to a fresh `--results` directory. To
see how long individual solver calls take in a run's trace:

```bash
python deq/documents/tutorial/examples/decoder-performance/readout_latency.py \
    path/to/timing.pb --output target/solver-distribution.json
```

## Logical error rate

```bash
python deq/documents/tutorial/examples/decoder-performance/evaluate_ler.py \
    --cpus 24 --memory-gib 64 --results target/deq-ler/ler-results.json
```

MWPM and MWPF each run `deq simulate ler` three times: with the window
coordinator on Stim samples (`--sampler stim`) and on fast-DEM samples (`--fast-dem`), and with
the block coordinator on fast-DEM samples. Each point collects 50 logical
errors; widths double until the whole-program error rate exceeds 80% or W
reaches 32. Matching curves check that the fast-DEM sampler, which takes its
noiseless reference from the assertions, reproduces Stim's error rates, and
that the block coordinator decodes as accurately as the window coordinator.
Window decoders are persistent: reusing each window's prepared solver makes MWPF about
seven times faster than rebuilding it. Small widths need many shots, so `--cpus`
runs several batches in parallel, each decoding with three threads. Add
`--plot-only` to redraw the figure from saved results.

## Programs with millions of logical gates

Compiling a long PROGRAM in Python, exporting it to Stim, or sampling it with
Stim does not scale to millions of CNOTs. Three streaming steps do:

```bash
python deq/documents/tutorial/examples/decoder-performance/generate_large_jit.py \
    --directory target/gigaquop/10m --width 2048 --layers 4886
deq sample target/gigaquop/10m/circuit.deq.jit.gz --simulator jit \
    --b8 target/gigaquop/10m/samples.b8 --seed 2026
deq simulate timing target/gigaquop/10m/circuit.deq.jit.gz target/gigaquop/10m/samples.b8 \
    --untimed --decoder-config '{"parallel": 22}' \
    --coordinator-config '{"buffer_radius": 1, "lookahead_radius": 0, "persistent_decoder": true, "assert_parity_factor": true}'
```

`generate_large_jit.py` compiles a short template and repeats its one-layer
period, so generation never compiles the whole program. `deq sample --simulator jit`
samples from the program's error model and its `ASSERT_EQ` values, which must
therefore be correct, on every CPU unless `--jobs` limits it (see
[timed simulation](../../chapters/timed-simulation.md#sampling-programs-too-large-for-circuit-simulation)).
Each step uses memory independent of the program's length. Drop `--untimed` and
add `--registration-lead-seconds 0.14` to deliver measurements on schedule.

### Real-time decoding with the block coordinator

The JIT controller cannot keep up with such programs in real time; the `block`
coordinator can. Here the static controller streams a compact static library
(`--static`) from disk, and the sampler feeds shots through a FIFO without
storing them. One sampling thread on a CPU of its own keeps ahead of real time
without competing with the decoders:

```bash
python deq/documents/tutorial/examples/decoder-performance/generate_large_jit.py \
    --directory target/gigaquop/w128-3aux-10m --width 128 --layers 78741 \
    --block-seconds 0.007 --use-3aux --noise measurement --probability 1e-5 --static
mkfifo samples.fifo
taskset -c 23 deq-runtime-cli sample-jit target/gigaquop/w128-3aux-10m/circuit.deq.jit.gz \
    samples.fifo --shots 10 --seed 1 --threads 1 &
deq-runtime-cli server --addr '[::1]:0' --decoder mwpm \
    --decoder-config '{"pools":[{"cpus":"8-19","max_initializations":2,"idle_spin_us":1000000}]}' \
    --coordinator block --coordinator-config '{}' \
    --controller static \
    --controller-config '{"filepath":"target/gigaquop/w128-3aux-10m/circuit.deq.bin.gz","stream_program":true}' \
    --simulator static \
    --simulator-config '{"samples_filepath":"samples.fifo","shots":10,"strict_timing":true,"registration_lead_seconds":0.014,"cpus":"20-22","output":"summary.json"}'
```

This is 10 million CNOTs on 128 logical qubits with pairwise-measurement
extraction (`--use-3aux`), measurement flips as the only noise, and 1 ms per
round: 18 minutes of program time per shot.

The block coordinator treats every gadget as a block. A window decodes the
checks that its centre gadget's errors touch and commits only those errors, so
it can be planned as soon as the blocks it reads have arrived, in whatever order
that happens. A patch waiting for its next gadget holds back only its own
windows. Memory is bounded by the gadgets still live, one of `slots` (default
65,536) each, not by the program's length. The coordinator accepts compiled
static programs whose errors only reach forward, and rejects anything else
explicitly.

The simulator executes each gadget `registration_lead_seconds` before its
measurements arrive. Two blocks is enough for every window to be planned before
its last measurement; one block is not. It times every readout from the latest
input it depended on (`from_latest_input`), the delay the decoder adds. Give the
simulator at least three CPUs of its own: its delivery and readout threads spin.

On an Intel Core Ultra 9 285K, a depth-1000 ladder with 7 ms blocks returns
readouts about 440 µs after their latest input at W=128, and 110 µs at W=20.
Each XX readout also waits for the frame of the next CNOT along the ladder, so
latency grows with width (see the chapter).

That wait is the CNOT's classical feedforward. The CNOT corrects its control
with a Z conditioned on its XX readout, and the control's next X-type
measurement is the previous CNOT's XX merge in the same layer. Each XX readout
of a layer therefore reads the next one, and one slow readout stalls every CNOT
before it along the ladder. `generate_large_jit.py --no-feedforward` (or
`feedforward=False` in `lattice_surgery.compile_case`) drops these corrections,
so no readout depends on another. Nothing is lost: every correction is a Pauli
and the circuit is Clifford, so a client can track the corrections as a Pauli
frame and apply it to the readouts in post-processing. That works only for
Pauli corrections; a non-Pauli one, such as the S correction of a
teleported T gate, changes later operations and must be fed forward in the
middle of the circuit. Without feedforward, the ladder also emits each
layer's ZZ merges, then its XX merges, with even controls before odd ones.
A block-coordinator window waits for the windows of earlier gadgets whose
errors touch the checks it reads, and neighbouring ZZ merges both reach the
XX merge between them, so in the CNOTs' order each ZZ window would wait for
the next one along the ladder: a chain of W windows in every layer. In
even-then-odd order each waits for at most its two neighbours.

Sample such a program with `sample-jit --fixed-gauge`: the sampler takes the
`ASSERT_EQ` values as the noiseless final readouts, and a
fixed gauge sets every other logical outcome to 0, so the Pauli frame the
corrections would have applied is trivial and those values are the physical
ones. With random outcomes, a device would read the final values flipped by
that frame. The `run-block-latency-timeline` and `run-block-100us` evaluations
use this circuit.

On the earlier brickwall workload,
ten 10-million-CNOT shots averaged 363 µs with no logical error and a 1.9 GB
peak memory, and one 100-million-CNOT shot (1.1 billion gadgets, 9.2 hours)
averaged 318 µs with 1.6 GiB. A program's final readouts use decoder templates seen nowhere else, so
their decoders are built cold; raising `max_initializations` to the pool size
shortens that wait.

### Storing compressed shots

To decode a shot repeatedly or elsewhere, store it with free bits fixed to 0,
which keeps the detection events and logical outcomes and compresses well (a
10-million-CNOT brickwall shot shrank from 40 GB to 1.5 GB). Stored shots are sampled on
every CPU, over 30 times faster than real time on 22 threads:

```bash
deq-runtime-cli sample-jit target/gigaquop/w128-3aux-10m/circuit.deq.jit.gz \
    samples.b8.gz --shots 1 --seed 1 --fixed-gauge
```

Then pass `"samples_filepath":"samples.b8.gz"` to the `static` simulator.

## Tuning the host

Readout latency depends on the whole pipeline, not only the solver. A host is
split into a **frontend**, which runs the coordinator, controller, and I/O, and
**decoder pools**, each a set of workers that own their solvers.

### Start from the thread plan

The runtime derives a split from the CPUs it may use and prints it:

```bash
deq-runtime-cli thread-plan
```

- With several NUMA nodes, the frontend takes the largest node, and every other
  node hosts one pool on four fifths of its cores.
- On a hybrid CPU, the frontend takes the performance cores and the efficiency
  cores form the pools.
- On a uniform CPU, the cores are split in half.

Configurations that say `"auto"` (decoder `pools`, block coordinator `cpus`)
use this plan; copy it from the output to adjust it. Block coordinator decoders
without `pools` or `parallel` default to `"pools": "auto"` on Linux; pools are
Linux only, so elsewhere they default to a `parallel` Rayon pool. The plan
reads the job's cpuset, so check what the job may use
(`grep Cpus_allowed_list /proc/self/status`)
and allocate it the frontend and the pools together. Keep each pool within one
NUMA node, and use one worker per physical core.

### Keep latency-critical CPUs awake

A thread that sleeps between measurements pays the OS wakeup and the CPU's
idle-state exit latency on every handoff, which is over 1 ms on some desktop
processors. Idle block-coordinator workers and pool workers therefore poll for
`idle_spin_us` before sleeping; the plan sets one second on dedicated CPUs. On
the Core Ultra host this cut a W=8 replay from 871 µs to about 190 µs. Polling
CPUs should not run other work; use `"idle_spin_us": 0` on shared machines.

### Keep memory near its workers

Workers allocate their solvers on their own node when they are pinned, so do not
force memory onto one node with `numactl --membind`. Long tail pauses can come
from the memory allocator rather than the decoder. On a 120-CPU, four-node host
with glibc 2.34, starting the server with both of the following cut the W=1024
brickwall's p99.99 latency from 4.5 s to 115 ms:

```bash
GLIBC_TUNABLES=glibc.malloc.mxfast=0 numactl --localalloc deq-runtime-cli server ...
```

Check where threads run with `ps -L -p <PID> -o tid,comm,psr`; pool workers are
named `deq-p...`.

Coordinators free memory that other threads allocated, so the allocator
matters. To replace glibc's, install one (`apt install libjemalloc2` or
`libmimalloc2.0`) and start the server with it preloaded, for example
`LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libmimalloc.so.2`. On a 48-CPU, two-node
Xeon 6973P-C host, the block coordinator fell behind a W=128 brickwall with
0.7 ms blocks using glibc or mimalloc, but kept up with jemalloc
(`libjemalloc.so.2`, with `MALLOC_CONF=dirty_decay_ms:-1,muzzy_decay_ms:-1`
so that it keeps freed memory rather than return it to the system). In a
100-million-CNOT shot, readouts then came 150 to 157 µs after their latest
input on average, and within 250 µs at p99. Six
block workers (`worker_threads`) on the frontend's node beat sixteen, which
contend for the shared task queues; a pool on the same node used its other CPUs.

### Measure the load you will deploy

A fast solver does not guarantee a fast system. On that 120-CPU host, the
window coordinator with a static program kept W=1024 brickwall readouts at 7 ms with
70 ms blocks, but with 7 ms blocks it fell tens of seconds behind, although its solver
calls still took under 100 µs: the frontend, not the decoders, ran out of time.
The block coordinator sustained the 7 ms blocks at 1.8 ms mean latency. Always
measure at the deployment's real measurement rate, and leave headroom.

For diagnosis, `DEQ_TRACE_MODE=latency` with `--trace` records every readout
losslessly, and `DEQ_TRACE_DIAGNOSTICS=1` adds per-phase records. Keep
diagnostic runs short and compare them with an uninstrumented run.

## Files

| File | Purpose |
| --- | --- |
| `run.py` | Latency sweep: isolated tasks, provenance, and resume |
| `tuning-xeon-6973p.json` | The block-coordinator runs' placement on the 48-CPU Xeon 6973P-C VM (`run.py --tuning`) |
| `study_utils.py` | Sample quotas, atomic JSON writes, and process guards |
| `lattice_surgery_latency.py` | Runs one configuration through the CLI and validates its readouts |
| `readout_latency.py` | Readout latencies and solver-call distributions from traces |
| `summarize.py`, `plot.py` | Compact data and figures |
| `evaluate_ler.py` | Logical-error-rate sweep and figure |
| `generate_large_jit.py` | Long ladder programs, as JIT or compact static libraries |
| `generate_circuits.py`, `draw_circuits.py` | Workload circuits and the chapter's diagrams |
| `run-block-latency-timeline/run.py`, `plot.py` | Latency and server memory over time in real-time GigaQuop shots (W=32 and 128, PyMatching, block coordinator) |
| `run-block-100us/run.py`, `plot.py` | The block-coordinator sweep with 100 µs rounds and 10,000-layer shots, showing where each configuration stops keeping up |
| `run-random-block-latency-timeline/run.py` | The timeline on a seeded random circuit of MZZ/MXX merges, resets, and idles (W=256, p=1e-5, 1,000,007 one-block layers), to measure the server's memory |

The circuits themselves come from the shared
[lattice-surgery helper](../jit-basics/lattice_surgery.py). Every generated gadget
and composition declares an ACTION, including signed preparations and the
branch-preserving joint measurements. Unless built without feedforward, the timed
CNOT program keeps its explicit corrections between gadgets; ACTION validation
runs offline before benchmarking.

Regenerate compiled templates and samples after updating the generator. Physical
gates and timing are unchanged by these contracts, but frame equations and
projected error models can change; saved measurements should not be mixed with
a different compiled library. Recorded performance figures are not remeasurements
of each source revision.

Run the tests with:

```bash
(cd deq && python -m pytest documents/tutorial/examples/decoder-performance -q)
```
