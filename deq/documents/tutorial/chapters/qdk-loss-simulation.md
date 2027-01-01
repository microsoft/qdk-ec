# Loss-aware simulation with the QDK backend

Neutral-atom and trapped-ion platforms suffer **qubit loss**: a physical
qubit may leave the trap, leak out of the computational subspace, or
otherwise become unavailable to the rest of the circuit.  Loss is **not**
a Pauli error.  A lost qubit can't be acted on by ordinary gates and
can't yield a clean measurement, but exactly *how* the surrounding
circuit degrades depends on the platform — there is no single
standard loss model:

- **Neutral atoms (CZ-native).**  A `CZ` involving a lost atom has no
  effect on its partner; the gate effectively becomes the identity.
- **Trapped ions (MS/XX-native).**  Trapped-ion processors can implement
  [Mølmer–Sørensen $XX$ interactions](https://doi.org/10.1103/PhysRevLett.82.1971)
  and compile logical gates such as `CNOT` and controlled phase from an $XX$
  interaction plus local rotations ($S^{\dagger}$).
- Other platforms (Rydberg blockade variants, leakage to higher
  levels, atom-array transport, …) come with their own variants.

deq packages these gate-by-gate rules as platform loss models, selected with
``--loss-model``:

| Model | Scope | Explicit gate policies |
| --- | --- | --- |
| ``neutral-atom`` | native CZ and its compiled controlled-Pauli aliases | ``CX/CY/CZ → SKIP``; ``SWAP → APPLY_ANYWAY`` |
| ``trapped-ion`` | one explicit compiled-CZ residual-phase approximation | ``CZ → RESIDUAL_S_DAGGER``; ``SWAP → APPLY_ANYWAY`` |
| ``none`` | opt out of loss entirely | none — loss is not modelled |

``none`` is not a physical model. It compiles the circuit as if loss could not
happen: no gadget gets loss metadata, explicit ``LOSS`` statements are ignored,
and ``LOSS_ERROR`` is dropped from the exported Stim circuit so the simulator
never samples loss the decoder cannot explain. Use it when a circuit declares
``LOSS_ERROR`` for another backend, or when its gates fall outside every
built-in platform model's supported scope and you want to study the Pauli noise
alone.

The neutral-atom row does not claim that all three controlled gates are native.
Neutral-atom processors natively realize CZ and obtain CNOT/CX using local
target rotations around CZ.
QDK's neutral-atom compiler likewise lowers ``CX`` to ``H-CZ-H`` and ``CY`` to
``S†-H-CZ-H-S``. If an atom is absent and the native CZ is skipped, the local
wrappers cancel on a surviving target or act only on the absent atom. The
effective operation is therefore SKIP for all three source-level aliases. This
equivalence assumes the loss is already active at the source-gate boundary;
pulse-resolved loss between the local wrappers requires a more detailed model.

The trapped-ion row is deliberately narrower. The native MS entangler is an
$XX(\chi)$ interaction, not CX. Logical CX, CY, and CZ use different local
rotations around that interaction, so losing the interaction does not leave the
same residual operation for all three. The built-in preset specifies one CZ
compilation and rejects source-level CX/CY. Circuits using them must first expose
a supported CZ-plus-local-gates decomposition or supply a custom loss model.

The selector also accepts a Python file.  The file must define a zero-argument
``create_loss_model()`` function returning an object that implements
``LossModel``: a ``QdkLossConfig`` in ``config``, a ``native_gates`` set, and
the stateless ``handle_loss_source()`` and ``handle_gate()`` methods. Subclassing
a built-in model is sufficient when only its configuration changes:

```python
from deq.transpiler.loss import GateLossPolicy, QdkLossConfig
from deq.transpiler.loss.model_neutral_atom import NeutralAtomLossModel


class UserLossModel(NeutralAtomLossModel):
  config = QdkLossConfig(
    gate_policies=(
      ("cx", GateLossPolicy.PROPAGATE),
      ("cy", GateLossPolicy.SKIP),
      ("cz", GateLossPolicy.SKIP),
      ("swap", GateLossPolicy.APPLY_ANYWAY),
    )
  )


def create_loss_model():
  return UserLossModel()
```

The same selector syntax works for built-ins and files, for example
``--loss-model neutral-atom`` and ``--loss-model ./user_loss.py``.

The same canonical configuration is stored as nested ``loss_strategy`` metadata
in the compiled ``.deq.jit`` and ``.deq.bin`` artifacts.  By default,
``deq simulate ler`` also passes that configuration to QDK, whether QDK samples
through ``--simulator qdk`` or as the static and jit-static simulators' default
circuit sampler, so decoder metadata and physical sampling stay synchronized;
``deq sample`` does
the same for ``.deq`` input with its default QDK simulator.  To compare different
assumptions deliberately, pass a JSON object with ``--simulation-loss-model``.
This replaces the decoder-derived QDK configuration; it does not merge with it,
and it leaves the compiled decoder metadata unchanged:

```sh
deq simulate ler circuit.deq --program Run --simulator qdk \
  --loss-model trapped-ion \
  --simulation-loss-model '{"cz":"SKIP","swap":"APPLY_ANYWAY"}'
```

Use ``--simulation-loss-model '{}'`` to leave every QDK loss policy at its own
default while retaining the selected decoder loss model.

The stored configuration remains structured rather than becoming a JSON string:

```json
{
  "loss_strategy": {
    "cx": "SKIP",
    "cy": "SKIP",
    "cz": "SKIP",
    "swap": "APPLY_ANYWAY"
  }
}
```

**Scope of the trapped-ion preset.**  This is an effective gate-level model, not
a claim that a physical MS pulse intrinsically applies $S^{\dagger}$ when an ion
is absent.  Experiments describe native $XX$ interactions and compile `CNOT` and
controlled-phase gates from $XX$ plus separate single-qubit rotations; see
[Debnath et al., *Nature* 536, 63-66 (2016)](https://doi.org/10.1038/nature18648)
and the explicit, interaction-sign-dependent decompositions in
[Maslov, *New J. Phys.* 19, 023035 (2017)](https://doi.org/10.1088/1367-2630/aa5e47).
Those references support the composite-gate picture, but neither reports a
universal residual operation caused by ion loss.

The motivation for the preset is the following possible controlled-phase
implementation:

$$
CZ = e^{-i\pi/4}
  e^{+i\pi Z_1/4}
  e^{+i\pi Z_2/4}
  e^{-i\pi Z_1Z_2/4}.
$$

Up to global phase, each local factor $e^{+i\pi Z/4}$ is $S^{\dagger}$.  If a
specific implementation loses the two-body interaction while its local phase
corrections still execute, the survivor does acquire $S^{\dagger}$.  Reversing
the interaction or compilation convention can change the residual rotation.
QDK's
[`RESIDUAL_S_DAGGER` policy](https://github.com/microsoft/qdk/pull/3302)
implements exactly that abstract behavior: skip the requested multi-qubit gate
and apply $S^{\dagger}$ to each surviving operand.

The built-in model consequently applies this policy only to `CZ` and rejects
source-level `CX` and `CY`. A hardware-backed model should instead be derived
from the device's actual gate decomposition, pulse ordering, interaction sign,
and loss detection timing. On the decoding side, deq represents the chosen
$S^{\dagger}$ response by its Pauli envelope $\{I,Z\}$; no native-MS circuit
gate or sampler rewrite is implied.

This chapter focuses on **sampling and transport**: how QDK produces a loss
result, how deq carries it as a `loss_mask`, and how random imputation chooses
the bit used to construct the syndrome. Imputation is not the loss decoder. It
is an orthogonal syndrome policy that applies whether loss information is
ignored, converted into edge reweights, or handed to a loss-aware decoder.

deq now compiles each selected platform model into a Pauli-envelope generator
DAG and supports both ordinary-decoder reweighting and structured loss handoff.
The complete compiler and backend model, including small runnable examples and
the paper's four-CX chain, is covered in
[Pauli-envelope loss decoding](pauli-envelope-loss-decoding.md).

Stim doesn't model loss as a first-class outcome.  The
[QDK](https://github.com/microsoft/qdk) stabilizer simulator does, via
its experimental `qdk.stim` module and a **Stim extension** that adds a
`LOSS_ERROR(p)` instruction.  This chapter walks through that extension
end-to-end through deq's `--simulator python` plug-point.

This chapter walks through:

1. **An example simulation**: a repetition-code memory experiment
   over `3·d` rounds of syndrome extraction, comparing a baseline that
   does nothing about loss against a loss-aware variant that
   replenishes data qubits each cycle.  The loss-aware variant beats
   the baseline by **3+ orders of magnitude** even at modest loss
   rates.
2. **What's in the `.deq`**: how `LOSS_ERROR(p)` shows up in a gadget
   body and what the one-line "replenish" addition does.
3. **How loss flows through deq today**: from the QDK output, through
   the Rust runtime's `PythonSampler` (which forwards the loss
   positions as a `loss_mask` bitvector alongside the placeholder
   outcomes), into the controller, and finally to the coordinator —
   which applies its configurable **loss-random-imputation** policy
   before computing the syndrome the decoder sees.
4. **Where loss info lives today** and pointers to follow-up chapters.

---

## An example simulation: loss kills, replenish saves

The example lives in [loss-simulation/repetition_code.deq](../examples/loss-simulation/repetition_code.deq)
— a Mako-templated repetition-code memory experiment with a single
boolean knob, `replenish`:

- **Baseline (`replenish=False`)**: at the start of each cycle we sprinkle
  `LOSS_ERROR(p_loss)` on every data and ancilla qubit, then run a
  standard Z-stabilizer syndrome extraction.  Lost data qubits **stay
  lost** — every subsequent gate on them is the identity and every
  subsequent measurement returns `Loss` (imputed by the coordinator to
  a fair coin-flip).  After `3·d` rounds, accumulated loss decimates
  the syndrome.
- **Loss-aware (`replenish=True`)**: at cycle end, teleport each
  data qubit `q` onto a fresh buddy `f`.  Textbook teleportation is
  `R f; CX q → f; MX q; CZ rec[-1] f`. The example's identity ACTION
  makes deq supply the conditional Z correction in the Pauli frame, so the
  physical circuit needs no final `CZ` gate. In the Z-basis memory experiment,
  loss becomes a one-cycle random bit-flip the decoder attributes
  to `X_ERROR`, and code distance still achieves sub-threshold
  scaling.

[loss_ler_sweep.py](../examples/loss-simulation/loss_ler_sweep.py)
sweeps both variants for each `(d, p_loss)` point, transpiles via
`deq transpile`, then drives `python -m deq.runtime server`
with `--simulator python` (the QDK adapter) and `--decoder
black-box-relay-bp` (a real decoder).  It captures `Logical errors: K/N`
from each run, accumulates, and plots:

```sh
python documents/tutorial/examples/loss-simulation/loss_ler_sweep.py \
    --distances 3 5 7 \
    --loss-rates 0.01 0.02 0.05 0.1 0.2 0.3 \
    --target-errors 20 \
    --max-shots 1000000 \
    --workers 4
```

By default the per-instruction Pauli noise rate is set to
`p_Pauli = p_loss / 10` so the decoder always sees a non-trivial
hypergraph — without any Pauli noise the hyperedge probabilities
collapse to zero and the decoder can't pick a meaningful correction
when loss does show up.  Use `--p <value>` to decouple them.

![Logical error rate vs per-cycle loss probability](../examples/loss-simulation/loss_ler_sweep.png)

Two observations:

- **Baseline is not fault-tolerant** — there is no threshold.  The
  per-data-qubit loss probability over `3d` cycles grows as
  `3d · p_loss`, so raising the code distance also raises the loss
  exposure and buys no exponential suppression.
- **Loss-aware is fault-tolerant.**  The teleportation step swaps
  every data qubit onto a fresh buddy each cycle, so per-qubit loss
  exposure is bounded by a single cycle's `p_loss` no matter how many
  rounds we run.  Below threshold the replenish LER drops roughly an
  order of magnitude per two units of code distance (at `p_loss =
  0.01`, `d=3 → 5 → 7` LER is `7.5e-3 → 7.0e-4 → 7.1e-5`) — the
  exponential suppression in `(d+1)/2` that a fault-tolerant scheme should
  give.

### Caveats

The identity ACTION verifies the ideal logical teleportation, including its
measurement-dependent Z-frame correction. The plotted experiment, however,
prepares and measures only in the Z basis. It does not by itself test the
phase component of the frame or demonstrate protection against arbitrary
Pauli noise. Add X-basis preparation and readout when testing the phase
behavior, and choose a code and noise model appropriate to the desired
protection.

A controller may instead implement a physical record-controlled Pauli, such as
`CZ rec[-1] q`. If that controlling measurement reports loss, QDK skips the
gate and deq's loss analysis adds the corresponding event-conditioned Pauli
generator to the target.

---

## What's in the `.deq`

The full source is [repetition_code.deq](../examples/loss-simulation/repetition_code.deq)
— a few dozen lines of Mako-templated deq.  The interesting piece is
the `Syndrome` gadget; the `% if replenish:` block is the only
difference between the two variants.

[Syndrome gadget (Mako source)](../examples/loss-simulation/snippet_syndrome.deq)
<!-- deq-highlight-begin: ../examples/loss-simulation/snippet_syndrome.deq -->
```deq
GADGET Syndrome {
    INPUT Rep ${" ".join(str(q) for q in data)}

    # Loss event + per-cycle Pauli noise on data qubits.
    LOSS_ERROR(${p_loss}) ${" ".join(str(q) for q in data)}
    X_ERROR(${p}) ${" ".join(str(q) for q in data)}

    # Standard Z-stabilizer syndrome extraction.
    R ${" ".join(str(q) for q in anc)}
    CX ${" ".join(f"{data[i]} {anc[i]}" for i in range(d - 1))}
    CX ${" ".join(f"{data[i+1]} {anc[i]}" for i in range(d - 1))}

    # Loss on syndrome ancillas + measurement bit-flip noise.
    LOSS_ERROR(${p_loss}) ${" ".join(str(q) for q in anc)}
    X_ERROR(${p}) ${" ".join(str(q) for q in anc)}
    M ${" ".join(str(q) for q in anc)}

% if replenish:
    # ── Teleportation replenish: data[i] ─→ fresh[i] (slot rename) ──
    # One single-qubit teleportation per data qubit per cycle.
    # The X-basis measurement (``MX``) clears any accumulated loss on
    # the original data qubit while ``CX q → f`` transfers its
    # Z-eigenstate to the buddy.  The data state now lives on
    # ``fresh``, so we just declare the OUTPUT port on the
    # ``fresh`` slots — the deq compiler wires those physicals into
    # the next ``Syndrome``'s INPUT with no extra gates. ACTION supplies
    # the conditional Z corrections in the Pauli frame.
% for q, f in zip(data, fresh):
    R ${f}
    CX ${q} ${f}
    MX ${q}
    # CZ rec[-1] ${f}  # omitted, see header comment
% endfor
% endif

    OUTPUT Rep ${" ".join(str(q) for q in (fresh if replenish else data))}
} ACTION {
    INPUT Rep 0
    OUTPUT Rep 0
}
```
<!-- deq-highlight-end: ../examples/loss-simulation/snippet_syndrome.deq -->

`LOSS_ERROR(p_loss)` is just an instruction in the gadget body.
deq's transpiler treats it as a **passthrough noise instruction**:
emitted verbatim into the generated `.stim` (with the usual
local→physical qubit relabel). It produces no measurement by itself. The loss
analysis separately constructs its heralded Pauli envelope for decoding.
Upstream Stim does not recognize `LOSS_ERROR`; `deq simulate ler` simulates the
loss with QDK, the default circuit sampler of its static and jit-static
simulators and the sampler of `--simulator qdk`. The Python `@qdk_sampler` and
the `"qdk"` backend of `deq.runtime.Sampler` simulate it too.

### Correlated loss targets

`CORRELATED_ERROR`, its alias `E`, and `ELSE_CORRELATED_ERROR` also accept
physical loss targets `L0`, `L1`, and so on. For example, this channel has total
loss probability 0.3 and equal 0.1 probabilities for losing only qubit 0,
only qubit 1, or both:

```deq
GADGET CorrelatedLoss {
  R 0 1
  CZ 0 1
  CORRELATED_ERROR(0.1) L0
  ELSE_CORRELATED_ERROR(0.1111111111111111) L1
  ELSE_CORRELATED_ERROR(0.125) L0 L1
  M 0 1
}
```

The ELSE arguments are conditional on all earlier branches not firing. For
total probability $r$, use $r/3$, $r/(3-r)$, and $r/(3-2r)$ to obtain equal
unconditional branch probabilities. A both-qubits-loss branch remains one
source site with joint heralds. The `L` indices are remapped when composing
gadgets, and the syntax is preserved in the exported QDK.stim circuit.

Each ELSE branch must immediately follow `E`, `CORRELATED_ERROR`, or
`ELSE_CORRELATED_ERROR`. Other statements, including gates, `TICK`, and
`READOUT`, end the chain. The compiler raises `ValueError` for orphan or
interrupted ELSE branches instead of silently changing their probabilities.
Use `E` or `CORRELATED_ERROR` to start a new independent chain.

Mixed targets such as `CORRELATED_ERROR(0.1) L0 X1 Y2` retain the Pauli product
as well as the loss event. The loss-envelope reweighting approximation does
not turn that joint distribution into an exact conditional decoder model.
`L0` is a physical loss target, not a logical target such as `LX0`.

### Why `PrepareOne` initializes to physical `|1>`

[PrepareOne gadget (Mako source)](../examples/loss-simulation/snippet_prepareone.deq)
<!-- deq-highlight-begin: ../examples/loss-simulation/snippet_prepareone.deq -->
```deq
GADGET PrepareOne {
    R ${" ".join(str(q) for q in data)}
    # logical X gate to prepare |1> state for testing
    X ${" ".join(str(q) for q in data)}
    X_ERROR(${p}) ${" ".join(str(q) for q in data)}
    OUTPUT Rep ${" ".join(str(q) for q in data)}
} ACTION {
    RZ 0
    X 0
    OUTPUT Rep 0
}
```
<!-- deq-highlight-end: ../examples/loss-simulation/snippet_prepareone.deq -->

Look back at `PrepareOne`: it applies `R` then `X`, so every data
qubit starts in physical `|1>` rather than the more natural `|0>`.
This is deliberate — we don't want the benchmark to secretly favor
loss.  In the replenish step, `R f` prepares the buddy in `|0>` and
`CX q → f` copies `q`'s Z-eigenvalue onto it.  When `q` is lost the
CX is identity, so `f` stays in `|0>`.  With a `|1>` logical state
that's a deterministic bit-flip; with a `|0>` logical state it would
have been a free pass — loss self-healing on every qubit.  Preparing
`|1>` puts every loss event at its worst case and is why the
replenish curve saturates above 50% LER at high `p_loss`.

---

## How the pipeline works

The stim file that `deq transpile` emits — including the
`LOSS_ERROR(p_loss)` passthrough — are handed to the
[QDK](https://github.com/microsoft/qdk) stabilizer simulator through
deq's `--simulator python` plug-point.  Four short hops:

1. **deq's runtime sets `--simulator python`** and `sampler: "@qdk_sampler"`,
   which the runtime resolves to a **compile-time-embedded** copy of
   [qdk_sampler.py](../../../deq_runtime/src/simulator/qdk_sampler.py) via a
   small registry inside
   [python_sampler.rs](../../../deq_runtime/src/simulator/python_sampler.rs). You can
   still point `sampler` at your own `*.py` adapter when you want to. The
   static and jit-static simulators' default
   `"circuit_sampler": {"type": "qdk", ...}` uses the same adapter; its
   `batch_size` and `loss_config` become the adapter's `py_config`, and its
   `simulation_type` becomes `type`. Before compiling, the adapter lowers
   `MPAD` and heralded channels, which QDK 1.32 lacks, onto a scratch qubit
   without changing measurement indices.
2. **`qdk_sampler.py`** calls `qdk.stim.compile(src, None)` once to turn
   the Stim source (with `LOSS_ERROR`) into QIR, then batches
   `qdk.simulation.run_qir(shots=N)` (default `batch_size=256`) to
   amortize the ~0.5 ms-per-call Python overhead.  Each shot is a
   length-N string of `'0'`, `'1'`, or `'-'`; `'-'` marks a measurement
   whose qubit was lost.
3. **The Rust `PythonSampler`** packs each shot into an
   [`ErrorSet`](../../../deq_runtime/src/simulator/python_sampler.rs)
   with a `placeholder=0` bit and a `loss_mask` bit set at every `'-'`
   position.
4. **The coordinator** receives `Outcomes { outcomes, loss_mask }`
   and, by default (`loss_random_imputation=true`), XORs every
   `outcomes` bit whose `loss_mask` bit is set with a uniformly random
   bit, which differs from shot to shot but is reproducible, then computes
   the syndrome the decoder consumes.

That's the whole pipeline — there's nothing QDK-specific about it
beyond the choice of `qdk_sampler.py` as the adapter.  The `@name`
sentinel only recognises names registered in the
[builtin_samplers module in python_sampler.rs](../../../deq_runtime/src/simulator/python_sampler.rs);
any other value of `sampler` is opened as a filesystem path, so a Python
class implementing
```python
class Sampler:
    def __init__(self, circuit_text: str, config: dict) -> None: ...
    def sample(self) -> str | bytes | tuple[bytes, bytes]: ...
```
plugs in the same way; the same `loss_mask` plumbing carries through. Each call
returns one shot of N measurements: a string of N characters `'0'`, `'1'` or `'-'`; or
the measurements as `bytes`, the first one in the least significant bit, if none is
lost; or a pair of such `bytes`, where the second one marks the lost measurements,
which should be 0 in the first one.

Three QDK-specific caveats are worth knowing if you're writing your
own circuits or adapters:

- The `qdk.stim` module is marked **experimental**; its API may shift.
- deq hashes the simulator seed with each refill's index into QDK's unsigned
  32-bit seed range, so successive `run_qir` refills, and runs with adjacent
  seeds, draw distinct shots. With the supported QDK version, equal seeds and
  batching produce the same sampled shots.
- QDK accepts noisy measurements such as `M(p) <q>`, Pauli-product measurements
  (`MPP`), and record-controlled Paulis such as `CX rec[-1] <q>`.
  A loss-valued control skips the Pauli.

---

## Where the loss information lives today

| Layer                                          | Carries loss info? | Form                                      |
| ---------------------------------------------- | ------------------ | ----------------------------------------- |
| QDK `run_qir` output                           | yes                | `Result.Loss` enum value                  |
| `qdk_sampler.py` shot string                   | yes                | `'-'` character                           |
| `ErrorSet.loss_mask` (Rust)                    | yes                | `Option<BitVector>`                       |
| `ShotSample.loss_mask` (proto)                 | yes                | `optional BitVector` proto field          |
| gRPC `Outcomes.loss_mask` (controller→coord)   | yes                | `optional BitVector` proto field          |
| Coordinator imputation policy                  | yes (consumed)     | `loss_random_imputation` (default `true`) |
| Black-box decoder request                      | strategy-dependent | edge `reweights`, structured `LossInfo`, or both |

By default, the coordinator applies **loss-random-imputation**: every bit
of `outcomes` whose `loss_mask` bit is set is XORed with a uniformly
random bit before the syndrome is computed. Pass
`--coordinator-config '{"loss_random_imputation": false}'` to disable
imputation; the decoder then sees a syndrome built from placeholder `0`
bits.

Imputation is independent of `loss_strategy`. The default `reweight` strategy
turns observed losses into shot-scoped edge probabilities. `handoff` sends
structured `LossInfo` to a decoder that advertises loss support, while `ignore`
drops the loss observation after syndrome construction. Runtime probability
updates from `Outcomes.modifiers` remain independent: under `handoff`, a request
may contain both edge reweights and structured loss.

The coordinator's `decoder_reweighting` setting controls transport only:
`auto` uses loaded reweights when advertised and otherwise materializes an
equivalent one-shot graph, `enabled` requires loaded support, and `disabled`
always materializes. Because `enabled` explicitly selects the loaded interface,
it also requires `persistent_decoder: true`. The policy never changes the
configured loss strategy.

These bits depend only on `loss_random_imputation_seed`, the number of the shot,
the gadget and the measurement. Every shot gets independent bits, and decoding a
shot again gives the same ones, for any number of jobs and in any order of arrival.

Different programs get independent bits, too, even with the same seed. For this, a
gadget counts as the same only if its type, with its checks and noise, its gid and
its modifier are the same, and if this also holds for all gadgets that its inputs come
from, directly or through others. A program that runs live does not know what follows,
so two programs share bits until they differ, and also in parts that are not connected
to the difference. Changes that the coordinator does not see with a gadget do not
count: modifiers of error probabilities, assertions and timing.

- `deq simulate ler` numbers its shots over all batches, so no two batches repeat
  each other's bits. `--seed` is the default of `loss_random_imputation_seed`; the
  bits of a shot then do not depend on `--batch-size` or `--jobs`, although its
  other outcomes depend on the batch size, because each batch samples with its own
  seed. Without `--seed`, each run draws one seed for errors and bits, so that
  separate runs are independent.
- `deq simulate timing` numbers the shots of its files. Its `--seed` is 0 by default.
- A client that talks to a coordinator or controller itself can set `Outcomes.shot`,
  as `split_sample` does. Otherwise, the coordinator counts the shots with losses
  since it started, where a reset ends a shot. This is reproducible for one client
  that decodes one shot after another. Clients that run in parallel with the same
  seed should number their shots, or use different seeds.
- Everywhere else, `loss_random_imputation_seed` is 0 by default. Give another one
  to runs that should be independent of each other.

The `block` coordinator does not support losses.
