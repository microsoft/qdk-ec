"""Code-relative Pauli action of the decode-visible physical circuit.

This is circuit inspection, not ACTION verification or decoder construction.
Degrees of freedom not fixed by the input code have unspecified initial states.
In particular, scratch qubits are not assumed to start in |0>; any required
initialization must be explicit. Signed relations retain their
physical-measurement parity.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import chain
import warnings

from binar import EchelonForm
from paulimer import PauliGroup, SparsePauli
from deqagram import (
    CodeDefinition,
    ComposeDefinition,
    ComposeStatement,
    ConditionalCorrection,
    ConditionalStatement,
    GadgetApplication,
    GadgetDefinition,
    GadgetStatement,
    InputPort,
    Instruction,
    OutputPort,
    QubitTarget,
    RepeatBlock,
    VirtualLogicalStatement,
)

from deq.transpiler.circuits.lowering import (
    DecomposedBody,
    build_decomposed_body,
    flatten_body,
)
from deq.transpiler.code_validation import (
    MissingDefinitionError,
    port_code,
    validate_code,
    validate_gadget_ports,
)
from deq.transpiler.compose_builder import (
    _collect_qubit_indices_from_stmts,
    _flatten_compose_apps_with_bindings,
    _remap_instruction,
    expand_compose_circuit,
    validated_compose_body,
)
from deq.transpiler.circuits.faults import build_port_paulis
from deq.transpiler.jit_noise_builder import (
    _resolve_logical_target_to_columns,
)
from deq.transpiler.jit_transpiler import PortColumnLayout
from deq.transpiler.actions.flows import (
    binary_matrix,
    circuit_flows,
    logical_representative,
    project_flows,
    relation_sign,
)
from deq.transpiler.circuits.metadata import (
    ANNOTATION_INSTRUCTIONS,
    NON_CLIFFORD_INSTRUCTIONS,
    NOISE_INSTRUCTIONS_ALL,
)
from deq.transpiler.circuits.gates import PrimitiveInstruction, gate_data


@dataclass(frozen=True)
class LogicalPauliFlow:
    """``input_pauli -> (-1)**parity(measurements) * output_pauli``.

    Qubit indices are concatenated declared logical indices on each side.
    Measurement indices count the decode-visible circuit's physical records,
    including MPAD, but excluding hidden reset and dephasing outcomes.
    """

    input_pauli: SparsePauli
    output_pauli: SparsePauli
    measurements: tuple[int, ...] = ()


@dataclass(frozen=True)
class LogicalAction:
    """Native logical result with explicit outcome-dependent signs.

    ``mapping``, ``observables``, and ``stabilizers`` give the fixed Pauli
    factors. Their associated flows must also be consulted for branch parities;
    evaluating only the fixed factors is not a choice of a valid sample.
    """

    #: Input-to-output logical relations not implied by the other categories, e.g. X -> Z.
    mapping_flows: tuple[LogicalPauliFlow, ...]
    #: Input logical observables recorded by measurements, e.g. Z -> (-1)^m I.
    observable_flows: tuple[LogicalPauliFlow, ...]
    #: Output logical-state constraints, possibly outcome-dependent, e.g. I -> -Z.
    stabilizer_flows: tuple[LogicalPauliFlow, ...]
    #: Measurement-only parity constraints, e.g. I -> (-1)^(m0 XOR m1) I.
    measurement_checks: tuple[LogicalPauliFlow, ...]
    location_count: int
    applications: tuple[str, ...] = ()

    @property
    def mapping(self) -> dict[SparsePauli, SparsePauli]:
        return {flow.input_pauli: flow.output_pauli for flow in self.mapping_flows}

    @property
    def observables(self) -> PauliGroup:
        """Transfer each output's scalar sign to its measured input observable."""
        for flow in self.observable_flows:
            if flow.output_pauli.weight or flow.output_pauli.phase not in (1, -1):
                raise ValueError("observable flows require output_pauli to be +I or -I")
        return PauliGroup(
            flow.input_pauli * flow.output_pauli for flow in self.observable_flows
        )

    @property
    def stabilizers(self) -> PauliGroup:
        """Return output constraints whose input factor is exactly positive identity."""
        for flow in self.stabilizer_flows:
            if flow.input_pauli.weight or flow.input_pauli.phase != 1:
                raise ValueError("stabilizer flows require input_pauli to be +I")
        return PauliGroup(flow.output_pauli for flow in self.stabilizer_flows)


