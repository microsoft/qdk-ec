"""Validate ``CodeDefinition`` algebraic constraints.

Checks that stabilizers and logical operators satisfy the required
commutation relations of a valid stabilizer code:

- All stabilizer and logical operator qubit indices are within ``[0, n)``.
- Non-identity terms within one Pauli product have distinct qubit indices.
- All stabilizers commute pairwise.
- All stabilizers commute with every logical operator.
- Within each logical qubit, the X and Z operators anticommute.
- Logical operators of *different* logical qubits commute.

Also resolves port codes and validates physical gadget port interfaces.
"""


import math
from collections.abc import Mapping

from paulimer import SparsePauli

from deqagram import (
    CodeDefinition,
    GadgetDefinition,
    InputPort,
    OutputPort,
    PauliProduct,
)

_PAULI_CTORS = {"X": SparsePauli.x, "Y": SparsePauli.y, "Z": SparsePauli.z}


class MissingDefinitionError(ValueError):
    """A referenced code or gadget is absent from the source definitions."""


def port_code(
    port: InputPort | OutputPort,
    codes: Mapping[str, CodeDefinition],
    owner: str,
) -> CodeDefinition:
    """Resolve a port's code with the same diagnostic in every consumer."""
    if port.code_name not in codes:
        known = ", ".join(repr(name) for name in sorted(codes)) or "(none)"
        kind = "INPUT" if isinstance(port, InputPort) else "OUTPUT"
        raise MissingDefinitionError(
            f"{kind} port in {owner} references undefined "
            f"CODE {port.code_name!r}. Known CODE names: {known}.\n"
            f"  Hint: define a 'CODE {port.code_name} [[n,k,d]] {{ ... }}' "
            f"block, or change the {kind} port to reference an existing code."
        )
    return codes[port.code_name]


def validate_gadget_ports(
    gadget: GadgetDefinition, codes: Mapping[str, CodeDefinition]
) -> None:
    """Check code references, physical port sizes, and disjoint nonnegative labels."""
    for kind, ports in (("INPUT", gadget.input_ports), ("OUTPUT", gadget.output_ports)):
        occupied: set[int] = set()
        for port in ports:
            code = port_code(port, codes, f"GADGET {gadget.name!r}")
            if len(port.qubit_indices) != code.n:
                raise ValueError(
                    f"{kind} port '{port.code_name}' in GADGET {gadget.name!r} declares "
                    f"{len(port.qubit_indices)} qubit(s), but code "
                    f"'{code.name}' has n={code.n}"
                )
            if any(qubit < 0 for qubit in port.qubit_indices):
                raise ValueError(
                    f"{kind} ports in GADGET {gadget.name!r}: physical qubit labels must be nonnegative"
                )
            if len(set(port.qubit_indices)) != code.n or occupied.intersection(
                port.qubit_indices
            ):
                raise ValueError(
                    f"{kind} ports in GADGET {gadget.name!r} must have disjoint physical labels"
                )
            occupied.update(port.qubit_indices)


def _to_sparse(product: PauliProduct) -> SparsePauli:
    """Multiply a product's terms into a :class:`paulimer.SparsePauli`.

    Repeated indices within a product reduce (e.g. ``X0*Z0`` collapses to
    ``-iY0``).
    """
    return math.prod(
        (_PAULI_CTORS[term.pauli](term.index)
         for term in product.terms if term.pauli != "I"),
        start=SparsePauli.identity(),
    )


def _pauli_products_commute(a: PauliProduct, b: PauliProduct) -> bool:
    """Return ``True`` if two Pauli products commute."""
    return _to_sparse(a).commutes_with(_to_sparse(b))


def _code_location(code: CodeDefinition) -> str:
    """Return a ``" at file:line"`` suffix when source info is known, else ``""``."""
    if code.source_file is not None and code.source_line is not None:
        return f" at {code.source_file}:{code.source_line}"
    if code.source_line is not None:
        return f" at line {code.source_line}"
    return ""


def _validate_pauli_terms(code: CodeDefinition) -> None:
    """Reject repeated or out-of-range non-identity Pauli terms.

    This catches a common authoring mistake where ``[[n,k,d]]`` does not
    match the qubit indices actually used in the ``STABILIZER`` /
    ``LOGICAL`` declarations.  Without this check the offending index
    later triggers a deep ``IndexError`` from the JIT transpiler with no
    indication of which CODE or operator is at fault.
    """
    n = code.n
    operators: list[tuple[str, PauliProduct]] = []
    for idx, stab in enumerate(code.stabilizers):
        operators.append((f"STABILIZER #{idx} ({stab})", stab))
    for idx, logical in enumerate(code.logicals):
        operators.append(
            (f"LOGICAL X{idx} ({logical.x_operator})", logical.x_operator)
        )
        operators.append(
            (f"LOGICAL Z{idx} ({logical.z_operator})", logical.z_operator)
        )

    max_used = -1
    for label, op in operators:
        seen: set[int] = set()
        for term in op.terms:
            if term.pauli == "I":
                continue
            if term.index in seen:
                raise ValueError(
                    f"CODE {code.name!r}{_code_location(code)}: duplicate physical index "
                    f"{term.index} in {label}"
                )
            if term.index < 0:
                raise ValueError(
                    f"CODE {code.name!r}{_code_location(code)}: {label} uses negative "
                    f"qubit index {term.index}, which is out of range [0, {n})"
                )
            seen.add(term.index)
            if term.index > max_used:
                max_used = term.index

    if max_used < n:
        return

    for label, op in operators:
        for term in op.terms:
            if term.pauli == "I":
                continue
            if term.index >= n:
                required_n = max_used + 1
                d_str = f",{code.d}" if code.d is not None else ""
                raise ValueError(
                    f"CODE {code.name!r}{_code_location(code)} declares "
                    f"[[{n},{code.k}{d_str}]] (n={n} physical qubit"
                    f"{'s' if n != 1 else ''}), but {label} uses qubit "
                    f"index {term.index}, which is out of range [0, {n}).\n"
                    f"  Hint: either increase n in the [[n,k,d]] header "
                    f"(need n >= {required_n} for the qubit indices used "
                    f"in this CODE) or remove the offending qubit index."
                )


def validate_code(code: CodeDefinition) -> None:
    """Validate the algebraic consistency of a ``CodeDefinition``.

    Raises ``ValueError`` with a descriptive message on the first
    violation found.
    """
    # 0. Qubit indices in stabilizers and logicals are within [0, n).
    # This must run before commutation checks; otherwise an out-of-range
    # index later surfaces as a bare ``IndexError`` from the JIT
    # transpiler with no hint at the offending CODE.
    _validate_pauli_terms(code)

    # 1. Stabilizers commute pairwise.
    stabilizers = [_to_sparse(stab) for stab in code.stabilizers]
    for i, stabilizer in enumerate(stabilizers):
        later = stabilizers[i + 1:]
        if not stabilizer.commutes_with(later):
            j = i + 1 + stabilizer.indexed_anti_commutators_of(later)[0]
            raise ValueError(
                f"CODE {code.name}: stabilizers {code.stabilizers[i]} and "
                f"{code.stabilizers[j]} do not commute"
            )

    logical_labels: list[str] = []
    logical_operators: list[SparsePauli] = []
    for idx, logical in enumerate(code.logicals):
        logical_labels.append(f"logical[{idx}].X ({logical.x_operator})")
        logical_operators.append(_to_sparse(logical.x_operator))
        logical_labels.append(f"logical[{idx}].Z ({logical.z_operator})")
        logical_operators.append(_to_sparse(logical.z_operator))

    # 2. Stabilizers commute with all logical operators.
    for stab, stabilizer in zip(code.stabilizers, stabilizers):
        if not stabilizer.commutes_with(logical_operators):
            first = stabilizer.indexed_anti_commutators_of(logical_operators)[0]
            raise ValueError(
                f"CODE {code.name}: stabilizer {stab} does not "
                f"commute with {logical_labels[first]}"
            )

    # 3. Within each logical qubit, X and Z anticommute.
    for idx, logical in enumerate(code.logicals):
        if _pauli_products_commute(logical.x_operator, logical.z_operator):
            raise ValueError(
                f"CODE {code.name}: logical qubit {idx} operators "
                f"{logical.x_operator} (X) and {logical.z_operator} (Z) "
                f"commute, but they must anticommute"
            )

    # 4. Logical operators of different qubits commute.
    for i, li in enumerate(code.logicals):
        for j in range(i + 1, len(code.logicals)):
            lj = code.logicals[j]
            for label_a, op_a in [
                (f"X{i}", li.x_operator),
                (f"Z{i}", li.z_operator),
            ]:
                for label_b, op_b in [
                    (f"X{j}", lj.x_operator),
                    (f"Z{j}", lj.z_operator),
                ]:
                    if not _pauli_products_commute(op_a, op_b):
                        raise ValueError(
                            f"CODE {code.name}: logical operators "
                            f"{label_a} ({op_a}) and {label_b} ({op_b}) "
                            f"of different logical qubits do not commute"
                        )
