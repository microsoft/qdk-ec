from enum import IntEnum
from typing import Any, Iterable, Literal, Optional, Protocol, Sequence, final

from binar import BitMatrix, BitVector

PauliCharacter = Literal["I", "X", "Y", "Z"]
XOrZ = Literal["X", "Z"]
Exponent = int

__all__ = [
    "Circuit",
    "CircuitAction",
    "CliffordUnitary",
    "DensePauli",
    "FaultySimulation",
    "FramePropagator",
    "OutcomeCompleteSimulation",
    "OutcomeCondition",
    "OutcomeFreeSimulation",
    "OutcomeSpecificSimulation",
    "PauliDistribution",
    "PauliFault",
    "PauliGroup",
    "PhasedCircuitAction",
    "PhasedOutcomeCompleteSimulation",
    "SparsePauli",
    "SignedPauli",
    "SymbolicAngle",
    "UnitaryOpcode",
    "action_of",
    "centralizer_of",
    "encoding_clifford_of",
    "is_diagonal_resource_encoder",
    "split_phased_css",
    "split_qubit_cliffords_and_css",
    "symplectic_form_of",
    "unitary_from_diagonal_resource_state",
]

@final
class UnitaryOpcode(IntEnum):
    """Enum of standard Clifford gates and operations.

    Opcodes represent common single and two-qubit Clifford gates used in
    quantum circuits. Use them with simulation methods like
    :meth:`StabilizerSimulation.apply_unitary`.

    Examples:
        >>> UnitaryOpcode.Hadamard
        >>> UnitaryOpcode.ControlledX  # CNOT gate
    """

    I = 0
    X = 1
    Y = 2
    Z = 3
    SqrtX = 4
    SqrtXInv = 5
    SqrtY = 6
    SqrtYInv = 7
    SqrtZ = 8
    SqrtZInv = 9
    Hadamard = 10
    Swap = 11
    ControlledX = 12
    ControlledZ = 13
    PrepareBell = 14

    def __str__(self) -> str: ...
    def __repr__(self) -> str: ...
    @staticmethod
    def from_string(s: str) -> "UnitaryOpcode": ...

@final
class DensePauli:
    """Dense representation of a Pauli operator on a fixed number of qubits.

    Stores a Pauli operator as a dense string of characters (e.g., "IXYZ") with
    an associated phase. Efficient for dense operators or when qubit count is fixed.

    Internal phase convention: Pauli operators are represented as
    i**exponent * XᵃZᵇ, with ``exponent`` taken modulo 4. The :attr:`phase`
    property instead reports the coefficient after rewriting the operator as
    a tensor product of I, X, Y, and Z.

    Examples:
        >>> p = DensePauli("XYZ")
        >>> p.weight
        3
        >>> p * DensePauli("YXI")
        ZZZ
    """

    def __new__(cls, characters: str = "") -> "DensePauli":
        """Create a DensePauli from a character string.

        Args:
            characters: String of Pauli characters (I, X, Y, Z), optionally
                       prefixed with phase (1, i, -1, -i).

        Examples:
            >>> DensePauli("XYZ")
            >>> DensePauli("iXYZ")  # Phase i
            >>> DensePauli("-XYZ")  # Phase -1
        """
        ...

    @staticmethod
    def identity(size: int) -> "DensePauli":
        """Create the identity operator on `size` qubits."""
        ...

    @staticmethod
    def x(qubit_id: int, qubit_count: int) -> "DensePauli":
        """Create an X operator at position `qubit_id` on `qubit_count` qubits."""
        ...

    @staticmethod
    def y(qubit_id: int, qubit_count: int) -> "DensePauli":
        """Create a Y operator at position `qubit_id` on `qubit_count` qubits."""
        ...

    @staticmethod
    def z(qubit_id: int, qubit_count: int) -> "DensePauli":
        """Create a Z operator at position `qubit_id` on `qubit_count` qubits."""
        ...

    @staticmethod
    def from_sparse(pauli: "SparsePauli", qubit_count: int) -> "DensePauli":
        """Convert a SparsePauli to DensePauli on `qubit_count` qubits."""
        ...

    @property
    def exponent(self) -> Exponent:
        """The exponent in the internal representation i**exponent * XᵃZᵇ."""
        ...

    @property
    def phase(self) -> complex:
        """The complex phase of `self` when written in tensor product form e**(iπθ) P₁⊗P₂..., i.e., one of {1, i, -1, -i}."""
        ...

    @property
    def characters(self) -> str:
        """String representation without phase (e.g., \"IXYZ\")."""
        ...

    @property
    def support(self) -> list[int]:
        """Indices of non-identity Pauli operators."""
        ...

    @property
    def weight(self) -> int:
        """Number of non-identity Pauli operators."""
        ...

    @property
    def size(self) -> int:
        """Total number of qubits."""
        ...

    def commutes_with(self, others: "DensePauli" | Iterable["DensePauli"]) -> bool:
        """Check if this operator commutes with another or collection of operators.

        Args:
            others: Single DensePauli or iterable of DensePauli operators.

        Returns:
            True if all operators commute with self.
        """
        ...

    def indexed_anti_commutators_of(self, others: Iterable["DensePauli"]) -> list[int]:
        """Return the indices of operators in ``others`` that anticommute with this operator.

        Args:
            others: An iterable of Pauli operators to test against.

        Returns:
            A list of integer indices into ``others`` for operators that
            anticommute with this operator.
        """
        ...

    def indexed_commutators_of(self, others: Iterable["DensePauli"]) -> list[int]:
        """Return the indices of operators in ``others`` that commute with this operator.

        Args:
            others: An iterable of Pauli operators to test against.

        Returns:
            A list of integer indices into ``others`` for operators that
            commute with this operator.
        """
        ...

    def copy(self) -> "DensePauli": ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __mul__(self, other: "DensePauli", /) -> "DensePauli": ...
    def __rmul__(self, other: "DensePauli", /) -> "DensePauli": ...
    def __imul__(self, other: "DensePauli", /) -> "DensePauli": ...
    def __add__(self, other: "DensePauli", /) -> "DensePauli": ...
    def __radd__(self, other: "DensePauli", /) -> "DensePauli": ...
    def __abs__(self) -> "DensePauli": ...
    def __neg__(self) -> "DensePauli": ...
    def __getitem__(self, index: int, /) -> PauliCharacter: ...
    def __str__(self) -> str: ...
    def __repr__(self) -> str: ...
    def __format__(self, format_spec: str, /) -> str: ...
    def __getstate__(self) -> tuple: ...
    def __setstate__(self, state: tuple) -> None: ...

@final
class SparsePauli:
    """Sparse representation of a Pauli operator.

    Stores only the non-identity Pauli operators with their qubit indices.
    Efficient for operators with small weight, especially in large systems.

    Internal phase convention: Same as DensePauli: i**exponent * XᵃZᵇ.

    Examples:
        >>> p = SparsePauli("X2 Z5")  # X on qubit 2, Z on qubit 5
        >>> p.support
        [2, 5]
        >>> SparsePauli({2: "X", 5: "Z"})  # Dict constructor
    """

    def __new__(
        cls,
        characters: str | dict[int, PauliCharacter] | None = None,
        exponent: Exponent = 0,
    ) -> "SparsePauli":
        """Create a SparsePauli from a string or dict.

        Args:
            characters: String like \"X2 Z5\" or dict like {0: \"X\", 3: \"Z\"}, or None for identity.
            exponent: Phase exponent (0, 1, 2, 3 for phases 1, i, -1, -i).

        Examples:
            >>> SparsePauli("X0 Z5")
            >>> SparsePauli({2: "X", 5: "Z"})
            >>> SparsePauli()  # identity
        """
        ...

    @staticmethod
    def identity() -> "SparsePauli":
        """Create the identity operator."""
        ...

    @staticmethod
    def from_string(characters: str) -> "SparsePauli":
        """Create from a string like \"X0 Z5\"."""
        ...

    @staticmethod
    def x(qubit_id: int) -> "SparsePauli":
        """Create an X operator at the given qubit index."""
        ...

    @staticmethod
    def y(qubit_id: int) -> "SparsePauli":
        """Create a Y operator at the given qubit index."""
        ...

    @staticmethod
    def z(qubit_id: int) -> "SparsePauli":
        """Create a Z operator at the given qubit index."""
        ...

    @staticmethod
    def from_dense(dense_pauli: DensePauli) -> "SparsePauli":
        """Convert a DensePauli to SparsePauli (drops trailing identities)."""
        ...

    @property
    def exponent(self) -> Exponent:
        """The exponent in the internal representation i**exponent * XᵃZᵇ."""
        ...

    @property
    def phase(self) -> complex:
        """Complex phase (one of 1, i, -1, -i)."""
        ...

    @property
    def support(self) -> list[int]:
        """List of qubit indices with non-identity operators."""
        ...

    @property
    def characters(self) -> str:
        """String representation without phase."""
        ...

    @property
    def weight(self) -> int:
        """Number of non-identity operators."""
        ...

    def commutes_with(self, others: "SparsePauli" | Iterable["SparsePauli"]) -> bool:
        """Check if this operator commutes with another or collection of operators."""
        ...

    def indexed_anti_commutators_of(self, others: Iterable["SparsePauli"]) -> list[int]:
        """Return the indices of operators in ``others`` that anticommute with this operator.

        Args:
            others: An iterable of Pauli operators to test against.

        Returns:
            A list of integer indices into ``others`` for operators that
            anticommute with this operator.
        """
        ...

    def indexed_commutators_of(self, others: Iterable["SparsePauli"]) -> list[int]:
        """Return the indices of operators in ``others`` that commute with this operator.

        Args:
            others: An iterable of Pauli operators to test against.

        Returns:
            A list of integer indices into ``others`` for operators that
            commute with this operator.
        """
        ...

    def copy(self) -> "SparsePauli": ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __hash__(self) -> int: ...
    def __mul__(self, other: "SparsePauli", /) -> "SparsePauli": ...
    def __rmul__(self, other: "SparsePauli", /) -> "SparsePauli": ...
    def __imul__(self, other: "SparsePauli", /) -> "SparsePauli": ...
    def __abs__(self) -> "SparsePauli": ...
    def __neg__(self) -> "SparsePauli": ...
    def __getitem__(self, index: int, /) -> PauliCharacter: ...
    def __str__(self) -> str: ...
    def __repr__(self) -> str: ...
    def __format__(self, format_spec: str, /) -> str: ...
    def __getstate__(self) -> tuple: ...
    def __setstate__(self, state: tuple) -> None: ...

@final
class PauliGroup:
    """Group of Pauli operators generated by a set of generators.

    Represents a subgroup of the Pauli group, useful for stabilizer codes,
    normalizer computations, and group-theoretic analysis.

    Examples:
        >>> g1 = SparsePauli("X_0 X_1")
        >>> g2 = SparsePauli("Z_0 Z_1")
        >>> group = PauliGroup([g1, g2])
        >>> SparsePauli("X_0 X_1") in group
        True
    """

    def __new__(
        cls,
        generators: Iterable[SparsePauli],
        all_commute: Optional[bool] = None,
    ) -> "PauliGroup":
        """Create a Pauli group from generators.

        Args:
            generators: Iterable of SparsePauli generators.
            all_commute: Optional unchecked promise that all generators do or
                do not commute. An incorrect value produces incorrect group
                properties.
        """
        ...

    def factorization_of(self, element: SparsePauli) -> Optional[list[SparsePauli]]: ...
    def factorizations_of(
        self, elements: Iterable[SparsePauli]
    ) -> list[Optional[list[SparsePauli]]]: ...
    def indexed_factorization_of(
        self, element: SparsePauli
    ) -> Optional[tuple[list[int], Exponent]]: ...
    def indexed_factorizations_of(
        self, elements: Iterable[SparsePauli]
    ) -> list[Optional[tuple[list[int], Exponent]]]: ...
    def __contains__(self, element: SparsePauli, /) -> bool: ...
    def __eq__(self, other: Any, /) -> bool: ...
    def __str__(self) -> str: ...
    def __repr__(self) -> str: ...
    def __le__(self, other: "PauliGroup", /) -> bool: ...
    def __lt__(self, other: "PauliGroup", /) -> bool: ...
    def __ge__(self, other: "PauliGroup", /) -> bool: ...
    def __gt__(self, other: "PauliGroup", /) -> bool: ...
    def __or__(self, other: "PauliGroup", /) -> "PauliGroup": ...
    def __ror__(self, other: "PauliGroup", /) -> "PauliGroup": ...
    def __and__(self, other: "PauliGroup", /) -> "PauliGroup": ...
    def __rand__(self, other: "PauliGroup", /) -> "PauliGroup": ...
    def __truediv__(self, other: "PauliGroup", /) -> "PauliGroup": ...
    def __rtruediv__(self, other: "PauliGroup", /) -> "PauliGroup": ...
    def __mod__(self, other: "PauliGroup", /) -> "PauliGroup":
        """Compute coset representatives of this group modulo another group.

        Returns a group representing distinct cosets of `other` within `self`.
        This operation reduces generators by eliminating components expressible
        using elements from `other`. The `other` group does not need to be a
        subgroup of `self`.

        Args:
            other: The group to compute coset representatives modulo.

        Returns:
            A new PauliGroup representing coset representatives.

        Example:
            >>> group = PauliGroup([SparsePauli("XX"), SparsePauli("ZZ")])
            >>> divisor = PauliGroup([SparsePauli("ZZ")])
            >>> remainder = group % divisor
            >>> remainder.log2_size
            1
        """
        ...
    def __rmod__(self, other: "PauliGroup", /) -> "PauliGroup": ...
    def __getstate__(self) -> tuple: ...
    def __setstate__(self, state: tuple) -> None: ...
    @property
    def generators(self) -> list[SparsePauli]:
        """The set of generators."""
        ...

    @property
    def standard_generators(self) -> list[SparsePauli]:
        """Standard form generators (reduced form)."""
        ...

    @property
    def elements(self) -> Iterable[SparsePauli]:
        """Iterator over all group elements (may be large!)."""
        ...

    @property
    def phases(self) -> list[Exponent]:
        """Pure phases contained in the group."""
        ...

    @property
    def binary_rank(self) -> int:
        """Rank of the group's binary representation."""
        ...

    @property
    def support(self) -> list[int]:
        """Qubit indices touched by any generator."""
        ...

    @property
    def log2_size(self) -> int:
        """Log base 2 of the group size, including its pure-phase subgroup."""
        ...

    @property
    def is_abelian(self) -> bool:
        """True if all generators commute."""
        ...

    @property
    def is_stabilizer_group(self) -> bool:
        """True if this is a valid stabilizer group (abelian, no -I)."""
        ...

def centralizer_of(
    group: PauliGroup, supported_by: Optional[Iterable[int]] = None
) -> PauliGroup:
    """Compute the centralizer of a Pauli group.

    Args:
        group: PauliGroup to centralize.
        supported_by: Optional restriction to specific qubits.

    Returns:
        PauliGroup of operators that commute with all elements of group.
    """
    ...

def symplectic_form_of(generators: Iterable[SparsePauli]) -> Iterable[SparsePauli]:
    """Compute symplectic form of a set of Pauli operators.

    Returns:
        Canonicalized generators in symplectic form.
    """
    ...
@final
class CliffordUnitary:
    """Clifford unitary operator on qubits.

    Represents a unitary in the Clifford group, stored as mappings of
    Pauli operators (by conjugation). Efficient for stabilizer simulation
    and circuit synthesis.

    Examples:
        >>> h = CliffordUnitary.from_name("Hadamard", [0], 1)
        >>> h.image_x(0)
        Z
        >>> cnot = CliffordUnitary.from_name("ControlledX", [0, 1], 2)
    """

    @staticmethod
    def from_string(characters: str) -> "CliffordUnitary":
        """Create from string representation.

        For example, creates one qubit Hadamard from string \"X_0:Z_0, Z_0:X_0\".
        """
        ...

    @staticmethod
    def from_preimages(preimages: Sequence[DensePauli]) -> "CliffordUnitary":
        """Create from preimages of the X and Z generators.

        Args:
            preimages: Alternating sequence of Pauli operators
                [X_0', Z_0', ..., X_{n-1}', Z_{n-1}'].
        """
        ...

    @staticmethod
    def from_images(images: Sequence[DensePauli]) -> "CliffordUnitary":
        """Create from images of the X and Z generators.

        Args:
            images: Alternating sequence of Pauli operators
                [X_0, Z_0, ..., X_{n-1}, Z_{n-1}].
        """
        ...

    @staticmethod
    def from_name(
        unitary_op: str, qubits: Sequence[int], qubit_count: int
    ) -> "CliffordUnitary":
        """Create a named gate.

        Args:
            unitary_op: Gate name (e.g., \"Hadamard\", \"ControlledX\", \"SqrtZ\").
            qubits: Qubit indices.
            qubit_count: Total number of qubits.
        """
        ...

    @staticmethod
    def identity(num_qubits: int) -> "CliffordUnitary":
        """Create the identity on `num_qubits` qubits."""
        ...

    @staticmethod
    def zero(num_qubits: int) -> "CliffordUnitary":
        """Create a zero Clifford on `num_qubits` qubits."""
        ...

    @staticmethod
    def group_encoding_clifford_of(
        generators: Sequence[SparsePauli], qubit_count: int
    ) -> "CliffordUnitary":
        """Construct encoding Clifford from stabilizer generators.

        Args:
            generators: Stabilizer generators.
            qubit_count: Total number of qubits.

        Returns:
            Clifford unitary that maps logical Paulis to given generators.
        """
        ...

    @property
    def is_css(self) -> bool:
        """True if this is a CSS (Calderbank-Shor-Steane) code unitary."""
        ...

    @property
    def qubit_count(self) -> int:
        """Number of qubits."""
        ...

    @property
    def is_valid(self) -> bool:
        """True if the internal representation is valid."""
        ...

    @property
    def is_identity(self) -> bool:
        """True if this is the identity operator."""
        ...

    @property
    def symplectic_matrix(self) -> BitMatrix:
        """Get the symplectic matrix representation."""
        ...

    def to_transvections(self) -> list[SparsePauli]:
        """Decompose into an ordered product of Clifford transvections (pi/4 Pauli exponents).

        Returns Hermitian Pauli operators ``[P_1, ..., P_k]``, each with phase ``+1``, such that
        applying ``exp(i pi/4 P_1)``, then ``exp(i pi/4 P_2)``, ..., then ``exp(i pi/4 P_k)``
        reproduces this Clifford's symplectic (conjugation) action, using a linear number of
        factors. Pauli-image signs and the global phase are not reproduced.

        This is a greedy reduction, not a minimal-length algorithm.

        Raises:
            ValueError: If the Clifford tableau is invalid.
        """
        ...

    def to_transvections_minimal(self) -> tuple[list[SparsePauli], SparsePauli]:
        """Return a minimum unsigned rotation list and a final Pauli correction.

        Returns ``(transvections, pauli_correction)`` with positive Hermitian Paulis.
        Apply each generator in list order to identity with ``left_mul_pauli_exp``.
        Apply the correction last with ``left_mul_pauli``, not ``left_mul_pauli_exp``.
        The result equals this signed Clifford tableau. Identity means no correction is needed.
        Global phase is not reconstructed because the tableau does not record it.
        The rotation count is the unsigned minimum (``r`` or ``r + 1`` for residue rank ``r``).
        It excludes the final Pauli and is not a minimum signed gate count.
        :meth:`to_transvections` remains an unsigned greedy list and can use more rotations.

        The call can run for a long time on structured high-rank inputs, because the exact search
        can be exponential in the residue rank, in both running time and memoization space.
        Alternating restrictions return without a span scan, but Callan class-A sums can still be
        impractical. See ``docs/transvection-minimality-correction.md`` for measured limits.
        The rank-plus-one case first tries a bordered construction and checks its exact unsigned (symplectic) action.
        A failed candidate uses the retained exhaustive search.
        See ``docs/bordered-transvection-construction.md`` for the algorithm and measured coverage.
        The binding releases the GIL while the Rust search runs, so other Python threads keep running.
        The call itself cannot be interrupted or cancelled.

        Raises:
            ValueError: If the Clifford tableau is invalid.
        """
        ...

    def fixed_space(self) -> list[SparsePauli]:
        """Generators of ``Fix(F)``, the Paulis fixed up to sign under conjugation.

        This is the projective centralizer in the Pauli group with phase quotiented out.
        In contrast, :func:`centralizer_of` requires exact commutation.
        Clifford ``X`` fixes ``Z`` up to sign because ``X Z X = -Z``.
        Thus ``Z`` belongs to the fixed space but not to the centralizer of ``X``.

        The generators are independent Hermitian observables with phase ``1``.
        """
        ...

    def qubits(self) -> slice:
        """Return a slice representing the qubit indices."""
        ...

    def preimage_of(self, pauli: DensePauli | SparsePauli) -> DensePauli:
        """Compute U^† P U for a Pauli operator P."""
        ...

    def preimage_x(self, qubit_index: int) -> DensePauli:
        """Preimage of X_i."""
        ...

    def preimage_z(self, qubit_index: int) -> DensePauli:
        """Preimage of Z_i."""
        ...

    def image_of(self, pauli: DensePauli | SparsePauli) -> DensePauli:
        """Compute U P U^† for a Pauli operator P."""
        ...

    def image_x(self, qubit_index: int) -> DensePauli:
        """Image of X_i."""
        ...

    def image_z(self, qubit_index: int) -> DensePauli:
        """Image of Z_i."""
        ...

    def tensor(self, rhs: "CliffordUnitary") -> "CliffordUnitary":
        """Tensor product with another Clifford unitary."""
        ...

    def inverse(self) -> "CliffordUnitary":
        """Compute the inverse."""
        ...

    def is_diagonal(self, axis: XOrZ) -> bool:
        """Check if diagonal in the given axis basis."""
        ...

    def is_diagonal_resource_encoder(self, axis: XOrZ) -> bool:
        """Check if this Clifford encodes a diagonal resource state."""
        ...

    def unitary_from_diagonal_resource_state(
        self, axis: XOrZ
    ) -> "CliffordUnitary" | None:
        """Extract unitary from a diagonal resource state encoder."""
        ...

    def split_qubit_cliffords_and_css(
        self,
    ) -> tuple["CliffordUnitary", "CliffordUnitary"] | None:
        """Split into single-qubit Cliffords and CSS components."""
        ...

    def split_phased_css(
        self,
    ) -> tuple["CliffordUnitary", "CliffordUnitary"] | None:
        """Split into phased CSS components."""
        ...

    def to_pauli_exponents(self) -> list[SparsePauli]:
        """Decompose into an ordered product of pi/4 Pauli exponents.

        Returns Paulis ``[P_1, ..., P_k]`` such that applying ``exp(i pi/4 P_1)``, ...,
        ``exp(i pi/4 P_k)`` to the identity via ``left_mul_pauli_exp`` reproduces this Clifford
        exactly, including the Pauli-image signs. The sign of each returned Pauli selects
        ``exp(+i pi/4 P)`` or ``exp(-i pi/4 P)``.

        Raises:
            ValueError: If the Clifford tableau is invalid.
        """
        ...

    def __mul__(self, other: "CliffordUnitary", /) -> "CliffordUnitary": ...
    def __rmul__(self, other: "CliffordUnitary", /) -> "CliffordUnitary": ...
    def left_mul(self, unitary_op: UnitaryOpcode, support: Sequence[int]) -> None: ...
    def left_mul_clifford(
        self, clifford: "CliffordUnitary", support: Sequence[int]
    ) -> None: ...
    def left_mul_permutation(
        self, permutation: Sequence[int], support: Sequence[int]
    ) -> None: ...
    def left_mul_pauli(self, pauli: DensePauli | SparsePauli) -> None: ...
    def left_mul_pauli_exp(self, pauli: DensePauli | SparsePauli) -> None: ...
    def left_mul_controlled_pauli(
        self, control: DensePauli | SparsePauli, target: DensePauli | SparsePauli
    ) -> None: ...
    def __pow__(self, exponent: int, mod: None = None, /) -> "CliffordUnitary": ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __str__(self) -> str: ...
    def __repr__(self) -> str: ...
    def __format__(self, format_spec: str, /) -> str: ...
    def __getstate__(self) -> tuple: ...
    def __setstate__(self, state: tuple) -> None: ...

def is_diagonal_resource_encoder(
    clifford: CliffordUnitary, axis: XOrZ
) -> bool:
    """Check if a Clifford encodes a diagonal resource state."""
    ...

def unitary_from_diagonal_resource_state(
    clifford: CliffordUnitary, axis: XOrZ
) -> "CliffordUnitary" | None:
    """Extract unitary from a diagonal resource state encoder."""
    ...

def split_qubit_cliffords_and_css(
    clifford: CliffordUnitary,
) -> tuple["CliffordUnitary", "CliffordUnitary"] | None:
    """Split into single-qubit Cliffords and CSS components."""
    ...

def split_phased_css(
    clifford: CliffordUnitary,
) -> tuple["CliffordUnitary", "CliffordUnitary"] | None:
    """Split into phased CSS components."""
    ...

def encoding_clifford_of(
    generators: Sequence[SparsePauli | DensePauli], qubit_count: int
) -> "CliffordUnitary":
    """Construct encoding Clifford from stabilizer generators.

    Args:
        generators: Stabilizer generators.
        qubit_count: Total number of qubits.

    Returns:
        Clifford unitary that maps logical Paulis to given generators.
    """
    ...

@final
class SignedPauli:
    """A Pauli whose sign is an affine function of circuit outcomes."""

    @property
    def pauli(self) -> SparsePauli:
        """The Pauli, including its outcome-independent sign."""
        ...

    @property
    def outcomes_sign_mask(self) -> BitVector:
        """Mask whose parity determines whether the Pauli sign is flipped."""
        ...

    def sign_support(self) -> list[int]:
        """Indices of outcomes that contribute to the sign parity."""
        ...

    def __repr__(self) -> str: ...

@final
class CircuitAction:
    """Logical action of a stabilizer circuit, including outcome-dependent signs.

    Qubits in ``observables`` are indexed by ``input_qubits``. Qubits in
    ``stabilizers`` are indexed by ``output_qubits``. In Choi-state stabilizers,
    input-reference qubits come first and output qubits follow them.
    """

    @property
    def observables(self) -> list[SparsePauli]: ...
    @property
    def stabilizers(self) -> list[SparsePauli]: ...
    @property
    def choi_state_stabilizers(self) -> list[SparsePauli]: ...
    @property
    def auxiliary_stabilizers(self) -> list[SparsePauli]: ...
    @property
    def signed_observables(self) -> list[SignedPauli]: ...
    @property
    def signed_stabilizers(self) -> list[SignedPauli]: ...
    @property
    def signed_choi_state_stabilizers(self) -> list[SignedPauli]: ...
    @property
    def signed_auxiliary_stabilizers(self) -> list[SignedPauli]: ...
    @property
    def input_qubits(self) -> list[int]: ...
    @property
    def output_qubits(self) -> list[int]: ...
    @property
    def auxiliary_qubits(self) -> list[int]: ...
    @property
    def outcome_count(self) -> int: ...
    @property
    def outcome_matrix(self) -> BitMatrix:
        """Linear map from independent random bits to circuit outcomes."""
        ...
    @property
    def outcome_shift(self) -> BitVector:
        """Constant offset added after applying :attr:`outcome_matrix`."""
        ...
    def __repr__(self) -> str: ...

@final
class Circuit:
    """Recorded stabilizer circuit that can be analyzed with :func:`action_of`.

    This is a programmatic pauliverse circuit, not a parser for Stim circuit
    text. It accepts Clifford, Pauli, measurement, and outcome-conditioned
    operations through the same method names as the simulator classes.

    Recording raises ``ValueError`` for malformed gate supports, non-bijective
    permutations, unavailable outcome references, and non-Hermitian observables.
    Controlled-Pauli operands must commute. Invalid operations are not appended.
    Qubit labels can grow the circuit; input and output ports must each be distinct.
    """

    def __new__(cls) -> "Circuit": ...
    @property
    def qubit_count(self) -> int: ...
    @property
    def outcome_count(self) -> int: ...
    @property
    def instruction_count(self) -> int: ...
    def apply_unitary(
        self, unitary_op: UnitaryOpcode, support: Sequence[int]
    ) -> None: ...
    def apply_pauli_exp(self, observable: SparsePauli) -> None: ...
    def apply_pauli(
        self, observable: SparsePauli, controlled_by: SparsePauli | None = None
    ) -> None: ...
    def apply_conditional_pauli(
        self,
        observable: SparsePauli,
        outcomes: Sequence[int],
        parity: bool = True,
    ) -> None: ...
    def apply_permutation(
        self, permutation: Sequence[int], supported_by: Sequence[int] | None = None
    ) -> None: ...
    def apply_clifford(
        self, clifford: CliffordUnitary, supported_by: Sequence[int] | None = None
    ) -> None: ...
    def measure(self, observable: SparsePauli) -> int: ...
    def allocate_random_bit(self) -> int: ...
    def action(
        self, input_qubits: Sequence[int], output_qubits: Sequence[int]
    ) -> CircuitAction: ...
    def __repr__(self) -> str: ...

def action_of(
    circuit: Circuit,
    input_qubits: Sequence[int],
    output_qubits: Sequence[int],
) -> CircuitAction:
    """Compute the logical action of a recorded stabilizer circuit.

    Raises:
        ValueError: If either port repeats a qubit, simulation fails, or an
            omitted auxiliary qubit remains entangled with the input/output Choi state.
    """
    ...

class StabilizerSimulation(Protocol):
    """Protocol for stabilizer simulation.

    Defines the common interface implemented by OutcomeCompleteSimulation,
    OutcomeFreeSimulation, and OutcomeSpecificSimulation.
    """

    @property
    def qubit_count(self) -> int:
        """Current number of qubits in the simulation."""
        ...

    @property
    def qubit_capacity(self) -> int:
        """The number of qubits allowed before reallocation is necessary."""
        ...

    @property
    def outcome_count(self) -> int:
        """Number of measurement outcomes recorded."""
        ...

    @property
    def outcome_capacity(self) -> int:
        """The number of measurement outcomes allowed before reallocation is necessary."""
        ...

    @property
    def random_outcome_count(self) -> int:
        """Deprecated: Use branch_bit_count."""
        ...

    @property
    def random_bit_count(self) -> int:
        """Deprecated: Use branch_bit_count."""
        ...

    @property
    def branch_bit_count(self) -> int:
        """Number of independent branch coordinates."""
        ...

    @property
    def random_outcome_capacity(self) -> int:
        """Deprecated: Use branch_bit_capacity."""
        ...

    @property
    def outcome_introduces_branch_bit(self) -> BitVector:
        """Indicate which recorded outcomes introduce independent branch coordinates."""
        ...

    @property
    def branch_bit_capacity(self) -> int:
        """The number of branch coordinates allowed before reallocation is necessary."""
        ...

    def apply_unitary(self, unitary_op: UnitaryOpcode, support: Sequence[int]) -> None:
        """Apply a Clifford unitary to specified qubits.

        Args:
            unitary_op: Gate opcode (e.g., UnitaryOpcode.Hadamard, UnitaryOpcode.ControlledX).
            support: Qubit indices where the gate acts.
        """
        ...

    def apply_pauli_exp(self, observable: SparsePauli) -> None:
        """Apply exp(iπ/4 * P) for a Pauli observable P.

        Args:
            observable: Pauli operator to exponentiate.
        """
        ...

    def apply_pauli(
        self, observable: SparsePauli, controlled_by: SparsePauli | None = None
    ) -> None:
        """Apply a Pauli operator or a generalized controlled-Pauli gate.

        When ``controlled_by`` is provided, the two Paulis must commute. The
        gate applies ``observable`` on the -1 eigenspace of ``controlled_by``.
        The controlled-Pauli construction is symmetric in the two Paulis.

        Args:
            observable: Pauli operator to apply.
            controlled_by: Optional commuting control Pauli.
        """
        ...

    def apply_conditional_pauli(
        self,
        observable: SparsePauli,
        outcomes: Sequence[int],
        parity: bool = True,
    ) -> None:
        """Apply a Pauli conditioned on measurement outcome parity.

        Args:
            observable: Pauli operator to apply.
            outcomes: Measurement outcome indices to check.
            parity: If True, apply when XOR of outcomes is 1; if False, when 0.
        """
        ...

    def apply_permutation(
        self, permutation: Sequence[int], supported_by: Sequence[int] | None = None
    ) -> None:
        """Apply a qubit permutation.

        Args:
            permutation: Destination-to-source mapping. Destination
                ``supported_by[i]`` receives source
                ``supported_by[permutation[i]]``.
            supported_by: Qubit indices to permute (None means all qubits).
        """
        ...

    def apply_clifford(
        self, clifford: CliffordUnitary, supported_by: Sequence[int] | None = None
    ) -> None:
        """Apply an arbitrary Clifford unitary.

        Args:
            clifford: Clifford unitary to apply.
            supported_by: Qubit indices where the Clifford acts. ``None`` uses
                every current simulation qubit, so the simulation and
                Clifford qubit counts must match.
        """
        ...

    def measure(self, observable: SparsePauli, hint: SparsePauli | None = None) -> int:
        """Measure a Pauli observable, recording the outcome.

        Args:
            observable: Pauli observable to measure.
            hint: Optional anticommuting Pauli to guide simulation (performance optimization).

        Returns:
            The index of the recorded measurement outcome.
        """
        ...

    def allocate_random_bit(self) -> int:
        """Allocate a random outcome bit, returns its index."""
        ...

    def reserve_qubits(self, new_qubit_capacity: int) -> None:
        """Pre-allocate capacity for qubits to avoid reallocation."""
        ...

    def reserve_outcomes(
        self, new_outcome_capacity: int, new_random_outcome_capacity: int
    ) -> None:
        """Pre-allocate capacity for measurement outcomes."""
        ...

    def is_stabilizer(
        self,
        observable: SparsePauli,
        ignore_sign: bool = False,
        sign_parity: Sequence[int] = ...,  # type: ignore[assignment]
    ) -> bool:
        """Check if an observable is in the stabilizer group of current state.

        Args:
            observable: Pauli to check.
            ignore_sign: If True, check if ±observable is a stabilizer.
            sign_parity: Outcome indices affecting the sign.

        Returns:
            True if observable stabilizes the state.
        """
        ...

@final
class OutcomeCompleteSimulation:
    """Asymptotically efficient stabilizer simulation tracking all measurement outcomes.

    Instead of running separate simulations for each possible measurement outcome,
    this simulator tracks all 2^branch_count outcome branches simultaneously, where branch_count
    is the number of random measurements. This provides an asymptotic improvement over
    outcome-specific simulation for many use cases.

    Use Cases:
    - **Exhaustive enumeration**: Compute quantities over all possible outcomes
    - **Exact probability distributions**: Calculate measurement statistics without sampling
    - **Circuit verification**: Analyze complete behavior across all measurement branches
    - **Outcome codes**: Study encoding/decoding that depends on measurement outcomes

    Performance:
    - Complexity: O(n_gates × n_qubits²) worst-case, like other simulators
    - Key advantage: Simulate once, then sample any number of shots efficiently
    - Compared to OutcomeSpecific: Saves a factor of branch_count when collecting many samples
    - Space: O(n_qubits² + n_random²) for sign and outcome matrices

    The simulation cost is linear in branch_count, not exponential. The 2^branch_count outcomes
    are represented compactly and can be sampled efficiently.

    Examples:
        >>> sim = OutcomeCompleteSimulation(3)
        >>> sim.apply_unitary(UnitaryOpcode.Hadamard, [0])
        >>> sim.apply_unitary(UnitaryOpcode.ControlledX, [0, 1])
        >>> sim.measure(SparsePauli("Z_0"))
        >>> # All 2^branch_count branches tracked without separate simulation runs
        >>> num_branches = 1 << sim.branch_bit_count
    """

    def __new__(cls, qubit_count: int = 0) -> "OutcomeCompleteSimulation":
        """Create a simulation with the specified number of qubits."""
        ...

    @property
    def qubit_count(self) -> int: ...
    @property
    def qubit_capacity(self) -> int: ...
    @property
    def outcome_count(self) -> int: ...
    @property
    def outcome_capacity(self) -> int: ...
    @property
    def random_outcome_count(self) -> int:
        """Deprecated: Use branch_bit_count."""
        ...

    @property
    def random_bit_count(self) -> int:
        """Deprecated: Use branch_bit_count."""
        ...

    @property
    def branch_bit_count(self) -> int: ...
    @property
    def random_outcome_capacity(self) -> int:
        """Deprecated: Use branch_bit_capacity."""
        ...

    @property
    def branch_bit_capacity(self) -> int: ...
    def apply_unitary(
        self, unitary_op: UnitaryOpcode, support: Sequence[int]
    ) -> None: ...
    def apply_pauli_exp(self, observable: SparsePauli) -> None: ...
    def apply_pauli(
        self, observable: SparsePauli, controlled_by: SparsePauli | None = None
    ) -> None: ...
    def apply_conditional_pauli(
        self,
        observable: SparsePauli,
        outcomes: Sequence[int],
        parity: bool = True,
    ) -> None: ...
    def apply_permutation(
        self, permutation: Sequence[int], supported_by: Sequence[int] | None = None
    ) -> None: ...
    def apply_clifford(
        self, clifford: CliffordUnitary, supported_by: Sequence[int] | None = None
    ) -> None: ...
    def measure(
        self, observable: SparsePauli, hint: SparsePauli | None = None
    ) -> int: ...
    def allocate_random_bit(self) -> int: ...
    def reserve_qubits(self, new_qubit_capacity: int) -> None: ...
    def reserve_outcomes(
        self, new_outcome_capacity: int, new_random_outcome_capacity: int
    ) -> None: ...
    def is_stabilizer(
        self,
        observable: SparsePauli,
        ignore_sign: bool = False,
        sign_parity: Sequence[int] = ...,  # type: ignore[assignment]
    ) -> bool:
        """Check if an observable is a stabilizer of the current state.

        Args:
            observable: Pauli to check.
            ignore_sign: If True, check if ±observable is a stabilizer.
            sign_parity: Outcome indices affecting the sign (for outcome-dependent stabilizers).

        Returns:
            True if observable stabilizes the state.
        """
        ...

    @staticmethod
    def with_capacity(
        num_qubits: int, num_outcomes: int, num_random_outcomes: int
    ) -> "OutcomeCompleteSimulation":
        """Create simulation with pre-allocated capacity.

        Args:
            num_qubits: Initial number of active qubits and qubit capacity.
            num_outcomes: Initial outcome capacity.
            num_random_outcomes: Initial branch coordinate capacity.

        Returns:
            New simulation with reserved capacity to avoid reallocations.
        """
        ...

    @property
    def random_outcome_indicator(self) -> BitVector:
        """Deprecated: Use outcome_introduces_branch_bit."""
        ...

    @property
    def outcome_introduces_branch_bit(self) -> BitVector:
        """Indicator of which outcomes are random (vs deterministic)."""
        ...

    @property
    def clifford(self) -> CliffordUnitary:
        """Clifford unitary encoding the current stabilizer state."""
        ...

    @property
    def sign_matrix(self) -> BitMatrix:
        """Sign matrix A encoding how Pauli signs depend on branch coordinates.

        The sign of stabilizer generator Z_i is determined by the sign parity:

            sign_parity_i = A[i, :] · r

        where r is the vector of random bit assignments (0 or 1 for each random outcome),
        and · denotes the dot product over GF(2) (XOR). If sign_parity_i = 1, the
        stabilizer has a minus sign; if 0, it's positive.

        Shape: (qubit_count, branch_bit_count)
        """
        ...

    @property
    def outcome_matrix(self) -> BitMatrix:
        """Outcome matrix M encoding all 2^k measurement branches.

        The value of measurement outcome i is computed from random bit assignments r via:

            outcome_i = (M[i, :] · r) ⊕ outcome_shift[i]

        where · denotes the dot product over GF(2) (XOR), and ⊕ is XOR. Equivalently,
        for all outcomes as a vector v:

            v = M · r ⊕ v_0

        where v_0 is the outcome_shift vector. The matrix M is maintained in column-reduced
        form with pivot columns corresponding to random outcome positions.

        Shape: (outcome_count, branch_bit_count)
        """
        ...

    @property
    def outcome_shift(self) -> BitVector:
        """Outcome shift vector v_0 representing deterministic outcome contributions.

        Combined with outcome_matrix M and branch bits r, determines outcome values:

            v = M · r ⊕ v_0

        For deterministic outcomes (where the corresponding row in M is all zeros),
        outcome_shift directly gives the outcome value. For branch coordinates, this
        provides the base value that gets XORed with the linear combination of branch bits.

        Length: outcome_count
        """
        ...

@final
class SymbolicAngle:
    """An opaque handle to a symbolic angle ``alpha`` of a parameterised circuit.

    A symbolic angle is the free parameter of a Pauli exponent ``e^{i alpha P}``. Obtain one from
    :meth:`PhasedOutcomeCompleteSimulation.allocate_symbolic_angle` (or a batch from
    :meth:`PhasedOutcomeCompleteSimulation.allocate_symbolic_angles`) and pass it to
    :meth:`PhasedOutcomeCompleteSimulation.apply_symbolic_pauli_exp`. The handle is opaque: its only
    observable feature is its :attr:`index`, the angle's subscript ``k`` in ``alpha_k``, fixed by the
    order in which angles are allocated. When two circuits are compared with
    :meth:`PhasedOutcomeCompleteSimulation.phased_action`, angles with the same index are required to
    correspond, so describing both circuits in terms of the ``k``-th angle is what makes the
    comparison meaningful -- regardless of how the rest of each circuit is written.

    Handles compare equal only when they identify the same angle in the same simulation.
    Handles from different simulations remain distinct as set members and dictionary keys.
    """

    @property
    def index(self) -> int:
        """The subscript ``k`` identifying this angle as ``alpha_k``, set by allocation order."""
        ...

    def __eq__(self, other: object, /) -> bool: ...
    def __hash__(self) -> int: ...
    def __repr__(self) -> str: ...

@final
class PhasedOutcomeCompleteSimulation:
    """Outcome-complete stabilizer simulation that also tracks the exact global phase.

    This is the global-phase-resolving generalization of
    :class:`OutcomeCompleteSimulation`, implementing Algorithm 4.2 of
    arXiv:2603.24717 ("phased outcome-complete simulation"). Like its phaseless
    counterpart it tracks all ``2^branch_bit_count`` branches simultaneously,
    but the encoded state is maintained with its *exact* global phase rather than
    only up to a global phase. Symbolic-angle expansions also introduce branch bits.
    Public outcome IDs index recorded results rather than independent branch coordinates.
    See :class:`PhasedCircuitAction` for comparison semantics and limitations.

    For a branch-bit assignment ``r`` the encoded state is

        ``i^<p, r> (-1)^<B r + s, r> R|A r>``

    where ``R`` is the phased state encoder, ``A`` the sign matrix, ``B`` the quadratic
    phase matrix, ``p`` the linear ``i``-phase vector, and ``s`` the linear ``-1``-phase
    vector. The scalar prefactor is exposed via :meth:`output_phase_exponent`.

    Examples:
        >>> sim = PhasedOutcomeCompleteSimulation(2)
        >>> sim.apply_unitary(UnitaryOpcode.Hadamard, [0])
        >>> sim.apply_unitary(UnitaryOpcode.ControlledX, [0, 1])
        >>> sim.measure(SparsePauli("X_0"))
        >>> exponent = sim.output_phase_exponent([True])  # zeta_8 exponent for r = (1,)
    """

    def __new__(cls, qubit_count: int = 0) -> "PhasedOutcomeCompleteSimulation":
        """Create a simulation with the specified number of qubits."""
        ...

    @property
    def qubit_count(self) -> int: ...
    @property
    def qubit_capacity(self) -> int: ...
    @property
    def outcome_count(self) -> int: ...
    @property
    def outcome_capacity(self) -> int: ...
    @property
    def random_outcome_count(self) -> int:
        """Deprecated: Use branch_bit_count."""
        ...

    @property
    def random_bit_count(self) -> int:
        """Deprecated: Use branch_bit_count."""
        ...

    @property
    def branch_bit_count(self) -> int: ...
    @property
    def random_outcome_capacity(self) -> int:
        """Deprecated: Use branch_bit_capacity."""
        ...

    @property
    def branch_bit_capacity(self) -> int: ...
    def apply_unitary(
        self, unitary_op: UnitaryOpcode, support: Sequence[int]
    ) -> None: ...
    def apply_pauli_exp(self, observable: SparsePauli) -> None: ...
    def apply_pauli(
        self, observable: SparsePauli, controlled_by: SparsePauli | None = None
    ) -> None: ...
    def apply_conditional_pauli(
        self,
        observable: SparsePauli,
        outcomes: Sequence[int],
        parity: bool = True,
    ) -> None: ...
    def apply_permutation(
        self, permutation: Sequence[int], supported_by: Sequence[int] | None = None
    ) -> None: ...
    def apply_clifford(
        self, clifford: CliffordUnitary, supported_by: Sequence[int] | None = None
    ) -> None:
        """Unsupported on the phased simulator.

        A phaseless :class:`CliffordUnitary` does not determine the exact global phase that this
        simulator tracks. Apply Cliffords through :meth:`apply_unitary`, :meth:`apply_pauli`, or
        :meth:`apply_pauli_exp` instead.

        Raises:
            NotImplementedError: Always.
        """
        ...
    def measure(
        self, observable: SparsePauli, hint: SparsePauli | None = None
    ) -> int: ...
    def allocate_random_bit(self) -> int: ...
    def reserve_qubits(self, new_qubit_capacity: int) -> None: ...
    def reserve_outcomes(
        self, new_outcome_capacity: int, new_random_outcome_capacity: int
    ) -> None: ...
    def is_stabilizer(
        self,
        observable: SparsePauli,
        ignore_sign: bool = False,
        sign_parity: Sequence[int] = ...,  # type: ignore[assignment]
    ) -> bool:
        """Check if an observable is a stabilizer of the current state."""
        ...

    @staticmethod
    def with_capacity(
        num_qubits: int, num_outcomes: int, num_random_outcomes: int
    ) -> "PhasedOutcomeCompleteSimulation":
        """Create simulation with pre-allocated capacity."""
        ...

    @property
    def random_outcome_indicator(self) -> BitVector:
        """Deprecated: Use outcome_introduces_branch_bit."""
        ...

    @property
    def outcome_introduces_branch_bit(self) -> BitVector:
        """Indicator of which outcomes are random (vs deterministic)."""
        ...

    @property
    def clifford(self) -> CliffordUnitary:
        """Clifford unitary encoding the current stabilizer state (global phase discarded)."""
        ...

    @property
    def sign_matrix(self) -> BitMatrix:
        """Sign matrix A mapping branch coordinates to the computational-basis register.

        Shape: (qubit_count, branch_bit_count)
        """
        ...

    @property
    def quadratic_phase_matrix(self) -> BitMatrix:
        """Quadratic phase matrix B contributing the (-1)^<B r, r> factor.

        Shape: (branch_bit_count, branch_bit_count)
        """
        ...

    @property
    def outcome_matrix(self) -> BitMatrix:
        """Outcome matrix M encoding all 2^k measurement branches.

        Shape: (outcome_count, branch_bit_count)
        """
        ...

    @property
    def outcome_shift(self) -> BitVector:
        """Outcome shift vector v_0 representing deterministic outcome contributions.

        Length: outcome_count
        """
        ...

    @property
    def linear_i_phase(self) -> BitVector:
        """Linear i-phase vector p contributing the i^<p, r> factor.

        Length: branch_bit_count
        """
        ...

    @property
    def linear_sign_phase(self) -> BitVector:
        """Linear sign-phase vector s contributing the (-1)^<s, r> factor.

        Length: branch_bit_count
        """
        ...

    def output_phase_exponent(self, random_bits: Sequence[bool]) -> int:
        """Return the zeta_8 = e^{i pi/4} exponent of the scalar prefactor.

        For the given branch-bit assignment ``r`` this is the exponent (modulo 8) of
        the scalar ``i^<p, r> (-1)^<B r + s, r>`` multiplying ``R|A r>`` in the output
        state. The phase of ``R|A r>`` itself is carried by the phased encoder.

        Index ``random_bits`` by independent branch coordinate, not by the outcome id that
        :meth:`measure` returns. The two indices differ after any deterministic outcome,
        and a vector indexed by outcome id gives a wrong exponent without an error.

        Args:
            random_bits: Boolean assignment for each independent branch coordinate (length at least
                ``branch_bit_count``). Entries past ``branch_bit_count`` are ignored.

        Raises:
            ValueError: If ``random_bits`` has fewer than ``branch_bit_count`` entries.
        """
        ...

    def allocate_symbolic_angle(self) -> SymbolicAngle:
        """Allocate a fresh symbolic angle ``alpha``.

        Returns an opaque :class:`SymbolicAngle` handle; pass it to
        :meth:`apply_symbolic_pauli_exp` to apply ``e^{i alpha P}``. Angles are numbered by
        allocation order (the handle's :attr:`SymbolicAngle.index`), and when two circuits are
        compared with :meth:`phased_action` the angle with a given index in one must correspond to
        the same index in the other. To allocate several at once, use
        :meth:`allocate_symbolic_angles`.
        """
        ...

    def allocate_symbolic_angles(self, count: int) -> list[SymbolicAngle]:
        """Allocate ``count`` fresh symbolic angles ``alpha_0, ..., alpha_{count-1}`` at once.

        Returns the :class:`SymbolicAngle` handles in order, so ``angles[k]`` is ``alpha_k``.
        Allocating all of a circuit's angles up front and referring to them by index keeps the
        correspondence between two circuits explicit and independent of how either is otherwise
        written.
        """
        ...

    @property
    def symbolic_angles(self) -> list[SymbolicAngle]:
        """All symbolic angles allocated so far, in order (``angles[k]`` is ``alpha_k``)."""
        ...

    def apply_symbolic_pauli_exp(self, observable: SparsePauli, angle: SymbolicAngle) -> None:
        """Apply a symbolic Pauli exponent ``e^{i alpha P}`` parameterised by ``angle``.

        ``angle`` must be a :class:`SymbolicAngle` obtained from :meth:`allocate_symbolic_angle`
        or :meth:`allocate_symbolic_angles`. This is the high-level way to add a free-angle
        exponent ``e^{i alpha P}`` for an arbitrary Pauli ``P``. Each angle must parameterise
        exactly one exponent. A reused or an unused angle makes :meth:`phased_action` raise a
        ``ValueError``.
        Angles with matching index in two circuits are what make those circuits' exponents
        correspond when their phased actions are compared.

        Raises:
            ValueError: If the handle comes from another simulation, even when its index matches.
        """
        ...

    def phased_action(
        self, input_qubits: Sequence[int], output_qubits: Sequence[int]
    ) -> PhasedCircuitAction:
        """Compute the phased Choi action of the circuit recorded in this simulation.

        Returns a :class:`PhasedCircuitAction` capturing how the circuit acts on every
        input at once, including the exact relative phases between measurement branches.
        This is the global-phase-resolving counterpart of the (phaseless) circuit action
        used to compare stabilizer circuits.

        Before calling this, the Choi state must already be prepared: entangle each
        ``input_qubits[k]`` with a fresh reference qubit via
        ``UnitaryOpcode.PrepareBell`` and then apply the circuit to the system qubits
        only. The reference qubit for ``input_qubits[k]`` is ``system_qubit_count + k``,
        where ``system_qubit_count`` is one past the largest index in ``input_qubits`` or
        ``output_qubits`` (so for ``n`` system qubits ``0..n`` the references are
        ``n..2n``).

        Symbolic angles (allocated with :meth:`allocate_symbolic_angle`) are matched
        one-to-one by index between the two compared actions. Measurement randomness is
        not marginalized over. The comparison holds at each physical outcome, and it
        ignores an extra true-random record only when that record uniformly refines the
        same outcome operation (see :meth:`PhasedCircuitAction.is_equivalent`).

        Args:
            input_qubits: System qubits entangled with reference qubits.
            output_qubits: System qubits carrying the circuit's output.

        Raises:
            ValueError: If ``input_qubits`` or ``output_qubits`` names a qubit twice, if
                the simulation has fewer than ``system_qubit_count + len(input_qubits)``
                qubits, if the non-output system qubits remain entangled with the rest of
                the state, if auxiliary separation fails, or if a symbolic angle
                parameterises no exponent or more than one.
                The message names a symbolic angle by its :attr:`SymbolicAngle.index`.
        """
        ...

@final
class PhasedCircuitAction:
    """The action of a circuit on every input, with relative branch phases.

    Produced by :meth:`PhasedOutcomeCompleteSimulation.phased_action`. Two actions are
    compared up to an angle-independent phase within each physical-outcome sector.
    Relative phases between virtual assignments in that sector are retained, so circuits
    that act identically on the Pauli group but differ by a
    branch-dependent phase (for example ``e^{i a Z}`` versus ``e^{-i a Z}``, whose
    conditioned Paulis ``+Z`` and ``-Z`` share a symplectic action) are distinguished.

    Symbolic angles are matched one-to-one by index between the two compared actions, while
    only uniform redundant true-random records are ignored.
    Encoder phases use a common unsigned stabilizer frame, including under record flips.
    Dense branch-vector tests cover this comparison. They are not a proof of soundness or
    completeness. The default correspondence does not search all possible outcome relabelings.
    """

    @property
    def choi_state_stabilizers(self) -> list[SparsePauli]:
        """Canonical stabilizers of the circuit's Choi state."""
        ...

    def is_equivalent(self, other: PhasedCircuitAction) -> bool:
        """Whether the actions agree under the default angle and outcome correspondence.

        At each physical outcome, Kraus operators must agree for every angle value up to
        an angle-independent phase. Symbolic angles match one-to-one by allocation index.
        Extra true-random records are ignored only when they uniformly refine the same
        outcome operation, with angle-independent weights. Outcomes with angle-dependent
        proportionality factors are not merged.

        Dense branch-vector tests cover this comparison. They are not a proof of soundness or
        completeness. The default correspondence does not search all possible outcome relabelings.
        """
        ...

    def is_equivalent_up_to_signs(self, other: PhasedCircuitAction) -> bool:
        """Whether two circuits agree on their stabilizer action, ignoring all phases.

        This is the phaseless comparison; use :meth:`is_equivalent` to additionally
        require the relative branch phases to match.
        """
        ...

    def is_equivalent_with_global_phase(self, other: PhasedCircuitAction) -> bool:
        """Whether two circuits are equivalent including the recorded global phase.

        Like :meth:`is_equivalent`, but additionally requires the ``zeta8`` phases
        (see :attr:`global_phase`) to match, distinguishing operators that differ by an
        overall phase such as ``Co`` and ``-Co``.

        Read this against the convention described on :attr:`global_phase`. Two circuits
        that apply the same operator to the outputs are reported as different when they
        leave a discarded auxiliary qubit in different states. Use this only when both
        actions are built the same way.
        """
        ...

    @property
    def global_phase(self) -> int:
        """Global ``zeta8`` phase of the Choi-state encoder, as an exponent in ``0..8``.

        The value is fixed by the canonical marginal-encoder convention, not by the operator
        alone, so it is a reference point rather than an absolute quantity. The identity
        circuit gives ``2``, not ``0``, and the value also depends on the state a discarded
        auxiliary qubit is left in. Differences are meaningful when both actions are built
        the same way: ``XZ`` and ``Y`` differ by ``6``, the factor ``-i`` relating them.
        """
        ...

@final
class OutcomeFreeSimulation:
    """Stabilizer simulation without tracking specific measurement outcomes.

    This simulator tracks the quantum state evolution through measurements without
    committing to specific outcome values. Measurements update the stabilizer state
    modulo Paulis, but outcomes remain unspecified, permitting the fastest simulation.

    The state is represented purely by a Clifford unitary (modulo Paulis) that gets
    updated after each measurement without branching or recording outcome values.

    Use Cases:
    - **Circuit validation**: Verify stabilizer evolution, up to signs

    Performance:
    - Time: O(n_gates × n_qubits²)
    - Space: O(n_qubits²)
    - Most lightweight: No sign tracking overhead

    Examples:
        >>> sim = OutcomeFreeSimulation(3)
        >>> sim.apply_unitary(UnitaryOpcode.Hadamard, [0])
        >>> sim.apply_unitary(UnitaryOpcode.ControlledX, [0, 1])
        >>> sim.measure(SparsePauli("Z_0"))
        >>> # Query stabilizers without caring about the outcome value
        >>> sim.is_stabilizer(SparsePauli("Z_0"))
        True
    """

    def __new__(cls, qubit_count: int = 0) -> "OutcomeFreeSimulation":
        """Create a simulation with the specified number of qubits."""
        ...

    @property
    def qubit_count(self) -> int: ...
    @property
    def qubit_capacity(self) -> int: ...
    @property
    def outcome_count(self) -> int: ...
    @property
    def outcome_capacity(self) -> int: ...
    @property
    def random_outcome_count(self) -> int:
        """Deprecated: Use branch_bit_count."""
        ...

    @property
    def random_bit_count(self) -> int:
        """Deprecated: Use branch_bit_count."""
        ...

    @property
    def branch_bit_count(self) -> int: ...
    @property
    def random_outcome_capacity(self) -> int:
        """Deprecated: Use branch_bit_capacity."""
        ...

    @property
    def branch_bit_capacity(self) -> int: ...
    def apply_unitary(
        self, unitary_op: UnitaryOpcode, support: Sequence[int]
    ) -> None: ...
    def apply_pauli_exp(self, observable: SparsePauli) -> None: ...
    def apply_pauli(
        self, observable: SparsePauli, controlled_by: SparsePauli | None = None
    ) -> None: ...
    def apply_conditional_pauli(
        self,
        observable: SparsePauli,
        outcomes: Sequence[int],
        parity: bool = True,
    ) -> None: ...
    def apply_permutation(
        self, permutation: Sequence[int], supported_by: Sequence[int] | None = None
    ) -> None: ...
    def apply_clifford(
        self, clifford: CliffordUnitary, supported_by: Sequence[int] | None = None
    ) -> None: ...
    def measure(
        self, observable: SparsePauli, hint: SparsePauli | None = None
    ) -> int: ...
    def allocate_random_bit(self) -> int: ...
    def reserve_qubits(self, new_qubit_capacity: int) -> None: ...
    def reserve_outcomes(
        self, new_outcome_capacity: int, new_random_outcome_capacity: int
    ) -> None: ...
    def is_stabilizer(
        self,
        observable: SparsePauli,
        ignore_sign: bool = False,
        sign_parity: Sequence[int] = ...,  # type: ignore[assignment]
    ) -> bool:
        """Check if an observable is a stabilizer of the current state.

        Args:
            observable: Pauli to check.
            ignore_sign: If True, check if ±observable is a stabilizer.
            sign_parity: Ignored in outcome-free mode.

        Returns:
            True if observable stabilizes the state (modulo Pauli operators).
        """
        ...

    @staticmethod
    def with_capacity(
        num_qubits: int, num_outcomes: int, num_random_outcomes: int
    ) -> "OutcomeFreeSimulation":
        """Create simulation with pre-allocated capacity.

        Args:
            num_qubits: Initial number of active qubits and qubit capacity.
            num_outcomes: Initial outcome capacity.
            num_random_outcomes: Initial branch coordinate capacity.

        Returns:
            New simulation with reserved capacity to avoid reallocations.
        """
        ...

    @property
    def random_outcome_indicator(self) -> BitVector:
        """Deprecated: Use outcome_introduces_branch_bit."""
        ...

    @property
    def outcome_introduces_branch_bit(self) -> BitVector:
        """Indicator of which outcomes are random (vs deterministic)."""
        ...

    @property
    def clifford(self) -> CliffordUnitary:
        """Clifford unitary encoding the current stabilizer state (modulo Paulis)."""
        ...

@final
class OutcomeSpecificSimulation:
    """Traditional stabilizer simulation with random measurement outcomes.

    This simulator draws random measurement outcomes as needed during simulation,
    representing a single execution path through the quantum circuit. Each measurement
    with a random outcome is sampled and recorded, allowing adaptive circuits and
    noise injection based on concrete outcome values.

    Use Cases:
    - **Monte Carlo sampling**: Run many independent shots to estimate error rates
    - **Adaptive circuits**: Runtime measurement outcomes determine subsequent gates
    - **Dynamic noise injection**: Insert novel noise models based on circuit state
    - **Debugging circuits**: Trace specific execution paths with concrete outcomes

    Performance:
    - Complexity: O(n_gates × n_qubits²) worst-case per shot
    - Best for: Few shots or adaptive circuits where next gates depend on outcomes
    - Compared to OutcomeComplete: More efficient when shots << branch_count
    - Space: O(n_qubits² + n_measurements)

    Examples:
        >>> # Run multiple shots to collect outcome statistics
        >>> for _ in range(10):
        ...     sim = OutcomeSpecificSimulation(2)
        ...     sim.apply_unitary(UnitaryOpcode.Hadamard, [0])
        ...     sim.apply_unitary(UnitaryOpcode.ControlledX, [0, 1])
        ...     sim.measure(SparsePauli("Z_0"))
        ...     value = sim.outcome_vector[0]  # Access concrete outcome
    """

    def __new__(cls, qubit_count: int = 0) -> "OutcomeSpecificSimulation":
        """Create a simulation with the specified number of qubits."""
        ...

    @property
    def qubit_count(self) -> int: ...
    @property
    def qubit_capacity(self) -> int: ...
    @property
    def outcome_count(self) -> int: ...
    @property
    def outcome_capacity(self) -> int: ...
    @property
    def random_outcome_count(self) -> int:
        """Deprecated: Use branch_bit_count."""
        ...

    @property
    def random_bit_count(self) -> int:
        """Deprecated: Use branch_bit_count."""
        ...

    @property
    def branch_bit_count(self) -> int: ...
    @property
    def random_outcome_capacity(self) -> int:
        """Deprecated: Use branch_bit_capacity."""
        ...

    @property
    def branch_bit_capacity(self) -> int: ...
    def apply_unitary(
        self, unitary_op: UnitaryOpcode, support: Sequence[int]
    ) -> None: ...
    def apply_pauli_exp(self, observable: SparsePauli) -> None: ...
    def apply_pauli(
        self, observable: SparsePauli, controlled_by: SparsePauli | None = None
    ) -> None: ...
    def apply_conditional_pauli(
        self,
        observable: SparsePauli,
        outcomes: Sequence[int],
        parity: bool = True,
    ) -> None: ...
    def apply_permutation(
        self, permutation: Sequence[int], supported_by: Sequence[int] | None = None
    ) -> None: ...
    def apply_clifford(
        self, clifford: CliffordUnitary, supported_by: Sequence[int] | None = None
    ) -> None: ...
    def measure(
        self, observable: SparsePauli, hint: SparsePauli | None = None
    ) -> int: ...
    def allocate_random_bit(self) -> int: ...
    def reserve_qubits(self, new_qubit_capacity: int) -> None: ...
    def reserve_outcomes(
        self, new_outcome_capacity: int, new_random_outcome_capacity: int
    ) -> None: ...
    def is_stabilizer(
        self,
        observable: SparsePauli,
        ignore_sign: bool = False,
        sign_parity: Sequence[int] = ...,  # type: ignore[assignment]
    ) -> bool:
        """Check if an observable is a stabilizer of the current state.

        Args:
            observable: Pauli to check.
            ignore_sign: If True, check if ±observable is a stabilizer.
            sign_parity: Outcome indices whose XOR gives the expected
                minus-sign bit.

        Returns:
            True if observable stabilizes the state.
        """
        ...

    @staticmethod
    def with_capacity(
        num_qubits: int, num_outcomes: int, num_random_outcomes: int
    ) -> "OutcomeSpecificSimulation":
        """Create simulation with pre-allocated capacity.

        Args:
            num_qubits: Initial number of active qubits and qubit capacity.
            num_outcomes: Initial outcome capacity.
            num_random_outcomes: Initial branch coordinate capacity.

        Returns:
            New simulation with reserved capacity to avoid reallocations.
        """
        ...

    @staticmethod
    def with_zero_outcomes(num_qubits: int) -> "OutcomeSpecificSimulation":
        """Deprecated: Use with_zero_samples."""
        ...

    @staticmethod
    def new_with_seeded_random_outcomes(
        num_qubits: int, seed: int = 0
    ) -> "OutcomeSpecificSimulation":
        """Deprecated: Use with_seeded_random_samples."""
        ...

    @staticmethod
    def with_zero_samples(num_qubits: int) -> "OutcomeSpecificSimulation":
        """Create a simulation whose sample source always returns zero.

        Deterministic measurements still return their actual outcomes.

        Args:
            num_qubits: Number of qubits.

        Returns:
            New simulation with zero samples. Deterministic outcomes can still be one.
        """
        ...

    @staticmethod
    def with_seeded_random_samples(
        num_qubits: int, seed: int = 0
    ) -> "OutcomeSpecificSimulation":
        """Create simulation with seeded random outcome generation.

        Args:
            num_qubits: Number of qubits.
            seed: Random seed for reproducible outcome generation.

        Returns:
            New simulation with seeded random samples.
        """
        ...

    @staticmethod
    def with_random_samples(num_qubits: int) -> "OutcomeSpecificSimulation":
        """Create a simulation with random samples."""
        ...

    @property
    def random_outcome_indicator(self) -> BitVector:
        """Deprecated: Use outcome_introduces_branch_bit."""
        ...

    @property
    def outcome_introduces_branch_bit(self) -> BitVector:
        """Indicator of which outcomes are random (vs deterministic)."""
        ...

    @property
    def clifford(self) -> CliffordUnitary:
        """Clifford unitary encoding the current stabilizer state."""
        ...

    @property
    def outcome_vector(self) -> BitVector:
        """Concrete measurement outcome values for this trajectory."""
        ...

@final
class OutcomeCondition:
    """Condition for applying noise based on measurement outcomes.

    Specifies that noise should only be applied when a particular parity of
    measurement outcomes is satisfied.

    Args:
        outcomes: Indices of measurement outcomes to check.
        parity: If True, apply when XOR of outcomes is 1 (odd); if False, when 0 (even).

    Examples:
        >>> # Apply noise only when outcome 0 XOR outcome 1 = 1
        >>> condition = OutcomeCondition([0, 1], parity=True)
    """

    def __new__(
        cls, outcomes: Sequence[int], parity: bool = True
    ) -> "OutcomeCondition":
        """Create a new OutcomeCondition.

        Args:
            outcomes: Indices of measurement outcomes to check.
            parity: If True, apply when XOR of outcomes is 1; if False, when 0.
        """
        ...

    @property
    def outcomes(self) -> list[int]:
        """Measurement outcome indices to check."""
        ...

    @property
    def parity(self) -> bool:
        """Target parity: True for odd (1), False for even (0)."""
        ...

    def __repr__(self) -> str: ...

@final
class PauliDistribution:
    """Probability distribution over Pauli operators.

    Defines a random variable P taking values in a set of Pauli operators {P_i}
    with probabilities {q_i}, where sum(q_i) = 1.

    While typically used to describe the error term of a noisy channel (the
    distribution of a PauliFault), this type itself is strictly a distribution
    definition. It does not encode the probability of the channel acting.

    Variants:
    - **Single**: Distribution with a single element (q_0 = 1)
    - **Depolarizing**: Uniform over all 4^n - 1 non-identity Paulis on n qubits
    - **Uniform**: Uniform over an explicit list of Paulis
    - **Weighted**: Arbitrary distribution defined by (P_i, q_i) pairs

    Examples:
        >>> # Single deterministic Pauli
        >>> dist = PauliDistribution.single(SparsePauli("X0"))
        >>>
        >>> # Depolarizing noise on qubits 0 and 1
        >>> dist = PauliDistribution.depolarizing([0, 1])
        >>>
        >>> # Custom weighted distribution
        >>> dist = PauliDistribution.weighted([(SparsePauli("X0"), 0.9), (SparsePauli("Z0"), 0.1)])
    """

    @staticmethod
    def depolarizing(qubits: Sequence[int]) -> "PauliDistribution":
        """Uniform over all non-identity Paulis on the given qubits.

        Samples uniformly from all 4^n - 1 non-identity Pauli operators on n qubits.
        Uses fast bit sampling: O(1) space, O(k) time for k qubits.

        Args:
            qubits: Qubit indices for the depolarizing noise.

        Returns:
            Distribution over all non-identity Paulis on these qubits.
        """
        ...

    @staticmethod
    def single(pauli: SparsePauli) -> "PauliDistribution":
        """Single deterministic Pauli (no randomness).

        Args:
            pauli: The deterministic Pauli operator.

        Returns:
            Distribution that always returns this Pauli.
        """
        ...

    @staticmethod
    def uniform(paulis: Sequence[SparsePauli]) -> "PauliDistribution":
        """Uniform distribution over an explicit list of Paulis.

        Args:
            paulis: List of Pauli operators to sample uniformly from.

        Returns:
            Distribution with equal probability for each Pauli.
        """
        ...

    @staticmethod
    def weighted(pairs: Sequence[tuple[SparsePauli, float]]) -> "PauliDistribution":
        """Weighted distribution from (Pauli, weight) pairs.

        Weights are normalized to sum to 1. For a valid probability
        distribution, callers must provide finite, non-negative weights with a
        positive finite total. Only positivity of the total is checked.

        Args:
            pairs: Sequence of (Pauli, weight) tuples.

        Returns:
            Distribution with specified relative probabilities.

        Raises:
            pyo3_runtime.PanicException: If the total weight is not positive.
        """
        ...

    @property
    def elements(self) -> list[tuple[SparsePauli, float]]:
        """All elements as (SparsePauli, probability) pairs.

        For depolarizing noise, this enumerates all 4^n - 1 non-identity Paulis
        with uniform probabilities. May be expensive for large n.
        """
        ...

    def __repr__(self) -> str: ...

@final
class PauliFault:
    """Fault specification describing a noise source.

    A fault combines:
    - A probability that an error occurs
    - A distribution over Pauli operators given that an error occurred
    - Optional correlation ID for modeling correlated errors across space/time
    - Optional condition based on measurement outcomes

    The overall effect is: with probability p, sample a Pauli from the distribution
    and apply it (subject to the optional condition).

    Correlated Faults (correlation_id):
        Each PauliFault with the same correlation_id uses a random number
        generator initialized with the same seed. This couples trigger
        locations when probabilities and conditional execution match. It
        couples sampled positions only when the distributions consume and map
        random values identically, such as same-size uniform distributions or
        weighted distributions with identical CDFs.

        This is primarily intended for **time-like correlations**: modeling the same noise source
        affecting a qubit at different points in time. For example, a qubit experiencing a
        slow drift that causes correlated errors at multiple gate locations in the circuit.

        Note: For space-like correlations (e.g., crosstalk affecting multiple qubits
        simultaneously), use a single PauliFault with a distribution over multi-qubit Paulis
        rather than correlation_id.

        Equal distribution size alone does not guarantee the same sampled
        position for weighted distributions with different CDFs. The Python
        API does not validate these coupling requirements.

        Example:
            >>> # Time-correlated noise: qubit 0 experiences same error type early and late
            >>> dist = PauliDistribution.uniform([SparsePauli("X0"), SparsePauli("Z0")])
            >>> fault_early = PauliFault(0.02, dist, correlation_id=1)
            >>> # ... gates in between ...
            >>> fault_late = PauliFault(0.02, dist, correlation_id=1)
            >>> # Both sample X or both sample Z in each shot

    Conditional Faults (condition):
        When a condition is specified, the fault is only active if the condition is satisfied
        (i.e., the XOR of specified measurement outcomes matches the required parity):

        - If condition is **false**: fault is suppressed (probability = 0)
        - If condition is **true**: fault occurs with the specified probability

        This enables modeling of outcome-dependent errors.

        Example:
            >>> # Apply Z error only when measurements 0 XOR 1 = 1 (odd parity)
            >>> condition = OutcomeCondition([0, 1], parity=True)
            >>> fault = PauliFault(0.05, PauliDistribution.single(SparsePauli("Z0")), condition=condition)

    Examples:
        >>> # Simple depolarizing noise with 1% error rate
        >>> fault = PauliFault.depolarizing(0.01, [0, 1])
        >>>
        >>> # Custom fault with correlation
        >>> dist = PauliDistribution.single(SparsePauli("X0"))
        >>> fault = PauliFault(0.05, dist, correlation_id=1)
        >>>
        >>> # Conditional fault based on measurement outcomes
        >>> condition = OutcomeCondition([0, 1], parity=True)
        >>> fault = PauliFault(0.1, dist, condition=condition)
    """

    def __new__(
        cls,
        probability: float,
        distribution: PauliDistribution,
        correlation_id: int | None = None,
        condition: OutcomeCondition | None = None,
    ) -> "PauliFault":
        """Create a fault specification.

        Args:
            probability: Probability that a fault occurs (0.0 to 1.0).
            distribution: Distribution over Paulis given a fault.
            correlation_id: Optional ID that selects a shared deterministic
                random stream. Exact trigger and sample coupling requires
                matching probabilities, conditional execution, and
                distribution sampling behavior.
            condition: Optional condition on measurement outcomes. If specified, the fault
                only occurs when the XOR of the specified outcomes matches the parity.
        """
        ...

    @staticmethod
    def depolarizing(probability: float, qubits: Sequence[int]) -> "PauliFault":
        """Create depolarizing noise on the given qubits.

        Convenience method for uniform noise over all non-identity Paulis.

        Args:
            probability: Probability of a Pauli error (0.0 to 1.0).
            qubits: Qubit indices affected by the noise.

        Returns:
            Fault with depolarizing distribution on these qubits.
        """
        ...

    @property
    def probability(self) -> float:
        """Probability that a fault occurs."""
        ...

    @property
    def distribution(self) -> PauliDistribution:
        """Distribution over Paulis given that a fault occurred."""
        ...

    @property
    def correlation_id(self) -> int | None:
        """Correlation ID for time-correlated faults.

        Faults sharing the same correlation_id use random number generators
        initialized with the same seed. Primarily used to model time-like
        correlations: the same noise source affecting a location at multiple
        points in the circuit (e.g., slow drifts, memory errors).

        Returns None if the fault is uncorrelated (independent from all other faults).
        """
        ...

    @property
    def condition(self) -> OutcomeCondition | None:
        """Optional condition based on measurement outcomes.

        When present, the fault is only active when the condition is satisfied (i.e.,
        the XOR of the specified measurement outcomes equals the target parity).
        If the condition is false, the fault is suppressed (acts as if probability=0).
        If the condition is true, the fault occurs with its specified probability.

        Returns None if the fault is unconditional (always active).
        """
        ...

    def __repr__(self) -> str: ...

@final
class FaultySimulation:
    """Noisy stabilizer simulation using frame-based error propagation.

    This simulator combines noiseless outcome sampling (OutcomeCompleteSimulation)
    with efficient frame-based error propagation. Noise is represented as Pauli
    errors that propagate through Clifford gates, enabling O(n_gates × n_qubits²)
    complexity for multi-shot noisy simulation.

    Rather than tracking full noisy quantum states, errors are represented as Pauli
    frames that commute through gates. This allows efficient simulation of realistic
    noise models while maintaining the O(n²) scaling of stabilizer simulation.

    Use Cases:
    - **Logical error rates**: Estimate logical error rates via Monte Carlo sampling
    - **Noise characterization**: Study error propagation under different noise models
    - **Decoder validation**: Test decoder performance with realistic noise

    Performance:
    - Complexity: O(n_gates × n_qubits²) worst-case, same as noiseless simulators
    - Frame propagation: Tracks Pauli errors through gates efficiently
    - Sampling cost: O(shots × (n_gates × n_qubits + n_measurements × branch_count)) total
    - Space: O(n_qubits² + n_measurements² + shots × n_measurements)

    Noise Models:
    Supports various noise distributions via PauliFault:
    - Single Pauli errors: PauliDistribution.single()
    - Depolarizing noise: PauliFault.depolarizing()
    - Weighted distributions: PauliDistribution.weighted()
    - Conditional errors: Based on measurement outcomes
    - Correlated errors: Via correlation IDs

    Examples:
        >>> sim = FaultySimulation()
        >>> sim.apply_unitary(UnitaryOpcode.Hadamard, [0])
        >>> sim.apply_fault(PauliFault.depolarizing(0.01, [0]))
        >>> sim.apply_unitary(UnitaryOpcode.ControlledX, [0, 1])
        >>> sim.apply_fault(PauliFault.depolarizing(0.01, [0, 1]))
        >>> sim.measure(SparsePauli("Z_0"))
        >>> sim.measure(SparsePauli("Z_1"))
        >>> outcomes = sim.sample(100)  # Sample 100 noisy shots
        >>> outcomes.shape
        (100, 2)
    """

    def __new__(
        cls,
        qubit_count: int | None = None,
        outcome_count: int | None = None,
        instruction_count: int | None = None,
    ) -> "FaultySimulation":
        """Create a new simulation.

        Args:
            qubit_count: Expected number of qubits. Supplying this enables
                capacity pre-allocation.
            outcome_count: Expected number of measurement outcomes. Ignored
                when ``qubit_count`` is ``None``.
            instruction_count: Expected number of instructions. Ignored when
                ``qubit_count`` is ``None``.

        Pre-allocating capacity can improve performance for large circuits.
        """
        ...

    # Properties
    @property
    def qubit_count(self) -> int:
        """Current number of qubits in use."""
        ...

    @property
    def outcome_count(self) -> int:
        """Number of measurement outcomes recorded."""
        ...

    @property
    def fault_count(self) -> int:
        """Number of fault (noise) instructions in the circuit."""
        ...

    # Gate methods (StabilizerSimulation protocol)
    def apply_unitary(self, opcode: UnitaryOpcode, qubits: Sequence[int]) -> None: ...
    def apply_clifford(
        self, clifford: CliffordUnitary, qubits: Sequence[int] | None = None
    ) -> None: ...
    def apply_pauli(
        self, pauli: SparsePauli, controlled_by: SparsePauli | None = None
    ) -> None: ...
    def apply_pauli_exp(self, pauli: SparsePauli) -> None: ...
    def apply_permutation(
        self, permutation: Sequence[int], qubits: Sequence[int] | None = None
    ) -> None: ...
    def apply_conditional_pauli(
        self, pauli: SparsePauli, outcomes: Sequence[int], parity: bool = True
    ) -> None: ...
    def measure(self, observable: SparsePauli, hint: SparsePauli | None = None) -> int:
        """Measure an observable, returning the outcome index."""
        ...

    def allocate_random_bit(self) -> int:
        """Allocate a random bit, returning the outcome index."""
        ...

    # Noise methods
    def apply_fault(self, fault: PauliFault) -> None:
        """Add a fault (noise) instruction to the circuit.

        Args:
            fault: Fault specification describing the noise to apply.
        """
        ...

    # Sampling
    def sample(self, shots: int, seed: int | None = None) -> BitMatrix:
        """Sample noisy measurement outcomes.

        Args:
            shots: Number of independent samples to generate.
            seed: Optional random seed for reproducibility.

        Returns:
            BitMatrix with shape (shots, outcome_count) containing measurement outcomes.
            The result is row-major.  Each shot corresponds to a row.
        """
        ...

    def __repr__(self) -> str: ...

@final
class FramePropagator:
    """Heisenberg-picture batched Pauli error frame propagator.

    Tracks Pauli errors injected at arbitrary points in a circuit across many
    shots in parallel. Internally maintains ``(qubit_count x shot_count)`` X
    and Z bit matrices and an ``(outcome_count x shot_count)`` matrix of
    outcome deltas (per-shot XOR against the noiseless trajectory).

    Workflow:
        1. Construct with the qubit, outcome and shot capacities of your
           circuit.
        2. Walk the circuit: at the desired locations call
           :meth:`inject_pauli` to inject a fault for one shot.
        3. Apply gates via the simulation-style methods and record
           measurements via :meth:`measure`.
        4. Read :attr:`outcome_deltas` to get the per-shot outcome flips
           relative to the noiseless trajectory.

    Pauli gates are no-ops in frame propagation (they commute through Pauli
    errors up to a phase). The ``parity`` argument of
    :meth:`apply_conditional_pauli` is accepted for API compatibility but
    ignored: only the *delta* of the condition matters when propagating
    error frames.
    """

    def __new__(cls, qubit_count: int, outcome_count: int, shot_count: int) -> "FramePropagator":
        """Create a new propagator.

        Args:
            qubit_count: Number of qubits to track.
            outcome_count: Number of measurement outcomes the circuit will produce.
            shot_count: Number of independent shots to run in parallel.
        """
        ...

    @property
    def qubit_count(self) -> int: ...
    @property
    def outcome_count(self) -> int: ...
    @property
    def shot_count(self) -> int: ...

    def apply_unitary(self, opcode: UnitaryOpcode, qubits: Sequence[int]) -> None: ...
    def apply_clifford(
        self, clifford: CliffordUnitary, qubits: Sequence[int] | None = None
    ) -> None: ...
    def apply_pauli(
        self, pauli: SparsePauli, controlled_by: SparsePauli | None = None
    ) -> None: ...
    def apply_pauli_exp(self, pauli: SparsePauli) -> None: ...
    def apply_permutation(
        self, permutation: Sequence[int], qubits: Sequence[int] | None = None
    ) -> None: ...
    def apply_conditional_pauli(
        self, pauli: SparsePauli, outcomes: Sequence[int], parity: bool = True
    ) -> None: ...
    def measure(self, observable: SparsePauli, hint: SparsePauli | None = None) -> int: ...
    def allocate_random_bit(self) -> int: ...

    def inject_pauli(self, shot: int, pauli: SparsePauli) -> None:
        """Inject a Pauli error into the frame for a specific shot.

        Args:
            shot: Index of the shot, ``0 <= shot < shot_count``.
            pauli: Sparse Pauli error to XOR into the frame.

        Raises:
            IndexError: if ``shot`` is out of range, or ``pauli`` acts on a
                qubit beyond ``qubit_count``.
        """
        ...

    def inject_outcome_flip(self, shot: int, outcome: int) -> None:
        """XOR a recorded outcome delta without changing qubit frames.

        Call immediately after recording the outcome, before downstream operations
        consume it. This does not recompute earlier gates. Injecting twice cancels.
        Works for both measured and allocated outcomes, with no additional qubits.

        Args:
            shot: Shot index, ``0 <= shot < shot_count``.
            outcome: Recorded outcome id, ``0 <= outcome < outcome_count``.

        Raises:
            IndexError: if the shot is out of range or the outcome is not yet recorded.
        """
        ...

    def reset_qubit(self, qubit: int) -> None:
        """Reset a qubit, clearing its accumulated error frame across all shots.

        Args:
            qubit: Index of the qubit, ``0 <= qubit < qubit_count``.

        Raises:
            IndexError: if ``qubit`` is out of range.
        """
        ...

    @property
    def outcome_deltas(self) -> BitMatrix:
        """Outcome delta matrix of shape ``(outcome_count, shot_count)``.

        Bit ``(o, s)`` is true iff outcome ``o`` in shot ``s`` differs from
        the noiseless trajectory.
        """
        ...

    def __repr__(self) -> str: ...
