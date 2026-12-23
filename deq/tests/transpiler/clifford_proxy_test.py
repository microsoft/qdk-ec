"""Analysis of ``@CLIFFORD_PROXY`` rotations; ``tests/cli/test_clifford_proxy_sampling.py`` checks their outcomes."""

import itertools
import random
import re

import pytest

from deq.circuit.parser import parse
from deq.cli.strip_tags import strip_jit_library
from deq.transpiler.jit_annotate import annotate
from deq.transpiler.jit_library_builder import build_jit_library
from deq.transpiler.clifford_proxy import _gauss_sum_sign

TRIVIAL_CODE = "CODE Trivial [[1,1,1]] { LOGICAL X0 Z0 }"
PAIR_CODE = "CODE Pair [[2,2,1]] { LOGICAL X0 Z0 LOGICAL X1 Z1 }"


def build(*body: str, definitions: str = ""):
    source = "\n".join([definitions, "GADGET G {", *body, "}"])
    return build_jit_library(parse(source)).gadget_types[0]


def inverted_rotations(error) -> list[int]:
    metadata = error.base.metadata
    return [int(site) for site in metadata["inverted_rotations"]] if "inverted_rotations" in metadata else []


def noiseless_frame(gadget) -> set[int]:
    return set(gadget.base.correction_propagation.i)


def test_proxy_keeps_the_check_and_errors_list_the_rotations_they_invert() -> None:
    gadget = build(
        "RX 0", "@CLIFFORD_PROXY T 0", "X_ERROR(0.1) 0", "@CLIFFORD_PROXY T_DAG 0", "Z_ERROR(0.2) 0", "MX 0"
    )
    assert len(gadget.finished_checks) == 1
    x_error, z_error = gadget.errors
    assert list(x_error.finished_checks) == list(z_error.finished_checks) == [0]
    assert inverted_rotations(x_error) == [1]
    assert inverted_rotations(z_error) == []
    assert "inverted_rotations" not in z_error.base.metadata
    axes = gadget.base.metadata["proxy_rotations"]
    assert [list(axis["finished"]) for axis in axes] == [[0], [0]]
    assert list(axes[0]["branches"]) == list(axes[1]["branches"]) != []
    assert [axis["parity"] for axis in axes] == [False, True]
    assert "proxy_output" not in gadget.base.metadata


def test_unmarked_rotations_still_drop_the_check() -> None:
    gadget = build("RX 0", "T 0", "T_DAG 0", "MX 0")
    assert not gadget.finished_checks
    assert "proxy_rotations" not in gadget.base.metadata


def test_error_that_only_inverts_rotations_is_kept() -> None:
    gadget = build("RX 0", "X_ERROR(0.1) 0", "@CLIFFORD_PROXY T 0", "@CLIFFORD_PROXY T_DAG 0", "MX 0")
    [error] = gadget.errors
    assert not error.finished_checks
    assert inverted_rotations(error) == [0, 1]


def test_measurement_error_inverts_rotations_through_feedback() -> None:
    gadget = build("RX 0", "R 1", "M(0.2) 1", "@CLIFFORD_PROXY T 0", "CX rec[-1] 0", "@CLIFFORD_PROXY T_DAG 0", "MX 0")
    [error] = gadget.errors
    assert list(error.finished_checks) == [0, 1]
    assert inverted_rotations(error) == [1]


def test_each_target_and_product_is_one_rotation() -> None:
    gadget = build(
        "RX 0 1 2", "@CLIFFORD_PROXY T 0 2", "@CLIFFORD_PROXY TPP Z0*Z1 !Z1*Z2", "X_ERROR(0.1) 1",
        "@CLIFFORD_PROXY TPP_DAG Z0*Z1 !Z1*Z2", "@CLIFFORD_PROXY T_DAG 0 2", "MX 0 1 2",
    )
    assert len(gadget.base.metadata["proxy_rotations"]) == 8
    [error] = gadget.errors
    assert inverted_rotations(error) == [4, 5]


@pytest.mark.parametrize(("count", "flipped"), [(4, True), (8, False)])
def test_checks_have_their_native_parity(count: int, flipped: bool) -> None:
    """``T**4 = Z`` flips the check that ``S**4 = I`` keeps."""
    [check] = build("RX 0", *["@CLIFFORD_PROXY T 0"] * count, "MX 0").finished_checks
    assert check.base.naturally_flipped is flipped


@pytest.mark.parametrize(
    ("body", "definitions", "message"),
    [
        (["RX 0", "@CLIFFORD_PROXY T 0", "MY 0"], "", "CHECK m0 is random without noise"),
        (["RX 0", *["@CLIFFORD_PROXY T 0"] * 2, "MX 0"], "", "CHECK m0 is random without noise"),
        (["RX 0", "@CLIFFORD_PROXY T 0", "MX 0", "READOUT rec[-1]"], "", "READOUT #0 is random without noise"),
        (["RX 0", "@CLIFFORD_PROXY T 0", "H 0", "@CLIFFORD_PROXY T 0", "M 0"], "", "must commute"),
        (["RX 0", "@CLIFFORD_PROXY T 0", "T_DAG 0", "MX 0"], "", "'T_DAG 0' is unmarked"),
        (["INPUT Trivial 0", "@CLIFFORD_PROXY T 0", "OUTPUT Trivial 0"], TRIVIAL_CODE, "INPUT ports"),
        (["RX 0 1", "@CLIFFORD_PROXY T 0", "OUTPUT Pair 0 1"], PAIR_CODE, "at most one OUTPUT port"),
        (["RX 0 1", "@CLIFFORD_PROXY T 0", "OUTPUT Trivial 0", "OUTPUT Trivial 1"], TRIVIAL_CODE, "at most one OUTPUT"),
        (["R 0", "@CLIFFORD_PROXY T 0", "OUTPUT Trivial 0"], TRIVIAL_CODE, "Pauli times T|+>"),
        (["RX 0", "@CLIFFORD_PROXY T 0", "H 0", "OUTPUT Trivial 0"], TRIVIAL_CODE, "output's logical Z"),
        (
            ["RX 0 1", "MX 1", "@CLIFFORD_PROXY T 0", "OUTPUT Trivial 0", "CONDITIONAL rec[-1] LZ0"],
            TRIVIAL_CODE,
            "measurement-controlled frame",
        ),
        (["RX 0", "@CLIFFORD_PROXY T 0", "LOSS_ERROR(0.1) 0", "@CLIFFORD_PROXY T_DAG 0", "MX 0"], "", "qubit loss"),
        (["R 0", "@CLIFFORD_PROXY R_Z(0.1) 0", "M 0"], "", "applies only to rotations by pi/4 or -pi/4"),
        (["R 0", "@CLIFFORD_PROXY R_Z(0.75) 0", "M 0"], "", "got 'R_Z(0.75) 0'"),
        (["R 0 1 2", "@CLIFFORD_PROXY CCZ 0 1 2", "M 0"], "", "applies only to rotations"),
        (["R 0", "@CLIFFORD_PROXY U(0.25,0,0) 0", "M 0"], "", "applies only to rotations"),
        (["R 0", "@CLIFFORD_PROXY H 0", "M 0"], "", "applies only to rotations"),
    ],
)
def test_unsupported_gadgets_are_rejected(body: list[str], definitions: str, message: str) -> None:
    with pytest.raises(ValueError) as error:
        build(*body, definitions=definitions)
    assert message in str(error.value)


@pytest.mark.parametrize(
    ("gate", "byproduct", "frame"),
    [("T", "", set()), ("T", "Z 0", {0}), ("T", "S 0", {0, 1}), ("T_DAG", "", {1}), ("T_DAG", "S 0", set())],
)
def test_output_frame_is_relative_to_the_native_magic_state(gate: str, byproduct: str, frame: set[int]) -> None:
    gadget = build("RX 0", f"@CLIFFORD_PROXY {gate} 0", byproduct, "OUTPUT Trivial 0", definitions=TRIVIAL_CODE)
    assert noiseless_frame(gadget) == frame


def test_virtual_logicals_still_change_the_output_frame() -> None:
    gadget = build("RX 0", "@CLIFFORD_PROXY T 0", "OUTPUT Trivial 0", "VIRTUAL LZ0", definitions=TRIVIAL_CODE)
    assert noiseless_frame(gadget) == {0}


@pytest.mark.parametrize(
    "source",
    [
        "GADGET G { RX 0 X_ERROR(0.1) 0 @CLIFFORD_PROXY T 0 @CLIFFORD_PROXY T_DAG 0 MX 0 }",
        "GADGET G { RX 0 %s X_ERROR(0.1) 0 %s MX 0 }" % (("@CLIFFORD_PROXY T 0 " * 2,) * 2),
        TRIVIAL_CODE + " GADGET G { RX 0 X_ERROR(0.1) 0 @CLIFFORD_PROXY T_DAG 0 OUTPUT Trivial 0 }",
    ],
    ids=["error without targets", "natively flipped check", "magic state output"],
)
def test_annotated_source_compiles_to_the_same_library(source: str) -> None:
    qfile = parse(source)
    annotated = annotate(qfile)
    # Whole numbers stay integers although protobuf stores them as doubles.
    assert re.search(r"@METADATA_OVERRIDE\(inverted_rotations=\[\d+(, \d+)*\]\)", annotated)
    original, round_trip = build_jit_library(qfile), build_jit_library(parse(annotated))
    assert strip_jit_library(round_trip)[0] == strip_jit_library(original)[0]


def test_proxy_metadata_is_reserved_for_the_transpiler() -> None:
    with pytest.raises(SyntaxError, match="'inverted_rotations' is compiler-owned"):
        build("R 0", "M 0", "@METADATA(inverted_rotations=[0])", "ERROR(0.1) C0")


COMPOSED = TRIVIAL_CODE + """
GADGET Prepare { RX 0 X_ERROR(0.1) 0 @CLIFFORD_PROXY T 0 OUTPUT Trivial 0 }
GADGET Idle { INPUT Trivial 0 Z_ERROR(0.1) 0 OUTPUT Trivial 0 }
COMPOSE Both { Prepare 0 Idle 0 OUTPUT Trivial 0 } %s
"""
MAGIC = "ACTION { RX 0 T 0 OUTPUT Trivial 0 }"


def test_merged_composition_is_rejected_instead_of_losing_the_rotations() -> None:
    with pytest.raises(ValueError, match="COMPOSE 'Both' .* append ACTION"):
        build_jit_library(parse(COMPOSED % ""))


def test_composition_with_an_action_analyzes_the_rotations() -> None:
    gadgets = {gadget.base.name: gadget for gadget in build_jit_library(parse(COMPOSED % MAGIC)).gadget_types}
    prepare, both = gadgets["Prepare"], gadgets["Both"]
    for key in ("proxy_rotations", "proxy_output"):
        assert both.base.metadata[key] == prepare.base.metadata[key]
    assert [inverted_rotations(error) for error in both.errors] == [[0], []]


@pytest.mark.parametrize("body", ["T 0", "T 0 Z 0", "T_DAG 0", "S 0 @CLIFFORD_PROXY T 0"])
def test_a_magic_state_in_any_pauli_frame_satisfies_its_action(body: str) -> None:
    source = f"{TRIVIAL_CODE} GADGET G {{ RX 0 @CLIFFORD_PROXY {body} OUTPUT Trivial 0 }}".replace("@CLIFFORD_PROXY S", "S")
    declared = build_jit_library(parse(f"{source} {MAGIC}")).gadget_types[0]
    assert declared == build_jit_library(parse(source)).gadget_types[0]


@pytest.mark.parametrize(
    ("body", "action"),
    [
        ("@CLIFFORD_PROXY T 0", "RX 0 T_DAG 0 OUTPUT Trivial 0"),
        ("@CLIFFORD_PROXY T 0", "RX 0 S 0 OUTPUT Trivial 0"),
        ("@CLIFFORD_PROXY T 0", "RX 1 T 0 OUTPUT Trivial 0"),
        ("@CLIFFORD_PROXY T 0", "T 0 OUTPUT Trivial 0"),
        ("@CLIFFORD_PROXY T 0 OUTPUT Trivial 0 VIRTUAL LZ0", "RX 0 T 0 OUTPUT Trivial 0"),
        ("@CLIFFORD_PROXY T 0 S 0 @CLIFFORD_PROXY T 0", "RX 0 T 0 OUTPUT Trivial 0"),
    ],
)
def test_other_actions_of_a_magic_state_are_rejected(body: str, action: str) -> None:
    port = "" if "OUTPUT" in body else "OUTPUT Trivial 0"
    with pytest.raises(ValueError, match="CLIFFORD_PROXY"):
        build_jit_library(parse(f"{TRIVIAL_CODE} GADGET G {{ RX 0 {body} {port} }} ACTION {{ {action} }}"))


def brute_force_gauss_sum_sign(phases: list[int], couplings: list[int], half_power: int) -> bool | None:
    total = 0j
    for bits in itertools.product((0, 1), repeat=len(phases)):
        exponent = sum(phase * bit for phase, bit in zip(phases, bits))
        exponent += 2 * sum(
            couplings[j] >> k & bits[j] & bits[k] for j in range(len(phases)) for k in range(j + 1, len(phases))
        )
        total += 1j**exponent
    ratio = total / 2 ** (half_power / 2)
    return {1: False, -1: True}.get(round(ratio.real)) if abs(abs(ratio) - 1) + abs(ratio.imag) < 1e-9 else None


def test_gauss_sum_matches_enumeration() -> None:
    rng = random.Random(1)
    results = []
    for _ in range(600):
        size = rng.randint(0, 6)
        phases = [rng.randrange(4) for _ in range(size)]
        couplings = [0] * size
        for j, k in itertools.combinations(range(size), 2):
            if rng.random() < 0.5:
                couplings[j] |= 1 << k
                couplings[k] |= 1 << j
        for half_power in range(size, 2 * size + 1):
            expected = brute_force_gauss_sum_sign(phases, couplings, half_power)
            assert _gauss_sum_sign(phases, couplings, half_power) is expected, (phases, couplings, half_power)
            results.append(expected)
    assert {True, False, None} == set(results)
