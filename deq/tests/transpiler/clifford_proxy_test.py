"""Analysis of ``@CLIFFORD_PROXY`` gadgets; ``tests/cli/test_clifford_proxy_sampling.py`` checks their outcomes."""

import cmath
import itertools
import random
import re
from dataclasses import replace

import numpy as np
import pytest

from deq.circuit.parser import parse
from deq.cli.strip_tags import strip_jit_library
from deq.transpiler.jit_annotate import annotate
from deq.transpiler.jit_library_builder import build_jit_library
from deq.transpiler.circuits.gauss_sum import gauss_sum
from deq.transpiler.clifford_proxy import _gauss_sum_sign, analyze_clifford_proxy

TRIVIAL_CODE = "CODE Trivial [[1,1,1]] { LOGICAL X0 Z0 }"
PAIR_CODE = "CODE Pair [[2,2,1]] { LOGICAL X0 Z0 LOGICAL X1 Z1 }"


def build(*body: str, definitions: str = "", decorator: str = "@CLIFFORD_PROXY"):
    source = "\n".join([definitions, decorator, "GADGET G {", *body, "}"])
    return build_jit_library(parse(source)).gadget_types[0]


def inverted_rotations(error) -> list[int]:
    metadata = error.base.metadata
    return [int(site) for site in metadata["inverted_rotations"]] if "inverted_rotations" in metadata else []


def noiseless_frame(gadget) -> set[int]:
    return set(gadget.base.correction_propagation.i)


def test_proxy_keeps_the_check_and_errors_list_the_rotations_they_invert() -> None:
    gadget = build(
        "RX 0", "T 0", "X_ERROR(0.1) 0", "T_DAG 0", "Z_ERROR(0.2) 0", "MX 0"
    )
    assert len(gadget.finished_checks) == 1
    x_error, z_error = gadget.errors
    assert list(x_error.finished_checks) == list(z_error.finished_checks) == [0]
    assert inverted_rotations(x_error) == [1]
    assert inverted_rotations(z_error) == []
    assert "inverted_rotations" not in z_error.base.metadata
    axes = gadget.base.metadata["proxy_rotations"]
    assert [list(axis["finished"]) for axis in axes] == [[0], [0]]
    assert list(axes[0]["branches"]) == list(axes[1]["branches"]) == [0]
    assert [axis["parity"] for axis in axes] == [False, True]
    assert "proxy_output" not in gadget.base.metadata


def test_rotations_of_an_unmarked_gadget_still_drop_the_check() -> None:
    gadget = build("RX 0", "T 0", "T_DAG 0", "MX 0", decorator="")
    assert not gadget.finished_checks
    assert "proxy_rotations" not in gadget.base.metadata


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (
            "GADGET G {\nRX 0\n@CLIFFORD_PROXY\nT 0\nMX 0\n}",
            r"marks a whole gadget, not a statement \(line 4\); .* before the gadget: @CLIFFORD_PROXY GADGET G \{ ... \}",
        ),
        ("GADGET G { RX 0 REPEAT 2 { @CLIFFORD_PROXY T 0 } MX 0 }", "marks a whole gadget"),
        ("GADGET G { RX 0 MX 0 @CLIFFORD_PROXY CHECK M0 }", "marks a whole gadget"),
        ("COMPOSE G { @CLIFFORD_PROXY Prepare 0 }", r"marks a whole gadget, not a statement \(line 1\)$"),
        ("PROGRAM G { @CLIFFORD_PROXY Prepare 0 }", r"marks a whole gadget, not a statement \(line 1\)$"),
        ("@CLIFFORD_PROXY COMPOSE G { }", "marks a GADGET, not COMPOSE 'G'"),
        (f"@CLIFFORD_PROXY {TRIVIAL_CODE}", "marks a GADGET, not CODE 'Trivial'"),
        ("@CLIFFORD_PROXY(0.25) GADGET G { RX 0 T 0 MX 0 }", "@CLIFFORD_PROXY takes no arguments"),
    ],
)
def test_the_decorator_belongs_before_a_gadget(source: str, message: str) -> None:
    with pytest.raises(SyntaxError, match=message):
        parse(source)


@pytest.mark.filterwarnings("error")
def test_the_decorator_does_not_change_a_clifford_gadget() -> None:
    body = ["INPUT Trivial 0", "S 0", "X_ERROR(0.1) 0", "M 0", "READOUT M0"]
    marked, unmarked = (build(*body, definitions=TRIVIAL_CODE, decorator=name) for name in ("@CLIFFORD_PROXY", ""))
    assert marked == unmarked


def test_error_that_only_inverts_rotations_is_kept() -> None:
    gadget = build("RX 0", "X_ERROR(0.1) 0", "T 0", "T_DAG 0", "MX 0")
    [error] = gadget.errors
    assert not error.finished_checks
    assert inverted_rotations(error) == [0, 1]


def test_measurement_error_inverts_rotations_through_feedback() -> None:
    gadget = build("RX 0", "R 1", "M(0.2) 1", "T 0", "CX rec[-1] 0", "T_DAG 0", "MX 0")
    [error] = gadget.errors
    assert list(error.finished_checks) == [0, 1]
    assert inverted_rotations(error) == [1]


def test_each_target_and_product_is_one_rotation() -> None:
    gadget = build(
        "RX 0 1 2", "T 0 2", "TPP Z0*Z1 !Z1*Z2", "X_ERROR(0.1) 1",
        "TPP_DAG Z0*Z1 !Z1*Z2", "T_DAG 0 2", "MX 0 1 2",
    )
    assert len(gadget.base.metadata["proxy_rotations"]) == 8
    [error] = gadget.errors
    assert inverted_rotations(error) == [4, 5]
    pairs = build(
        "RX 0 1 2 3", "R_ZZ(0.25) 0 1 2 3", "X_ERROR(0.1) 2", "R_ZZ(-0.25) 0 1 2 3", "MX 0 1 2 3"
    )
    assert [axis["parity"] for axis in pairs.base.metadata["proxy_rotations"]] == [False, False, True, True]
    assert len(pairs.finished_checks) == 4
    [error] = pairs.errors
    assert inverted_rotations(error) == [3]


def test_a_constructed_rotation_is_validated_like_a_parsed_one() -> None:
    qfile = parse("@CLIFFORD_PROXY GADGET G { RX 0 1 R_ZZ(0.25) 0 1 MX 0 1 }")
    body = qfile.definitions[0].body
    body[1] = replace(body[1], targets=body[1].targets[:1])
    with pytest.raises(ValueError, match="R_ZZ requires groups of 2 qubit targets"):
        build_jit_library(qfile)
    with pytest.raises(ValueError, match="R_ZZ requires groups of 2 qubit targets"):
        analyze_clifford_proxy(qfile.definitions[0], {})


def test_rotations_see_every_gate_before_them() -> None:
    """Also the first one: without the H gate, the axis would have a fixed value."""
    for prepare in ("H 0", "RX 0"):
        gadget = build(prepare, "T 0", "T_DAG 0", "MX 0")
        assert [list(axis["branches"]) for axis in gadget.base.metadata["proxy_rotations"]] == [[0], [0]]


def test_checks_may_combine_random_measurements() -> None:
    [check] = build("RX 0 1", "MPP Z0*Z1", "T 0", "MPP Z0*Z1").finished_checks
    assert len(check.measurements) == 2


def test_parities_match_the_state_vector() -> None:
    """Of every product of X measurements after random rotations about products of Z."""
    rng = random.Random(3)
    size = 4
    signs = 1 - 2 * np.array([[state >> qubit & 1 for state in range(2**size)] for qubit in range(size)])
    found = []
    for _ in range(100):
        products = [rng.sample(range(size), rng.randint(1, 3)) for _ in range(rng.randint(1, 3))]
        axes = [
            (rng.choice([1, 1, -1]), rng.choice([1, 1, -1]), rng.choice(products)) for _ in range(rng.randint(1, 9))
        ]
        lines = [
            f"{'TPP' if angle > 0 else 'TPP_DAG'} {'' if sign > 0 else '!'}" + "*".join(f"Z{q}" for q in qubits)
            for angle, sign, qubits in axes
        ]
        [gadget] = parse("@CLIFFORD_PROXY GADGET G { RX 0 1 2 3 " + " ".join(lines) + " MX 0 1 2 3 }").definitions
        analysis = analyze_clifford_proxy(gadget, {})
        assert analysis is not None
        energy = sum(angle * sign * signs[qubits].prod(axis=0) for angle, sign, qubits in axes)
        for members in range(1, 2**size):
            change = energy - energy[np.arange(2**size) ^ members]
            expected = []
            for half_angle in (np.pi / 4, np.pi / 8):
                value = np.exp(1j * half_angle * change).mean().real
                expected.append(value < 0 if np.isclose(abs(value), 1) else None)
            parities = analysis._parities([qubit for qubit in range(size) if members >> qubit & 1])
            assert parities == ((None, None) if expected[0] is None else tuple(expected)), (lines, members)
            found.append(parities)
    assert {(False, False), (False, True), (False, None), (True, None), (None, None)} == set(found)


@pytest.mark.parametrize(("count", "flipped"), [(4, True), (8, False)])
def test_checks_have_their_native_parity(count: int, flipped: bool) -> None:
    """``T**4 = Z`` flips the check that ``S**4 = I`` keeps."""
    [check] = build("RX 0", *["T 0"] * count, "MX 0").finished_checks
    assert check.base.naturally_flipped is flipped


def test_rotations_about_opposite_axes_cancel() -> None:
    checks = build("RX 0 1", "TPP !Z0*Z1", "TPP Z0*Z1", "MX 0 1").finished_checks
    assert [check.base.naturally_flipped for check in checks] == [False, False]


@pytest.mark.parametrize("decorator", ['@CHECKS("manual")', '@CHECKS("manual", verify=0)', '@CHECKS("auto")'])
@pytest.mark.parametrize("count", [4, 8])
def test_manual_checks_state_their_native_parity(decorator: str, count: int) -> None:
    """A wrong parity is an error, also for four T gates, which flip the check that four S gates keep."""
    source = f"{decorator} @CLIFFORD_PROXY GADGET G {{ RX 0 {'T 0 ' * count} MX 0 @METADATA(mine=1) CHECK M0 %s }}"
    right, wrong = ("FLIP", "") if count == 4 else ("", "FLIP")
    [check] = build_jit_library(parse(source % right)).gadget_types[0].finished_checks
    assert check.base.naturally_flipped is (count == 4)
    assert check.base.metadata["mine"] == 1
    with pytest.raises(ValueError, match=f"CHECK m0 {'needs' if count == 4 else 'must not have'} FLIP"):
        build_jit_library(parse(source % wrong))


@pytest.mark.parametrize(
    ("gates", "message"), [("T", "random without noise"), ("H", "not in the auto-derived check space")]
)
def test_random_manual_checks_are_rejected(gates: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build_jit_library(parse(f'@CHECKS("manual") @CLIFFORD_PROXY GADGET G {{ RX 0 {gates} 0 T 0 MX 0 CHECK M0 }}'))


@pytest.mark.parametrize(
    ("statement", "message"),
    [
        ("ERROR(0.1)", r"ERROR\(0.1\) needs a target"),
        ("@METADATA_OVERRIDE(inverted_rotations=[]) ERROR(0.1)", r"ERROR\(0.1\) needs a target"),
        ("@METADATA_OVERRIDE(inverted_rotations=[1]) ERROR(0.1)", r"must list some of the gadget's 1 @CLIFFORD_PROXY"),
        ("@METADATA_OVERRIDE(inverted_rotations=[0.5]) ERROR(0.1) C0", r"inverted_rotations=\[0.5\] must list"),
        ("@METADATA_OVERRIDE(inverted_rotations=0) ERROR(0.1) C0", "inverted_rotations=0 must list"),
    ],
)
def test_an_error_has_to_flip_something_that_exists(statement: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build("R 0", "T 0", "M 0", statement)


def test_an_error_cannot_invert_rotations_of_a_gadget_without_any() -> None:
    with pytest.raises(ValueError, match="must list some of the gadget's 0 @CLIFFORD_PROXY"):
        build("R 0", "M 0", "@METADATA_OVERRIDE(inverted_rotations=[0]) ERROR(0.1) C0")


def test_an_error_may_only_invert_rotations() -> None:
    [error] = build("R 0", "T 0", "M 0", "@METADATA_OVERRIDE(inverted_rotations=[0]) ERROR(0.1)").errors
    assert inverted_rotations(error) == [0]


@pytest.mark.parametrize(
    ("body", "definitions", "message"),
    [
        (["RX 0", "T 0", "MY 0"], "", "CHECK m0 is random without noise"),
        (["RX 0", *["T 0"] * 2, "MX 0"], "", "CHECK m0 is random without noise"),
        (["RX 0", "T 0", "MX 0", "READOUT rec[-1]"], "", "may bias the parity of m0, which is not a check"),
        (  # If a fault inverts some of the rotations, the output depends on the outcome.
            ["RX 0 1", "M 1", "T 0", "TPP Z0*Z1", "TPP_DAG Z0*Z1",
             "OUTPUT Trivial 0"],
            TRIVIAL_CODE,
            "may bias the parity of m0, which is not a check",
        ),
        (
            ["RX 0", "T 0", "R 1", "CX 0 1", "MX 0", "READOUT rec[-1]"],
            "",
            "READOUT #0 is random without noise",
        ),
        (["RX 0", "T 0", "H 0", "T 0", "M 0"], "", "must commute"),
        (["INPUT Trivial 0", "T 0", "OUTPUT Trivial 0"], TRIVIAL_CODE, "INPUT ports"),
        (["RX 0 1", "T 0", "OUTPUT Pair 0 1"], PAIR_CODE, "at most one OUTPUT port"),
        (["RX 0 1", "T 0", "OUTPUT Trivial 0", "OUTPUT Trivial 1"], TRIVIAL_CODE, "at most one OUTPUT"),
        (["R 0", "T 0", "OUTPUT Trivial 0"], TRIVIAL_CODE, "Pauli times T|+>"),
        (["RX 0", "T 0", "H 0", "OUTPUT Trivial 0"], TRIVIAL_CODE, "output's logical Z"),
        (
            ["RX 0 1", "MX 1", "T 0", "OUTPUT Trivial 0", "CONDITIONAL rec[-1] LZ0"],
            TRIVIAL_CODE,
            "measurement-controlled frame",
        ),
        (["RX 0", "T 0", "LOSS_ERROR(0.1) 0", "T_DAG 0", "MX 0"], "", "qubit loss"),
        (["R 0", "R_Z(0.1) 0", "M 0"], "", "supports only non-Clifford gates that rotate by pi/4 or -pi/4"),
        (["R 0", "R_Z(0.75) 0", "M 0"], "", "got 'R_Z(0.75) 0'"),
        (["R 0 1 2", "CCZ 0 1 2", "M 0"], "", "got 'CCZ 0 1 2'"),
        (["R 0", "U(0.25,0,0) 0", "M 0"], "", "supports only non-Clifford gates"),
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
    gadget = build("RX 0", f"{gate} 0", byproduct, "OUTPUT Trivial 0", definitions=TRIVIAL_CODE)
    assert noiseless_frame(gadget) == frame


def test_virtual_logicals_still_change_the_output_frame() -> None:
    gadget = build("RX 0", "T 0", "OUTPUT Trivial 0", "VIRTUAL LZ0", definitions=TRIVIAL_CODE)
    assert noiseless_frame(gadget) == {0}


@pytest.mark.parametrize(
    "source",
    [
        "@CLIFFORD_PROXY GADGET G { RX 0 X_ERROR(0.1) 0 T 0 T_DAG 0 MX 0 }",
        "@CLIFFORD_PROXY GADGET G { RX 0 %s X_ERROR(0.1) 0 %s MX 0 }" % (("T 0 " * 2,) * 2),
        TRIVIAL_CODE + " @CLIFFORD_PROXY GADGET G { RX 0 X_ERROR(0.1) 0 T_DAG 0 OUTPUT Trivial 0 }",
        TRIVIAL_CODE
        + " @CLIFFORD_PROXY GADGET G { RX 0 X_ERROR(0.1) 0 T_DAG 0 OUTPUT Trivial 0 }"
        + " ACTION { RX 0 T 0 OUTPUT Trivial 0 }",
        TRIVIAL_CODE
        + " @CLIFFORD_PROXY GADGET Prepare { RX 0 X_ERROR(0.1) 0 T_DAG 0 OUTPUT Trivial 0 }"
        + " GADGET Idle { INPUT Trivial 0 OUTPUT Trivial 0 }"
        + " COMPOSE G { Prepare 0 Idle 0 OUTPUT Trivial 0 } ACTION { RX 0 T 0 OUTPUT Trivial 0 }",
    ],
    ids=["error without targets", "natively flipped check", "magic state output", "ACTION", "COMPOSE with ACTION"],
)
def test_annotated_source_compiles_to_the_same_library(source: str) -> None:
    qfile = parse(source)
    annotated = annotate(qfile)
    # T**4 flips the check, and T_DAG prepares X T|+>.
    assert ("CHECK M0 FLIP" in annotated) is (source.count(" T 0 T 0") == 2)
    assert ("PROPAGATE OUT0.LX0 FROM FLIP" in annotated) is ("T_DAG 0 OUTPUT" in source)
    # Whole numbers stay integers although protobuf stores them as doubles.
    assert re.search(r"@METADATA_OVERRIDE\(inverted_rotations=\[\d+(, \d+)*\]\)", annotated)
    original, round_trip = build_jit_library(qfile), build_jit_library(parse(annotated))
    assert strip_jit_library(round_trip)[0] == strip_jit_library(original)[0]


def test_proxy_metadata_is_reserved_for_the_transpiler() -> None:
    with pytest.raises(SyntaxError, match="'inverted_rotations' is compiler-owned"):
        build("R 0", "M 0", "@METADATA(inverted_rotations=[0])", "ERROR(0.1) C0")


COMPOSED = TRIVIAL_CODE + """
@CLIFFORD_PROXY GADGET Prepare { RX 0 X_ERROR(0.1) 0 T 0 OUTPUT Trivial 0 }
GADGET Idle { INPUT Trivial 0 Z_ERROR(0.1) 0 OUTPUT Trivial 0 }
COMPOSE Both { Prepare 0 Idle 0 OUTPUT Trivial 0 } %s
"""
MAGIC = "ACTION { RX 0 T 0 OUTPUT Trivial 0 }"


def test_merged_composition_is_rejected_instead_of_losing_the_rotations() -> None:
    with pytest.raises(ValueError, match="COMPOSE 'Both' .* append an ACTION"):
        build_jit_library(parse(COMPOSED % ""))


def test_composition_with_an_action_analyzes_the_rotations() -> None:
    gadgets = {gadget.base.name: gadget for gadget in build_jit_library(parse(COMPOSED % MAGIC)).gadget_types}
    prepare, both = gadgets["Prepare"], gadgets["Both"]
    for key in ("proxy_rotations", "proxy_output"):
        assert both.base.metadata[key] == prepare.base.metadata[key]
    assert [inverted_rotations(error) for error in both.errors] == [[0], []]


def test_composition_needs_all_or_no_gadgets_with_rotations_marked() -> None:
    """The mark has no effect on a gadget without rotations, which does not count here either."""

    def compose(prepare: str, test: str, idle: str, action: str = MAGIC):
        return build_jit_library(parse(f"""{TRIVIAL_CODE}
            {prepare} GADGET Prepare {{ RX 0 T 0 OUTPUT Trivial 0 }}
            {test} GADGET Test {{ RX 0 T 0 T_DAG 0 MX 0 }}
            {idle} GADGET Idle {{ INPUT Trivial 0 OUTPUT Trivial 0 }}
            COMPOSE Both {{ Prepare 0 Test Idle 0 OUTPUT Trivial 0 }} {action}
        """)).gadget_types[-1]

    mark = "@CLIFFORD_PROXY"
    assert len(compose(mark, mark, "").base.metadata["proxy_rotations"]) == 3
    with pytest.raises(ValueError, match="contains GADGET 'Prepare', which is marked .* and GADGET 'Test', which has"):
        compose(mark, "", "")
    with pytest.raises(ValueError, match="contains GADGET 'Test', which is marked .* and GADGET 'Prepare', which has"):
        compose("", mark, "")
    with pytest.raises(ValueError, match="'T' is not supported with ACTION; mark .*for a COMPOSE, its gadgets"):
        compose("", "", mark)
    assert "proxy_rotations" not in compose("", "", mark, action="").base.metadata


def enumerated_gauss_sum(phases: list[int], couplings: list[int]) -> complex:
    total = 0j
    for values in itertools.product((0, 1), repeat=len(phases)):
        exponent = sum(phase * value for phase, value in zip(phases, values))
        exponent += 2 * sum(
            couplings[j] >> k & values[j] & values[k] for j in range(len(phases)) for k in range(j + 1, len(phases))
        )
        total += 1j**exponent
    return total


def test_gauss_sum_matches_enumeration() -> None:
    rng = random.Random(1)
    signs = []
    for _ in range(600):
        size = rng.randint(0, 6)
        phases = [rng.randrange(4) for _ in range(size)]
        couplings = [0] * size
        for j, k in itertools.combinations(range(size), 2):
            if rng.random() < 0.5:
                couplings[j] |= 1 << k
                couplings[k] |= 1 << j
        expected = enumerated_gauss_sum(phases, couplings)
        found = gauss_sum(phases, couplings)
        value = 0 if found is None else cmath.exp(1j * cmath.pi / 4 * found[0]) * 2 ** (found[1] / 2)
        assert value == pytest.approx(expected), (phases, couplings)
        for half_power in range(size, 2 * size + 1):
            ratio = expected / 2 ** (half_power / 2)
            sign = ratio.real < 0 if ratio**2 == pytest.approx(1) else None
            assert _gauss_sum_sign(phases, couplings, half_power) is sign, (phases, couplings, half_power)
            signs.append(sign)
    assert {True, False, None} == set(signs)
