"""LER publication requires real CLI counts and the requested stopping criteria."""

from pathlib import Path

import pytest

from evaluate_ler import CURVES, MAX_WIDTH, TARGET_ERRORS, parse_result, plot, wilson


def test_cli_counts_not_progress_updates_determine_the_rate():
    errors = TARGET_ERRORS + 1
    result = parse_result(
        "progress shots=5 rate=0.1\n=== Simulation Results ===\n"
        f"  Shots:          1000\n  Logical errors: {errors}\n  Failed shots:   0\n"
    )
    assert result == {"shots": 1000, "errors": errors, "failed": 0, "rate": errors / 1000}


@pytest.mark.parametrize(
    "shots,errors,failed",
    [
        (1000, TARGET_ERRORS - 1, 0),
        (1000, TARGET_ERRORS, 1),
        (TARGET_ERRORS, TARGET_ERRORS + 1, 0),
    ],
)
def test_incomplete_or_failed_points_are_rejected(shots: int, errors: int, failed: int):
    with pytest.raises(ValueError):
        parse_result(
            f"=== Simulation Results ===\nShots: {shots}\nLogical errors: {errors}\nFailed shots: {failed}\n"
        )


def test_missing_cli_summary_is_not_a_zero_error_result():
    with pytest.raises(ValueError):
        parse_result("native worker panicked")


def test_plot_requires_each_curve_to_cross_eighty_percent(tmp_path: Path):
    points = [
        {
            "decoder": decoder,
            "sampler": sampler,
            "coordinator": coordinator,
            "width": width,
            "shots": shots,
            "errors": TARGET_ERRORS,
            "failed": 0,
            "rate": TARGET_ERRORS / shots,
        }
        for decoder, sampler, coordinator in CURVES
        for width, shots in ((1, 10 * TARGET_ERRORS), (2, TARGET_ERRORS * 6 // 5))
    ]
    document = {"status": "complete", "points": points}
    plot(document, tmp_path / "ler.png")
    assert (tmp_path / "ler.png").stat().st_size > 1000
    low, high = wilson(TARGET_ERRORS, 10 * TARGET_ERRORS)
    assert 0 < low < 0.1 < high < 1
    document["points"] = points[:-1]
    with pytest.raises(ValueError, match="80%"):
        plot(document, tmp_path / "incomplete.png")
    document["status"] = "stopped"
    with pytest.raises(ValueError, match="completed"):
        plot(document, tmp_path / "not-authorized.png")
    plot(document, tmp_path / "partial.png", allow_incomplete=True)
    assert (tmp_path / "partial.png").stat().st_size > 1000
    points[0]["errors"] = TARGET_ERRORS - 1
    with pytest.raises(ValueError, match="insufficiently sampled"):
        plot(document, tmp_path / "too-few.png", allow_incomplete=True)


def test_curves_may_end_below_eighty_percent_at_the_width_limit(tmp_path: Path):
    widths = [2**index for index in range(MAX_WIDTH.bit_length())]
    points = [
        {
            "decoder": decoder,
            "sampler": sampler,
            "coordinator": coordinator,
            "width": width,
            "shots": 10 * TARGET_ERRORS,
            "errors": TARGET_ERRORS,
            "failed": 0,
            "rate": 0.1,
        }
        for decoder, sampler, coordinator in CURVES
        for width in widths
    ]
    plot({"status": "complete", "points": points}, tmp_path / "capped.png")
    with pytest.raises(ValueError, match="80%"):
        plot(
            {"status": "complete", "points": [p for p in points if p["width"] < MAX_WIDTH]},
            tmp_path / "short.png",
        )
