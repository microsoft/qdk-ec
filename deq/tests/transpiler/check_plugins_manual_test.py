"""Unit tests for the manual check plugin."""

import logging
from decimal import Decimal

import pytest

from deqagram import DecoratorArgValue, GadgetDefinition
import deq.transpiler.check_plugins as check_plugins
from deq.transpiler.check_optimizer import RowSpaceTester
from deq.transpiler.check_plugins import (
    CheckPluginInput,
    CheckPluginOutput,
    get_checks_plugin_name,
    resolve_gadget_checks,
)
from deq.circuit.parser import parse
from deq.transpiler.check_plugins.manual import (
    _suggest_closest_check,
    classify_manual_checks,
    resolve_checks,
)
from deq.transpiler.jit_transpiler import Check, MeasurementLayout


def check(*indices: int, parity: bool = False) -> Check:
    return frozenset(indices), parity


def plugin_input(
    manual_checks: list[Check],
    auto_checks: list[Check],
    *,
    plugin_kwargs: dict[str, DecoratorArgValue] | None = None,
    total_measurements: int = 2,
) -> CheckPluginInput:
    inp = CheckPluginInput(
        gadget=GadgetDefinition("G"),
        codes={},
        manual_checks=manual_checks,
        total_measurements=total_measurements,
        layout=MeasurementLayout(0, total_measurements),
        plugin_kwargs=dict(plugin_kwargs or {}),
    )
    inp.__dict__["auto_checks"] = auto_checks
    return inp


@pytest.mark.parametrize("verify", [Decimal(0), False])
def test_verify_zero_does_not_request_auto_checks(verify: Decimal | bool) -> None:
    inp = CheckPluginInput(
        gadget=GadgetDefinition("G"),
        codes={},
        manual_checks=[check(0)],
        total_measurements=1,
        layout=MeasurementLayout(0, 1),
        plugin_kwargs={"verify": verify},
    )

    result = resolve_checks(inp)

    assert result.finished == [check(0)]
    assert result.unfinished == []
    assert "auto_checks" not in inp.__dict__

def test_plugin_boundary_preserves_native_numeric_literals() -> None:
    gadget = parse('@CHECKS("custom", 7, 0.125, "7", limit=2e1) GADGET G {}').definitions[0]
    assert isinstance(gadget, GadgetDefinition)
    name, arguments, keywords = get_checks_plugin_name(gadget)
    assert name == "custom"
    assert arguments == (Decimal(7), Decimal("0.125"), "7")
    assert tuple(type(value) for value in arguments) == (Decimal, Decimal, str)
    assert keywords == {"limit": Decimal("2e1")}
    assert type(keywords["limit"]) is Decimal


def test_plugin_boundary_preserves_boolean_arguments() -> None:
    gadget = parse(
        '@CHECKS("custom", true, false, enabled=true, disabled=false) GADGET G {}'
    ).definitions[0]
    assert isinstance(gadget, GadgetDefinition)
    _, arguments, keywords = get_checks_plugin_name(gadget)
    assert arguments[0] is True
    assert arguments[1] is False
    assert keywords["enabled"] is True
    assert keywords["disabled"] is False


def test_plugin_receives_native_nested_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    gadget = parse('''
@CHECKS("custom",
    [1, true, null, {"weight": 0.125}],
    options={"limit": 2e1, "label": "7", "empty": [], "object": {}},
    absent=null
)
GADGET G {}
''').definitions[0]
    assert isinstance(gadget, GadgetDefinition)
    received: list[CheckPluginInput] = []

    def plugin(inp: CheckPluginInput) -> CheckPluginOutput:
        received.append(inp)
        return CheckPluginOutput(finished=[], unfinished=[])

    monkeypatch.setitem(check_plugins._registry, "custom", plugin)
    resolve_gadget_checks(gadget, {})
    (inp,) = received
    arguments, keywords = inp.plugin_args, inp.plugin_kwargs
    assert arguments == ([Decimal(1), True, None, {"weight": Decimal("0.125")}],)
    assert keywords == {
        "options": {"limit": Decimal("2e1"), "label": "7", "empty": [], "object": {}},
        "absent": None,
    }
    values: DecoratorArgValue = arguments[0]
    assert isinstance(values, list)
    assert type(values[0]) is Decimal
    assert values[1] is True
    weighted: DecoratorArgValue = values[3]
    assert isinstance(weighted, dict)
    assert type(weighted["weight"]) is Decimal
    options = keywords["options"]
    assert isinstance(options, dict)
    assert type(options["limit"]) is Decimal


@pytest.mark.parametrize(("literal", "expected"), [
    ("1e999", Decimal("1e999")),
    ("1e-999", Decimal("1e-999")),
    ("9223372036854775808", Decimal("9223372036854775808")),
    ('[{"count": 9223372036854775808}]', [{"count": Decimal("9223372036854775808")}]),
    ('{"weights": [1e-999]}', {"weights": [Decimal("1e-999")]}),
])
def test_plugin_arguments_have_no_generic_numeric_limits(
    literal: str, expected: DecoratorArgValue
) -> None:
    gadget = parse(f'@CHECKS("custom", {literal}) GADGET G {{}}').definitions[0]
    assert isinstance(gadget, GadgetDefinition)
    _, arguments, _ = get_checks_plugin_name(gadget)
    assert arguments == (expected,)


@pytest.mark.parametrize("arguments", [
    '"manual", verify=[]',
    '"syndrome", metachecks={}',
    '"transversal", max_weight=null',
    '"transversal", []',
])
def test_builtin_integer_options_reject_structured_values(arguments: str) -> None:
    gadget = parse(f"@CHECKS({arguments}) GADGET G {{}}").definitions[0]
    assert isinstance(gadget, GadgetDefinition)
    with pytest.raises(TypeError, match=r"int\(\) argument"):
        resolve_gadget_checks(gadget, {})


def test_resolve_checks_rejects_unexpected_plugin_kwargs() -> None:
    inp = plugin_input([], [], plugin_kwargs={"verify": Decimal(0), "unknown": Decimal(1)})

    with pytest.raises(AssertionError, match="unexpected plugin kwargs"):
        resolve_checks(inp)


def test_resolve_checks_reports_wrong_parity_and_invalid_rows() -> None:
    inp = plugin_input(
        [check(0), check(0, 1)],
        [check(0, parity=True)],
    )

    with pytest.raises(ValueError) as exc_info:
        resolve_checks(inp)

    message = str(exc_info.value)
    assert "1 manual CHECK(s) have the wrong parity" in message
    assert "CHECK #0: CHECK m0" in message
    assert "1 manual CHECK(s) are not in the auto-derived check space" in message
    assert "CHECK #1: CHECK m0 m1" in message
    assert "closest valid check: CHECK m0 FLIP" in message
    assert "- remove m1" in message
    assert "- add FLIP" in message


def test_resolve_checks_logs_missing_manual_rank(
    caplog: pytest.LogCaptureFixture,
) -> None:
    inp = plugin_input([check(0)], [check(0), check(1)])

    with caplog.at_level(logging.INFO, logger="deq.transpiler.check_plugins.manual"):
        result = resolve_checks(inp)

    assert result.finished == [check(0)]
    assert "manual checks span rank 1 / 2" in caplog.text
    assert "1 independent checks are missing" in caplog.text


def test_classify_manual_checks_orders_unfinished_by_output_index() -> None:
    result = classify_manual_checks(
        "G",
        [check(4, 6, parity=True), check(1), check(0, 5)],
        ov_start=5,
        num_ov=2,
    )

    assert result.finished == [check(1)]
    assert result.unfinished == [check(0, 5), check(4, 6, parity=True)]


def test_classify_manual_checks_rejects_duplicate_output_index() -> None:
    with pytest.raises(ValueError, match="already covered by an earlier CHECK"):
        classify_manual_checks("G", [check(5), check(1, 5)], ov_start=5, num_ov=1)


def test_classify_manual_checks_rejects_multiple_output_indices() -> None:
    with pytest.raises(ValueError, match="multiple output-virtual indices"):
        classify_manual_checks("G", [check(5, 6)], ov_start=5, num_ov=2)


def test_classify_manual_checks_rejects_missing_output_index() -> None:
    with pytest.raises(ValueError, match=r"indices have no CHECK: \[1\]"):
        classify_manual_checks("G", [check(5)], ov_start=5, num_ov=2)


def test_suggest_closest_check_returns_none_for_valid_or_disjoint_check() -> None:
    tester = RowSpaceTester([check(0, 1)], total_measurements=3)

    assert _suggest_closest_check(tester, check(0, 1)) is None
    assert _suggest_closest_check(tester, check(2)) is None


def test_suggest_closest_check_describes_added_and_removed_measurements() -> None:
    tester = RowSpaceTester([check(0, 1)], total_measurements=3)

    suggestion = _suggest_closest_check(tester, check(0, 2))

    assert suggestion is not None
    assert "closest valid check: CHECK m0 m1" in suggestion
    assert "- remove m2" in suggestion
    assert "- add m1" in suggestion
