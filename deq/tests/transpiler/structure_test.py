"""Package boundaries and preserved high-level compiler entry points."""

import ast
from pathlib import Path
import subprocess
import sys

import pytest

from deq.circuit.parser import parse
from deqagram import DeqFile
from deq.transpiler.program_artifacts import ProgramDefinitions


@pytest.mark.parametrize(
    "first",
    [
        "deq.transpiler.actions.analysis",
        "deq.transpiler.actions.synthesis",
        "deq.transpiler.actions.validation",
        "deq.transpiler.actions.flows",
        "deq.transpiler.jit_library_builder",
        "deq.transpiler.jit_annotate",
    ],
)
def test_packages_import_independently(first):
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import importlib, pkgutil; "
            f"importlib.import_module({first!r}); "
            "package = importlib.import_module('deq.transpiler'); "
            "[importlib.import_module(module.name) "
            "for module in pkgutil.walk_packages(package.__path__, package.__name__ + '.')]",
        ],
        cwd=Path(__file__).parents[2],
        capture_output=True,
        text=True,
        check=True,
    )


def test_shared_flow_algebra_does_not_import_consumers():
    from deq.transpiler.actions import flows

    assert flows.__file__ is not None
    source = ast.parse(Path(flows.__file__).read_text(encoding="utf-8"))
    dependencies = {
        node.module
        for node in ast.walk(source)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }
    assert not any(
        name.startswith(
            ("deq.cli", "deq.transpiler.jit_", "deq.transpiler.actions.validation")
        )
        for name in dependencies
    )


def test_program_definitions_reuse_duplicate_validation():
    document = parse("CODE Duplicate [[1,1]] { LOGICAL X0 Z0 }")
    document.definitions.extend(parse("GADGET Duplicate {}").definitions)
    with pytest.raises(SyntaxError, match="defined more than once"):
        ProgramDefinitions.from_deq_file(document)


def test_program_definitions_keep_their_public_lookup_behavior():
    program = parse("PROGRAM Run {}").definitions[0]
    definitions = ProgramDefinitions.from_deq_file(DeqFile(definitions=[program]))
    assert definitions.get_program("Run") is program
    with pytest.raises(KeyError, match="available programs.*Run"):
        definitions.get_program("Missing")


def test_builtin_plugin_does_not_hide_missing_dependencies(monkeypatch):
    from deq.transpiler import check_plugins

    def missing_dependency(name):
        raise ModuleNotFoundError(
            f"{name} requires an unavailable dependency", name="plugin_dependency"
        )

    monkeypatch.setattr(check_plugins.importlib, "import_module", missing_dependency)
    with pytest.raises(ModuleNotFoundError) as error:
        check_plugins.get_plugin("test-missing-dependency")
    assert error.value.name == "plugin_dependency"


def test_unknown_builtin_plugin_keeps_a_descriptive_error():
    from deq.transpiler.check_plugins import get_plugin

    with pytest.raises(ValueError, match="unknown check plugin"):
        get_plugin("this-plugin-does-not-exist")
