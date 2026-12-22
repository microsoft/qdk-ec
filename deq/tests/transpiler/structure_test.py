"""Package boundaries of the ACTION verification layer."""

import ast
from pathlib import Path
import subprocess
import sys

import pytest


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
