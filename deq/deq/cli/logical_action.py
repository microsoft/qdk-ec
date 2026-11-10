"""Report physical Pauli actions and candidate ACTION circuits as JSON."""

from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
import json
import sys
import traceback

import arguably
from deqagram import (
    ComposeDefinition,
    GadgetDefinition,
)

from deq.circuit.parser import DefinitionIndex
from deq.cli.util import load_deq_files
from deq.transpiler.code_validation import MissingDefinitionError
from deq.transpiler.action_synthesis import (
    UnsupportedActionSynthesis,
    synthesize_action_circuit,
)
from deq.transpiler.pauli_action import compose_action, gadget_action
from deq.transpiler.stim_constants import format_sparse_pauli


@arguably.command
def logical_action(
    *deq_files: str,
    gadgets: list[str] | None = None,
    mako: list[str] | None = None,
    skip_mako_warning: bool = False,
) -> None:
    """Print JSON containing logical Pauli flows and verified candidate ACTIONs.

    Args:
        deq_files: DEQ files to render and analyze, with imports.
        gadgets: Case-sensitive GADGET/COMPOSE names; repeat --gadgets or separate with commas.
        mako: Mako key=value strings; implies --skip-mako-warning.
        skip_mako_warning: Suppress the renderer's Mako warning.
    """
    with redirect_stdout(sys.stderr):
        report = _reports(deq_files, gadgets, mako, skip_mako_warning)
    print(json.dumps(report, indent=2, default=format_sparse_pauli))


