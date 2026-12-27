"""Print equivalent logical circuits as directly copyable ACTION blocks."""

from collections.abc import Iterator
from contextlib import redirect_stdout
from pathlib import Path
from textwrap import indent
import sys

import arguably
from deqagram import (
    ComposeDefinition,
    GadgetDefinition,
)

from deq.circuit.parser import DefinitionIndex
from deq.cli.util import load_deq_files
from deq.transpiler.actions.synthesis import (
    synthesize_action_circuit,
)


@arguably.command
def logical_action(
    *deq_files: str,
    gadgets: list[str] | None = None,
    mako: list[str] | None = None,
    skip_mako_warning: bool = False,
) -> None:
    """Print verified ACTION blocks, each preceded by a gadget-name comment.

    Args:
        deq_files: DEQ files to render and analyze, with imports.
        gadgets: Case-sensitive GADGET/COMPOSE names; repeat --gadgets or separate with commas.
        mako: Mako key=value strings; implies --skip-mako-warning.
        skip_mako_warning: Suppress the renderer's Mako warning.
    """
    for name, circuit in _actions(deq_files, gadgets, mako, skip_mako_warning):
        print(f"# {name}\n{circuit}\n")


def _actions(
    deq_files: tuple[str, ...],
    gadgets: list[str] | None,
    mako: list[str] | None,
    skip_mako_warning: bool,
) -> Iterator[tuple[str, str]]:
    try:
        with redirect_stdout(sys.stderr):
            document = load_deq_files(
                deq_files, mako=mako, skip_mako_warning=skip_mako_warning
            )
    except (OSError, SyntaxError, ValueError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from error
    index = DefinitionIndex.from_file(document)
    codes, gadget_defs, compose_defs = index.codes, index.gadgets, index.composes
    requested = {name.strip() for name in gadgets} if gadgets else None
    sources = {Path(path).resolve() for path in deq_files}
    definitions: list[GadgetDefinition | ComposeDefinition] = [
        *gadget_defs.values(),
        *compose_defs.values(),
    ]
    for definition in definitions:
        if requested is not None:
            if definition.name not in requested:
                continue
        elif (
            definition.source_file is None
            or Path(definition.source_file).resolve() not in sources
        ):
            continue
        try:
            circuit = synthesize_action_circuit(
                definition, codes, gadget_defs, compose_defs
            )
        except ValueError as error:
            print(f"{definition.name}: {error}", file=sys.stderr)
            continue
        yield (
            definition.name,
            "ACTION {\n"
            + "".join(indent(str(statement), "    ") + "\n" for statement in circuit)
            + "}",
        )
