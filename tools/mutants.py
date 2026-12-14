"""Run mutation checks for source files changed from a Git ref."""

import argparse
from collections.abc import Callable
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
RUST_WORKSPACES = {
    "rust": (ROOT, False),
    "qodec-rust": (ROOT / "qodec", True),
}
RUST_MAX_MUTANTS = 40
RUST_TIME_BUDGET_MINUTES = 20
RUST_TEST_TIMEOUT_SECONDS = 300
RUST_BUILD_TIMEOUT_SECONDS = 1800
RUST_EXIT_OUTCOMES = {0: "caught", 2: "missed", 3: "timeout"}
PYTHON_PROJECTS = {
    "python": (
        ("deq", "deq", "deq/deq/"),
        ("deqagram", "deq/deqagram/bindings/python", "deq/deqagram/bindings/python/deqagram/"),
    ),
    "qodec-python": (
        ("qodec", "qodec/bindings/python", "qodec/bindings/python/python/qodec/"),
    ),
}


def changed_files(base: str) -> set[str]:
    result = subprocess.run(
        ["git", "diff", "--name-only", base],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"Could not compare changes with {base}: {result.stderr.strip()}")
    return {path for path in result.stdout.splitlines() if path}


def python_projects(scope: str, files: set[str]) -> list[tuple[str, Path]]:
    return [
        (name, ROOT / directory)
        for name, directory, source_prefix in PYTHON_PROJECTS[scope]
        if any(path.startswith(source_prefix) and path.endswith(".py") for path in files)
    ]


def python_command(base: str) -> list[str]:
    return [
        sys.executable, "-m", "pytestmut", "run", "--diff", base,
        "--selection", "all", "--min-score", "100", "--report", "text",
    ]


def summary_line(name: str, returncode: int, output: str, log_path: Path) -> str:
    outcome = "passed" if returncode == 0 else f"failed (exit {returncode})"
    score = re.search(r"(?m)^\s+score\s+([\d.]+%)", output)
    score_text = f", score {score.group(1)}" if score else ""
    return f"| {name} | {outcome}{score_text} | `{log_path.relative_to(ROOT)}` |\n"


def run_check(name: str, cwd: Path, command: list[str], report_dir: Path) -> int:
    report_dir.mkdir(parents=True, exist_ok=True)
    log_path = report_dir / f"{name}.log"
    print(f"Running {name}: {' '.join(command)}", flush=True)
    try:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
    except OSError as error:
        output = f"Could not start mutation check: {error}\n"
        log_path.write_text(output)
        print(output, file=sys.stderr, end="")
        return 127
    with log_path.open("w") as report:
        if process.stdout is None:
            raise RuntimeError("Mutation check output pipe was not created")
        for line in process.stdout:
            report.write(line)
            print(line, end="", flush=True)
    return process.wait()


def rust_diff(base: str, workspace: Path, relative: bool) -> str:
    command = ["git", "diff", *(["--relative"] if relative else []), base, "HEAD"]
    result = subprocess.run(command, cwd=workspace, text=True, capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(f"Could not compare changes with {base}: {result.stderr.strip()}")
    return result.stdout


def list_rust_mutants(workspace: Path, diff_path: Path) -> list[str]:
    result = subprocess.run(
        ["cargo", "mutants", "--workspace", "--in-diff", str(diff_path), "--list", "--json"],
        cwd=workspace,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"Could not list mutants: {result.stderr.strip()}")
    if not result.stdout.strip():
        return []
    return [mutant["name"] for mutant in json.loads(result.stdout)]


def select_mutants(count: int, max_mutants: int) -> list[int]:
    """Return a fixed, spread-out sample, ordered so a truncated run still spans the diff."""
    return random.Random(0).sample(range(count), min(count, max_mutants))


def rust_command(index: int, count: int, diff_path: Path, output: Path) -> list[str]:
    # The job has already tested the unmutated tree, and a baseline per
    # mutant would rerun the whole suite each time.
    return [
        "cargo", "mutants", "--workspace", "--in-place", "--in-diff", str(diff_path),
        "--shard", f"{index}/{count}", "--sharding", "round-robin",
        "--baseline", "skip",
        "--timeout", str(RUST_TEST_TIMEOUT_SECONDS),
        "--build-timeout", str(RUST_BUILD_TIMEOUT_SECONDS),
        "--output", str(output),
    ]


def run_within_budget(
    selected: list[int],
    run_one: Callable[[int], int],
    budget_seconds: float,
    clock: Callable[[], float] = time.monotonic,
) -> list[tuple[int, int]]:
    """Run mutants in order, starting none after the budget; return (index, exit code) pairs."""
    deadline = clock() + budget_seconds
    results = []
    for index in selected:
        if clock() >= deadline:
            break
        results.append((index, run_one(index)))
    return results


def run_rust(scope: str, base: str, max_mutants: int, budget_minutes: float) -> int:
    workspace, relative = RUST_WORKSPACES[scope]
    report_dir = ROOT / "target/mutation-reports" / scope
    report_dir.mkdir(parents=True, exist_ok=True)
    diff_path = report_dir / "changes.diff"
    diff_path.write_text(rust_diff(base, workspace, relative))
    names = list_rust_mutants(workspace, diff_path)
    if not names:
        print(f"No changed source files for mutation scope {scope}.")
        return 0

    selected = select_mutants(len(names), max_mutants)
    print(
        f"Testing up to {len(selected)} of {len(names)} mutants; "
        f"no new mutant starts after {budget_minutes:g} minutes.",
        flush=True,
    )

    def run_one(index: int) -> int:
        name = f"mutant-{index:04d}"
        command = rust_command(index, len(names), diff_path, report_dir / name)
        return run_check(name, workspace, command, report_dir)

    results = run_within_budget(selected, run_one, budget_minutes * 60)
    outcomes = [(names[index], RUST_EXIT_OUTCOMES.get(code, f"failed (exit {code})")) for index, code in results]
    not_run = len(selected) - len(results)
    for name, outcome in outcomes:
        print(f"{outcome}: {name}")
    print(f"Tested {len(results)} of {len(names)} mutants; {not_run} selected mutants were not started.")

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with Path(summary_path).open("a") as summary:
            summary.write(f"\n## Mutation checks: {scope}\n\n")
            summary.write(
                f"Tested {len(results)} of {len(names)} mutants "
                f"({not_run} selected mutants not started within the time budget).\n\n"
            )
            summary.write("| Mutant | Result |\n| --- | --- |\n")
            for name, outcome in outcomes:
                summary.write(f"| `{name}` | {outcome} |\n")

    return 0 if all(code == 0 for _, code in results) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=[*PYTHON_PROJECTS, *RUST_WORKSPACES])
    parser.add_argument("--base", required=True, help="Git ref to compare against")
    parser.add_argument(
        "--max-mutants",
        type=int,
        default=RUST_MAX_MUTANTS,
        help="Rust scopes: most mutants to sample from the diff",
    )
    parser.add_argument(
        "--time-budget",
        type=float,
        default=RUST_TIME_BUDGET_MINUTES,
        help="Rust scopes: minutes after which no new mutant starts",
    )
    arguments = parser.parse_args()

    if arguments.scope in RUST_WORKSPACES:
        try:
            return run_rust(arguments.scope, arguments.base, arguments.max_mutants, arguments.time_budget)
        except RuntimeError as error:
            parser.error(str(error))

    try:
        files = changed_files(arguments.base)
    except RuntimeError as error:
        parser.error(str(error))

    report_dir = ROOT / "target/mutation-reports"
    projects = python_projects(arguments.scope, files)
    if not projects:
        print(f"No changed source files for mutation scope {arguments.scope}.")
        return 0

    results = []
    for project, directory in projects:
        name = f"{project}-python"
        returncode = run_check(name, directory, python_command(arguments.base), report_dir)
        log_path = report_dir / f"{name}.log"
        output = log_path.read_text()
        results.append((name, returncode, output, log_path))

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with Path(summary_path).open("a") as summary:
            summary.write(f"\n## Mutation checks: {arguments.scope}\n\n")
            summary.write("| Project | Result | Log |\n| --- | --- | --- |\n")
            for name, returncode, output, log_path in results:
                summary.write(summary_line(name, returncode, output, log_path))

    return 0 if all(returncode == 0 for _, returncode, _, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
