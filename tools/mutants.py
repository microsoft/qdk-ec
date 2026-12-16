"""Run Python mutation checks for source files changed from a Git ref."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=PYTHON_PROJECTS)
    parser.add_argument("--base", required=True, help="Git ref to compare against")
    arguments = parser.parse_args()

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
