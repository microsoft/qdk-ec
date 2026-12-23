# Contributing to QDK-EC

Welcome, and thank you for your interest in contributing to the Quantum Development Kit for Error Correction!

## Reporting Issues

Have you identified a reproducible problem in QDK-EC? Have a feature request? We want to hear about it!

Please search the [existing issues](https://github.com/microsoft/qdk-ec/issues) before filing new issues to avoid duplicates. When filing an issue, please include:

- A clear description of the problem or feature request
- Steps to reproduce (for bugs)
- Expected vs. actual behavior
- Rust and Python versions you're using
- Any relevant code snippets or error messages

## Contributing Code

If you are interested in helping fix issues you or someone else encountered, please make sure that the corresponding issue has been filed on the repository. Check that nobody is currently working on it and that it has indeed been marked as a bug. If that's the case, indicate on the issue that you are working on it, and link to the corresponding pull request where the fix is being developed. If someone is already working on a fix, ask if you can help or see what other things can be done.

If you are interested in contributing a new feature, please first check if a similar functionality has already been requested. If so, consider contributing to the discussion around it rather than filing a separate issue. If no open or closed issue with such a request already exists, please file one. We will respond to feature requests and follow up with a discussion around its feasibility, how one might go about implementing it, and whether that is something we would consider adding to the repository.

If you are looking for a place to get started with contributing code, search for the [good-first-issue](https://github.com/microsoft/qdk-ec/labels/good%20first%20issue) or [help-wanted](https://github.com/microsoft/qdk-ec/labels/help%20wanted) labels.

## Code Standards

This project follows Rust best practices:

- All code must pass `cargo clippy-all`
- Code must be formatted with `cargo fmt`
- Commit `qodec/Cargo.lock` changes with the qodec manifest changes that cause
  them; qodec's CI commands run with `--locked` and fail on a stale lockfile
- New features should include tests
- Public APIs should be documented
- Performance-critical code should include benchmarks where appropriate

Python bindings should:

- Expose a Pythonic API
- Include type hints (`.pyi` files)
- Have corresponding tests in the `tests/` directory

For qodec-specific build commands, verification gates, and format compatibility,
see the [qodec development guide](qodec/CONTRIBUTING.md).

## Rust CI Test Profile

GitHub and Azure use `--profile ci-test` for shared Rust tests. Build the required
libraries with the same profile:

```bash
cargo build --profile ci-test -p deq-decoder-reference-plugin -p qodec-c
cargo test --profile ci-test --workspace --exclude deq-runtime --all-features
```

Published wheels use `--release`.

## Mutation Testing

Pull requests run mutation tests on changed Rust and Python source. A surviving
mutant fails the check, and the [build workflow](.github/workflows/build.yaml)
uploads the reports. Run the same Rust check locally with one command per Cargo
workspace:

```bash
cargo install cargo-mutants --version 27.1.0 --locked
git fetch origin main
# Some tests load these libraries from target/.
cargo build --profile ci-test -p deq-decoder-reference-plugin
cargo build --locked --manifest-path qodec/Cargo.toml --profile ci-test -p qodec-c

git diff origin/main | cargo mutants --workspace --in-place --in-diff /dev/stdin
(cd qodec && git diff --relative origin/main | cargo mutants --workspace --in-place --in-diff /dev/stdin)
```

Each workspace's `.cargo/mutants.toml` sets the `ci-test` profile, all
features, and the Python bindings to skip. Results are written to
`mutants.out/`. `--in-place` reuses your `target/` build, and edits your
checkout while it runs, then restores it; do not edit files during the run.

CI tests every Rust mutant, split across parallel `Rust mutants` jobs. A
planning job counts the pull request's mutants and starts one shard per 50,
between 1 and 32 shards, so large diffs finish within the job time limit.
Shard `k` of `n` runs `--shard k/n --sharding round-robin`, and each shard
uploads its own report; the planning job's log shows `n`. Add those options
to reproduce one shard's run. A mutant that makes the tests time out counts as
caught; any missed mutant fails the check.

Python runs the full package test suite for each mutant it checks and requires
a 100% score on the scored mutants. pytestmut's diff mode caps each package at
40 mutants and stops starting new mutants after three minutes. Build the native
extensions and install the package test dependencies as in CI, then run:

```bash
python -m pip install pytestmut==0.1.0
python tools/mutants.py python --base origin/main
python tools/mutants.py qodec-python --base origin/main
```

Python reports are written to `target/mutation-reports/`. pytestmut is an alpha
tool, so the CI version is pinned.

## Native Wheel Build Tools

Native CI and release jobs use the versions in
[requirements-build.txt](requirements-build.txt): maturin 1.15.0, uv 0.13.6,
and, on Linux, Zig 0.14.1. From the repository root, install them into your
selected environment:

```bash
python -m pip install -r requirements-build.txt
python -m maturin --version
```

Maturin builds Python wheels from the Rust crates. Zig is a compiler toolchain;
here it supplies the C compiler and linker for building Linux wheels against an
older glibc, rather than requiring the build machine's newer glibc at runtime.

For Linux `maturin build --zig` commands, activate that environment and set:

```bash
export CARGO_ZIGBUILD_PYTHON_PATH="$PWD/tools/zig.py"
```

The [Zig adapter](tools/zig.py) accepts cargo-zigbuild's `-m ziglang` invocation
and removes only `-Wl,-O1`, a linker optimization hint that Zig ignores. Rust
optimization flags and other linker diagnostics are unchanged. Use a fresh Cargo
target directory when checking a toolchain change; Cargo can replay warnings
from an older cached build.

If maturin's executable version disagrees with `importlib.metadata.version("maturin")`,
reinstall with `python -m pip install --force-reinstall -r requirements-build.txt`.
Run pip through the selected interpreter rather than another environment's pip.
These pins do not change the separate Pyodide toolchain or SBOM policy.

### Native Python ABI Matrix

The [Azure build stage](.ado/stages/build.yaml) uses uv-managed Python 3.11,
3.14t, and 3.15.0b4 to build `abi3`, `cp314-cp314t`, and `cp315-abi3.abi3t`
wheels for each native package and supported platform. PyO3 features retain
each package's minimum ABI; Python requirements are unchanged. The 3.15 wheel
is also imported on 3.15t. Publication requires all three wheel families.
Python 3.15 support is provisional until validated against the final release.
WASM builds and deq-runtime's Windows ARM64 exclusion are unchanged.

### deq Wheel Smoke Test

When the Azure build includes deq-runtime (`buildAndTestDeqRuntime` or a
deq-runtime Python publication), a `<platform>_deq_smoke` job on each native
platform runs [deq/tools/check_wheels.py](deq/tools/check_wheels.py). It
installs deq, without extras, from that run's wheels into a fresh environment
outside the checkout, taking QDK and other dependencies from the feed. It then
samples and decodes a small memory experiment with the default QDK sampler,
and with deq-runtime's built-in Stim sampler on every platform except Windows
ARM64.
Publication stages that depend on the build stage, including deq-runtime's
Python wheels, wait for these jobs as they do for the QDK tests. To run it
locally on wheels you built, pass their directories:

```bash
python deq/tools/check_wheels.py target/wheels --expect-stim
```

## Pull Request Process

1. Fork the repository and create your branch from `development`
2. Make your changes and ensure tests pass
3. Update documentation as needed
4. Run `cargo fmt` and `cargo clippy-all` to ensure code quality
5. Submit a pull request targeting `development` with a clear description of your changes

`main` remains the default branch, so check the base branch when opening a PR.
Use the [development compare page](https://github.com/microsoft/qdk-ec/compare/development?expand=1)
and select your branch or fork as the head.

### Merging

- The author merges their own pull request once the required checks pass and
  any required review is complete. An approval means the change may be merged.
  It does not mean the reviewer will merge it.
- PRs into `development` require CI and one maintainer approval. If your policy
  setup permits maintainer self-review, use that configuration for this branch.
- PRs into `main` require a code-owner review and approval of the latest push
  by someone other than the person who pushed it. Approvals are not dismissed
  by a new push, but pushing after approval requires another approval before
  merging.
- If the author lacks write access, a maintainer merges after the author
  confirms the pull request is ready.
- A reviewer who wants to merge someone else's pull request should ask the
  author first.
- For stacked pull requests, the author merges them in order, from the bottom
  of the stack up, and updates the remaining ones after each merge.
- Squash-merge feature PRs into `development`; the PR title becomes the commit
  title. Use a merge commit, not squash or rebase, for `development` into `main`.
- Workflows on pull requests from forks may need approval before they run,
  and again after each push. Anyone with write access can approve them.
  Review the changes first, because approved runs execute the fork's code.

### Promoting Development to Main

Open a [PR from development into main](https://github.com/microsoft/qdk-ec/compare/main...development?expand=1)
when a batch of changes is ready for review. This promotion PR must pass CI and
the required main-branch review. Its description should summarize the changes
and link the included PRs. Merging it does not publish packages or create a release.

Use **Create a merge commit** and keep `development`. The merge records which
development commits main contains, so the next promotion shows only new changes.
Squashing or rebasing this long-lived branch into main loses that shared history
and can make later PRs show already-merged commits or repeat conflicts. Do not
reset, force-push, or delete development to synchronize the branches.

The `Main PR source` check permits only this repository's `development` branch
as the source of a PR into main. A fork's branch with the same name is not
accepted. Emergency fixes take the same path: merge the fix into development,
then promptly open or update a promotion PR for the required review.

Dependabot version updates target development. Dependabot security updates
still target the default branch, main, and have no source-gate exception.
Retarget a security PR to development when its change applies there, or carry
the fix into a new development-targeted PR. Verify the resulting diff and tests,
then promote the fix promptly. Close a superseded PR with a link to its
replacement and confirm the security alert is resolved after the fix reaches main.

Publishing remains manual through the existing
[Azure pipeline](.ado/publish.yaml). Select a reviewed main commit or release
tag when publishing; a successful development build is not release approval.

## Contributor License Agreement (CLA)

Most contributions require you to agree to a Contributor License Agreement (CLA) declaring that you have the right to, and actually do, grant us the rights to use your contribution. For details, visit <https://cla.opensource.microsoft.com/>.

When you submit a pull request, a CLA bot will automatically determine whether you need to provide a CLA and decorate the PR appropriately (e.g., status check, comment). Simply follow the instructions provided by the bot. You will only need to do this once across all Microsoft repos using our CLA.

## Code of Conduct

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/). For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/) or contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.

# Thank You!

Your contributions to open source, large or small, make great projects like this possible. Thank you for taking the time to contribute.
