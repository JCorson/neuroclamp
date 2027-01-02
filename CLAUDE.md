# Agent Instructions

When working with Python, invoke the relevant /astral:<skill> for uv, ty, and ruff to ensure best practices are followed.

### Code Intelligence

Prefer LSP over Grep/Glob/Read for code navigation:
- `goToDefinition` / `goToImplementation` to jump to source
- `findReferences` to see all usages across the codebase
- `workspaceSymbol` to find where something is defined
- `documentSymbol` to list all symbols in a file
- `hover` for type info without reading the file
- `incomingCalls` / `outgoingCalls` for call hierarchy

Before renaming or changing a function signature, use
`findReferences` to find all call sites first.

Use Grep/Glob only for text/pattern searches (comments,
strings, config values) where LSP doesn't help.

After writing or editing code, check LSP diagnostics before
moving on. Fix any type errors or missing imports immediately.
Only fall back to Grep/Glob when the LSP cannot answer the question (e.g. searching for a raw string pattern, or locating non-Python files).

## Project overview

Patch clamp experiment simulator with a core library (`neuroclamp/`) and a Reflex web UI (`neuroclamp_ui/`). The core library models ion channels, gating variables, voltage/current clamp protocols, and the HH differential equations. The UI provides interactive controls and live trace plots.

## Spelling

Use **US English** in all code, comments, docstrings, and documentation. LLM-assisted writing on neuroscience topics tends to drift toward British forms (depolarise, hyperpolarise, behaviour, modelling, centre, fibre, colour, analyse, initialise, etc.) because of the training-corpus mix. Always emit the US form: `depolarize`, `hyperpolarize`, `behavior`, `modeling`, `center`, `fiber`, `color`, `analyze`, `initialize`, etc.

## Biological accuracy

**Prioritize biological accuracy** when designing or modifying neuron presets. If a preset produces behavior that doesn't match known physiology (wrong resting potential, wrong firing pattern, missing channels), fix the underlying biology rather than working around it. When a full biological fix is out of scope (e.g. a channel type not yet implemented), document the known limitation explicitly in the preset comment and in an issue — do not silently accept a biologically wrong default.

## Comments and docstrings

Comments and docstrings explain the **current** design — what the code does and why it's biologically or numerically correct — in the present tense. They are not a changelog.

Do **not** include:

- Issue or PR numbers cited as "this fixes…" or "this changed in…" (`#347`, `#348`).
- Temporal framing about prior states: "before this PR", "post-#348", "prior to the alignment", "was previously", "originally proposed", "legacy", "restores".
- Descriptions of removed code or the bug that was fixed ("was silently stretched 2.5×", "the earlier rate was a 100 kHz protocol re-interpreted as 40 kHz").
- "Widened from X to Y" or "extended from X to Y" framings — just state the current band/duration and why.

Investigation history belongs in the PR body and the issue thread, not in source.

Issue links **are** appropriate when documenting an open limitation that has not been fixed yet (see `## Biological accuracy`).

## Records

Use a `@dataclass(frozen=True)` for a record of named fields, such as a function's result. Do not use a `NamedTuple` unless the record must also behave as a tuple (unpacking, indexing or comparison with tuples), which is rarely needed.

## Architecture

- `neuroclamp/` — the core library, **no Reflex dependency**; Python on top of the compiled core. All model, protocol and analysis logic lives here; time stepping runs in `rust/`. Notable subpackages: `neuroclamp/analysis/` (post-hoc metrics: AP metrics, F-I, G-V, I-V, passive properties, burst metrics, etc.) and `neuroclamp/protocols/` (current/voltage protocol builders).
- `rust/` — the compiled simulation core (current and voltage clamp), a Rust crate built into the extension module `neuroclamp._core`. It integrates a neuron described as data: `neuroclamp/_spec.py` lowers a `Neuron` to a JSON model spec (whose format it documents), and `neuroclamp/_rust_backend.py` runs it. Every simulation runs on it; there is no Python integrator. Model evaluation stays in Python (`_hh_derivatives`, `_initialize_gating_variables` and `_steady_state_calcium` in `clamp_simulations.py`, used by equilibrium, and `Rate.__call__`), and `rust/src/expr.rs` evaluates rates with the same operations so that Python-computed initial states are steady states of the compiled model.
- `neuroclamp_agent/` — tool functions that let an agent run experiments, installed with the `agent` extra. It depends only on `neuroclamp`. Its results are frozen dataclasses that convert to JSON, and tools return compact summaries, never raw traces. `mcp_server.py` serves the tools over MCP (`neuroclamp mcp`, configured in `.mcp.json`), taking names, descriptions and schemas from the tool functions; only it needs the extra's `mcp` package, so nothing else in the package imports it. Sync with `--extra=agent` before running ty.
- `neuroclamp_ui/` — Reflex application. State is split across `neuroclamp_ui/state/` (neuron, protocol, simulation, analysis, visibility, log); components are Python functions returning `rx.Component`.
- `neuroclamp_cli/` — the `neuroclamp` command, with one subcommand per front end. It sits above the other packages: it imports a front end only when that front end's subcommand runs, and no other package imports it. Code specific to one front end stays in that front end's package.

Keep these layers cleanly separated: do not import Reflex types into `neuroclamp/`, and do not import `neuroclamp_ui` modules from `neuroclamp/`. `neuroclamp_agent/` imports neither Reflex nor `neuroclamp_ui`, and neither `neuroclamp/` nor `neuroclamp_ui/` imports `neuroclamp_agent`. Only `neuroclamp_cli/` may import both front ends.

Any file the library or the UI reads at runtime must live inside its package (`neuroclamp/`, `neuroclamp_agent/`, `neuroclamp_cli/` or `neuroclamp_ui/`) and be located relative to `__file__`. Paths that reach up to the repository root work in a checkout but break the installed wheel.

### One way to do each thing

The public API has one way to build each kind of object and one way to run a simulation in each clamp mode (`simulate_current_clamp`, `simulate_voltage_clamp`). Before adding a public function, check whether an existing one already does the job with other inputs or outputs. If one does, change that function rather than adding a second path beside it. Signs of a second path: a docstring saying it "gives the same results as" or "takes the same arguments as" another function, or a function that only picks between existing ones.

Before 1.0, change an existing function's signature or return type rather than add a parallel one. Breaking changes are allowed, listed under **Changed** and marked **Breaking:** in `CHANGELOG.md`. Add a second path only when the two serve needs that one function cannot; ask the user first, and say why in the PR body. Apply this when planning, too: a plan that adds a parallel function to avoid a breaking change is the wrong plan.

## UI framework

The UI uses **Reflex** (v0.8+), a Python framework that compiles to Next.js.

Install UI dependencies and run the dev server:

```bash
uv sync --frozen --extra=ui
uv run reflex run
```

The app serves on `http://localhost:3000`.

The UI dependencies are the `ui` optional extra, not a dependency group,
because the package is published to PyPI as `neuroclamp` (built with maturin,
which compiles `rust/` into `neuroclamp._core`; `uv sync` needs a Rust toolchain
and rebuilds the extension when `rust/` changes).
Installed users start the app with `neuroclamp ui` (`neuroclamp_cli/cli.py`), which
runs Reflex in a per-user working directory prepared by
`neuroclamp_ui/launcher.py`. The Reflex config lives in
`neuroclamp_ui/_rxconfig.py`; the root `rxconfig.py` re-exports it for
development and is not packaged. `tools/check_dist.py` verifies the built
artifacts.

The root `Dockerfile` builds a production image from an allowlist
`.dockerignore`: any new top-level file or directory the app reads at runtime
must be added to that allowlist, or the image will not include it. A first
build stage compiles `rust/` with maturin and copies `neuroclamp/_core` into
the app directory, since the image runs the app from source rather than
installing the package. The `Docker` CI workflow builds the image, checks that
the image has the compiled core, and runs
`tools/smoke_test.py` (a Playwright check that a simulation runs and Export
CSV works) against it.

## Package manager

This project uses **uv**. Use `/uv run --frozen` to run commands and `/uv add` to add dependencies. Never use `pip` directly.

## Docstring requirements

Every function and method — public, private, and dunder — must have a Google-style docstring. Ruff enforces public items automatically; private methods (`_foo`) are not checked by ruff but are still required.

- Omit type annotations from `Args:` — they are already in the signature

## Documentation

There are two documentation tracks, plus the docstrings that feed the API reference. Evaluate and update whatever a change touches:

- **Library documentation** — the mkdocs site, for developers using `neuroclamp` in Python. Prose pages live in `docs/` (`index.md`, `presets.md`, `protocols-and-analysis.md`) and the API reference is auto-generated under `docs/api/`. Update the relevant prose page when library behavior or supported options change. Build it to catch broken references: `uv run --frozen --group=docs mkdocs build --strict`. Avoid bare `$` and keep to Markdown that renders under both mkdocs and GitHub.
- **Application documentation** — the in-app `/help` route, a user guide for the web app. Pages live in `neuroclamp_ui/help_content/*.md` and are rendered by `rx.markdown`; add a new topic to `_TOPICS` in `neuroclamp_ui/docs_loader.py` when you add a page. Update these when the UI's controls, panels, or workflow change. Screenshots live in `neuroclamp_ui/help_content/screenshots/` (the app copies them into the generated `assets/screenshots/` at startup, which Reflex serves at `/screenshots/`) and are regenerated with `uv run --frozen --group browser python tools/capture_screenshots.py` (against a running `uv run reflex run --env prod` — production mode avoids the dev hot-reloader restarting the backend mid-capture); refresh them when the UI's appearance changes.
- **Changelog** — `CHANGELOG.md` (Keep a Changelog format) is for users of the library and the app. Add an entry under `## [Unreleased]` for any change to what the library or the app does: a new feature, a change in behavior, a change to the public `neuroclamp` API (always flag breaking changes), or a fix that changes simulation results. Describe what changed for the user, not how the code changed. Leave out refactors, tests, CI, tooling, and dependency bumps; the PR history covers those.
- **Docstrings** — Google-style docstrings on public symbols feed the mkdocstrings API reference. When you add or change a public symbol in `neuroclamp/`, update its docstring and add a `:::` entry under `docs/api/` if it is a new top-level export.

## Testing conventions

Tests are split into six buckets under `tests/`:

- `tests/unit/` — fast, pure-function tests; no simulation runs. Run alone during development: `uv run --frozen -m pytest tests/unit`
- `tests/integration/` — end-to-end protocol → simulation pipeline tests. Simulation-calling tests extracted from mixed files are named `*_simulation.py`.
- `tests/ui/` — Reflex and plotting layer tests; skipped when `reflex` is not installed.
- `tests/e2e/` — headless full-pipeline tests that drive Reflex state handlers directly (no dev server, no browser). **Not in default `testpaths`** — run explicitly with `uv run --frozen -m pytest tests/e2e`.
- `tests/parity/` — golden-trace parity tests for behavior-preserving changes. **Not in default `testpaths`** — run explicitly with `uv run --frozen -m pytest tests/parity` (see below).
- `tests/agent_evals/` — questions put to an LLM agent that uses the `neuroclamp` MCP server, scored against answers computed by `neuroclamp`. **Not run by pytest**: it is a command that calls a model with the account that `claude` is logged in to, so run it only when the user asks (see below).

The shared `hh_model` fixture lives in `tests/conftest.py` and is discoverable by every test subdirectory. `tests/e2e/conftest.py` adds e2e-specific fixtures.

Pytest is configured with `-n auto --dist=loadscope` (parallel via xdist, tests in the same module pinned to the same worker).

`tests/parity/` compares every neuron preset × protocol preset against a stored baseline in `tests/parity/golden/`. The baseline records what `main` produced, not what is correct, so intentional tuning of presets or kinetics is expected to make it stale and does not need it updated. Use it for changes that should not alter results (integrator refactors, rate functions expressed as data): from the work branch, regenerate the baseline with `main`'s code in a temporary worktree (`git worktree add ../neuroclamp-main main`, then in it `uv run --frozen python -m tests.parity._golden --out "$OLDPWD/tests/parity/golden"`, then `git worktree remove ../neuroclamp-main`), and run `uv run --frozen -m pytest tests/parity`. Generation is byte-reproducible, so the golden files change only when `main`'s output differs from the committed baseline, and committing them on the work branch is fine. During such work a failure is a regression; do not loosen the tolerances to make it pass.

`uv run --frozen python -m tests.agent_evals` puts every question to the agent once, prints a Markdown report and writes a JSON one to `tests/agent_evals/results/` (gitignored). It needs `uv sync --extra=agent` and a logged-in Claude Code. `--questions <id> <id>` asks some of them, `--model` and `--repeats` change the model and the number of attempts, and `--help` lists the rest. Wrong answers lower the accuracy but fail the command only with `--min-accuracy`. Compare reports only when their `question_set` matches. `--set tuning` asks the agent to bring presets with hidden changes into their target ranges, or to say that it cannot be done, and compares its sweeps with an optimizer that frees every conductance; call a target unreachable there only if a test proves it. Use the evals to check changes to the agent's tools, their docstrings or the server's instructions, and put the Markdown report in the PR body. In the harness, test what would silently change a score (scoring, true answers, telling an agent's failure from an outage), not the command around it. Those tests are `tests/unit/test_agent_eval_*.py` and `tests/integration/test_agent_eval_*.py`, and call no model.

Additional conventions:
- Use plain functions, not test classes
- Use `pytest.approx` for float comparisons
- Every test function needs a Google-style docstring
- Refer to neuron presets, protocol presets, protocol types and clamp modes by
  their constants in `neuroclamp/constants.py` (`CORTICAL_PYRAMIDAL`,
  `FI_CURVE`, `STEP_PROTOCOL`), in tests as well as in code. Do not repeat the
  string or define a local alias for it, except inside `Literal[...]`, which
  needs the strings themselves.
  Before defining any constant, check whether `neuroclamp` already has it.

## Type checking

ty enforces types in `neuroclamp/` (core library), `neuroclamp_agent/`, `neuroclamp_cli/` and UI code (`neuroclamp_ui/`). Reflex, Plotly, and `neuroclamp_ui` imports are replaced with `Any` for UI files and selected test files — see the `[[tool.ty.overrides]]` section in `pyproject.toml`. Do not spend time fixing ty errors in UI code.

## Releasing

The package is published to PyPI as `neuroclamp` by `.github/workflows/release.yml`,
using Trusted Publishing (no API tokens). The version is static in
`pyproject.toml`.

1. On a branch named `release/vX.Y.Z`, bump the version:
   `uv version --bump patch` (or `minor`/`major`).
2. In `CHANGELOG.md`, move the `## [Unreleased]` entries into the version's
   section and date it as `## [X.Y.Z] - YYYY-MM-DD` (create the section, or
   date an existing pending one such as `## [0.1.0] - Unreleased`).
3. Open a PR from `release/vX.Y.Z`. The release workflow runs on it (and only
   on `release/*` PRs): it checks that the branch name matches the project
   version, builds every wheel, and runs the full smoke matrix, without
   publishing. Merge once it passes.
4. Tag the merge commit on `main` and push: `git tag vX.Y.Z && git push origin vX.Y.Z`.
   The workflow fails if the tag does not match the project version.
5. The tag run repeats the checks as the final gate: it builds, checks the
   artifacts (`tools/check_dist.py`), smoke-tests the wheel with and without the
   `ui` extra, publishes to TestPyPI, and then to PyPI (the `pypi` environment
   may require approval).

To dry-run against TestPyPI without a tag, run the workflow manually
(`workflow_dispatch`). To check artifacts locally: `uv build` then
`uv run --no-project python tools/check_dist.py dist`.

## GitHub CLI conventions

`gh issue view <number>` triggers a GraphQL deprecation error because it fetches `projectCards`. Always request explicit fields instead:

```bash
gh issue view <number> --json number,title,body,state,labels,assignees,comments
```

## Working on GitHub issues

When addressing a GitHub issue, create a dedicated branch off `main` before writing any code:

```bash
git checkout main
git pull
git checkout -b <branch-name>
```

Name the branch descriptively (e.g. `issue-42-voltage-clamp-fix`). Do all work for that issue on that branch. Do not commit issue-related changes directly to `main`.

## Split PRs for large changes

One issue can produce several PRs. When a change would go well past about
400 changed lines (not counting tests), split it into slices, one PR each,
small enough to review in one sitting. Decide the split while planning, before
any code is written, and record which slices each slice depends on.

Stack only where there is a dependency. A slice that needs no other slice
branches off `main` and is reviewed and merged on its own schedule; a slice
that needs another targets that slice's branch. The result is a tree, not a
chain: for example, a core library change, with the agent tool and the UI
panel that use it each based on it, and an unrelated docs fix off `main`.
Order the work so that the slices others depend on are opened first; they
merge first, and the PRs above them are then based on `main`.

Each PR:

- covers one reviewable layer;
- has its own branch (`issue-42-<slug>-1`, `issue-42-<slug>-2`, …) that
  targets `main` or the branch of the slice it depends on;
- passes the pre-PR checks by itself. Code added for a later PR is fine if it
  is tested;
- has a `## Related PRs` section in its body naming the PR it depends on, if
  any, and the issue's other PRs. The PR planned to merge last says
  `Closes #42`; the others say `Part of #42`;
- carries its own `CHANGELOG.md` entry if it changes user-visible behavior.

Keeping a stack current, with `--update-refs` so that one rebase moves every
branch between the base and the top:

- A review fix in a lower PR is committed on its branch. Then, for each
  topmost branch above it, `git rebase --update-refs <lower-branch> <top-branch>`
  and push every moved branch with `git push --force-with-lease`.
- PRs are squash-merged and their branches deleted. GitHub retargets the PRs
  above to `main`, but their branches still carry the merged commits. While
  the merged branch still exists locally, move each stack above it with
  `git rebase --update-refs --onto main <merged-branch> <top-branch>` and push
  with `--force-with-lease`.

If a change cannot be split cleanly (for example, a refactor that has to land
all at once), keep one PR and say why in its body.

## Committing during multi-step plans

When executing a plan that has discrete numbered steps, commit after each step
rather than staging everything at the end. Each commit should cover exactly one
logical change (one fix, one refactor, one feature addition) so that the git
log reflects the plan's structure.

If a step touches several files but they all belong to the same logical change,
group them in a single commit. If a file contains changes from different plan
steps, stage only the relevant hunks for each commit.

Run the per-commit checks listed below before every commit — not just at the end.

## Checks

Checks are tiered: a fast set before every commit, and the full suite before
a PR is opened. All must pass with no errors.

**Before every commit:** `/ruff check .`, `/ruff format --check .`, `/ty check`,
and `/uv run --frozen -m pytest tests/unit`.
If the commit touches `neuroclamp_ui/`, also run `tests/ui` and `tests/e2e`.
If the commit touches `docs/` or public docstrings, also run
`uv run --frozen --group=docs mkdocs build --strict`.
If the commit touches `rust/`, also run, from `rust/`, `cargo fmt --check`,
`cargo clippy --all-targets -- -D warnings`, and
`cargo test --no-default-features`.

In Claude Code, a hook (`.claude/hooks/pre_commit_checks.py`) runs these checks
on every `git commit` Claude makes, and blocks the commit if one fails or if the
checkout is on `main`. Do not run them separately just before committing.

- The hook checks the whole working tree, so unfinished edits outside the commit
  can block it.
- Create the branch in a separate command, before the one that commits.
- The hook builds the docs only when `docs/` or `mkdocs.yml` changes. For a
  change to public docstrings alone, run the docs build yourself.
- When this list changes, change the hook too.

**Before opening a PR:** the default suite (`/uv run --frozen -m pytest`,
which covers `tests/unit`, `tests/integration` and `tests/ui`) plus
`/uv run --frozen -m pytest tests/e2e`, which is outside the default
`testpaths`. If the branch touches `docs/` or public docstrings, also run
the strict docs build. If the branch refactors simulation code without
meaning to change results, also run
`uv run --frozen -m pytest tests/parity` against a baseline generated from `main`'s code.

**Before finishing a task that does not end in a PR:** run the pre-PR checks.
