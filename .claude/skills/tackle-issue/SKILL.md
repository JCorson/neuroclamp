---
name: tackle-issue
description: Fully automated GitHub issue workflow: plan → approve → implement → PR → review (fresh context) → fix → verify CI and test plan → summarize, split into several PRs (stacked only where they depend on each other) when the change is large
argument-hint: "<issue-number>"
allowed-tools:
  - Bash(git checkout *)
  - Bash(git fetch *)
  - Bash(git pull *)
  - Bash(git push *)
  - Bash(git add *)
  - Bash(git commit *)
  - Bash(git branch *)
  - Bash(git log *)
  - Bash(git diff *)
  - Bash(git status *)
  - Bash(git rebase *)
  - Bash(git rev-parse *)
  - Bash(gh issue view *)
  - Bash(gh pr create *)
  - Bash(gh pr view *)
  - Bash(gh pr diff *)
  - Bash(gh pr checks *)
  - Bash(gh run list *)
  - Bash(gh run view *)
  - Bash(gh api *)
  - Bash(uv run *)
  - Bash(uv sync *)
  - Bash(uvx ruff *)
  - Bash(uvx ty@latest *)
  - Bash(cargo fmt *)
  - Bash(cargo clippy *)
  - Bash(cargo test *)
  - Agent
  - AskUserQuestion
  - Edit
  - Glob
  - Grep
  - Read
  - Write
  - Skill(commit-commands:commit)
  - Skill(commit-commands:commit-push-pr)
---

Tackle GitHub issue **#$ARGUMENTS** end-to-end using the workflow below.
Follow each phase in order. Do not skip phases.

Large changes ship as **several PRs** (see "Split PRs for large changes" in
`CLAUDE.md`). The plan divides the work into **slices**, one PR each, and
records which slices each slice depends on. A slice with no dependency branches
off `main`; a slice with one is stacked on that slice's branch. Phases 2–6 run
once per slice, in the planned order: slices that others depend on first, then
independent slices, then the slices stacked on them. A small change is a single
slice, and the workflow is then a single branch and a single PR.

**Running the checks.** "Per-commit checks" and "pre-PR checks" below mean the
lists under "Checks" in `CLAUDE.md`, including the conditional ones (docs build,
`rust/`, UI tests, parity). Run ty as `uvx ty@latest check`: CI uses the newest
ty, and a bare `uvx ty` can reuse an old cached one. ty needs the extras, so
sync first with `uv sync --frozen --group=dev --extra=ui --extra=agent`.

**The commit hook.** `.claude/hooks/pre_commit_checks.py` runs the per-commit
checks on every `git commit` that Claude makes, and blocks the commit if one
fails or if the checkout is on `main`. So do not run them separately just before
committing; if a commit is blocked, fix what the hook reports and commit again.
- It checks the whole working tree, so unfinished edits outside the commit can
  block it.
- Create the branch in a separate command, before the one that commits.
- It cannot tell when a public docstring changed: run the strict docs build
  yourself in that case.
- It does not run the pre-PR checks. Run those yourself where a phase says so.
- The hook is a tracked file, so a session started in a checkout whose branch
  predates it does not have it. Run the per-commit checks yourself there.

---

## Phase 1 — Plan

1. Run `git status`. If there are uncommitted changes, stop and ask the user
   what to do with them. Otherwise update `main`, so that the plan is made
   against current code:
   ```
   git checkout main && git pull --ff-only
   ```

2. Fetch the issue:
   ```
   gh issue view $ARGUMENTS --json number,title,body,state,labels,comments
   ```

3. Spawn an **Agent with `model: opus`** to research the codebase and design an
   implementation plan. Brief the agent with:
   - The full issue title, body, and comments
   - The working directory (`git rev-parse --show-toplevel`)
   - Instructions to follow `CLAUDE.md`, in particular "Architecture" (the
     packages and which may import which), "One way to do each thing" and
     "Biological accuracy"
   - Instructions to explore the relevant code, identify all files that need
     changing, and return a numbered, step-by-step implementation plan with
     file paths, function signatures, and test strategy. The agent should also
     note existing utilities to reuse and potential edge cases.
   - Instructions to list **open questions**: design choices that the issue
     leaves open and that change behavior, results or the public API, each with
     its options and a recommendation. Adding a public function beside one that
     does a similar job is always an open question.
   - Instructions to group the steps into **slices**, one PR each, following
     "Split PRs for large changes" in `CLAUDE.md`: split when the change
     would go well past about 400 changed lines (not counting tests), along
     reviewable layers, so that each slice passes the pre-PR checks on its own.
     For each slice, give its steps, the slices it depends on (none if it
     can branch off `main`; stack only on a real dependency), an estimate of
     changed lines (code and tests separately), and whether it needs a
     `CHANGELOG.md` entry. Give the order to do them in, and which slice
     should merge last. If the change cannot be split cleanly, return one
     slice and say why.

4. If there are open questions, put them to the user with
   **AskUserQuestion**, recommended option first, and work the answers into the
   plan. Skip this step if there are none; do not invent questions.

5. Present the plan to the user clearly, including the slices, their
   estimated sizes, and a small tree of what branches off what, e.g.:
   ```
   main ─┬─ 1 core analysis ─┬─ 2 agent tool
         │                   └─ 3 UI panel
         └─ 4 docs fix
   ```

6. Use **AskUserQuestion** to ask: *"Approve this plan and start implementation?"*
   with options **Approve** and **Request changes**.
   - If the user requests changes (to the plan or to the slicing), incorporate
     their feedback and re-present before asking again.
   - Do not proceed to Phase 2 until the user explicitly approves.

---

## Phase 2 — Implement, once per slice

1. For a slice with no dependency, start from an up-to-date `main`:
   ```
   git checkout main && git pull --ff-only
   ```
   For a stacked slice, start from the branch of the slice it depends on.

2. Create the slice's branch from there. With one slice, name it
   `issue-$ARGUMENTS-<short-slug>`; with several, add the slice number:
   `issue-$ARGUMENTS-<short-slug>-1`, `-2`, …. `<short-slug>` is 2–4 words from
   the issue title joined with hyphens, lower-cased (e.g.,
   `issue-42-voltage-clamp-fix-1`).

3. Implement each step of the slice.
   - Follow all conventions in `CLAUDE.md`: Google-style docstrings on every
     function, type annotations, no Reflex imports in `neuroclamp/`.
   - **Commit after each discrete logical change** (one fix, one refactor, one
     feature addition) — not at the very end.
   - The commit hook runs the per-commit checks; see "The commit hook" above for
     what it leaves to you.
   - If the slice grows well past its estimate, stop and tell the user before
     going on; it may need to be split again.

4. After implementing the slice, run the pre-PR checks. Fix any failures and re-run until all pass with no errors.

---

## Phase 3 — Create PR, once per slice

1. Push the branch to the remote:
   ```
   git push -u origin <branch-name>
   ```

2. Create a pull request using `gh pr create`. A slice with no dependency
   uses `--base main`; a stacked slice uses `--base <branch-it-depends-on>`.
   Title should be concise (under 70 characters). Body format:
   ```
   ## Summary
   - <bullet points describing what changed and why>

   ## Related PRs
   Part of #$ARGUMENTS. Depends on #<pr> (merge that first). / Independent.
   Other PRs for this issue:
   - #<pr> <title> (depends on #<pr> / independent)

   ## Test plan
   - <markdown checklist of what to manually test>
   ```
   Write test-plan items that can be carried out as written: the exact call,
   or the preset, protocol and controls to use, and the expected result.
   Leave out the `## Related PRs` section when there is only one slice.
   Do **not** list CI checks in the test plan — those run automatically.

   Only the slice planned to merge last (or the only PR) includes
   `Closes #$ARGUMENTS`, to auto-close the issue on merge; the others say
   `Part of #$ARGUMENTS`.

3. After each new PR, update the `## Related PRs` section of the issue's
   earlier PRs so that each lists all of them. `gh pr edit` fails on the
   deprecated Projects (classic) field, so use the REST API:
   `gh api -X PATCH repos/{owner}/{repo}/pulls/<number> -F body=@<file>`.

4. Note the PR URL for use in Phase 4.

---

## Phase 4 — Review (fresh context), once per slice

Spawn an **Agent with `model: opus`** to perform a thorough code review.
This agent starts with a fresh context window — do not summarize prior phases
in its prompt beyond what is listed here, and do not argue for the approach taken.

Brief the agent with:
- The PR number and URL
- The issue number, what this slice is meant to cover, what is left to the
  issue's other PRs, and any design decisions the user made in Phase 1
- Instructions to:
  1. Fetch the PR diff: `gh pr diff <number>` (for a stacked PR this is the
     diff against the slice it depends on, which is what is under review)
  2. Fetch PR metadata: `gh pr view <number> --json title,body,files,baseRefName`
  3. Fetch the issue: `gh issue view $ARGUMENTS --json title,body,comments`
  4. Read any changed files in full using the Read tool
  5. Check that the PR does what the issue asks of this slice, going through
     the acceptance criteria one by one
  6. Test the claims instead of trusting them: run the changed code on real
     presets, including awkward ones (spontaneously firing, silent, strong sag),
     and compare the numbers with an independent calculation or known
     physiology. Put scripts in `scratch/`, do not change tracked files, and
     do not switch branches.
  7. Review for: correctness, edge cases, type safety, adherence to
     `CLAUDE.md`, test coverage, and overall code quality. Code that only a later PR for the issue uses is
     expected; flag it only if it is untested.
  8. Return a structured review with two sections, giving the evidence for each
     finding (the command run and its output, or the file and line):
     - **Must fix**: blocking issues that must be addressed before merge
     - **Suggestions**: non-blocking improvements worth considering

Return the agent's full review output.

---

## Phase 5 — Fix, once per slice

1. Implement every item in the **Must fix** section of the review. If one is
   mistaken, do not implement it; record the evidence for the summary.
   Use your judgment on **Suggestions** — apply them if they are clearly
   improvements and low-risk; otherwise note them as skipped with a reason.

2. Run the pre-PR checks again and fix any failures.

3. Commit the fixes (one commit per logical fix group is fine here).

4. Push to the remote branch:
   ```
   git push
   ```

5. If the fixes changed behavior, results or the public API, send the fix diff
   (`git diff <reviewed-commit>..HEAD`) and the original findings to the same
   reviewer with SendMessage, or to a new Opus agent if it is unavailable. Ask
   only whether the findings are resolved and whether the fixes broke anything.
   Do this once; if must-fix items remain after that, fix them and tell the
   user. Skip it for wording, naming or test-only fixes.

---

## Phase 6 — Verify, once per slice

1. Wait for CI on the final push: `gh pr checks <number> --watch`, in the
   background. Just after a push it can report no checks yet; try again after a
   short wait. If a check fails, read its log with
   `gh run view <run-id> --log-failed`, fix the cause, run the pre-PR checks,
   push, and wait again.
   CI runs only on PRs based on `main`. A stacked PR has none until it is
   rebased onto `main`, so say that it has only been checked locally.

2. Carry out every item of the PR's test plan and record what happened. For
   items that need the app, use the Reflex dev server if one is already running
   this branch's code; if none is running, start `uv run reflex run` in the
   background and stop it, by PID, when done. Do not stop or restart a server
   you did not start. For items you cannot carry out, list the steps and the
   expected result for the user. Tick only the items that were carried out,
   updating the PR body as in Phase 3.

3. If this turns up a problem, fix it as in Phase 5.

4. Then move to the next slice (back to Phase 2). Review each slice before
   starting any slice stacked on it, so that fixes land before more work is
   built on top. If a later slice's review needs a fix in an earlier slice,
   commit it on the earlier branch, then for each topmost branch above it run
   `git rebase --update-refs <earlier-branch> <top-branch>`, which moves every
   branch in between too. Re-run the pre-PR checks on each moved branch and
   push them with `git push --force-with-lease`. Slices that do not depend on
   the fixed one are untouched.

---

## Phase 7 — Summarize

Output a concise summary with:

- **PRs**: every PR for the issue, each as `<url>` — `<title>` (base
  `<branch>`), with the branch tree drawn as in Phase 1
- **Branches**: the slice branches
- **Changes**: 2–4 bullet points per PR describing what was implemented
- **Review findings** (per PR):
  - Must-fix items addressed: list them
  - Suggestions applied: list them (or "none")
  - Suggestions skipped: list them with reasons (or "none")
- **Checks**: for the final push of each branch, whether the pre-PR checks and CI
  passed (or that CI has not run, for a stacked PR)
- **Left for you**: the test-plan items that only the user can carry out, with
  steps and expected results. The issue is not done until the user accepts it,
  so do not call it complete.
- **Merging**: say which PRs can merge in any order (those based on `main`)
  and which must wait for the PR they depend on. After a squash merge of a PR
  that others are stacked on, each stack above it must be moved onto `main`
  with `git rebase --update-refs --onto main <merged-branch> <top-branch>` (the
  local branch still points at the merged commits) and pushed with
  `--force-with-lease`; offer to do it.
