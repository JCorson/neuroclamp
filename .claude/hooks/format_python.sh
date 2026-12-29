#!/usr/bin/env bash
# PostToolUse hook: run `ruff format` on a Python file that was just edited, in
# this checkout or another worktree of it. Never blocks: a file that does not
# parse yet is left alone, and the commit hook reports it later.
# `ruff check --fix` is left out on purpose: it deletes imports not yet used.
f=$(jq -r '.tool_input.file_path // empty')
[[ $f == *.py && -f $f ]] || exit 0
common() { git -C "$1" rev-parse --path-format=absolute --git-common-dir 2>/dev/null; }
[[ $(common "$(dirname "$f")") == "$(common "$CLAUDE_PROJECT_DIR")" ]] || exit 0
PATH="$PATH:$HOME/.local/bin"
cd "$(dirname "$f")" && uvx ruff format --quiet --force-exclude "$f" 2>/dev/null
exit 0
