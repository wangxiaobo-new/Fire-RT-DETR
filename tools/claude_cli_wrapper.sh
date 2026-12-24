#!/usr/bin/env bash
# Locate the Claude Code native CLI binary (VSCode extension bundle or PATH)
# and exec it. Used by ARIS claude-review MCP bridge via $CLAUDE_BIN.
set -euo pipefail

if [[ -n "${CLAUDE_BIN_OVERRIDE:-}" && -x "${CLAUDE_BIN_OVERRIDE}" ]]; then
  exec "${CLAUDE_BIN_OVERRIDE}" "$@"
fi

if command -v claude >/dev/null 2>&1; then
  exec claude "$@"
fi

bin=""
shopt -s nullglob
cands=(
  "$HOME"/.vscode-server/extensions/anthropic.claude-code-*/resources/native-binary/claude
  /root/.vscode-server/extensions/anthropic.claude-code-*/resources/native-binary/claude
  /home/wxb/.vscode-server/extensions/anthropic.claude-code-*/resources/native-binary/claude
)
# Prefer the newest version-sorted candidate that is executable.
while IFS= read -r line; do
  if [[ -x "$line" ]]; then bin="$line"; fi
done < <(printf '%s\n' "${cands[@]}" | sort -V)
shopt -u nullglob

if [[ -z "$bin" ]]; then
  echo "claude_cli_wrapper.sh: Claude Code CLI binary not found; set CLAUDE_BIN_OVERRIDE" >&2
  exit 127
fi
exec "$bin" "$@"
