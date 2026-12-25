#!/bin/sh
# Usage: scripts/if-engine-changed.sh COMMAND...
#
# Runs COMMAND in CI unless HEAD changes only the CLI, its server's test and docs against its first
# parent (a pull request's base, or main before a squash merge). Also runs it without a parent.
set -eu
if files=$(git diff --name-only --no-renames HEAD^1 HEAD) && ! echo "$files" \
  | grep -qvE '^(src/cli/|docs/|results/|tests/serve\.rs$|[^/]+\.md$|LICENSE$|Dockerfile$)'; then
  echo "Skipped, the engine didn't change: $*"
  exit 0
fi
exec "$@"
