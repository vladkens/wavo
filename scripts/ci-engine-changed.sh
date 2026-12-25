#!/bin/sh
# Usage: scripts/ci-engine-changed.sh
#
# Prints for CI whether HEAD changes more than the CLI, its server's test and docs against its first
# parent (a pull request's base, or main before a squash merge): true runs the model tests and the
# speed check, false leaves them out. Also true when there is no parent to compare with.
set -eu
files=$(git diff --name-only --no-renames HEAD^1 HEAD) || { echo true; exit 0; }
rest=$(echo "$files" \
  | grep -vE '^(src/cli/|docs/|results/|tests/serve\.rs$|[^/]+\.md$|LICENSE$|Dockerfile$)' || true)
if [ -n "$rest" ]; then echo true; else echo false; fi
