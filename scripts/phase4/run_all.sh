#!/usr/bin/env sh
# Thin wrapper: every option is run_pipeline.py's (see its --help). Run from anywhere.
#   scripts/phase4/run_all.sh --stage all --budget full
cd "$(dirname "$0")/../.." || exit 1
export PYTHONUTF8=1
exec uv run python scripts/phase4/run_pipeline.py "$@"
