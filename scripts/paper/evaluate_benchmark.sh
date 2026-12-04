#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 5 || $# -gt 6 ]]; then
  printf 'Usage: %s SYSTEM CHECKPOINT DATA POINTS DOWNSAMPLE [test-only]\n' "$0" >&2
  exit 2
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"
SYSTEM="$1"
CHECKPOINT="$2"
DATA="$3"
POINTS="$4"
DOWNSAMPLE="$5"
DEVICE="${DEVICE:-cuda:0}"
EXTRA_ARGS=()
if [[ "${6:-}" == "test-only" ]]; then
  EXTRA_ARGS+=(--test-only)
fi

python -m exp.run evaluate \
  --config "configs/${SYSTEM}.json" \
  --checkpoint "$CHECKPOINT" \
  --data "$DATA" \
  --points "$POINTS" \
  --downsample "$DOWNSAMPLE" \
  --device "$DEVICE" \
  "${EXTRA_ARGS[@]}"
