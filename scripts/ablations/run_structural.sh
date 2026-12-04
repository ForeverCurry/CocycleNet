#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  printf 'Usage: %s {pendulum|lorenz|ks} [TRAIN_ARGS...]\n' "$0" >&2
  exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
SYSTEM="$1"
shift
for VARIANT in no_convex euler direct_matrix; do
  bash scripts/ablations/run_config.sh "configs/${SYSTEM}.json" "$VARIANT" "$@"
done
