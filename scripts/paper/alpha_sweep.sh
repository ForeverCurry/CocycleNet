#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  printf 'Usage: %s CONFIG\n' "$0" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../ablations" && pwd)"
for VARIANT in alpha_0p01 alpha_0p05 alpha_0p10; do
  bash "$SCRIPT_DIR/run_config.sh" "$1" "$VARIANT"
done
