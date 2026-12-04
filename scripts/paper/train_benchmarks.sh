#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for SYSTEM in pendulum lorenz ks; do
  bash "$SCRIPT_DIR/train_benchmark.sh" "$SYSTEM" "$@"
done
