#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  printf 'Usage: %s SYSTEM [TRAIN_ARGS...]\n' "$0" >&2
  exit 2
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"
SYSTEM="$1"
shift
case "$SYSTEM" in
  pendulum) DATA="${PENDULUM_DATA:-${PENDULUM_SOURCE_DATA:-dataset/Pendulum/Pendulum.npy}}" ;;
  lorenz) DATA="${LORENZ_DATA:-dataset/Lorenz/Lorenz.npy}" ;;
  ks) DATA="${KS_DATA:-dataset/KS/KS_8pi.npy}" ;;
  *) printf 'Unknown system: %s\n' "$SYSTEM" >&2; exit 2 ;;
esac

exec python -m exp.run train --config "configs/${SYSTEM}.json" \
  --data "$DATA" --device "${DEVICE:-cuda:0}" "$@"
