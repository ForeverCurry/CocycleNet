#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  printf 'Usage: %s SYSTEM [EVALUATE_ARGS...]\n' "$0" >&2
  exit 2
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"
SYSTEM="$1"
shift
EXTRA_ARGS=()
case "$SYSTEM" in
  pendulum)
    CHECKPOINT="checkpoints/pendulum/CocycleNet/best.pt"
    DATA="${PENDULUM_TEST_DATA:-dataset/Pendulum/test_50s/test.npy}"
    EXTRA_ARGS=(--test-only --points 1001 --downsample 5 --batch-size 4000)
    ;;
  lorenz)
    CHECKPOINT="checkpoints/lorenz/CocycleNet/best.pt"
    DATA="${LORENZ_DATA:-dataset/Lorenz/Lorenz.npy}"
    ;;
  ks)
    CHECKPOINT="checkpoints/KS/CocycleNet/best.pt"
    DATA="${KS_DATA:-dataset/KS/KS_8pi.npy}"
    ;;
  *) printf 'Unknown system: %s\n' "$SYSTEM" >&2; exit 2 ;;
esac

exec python -m exp.run evaluate --config "configs/${SYSTEM}.json" \
  --checkpoint "$CHECKPOINT" --data "$DATA" --device "${DEVICE:-cuda:0}" \
  "${EXTRA_ARGS[@]}" "$@"
