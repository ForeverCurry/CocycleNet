#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  printf 'Usage: %s CONFIG VARIANT [TRAIN_ARGS...]\n' "$0" >&2
  exit 2
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"
CONFIG="$1"
VARIANT="$2"
shift 2
SYSTEM="$(basename "$CONFIG" .json)"
DATA_VARIABLE="${SYSTEM^^}_DATA"
case "$SYSTEM" in
  pendulum) DEFAULT_DATA="${PENDULUM_SOURCE_DATA:-dataset/Pendulum/Pendulum.npy}" ;;
  lorenz) DEFAULT_DATA="dataset/Lorenz/Lorenz.npy" ;;
  ks) DEFAULT_DATA="dataset/KS/KS_8pi.npy" ;;
  *) printf 'Unknown system config: %s\n' "$SYSTEM" >&2; exit 2 ;;
esac
DATA_PATH="${!DATA_VARIABLE:-$DEFAULT_DATA}"
DEVICE="${DEVICE:-cuda:0}"
NAME="${SYSTEM}_${VARIANT}"
OVERRIDES=(--set "name=\"$NAME\"")

case "$VARIANT" in
  no_convex) OVERRIDES+=(--set 'model.mixing="signed"') ;;
  euler) OVERRIDES+=(--set 'model.evolution="euler"') ;;
  direct_matrix) OVERRIDES+=(--set 'model.dynamics="direct_k"' --set 'training.gate_noise.enabled=false') ;;
  alpha_0p01) OVERRIDES+=(--set 'model.cayley_coefficient=0.1') ;;
  alpha_0p05) OVERRIDES+=(--set 'model.cayley_coefficient=0.5') ;;
  alpha_0p10) OVERRIDES+=(--set 'model.cayley_coefficient=1.0') ;;
  complex_state)
    if [[ "$SYSTEM" == "lorenz" ]]; then
      printf 'complex_state requires an even state dimension\n' >&2
      exit 2
    fi
    OVERRIDES+=(--set 'model.complex=true')
    ;;
  stable_gate_output) OVERRIDES+=(--set 'model.gate_stable=true') ;;
  *) printf 'Unknown ablation variant: %s\n' "$VARIANT" >&2; exit 2 ;;
esac

python -m exp.run train \
  --config "$CONFIG" \
  --data "$DATA_PATH" \
  --device "$DEVICE" \
  "${OVERRIDES[@]}" "$@"
