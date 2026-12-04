#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_ROOT"
python -m exp.run train --config configs/pendulum.json \
  --data "${PENDULUM_SOURCE_DATA:-dataset/Pendulum/Pendulum.npy}" \
  --set 'name="pendulum_stable_gate_output"' \
  --set 'model.gate_stable=true'
