#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_ROOT"
python -m exp.run train --config configs/pendulum.json \
  --data "${PENDULUM_SOURCE_DATA:-dataset/Pendulum/Pendulum.npy}" \
  --set 'name="pendulum_alpha_0p01"' \
  --set 'model.cayley_coefficient=0.1'
