#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/../run_config.sh" configs/pendulum.json direct_matrix "$@"
