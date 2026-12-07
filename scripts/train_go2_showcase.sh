#!/usr/bin/env bash
set -euo pipefail
CPG_PACKAGE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$CPG_PACKAGE_ROOT"
export CPG_PYTHON="${CPG_PYTHON:-/home/guba_av/.conda/envs/isaacsim6_gui/bin/python}"
export ISAACLAB_ROOT="${ISAACLAB_ROOT:-/home/guba_av/IsaacLab3}"
exec "$CPG_PYTHON" -u scripts/run_go2_showcase.py "$@"
