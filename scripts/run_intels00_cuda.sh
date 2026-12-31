#!/usr/bin/env bash
# Safe acceptance test. Never starts training, a full sweep, or a robot.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
py="${CPG_PYTHON:-/home/guba_av/.conda/envs/isaacsim6_gui/bin/python}"
if [[ ! -x "$py" && -z "${CPG_PYTHON:-}" ]]; then py="$(command -v python3)"; fi
export CPG_PYTHON="$py" PYTHONUNBUFFERED=1
exec "$py" -m intels00.fast.acceptance "$@"
