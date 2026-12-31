#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
python_bin="${CPG_PYTHON:-/home/guba_av/.conda/envs/isaacsim6_gui/bin/python}"
if [[ ! -x "$python_bin" && -z "${CPG_PYTHON:-}" ]]; then python_bin="$(command -v python3)"; fi
lab="${ISAACLAB_ROOT:-/home/guba_av/IsaacLab3}"
export PYTHONPATH="$root:$root/exts/cpg${PYTHONPATH:+:$PYTHONPATH}"
export HEADLESS=1 LIVESTREAM=0 XR=0
unset DISPLAY WAYLAND_DISPLAY
# As in the original sweep, installed Isaac Lab packages are preferred.
# For a source checkout, append actual package directories, never a stub.
for pkg in isaaclab isaaclab_tasks isaaclab_rl isaaclab_assets isaaclab_mimic; do
    if [[ -d "$lab/source/$pkg/$pkg" ]]; then export PYTHONPATH="$PYTHONPATH:$lab/source/$pkg"; fi
done
exec "$python_bin" -u -X faulthandler -m intels00 "$@"
