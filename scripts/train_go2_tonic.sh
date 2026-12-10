#!/usr/bin/env bash
set -euo pipefail
CPG_PACKAGE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$CPG_PACKAGE_ROOT"
CPG_PYTHON="${CPG_PYTHON:-/home/guba_av/.conda/envs/isaacsim6_gui/bin/python}"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/home/guba_av/IsaacLab3}"
export HEADLESS=1 LIVESTREAM=0 XR=0
unset DISPLAY WAYLAND_DISPLAY
"$CPG_PYTHON" -u -X faulthandler scripts/launch_lab_rl.py \
  --isaaclab "$ISAACLAB_ROOT" --kit-first --mode train \
  --task Izh-CPG-Tonic-Flat-Unitree-Go2-v1 --device cuda:0 \
  --num_envs 8 --max_iterations 2 --seed 1 --run_name tonic_smoke_seed1 \
  --viz none agent.experiment_name=cpg_izh_go2_tonic_v1 "$@"
