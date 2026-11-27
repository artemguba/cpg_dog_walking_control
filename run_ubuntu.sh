#!/usr/bin/env bash
set -euo pipefail
CPG_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$CPG_ROOT"
CPG_PYTHON="${CPG_PYTHON:-/home/guba_av/.conda/envs/isaacsim6_gui/bin/python}"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/home/guba_av/IsaacLab}"
export PYTHONPATH="$CPG_ROOT:$CPG_ROOT/exts/cpg${PYTHONPATH:+:$PYTHONPATH}"
CPG_MODE="${1:-test}"
if (($#)); then shift; fi
case "$CPG_MODE" in
  check-env) exec "$CPG_PYTHON" scripts/check_environment.py --isaaclab "$ISAACLAB_ROOT" "$@" ;;
  test) exec "$CPG_PYTHON" -m unittest discover -s tests -v "$@" ;;
  neural) exec "$CPG_PYTHON" validation/calibrate_izh.py --dtype float32 --output results/neural_float32.json "$@" ;;
  smoke-a1) exec "$CPG_PYTHON" scripts/run_multiclock_smoke.py --task MultiClock-CPG-Flat-Unitree-A1-v0 --gain 0 --headless --output results/smoke_a1 "$@" ;;
  smoke-go2) exec "$CPG_PYTHON" scripts/run_multiclock_smoke.py --task MultiClock-CPG-Flat-Unitree-Go2-v0 --gain 2 --headless --output results/smoke_go2 "$@" ;;
  smoke-izh) exec "$CPG_PYTHON" scripts/run_multiclock_smoke.py --task Izh-CPG-Flat-Unitree-Go2-v0 --gain .1 --headless --output results/smoke_izh "$@" ;;
  sweep-go2) exec "$CPG_PYTHON" scripts/run_go2_hg_sweep.py "$@" ;;
  train-phase) exec "$CPG_PYTHON" scripts/launch_lab_rl.py --isaaclab "$ISAACLAB_ROOT" --mode train --task MultiClock-CPG-Flat-Unitree-Go2-v0 --num_envs 32 --max_iterations 10 --run_name phase_full --headless env.neural_h_s=.0002 env.spike_g_s=.0002 env.cpg_topology=full env.cpg_coupling_strength=2.0 "$@" ;;
  train-izh) exec "$CPG_PYTHON" scripts/launch_lab_rl.py --isaaclab "$ISAACLAB_ROOT" --mode train --task Izh-CPG-Flat-Unitree-Go2-v0 --num_envs 32 --max_iterations 10 --run_name izh_full --headless env.neural_h_s=.0002 env.spike_g_s=.0002 env.cpg_topology=full env.cpg_coupling_strength=.1 "$@" ;;
  play-phase) exec "$CPG_PYTHON" scripts/launch_lab_rl.py --isaaclab "$ISAACLAB_ROOT" --mode play --task MultiClock-CPG-Flat-Unitree-Go2-v0 --num_envs 8 env.neural_h_s=.0002 env.spike_g_s=.0002 env.cpg_topology=full env.cpg_coupling_strength=2.0 "$@" ;;
  play-izh) exec "$CPG_PYTHON" scripts/launch_lab_rl.py --isaaclab "$ISAACLAB_ROOT" --mode play --task Izh-CPG-Flat-Unitree-Go2-v0 --num_envs 8 env.neural_h_s=.0002 env.spike_g_s=.0002 env.cpg_topology=full env.cpg_coupling_strength=.1 "$@" ;;
  *) echo 'Modes: check-env test neural smoke-a1 smoke-go2 smoke-izh sweep-go2 train-phase train-izh play-phase play-izh' >&2; exit 2 ;;
esac
