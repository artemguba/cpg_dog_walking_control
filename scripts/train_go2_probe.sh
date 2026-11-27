#!/usr/bin/env bash
set -euo pipefail
CPG_PACKAGE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$CPG_PACKAGE_ROOT"
CPG_PYTHON="${CPG_PYTHON:-/home/guba_av/.conda/envs/isaacsim6_gui/bin/python}"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/home/guba_av/IsaacLab3}"
mkdir -p results
CPG_PROBE_LOG="$CPG_PACKAGE_ROOT/results/train_probe_sensorfix_$(date +%Y%m%d_%H%M%S).log"
printf 'Journal: %s\n' "$CPG_PROBE_LOG"
"$CPG_PYTHON" -u -X faulthandler scripts/launch_lab_rl.py \
  --isaaclab "$ISAACLAB_ROOT" --kit-first --mode train \
  --task Izh-CPG-Flat-Unitree-Go2-v0 --device cuda:0 \
  --num_envs 8 --max_iterations 2 --seed 1 --run_name probe_sensorfix_seed1 \
  --viz none agent.experiment_name=cpg_izh_go2_article \
  env.sim.dt=0.005 env.decimation=4 env.sim.render_interval=4 \
  env.motor_update_period_s=0.005 env.contact_sensor.update_period=0.005 \
  env.height_scanner.update_period=0.02 env.reflex_h_s=0.001 \
  env.neural_h_s=0.00005 env.spike_g_s=0.0001 \
  env.cpg_topology=full env.cpg_coupling_strength=0.1 \
  env.enable_reflex_network=true env.enable_exteroception=false \
  "$@" 2>&1 | tee "$CPG_PROBE_LOG"
