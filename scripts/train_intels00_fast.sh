#!/usr/bin/env bash
# One fresh, reproducible PPO run. CUDA equivalence is checked inside the actual
# training environment before the runner can make its first policy update.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
py="${CPG_PYTHON:-/home/guba_av/.conda/envs/isaacsim6_gui/bin/python}"
export CPG_PYTHON="$py"
if [[ ! -x "$py" ]]; then echo "Set CPG_PYTHON to the Isaac Python executable" >&2; exit 2; fi
iterations="${1:-1000}"
if (( $# > 1 )) || [[ ! "$iterations" =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: bash scripts/train_intels00_fast.sh [iterations]" >&2
    exit 2
fi
mkdir -p results/intels00
out="$(mktemp -d "$PWD/results/intels00/ppo_live_XXXXXXXX")"
run="tonic_go2_y_live_seed1_${out##*_}"
echo "[INTELS] Training output $out"
echo "[INTELS] 256 environments, $iterations updates, seed 1. Checkpoints every 25 updates."
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then git rev-parse HEAD > "$out/revision.txt"; fi
bash scripts/train_go2_tonic.sh --num_envs 256 --max_iterations "$iterations" --seed 1 \
    --run_name "$run" --logger tensorboard --training-manifest "$out/training.json" \
    env.tonic_live_cpg=true agent.save_interval=25 2>&1 | tee "$out/train.log"
# Kit can exit with status 0 before the training hook completes.
"$py" - "$out" "$iterations" <<'PY'
from pathlib import Path
import json
import sys

out = Path(sys.argv[1])
log = (out / "train.log").read_text(errors="replace")
for marker in ("[INTELS] PASS live CPG", "[INTELS] Stateful CUDA enabled",
               "[CPG] Go2 foot geometry verified", "[CPG] Tonic policy/critic velocities from live PhysX"):
    if marker not in log:
        raise SystemExit(f"Run unverified, missing {marker} in {out / 'train.log'}")
info = json.loads((out / "training.json").read_text())
if info.get("status") != "completed" or info.get("completed_iterations") != int(sys.argv[2]):
    raise SystemExit(f"Incomplete training. Inspect {out / 'training.json'}")
model = Path(info["final_checkpoint"])
if not model.is_file() or not (model.parent / "params/env.yaml").is_file():
    raise SystemExit("Missing checkpoint or configuration")
print("[INTELS] PPO completed. Evaluate speed and contacts separately.")
print("Final checkpoint", model)
print("Training report", out / "training.json")
PY
