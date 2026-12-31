#!/usr/bin/env bash
# Run from any directory. No installation or modification of Isaac Lab.
set -euo pipefail
cd "$(dirname "$0")/.."
py="${CPG_PYTHON:-/home/guba_av/.conda/envs/isaacsim6_gui/bin/python}"
if [[ ! -x "$py" && -z "${CPG_PYTHON:-}" ]]; then py="$(command -v python3)"; fi
export PYTHONPATH="$PWD:$PWD/exts/cpg${PYTHONPATH:+:$PYTHONPATH}"
export HEADLESS=1 LIVESTREAM=0 XR=0 PYTHONUNBUFFERED=1
unset DISPLAY WAYLAND_DISPLAY
case "${1:-check}" in
  check)
    if (( $# > 2 )); then echo 'Usage: bash noisebench/server.sh check [new_folder]' >&2; exit 2; fi
    mkdir -p results/noise
    dst="${2:-$(mktemp -d results/noise/check_XXXXXXXX)}"
    echo "Output $dst"
    "$py" -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'
    "$py" -m noisebench.parity --engine cuda
    "$py" -m noisebench.campaign --root "$dst" --profile smoke --updates 4 \
      --train-envs 8 --eval-envs 8 --terrains flat rough --execute
    echo "Verified 4 training and 8 evaluation jobs. Inspect gait separately in $dst."
    ;;
  campaign|report|theory|parity)
    tool="$1"; shift; exec "$py" -m "noisebench.$tool" "$@" ;;
  train|eval|tonic)
    exec "$py" -m noisebench "$@" ;;
  *) echo 'Use check, campaign, report, theory, parity, train, eval or tonic.' >&2; exit 2 ;;
esac
