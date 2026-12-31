#!/usr/bin/env bash
# Validate this checkout before starting any fixed-input Go2 network sweeps.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
py="${CPG_PYTHON:-/home/guba_av/.conda/envs/isaacsim6_gui/bin/python}"
if [[ ! -x "$py" && -z "${CPG_PYTHON:-}" ]]; then py="$(command -v python3)"; fi
export CPG_PYTHON="$py"
case "$*" in
    "")    engine=cuda; check=--scale ;;
    --cpu) engine=cpp;  check=--cpu ;;
    *) echo "Usage: bash scripts/run_intels00_study.sh [--cpu]" >&2; exit 2 ;;
esac
mkdir -p results/intels00
out="$(mktemp -d "$PWD/results/intels00/study_${engine}_XXXXXXXX")"
echo "Study $out"
bash scripts/run_intels00_cuda.sh "$check" --output "$out/acceptance"
for profile in pilot boundary; do
    bash scripts/run_intels00.sh --mode neural --profile "$profile" --engine "$engine" \
        --topologies none chain ring star full --output "$out/$profile"
    bash scripts/run_intels00.sh --summarize --verify --output "$out/$profile"
done

# Check all six repeated pairs and four reference corners per graph. Repeated
# observations are a consistency check and must not be added as new trials.
"$py" - "$out" <<'PY'
from pathlib import Path
import json
import sys
import tarfile

root = Path(sys.argv[1])
def read(p):
    return json.loads(p.read_text(encoding="utf-8"))

def cells(name):
    folder = root / name
    status = read(folder / "status.json")
    if not status["complete"] or not status["pairing_ok"]:
        raise SystemExit(f"Incomplete or unpaired experiment in {folder}")
    return {f.relative_to(folder) for f in folder.glob("*/*/result.json")}

overlap = cells("pilot") & cells("boundary")
if len(overlap) != 50:
    raise SystemExit(f"Unexpected number of shared cells: {len(overlap)}")
for rel in sorted(overlap):
    a, b = [read(root / name / rel) for name in ("pilot", "boundary")]
    if (a["diagnostics"]["initial_state_sha256"] != b["diagnostics"]["initial_state_sha256"]
            or a["episodes"] != b["episodes"]):
        raise SystemExit(f"Repeated cell mismatch: {rel}")

archive = root.with_name(root.name + "_report.tar.gz")
with tarfile.open(archive, "x:gz") as tar:
    for name in ("acceptance", "pilot", "boundary"):
        for p in sorted((root / name).iterdir()):
            if p.is_file() and p.suffix in {".json", ".csv", ".svg"}:
                tar.add(p, arcname=str(p.relative_to(root)))
    for name in ("native", "fast", "cached"):
        folder = root / "acceptance" / name
        for p in sorted(folder.glob("*.csv")):
            tar.add(p, arcname=str(p.relative_to(root)))
print("PASS: neural pilot + boundary. All 50 repeated batches matched.")
print("Study report", archive)
PY
