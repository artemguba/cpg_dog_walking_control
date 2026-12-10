"""Analyse a finished Go2 movie's saved telemetry without launching Isaac."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.showcase_diagnostics import diagnose_job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--stage", choices=("before", "after"), default="after")
    parser.add_argument("--recording-dir", type=Path, help="Separate replay directory, checked against the job's checkpoint")
    args = parser.parse_args()
    report = diagnose_job(args.job, args.stage, args.recording_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
