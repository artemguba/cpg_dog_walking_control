#!/usr/bin/env python3
"""Read-only export of this conversation's Go2 runs on the Ubuntu machine."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import zipfile

KNOWN = {
    'flat': ('IsaacLab3', 'unitree_go2_flat', '2026-10-21_22-00-42_ppo_torch', 36000),
    'rough': ('IsaacLab3', 'unitree_go2_rough', '2026-10-23_13-30-00_ppo_torch', 72000),
    'stairs': ('IsaacLab', 'unitree_go2_stairs_manual', '2026-10-23_17-07-47_ppo_torch', 36000),
    'wtw_flat': ('IsaacLab3', 'unitree_go2_wtw', '2026-10-21_23-52-34_ppo_torch', 72000),
}
SOURCES = (
    'source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/rough_env_cfg.py',
    'source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/flat_env_cfg.py',
    'source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py',
    'source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/agents/skrl_flat_ppo_cfg.yaml',
    'source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/agents/skrl_rough_ppo_cfg.yaml',
    'scripts/reinforcement_learning/skrl/train.py',
    'scripts/reinforcement_learning/skrl/play.py',
)


def sha256(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--home', type=Path, default=Path.home())
    parser.add_argument('--output', type=Path, default=Path.cwd() / ('go2_training_export_' + time.strftime('%Y%m%d_%H%M%S') + '.zip'))
    parser.add_argument('--run', action='append', default=[], metavar='KIND=PATH', help='Override flat/rough/stairs/wtw_flat, or add wtw_rough with its actual run directory')
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('Output already exists; choose a different --output')
    runs = {kind: (args.home / root / 'logs/skrl' / experiment / name, minimum) for kind, (root, experiment, name, minimum) in KNOWN.items()}
    for specification in args.run:
        if '=' not in specification:
            parser.error('--run requires KIND=PATH')
        kind, path = specification.split('=', 1)
        if kind not in (*KNOWN, 'wtw_rough'):
            parser.error('Unknown run kind: ' + kind)
        runs[kind] = (Path(path).expanduser().resolve(), KNOWN[kind][3] if kind in KNOWN else 1)
    manifest = {'format': 1, 'source': 'Ubuntu training export, current files; historical exactness requires params comparison', 'runs': {}, 'files': {}, 'runtime': {}}
    for name in ('isaaclab', 'isaacsim-core', 'torch', 'torchvision', 'torchaudio', 'skrl'):
        try:
            manifest['runtime'][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            manifest['runtime'][name] = None
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        def add(source, destination):
            nonlocal count
            manifest['files'][destination] = {'sha256': sha256(source), 'bytes': source.stat().st_size}
            archive.write(source, destination)
            count += 1

        for kind, (run, minimum) in runs.items():
            entry = {'run_path': str(run), 'expected_minimum_steps': minimum, 'weights': []}
            manifest['runs'][kind] = entry
            numbered = []
            for path in (run / 'checkpoints').glob('agent_*.pt'):
                match = re.fullmatch(r'agent_(\d+)\.pt', path.name)
                if match and path.is_file():
                    numbered.append((int(match[1]), path))
            if not numbered or max(numbered)[0] < minimum:
                entry['status'] = 'missing_or_incomplete'
                continue
            steps, last = max(numbered)
            entry.update(status='exported', last_steps=steps)
            selected = [last]
            best = run / 'checkpoints/best_agent.pt'
            if best.is_file():
                selected.append(best)
            for path in selected:
                destination = f'models/{kind}/{path.name}'
                add(path, destination)
                entry['weights'].append(destination)
            for name in ('agent.yaml', 'env.yaml'):
                path = run / 'params' / name
                if path.is_file():
                    add(path, f'models/{kind}/params/{name}')
            entry['params_complete'] = all((run / 'params' / name).is_file() for name in ('agent.yaml', 'env.yaml'))
        for root_name in ('IsaacLab3', 'IsaacLab'):
            root = args.home / root_name
            if not root.is_dir():
                continue
            for relative in SOURCES:
                path = root / relative
                if path.is_file():
                    add(path, f'ubuntu_code/{root_name}/{relative}')
            bundle = root / 'go2_wtw_bundle'
            if bundle.is_dir():
                for path in sorted(bundle.rglob('*')):
                    if path.is_file() and path.suffix in ('.py', '.txt', '.md', '.yaml', '.json') and '__pycache__' not in path.parts:
                        add(path, f'ubuntu_code/{root_name}/go2_wtw_bundle/{path.relative_to(bundle).as_posix()}')
            result = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True, capture_output=True)
            manifest.setdefault('git_commits', {})[root_name] = result.stdout.strip() if result.returncode == 0 else None
        archive.writestr('collection_manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'archive': str(output), 'sha256': sha256(output), 'files': count, 'runs': {k: v['status'] for k, v in manifest['runs'].items()}}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
