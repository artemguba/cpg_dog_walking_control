#!/usr/bin/env python3
"""Launch existing Isaac Lab skrl flat/rough tasks from one explicit repository."""
import argparse
import os
from pathlib import Path
import runpy
import shlex
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('mode', choices=('train', 'play'))
    parser.add_argument('terrain', choices=('flat', 'rough'))
    parser.add_argument('--repo', type=Path, default=Path.home() / 'IsaacLab3')
    parser.add_argument('--dry-run', action='store_true')
    args, extra = parser.parse_known_args()
    if any(x == '--task' or x.startswith('--task=') for x in extra):
        parser.error('The terrain argument selects --task')
    repo = args.repo.expanduser().resolve()
    script = repo / 'scripts/reinforcement_learning/skrl' / (args.mode + '.py')
    task = 'Isaac-Velocity-' + args.terrain.title() + '-Unitree-Go2' + ('-Play' if args.mode == 'play' else '') + '-v0'
    argv = [str(script), '--task', task, *extra]
    print(shlex.join([sys.executable, *argv]), flush=True)
    if args.dry_run:
        return
    if not (repo / 'isaaclab.sh').is_file() or not script.is_file():
        parser.error('Missing Isaac Lab scripts at ' + str(repo))
    # Avoid the older IsaacLab playback API that failed in the conversation.
    if 'set_running_mode(' in script.read_text(encoding='utf-8'):
        parser.error('Legacy skrl script detected; use the working IsaacLab3 checkout')
    os.chdir(repo)
    sys.path.insert(0, str(script.parent))
    sys.argv = argv
    runpy.run_path(str(script), run_name='__main__')


if __name__ == '__main__':
    main()
