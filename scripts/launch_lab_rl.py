"""Run the installed Isaac Lab RL launcher, registering this extension.

No installed Isaac Lab source is modified. Lab 3's official external_callback
is preferred; legacy launchers receive one in-memory task registration call.
"""
from pathlib import Path
import argparse,ast,runpy,sys
import importlib.metadata
import importlib.util
import shlex

ROOT=Path(__file__).resolve().parents[1]

def installed_isaaclab_root():
    """Find the source checkout of the isaaclab loaded by this Python."""
    spec = importlib.util.find_spec("isaaclab")
    if spec is None or spec.origin is None:
        return None
    for parent in Path(spec.origin).resolve().parents:
        launcher = parent / "scripts/reinforcement_learning/rsl_rl/train.py"
        if (parent / "isaaclab.sh").is_file() and launcher.is_file():
            return parent
    return None


def required_rsl_requirement(training_launcher):
    """Read the installed Lab's declaration without importing Isaac Sim."""
    tree = ast.parse(training_launcher.read_text(encoding="utf-8"), str(training_launcher))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        if any(isinstance(target, ast.Name) and target.id == "RSL_RL_VERSION" for target in targets):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                return "rsl-rl-lib==" + node.value.value
    raise ValueError(f"RSL_RL_VERSION was not found in {training_launcher}")


def check_rsl_dependency(requirement):
    minimum = requirement.split("==", 1)[1]
    command = shlex.join([sys.executable, "-m", "pip", "install", requirement])
    try:
        installed = importlib.metadata.version("rsl-rl-lib")
    except importlib.metadata.PackageNotFoundError:
        raise SystemExit(
            f"RSL-RL package metadata is missing in {sys.executable}.\n"
            f"Required by the selected Isaac Lab launcher: {requirement}\n"
            f"Install in that same Python environment:\n{command}"
        ) from None
    from packaging.version import Version

    if Version(installed) < Version(minimum):
        raise SystemExit(f"RSL-RL {installed} is below {minimum}.\n{command}")


def legacy_registration_tree(source,filename):
    tree=ast.parse(source,filename)
    for i,node in enumerate(tree.body):
        if isinstance(node,ast.Import) and any(x.name in ('isaaclab_tasks','cpg.tasks') for x in node.names):
            added=ast.parse('from modules.multiclock_registration import register_callback\nregister_callback()').body
            tree.body[i+1:i+1]=added
            return ast.fix_missing_locations(tree)
    raise RuntimeError('Unsupported legacy launcher: safe task registration location not found')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--isaaclab',required=True,type=Path)
    parser.add_argument('--mode',choices=['train','play'],default='train')
    parser.add_argument('--kit-first', action=argparse.BooleanOptionalAction, default=None,
                        help='Start Kit before modern task config loading; automatic for Izh/MultiClock CPG tasks.')
    parser.add_argument('--training-manifest', type=Path,
                        help='Capture the initial and final policies for a before/after video.')
    parser.add_argument('--print-rsl-requirement',action='store_true',
                        help='Print the installed Lab training script requirement without launching Isaac.')
    parser.add_argument('--print-installed-lab-root',action='store_true',
                        help='Print the source checkout used by this Python without launching Isaac.')
    args,forward=parser.parse_known_args()
    installed_root = installed_isaaclab_root()
    if args.print_installed_lab_root:
        if installed_root is None:
            raise SystemExit("Could not find the source checkout used by this Python. Run check-env.")
        print(installed_root)
        return
    if installed_root is not None and args.isaaclab.resolve() != installed_root:
        raise SystemExit(
            f"The requested Isaac Lab is {args.isaaclab.resolve()}, but this Python loads {installed_root}.\n"
            f"Set ISAACLAB_ROOT={shlex.quote(str(installed_root))} and use that --isaaclab path."
        )
    if forward and forward[0]=='--':forward=forward[1:]
    target=args.isaaclab.resolve()/'scripts'/'reinforcement_learning'/'rsl_rl'/f'{args.mode}.py'
    if not target.is_file():raise FileNotFoundError(target)
    requirement = required_rsl_requirement(target.with_name("train.py"))
    if args.print_rsl_requirement:
        print(requirement)
        return
    check_rsl_dependency(requirement)
    if args.training_manifest is not None and args.mode != 'train':
        raise ValueError('--training-manifest is only supported in train mode')
    if '--external_callback' in forward:raise ValueError('Registration callback is owned by this launcher')
    source=target.read_text(encoding='utf-8')
    sys.path[:0]=[str(target.parent),str(ROOT),str(ROOT/'exts'/'cpg')]
    sys.argv=[str(target)]+forward
    if '--external_callback' in source:
        sys.argv+=['--external_callback','modules.multiclock_registration.register_callback']
        from modules.kit_startup import is_cpg_task, kit_first
        early_kit = is_cpg_task(forward) if args.kit_first is None else args.kit_first
        if early_kit:
            with kit_first(forward):
                if args.training_manifest is None:
                    runpy.run_path(str(target),run_name='__main__')
                else:
                    from modules.training_capture import capture_training
                    with capture_training(args.training_manifest):
                        runpy.run_path(str(target),run_name='__main__')
        else:
            if args.training_manifest is not None:
                raise ValueError('--training-manifest requires --kit-first')
            runpy.run_path(str(target),run_name='__main__')
    else:
        if args.training_manifest is not None:
            raise ValueError('--training-manifest requires a modern Isaac Lab RSL-RL launcher')
        code=compile(legacy_registration_tree(source,str(target)),str(target),'exec')
        exec(code,{'__name__':'__main__','__file__':str(target)})

if __name__=='__main__':main()
