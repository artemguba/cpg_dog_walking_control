"""Headless Go2 worker. No Isaac imports during validation or --help."""
import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PARENT = "9b1ca72413cd7376d29447b99576aa0746f095c9"


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    for name in ("train", "eval", "tonic"):
        cmd = modes.add_parser(name)
        cmd.add_argument("--output", required=True, type=Path)
        cmd.add_argument("--device", default="cuda:0")
        cmd.add_argument("--seed", type=int, default=101 if name == "train" else 50001)
        cmd.add_argument("--num-envs", type=int, default=8)
        if name != "tonic":
            cmd.add_argument("--kind", choices=("izh", "phase", "gru", "snn"), required=True)
        if name == "train":
            cmd.add_argument("--updates", type=int, default=2)
            cmd.add_argument("--training", choices=("robust", "clean"), default="robust")
            cmd.add_argument("--spike-feedback", type=float, choices=(0., .1), default=0.)
            cmd.set_defaults(terrain="flat", profile="train")
        else:
            cmd.add_argument("--checkpoint", type=Path, required=True)
            cmd.add_argument("--profile", choices=("pilot", "smoke", "primary", "stress"), default="smoke")
            cmd.add_argument("--terrain", choices=("flat",) if name == "tonic" else ("flat", "rough"),
                             default="flat")
            cmd.add_argument("--traces", type=int, default=2)
    return p


def check_tonic(path):
    """The original RSL checkpoint is accepted only with its training sidecar."""
    import yaml
    sidecar = path.parent / "params" / "env.yaml"
    data = yaml.load(sidecar.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    for key, target in (("cpg_fixed_current", 5.), ("neural_h_s", .00005), ("spike_g_s", .0001),
                        ("action_space", 20), ("observation_space", 88), ("decimation", 4),
                        ("action_scale", .5), ("cpg_coupling_strength", .1)):
        if not math.isclose(float(data.get(key, "nan")), target):
            raise ValueError(f"Tonic checkpoint mismatch: {key}")
    if (data.get("cpg_backend") != "izh" or data.get("cpg_topology") != "full"
            or float((data.get("cpg_config") or {}).get("hip_y_left_sign", -1)) != 1
            or not math.isclose(float((data.get("sim") or {}).get("dt", "nan")), .005)):
        raise ValueError("Wrong tonic backend, hip geometry, topology or dt")
    neuron = data.get("cpg_izh_config")
    if neuron not in (None, "None", "null", {}) and not (isinstance(neuron, dict) and set(neuron) == {"seed"}):
        raise ValueError("Custom neuron settings require a matching controller")
    return sidecar


def prepare(args):
    from modules.training_capture import sha256
    if args.num_envs < 1 or not 0 <= args.seed < 2**31 or getattr(args, "updates", 1) < 1:
        raise ValueError("Invalid seed, update or environment count")
    if getattr(args, "traces", 0) < 0:
        raise ValueError("Negative trace count")
    args.output = args.output.resolve()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use a new or empty output directory")
    steps = 1000 if args.mode == "train" else 125 if args.profile == "smoke" else 1500
    meta = dict(parent=PARENT, seed=args.seed, num_envs=args.num_envs, steps=steps,
                terrain=args.terrain, profile=args.profile, device=args.device,
                interface="tonic88" if args.mode == "tonic" else "matched45",
                kind=getattr(args, "kind", "tonic"), dt=.02, startup_ticks=50)
    if args.mode == "train":
        meta.update(train_seed=args.seed, training=args.training, spike_feedback=args.spike_feedback,
                    budget=48 * args.num_envs * args.updates, updates=args.updates)
    else:
        args.checkpoint = args.checkpoint.resolve()
        digest = sha256(args.checkpoint)
        meta.update(checkpoint_sha256=digest, trace_count=min(args.traces, args.num_envs))
        if args.mode == "tonic":
            meta.update(training_env_sha256=sha256(check_tonic(args.checkpoint)))
        else:
            info = json.loads((args.checkpoint.parent / "training.json").read_text(encoding="utf-8"))
            if (info.get("schema") != 1 or info.get("complete") is not True
                    or info.get("interface") != "matched45" or info.get("kind") != args.kind
                    or info.get("checkpoint_sha256") != digest or info.get("spike_feedback") not in (0., .1)
                    or info.get("training") not in ("clean", "robust")
                    or info.get("budget") != info["updates"] * info["num_envs"] * 48):
                raise ValueError("Incompatible checkpoint or incomplete training record")
            meta.update({k: info[k] for k in ("train_seed", "budget", "training", "spike_feedback")})
            meta.update(training_source=info.get("source_sha256"))
    return meta


def provenance(revision=True):
    packages = {}
    for name in ("isaacsim", "isaaclab", "rsl-rl-lib", "numpy", "torch"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    h = hashlib.sha256()
    for folder in ("noisebench", "modules", "intels00", "exts/cpg/cpg"):
        for p in sorted((ROOT / folder).rglob("*")):
            if p.suffix in (".py", ".cu"):
                h.update(p.relative_to(ROOT).as_posix().encode())
                h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    try:
        rev = (subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip() if revision else None)
    except (OSError, subprocess.SubprocessError):
        rev = None
    return dict(revision=rev, source_sha256=h.hexdigest(), packages=packages)


def main(argv=None):
    args = parser().parse_args(argv)
    sys.path.insert(0, str(ROOT / "exts/cpg"))
    lab = Path(os.environ.get("ISAACLAB_ROOT", "/home/guba_av/IsaacLab3"))
    for name in ("isaaclab", "isaaclab_tasks", "isaaclab_rl", "isaaclab_assets", "isaaclab_mimic"):
        path = lab / "source" / name
        if (path / name).is_dir():
            sys.path.append(str(path))
    meta = prepare(args)
    meta.update(provenance())
    from modules.training_capture import write_json
    from modules.kit_startup import kit_first
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "requested.json", meta)
    opts = ["--viz", "none", "--device", args.device]
    sys.argv = [sys.argv[0], *opts]
    with kit_first(opts, force_headless=True):
        from .isaac import run
        run(args, meta)


if __name__ == "__main__":
    main()
