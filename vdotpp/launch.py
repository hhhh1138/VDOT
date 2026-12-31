"""Lightweight unified VDOT / VDOT++ task router. No CUDA or model imports for --help/--dry-run."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

from vdotpp.config import VALID_METHODS, normalize_method_name

PACKAGE = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE.parent


def _resolve_preset_config(name: str) -> Path:
    top_level = REPO_ROOT / "configs" / f"{name}.yaml"
    if top_level.is_file():
        return top_level.resolve()
    packaged = PACKAGE / "configs" / f"{name}.yaml"
    return packaged.resolve()


def build_parser():
    parser = argparse.ArgumentParser(description="Unified VDOT / VDOT++ training and inference")
    parser.add_argument("command", choices=["train", "infer"])
    parser.add_argument(
        "--method",
        choices=list(VALID_METHODS),
        default=None,
        help="Override config 'method' ('vdotpp': asymmetric UOT + L1, 'vdot': balanced OT + squared L2, 'custom': manual)",
    )
    parser.add_argument("--task", choices=["t2v", "i2v", "vace"], default="t2v")
    parser.add_argument("--config", type=Path, help="Explicit training YAML (absolute or relative to current directory)")
    parser.add_argument("--nproc", type=int, default=4, help="Training processes per node")
    parser.add_argument("--models-root", type=Path, help="Parent of Wan2.1 model directories")
    parser.add_argument("--data-index", type=Path, help="T2V/I2V JSON or VACE CSV")
    parser.add_argument("--data-root", type=Path, help="Root for relative precomputed tensor paths")
    parser.add_argument("--gt-root", type=Path, help="VACE target video directory")
    parser.add_argument("--output", type=Path, help="Local training checkpoint directory")
    parser.add_argument("--wandb", action="store_true", help="Enable W&B; use WANDB_API_KEY")
    parser.add_argument("--dry-run", action="store_true", help="Print command without loading models")
    return parser


def build_command(args, extra):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    for flag, key in [
        ("models_root", "VDOT_MODELS_ROOT"),
        ("data_index", "VDOT_DATA_INDEX"),
        ("data_root", "VDOT_DATA_ROOT"),
        ("gt_root", "VDOT_GT_ROOT"),
    ]:
        value = getattr(args, flag)
        if value is not None:
            env[key] = str(value.resolve())

    if args.nproc < 1:
        raise ValueError("--nproc must be positive")

    method_override = normalize_method_name(args.method) if args.method is not None else None
    cwd = Path.cwd()

    if args.command == "infer":
        script = PACKAGE / "inference" / f"{args.task}.py"
        command = [sys.executable, str(script)]
        return command + list(extra), cwd, env

    script = PACKAGE / "train.py"
    config = args.config.resolve() if args.config is not None else _resolve_preset_config(args.task)
    if not config.is_file():
        raise ValueError(f"Config not found: {config}")

    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={args.nproc}",
        str(script),
        "--config_path",
        str(config),
        "--task",
        args.task,
    ]
    if method_override is not None:
        command += ["--method", method_override]

    default_out_name = f"{method_override}_{args.task}" if method_override else args.task
    output = (args.output or Path("outputs") / default_out_name).resolve()
    command += ["--logdir", str(output)]
    if not args.wandb:
        command += ["--disable-wandb"]
    return command + list(extra), cwd, env


def main():
    # Backend flags must follow '--', preventing misspelled launcher flags from
    # being silently treated as backend options.
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    parser = build_parser()
    args = parser.parse_args(argv[:split])
    extra = argv[split + 1 :]
    try:
        command, cwd, env = build_command(args, extra)
    except ValueError as error:
        parser.error(str(error))
    if args.dry_run:
        print(f"Working directory: {cwd}")
        print(shlex.join(command))
        return
    subprocess.run(command, cwd=cwd, env=env, check=True)
