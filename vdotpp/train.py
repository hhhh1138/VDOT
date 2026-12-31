"""Distributed worker; selects one isolated training backend and resolves VDOT / VDOT++ OT mode."""

import argparse
import os
from pathlib import Path
import sys

from vdotpp.config import VALID_METHODS, resolve_ot_method


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["t2v", "i2v", "vace"])
    parser.add_argument("--method", default=None, choices=list(VALID_METHODS),
                        help="Optional override for config 'method' ('vdotpp', 'vdot', or 'custom')")
    parser.add_argument("--config_path", required=True)
    parser.add_argument("--logdir", required=True)
    parser.add_argument("--no_save", action="store_true")
    parser.add_argument("--no_visualize", action="store_true")
    parser.add_argument("--disable-wandb", action="store_true")
    parser.add_argument("--wandb-save-dir", default="wandb_logs")
    args = parser.parse_args()
    package = Path(__file__).resolve().parent
    backend = package / "backends" / ("vace" if args.task == "vace" else "t2v")
    sys.path.insert(0, str(backend))

    from omegaconf import OmegaConf
    config = OmegaConf.merge(
        OmegaConf.load(backend / "configs/default_config.yaml"),
        OmegaConf.load(args.config_path),
    )
    expected = "vace" if args.task == "vace" else "t2v"
    if config.model_type != expected or bool(config.get("i2v", False)) != (args.task == "i2v"):
        raise ValueError("The task does not match the selected training configuration.")
    if "://" in args.logdir:
        raise ValueError("Use a local checkpoint output directory.")

    resolve_ot_method(config, method_override=args.method)

    config.no_save = args.no_save
    config.no_visualize = args.no_visualize
    config.logdir = str(Path(args.logdir).resolve())
    config.config_name = Path(config.logdir).name
    config.disable_wandb = args.disable_wandb
    config.wandb_save_dir = args.wandb_save_dir
    Path(config.logdir).mkdir(parents=True, exist_ok=True)
    Path(config.wandb_save_dir).mkdir(parents=True, exist_ok=True)
    # Resolve before allocating any models, so missing environment/config
    # settings fail early and the saved run config is self-contained.
    OmegaConf.resolve(config)
    if int(os.environ.get("RANK", "0")) == 0:
        OmegaConf.save(config, Path(config.logdir) / "resolved_config.yaml")

    import torch
    import wandb
    from utils.distributed import launch_distributed_job, setup_for_distributed
    from trainer import build_trainer
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.enabled = False
    launch_distributed_job()
    setup_for_distributed(int(os.environ["RANK"]) == 0)
    try:
        build_trainer(config).train()
    finally:
        wandb.finish()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
