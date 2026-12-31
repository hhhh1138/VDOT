from vdotpp.paths import model_path, required_asset
from pathlib import Path
"""
VDOT++ VACE 4-step inference using official Wan2.1 WanVace pipeline.

- Reads UVCBench JSONL bench file
- Uses WanVace with torchrun 4-GPU FSDP + ulysses parallel
- Skip uncond forward when guide_scale=1.0
- Loads distilled checkpoint
"""

import argparse
import os
import sys
import json
import math
import random
import logging
import gc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party/wan21"))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_path", type=str, default=None)
    parser.add_argument("--use_ema", action="store_true", default=False,
                        help="Load 'generator_ema' weights from checkpoint when available")
    parser.add_argument("--ckpt_dir", type=str,
                        default=model_path('Wan2.1-VACE-14B'))
    parser.add_argument("--bench_json", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--sampling_steps", type=int, default=4)
    parser.add_argument("--shift", type=float, default=16.0)
    parser.add_argument("--guide_scale", type=float, default=1.0)
    parser.add_argument("--size", type=str, default="832*480")
    parser.add_argument("--frame_num", type=int, default=81)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--offload_model", action="store_true", default=False)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--end_idx", type=int, default=-1)
    # Distributed
    parser.add_argument("--dit_fsdp", action="store_true", default=False)
    parser.add_argument("--t5_fsdp", action="store_true", default=False)
    parser.add_argument("--t5_cpu", action="store_true", default=False)
    parser.add_argument("--ulysses_size", type=int, default=1)
    parser.add_argument("--ring_size", type=int, default=1)
    return parser.parse_args()


def select_vace_inputs(item):
    """Select (src_video, src_mask, src_ref_images) according to optional subtask."""
    raw_subtask = item.get("subtask")
    raw_video = item.get("src_video") or None
    raw_mask = item.get("src_mask") or None
    raw_refs = item.get("src_ref_images") or None
    if isinstance(raw_refs, list) and len(raw_refs) == 0:
        raw_refs = None

    if not raw_subtask:
        return raw_video, raw_mask, raw_refs

    task_ = str(raw_subtask).strip().lower()
    has_mask_kw = any(k in task_ for k in ("firstframe", "extension", "outpaint", "inpaint", "mask", "repaint", "swap", "expand"))
    has_ref_kw = any(k in task_ for k in ("subject", "reference", "ref"))
    has_v2v_kw = any(k in task_ for k in ("depth", "flow", "grey", "gray", "pose", "scribble"))

    if "t2v" in task_:
        return None, None, None
    if "r2v" in task_ or task_ in ("face", "object", "reference", "reference_anything"):
        return None, None, raw_refs
    if has_ref_kw:
        return raw_video, (raw_mask if has_mask_kw else None), raw_refs
    if has_mask_kw:
        return raw_video, raw_mask, None
    if has_v2v_kw:
        return raw_video, None, None
    return raw_video, raw_mask, raw_refs


def load_bench(json_path, data_dir=None):
    if data_dir is None:
        data_dir = os.path.dirname(json_path)
    items = []
    with open(json_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            for key in ["src_video", "src_mask", "raw_video"]:
                if entry.get(key):
                    entry[key] = os.path.join(data_dir, entry[key])
            if entry.get("src_ref_images"):
                entry["src_ref_images"] = [
                    os.path.join(data_dir, p) for p in entry["src_ref_images"]
                ]
            items.append(entry)
    return items


def main():
    args = parse_args()
    global torch, dist, tqdm, wan, WAN_CONFIGS, cache_video
    import torch
    torch.backends.cudnn.enabled = False
    import torch.distributed as dist
    from tqdm import tqdm
    import wan
    from wan.configs import WAN_CONFIGS
    from wan.utils.utils import cache_video

    rank = int(os.getenv("RANK", 0))
    world_size = int(os.getenv("WORLD_SIZE", 1))
    local_rank = int(os.getenv("LOCAL_RANK", 0))
    device = local_rank

    if rank == 0:
        logging.basicConfig(level=logging.INFO,
                            format="[%(asctime)s] %(levelname)s: %(message)s",
                            handlers=[logging.StreamHandler(stream=sys.stdout)])
    else:
        logging.basicConfig(level=logging.ERROR)

    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://",
                                rank=rank, world_size=world_size)

    if args.ulysses_size > 1 or args.ring_size > 1:
        assert args.ulysses_size * args.ring_size == world_size
        from xfuser.core.distributed import (
            init_distributed_environment,
            initialize_model_parallel,
        )
        init_distributed_environment(
            rank=dist.get_rank(), world_size=dist.get_world_size())
        initialize_model_parallel(
            sequence_parallel_degree=dist.get_world_size(),
            ring_degree=args.ring_size,
            ulysses_degree=args.ulysses_size,
        )

    cfg = WAN_CONFIGS["vace-14B"]
    w, h = [int(x) for x in args.size.split("*")]

    logging.info("Creating WanVace pipeline...")
    wan_vace = wan.WanVace(
        config=cfg,
        checkpoint_dir=args.ckpt_dir,
        device_id=device,
        rank=rank,
        t5_fsdp=args.t5_fsdp,
        dit_fsdp=args.dit_fsdp,
        use_usp=(args.ulysses_size > 1 or args.ring_size > 1),
        t5_cpu=args.t5_cpu,
    )

    # Load distilled checkpoint
    if args.checkpoint_path:
        logging.info(f"Loading distilled checkpoint: {args.checkpoint_path}")
        ckpt = torch.load(args.checkpoint_path, map_location="cpu")
        if args.use_ema and isinstance(ckpt, dict) and "generator_ema" in ckpt:
            logging.info("Using 'generator_ema' weights from checkpoint")
            gen_sd = ckpt["generator_ema"]
        else:
            if args.use_ema:
                logging.warning("--use_ema set, but 'generator_ema' not found; falling back to 'generator'")
            gen_sd = ckpt.get("generator", ckpt) if isinstance(ckpt, dict) else ckpt

        clean_sd = {}
        for k, v in gen_sd.items():
            nk = k.replace("_fsdp_wrapped_module.", "")
            if nk.startswith("model."):
                nk = nk[len("model."):]
            clean_sd[nk] = v

        missing, unexpected = wan_vace.model.load_state_dict(clean_sd, strict=False)
        logging.info(f"Loaded: missing={len(missing)}, unexpected={len(unexpected)}")
        if missing:
            logging.info(f"  Missing (first 5): {missing[:5]}")
        del ckpt, gen_sd, clean_sd
    else:
        logging.info("No distilled checkpoint, using original teacher weights")

    # Load bench data and slice
    all_items = load_bench(args.bench_json, args.data_dir)
    end_idx = args.end_idx if args.end_idx >= 0 else len(all_items)
    items = all_items[args.start_idx:end_idx]
    logging.info(f"Total {len(all_items)} items, processing [{args.start_idx}:{end_idx}] = {len(items)} items")
    logging.info(f"Config: steps={args.sampling_steps}, cfg={args.guide_scale}, shift={args.shift}, size={args.size}")

    if rank == 0:
        os.makedirs(args.save_dir, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    for local_idx, item in enumerate(items):
        idx = local_idx + args.start_idx
        seed = args.seed
        subtask = item.get("subtask") or "default"
        sample_id = item.get("sample_id", f"{idx:06d}")
        logging.info(f"[{local_idx+1}/{len(items)}] task={subtask}, sample={sample_id}")

        src_video, src_mask, src_ref_images = select_vace_inputs(item)

        input_frames, input_masks, input_ref_images = wan_vace.prepare_source(
            [src_video], [src_mask], [src_ref_images],
            args.frame_num, (w, h), device)

        prompt = item.get("en_prompt") or item.get("prompt", "")

        # Generate using official pipeline (with cfg optimization)
        video = wan_vace.generate(
            input_prompt=prompt,
            input_frames=input_frames,
            input_masks=input_masks,
            input_ref_images=input_ref_images,
            size=(w, h),
            frame_num=args.frame_num,
            shift=args.shift,
            sample_solver="unipc",
            sampling_steps=args.sampling_steps,
            guide_scale=args.guide_scale,
            seed=seed,
            offload_model=args.offload_model,
        )

        if rank == 0 and video is not None:
            save_task_dir = os.path.join(args.save_dir, subtask)
            os.makedirs(save_task_dir, exist_ok=True)
            save_path = os.path.join(save_task_dir, f"{sample_id}.mp4")
            cache_video(
                tensor=video[None],
                save_file=save_path,
                fps=cfg.sample_fps,
                nrow=1,
                normalize=True,
                value_range=(-1, 1))
            logging.info(f"Saved: {save_path}")

        gc.collect()
        torch.cuda.empty_cache()

    if dist.is_initialized():
        dist.barrier()
    logging.info("Done!")


if __name__ == "__main__":
    main()
