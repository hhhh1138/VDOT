from vdotpp.paths import model_path, required_asset
from pathlib import Path
"""
VDOT++ I2V 4-step inference using official Wan2.1 pipeline.

Based on Wan2.1 WanI2V, modified for:
- VBench I2V test set (JSON with prompt + image)
- Distilled model checkpoint loading
- Skip uncond forward when guide_scale=1.0 (2x speedup)
"""

import argparse
import os
import sys
import json
import math
import random
import logging
from contextlib import contextmanager

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party/wan21"))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_path", type=str, default=None,
                        help="Path to distilled model.pt (None = use original teacher)")
    parser.add_argument("--use_ema", action="store_true", default=False,
                        help="Load 'generator_ema' weights from checkpoint when available")
    parser.add_argument("--ckpt_dir", type=str,
                        default=model_path('Wan2.1-I2V-14B-480P'),
                        help="Base Wan2.1-I2V-14B checkpoint dir")
    parser.add_argument("--test_set_json", type=str, required=True,
                        help="Path to VBench I2V test_set.json")
    parser.add_argument("--image_dir", type=str, default=None,
                        help="Directory containing input images (default: same dir as test_set_json)")
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--sampling_steps", type=int, default=4)
    parser.add_argument("--shift", type=float, default=3.0)
    parser.add_argument("--guide_scale", type=float, default=1.0,
                        help="CFG scale (1.0 for distilled, 5.0 for teacher)")
    parser.add_argument("--max_area", type=int, default=480*832)
    parser.add_argument("--frame_num", type=int, default=81)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--offload_model", action="store_true", default=False)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--end_idx", type=int, default=-1,
                        help="End index (exclusive). -1 means all items from start_idx.")
    return parser.parse_args()


def load_test_set(json_path, image_dir=None):
    """Load VBench I2V test set JSON. Returns list of (prompt, image_path)."""
    if image_dir is None:
        image_dir = os.path.dirname(json_path)
    with open(json_path) as f:
        data = json.load(f)
    items = []
    for entry in data:
        prompt = entry["prompt"]
        image_path = os.path.join(image_dir, entry["image"])
        items.append((prompt, image_path))
    return items


def generate_i2v(wan_i2v, prompt, img, args, seed, cfg):
    """Custom I2V generate that skips uncond forward when guide_scale=1.0."""
    device = wan_i2v.device
    offload_model = args.offload_model
    guide_scale = args.guide_scale
    F = args.frame_num

    img_tensor = TF.to_tensor(img).sub_(0.5).div_(0.5).to(device)
    h, w = img_tensor.shape[1:]
    aspect_ratio = h / w
    lat_h = round(
        np.sqrt(args.max_area * aspect_ratio) // wan_i2v.vae_stride[1] //
        wan_i2v.patch_size[1] * wan_i2v.patch_size[1])
    lat_w = round(
        np.sqrt(args.max_area / aspect_ratio) // wan_i2v.vae_stride[2] //
        wan_i2v.patch_size[2] * wan_i2v.patch_size[2])
    h = lat_h * wan_i2v.vae_stride[1]
    w = lat_w * wan_i2v.vae_stride[2]

    max_seq_len = ((F - 1) // wan_i2v.vae_stride[0] + 1) * lat_h * lat_w // (
        wan_i2v.patch_size[1] * wan_i2v.patch_size[2])
    max_seq_len = int(math.ceil(max_seq_len / wan_i2v.sp_size)) * wan_i2v.sp_size

    seed_g = torch.Generator(device=device)
    seed_g.manual_seed(seed)
    noise = torch.randn(16, (F - 1) // 4 + 1, lat_h, lat_w,
                         dtype=torch.float32, generator=seed_g, device=device)

    # First-frame mask
    msk = torch.ones(1, F, lat_h, lat_w, device=device)
    msk[:, 1:] = 0
    msk = torch.concat([
        torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]
    ], dim=1)
    msk = msk.view(1, msk.shape[1] // 4, 4, lat_h, lat_w)
    msk = msk.transpose(1, 2)[0]

    # Text encoding
    if not wan_i2v.t5_cpu:
        wan_i2v.text_encoder.model.to(device)
        context = wan_i2v.text_encoder([prompt], device)
        if guide_scale != 1.0:
            context_null = wan_i2v.text_encoder([wan_i2v.sample_neg_prompt], device)
        if offload_model:
            wan_i2v.text_encoder.model.cpu()
    else:
        context = wan_i2v.text_encoder([prompt], torch.device('cpu'))
        context = [t.to(device) for t in context]
        if guide_scale != 1.0:
            context_null = wan_i2v.text_encoder([wan_i2v.sample_neg_prompt], torch.device('cpu'))
            context_null = [t.to(device) for t in context_null]

    # CLIP encoding
    wan_i2v.clip.model.to(device)
    clip_context = wan_i2v.clip.visual([img_tensor[:, None, :, :]])
    if offload_model:
        wan_i2v.clip.model.cpu()

    # VAE encode first frame
    y = wan_i2v.vae.encode([
        torch.concat([
            torch.nn.functional.interpolate(
                img_tensor[None].cpu(), size=(h, w), mode='bicubic').transpose(0, 1),
            torch.zeros(3, F - 1, h, w)
        ], dim=1).to(device)
    ])[0]
    y = torch.concat([msk, y])

    @contextmanager
    def noop_no_sync():
        yield

    no_sync = getattr(wan_i2v.model, 'no_sync', noop_no_sync)

    with amp.autocast(dtype=wan_i2v.param_dtype), torch.no_grad(), no_sync():
        # Scheduler
        sample_scheduler = FlowUniPCMultistepScheduler(
            num_train_timesteps=wan_i2v.num_train_timesteps,
            shift=1, use_dynamic_shifting=False)
        sample_scheduler.set_timesteps(
            args.sampling_steps, device=device, shift=args.shift)
        timesteps = sample_scheduler.timesteps

        latent = noise
        arg_c = {'context': [context[0]], 'clip_fea': clip_context,
                 'seq_len': max_seq_len, 'y': [y]}

        if offload_model:
            torch.cuda.empty_cache()

        wan_i2v.model.to(device)
        for _, t in enumerate(tqdm(timesteps)):
            latent_model_input = [latent.to(device)]
            timestep = torch.stack([t]).to(device)

            noise_pred_cond = wan_i2v.model(
                latent_model_input, t=timestep, **arg_c)[0].to(
                    torch.device('cpu') if offload_model else device)
            if offload_model:
                torch.cuda.empty_cache()

            if guide_scale != 1.0:
                # Only run uncond forward when CFG is needed
                arg_null = {'context': context_null, 'clip_fea': clip_context,
                            'seq_len': max_seq_len, 'y': [y]}
                noise_pred_uncond = wan_i2v.model(
                    latent_model_input, t=timestep, **arg_null)[0].to(
                        torch.device('cpu') if offload_model else device)
                if offload_model:
                    torch.cuda.empty_cache()
                noise_pred = noise_pred_uncond + guide_scale * (
                    noise_pred_cond - noise_pred_uncond)
            else:
                noise_pred = noise_pred_cond

            latent = latent.to(torch.device('cpu') if offload_model else device)
            temp_x0 = sample_scheduler.step(
                noise_pred.unsqueeze(0), t, latent.unsqueeze(0),
                return_dict=False, generator=seed_g)[0]
            latent = temp_x0.squeeze(0)
            del latent_model_input, timestep

        if offload_model:
            wan_i2v.model.cpu()
            torch.cuda.empty_cache()

        if wan_i2v.rank == 0:
            x0 = [latent.to(device)]
            videos = wan_i2v.vae.decode(x0)
            return videos[0]
    return None


def main():
    args = parse_args()
    global np, torch, amp, dist, tqdm, Image, TF, wan, WAN_CONFIGS, cache_video, FlowUniPCMultistepScheduler
    import numpy as np
    import torch
    torch.backends.cudnn.enabled = False
    import torch.cuda.amp as amp
    import torch.distributed as dist
    from tqdm import tqdm
    from PIL import Image
    import torchvision.transforms.functional as TF
    import wan
    from wan.configs import WAN_CONFIGS
    from wan.utils.utils import cache_video
    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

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

    # Build pipeline
    cfg = WAN_CONFIGS["i2v-14B"]
    logging.info("Creating WanI2V pipeline...")
    wan_i2v = wan.WanI2V(
        config=cfg,
        checkpoint_dir=args.ckpt_dir,
        device_id=device,
        rank=rank,
        t5_fsdp=False,
        dit_fsdp=False,
        use_usp=False,
        t5_cpu=False,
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

        missing, unexpected = wan_i2v.model.load_state_dict(clean_sd, strict=False)
        logging.info(f"Loaded checkpoint: missing={len(missing)}, unexpected={len(unexpected)}")
        if missing:
            logging.info(f"  Missing (first 5): {missing[:5]}")
        del ckpt, gen_sd, clean_sd
    else:
        logging.info("No distilled checkpoint, using original teacher weights")

    # Load test set and slice by start_idx/end_idx
    all_items = load_test_set(args.test_set_json, args.image_dir)
    end_idx = args.end_idx if args.end_idx >= 0 else len(all_items)
    test_items = all_items[args.start_idx:end_idx]
    logging.info(f"Total {len(all_items)} items, processing [{args.start_idx}:{end_idx}] = {len(test_items)} items")
    logging.info(f"Config: steps={args.sampling_steps}, cfg={args.guide_scale}, shift={args.shift}, max_area={args.max_area}")

    if rank == 0:
        os.makedirs(args.save_dir, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    # Generate
    for local_idx, (prompt, image_path) in enumerate(tqdm(test_items, disable=(rank != 0))):
        idx = local_idx + args.start_idx
        img = Image.open(image_path).convert("RGB")

        for sample_idx in range(args.num_samples):
            seed = args.seed + idx * args.num_samples + sample_idx
            logging.info(f"[{idx}] Prompt: {prompt[:80]}... | Image: {os.path.basename(image_path)}")

            video = generate_i2v(wan_i2v, prompt, img, args, seed, cfg)

            if rank == 0 and video is not None:
                save_path = os.path.join(args.save_dir, f"{idx:04d}-{sample_idx}.mp4")
                cache_video(
                    tensor=video[None],
                    save_file=save_path,
                    fps=cfg.sample_fps,
                    nrow=1,
                    normalize=True,
                    value_range=(-1, 1))
                logging.info(f"Saved: {save_path}")

    if dist.is_initialized():
        dist.barrier()
    logging.info("Done!")


if __name__ == "__main__":
    main()
