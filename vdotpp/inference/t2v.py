from vdotpp.paths import model_path, required_asset
from pathlib import Path
"""
VDOT++ T2V 4-step inference using official Wan2.1 pipeline.

Based on Wan2.1 WanT2V, modified for:
- Distilled model checkpoint loading
- Skip uncond forward when guide_scale=1.0 (2x speedup)
- Batch inference with prompt file
"""

import argparse
import os
import sys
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
                        default=None,
                        help="Base Wan2.1-T2V-14B checkpoint dir")
    parser.add_argument("--prompt_path", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--sampling_steps", type=int, default=4)
    parser.add_argument("--shift", type=float, default=5.0)
    parser.add_argument("--guide_scale", type=float, default=1.0,
                        help="CFG scale (1.0=no CFG for distilled models)")
    parser.add_argument("--size", type=str, default="832*480")
    parser.add_argument("--frame_num", type=int, default=81)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--offload_model", action="store_true", default=False)
    parser.add_argument("--start_idx", type=int, default=0)
    return parser.parse_args()


def load_prompts(path):
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def generate_t2v(wan_t2v, prompt, args, seed, cfg):
    """Custom T2V generate that skips uncond forward when guide_scale=1.0."""
    device = wan_t2v.device
    offload_model = args.offload_model
    guide_scale = args.guide_scale
    F = args.frame_num
    w, h = [int(x) for x in args.size.split("*")]

    # Compute latent shape
    lat_h = round(h / wan_t2v.vae_stride[1] / wan_t2v.patch_size[1]) * wan_t2v.patch_size[1]
    lat_w = round(w / wan_t2v.vae_stride[2] / wan_t2v.patch_size[2]) * wan_t2v.patch_size[2]
    target_shape = (16, (F - 1) // 4 + 1, lat_h, lat_w)

    seq_len = ((F - 1) // wan_t2v.vae_stride[0] + 1) * lat_h * lat_w // (
        wan_t2v.patch_size[1] * wan_t2v.patch_size[2])
    seq_len = int(math.ceil(seq_len / wan_t2v.sp_size)) * wan_t2v.sp_size

    seed_g = torch.Generator(device=device)
    seed_g.manual_seed(seed)
    noise = [torch.randn(*target_shape, dtype=torch.float32,
                          device=device, generator=seed_g)]

    # Text encoding
    if not wan_t2v.t5_cpu:
        wan_t2v.text_encoder.model.to(device)
        context = wan_t2v.text_encoder([prompt], device)
        if guide_scale != 1.0:
            context_null = wan_t2v.text_encoder([wan_t2v.sample_neg_prompt], device)
        if offload_model:
            wan_t2v.text_encoder.model.cpu()
    else:
        context = wan_t2v.text_encoder([prompt], torch.device('cpu'))
        context = [t.to(device) for t in context]
        if guide_scale != 1.0:
            context_null = wan_t2v.text_encoder([wan_t2v.sample_neg_prompt], torch.device('cpu'))
            context_null = [t.to(device) for t in context_null]

    @contextmanager
    def noop_no_sync():
        yield

    no_sync = getattr(wan_t2v.model, 'no_sync', noop_no_sync)

    with amp.autocast(dtype=wan_t2v.param_dtype), torch.no_grad(), no_sync():
        sample_scheduler = FlowUniPCMultistepScheduler(
            num_train_timesteps=wan_t2v.num_train_timesteps,
            shift=1, use_dynamic_shifting=False)
        sample_scheduler.set_timesteps(
            args.sampling_steps, device=device, shift=args.shift)
        timesteps = sample_scheduler.timesteps

        latents = noise
        arg_c = {'context': context, 'seq_len': seq_len}

        wan_t2v.model.to(device)
        for _, t in enumerate(tqdm(timesteps)):
            latent_model_input = latents
            timestep = torch.stack([t])

            noise_pred_cond = wan_t2v.model(
                latent_model_input, t=timestep, **arg_c)[0]

            if guide_scale != 1.0:
                arg_null = {'context': context_null, 'seq_len': seq_len}
                noise_pred_uncond = wan_t2v.model(
                    latent_model_input, t=timestep, **arg_null)[0]
                noise_pred = noise_pred_uncond + guide_scale * (
                    noise_pred_cond - noise_pred_uncond)
            else:
                noise_pred = noise_pred_cond

            temp_x0 = sample_scheduler.step(
                noise_pred.unsqueeze(0), t, latents[0].unsqueeze(0),
                return_dict=False, generator=seed_g)[0]
            latents = [temp_x0.squeeze(0)]

        x0 = latents
        if offload_model:
            wan_t2v.model.cpu()
            torch.cuda.empty_cache()
        if wan_t2v.rank == 0:
            videos = wan_t2v.vae.decode(x0)
            return videos[0]
    return None


def main():
    args = parse_args()
    global torch, amp, dist, tqdm, wan, WAN_CONFIGS, cache_video, FlowUniPCMultistepScheduler
    import torch
    torch.backends.cudnn.enabled = False
    import torch.cuda.amp as amp
    import torch.distributed as dist
    from tqdm import tqdm
    import wan
    from wan.configs import WAN_CONFIGS
    from wan.utils.utils import cache_video
    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
    if args.ckpt_dir is None:
        args.ckpt_dir = model_path("Wan2.1-T2V-14B")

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
    cfg = WAN_CONFIGS["t2v-14B"]
    logging.info("Creating WanT2V pipeline...")
    wan_t2v = wan.WanT2V(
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

        missing, unexpected = wan_t2v.model.load_state_dict(clean_sd, strict=False)
        logging.info(f"Loaded checkpoint: missing={len(missing)}, unexpected={len(unexpected)}")
        if missing:
            logging.info(f"  Missing (first 5): {missing[:5]}")
        del ckpt, gen_sd, clean_sd
    else:
        logging.info("No distilled checkpoint, using original teacher weights")

    # Load prompts
    prompts = load_prompts(args.prompt_path)
    logging.info(f"Loaded {len(prompts)} prompts")
    logging.info(f"Config: steps={args.sampling_steps}, cfg={args.guide_scale}, shift={args.shift}, size={args.size}")

    if rank == 0:
        os.makedirs(args.save_dir, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    # Generate
    for local_idx, prompt in enumerate(tqdm(prompts, disable=(rank != 0))):
        idx = local_idx + args.start_idx
        for sample_idx in range(args.num_samples):
            seed = args.seed + idx * args.num_samples + sample_idx
            logging.info(f"[{idx}] Generating: {prompt[:80]}...")

            video = generate_t2v(wan_t2v, prompt, args, seed, cfg)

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
