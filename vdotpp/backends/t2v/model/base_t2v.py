"""
VDOT / VDOT++ Base Model for T2V & I2V (adapted from Self-Forcing).
Uses plain WanModel (no VACE).
"""

from typing import Tuple
from einops import rearrange
from torch import nn
import torch.distributed as dist
import torch

from pipeline import BiTrainingPipeline
from utils.loss import get_denoising_loss
from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper


class BaseModel(nn.Module):
    def __init__(self, args, device):
        super().__init__()
        self._initialize_models(args, device)

        self.device = device
        self.args = args
        self.dtype = torch.bfloat16 if args.mixed_precision else torch.float32
        if hasattr(args, "denoising_step_list"):
            self.denoising_step_list = torch.tensor(args.denoising_step_list, dtype=torch.long)
            if args.warp_denoising_step:
                timesteps = torch.cat((self.scheduler.timesteps.cpu(), torch.tensor([0], dtype=torch.float32)))
                self.denoising_step_list = timesteps[1000 - self.denoising_step_list]

    def _initialize_models(self, args, device):
        self.real_model_name = getattr(args, "real_name", "Wan2.1-T2V-1.3B")
        self.fake_model_name = getattr(args, "fake_name", "Wan2.1-T2V-1.3B")
        self.gen_model_name = getattr(args, "gen_name", "Wan2.1-T2V-1.3B")
        self.dit_path = getattr(args, "dit_path", None)

        # Scheduler config (default: flow_match)
        sched_type = getattr(args, 'scheduler_type', 'flow_match')
        sched_shift = getattr(args, 'scheduler_shift', None)

        self.generator = WanDiffusionWrapper(
            model_name=self.gen_model_name, is_causal=False,
            timestep_shift=1.0, dit_path=self.dit_path, use_lora=args.use_lora,
            scheduler_type=sched_type, scheduler_shift=sched_shift,
        )
        if not args.use_lora:
            self.generator.model.requires_grad_(True)

        self.real_score = WanDiffusionWrapper(
            model_name=self.real_model_name, is_causal=False, timestep_shift=1.0,
            scheduler_type=sched_type, scheduler_shift=sched_shift,
        )
        self.real_score.model.requires_grad_(False)

        self.fake_score = WanDiffusionWrapper(
            model_name=self.fake_model_name, is_causal=False, timestep_shift=1.0,
            scheduler_type=sched_type, scheduler_shift=sched_shift,
        )
        self.fake_score.model.requires_grad_(True)

        self.text_encoder = WanTextEncoder()
        self.text_encoder.requires_grad_(False)

        self.vae = WanVAEWrapper()
        self.vae.requires_grad_(False)

        self.scheduler = self.generator.get_scheduler()
        self.scheduler.timesteps = self.scheduler.timesteps.to(device)
        print("scheduler", self.scheduler.timesteps)

    def _get_timestep(
        self, min_timestep, max_timestep, batch_size, num_frame,
        num_frame_per_block, uniform_timestep=False,
    ):
        if uniform_timestep:
            timestep = torch.randint(
                min_timestep, max_timestep, [batch_size, 1],
                device=self.device, dtype=torch.long,
            ).repeat(1, num_frame)
            return timestep
        else:
            timestep = torch.randint(
                min_timestep, max_timestep, [batch_size, num_frame],
                device=self.device, dtype=torch.long,
            )
            timestep = timestep.reshape(timestep.shape[0], -1, num_frame_per_block)
            timestep[:, :, 1:] = timestep[:, :, 0:1]
            timestep = timestep.reshape(timestep.shape[0], -1)
            return timestep


class SelfForcingModel(BaseModel):
    def __init__(self, args, device):
        super().__init__(args, device)
        self.denoising_loss_func = get_denoising_loss(args.denoising_loss_type)()
