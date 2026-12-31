"""
VDOT / VDOT++ T2V & I2V Trainer: Optimal Transport Distillation.

Adapted from Self-Forcing.
"""

import gc
import os
import io
import time
import subprocess
import torch
import torch.nn.functional as F
import torch.distributed as dist
import wandb
from omegaconf import OmegaConf

from vdotpp.io import atomic_checkpoint

from utils.dataset import TextDataset, cycle
from utils.dataset_precomputed import PrecomputedVideoDataset
from utils.distributed import EMA_FSDP, fsdp_wrap, fsdp_state_dict, launch_distributed_job, setup_for_distributed
from utils.misc import set_seed, merge_dict_list
from model import build_model


class Trainer:
    def __init__(self, config):
        self.config = config
        self.step = 0

        global_rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.dtype = torch.bfloat16 if config.mixed_precision else torch.float32
        self.device = torch.cuda.current_device()
        self.is_main_process = global_rank == 0
        self.disable_wandb = getattr(config, "disable_wandb", False)

        self.discriminator_warmup_steps = getattr(config, "discriminator_warmup_steps", 0)
        self.in_discriminator_warmup = self.step < self.discriminator_warmup_steps
        self.loss_scale = getattr(config, "loss_scale", 1.0)

        if config.seed == 0:
            random_seed = torch.randint(0, 10000000, (1,), device=self.device)
            dist.broadcast(random_seed, src=0)
            config.seed = random_seed.item()
        set_seed(config.seed + global_rank)

        if self.is_main_process and not self.disable_wandb:
            wandb.login()
            wandb.init(
                config=OmegaConf.to_container(config, resolve=True),
                name=config.config_name, mode="online",
                entity=config.wandb_entity, project=config.wandb_project,
                dir=config.wandb_save_dir,
            )

        self.output_path = config.logdir

        # ===== Model =====
        self.model = build_model(config, device=self.device)

        # ===== FSDP =====
        gen_offload = getattr(config, "generator_cpu_offload", False)
        fake_offload = getattr(config, "fake_score_cpu_offload", False)
        self.model.generator = fsdp_wrap(
            self.model.generator, sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.generator_fsdp_wrap_strategy, cpu_offload=gen_offload)

        self.model.real_score = fsdp_wrap(
            self.model.real_score, sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.real_score_fsdp_wrap_strategy, cpu_offload=True)

        self.model.fake_score = fsdp_wrap(
            self.model.fake_score, sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.fake_score_fsdp_wrap_strategy, cpu_offload=fake_offload)

        self.model.text_encoder = fsdp_wrap(
            self.model.text_encoder, sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.text_encoder_fsdp_wrap_strategy, cpu_offload=True)

        print(f"FSDP offload: generator={gen_offload}, fake_score={fake_offload}, real_score=True, text_encoder=True")

        print(f"Generator params: {sum(p.numel() for p in self.model.generator.parameters() if p.requires_grad)}")

        # ===== Optimizers =====
        self.generator_optimizer = torch.optim.AdamW(
            [p for p in self.model.generator.parameters() if p.requires_grad],
            lr=config.lr, betas=(config.beta1, config.beta2),
            weight_decay=getattr(config, "weight_decay", 0))

        fake_params, disc_params = [], []
        for name, p in self.model.fake_score.named_parameters():
            if p.requires_grad:
                if "_cls_pred_branch" in name or "_gan_ca_blocks" in name or "_register_tokens" in name:
                    disc_params.append(p)
                else:
                    fake_params.append(p)

        self.critic_param_groups = [
            {"params": fake_params, "lr": config.lr_critic},
            {"params": disc_params, "lr": config.lr_critic * getattr(config, "discriminator_lr_multiplier", 1)},
        ]
        self.critic_optimizer = torch.optim.AdamW(
            self.critic_param_groups, betas=(config.beta1_critic, config.beta2_critic))

        # ===== Dataset =====
        dataset_type = getattr(config, "dataset_type", "text")
        self.use_precomputed = (dataset_type == "precomputed")

        if self.use_precomputed:
            dataset = PrecomputedVideoDataset(
                json_path=config.data_json_path,
                s3_base=config.s3_base,
                profile=getattr(config, "s3_profile", None),
                endpoint_url=getattr(config, "s3_endpoint_url",
                                      os.environ.get("AWS_ENDPOINT_URL", "")),
            )
        else:
            dataset = TextDataset(config.data_path)

        sampler = torch.utils.data.distributed.DistributedSampler(dataset, shuffle=True, drop_last=True)
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=config.batch_size, sampler=sampler, num_workers=8)
        if dist.get_rank() == 0:
            print(f"DATASET: {dataset_type}, SIZE={len(dataset)}")
        self.dataloader = cycle(dataloader)

        # ===== EMA =====
        ema_weight = getattr(config, "ema_weight", 0)
        ema_start_step = getattr(config, "ema_start_step", 200)
        self.generator_ema = None
        if ema_weight and ema_weight > 0.0 and self.step >= ema_start_step:
            self.generator_ema = EMA_FSDP(
                self.model.generator, decay=ema_weight, is_main=self.is_main_process
            )

        self.max_grad_norm_generator = getattr(config, "max_grad_norm_generator", 5.0)
        self.max_grad_norm_critic = getattr(config, "max_grad_norm_critic", 5.0)
        self.previous_time = None

        self.sample_neg_prompt = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"

    def save(self):
        print("Gathering model states...")
        generator_sd = fsdp_state_dict(self.model.generator)
        if self.is_main_process:
            state_dict = {"generator": generator_sd}
            if self.generator_ema is not None and self.generator_ema.state_dict():
                state_dict["generator_ema"] = {
                    k: v.to(dtype=generator_sd[k].dtype if k in generator_sd else self.dtype)
                    for k, v in self.generator_ema.state_dict().items()
                }
            atomic_checkpoint(state_dict, self.output_path, self.step)
            del state_dict

    def fwdbwd_one_step(self, batch, train_generator, exit_flag, step_now):
        self.model.eval()

        torch.cuda.empty_cache()

        text_prompts = batch["prompts"]
        batch_size = len(text_prompts) if isinstance(text_prompts, list) else 1
        if isinstance(text_prompts, str):
            text_prompts = [text_prompts]
        image_or_video_shape = list(self.config.image_or_video_shape)
        image_or_video_shape[0] = batch_size

        print(f"[T2V] prompts: {text_prompts[0][:80]}...")

        with torch.no_grad():
            if self.use_precomputed:
                # Precomputed: text_emb already available, skip text encoder
                text_emb = batch["text_emb"].to(device=self.device, dtype=self.dtype)
                conditional_dict = {"prompt_embeds": text_emb}

                if not getattr(self, "unconditional_dict", None):
                    unconditional_dict = self.model.text_encoder(
                        text_prompts=[self.sample_neg_prompt] * batch_size)
                    self.unconditional_dict = {k: v.detach() for k, v in unconditional_dict.items()}
                unconditional_dict = self.unconditional_dict

                # I2V: load clip_fea and y if config says so
                if getattr(self.config, "i2v", False):
                    if "clip_fea" in batch:
                        clip_fea = batch["clip_fea"].to(device=self.device, dtype=self.dtype)
                        conditional_dict["clip_fea"] = clip_fea
                        unconditional_dict = dict(unconditional_dict)  # copy to avoid modifying cached version
                        unconditional_dict["clip_fea"] = clip_fea
                    if "y" in batch:
                        y_cond = batch["y"].to(device=self.device, dtype=self.dtype)
                        conditional_dict["y"] = y_cond
                        unconditional_dict["y"] = y_cond

                # Precomputed: GT latent already available, skip VAE encode
                clean_latent = batch["latent"].to(device=self.device, dtype=torch.float32)
                # Ensure shape [B, T, C, H, W]
                if clean_latent.dim() == 4:
                    clean_latent = clean_latent.unsqueeze(0)
            else:
                # On-the-fly: encode text
                conditional_dict = self.model.text_encoder(text_prompts=text_prompts)

                if not getattr(self, "unconditional_dict", None):
                    unconditional_dict = self.model.text_encoder(
                        text_prompts=[self.sample_neg_prompt] * batch_size)
                    self.unconditional_dict = {k: v.detach() for k, v in unconditional_dict.items()}
                unconditional_dict = self.unconditional_dict

                # No precomputed GT: use teacher one-step prediction
                noise = torch.randn(image_or_video_shape, device=self.device, dtype=self.dtype)
                _, clean_latent = self.model.real_score(
                    noisy_image_or_video=noise,
                    conditional_dict=conditional_dict,
                    timestep=torch.ones([batch_size, image_or_video_shape[1]],
                                         device=self.device, dtype=torch.long) * 999,
                )
                clean_latent = clean_latent.float()

        # ===== Generator =====
        if train_generator:
            G_loss, log = self.model.generator_loss(
                image_or_video_shape=image_or_video_shape,
                conditional_dict=conditional_dict,
                unconditional_dict=unconditional_dict,
                clean_latent=clean_latent,
                exit_flag=exit_flag,
                step_now=step_now,
                text_prompts=text_prompts,
                loss_scale=self.loss_scale,
                grad_accum_steps=self.config.gradient_accumulation_steps,
            )
            # G_loss is None when accumulate mode (already backward inside)
            if G_loss is not None:
                total_loss = G_loss * self.loss_scale / self.config.gradient_accumulation_steps
                total_loss.backward()
                log["G_loss"] = G_loss
            return log

        torch.cuda.empty_cache()

        # ===== Critic =====
        result, log = self.model.critic_loss(
            image_or_video_shape=image_or_video_shape,
            conditional_dict=conditional_dict,
            unconditional_dict=unconditional_dict,
            clean_latent=clean_latent,
            real_image_or_video=clean_latent,
            exit_flag=exit_flag,
            step_now=step_now,
            loss_scale=self.loss_scale,
            grad_accum_steps=self.config.gradient_accumulation_steps,
        )
        # result is None when accumulate mode (already backward inside)
        if result is not None:
            denoise_loss, gan_d, r1, r2 = result
            total_loss = (denoise_loss + gan_d + 0.5 * (r1 + r2)) * self.loss_scale / self.config.gradient_accumulation_steps
            total_loss.backward()
            log["D_loss"] = gan_d + denoise_loss
        return log

    def generate_and_sync_list(self, num_denoising_steps, device):
        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank == 0:
            indices = torch.randint(0, num_denoising_steps, (1,), device=device)
        else:
            indices = torch.empty(1, dtype=torch.long, device=device)
        dist.broadcast(indices, src=0)
        return indices.tolist()

    def train(self):
        start_step = self.step
        max_steps = getattr(self.config, "max_steps", float("inf"))
        use_gan = getattr(self.config, "use_gan", False)

        def robust_next(loader, max_retries=10):
            """Retry data loading on network errors."""
            for attempt in range(max_retries):
                try:
                    return next(loader)
                except Exception as e:
                    print(f"[Warning] Data loading failed (attempt {attempt+1}/{max_retries}): {e}")
                    if attempt == max_retries - 1:
                        raise
                    import time as _time
                    _time.sleep(3)

        while self.step < max_steps:
            if self.is_main_process:
                print(f"\n{'='*60}\nStep {self.step}\n{'='*60}")

            exit_flag = self.generate_and_sync_list(4, self.device)
            TRAIN_GEN = self.step % self.config.dfake_gen_update_ratio == 0

            batches = [robust_next(self.dataloader) for _ in range(self.config.gradient_accumulation_steps)]
            gen_log = {}

            # Generator update
            if TRAIN_GEN:
                self.model.fake_score.requires_grad_(False)
                self.model.generator.requires_grad_(True)
                self.generator_optimizer.zero_grad(set_to_none=True)
                extras = []
                for batch in batches:
                    extras.append(self.fwdbwd_one_step(batch, True, exit_flag, self.step))
                gen_log = merge_dict_list(extras)
                gen_log["gen_grad_norm"] = self.model.generator.clip_grad_norm_(self.max_grad_norm_generator)
                self.generator_optimizer.step()
                if self.generator_ema is not None:
                    self.generator_ema.update(self.model.generator)

            # Critic update
            self.model.generator.requires_grad_(False)
            self.model.fake_score.requires_grad_(True)

            self.critic_optimizer.zero_grad(set_to_none=True)
            extras = []
            for batch in batches:
                extras.append(self.fwdbwd_one_step(batch, False, exit_flag, self.step))
            crit_log = merge_dict_list(extras)
            crit_log["crit_grad_norm"] = self.model.fake_score.clip_grad_norm_(self.max_grad_norm_critic)
            self.critic_optimizer.step()

            self.step += 1

            if (self.step >= getattr(self.config, "ema_start_step", 200)) and \
                    self.generator_ema is None and getattr(self.config, "ema_weight", 0) > 0:
                self.generator_ema = EMA_FSDP(
                    self.model.generator, decay=self.config.ema_weight, is_main=self.is_main_process
                )

            should_save = (not self.config.no_save and (self.step - start_step) > 0 and
                           (self.step % self.config.log_iters == 0 or self.step == max_steps))
            if should_save:
                torch.cuda.empty_cache()
                self.save()
                torch.cuda.empty_cache()

            gc_interval = getattr(self.config, "gc_interval", 100)
            if self.step % gc_interval == 0:
                gc.collect()
                torch.cuda.empty_cache()

            if self.is_main_process:
                now = time.time()
                if not self.disable_wandb:
                    wandb_log = {}
                    if self.previous_time is not None:
                        wandb_log["iter_time"] = now - self.previous_time
                    for log_dict in ([gen_log, crit_log] if TRAIN_GEN else [crit_log]):
                        for k, v in log_dict.items():
                            if isinstance(v, torch.Tensor):
                                wandb_log[k] = v.detach().float().mean().item()
                            elif isinstance(v, (int, float)):
                                wandb_log[k] = float(v)
                    if wandb_log:
                        wandb.log(wandb_log, step=self.step)
                self.previous_time = now
