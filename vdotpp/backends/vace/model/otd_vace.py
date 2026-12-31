"""
VDOT / VDOT++ VACE Model: Optimal Transport Distillation for VACE multi-task.

VACE version using VaceWanModel with vace_context conditioning.
Supports DMD + Optimal Transport Distillation (+ optional GAN).
"""

from pipeline import BiTrainingPosePipeline
import torch.nn.functional as F
from typing import Optional, Tuple
import torch
import copy
import time

from model.base_vace import SelfForcingModel
from utils.sinkhorn import compute_ot_gradient
from vdotpp.config import resolve_ot_method


class OTDModelVACE(SelfForcingModel):
    def __init__(self, args, device):
        super().__init__(args, device)

        self.num_frame_per_block = getattr(args, "num_frame_per_block", 1)
        self.num_training_frames = getattr(args, "num_training_frames", 21)
        self.concat_time_embeddings = getattr(args, "concat_time_embeddings", False)
        self.use_gan = getattr(args, "use_gan", False)

        # GAN discriminator branch (only if use_gan)
        if self.use_gan:
            self.relativistic_discriminator = getattr(args, "relativistic_discriminator", False)
            atten_dim = 5120 if "14" in self.fake_model_name else 1536
            gan_layer_ids = getattr(args, "gan_layer_ids", None)
            if gan_layer_ids is not None:
                gan_layer_ids = [int(x) for x in gan_layer_ids]
            self.fake_score.adding_cls_branch(
                atten_dim=atten_dim, num_class=1,
                time_embed_dim=atten_dim if self.concat_time_embeddings else 0,
                gan_layer_ids=gan_layer_ids)
            print(f"  GAN layers: {gan_layer_ids if gan_layer_ids else '[13,21,29] (default)'}")
        self.fake_score.model.requires_grad_(True)

        if args.gradient_checkpointing:
            self.generator.enable_gradient_checkpointing()
            self.fake_score.enable_gradient_checkpointing()

        self.inference_pipeline: BiTrainingPosePipeline = None

        # Timestep
        self.num_train_timestep = args.num_train_timestep
        self.min_step = int(0.02 * self.num_train_timestep)
        self.max_step = int(0.98 * self.num_train_timestep)

        if hasattr(args, "real_guidance_scale"):
            self.real_guidance_scale = args.real_guidance_scale
            self.fake_guidance_scale = args.fake_guidance_scale
        else:
            self.real_guidance_scale = args.guidance_scale
            self.fake_guidance_scale = 0.0

        self.timestep_shift = getattr(args, "timestep_shift", 1.0)
        self.critic_timestep_shift = getattr(args, "critic_timestep_shift", self.timestep_shift)
        self.ts_schedule = getattr(args, "ts_schedule", True)
        self.ts_schedule_max = getattr(args, "ts_schedule_max", False)
        self.min_score_timestep = getattr(args, "min_score_timestep", 0)

        # GAN weights
        self.gan_g_weight = getattr(args, "gan_g_weight", 0.0)
        self.gan_d_weight = getattr(args, "gan_d_weight", 0.0)
        # "alternating": odd steps GAN, even steps DMD+OT (original)
        # "accumulate": every gen step does DMD+OT backward → empty_cache → GAN backward
        self.gan_mode = getattr(args, "gan_mode", "alternating")
        self.gan_split_forward = getattr(args, "gan_split_forward", False)
        self.gan_every_n = getattr(args, "gan_every_n", 5)  # GAN D every N-th critic step
        self.gan_g_every_n = getattr(args, "gan_g_every_n", self.gan_every_n)  # GAN G every N-th generator step
        self.dfake_gen_update_ratio = getattr(args, "dfake_gen_update_ratio", 5)
        self.gan_start_step = getattr(args, "gan_start_step", 0)
        self.gan_d_freeze_backbone = getattr(args, "gan_d_freeze_backbone", False)
        self.r1_weight = getattr(args, "r1_weight", 0)
        self.r2_weight = getattr(args, "r2_weight", 0)
        self.r1_sigma = getattr(args, "r1_sigma", 0.01)
        self.r2_sigma = getattr(args, "r2_sigma", 0.05)

        if getattr(self.scheduler, "alphas_cumprod", None) is not None:
            self.scheduler.alphas_cumprod = self.scheduler.alphas_cumprod.to(device)
        else:
            self.scheduler.alphas_cumprod = None

        # Optimal Transport Distillation
        self.ot_scales = getattr(args, "ot_scales", [2])
        self.ot_scale_weights = getattr(args, "ot_scale_weights", [1.0])
        self.ot_scale_iters = getattr(args, "ot_scale_iters", [60])
        self.ot_eps = getattr(args, "ot_eps", 0.1)
        self.ot_alpha = getattr(args, "ot_alpha", 0.1)
        self.ot_method = getattr(args, "ot_method", "sinkhorn")
        self.ot_n_projections = getattr(args, "ot_n_projections", 100)
        self.mb_n_samples = getattr(args, "mb_n_samples", 1500)
        self.mb_n_repeats = getattr(args, "mb_n_repeats", 1)
        self.ot_normalize_grad = getattr(args, "ot_normalize_grad", True)
        self.ot_debias = getattr(args, "ot_debias", False)

        # Progressive tau scheduling: tau anneals from tau_start to tau_target
        self.ot_tau_schedule = getattr(args, "ot_tau_schedule", False)
        self.ot_tau_start = getattr(args, "ot_tau_start", 10.0)
        self.ot_tau_target = getattr(args, "ot_tau_target", 0.05)
        self.ot_tau_warmup = getattr(args, "ot_tau_warmup", 400)
        self.ot_tau_anneal = getattr(args, "ot_tau_anneal", 200)

        # Unified VDOT / VDOT++ method resolution:
        #   method="vdot"   -> balanced OT (tau=None) + squared-L2 cost
        #   method="vdotpp" -> asymmetric unbalanced OT (tau=(0.1, 10.0)) + L1 cost
        self.method, self.ot_cost_type, self.ot_tau = resolve_ot_method(args)
        if self.method == "vdot":
            self.ot_tau_schedule = False

        # Loss weights
        self.w_ot = getattr(args, "w_ot_base", 0.8)
        self.w_dmd = getattr(args, "w_dmd_base", 0.2)

        print("=" * 60)
        print(f"Unified OTD VACE [{self.method.upper()}]: use_gan={self.use_gan}, w_dmd={self.w_dmd}, w_ot={self.w_ot}")
        print(f"  ot_cost_type={self.ot_cost_type}, ot_tau={self.ot_tau}, ot_scales={self.ot_scales}")
        print(f"  ot_norm={self.ot_normalize_grad}, ot_debias={self.ot_debias}")
        if self.ot_tau_schedule:
            print(f"  tau_schedule: {self.ot_tau_start} → {self.ot_tau_target}, warmup={self.ot_tau_warmup}, anneal={self.ot_tau_anneal}")
        print("=" * 60)

    # ===== Score computation =====

    def _compute_kl_grad(self, noisy, timestep, cond, uncond):
        """DMD KL gradient (all no_grad)."""
        _, pred_fake = self.fake_score(
            noisy_image_or_video=noisy, conditional_dict=cond, timestep=timestep)
        if self.fake_guidance_scale != 0.0:
            _, pred_fake_uc = self.fake_score(
                noisy_image_or_video=noisy, conditional_dict=uncond, timestep=timestep)
            pred_fake = pred_fake + (pred_fake - pred_fake_uc) * self.fake_guidance_scale

        v_c, _ = self.real_score(noisy_image_or_video=noisy, conditional_dict=cond, timestep=timestep)
        v_uc, _ = self.real_score(noisy_image_or_video=noisy, conditional_dict=uncond, timestep=timestep)
        v = v_uc + (v_c - v_uc) * self.real_guidance_scale
        pred_real = self.real_score._convert_flow_pred_to_x0(
            v.flatten(0, 1), noisy.flatten(0, 1), timestep.flatten(0, 1)).unflatten(0, v.shape[:2])

        grad = (pred_fake - pred_real)
        grad = grad * (timestep.reshape(*timestep.shape, 1, 1, 1) / 1000.0)
        return torch.nan_to_num(grad), {"dmd_grad_norm": torch.mean(torch.abs(grad)).detach()}

    def _get_current_tau(self, step):
        """Get tau for current step based on schedule."""
        if not self.ot_tau_schedule:
            return self.ot_tau
        if step < self.ot_tau_warmup:
            return self.ot_tau_start
        elif step < self.ot_tau_warmup + self.ot_tau_anneal:
            progress = (step - self.ot_tau_warmup) / self.ot_tau_anneal
            return self.ot_tau_start + (self.ot_tau_target - self.ot_tau_start) * progress
        else:
            return self.ot_tau_target

    def _compute_ot_grad(self, noisy, timestep, cond, uncond, text_prompts=None, step_now=0):
        """Optimal Transport Distillation gradient."""
        with torch.no_grad():
            _, pred_fake = self.fake_score(
                noisy_image_or_video=noisy, conditional_dict=cond, timestep=timestep)

            v_c, _ = self.real_score(noisy_image_or_video=noisy, conditional_dict=cond, timestep=timestep)
            v_uc, _ = self.real_score(noisy_image_or_video=noisy, conditional_dict=uncond, timestep=timestep)
            v = v_uc + (v_c - v_uc) * self.real_guidance_scale
            pred_real = self.real_score._convert_flow_pred_to_x0(
                v.flatten(0, 1), noisy.flatten(0, 1), timestep.flatten(0, 1)).unflatten(0, v.shape[:2])

        # OT gradient (pred_fake needs grad for autograd inside compute_ot_gradient)
        t0 = time.time()
        ot_grad, ot_cost = compute_ot_gradient(
            fake_latent=pred_fake.detach(),  # detach from score network, sinkhorn creates its own graph
            real_latent=pred_real.detach(),
            scales=self.ot_scales, scale_weights=self.ot_scale_weights,
            scale_iters=self.ot_scale_iters,
            eps=self.ot_eps, p=2, debias=self.ot_debias,
            cost_type=self.ot_cost_type,
            ot_method=self.ot_method, n_projections=self.ot_n_projections,
            mb_n_samples=self.mb_n_samples, mb_n_repeats=self.mb_n_repeats,
            tau=self._get_current_tau(step_now))
        grad_norm = ot_grad.flatten(2).norm(dim=-1).mean().item()
        current_tau = self._get_current_tau(step_now)
        print(f"OT: {time.time()-t0:.1f}s, cost={ot_cost.item():.4f}, grad_norm={grad_norm:.6f}, tau={current_tau}")

        if self.ot_normalize_grad:
            ot_grad = ot_grad / (ot_grad.flatten(2).norm(dim=-1, keepdim=True).unsqueeze(-1).unsqueeze(-1) + 1e-8)
        return torch.nan_to_num(ot_grad)

    # ===== Helpers =====

    def _sample_noisy(self, x, ts_from, ts_to):
        B, T = x.shape[:2]
        min_ts = ts_to if self.ts_schedule and ts_to is not None else self.min_step
        max_ts = ts_from if self.ts_schedule_max and ts_from is not None else self.max_step
        ts_idx = self._get_timestep(min_ts, max_ts, B, T, self.num_frame_per_block, True)
        # Map integer indices to scheduler timesteps (handles both FlowMatch and UniPC)
        if hasattr(self.scheduler, 'timesteps') and len(self.scheduler.timesteps) >= max_ts:
            ts = self.scheduler.timesteps.to(ts_idx.device)[ts_idx]
        else:
            ts = ts_idx.float()
            if self.timestep_shift > 1:
                ts = self.timestep_shift * (ts / 1000) / (1 + (self.timestep_shift - 1) * (ts / 1000)) * 1000
        ts = ts.clamp(self.min_step, self.max_step)
        noise = torch.randn_like(x)
        noisy = self.scheduler.add_noise(
            x.flatten(0, 1), noise.flatten(0, 1), ts.flatten(0, 1)
        ).detach().unflatten(0, (B, T))
        return noisy, ts, noise

    def _initialize_inference_pipeline(self):
        self.inference_pipeline = BiTrainingPosePipeline(
            denoising_step_list=self.denoising_step_list,
            scheduler=self.scheduler, generator=self.generator)

    def _run_generator(self, shape, cond, exit_flag=None, noise=None, step_noises=None):
        if noise is None:
            noise = torch.randn(shape, device=self.device, dtype=self.dtype)
        if self.inference_pipeline is None:
            self._initialize_inference_pipeline()
        return self.inference_pipeline.inference_with_trajectory(
            noise=noise, exit_flags=exit_flag, step_noises=step_noises, **cond)

    def renorm_to_std_2_shape(self, x, n=21):
        c = x.shape[1]
        if c < n:
            x = torch.cat([x, x[:, -1:].repeat(1, n - c, 1, 1, 1)], dim=1)
        elif c > n:
            x = x[:, :n]
        return x

    # ===== Generator Loss =====

    def generator_loss(self, image_or_video_shape, conditional_dict, unconditional_dict,
                        clean_latent, exit_flag=None, step_now=0, text_prompts=None,
                        loss_scale=1.0, grad_accum_steps=1,
                        vace_context=None, **kw):
        """
        DMD + OT + optional GAN.
        gan_mode="alternating": odd steps GAN only, even steps DMD+OT only.
        gan_mode="accumulate": every step DMD+OT backward, then GAN backward (grad accumulation).
        """
        cond = conditional_dict
        uncond = unconditional_dict
        cond["prompt_embeds"] = cond["prompt_embeds"].to(dtype=self.dtype)
        uncond["prompt_embeds"] = uncond["prompt_embeds"].to(dtype=self.dtype)
        cond["vace_context"] = vace_context
        uncond["vace_context"] = vace_context

        # === Alternating mode: GAN G replaces DMD+OT on gan_g steps ===
        if self.use_gan and self.gan_mode == "alternating" and step_now >= self.gan_start_step:
            gen_idx = step_now // self.dfake_gen_update_ratio
            if gen_idx % self.gan_g_every_n == (self.gan_g_every_n - 1):
                return self._generator_loss_gan(image_or_video_shape, cond, clean_latent, exit_flag)

        # === DMD + OT ===
        # Save initial + transition noises for exact trajectory reuse in accumulate GAN G step
        gen_noise = torch.randn(image_or_video_shape, device=self.device, dtype=self.dtype)
        num_transitions = (
            int(exit_flag[0]) if exit_flag is not None else max(len(self.denoising_step_list) - 1, 0)
        )
        step_noises = [
            torch.randn(image_or_video_shape, device=self.device, dtype=self.dtype)
            for _ in range(max(num_transitions, 0))
        ]
        pred, ts_from, ts_to = self._run_generator(
            image_or_video_shape, cond, exit_flag, noise=gen_noise, step_noises=step_noises
        )

        with torch.no_grad():
            noisy, ts, _ = self._sample_noisy(pred, ts_from, ts_to)
            grad_dmd, dmd_log = self._compute_kl_grad(noisy, ts, cond, uncond)
        dmd_loss = 0.5 * F.mse_loss(
            pred.double(), (pred.double() - grad_dmd.double()).detach(), reduction="mean")

        with torch.no_grad():
            noisy2, ts2, _ = self._sample_noisy(pred, ts_from, ts_to)
        grad_ot = self._compute_ot_grad(noisy2, ts2, cond, uncond, text_prompts=text_prompts, step_now=step_now)
        ot_loss = 0.5 * F.mse_loss(
            pred.double(), (pred.double() - self.ot_alpha * grad_ot.double()).detach(), reduction="mean")

        dmd_ot_loss = self.w_dmd * dmd_loss + self.w_ot * ot_loss
        log = {**dmd_log, "dmd_loss": dmd_loss.item(), "ot_loss": ot_loss.item()}

        # === Accumulate mode: DMD+OT every generator step, GAN G gated by gan_g_every_n ===
        if self.use_gan and self.gan_mode == "accumulate" and step_now >= self.gan_start_step:
            gen_idx = step_now // self.dfake_gen_update_ratio
            is_gan_step = gen_idx % self.gan_g_every_n == (self.gan_g_every_n - 1)

            if is_gan_step:
                # GAN G step: backward DMD+OT first, then GAN G with same noise
                dmd_ot_val = dmd_ot_loss.item()
                scaled_loss = dmd_ot_loss * loss_scale / grad_accum_steps
                scaled_loss.backward()
                del pred, noisy, noisy2, grad_dmd, grad_ot, dmd_loss, ot_loss, dmd_ot_loss, scaled_loss
                torch.cuda.empty_cache()

                # GAN G with same noise trajectory as DMD+OT
                gan_loss, _ = self._generator_loss_gan(
                    image_or_video_shape, cond, clean_latent, exit_flag,
                    noise=gen_noise, step_noises=step_noises,
                )
                gan_val = gan_loss.item()
                scaled_gan = gan_loss * loss_scale / grad_accum_steps
                scaled_gan.backward()
                del scaled_gan
                torch.cuda.empty_cache()

                print(f"G loss [accum]: dmd_ot={dmd_ot_val:.4f}, gan={gan_val:.4f}")
                log["gan_g_loss"] = gan_val
            else:
                # Non-GAN step: just DMD+OT
                scaled_loss = dmd_ot_loss * loss_scale / grad_accum_steps
                scaled_loss.backward()
                print(f"G loss [accum]: dmd_ot={dmd_ot_loss.item():.4f}")

            return None, log

        print(f"G loss: dmd={dmd_loss.item():.4f}, ot={ot_loss.item():.4f}, total={dmd_ot_loss.item():.4f}")
        return dmd_ot_loss, log

    def _generator_loss_gan(self, shape, cond, clean_latent, exit_flag, noise=None, step_noises=None):
        """GAN generator loss (only used if use_gan=True)."""
        pred, ts_from, ts_to = self._run_generator(
            shape, cond, exit_flag, noise=noise, step_noises=step_noises
        )
        min_ts = ts_to if self.ts_schedule and ts_to is not None else self.min_score_timestep
        max_ts = ts_from if self.ts_schedule_max and ts_from is not None else self.num_train_timestep
        ct = self._get_timestep(min_ts, max_ts, shape[0], shape[1], self.num_frame_per_block, True).float()
        if self.critic_timestep_shift > 1:
            ct = self.critic_timestep_shift * (ct / 1000) / (1 + (self.critic_timestep_shift - 1) * (ct / 1000)) * 1000
        ct = ct.clamp(self.min_step, self.max_step)

        n = torch.randn_like(pred)
        nf = self.scheduler.add_noise(pred.flatten(0, 1), n.flatten(0, 1), ct.flatten(0, 1)).unflatten(0, shape[:2])
        real = self.renorm_to_std_2_shape(clean_latent.clone(), n=shape[1])
        n2 = torch.randn_like(real)
        nr = self.scheduler.add_noise(real.flatten(0, 1), n2.flatten(0, 1), ct.flatten(0, 1)).unflatten(0, shape[:2])

        if self.gan_split_forward:
            # Split forward: fake and real separately to save GPU memory
            _, _, fl = self.fake_score(
                noisy_image_or_video=nf, conditional_dict=cond,
                timestep=ct, classify_mode=True,
                concat_time_embeddings=self.concat_time_embeddings)
            if self.relativistic_discriminator:
                with torch.no_grad():
                    _, _, rl = self.fake_score(
                        noisy_image_or_video=nr, conditional_dict=cond,
                        timestep=ct, classify_mode=True,
                        concat_time_embeddings=self.concat_time_embeddings)
                loss = F.softplus(-(fl - rl).float()).mean() * self.gan_g_weight
            else:
                loss = F.softplus(-fl.float()).mean() * self.gan_g_weight
        else:
            # Concat forward: original approach (double vace_context as well for batch_size > 1)
            c2 = {"prompt_embeds": torch.cat([cond["prompt_embeds"]] * 2, dim=0)}
            vc = cond.get("vace_context")
            if vc is not None:
                c2["vace_context"] = list(vc) * 2 if isinstance(vc, (list, tuple)) else torch.cat([vc] * 2, dim=0)
            _, _, logit = self.fake_score(
                noisy_image_or_video=torch.cat([nf, nr], dim=0), conditional_dict=c2,
                timestep=torch.cat([ct, ct], dim=0), classify_mode=True,
                concat_time_embeddings=self.concat_time_embeddings)
            fl, rl = logit.chunk(2, dim=0)
            if self.relativistic_discriminator:
                loss = F.softplus(-(fl - rl).float()).mean() * self.gan_g_weight
            else:
                loss = F.softplus(-fl.float()).mean() * self.gan_g_weight
        print(f"G GAN loss: {loss.item():.4f}")
        return loss, {"gan_g_loss": loss.item()}

    # ===== Critic Loss =====

    def critic_loss(self, image_or_video_shape, conditional_dict, unconditional_dict,
                     clean_latent, real_image_or_video, exit_flag=None, step_now=0,
                     loss_scale=1.0, grad_accum_steps=1, vace_context=None, **kw):
        """
        Denoising loss + optional GAN D loss.
        gan_mode="alternating": GAN D on odd steps only.
        gan_mode="accumulate": denoising backward, then GAN D backward every step.
        """

        conditional_dict["vace_context"] = vace_context
        unconditional_dict["vace_context"] = vace_context

        # === Alternating mode: GAN D step skips denoising entirely ===
        if self.use_gan and self.gan_mode == "alternating" and step_now >= self.gan_start_step:
            if step_now % self.gan_every_n == (self.gan_every_n - 1):
                # GAN D only — no denoising forward, saves memory
                with torch.no_grad():
                    gen, ts_from, ts_to = self._run_generator(image_or_video_shape, conditional_dict, exit_flag)
                gan_d, r1, r2 = self._critic_loss_gan(
                    image_or_video_shape, conditional_dict, gen, real_image_or_video, ts_from, ts_to)
                print(f"Critic GAN D loss: {gan_d.item():.4f}")
                log = {"gan_d_loss": gan_d.item()}
                return (0, gan_d, r1, r2), log

        # Denoising loss for fake score calibration
        with torch.no_grad():
            gen, ts_from, ts_to = self._run_generator(image_or_video_shape, conditional_dict, exit_flag)

        noisy, ts, noise = self._sample_noisy(gen, ts_from, ts_to)
        _, pred_fake = self.fake_score(
            noisy_image_or_video=noisy, conditional_dict=conditional_dict, timestep=ts)

        from utils.wan_wrapper_2 import WanDiffusionWrapper
        flow = WanDiffusionWrapper._convert_x0_to_flow_pred(
            self.scheduler, pred_fake.flatten(0, 1), noisy.flatten(0, 1), ts.flatten(0, 1))
        denoising_loss = self.denoising_loss_func(
            x=gen.flatten(0, 1), x_pred=pred_fake.flatten(0, 1),
            noise=noise.flatten(0, 1), noise_pred=None,
            alphas_cumprod=self.scheduler.alphas_cumprod,
            timestep=ts.flatten(0, 1), flow_pred=flow)

        print(f"Critic denoising loss: {denoising_loss.item():.4f}")
        log = {"denoising_loss": denoising_loss.item()}

        if not self.use_gan:
            return (denoising_loss, 0, 0, 0), log

        # === Accumulate mode: denoising and GAN D separated, using gan_every_n ===
        if self.gan_mode == "accumulate" and step_now >= self.gan_start_step:
            is_gan_d_step = (step_now % self.gan_every_n == (self.gan_every_n - 1))

            if is_gan_d_step:
                # GAN D step: backward denoising first to free activations, then GAN D
                denoise_val = denoising_loss.item()
                scaled_denoise = denoising_loss * loss_scale / grad_accum_steps
                scaled_denoise.backward()  # free forward activations, grad → param.grad (CPU)
                del noisy, noise, pred_fake, flow, denoising_loss, scaled_denoise
                torch.cuda.empty_cache()

                gan_d, r1, r2 = self._critic_loss_gan(
                    image_or_video_shape, conditional_dict, gen, real_image_or_video, ts_from, ts_to)

                gan_d_val = gan_d.item()
                scaled_gan = (gan_d + 0.5 * (r1 + r2)) * loss_scale / grad_accum_steps
                scaled_gan.backward()  # GAN D grad accumulates onto param.grad
                del scaled_gan
                torch.cuda.empty_cache()
                print(f"Critic [accum] denoise={denoise_val:.4f}, GAN D={gan_d_val:.4f}")
                log["denoising_loss"] = denoise_val
                log["gan_d_loss"] = gan_d_val
            else:
                # Non-GAN step: denoising only
                denoise_val = denoising_loss.item()
                scaled = denoising_loss * loss_scale / grad_accum_steps
                scaled.backward()
                del noisy, noise, pred_fake, flow, denoising_loss, scaled
                torch.cuda.empty_cache()
                print(f"Critic [accum] denoise: {denoise_val:.4f}")

            return None, log

        # Non-GAN step: denoising only
        return (denoising_loss, 0, 0, 0), log

    def _compute_r1_penalty(self, nr, cond, ct, rl_orig=None):
        """R1 gradient penalty on real samples (finite-difference approximation)."""
        nr_perturbed = nr.clone() + self.r1_sigma * torch.randn_like(nr)
        _, _, rl_perturbed = self.fake_score(
            noisy_image_or_video=nr_perturbed, conditional_dict=cond,
            timestep=ct, classify_mode=True,
            concat_time_embeddings=self.concat_time_embeddings)
        if rl_orig is None:
            with torch.no_grad():
                _, _, rl_orig = self.fake_score(
                    noisy_image_or_video=nr, conditional_dict=cond,
                    timestep=ct, classify_mode=True,
                    concat_time_embeddings=self.concat_time_embeddings)
        r1_grad = (rl_perturbed.float() - rl_orig.detach().float()) / self.r1_sigma
        r1 = self.r1_weight * torch.mean(r1_grad ** 2)
        return r1

    def _zero_backbone_grads(self):
        """Zero out backbone gradients, keeping only GAN head grads (FSDP-compatible)."""
        for name, param in self.fake_score.named_parameters():
            if param.grad is not None:
                if not ("_cls_pred_branch" in name or "_gan_ca_blocks" in name or "_register_tokens" in name):
                    param.grad = None

    def _critic_loss_gan(self, shape, cond, gen, real, ts_from, ts_to):
        """GAN discriminator loss."""
        min_ts = ts_to if self.ts_schedule and ts_to is not None else self.min_score_timestep
        max_ts = ts_from if self.ts_schedule_max and ts_from is not None else self.num_train_timestep
        ct = self._get_timestep(min_ts, max_ts, shape[0], shape[1], self.num_frame_per_block, True).float()
        if self.critic_timestep_shift > 1:
            ct = self.critic_timestep_shift * (ct / 1000) / (1 + (self.critic_timestep_shift - 1) * (ct / 1000)) * 1000
        ct = ct.clamp(self.min_step, self.max_step)

        real = self.renorm_to_std_2_shape(real, n=shape[1])
        n = torch.randn_like(gen)
        nf = self.scheduler.add_noise(gen.flatten(0, 1), n.flatten(0, 1), ct.flatten(0, 1)).unflatten(0, shape[:2])
        nr = self.scheduler.add_noise(real.flatten(0, 1), n.flatten(0, 1), ct.flatten(0, 1)).unflatten(0, shape[:2])

        if self.gan_split_forward:
            # Split forward to save memory
            _, _, fl = self.fake_score(
                noisy_image_or_video=nf, conditional_dict=cond,
                timestep=ct, classify_mode=True,
                concat_time_embeddings=self.concat_time_embeddings)
            _, _, rl = self.fake_score(
                noisy_image_or_video=nr, conditional_dict=cond,
                timestep=ct, classify_mode=True,
                concat_time_embeddings=self.concat_time_embeddings)
        else:
            # Concat forward (double vace_context as well for batch_size > 1)
            c2 = copy.copy(cond)
            c2["prompt_embeds"] = torch.cat([cond["prompt_embeds"]] * 2, dim=0)
            vc = cond.get("vace_context")
            if vc is not None:
                c2["vace_context"] = list(vc) * 2 if isinstance(vc, (list, tuple)) else torch.cat([vc] * 2, dim=0)
            _, _, logit = self.fake_score(
                noisy_image_or_video=torch.cat([nf, nr], dim=0), conditional_dict=c2,
                timestep=torch.cat([ct, ct], dim=0), classify_mode=True,
                concat_time_embeddings=self.concat_time_embeddings)
            fl, rl = logit.chunk(2, dim=0)

        if self.relativistic_discriminator:
            gd = F.softplus(-(rl - fl).float()).mean() * self.gan_d_weight
        else:
            gd = (F.softplus(-rl.float()).mean() + F.softplus(fl.float()).mean()) * self.gan_d_weight
        # R1 gradient penalty on real samples
        r1 = torch.zeros_like(gd)
        if self.r1_weight > 0:
            r1 = self._compute_r1_penalty(nr, cond, ct, rl_orig=rl)

        return gd, r1, torch.zeros_like(gd)
