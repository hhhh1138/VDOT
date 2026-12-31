"""
VDOT / VDOT++ VACE Trainer: Optimal Transport Distillation for multi-task VACE.
Uses TextMultiTaskVideoDataset and VACE conditioning with local-first byte IO.
"""

import gc, os, io, time, subprocess
import torch
import torch.nn.functional as F
import torch.distributed as dist
import wandb
from PIL import Image
import torchvision.transforms.functional as TF
from omegaconf import OmegaConf

from vdotpp.io import ByteClient, atomic_checkpoint

from utils.dataset import TextMultiTaskVideoDataset, cycle
from utils.distributed import EMA_FSDP, fsdp_wrap, fsdp_state_dict, setup_for_distributed
from utils.misc import set_seed, merge_dict_list
from utils.preprocess import VaceVideoProcessor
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
            s = torch.randint(0, 10000000, (1,), device=self.device)
            dist.broadcast(s, src=0)
            config.seed = s.item()
        set_seed(config.seed + global_rank)

        if self.is_main_process and not self.disable_wandb:
            wandb.login()
            wandb.init(config=OmegaConf.to_container(config, resolve=True),
                       name=config.config_name, mode="online",
                       entity=config.wandb_entity, project=config.wandb_project,
                       dir=config.wandb_save_dir)

        self.output_path = config.logdir
        self.model = build_model(config, device=self.device)

        gen_offload = getattr(config, "generator_cpu_offload", True)
        fake_offload = getattr(config, "fake_score_cpu_offload", True)
        offload_map = {"generator": gen_offload, "real_score": True, "fake_score": fake_offload, "text_encoder": True}
        for attr in ["generator", "real_score", "fake_score", "text_encoder"]:
            wrap_key = f"{attr}_fsdp_wrap_strategy" if attr != "text_encoder" else "text_encoder_fsdp_wrap_strategy"
            setattr(self.model, attr, fsdp_wrap(
                getattr(self.model, attr), sharding_strategy=config.sharding_strategy,
                mixed_precision=config.mixed_precision,
                wrap_strategy=getattr(config, wrap_key, "size"), cpu_offload=offload_map[attr]))
        print(f"FSDP offload: generator={gen_offload}, fake_score={fake_offload}, real_score=True, text_encoder=True")

        self.generator_optimizer = torch.optim.AdamW(
            [p for p in self.model.generator.parameters() if p.requires_grad],
            lr=config.lr, betas=(config.beta1, config.beta2),
            weight_decay=getattr(config, "weight_decay", 0))

        fp, dp = [], []
        for n, p in self.model.fake_score.named_parameters():
            if p.requires_grad:
                (dp if "_cls_pred_branch" in n or "_gan_ca_blocks" in n or "_register_tokens" in n else fp).append(p)
        self.critic_param_groups = [
            {"params": fp, "lr": config.lr_critic},
            {"params": dp, "lr": config.lr_critic * getattr(config, "discriminator_lr_multiplier", 1)}]
        self.critic_optimizer = torch.optim.AdamW(
            self.critic_param_groups, betas=(config.beta1_critic, config.beta2_critic))

        dataset = TextMultiTaskVideoDataset(config.data_path)
        sampler = torch.utils.data.distributed.DistributedSampler(dataset, shuffle=True, drop_last=True)
        self.dataloader = cycle(torch.utils.data.DataLoader(
            dataset, batch_size=config.batch_size, sampler=sampler, num_workers=8))
        if dist.get_rank() == 0: print(f"DATASET SIZE {len(dataset)}")

        self.generator_ema = None
        ew = getattr(config, "ema_weight", 0)
        ema_start = getattr(config, "ema_start_step", 200)
        if ew and ew > 0 and self.step >= ema_start:
            self.generator_ema = EMA_FSDP(self.model.generator, decay=ew, is_main=self.is_main_process)

        self.max_grad_norm_generator = getattr(config, "max_grad_norm_generator", 5.0)
        self.max_grad_norm_critic = getattr(config, "max_grad_norm_critic", 5.0)
        self.previous_time = None

        vs = (4, 8, 8); ps = (1, 2, 2)
        self.vid_proc = VaceVideoProcessor(
            downsample=tuple([a*b for a, b in zip(vs, ps)]),
            min_area=480*832, max_area=480*832, min_fps=16, max_fps=16,
            zero_start=True, seq_len=32760, keep_last=True)
        self.sample_neg_prompt = '\u8272\u8c03\u8273\u4e3d\uff0c\u8fc7\u66dd\uff0c\u9759\u6001\uff0c\u7ec6\u8282\u6a21\u7cca\u4e0d\u6e05\uff0c\u5b57\u5e55\uff0c\u98ce\u683c\uff0c\u4f5c\u54c1\uff0c\u753b\u4f5c\uff0c\u753b\u9762\uff0c\u9759\u6b62\uff0c\u6574\u4f53\u53d1\u7070\uff0c\u6700\u5dee\u8d28\u91cf\uff0c\u4f4e\u8d28\u91cf\uff0cJPEG\u538b\u7f29\u6b8b\u7559\uff0c\u4e11\u964b\u7684\uff0c\u6b8b\u7f3a\u7684\uff0c\u591a\u4f59\u7684\u624b\u6307\uff0c\u753b\u5f97\u4e0d\u597d\u7684\u624b\u90e8\uff0c\u753b\u5f97\u4e0d\u597d\u7684\u8138\u90e8\uff0c\u7578\u5f62\u7684\uff0c\u6bc1\u5bb9\u7684\uff0c\u5f62\u6001\u7578\u5f62\u7684\u80a2\u4f53\uff0c\u624b\u6307\u878d\u5408\uff0c\u9759\u6b62\u4e0d\u52a8\u7684\u753b\u9762\uff0c\u6742\u4e71\u7684\u80cc\u666f\uff0c\u4e09\u6761\u817f\uff0c\u80cc\u666f\u4eba\u5f88\u591a\uff0c\u5012\u7740\u8d70'

        self.client = ByteClient()

    def save(self):
        generator_sd = fsdp_state_dict(self.model.generator)
        if self.is_main_process:
            sd = {"generator": generator_sd}
            if self.generator_ema is not None and self.generator_ema.state_dict():
                sd["generator_ema"] = {
                    k: v.to(dtype=generator_sd[k].dtype if k in generator_sd else self.dtype)
                    for k, v in self.generator_ema.state_dict().items()
                }
            atomic_checkpoint(sd, self.output_path, self.step)
            del sd

    def robust_get(self, client, path, max_retries=50, retry_interval=3):
        path = str(path)
        if "s3://" not in path:
            with open(path, "rb") as stream:
                return stream.read()
        if not client: raise RuntimeError(f"No byte client for {path}")
        NetworkConnectionError = OSError
        for i in range(max(max_retries, 1)):
            try: return client.get(path)
            except NetworkConnectionError as e:
                print(f"[Warn] Net error ({i+1}): {e}"); time.sleep(retry_interval * min(4, i+1))
        raise RuntimeError(f"Failed: {path}")

    def vace_encode_frames(self, frames, ref_images, masks=None, vae=None):
        vae = self.model.vae if vae is None else vae
        if ref_images is None: ref_images = [None] * len(frames)
        if masks is None:
            latents = vae.encode(frames)
        else:
            masks = [torch.where(m > 0.5, 1.0, 0.0) for m in masks]
            inactive = [i*(1-m) for i, m in zip(frames, masks)]
            reactive = [i*m for i, m in zip(frames, masks)]
            latents = [torch.cat((u, c), dim=0) for u, c in zip(vae.encode(inactive), vae.encode(reactive))]
        out = []
        for lat, refs in zip(latents, ref_images):
            if refs is not None:
                rl = vae.encode(refs) if masks is None else [torch.cat((u, torch.zeros_like(u)), dim=0) for u in vae.encode(refs)]
                lat = torch.cat([*rl, lat], dim=1)
            out.append(lat)
        return out

    def vace_encode_masks(self, masks, ref_images=None, vae_stride=(4, 8, 8)):
        if ref_images is None: ref_images = [None] * len(masks)
        result = []
        for mask, refs in zip(masks, ref_images):
            c, d, h, w = mask.shape
            nd = int((d+3)//vae_stride[0])
            h = 2*(int(h)//(vae_stride[1]*2)); w = 2*(int(w)//(vae_stride[2]*2))
            m = mask[0].view(d, h, vae_stride[1], w, vae_stride[1]).permute(2,4,0,1,3)
            m = m.reshape(vae_stride[1]*vae_stride[2], d, h, w)
            m = F.interpolate(m.unsqueeze(0), size=(nd,h,w), mode="nearest-exact").squeeze(0)
            if refs is not None: m = torch.cat((torch.zeros_like(m[:,:len(refs)]), m), dim=1)
            result.append(m)
        return result

    def vace_latent(self, z, m, dtype=torch.bfloat16):
        return [torch.cat([zz, mm], dim=0).to(dtype=dtype) for zz, mm in zip(z, m)]

    def prepare_source(self, src_video, src_mask, src_ref_images, num_frames, image_size, device, task_names):
        area = image_size[0]*image_size[1]
        self.vid_proc.set_area(area)
        self.vid_proc.set_seq_len(32760 if area == 480*832 else 75600)
        image_size = (image_size[1], image_size[0])
        image_sizes = []
        for i, (sv, sm) in enumerate(zip(src_video, src_mask)):
            sample_task = (
                [task_names[i]]
                if isinstance(task_names, (list, tuple)) and i < len(task_names)
                else task_names
            )
            if sm is not None and sv is not None:
                src_video[i], src_mask[i], _, _, _ = self.vid_proc.load_video_pair(sv[0], sm[0], sample_task)
                src_video[i] = src_video[i].to(device)
                src_mask[i] = torch.clamp((src_mask[i][:1].to(device)+1)/2, 0, 1)
                image_sizes.append(src_video[i].shape[2:])
            elif sv is None:
                src_video[i] = torch.zeros((3, num_frames, *image_size), device=device)
                src_mask[i] = torch.ones_like(src_video[i])
                image_sizes.append(image_size)
            else:
                src_video[i], _, _, _ = self.vid_proc.load_video(sv[0], sample_task)
                src_video[i] = src_video[i].to(device)
                src_mask[i] = torch.ones_like(src_video[i])
                image_sizes.append(src_video[i].shape[2:])
        for i, ri in enumerate(src_ref_images):
            if ri is not None:
                isz = image_sizes[i]
                for j, r in enumerate(ri):
                    if r is not None:
                        data = self.robust_get(self.client, r)
                        img = TF.to_tensor(Image.open(io.BytesIO(data)).convert("RGB")).sub_(0.5).div_(0.5).unsqueeze(1)
                        if img.shape[-2:] != isz:
                            ch, cw = isz; rh, rw = img.shape[-2:]
                            canvas = torch.ones((3,1,ch,cw), device=device)
                            s = min(ch/rh, cw/rw); nh, nw = int(rh*s), int(rw*s)
                            res = F.interpolate(img.squeeze(1).unsqueeze(0),(nh,nw),mode="bilinear",align_corners=False).squeeze(0).unsqueeze(1)
                            t, l = (ch-nh)//2, (cw-nw)//2
                            canvas[:,:,t:t+nh,l:l+nw] = res; img = canvas
                        src_ref_images[i][j] = img.to(device)
        return src_video, src_mask, src_ref_images

    def fwdbwd_one_step(self, batch, train_gen, exit_flag, step_now):
        self.model.eval()
        if self.step % 20 == 0: torch.cuda.empty_cache()

        prompts = batch["prompts"]
        vid_path = batch["video_path"]; task = batch["task_name"]
        mask_path = batch["mask_video_path"]; ref_path = batch["ref_image_path"]

        gt_base = getattr(self.config, "artgrid_gt_base", os.environ.get("VDOT_GT_ROOT", "data/gt"))
        gt_paths = []
        for t_name, v_p, r_p in zip(task, vid_path, ref_path):
            if t_name != "reference":
                gt_paths.append(os.path.join(gt_base, os.path.basename(str(v_p))))
            else:
                fn = os.path.basename(str(r_p).split(",")[0])
                gt_paths.append(os.path.join(gt_base, fn.split(".")[0].split("_")[0] + ".mp4"))

        cl_list = []
        with torch.no_grad():
            for gp in gt_paths:
                # Always load ground-truth target video in RGB ("gt"), never convert GT to greyscale on grey tasks.
                sv, _, _ = self.prepare_source([[gp]], [None], [None], 81, (832, 480), self.device, ["gt"])
                cl_list.append(self.model.vae.encode_to_latent(sv[0].unsqueeze(0)).to(self.device, self.dtype).squeeze(0))

        bs = len(prompts); shape = list(self.config.image_or_video_shape); shape[0] = bs

        with torch.no_grad():
            cond = self.model.text_encoder(text_prompts=prompts)
            if not getattr(self, "_uncond", None) or self._uncond["prompt_embeds"].shape[0] != bs:
                self._uncond = {k: v.detach() for k, v in self.model.text_encoder(text_prompts=[self.sample_neg_prompt]*bs).items()}
            uncond = self._uncond

            # Condition encoding: video, mask, ref from batch (copy lists so batch is reusable across G and D)
            sv_in = [[v_p] if isinstance(v_p, str) and v_p else None for v_p in vid_path]
            sm_in = [[m_p] if isinstance(m_p, str) and m_p else None for m_p in mask_path]
            sr_in = [
                ([p.strip() for p in r_p.split(",") if p.strip()] or None)
                if isinstance(r_p, str) and r_p.strip() else None
                for r_p in ref_path
            ]
            sv, sm, sr = self.prepare_source(sv_in, sm_in, sr_in, 81, (832, 480), self.device, list(task))
            z0 = self.vace_encode_frames(sv, sr, masks=sm, vae=self.model.vae)
            m0 = self.vace_encode_masks(sm, sr)
            z = self.vace_latent(z0, m0, self.dtype)

            # Match official VACE / DiffSynth training & inference convention:
            # when R reference images are prepended to vace_context (total frames = 21 + R),
            # prepend the corresponding reference latents to clean GT and expand shape[1] to 21 + R.
            target_frames = max(zi.shape[1] for zi in z)
            aligned_clean = []
            for cl_i, z0_i, refs_i in zip(cl_list, z0, sr):
                if refs_i is not None and len(refs_i) > 0:
                    num_refs = len(refs_i)
                    c_dim = cl_i.shape[1]
                    ref_lat = z0_i[:c_dim, :num_refs].permute(1, 0, 2, 3).to(
                        device=cl_i.device, dtype=cl_i.dtype
                    )
                    cl_i = torch.cat([ref_lat, cl_i], dim=0)
                if cl_i.shape[0] < target_frames:
                    cl_i = torch.cat([cl_i, cl_i[-1:].repeat(target_frames - cl_i.shape[0], 1, 1, 1)], dim=0)
                elif cl_i.shape[0] > target_frames:
                    cl_i = cl_i[:target_frames]
                aligned_clean.append(cl_i)
            clean = torch.stack(aligned_clean).float()
            shape[1] = target_frames

        if train_gen:
            loss, log = self.model.generator_loss(
                image_or_video_shape=shape, conditional_dict=cond, unconditional_dict=uncond,
                clean_latent=clean, exit_flag=exit_flag, vace_context=z,
                step_now=step_now, text_prompts=prompts,
                loss_scale=self.loss_scale,
                grad_accum_steps=self.config.gradient_accumulation_steps)
            # loss is None when accumulate mode (already backward inside)
            if loss is not None:
                (loss * self.loss_scale / self.config.gradient_accumulation_steps).backward()
                log["G_loss"] = loss
            return log

        torch.cuda.empty_cache()
        result, log = self.model.critic_loss(
            image_or_video_shape=shape, conditional_dict=cond, unconditional_dict=uncond,
            clean_latent=clean, real_image_or_video=clean,
            exit_flag=exit_flag, vace_context=z, step_now=step_now,
            loss_scale=self.loss_scale,
            grad_accum_steps=self.config.gradient_accumulation_steps)
        # result is None when accumulate mode (already backward inside)
        if result is not None:
            dl, gd, r1, r2 = result
            ((dl+gd+0.5*(r1+r2))*self.loss_scale/self.config.gradient_accumulation_steps).backward()
            log["D_loss"] = gd+dl
        # Zero backbone grads if gan_d_freeze_backbone (FSDP-compatible)
        if getattr(self.config, "gan_d_freeze_backbone", False) and getattr(self.model, "_zero_backbone_grads", None):
            is_gan_d = getattr(self.config, "use_gan", False) and (step_now % getattr(self.config, "gan_every_n", 5) == getattr(self.config, "gan_every_n", 5) - 1)
            if is_gan_d:
                self.model._zero_backbone_grads()
        return log

    def generate_and_sync_list(self, n, device):
        r = dist.get_rank() if dist.is_initialized() else 0
        idx = torch.randint(0,n,(1,),device=device) if r==0 else torch.empty(1,dtype=torch.long,device=device)
        dist.broadcast(idx, src=0); return idx.tolist()

    def train(self):
        start = self.step
        max_steps = getattr(self.config, "max_steps", float("inf"))

        def robust_next(loader, max_retries=10):
            for attempt in range(max_retries):
                try:
                    return next(loader)
                except Exception as e:
                    print(f"[Warning] Data loading failed (attempt {attempt+1}/{max_retries}): {e}")
                    if attempt == max_retries - 1:
                        raise
                    time.sleep(3)

        while self.step < max_steps:
            if self.is_main_process: print(f"\n{'='*60}\nStep {self.step}\n{'='*60}")
            self.in_discriminator_warmup = self.step < self.discriminator_warmup_steps
            ef = self.generate_and_sync_list(4, self.device)
            TG = not self.in_discriminator_warmup and self.step % self.config.dfake_gen_update_ratio == 0

            batches = [robust_next(self.dataloader) for _ in range(self.config.gradient_accumulation_steps)]
            gen_log = {}

            if TG:
                self.model.fake_score.requires_grad_(False); self.model.generator.requires_grad_(True)
                self.generator_optimizer.zero_grad(set_to_none=True)
                gen_extras = []
                for batch in batches:
                    gen_extras.append(self.fwdbwd_one_step(batch, True, ef, self.step))
                gen_log = merge_dict_list(gen_extras)
                gen_log["gen_grad_norm"] = self.model.generator.clip_grad_norm_(self.max_grad_norm_generator)
                self.generator_optimizer.step()
                if self.generator_ema: self.generator_ema.update(self.model.generator)

            if self.in_discriminator_warmup:
                self.model.generator.requires_grad_(False); self.model.fake_score.requires_grad_(False)
                for n, p in self.model.fake_score.named_parameters():
                    if "_cls_pred_branch" in n or "_gan_ca_blocks" in n or "_register_tokens" in n:
                        p.requires_grad_(True)
            else:
                self.model.generator.requires_grad_(False); self.model.fake_score.requires_grad_(True)

            self.critic_optimizer.zero_grad(set_to_none=True)
            crit_extras = []
            for batch in batches:
                crit_extras.append(self.fwdbwd_one_step(batch, False, ef, self.step))
            crit_log = merge_dict_list(crit_extras)
            crit_log["crit_grad_norm"] = self.model.fake_score.clip_grad_norm_(self.max_grad_norm_critic)
            self.critic_optimizer.step()

            self.step += 1
            if (self.step >= getattr(self.config, "ema_start_step", 200)) and \
                    self.generator_ema is None and getattr(self.config, "ema_weight", 0) > 0:
                self.generator_ema = EMA_FSDP(
                    self.model.generator, decay=self.config.ema_weight, is_main=self.is_main_process
                )
            if not self.config.no_save and (self.step - start) > 0 and (
                self.step % self.config.log_iters == 0 or self.step == max_steps
            ):
                torch.cuda.empty_cache(); self.save(); torch.cuda.empty_cache()
            if self.step % getattr(self.config, "gc_interval", 50) == 0:
                gc.collect(); torch.cuda.empty_cache()
            if self.is_main_process:
                now = time.time()
                if not self.disable_wandb:
                    wandb_log = {}
                    if self.previous_time is not None:
                        wandb_log["iter_time"] = now - self.previous_time
                    for log_dict in ([gen_log, crit_log] if TG else [crit_log]):
                        for k, v in log_dict.items():
                            if isinstance(v, torch.Tensor):
                                wandb_log[k] = v.detach().float().mean().item()
                            elif isinstance(v, (int, float)):
                                wandb_log[k] = float(v)
                    if wandb_log:
                        wandb.log(wandb_log, step=self.step)
                self.previous_time = now
