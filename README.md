<h1 align="center">VDOT &amp; VDOT++</h1>

<p align="center"><b>Unified Few-Step Video Generation via Optimal Transport Distillation</b></p>

<div align="center">

[![VDOT++ Website](https://img.shields.io/badge/Website-VDOT%2B%2B-blue)](https://yutongwang1012.github.io/VDOTpp)
[![VDOT++ arXiv](https://img.shields.io/badge/arXiv-2610.03221-red)](https://arxiv.org/abs/2610.03221)
[![VDOT++ Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-VDOT%2B%2B-yellow)](https://huggingface.co/yutongwang1012/VDOTpp)
<br/>
[![VDOT Website](https://img.shields.io/badge/Website-VDOT%20(CVPR'26)-green)](https://vdot-page.github.io/)
[![VDOT arXiv](https://img.shields.io/badge/arXiv-2512.06802-red)](https://arxiv.org/abs/2512.06802)
[![VDOT Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-VDOT-yellow)](https://huggingface.co/yutongwang1012/VDOT)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Benchmark-UVCBench-yellow)](https://huggingface.co/datasets/yutongwang1012/UVCBench)

</div>

> #### [VDOT++: Unified Few-Step Video Generation via Unbalanced Optimal Transport Distillation](https://arxiv.org/abs/2610.03221)
> ##### [Yutong Wang](https://yutongwang1012.github.io/), [Xingtong Ge](https://xingtongge.github.io/), [Enhuai Liu](https://scholar.google.com/citations?user=Fph9h7kAAAAJ&hl=en), [Yunke Wang](https://yunke-wang.github.io/), [Tianfan Xue](https://tianfan.info/), [Yu Qiao](https://mmlab.siat.ac.cn/yuqiao/), [Yaohui Wang](https://wyhsirius.github.io/), [Xinyuan Chen](https://scholar.google.com/citations?user=3fWSC8YAAAAJ&hl=en)&dagger;, [Chang Xu](http://changxu.xyz/)&dagger;
>
> #### [VDOT: Efficient Unified Video Creation via Optimal Transport Distillation](https://arxiv.org/abs/2512.06802) *(CVPR 2026)*
> ##### [Yutong Wang](https://yutongwang1012.github.io/), [Haiyu Zhang](https://github.com/aejion), [Tianfan Xue](https://tianfan.info/), [Yu Qiao](https://mmlab.siat.ac.cn/yuqiao/), [Yaohui Wang](https://wyhsirius.github.io/)&dagger;, [Chang Xu](http://changxu.xyz/)&dagger;, [Xinyuan Chen](https://scholar.google.com/citations?user=3fWSC8YAAAAJ&hl=en)&dagger;  (&dagger; corresponding author)

<p align="center">
  <img src="assets/framework.png" width="100%" alt="VDOT and VDOT++ framework" />
</p>

This is the official unified repository for **VDOT** (CVPR 2026) and **VDOT++**, distilling pretrained many-step video diffusion models into **4-step** generators via Optimal Transport Distillation (OTD):

- **VDOT (CVPR 2026)** complements Distribution Matching Distillation (DMD) with frame-wise **balanced squared-$\ell_2$ OTD**, supplying explicit geometric couplings for unified controllable video creation (R2V, V2V, masked video editing, and composite controls) evaluated on **UVCBench**.
- **VDOT++** extends OTD into a unified recipe across **Text-to-Video (T2V)**, **Image-to-Video (I2V)**, and **VACE controllable creation**. When looser conditioning admits diverse valid outputs, **asymmetric unbalanced OT** determines *whom to match* by relaxing unreliable student-token mass while preserving teacher coverage, and an **$\ell_1$ ground cost** determines *how to aggregate* via a mode-preserving coordinate-wise weighted median. Combined with **gradient-fused adversarial refinement**, both **VDOT++** and **VDOT** are unified here under a single `method` configuration switch.

## 📢 News

- [2026/10] We release the [VDOT++ paper](https://arxiv.org/abs/2610.03221), [project page](https://yutongwang1012.github.io/VDOTpp), [distilled weights](https://huggingface.co/yutongwang1012/VDOTpp) (`T2V`, `I2V`, `VACE`), and the unified VDOT / VDOT++ training and inference codebase.
- [2026/03] We release [VDOT-14B weights](https://huggingface.co/yutongwang1012/VDOT) and the [UVCBench](https://huggingface.co/datasets/yutongwang1012/UVCBench) benchmark dataset.
- [2026/02] [VDOT](https://vdot-page.github.io/) is accepted by **CVPR 2026**.
- [2025/12] We release the [VDOT paper](https://arxiv.org/abs/2512.06802), a 4-step unified controllable video creation model.

## 🛠️ Setup

### Requirements

- Linux with NVIDIA GPUs (80 GB VRAM recommended for 14B distillation; e.g., A100 / A800 / H100 / H200)
- Python 3.10, PyTorch 2.6.0, and CUDA 12.4

### Installation

```bash
git clone https://github.com/hhhh1138/VDOT.git
cd VDOT
conda create -n vdotpp python=3.10 -y
conda activate vdotpp
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install ninja
MAX_JOBS=32 pip install flash-attn==2.7.4.post1 --no-build-isolation
pip install -e .
```

### Checkpoints

| Weights | Source | Files / Description |
| --- | --- | --- |
| Wan2.1-T2V-14B | [`Wan-AI/Wan2.1-T2V-14B`](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B) | Base 14B T2V DiT, UMT5 text encoder, tokenizer, and VAE |
| Wan2.1-I2V-14B-480P | [`Wan-AI/Wan2.1-I2V-14B-480P`](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P) | Base 14B I2V DiT and CLIP image encoder |
| Wan2.1-VACE-14B | [`Wan-AI/Wan2.1-VACE-14B`](https://huggingface.co/Wan-AI/Wan2.1-VACE-14B) | Base 14B VACE controllable DiT, UMT5, and VAE |
| VDOT++ Distilled | [`yutongwang1012/VDOTpp`](https://huggingface.co/yutongwang1012/VDOTpp) | `T2V/vdotpp.pt`, `I2V/vdotpp.pt`, and `VACE/vdotpp.pt` (4-step BF16 generators) |
| VDOT-14B (CVPR 2026) | [`yutongwang1012/VDOT`](https://huggingface.co/yutongwang1012/VDOT) | `vdot-weights/vdot_14b.pt` (4-step balanced-$\ell_2$ VACE-14B generator) |

`scripts/download.sh` downloads base models, distilled checkpoints, and UVCBench:

```bash
bash scripts/download.sh                           # everything
bash scripts/download.sh --base --checkpoints      # base Wan2.1 models + VDOT/VDOT++ weights
```

| Option | Downloads |
| --- | --- |
| `--base` | Wan2.1 base checkpoints into `wan_models/` (or `$VDOT_MODELS_ROOT`) |
| `--checkpoints` | VDOT (`checkpoints/vdot/`) and VDOT++ (`checkpoints/vdotpp/`) distilled weights |
| `--benchmark` | UVCBench evaluation suite into `benchmarks/UVCBench/` |

<details>
<summary><b>Expected Base Model Directory Layout</b> (click to expand)</summary>

```text
wan_models/
├── Wan2.1-T2V-14B/          # Required for T2V-14B and shared T5/VAE for T2V & I2V training
├── Wan2.1-I2V-14B-480P/     # Required for I2V-14B (includes CLIP assets)
└── Wan2.1-VACE-14B/         # Required for VACE controllable generation (VDOT & VDOT++)
```

Set `VDOT_MODELS_ROOT=/path/to/wan_models` (or pass `--models-root`) if stored elsewhere.

</details>

## 🚀 Inference

All distilled VDOT and VDOT++ generators run **4-step** UniPC sampling at **832×480 (81 frames)** with classifier-free guidance disabled (`--guide_scale 1.0`, skipping the unconditional forward pass for a 2× per-step speedup).

| Task | Selection | Base Model | Steps | Shift | CFG | Input Format |
| --- | --- | --- | --- | --- | --- | --- |
| T2V (14B) | `--task t2v` | `Wan2.1-T2V-14B` | 4 | 5.0 | 1.0 | UTF-8 text file (`examples/prompts.txt`) |
| I2V (14B) | `--task i2v` | `Wan2.1-I2V-14B-480P` | 4 | 3.0 | 1.0 | JSON array (`examples/i2v.json`) |
| VACE (14B, VDOT / VDOT++) | `--task vace` | `Wan2.1-VACE-14B` | 4 | 16.0 | 1.0 | JSON Lines (`examples/vace.jsonl`) |

### Run Generation

```bash
# 1. Text-to-Video (VDOT++ 14B)
CKPT_PATH=checkpoints/vdotpp/T2V/vdotpp.pt bash scripts/infer_t2v.sh

# 2. Image-to-Video (VDOT++ 14B)
CKPT_PATH=checkpoints/vdotpp/I2V/vdotpp.pt bash scripts/infer_i2v.sh

# 3. VACE Controllable Video Creation (VDOT++ 14B or CVPR'26 VDOT-14B)
CKPT_PATH=checkpoints/vdotpp/VACE/vdotpp.pt bash scripts/infer_vace.sh
CKPT_PATH=checkpoints/vdot/vdot-weights/vdot_14b.pt bash scripts/infer_vace.sh
```

You can also invoke the unified Python CLI directly and pass backend flags after `--`:

```bash
python -m vdotpp infer --task t2v --models-root wan_models -- \
  --checkpoint_path checkpoints/vdotpp/T2V/vdotpp.pt \
  --prompt_path examples/prompts.txt \
  --save_dir outputs/infer_t2v
```

### Sample Format

- **T2V** (`examples/prompts.txt`): one prompt per line.
- **I2V** (`examples/i2v.json`): JSON list of `{"prompt": "...", "image": "relative/image.png"}` resolved against `--image_dir`.
- **VACE** (`examples/vace.jsonl`): JSONL records with `prompt` (or `en_prompt`), optional `subtask`, `src_video`, `src_mask`, and `src_ref_images`, resolved against `--data_dir`. For condition extraction tools (depth, pose, optical flow, masks), see the annotator utilities in [VACE](https://github.com/ali-vilab/VACE).

## 🗂️ Dataset & Benchmark

[`UVCBench`](https://huggingface.co/datasets/yutongwang1012/UVCBench), introduced in VDOT (CVPR 2026) and adopted across VDOT++, evaluates unified controllable video generation across **8 single-condition tasks** (pose, depth, optical flow, greyscale, scribble, reference-to-video, outpainting, temporal extension) and **10 composite tasks** (pairing a first frame or reference image with dense structural controls), with 20 curated samples per task. Download with `bash scripts/download.sh --benchmark`.

<details>
<summary><b>Training Data Structure</b> (click to expand)</summary>

See [`docs/DATA.md`](docs/DATA.md) for complete tensor shapes and field contracts.

1. **T2V / I2V Precomputed Latents (`--data-index`, `--data-root`)**:
   A JSON array indexing pre-encoded Wan VAE latents and UMT5 text embeddings (plus `clip_fea` and `y` for I2V):
   ```json
   [
     {
       "latent": "latents/000001.pt",
       "text_emb": "text_embs/000001.pt",
       "prompt": "A small sailboat crosses a calm lake.",
       "clip_fea": "clip_features/000001.pt",
       "y": "conditions/000001.pt"
     }
   ]
   ```

2. **VACE Multi-Task Conditioning (`--data-index`, `--gt-root`)**:
   A CSV file with columns `task_name,src_video_path,mask_video_path,ref_image_path,internvl_short` paired with ground-truth target videos under `--gt-root`.

</details>

## 🏋️ Training

Training distills a frozen teacher score network into a 4-step generator alongside a trainable fake-score network and an embedded register-token relativistic discriminator (`K = 4` register tokens across layers `[15, 25, 35, 39]`, R1 regularization, and 900 warm-up steps), accumulating distillation and adversarial gradients via memory-efficient sequential backward passes.

### Unified `method` Switch: VDOT++ vs. VDOT

**VDOT** (CVPR 2026) corresponds to the balanced, squared-$\ell_2$ special case of **VDOT++**. Both methods share the exact same codebase and presets, controlled by a single `method` item in any YAML config (or `--method` on the CLI):

| `method` | Marginal Constraint (`ot_tau`) | Ground Cost (`ot_cost_type`) | Formulation |
| --- | --- | --- | --- |
| `"vdotpp"` *(default)* | `[0.1, 10.0]` ($\tau_s = 0.1, \tau_t = 10.0$) | `"l1"` ($\ell_1$ Manhattan) | Asymmetric unbalanced OT + coordinate-wise weighted median |
| `"vdot"` | `null` ($\tau_s, \tau_t \to \infty$) | `"l2"` (squared-$\ell_2$) | Balanced full-mass OT + transport-weighted mean |
| `"custom"` | User-specified `ot_tau` | User-specified `ot_cost_type` | Manual factorial ablations (e.g., balanced $\ell_1$, partial $\ell_2$, symmetric UOT) |

In any config under [`configs/`](configs/):

```yaml
method: "vdotpp"   # Change to "vdot" for balanced squared-L2 OTD (VDOT)
```

### Presets & Commands

| Task | Config | Generator / Teacher / Fake Score |
| --- | --- | --- |
| T2V (14B) | [`configs/t2v.yaml`](configs/t2v.yaml) | `Wan2.1-T2V-14B` / `14B` / `14B` |
| I2V (14B) | [`configs/i2v.yaml`](configs/i2v.yaml) | `Wan2.1-I2V-14B` / `14B` / `14B` |
| VACE (14B) | [`configs/vace.yaml`](configs/vace.yaml) | `Wan2.1-VACE-14B` / `14B` / `14B` |

```bash
# Train VDOT++ on T2V, I2V, or VACE (4 GPUs per node by default)
TASK=t2v DATA_INDEX=/path/to/train.json DATA_ROOT=/path/to/precomputed bash scripts/train.sh
TASK=i2v DATA_INDEX=/path/to/i2v.json   DATA_ROOT=/path/to/precomputed bash scripts/train.sh
TASK=vace DATA_INDEX=/path/to/vace.csv  GT_ROOT=/path/to/gt_videos     bash scripts/train.sh

# Train VDOT (balanced squared-L2 OTD) on any task via METHOD=vdot (or `method: "vdot"` in YAML)
TASK=vace METHOD=vdot DATA_INDEX=/path/to/vace.csv GT_ROOT=/path/to/gt_videos bash scripts/train.sh
```

Generator checkpoints are saved atomically to `<output>/checkpoint_XXXXXX/model.pt`, alongside the fully resolved `resolved_config.yaml`.

## 📋 TODO

- [x] VDOT (CVPR 2026) VACE-14B weights and UVCBench evaluation benchmark
- [x] Unified VDOT / VDOT++ distillation training & 4-step inference code
- [x] Release VDOT++ distilled weights (`T2V-14B`, `I2V-14B`, `VACE-14B`)
- [x] Launch VDOT++ project page

## 📖 Citation

If you find VDOT or VDOT++ useful in your research, please consider citing:

```bibtex
@article{wang2026vdotpp,
  title={VDOT++: Unified Few-Step Video Generation via Unbalanced Optimal Transport Distillation},
  author={Wang, Yutong and Ge, Xingtong and Liu, Enhuai and Wang, Yunke and Xue, Tianfan and Qiao, Yu and Wang, Yaohui and Chen, Xinyuan and Xu, Chang},
  journal={arXiv preprint arXiv:2610.03221},
  year={2026}
}

@inproceedings{wang2026vdot,
  title={VDOT: Efficient Unified Video Creation via Optimal Transport Distillation},
  author={Wang, Yutong and Zhang, Haiyu and Xue, Tianfan and Qiao, Yu and Wang, Yaohui and Xu, Chang and Chen, Xinyuan},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={9273--9283},
  year={2026}
}
```

## ✨ Acknowledgement

Our codebase builds upon [Wan2.1](https://github.com/Wan-Video/Wan2.1), [VACE](https://github.com/ali-vilab/VACE), and [Self-Forcing](https://github.com/guandeh17/Self-Forcing). We thank the authors for their open-source contributions!

## 📜 License

Original code in this repository is released under the [Apache-2.0 License](LICENSE). Please also review [`THIRD_PARTY.md`](THIRD_PARTY.md) before redistribution: inference components adapted from Wan2.1 are under the [Apache-2.0 License](vdotpp/third_party/wan21/LICENSE.txt), and VACE-derived components inherit [CC BY-NC-SA 4.0](vdotpp/backends/vace/LICENSE.md).
