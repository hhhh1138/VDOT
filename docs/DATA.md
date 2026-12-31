# Data and Checkpoint Contracts

Files under [`examples/`](../examples/) are schema templates demonstrating the expected input formats.

## 1. T2V / I2V Precomputed Training Data

`--data-index` points to a JSON array. Each record specifies `latent`, `text_emb`, and optional `prompt`; I2V records additionally include `clip_fea` and `y`. Relative paths are resolved against `--data-root`.

| Key | Tensor Shape | Description |
| --- | --- | --- |
| `latent` | `[T, 16, H, W]` or `[16, T, H, W]` | Wan VAE video latents (padded/truncated to 21 latent frames; `[1, 21, 16, 60, 104]` at 832×480) |
| `text_emb` | `[L, 4096]` | UMT5 text embeddings (truncated to at most 512 tokens) |
| `clip_fea` | `[257, 1280]` | I2V CLIP visual tokens of the initial frame |
| `y` | `[20, 21, H, W]` | I2V first-frame mask + encoded condition tensor |

## 2. VACE Multi-Task Training Data

`--data-index` points to a CSV file with columns:

```text
task_name,src_video_path,mask_video_path,ref_image_path,internvl_short
```

- `internvl_short` is the text prompt.
- `ref_image_path` supports comma-separated image paths (quote the CSV field when needed); leave unused conditioning columns empty.
- `--gt-root` (`VDOT_GT_ROOT`) supplies target ground-truth videos:
  - For tasks other than `reference`: `<gt-root>/<basename(src_video_path)>`.
  - For `reference`: `<gt-root>/<prefix>.mp4`, where `<prefix>` is the first reference image filename before `.` and `_`.

## 3. Inference Inputs

- **T2V** (`--prompt_path`): UTF-8 text file with one non-empty prompt per line (see [`examples/prompts.txt`](../examples/prompts.txt)).
- **I2V** (`--test_set_json`): JSON array of `{"prompt": "...", "image": "relative/path.png"}` resolved against `--image_dir` (see [`examples/i2v.json`](../examples/i2v.json)).
- **VACE** (`--bench_json`): JSON Lines file where each object specifies `prompt` (or `en_prompt`), optional `subtask`, `src_video`, `src_mask`, and `src_ref_images` (a list), resolved against `--data_dir` (see [`examples/vace.jsonl`](../examples/vace.jsonl)).

## 4. Storage and Checkpoints

Local filesystem paths are used by default. Optional `s3://` input paths are fetched through the AWS CLI using `AWS_PROFILE` and `AWS_ENDPOINT_URL` from the environment. Training checkpoints are written atomically to `<output>/checkpoint_XXXXXX/model.pt` with keys `{"generator": state_dict, "generator_ema": ema_state_dict}` (when EMA is active; pass `--use_ema` during inference to evaluate EMA weights).
