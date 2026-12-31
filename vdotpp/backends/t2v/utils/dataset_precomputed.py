"""
Precomputed dataset for VDOT++ T2V distillation.

Loads pre-encoded VAE latents and text embeddings from local storage or S3,
avoiding expensive VAE encode + text encode during training.

Data format (JSON list):
  {
    "latent": "latents/XXXXXX.pt",       # GT video latent [21, 16, 60, 104] or [16, 21, 60, 104]
    "text_emb": "text_embs/XXXXXX.pt",   # T5-XXL text embedding [seq_len, 4096]
    "prompt": "...",                       # text prompt string
    "y": "ys/XXXXXX.pt",                 # optional: i2v condition latent
    "clip_fea": "clip_feas/XXXXXX.pt"    # optional: CLIP features
  }

Optional S3 access uses the AWS CLI and user-supplied credentials/environment.
"""

import json
import io
import os
import subprocess
import torch
from torch.utils.data import Dataset
from vdotpp.io import ByteClient


class S3Client(ByteClient):
    """Compatibility name; supports local files and user-configured S3."""

    def __init__(self, profile=None, endpoint_url=None):
        super().__init__(profile=profile, endpoint_url=endpoint_url)

    def get(self, s3_path, max_retries=5, retry_interval=3):
        """Download S3 object to bytes with retry on failure."""
        for attempt in range(max_retries):
            try:
                return super().get(s3_path)
            except FileNotFoundError:
                raise
            except Exception as e:
                print(f"[Warning] S3 download error (attempt {attempt+1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                import time as _time
                _time.sleep(retry_interval)
        raise RuntimeError(f"S3 download failed after {max_retries} retries: {s3_path}")


class PrecomputedVideoDataset(Dataset):
    """
    Dataset that loads precomputed VAE latents and text embeddings from S3.

    Benefits:
    - No VAE encoding during training (~2s saved per sample)
    - No T5-XXL text encoding during training (~1s saved per sample)
    - Smaller data (latent ~8MB vs raw video ~50MB)
    """

    def __init__(self, json_path, s3_base, profile=None,
                 endpoint_url=None):
        """
        Args:
            json_path: local path to the JSON index file (downloaded beforehand)
            s3_base: local tensor root or user-controlled S3 prefix
            profile: AWS CLI profile name
            endpoint_url: S3 endpoint URL
        """
        self.s3_base = s3_base.rstrip("/")
        self.s3_client = S3Client(profile=profile, endpoint_url=endpoint_url)

        # Load index
        with open(json_path, "r") as f:
            self.data = json.load(f)

        print(f"PrecomputedVideoDataset: {len(self.data)} samples from {s3_base}")

    def __len__(self):
        return len(self.data)

    def _load_pt_from_s3(self, relative_path):
        """Load a .pt file from S3."""
        s3_path = (relative_path if os.path.isabs(relative_path) or "s3://" in relative_path
                   else f"{self.s3_base}/{relative_path}")
        data_bytes = self.s3_client.get(s3_path)
        return torch.load(io.BytesIO(data_bytes), map_location="cpu", weights_only=False)

    def __getitem__(self, idx):
        item = self.data[idx]

        # Load precomputed tensors
        latent = self._load_pt_from_s3(item["latent"])
        text_emb = self._load_pt_from_s3(item["text_emb"])

        # Ensure latent shape is [T, C, H, W] (some may be [C, T, H, W])
        if isinstance(latent, torch.Tensor) and latent.dim() == 4:
            # Input is [C, T, H, W] where C=16 → permute to [T, C, H, W]
            if latent.shape[0] == 16:
                latent = latent.permute(1, 0, 2, 3)  # → [T, C, H, W]

            # Pad frames to target_frames=21 if shorter (repeat last frame)
            target_frames = 21
            T = latent.shape[0]
            if T < target_frames:
                pad = latent[-1:].repeat(target_frames - T, 1, 1, 1)
                latent = torch.cat([latent, pad], dim=0)
            elif T > target_frames:
                latent = latent[:target_frames]

        # text_emb: keep variable length [L, 4096], model handles padding internally
        # Only truncate if exceeds max_seq_len=512
        if isinstance(text_emb, torch.Tensor) and text_emb.dim() == 2:
            if text_emb.shape[0] > 512:
                text_emb = text_emb[:512]

        result = {
            "latent": latent,             # [21, C, H, W] GT video latent (padded to 21 frames)
            "text_emb": text_emb,         # [L, 4096] variable-length text embedding
            "prompts": item.get("prompt", ""),
            "idx": idx,
        }

        # I2V fields (optional)
        if "clip_fea" in item:
            clip_fea = self._load_pt_from_s3(item["clip_fea"])
            result["clip_fea"] = clip_fea  # [257, 1280]
        if "y" in item:
            y = self._load_pt_from_s3(item["y"])
            result["y"] = y                # [20, 21, 60, 104]

        return result


class PrecomputedVideoDatasetLocal(Dataset):
    """
    Same as PrecomputedVideoDataset but loads from local filesystem.
    Use this if data has been pre-downloaded to shared storage.
    """

    def __init__(self, json_path, local_base):
        self.local_base = local_base.rstrip("/")

        with open(json_path, "r") as f:
            self.data = json.load(f)
        print(f"PrecomputedVideoDatasetLocal: {len(self.data)} samples from {local_base}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        latent = torch.load(os.path.join(self.local_base, item["latent"]),
                            map_location="cpu", weights_only=False)
        text_emb = torch.load(os.path.join(self.local_base, item["text_emb"]),
                              map_location="cpu", weights_only=False)

        if isinstance(latent, torch.Tensor) and latent.dim() == 4:
            if latent.shape[0] == 16:
                latent = latent.permute(1, 0, 2, 3)
            # Pad frames to 21 (repeat last frame)
            T = latent.shape[0]
            if T < 21:
                latent = torch.cat([latent, latent[-1:].repeat(21 - T, 1, 1, 1)], dim=0)
            elif T > 21:
                latent = latent[:21]

        if isinstance(text_emb, torch.Tensor) and text_emb.dim() == 2 and text_emb.shape[0] > 512:
            text_emb = text_emb[:512]

        result = {
            "latent": latent,
            "text_emb": text_emb,
            "prompts": item.get("prompt", ""),
            "idx": idx,
        }
        if "clip_fea" in item:
            result["clip_fea"] = torch.load(
                os.path.join(self.local_base, item["clip_fea"]),
                map_location="cpu", weights_only=False,
            )
        if "y" in item:
            result["y"] = torch.load(
                os.path.join(self.local_base, item["y"]),
                map_location="cpu", weights_only=False,
            )
        return result
