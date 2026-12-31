"""Local-first byte IO and atomic checkpoints, independent of private storage SDKs."""

import os
from pathlib import Path
import subprocess
import tempfile


class ByteClient:
    def __init__(self, *args, profile=None, endpoint_url=None, **kwargs):
        self.profile = profile or os.environ.get("AWS_PROFILE")
        self.endpoint = endpoint_url or os.environ.get("AWS_ENDPOINT_URL")

    def get(self, path, **kwargs):
        path = str(path)
        profile = self.profile
        # inferring a private profile from a filename or account name.
        if ":s3://" in path:
            profile, path = path.split(":", 1)
        if not path.startswith("s3://"):
            return Path(path).read_bytes()
        command = ["aws"]
        if profile:
            command += ["--profile", profile]
        if self.endpoint:
            command += ["--endpoint-url", self.endpoint]
        command += ["s3", "cp", path, "-"]
        result = subprocess.run(command, capture_output=True, check=True, timeout=120)
        return result.stdout


def atomic_checkpoint(state, output_dir, step):
    """Keep temp and destination on the same filesystem; never hide save failures."""
    import torch

    if "://" in str(output_dir):
        raise ValueError("Checkpoint output must be local; sync checkpoints to cloud separately.")
    destination = Path(output_dir) / f"checkpoint_{step:06d}" / "model.pt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".model-", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    print(f"Saved checkpoint: {destination}")
    return destination
