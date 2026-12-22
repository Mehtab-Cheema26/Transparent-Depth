"""Immutable DA3 checkpoint loading for the new diagnostic and timing runs."""
import json
from importlib import metadata
from pathlib import Path

from cleargrasp_masks import sha256

MODEL_ID = "depth-anything/DA3MONO-LARGE"
MODEL_REVISION = "f465978e618db8cc79c83b8bbf24964857db1875"
SOURCE_REVISION = "10c00f31ea73211019a3095226d60627922bb9d9"


def checkpoint(online=False):
    from secure_models import check_runtime
    check_runtime()
    from huggingface_hub import snapshot_download
    path = Path(snapshot_download(repo_id=MODEL_ID, revision=MODEL_REVISION,
                                 allow_patterns=["config.json", "model.safetensors"],
                                 local_files_only=not online, max_workers=2))
    required = [path / name for name in ("config.json", "model.safetensors")]
    if not all(p.is_file() for p in required):
        raise FileNotFoundError("Pinned DA3 checkpoint incomplete; run --prepare-model-only first")
    identity = dict(repo_id=MODEL_ID, revision=MODEL_REVISION,
                    config_sha256=sha256(required[0]), weights_sha256=sha256(required[1]))
    return path, identity


def source_identity():
    distribution = metadata.distribution("depth-anything-3")
    direct = json.loads(distribution.read_text("direct_url.json") or "{}")
    if direct.get("vcs_info", {}).get("commit_id") != SOURCE_REVISION:
        raise ValueError("Use the recorded DA3 source commit, installed by setup_depth_checks.sh")
    return dict(version=distribution.version, commit=SOURCE_REVISION)


def load(device="cuda"):
    from secure_models import retired_inference
    retired_inference()
    source = source_identity()
    path, weights = checkpoint(online=False)
    from depth_anything_3.utils.logger import LOG_LEVELS, logger
    logger.level = LOG_LEVELS["ERROR"]
    from depth_anything_3.api import DepthAnything3
    # Same model/API as AnchorD.get_da3, resolved to an immutable local snapshot.
    model = DepthAnything3.from_pretrained(str(path)).to(device=device)
    return model, dict(checkpoint=weights, source=source)
