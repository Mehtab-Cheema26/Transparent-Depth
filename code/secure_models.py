"""Pinned public models, local safetensors only; no repository-supplied Python.

Downloading is an explicit preparation step. Version checks use distribution
metadata before importing the model libraries. These checks are not a sandbox.
"""
from importlib import metadata
import json
from pathlib import Path

from packaging.version import Version

VERSIONS = {
    "torch": "2.14.1", "torchvision": "0.29.1", "transformers": "5.27.1",
    "huggingface-hub": "2.8.0", "safetensors": "0.8.0",
}
MODELS = {
    "detector": ("IDEA-Research/grounding-dino-tiny", "a2bb814dd30d776dcf7e30523b00659f4f141c71"),
    "segmenter": ("facebook/sam2.1-hiera-small", "ee5bba1d82bb8749febdf90f45e84b687142ba03"),
    "depth": ("apple/DepthPro-hf", "de816c8ce7168afcb231f96d501d72b869d0beda"),
}


def check_runtime():
    actual = {}
    for package, expected in VERSIONS.items():
        try:
            value = metadata.version(package)
        except metadata.PackageNotFoundError as error:
            raise RuntimeError(f"Missing {package}; install requirements-models.txt in a fresh environment") from error
        # Official CPU/CUDA local suffixes are allowed; prereleases are not.
        if Version(value).public != expected:
            raise RuntimeError(f"Unsupported {package}={value}; this runtime requires {expected}. See SECURITY.md")
        actual[package] = value
    return actual


def retired_inference():
    raise RuntimeError(
        "This historical inference runner is retired: its frozen dependencies are affected by security advisories. "
        "Use code/secure_inference.py for new mask/Depth Pro inference. "
        "Offline result verification is still supported; see SECURITY.md."
    )


def snapshot(kind, *, online=False):
    check_runtime()
    repo_id, revision = MODELS[kind]
    from huggingface_hub import snapshot_download
    path = Path(snapshot_download(
        repo_id=repo_id, revision=revision, token=False,
        local_files_only=not online, max_workers=2,
        allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors"],
    ))
    if not (path / "config.json").is_file():
        raise FileNotFoundError("Pinned model config is missing; run --prepare-models first")
    for name in ("config.json", "processor_config.json", "preprocessor_config.json", "tokenizer_config.json"):
        config_path = path / name
        if not config_path.is_file():
            continue
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or any(config.get(key) for key in ("auto_map", "custom_pipelines", "_auto_class")):
            raise ValueError("Repository-provided model code is not supported")
    if not list(path.glob("*.safetensors")):
        raise FileNotFoundError("Safetensors weights are required; no pickle/.bin fallback is allowed")
    return path


def prepare(task):
    for kind in (("detector", "segmenter") if task == "mask" else ("depth",)):
        snapshot(kind, online=True)


def load_pair(kind, processor_class, model_class, device):
    path = snapshot(kind)
    options = dict(local_files_only=True, trust_remote_code=False, token=False)
    processor = processor_class.from_pretrained(str(path), **options)
    model = model_class.from_pretrained(
        str(path), use_safetensors=True, weights_only=True, **options,
    ).to(device).eval()
    return processor, model


def load_masks(device):
    check_runtime()
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, Sam2Processor, Sam2Model
    dp, detector = load_pair("detector", AutoProcessor, AutoModelForZeroShotObjectDetection, device)
    sp, segmenter = load_pair("segmenter", Sam2Processor, Sam2Model, device)
    return dp, detector, sp, segmenter


def load_depth(device):
    check_runtime()
    from transformers import AutoImageProcessor, DepthProForDepthEstimation
    return load_pair("depth", AutoImageProcessor, DepthProForDepthEstimation, device)
