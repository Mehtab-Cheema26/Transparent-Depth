"""Fill missing segmentation cache files at the frozen revisions, then verify offline loading.

No neural inference, dataset download, threshold change or cache-file editing.
"""
import os

import cleargrasp_masks as cm


def ensure_cache(settings, probe, download):
    try:
        probe()
        print("PASS: both frozen model caches are already complete", flush=True)
        return
    except OSError as error:
        print(f"Cache preflight needs files: {type(error).__name__}", flush=True)
    for kind in ("detector", "segmenter"):
        print(f"Caching {settings[kind]} at {settings[kind + '_revision']}", flush=True)
        download(repo_id=settings[kind], revision=settings[kind + "_revision"],
                 allow_patterns=["*.json", "*.txt", "*.safetensors", "*.model"],
                 local_files_only=False, max_workers=2)
    probe()
    print("PASS: both frozen processors and weight files are available offline", flush=True)


def main():
    # Network access is enabled only in this setup process; inference remains cache-only.
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoProcessor, Sam2Processor
    settings = cm.settings()

    def probe():
        AutoProcessor.from_pretrained(settings["detector"], revision=settings["detector_revision"], local_files_only=True)
        Sam2Processor.from_pretrained(settings["segmenter"], revision=settings["segmenter_revision"], local_files_only=True)
        for kind in ("detector", "segmenter"):
            hf_hub_download(repo_id=settings[kind], revision=settings[kind + "_revision"],
                            filename="model.safetensors", local_files_only=True)

    ensure_cache(settings, probe, snapshot_download)


if __name__ == "__main__":
    main()
