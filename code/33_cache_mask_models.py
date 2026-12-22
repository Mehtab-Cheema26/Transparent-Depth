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
    from secure_models import prepare
    prepare("mask")


if __name__ == "__main__":
    main()
