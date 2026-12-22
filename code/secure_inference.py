"""New image inference with the supported runtime, separate from archived experiments."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import secure_models as models

ROOT = Path(__file__).resolve().parents[1]


def output_folder(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("--output-name must be a single name containing letters, digits, underscores or hyphens")
    folder = ROOT / "runs" / name
    if not folder.resolve().is_relative_to((ROOT / "runs").absolute()):
        raise ValueError("Output directory escapes runs/")
    return folder


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["mask", "depth"])
    parser.add_argument("--prepare-models", action="store_true", help="Explicit network download, then exit")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--output-name")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--prompt", choices=["glass", "transparent bottle", "plastic cup"], default="glass")
    args = parser.parse_args(argv)
    versions = models.check_runtime()
    if args.prepare_models:
        models.prepare(args.task)
        print("Pinned safetensors models cached. Inference uses the local cache only.")
        return
    if not args.image or not args.output_name:
        parser.error("Inference requires --image and --output-name")
    folder = output_folder(args.output_name)
    if folder.exists():
        raise FileExistsError(f"Refusing to overwrite an existing run: {folder}")
    import numpy as np
    import torch
    from PIL import Image
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    with Image.open(args.image) as source:
        if source.width * source.height > 20_000_000:
            raise ValueError("Image exceeds the 20 megapixel inference limit")
        image = source.convert("RGB")
    if args.task == "mask":
        dp, detector, sp, segmenter = models.load_masks(args.device)
        with torch.inference_mode():
            inputs = dp(images=image, text=args.prompt + ".", return_tensors="pt").to(args.device)
            prediction = detector(**inputs)
            detection = dp.post_process_grounded_object_detection(
                prediction, inputs.input_ids, threshold=.30, text_threshold=.25,
                target_sizes=[image.size[::-1]],
            )[0]
            boxes = detection["boxes"].cpu().tolist()
            mask = np.zeros((image.height, image.width), dtype=bool)
            for start in range(0, len(boxes), 8):
                inputs = sp(images=image, input_boxes=[boxes[start:start + 8]], return_tensors="pt").to(args.device)
                result = segmenter(**inputs, multimask_output=False)
                masks = sp.post_process_masks(result.pred_masks.cpu(), inputs["original_sizes"].cpu())[0]
                mask |= masks.numpy().reshape(-1, image.height, image.width).any(axis=0)
        folder.mkdir(parents=True, exist_ok=False)
        Image.fromarray(mask.astype(np.uint8) * 255).save(folder / "mask.png")
        settings = dict(prompt=args.prompt, box_threshold=.30, text_threshold=.25, dilation_radius=0, boxes=boxes)
    else:
        processor, model = models.load_depth(args.device)
        inputs = processor(images=image, return_tensors="pt").to(args.device)
        with torch.inference_mode():
            result = model(**inputs)
        depth = processor.post_process_depth_estimation(result, target_sizes=[image.size[::-1]])[0]["predicted_depth"]
        array = depth.float().cpu().numpy().astype(np.float32)
        if array.shape != (image.height, image.width) or not np.isfinite(array).all():
            raise ValueError("Model returned invalid depth")
        folder.mkdir(parents=True, exist_ok=False)
        np.save(folder / "depth_metres.npy", array, allow_pickle=False)
        settings = dict(units="metres")
    kinds = ("detector", "segmenter") if args.task == "mask" else ("depth",)
    identity = dict(kind="supported_runtime_image_inference_v1", task=args.task, versions=versions,
                    models={k: dict(repo_id=models.MODELS[k][0], revision=models.MODELS[k][1]) for k in kinds},
                    image_sha256=hashlib.sha256(args.image.read_bytes()).hexdigest(),
                    device=args.device, settings=settings, historical_reproduction=False)
    (folder / "identity.json").write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {folder}; this is a new run, not a reproduction of the archived results.")


if __name__ == "__main__":
    main()
