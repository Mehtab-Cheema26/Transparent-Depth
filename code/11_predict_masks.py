"""Person A's Grounding DINO + SAM 2 masks and per-camera quality scores.

Historical inference is retired; use secure_inference.py and see SECURITY.md.
Data checking and scoring existing masks remain available.
Run from code/ once for each prompt (glass, transparent bottle, plastic cup):
  python 11_predict_masks.py --prompt glass --limit 2
  python 11_predict_masks.py --prompt glass
Use the same --dilate radius for every prompt and downstream depth method.
The default radius is zero until the shared dilation amount is agreed.
"""

import argparse
import json
import os
from pathlib import Path
import re
import time


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", choices=["glass", "transparent bottle", "plastic cup"], default="glass")
    parser.add_argument("--dilate", type=int, default=0, help="Dilation radius in pixels")
    parser.add_argument("--box-threshold", type=float, default=0.3)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--detector", default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--segmenter", default="facebook/sam2.1-hiera-small")
    parser.add_argument("--limit", type=int, default=0, help="First N manifest frames, zero means all")
    parser.add_argument("--check-data", action="store_true", help="Check required files without loading packages or models")
    parser.add_argument("--score-only", action="store_true", help="Score masks already generated with these settings")
    parser.add_argument("--manifest", type=Path, help="Separate frame list; requires --output-name")
    parser.add_argument("--output-name", help="Separate masks/results directory name")
    parser.add_argument("--data-root", type=Path, help="Directory containing sceneN subdirectories")
    parser.add_argument("--protocol", type=Path, help="Frozen expansion protocol")
    args = parser.parse_args(argv)
    if args.dilate < 0 or args.limit < 0:
        parser.error("--dilate and --limit must be nonnegative")
    if not (0 <= args.box_threshold <= 1 and 0 <= args.text_threshold <= 1):
        parser.error("Thresholds must be between zero and one")
    if args.manifest and not args.output_name:
        parser.error("A separate manifest requires --output-name to protect the pilot outputs")
    if args.output_name and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.output_name):
        parser.error("--output-name must be a single safe directory name")
    if args.output_name and args.output_name.startswith("gdino_sam2_"):
        parser.error("The gdino_sam2_ prefix is reserved for preserved pilot outputs")
    if args.protocol and not (args.manifest and args.output_name and args.data_root):
        parser.error("--protocol requires --manifest, --output-name and --data-root")
    return args


def frame_files(root, row, data_root=None):
    """Locate the same scene directories supported by common.py."""
    scene = f"scene{row['scene']}"
    if data_root is not None:
        directory = data_root / scene / str(row["idx"])
        return directory / f"rgb{row['cam']}.png", directory / f"depth{row['cam']}-gt-mask.png"
    bases = [root / name / "transcg" / scene for name in
             ("transcg-data-5", "transcg-data-10", "transcg-data")]
    directory = next((base for base in bases if base.is_dir()), bases[0]) / str(row["idx"])
    return directory / f"rgb{row['cam']}.png", directory / f"depth{row['cam']}-gt-mask.png"


def run_identity(root, args):
    """Validate expansion identity before reading data or creating outputs."""
    from expansion_protocol import json_digest, load_protocol, read_rows

    resolve = lambda path: (root / path).resolve()
    manifest_path = resolve(args.manifest or Path("manifest.json"))
    manifest = read_rows(manifest_path)
    data_root = resolve(args.data_root) if args.data_root else None
    name = args.output_name or "gdino_sam2_" + args.prompt.replace(" ", "_") + (f"_dilate{args.dilate}" if args.dilate else "")
    config = dict(prompt=args.prompt, dilation_radius=args.dilate,
                  box_threshold=args.box_threshold, text_threshold=args.text_threshold,
                  detector=args.detector, segmenter=args.segmenter, transformers="4.57.1")
    protocol = None
    if args.protocol:
        protocol, frozen_rows = load_protocol(root, resolve(args.protocol))
        if (manifest_path != resolve(Path(protocol["manifest_path"])) or manifest != frozen_rows
                or name != protocol["output_name"] or data_root != resolve(Path(protocol["data_directory"]))):
            raise ValueError("Run paths differ from the frozen expansion protocol")
        if any(config[key] != protocol["settings"][key] for key in config):
            raise ValueError("Run settings differ from the frozen expansion protocol")
        config.update(detector_revision=protocol["settings"]["detector_revision"],
                      segmenter_revision=protocol["settings"]["segmenter_revision"],
                      manifest_sha256=json_digest(manifest), protocol_sha256=json_digest(protocol))
    elif args.manifest or args.data_root:
        config.update(manifest_sha256=json_digest(manifest),
                      data_directory=data_root.relative_to(root).as_posix() if data_root and data_root.is_relative_to(root) else str(data_root))
    if name == "expanded_52_glass_dilate3" and protocol is None:
        raise ValueError("The frozen expansion output requires --protocol")
    return manifest, data_root, name, config, protocol


def predict(image, args, detector_processor, detector, sam_processor, sam, trace=None):
    import numpy as np
    import torch

    inputs = detector_processor(images=image, text=args.prompt + ".", return_tensors="pt").to(args.device)
    with torch.inference_mode():
        outputs = detector(**inputs)
        detections = detector_processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=args.box_threshold,
            text_threshold=args.text_threshold, target_sizes=[image.size[::-1]],
        )[0]
        boxes = detections["boxes"].cpu().tolist()
        if trace is not None:
            trace("detector", dict(boxes=boxes, detections=detections, outputs=outputs))
        mask = np.zeros((image.height, image.width), dtype=bool)
        # Chunk boxes to bound decoder and full-resolution postprocessing memory.
        for start in range(0, len(boxes), 8):
            sam_inputs = sam_processor(images=image, input_boxes=[boxes[start:start + 8]],
                                       return_tensors="pt").to(args.device)
            segmented = sam(**sam_inputs, multimask_output=False)
            masks = sam_processor.post_process_masks(
                segmented.pred_masks.cpu(), sam_inputs["original_sizes"].cpu(),
            )[0]
            mask |= masks.numpy().reshape(-1, image.height, image.width).any(axis=0)
            if trace is not None:
                trace("sam", dict(box_offset=start, boxes=boxes[start:start + 8],
                                  masks=masks, outputs=segmented))
    # No detections deliberately yields an all-black mask.
    return mask


def main():
    args = parse_args()
    if not args.check_data and not args.score_only:
        from secure_models import retired_inference
        retired_inference()
    root = Path(__file__).resolve().parent.parent
    manifest, data_root, name, config, protocol = run_identity(root, args)
    rows = manifest[:args.limit] if args.limit else manifest
    if not rows:
        raise SystemExit("The manifest is empty")
    files = [frame_files(root, row, data_root) for row in rows]
    missing = [str(path) for pair in files for path in pair if not path.is_file()]
    if missing:
        raise SystemExit(f"Missing {len(missing)} RGB/ground-truth mask files. First files:\n" + "\n".join(missing[:6]))
    print(f"Found RGB and ground-truth mask files for {len(rows)} frames", flush=True)
    if args.check_data:
        return

    import cv2
    import numpy as np
    import pandas as pd
    from PIL import Image
    from common import CAMS
    from maskio import load_mask, mask_path, mask_scores

    folder = root / "masks" / name
    config_path = folder / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise SystemExit(f"Different settings already exist in {folder}. Use the original settings or move that folder first.")
    elif folder.exists() and any(folder.iterdir()):
        raise SystemExit(f"Cannot resume masks without configuration metadata in {folder}")
    if args.score_only and not config_path.exists():
        raise SystemExit(f"No configured mask run in {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    pending = [row for row in rows if not Path(mask_path(str(folder), row)).exists()]
    if args.score_only and pending:
        raise SystemExit(f"{len(pending)} masks are missing in {folder}")

    if pending:
        from secure_models import retired_inference
        retired_inference()
        import torch
        import transformers
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, Sam2Processor, Sam2Model
        if transformers.__version__ != "4.57.1":
            raise SystemExit("Install transformers==4.57.1 for this script's model APIs")
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            raise SystemExit("PyTorch cannot use CUDA. Check its installation before starting this run.")
        detector_options = {"revision": config["detector_revision"]} if protocol else {}
        segmenter_options = {"revision": config["segmenter_revision"]} if protocol else {}
        detector_processor = AutoProcessor.from_pretrained(args.detector, **detector_options)
        detector = AutoModelForZeroShotObjectDetection.from_pretrained(args.detector, **detector_options).to(args.device).eval()
        sam_processor = Sam2Processor.from_pretrained(args.segmenter, **segmenter_options)
        sam = Sam2Model.from_pretrained(args.segmenter, **segmenter_options).to(args.device).eval()
        versions = dict(torch=torch.__version__, transformers=transformers.__version__,
                        detector_revision=getattr(detector.config, "_commit_hash", None),
                        segmenter_revision=getattr(sam.config, "_commit_hash", None))
        (folder / "versions.json").write_text(json.dumps(versions, indent=2) + "\n")

    records = []
    for number, (row, (rgb_path, gt_path)) in enumerate(zip(rows, files), 1):
        started = time.monotonic()
        with Image.open(rgb_path) as source:
            image = source.convert("RGB")
        gt = cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED)
        if gt is None or gt.ndim != 2 or gt.shape != (image.height, image.width):
            raise ValueError(f"Invalid ground-truth mask dimensions at {gt_path}")
        if image.size != (1280, 720):
            raise ValueError(f"Expected full-resolution 1280x720 RGB, got {image.size} at {rgb_path}")
        destination = Path(mask_path(str(folder), row))
        if destination.exists():
            mask = load_mask(str(folder), row, gt.shape)
            status = "resumed"
        else:
            mask = predict(image, args, detector_processor, detector, sam_processor, sam)
            if args.dilate:
                radius = args.dilate
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
                mask = cv2.dilate(mask.astype(np.uint8), kernel) > 0
            temporary = destination.with_suffix(".tmp.png")
            if not cv2.imwrite(str(temporary), mask.astype(np.uint8) * 255):
                raise OSError(f"Could not write {temporary}")
            os.replace(temporary, destination)
            status = "generated"
        scores = mask_scores(mask, gt > 0)
        records.append(dict(**row, camera=CAMS[row["cam"]], **scores,
                            predicted_pixels=int(mask.sum()), gt_pixels=int((gt > 0).sum())))
        print(f"[{number}/{len(rows)}] {destination.name} {status}, IoU {scores['iou']:.3f}, "
              f"{time.monotonic() - started:.1f}s", flush=True)

    results = root / "results" / "predicted_masks" / name
    if args.limit:
        results = results / f"first_{len(rows)}"
    results.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(records)
    table.to_csv(results / "per_frame.csv", index=False)
    grouped = table.groupby("camera")[["iou", "precision", "recall"]].mean()
    grouped.loc["overall"] = table[["iou", "precision", "recall"]].mean()
    grouped.to_csv(results / "summary.csv")
    print("Mean scores across frames\n" + grouped.round(4).to_string(), flush=True)
    (results / "config.json").write_text(json.dumps(dict(**config, frames=len(rows)), indent=2) + "\n")
    # Save the six lowest-IoU frames for manual failure analysis. Red is predicted,
    # green is ground truth, and yellow is their overlap.
    for row in table.nsmallest(6, "iou").to_dict("records"):
        rgb_path, gt_path = frame_files(root, row, data_root)
        rgb = cv2.imread(str(rgb_path))
        gt = cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED) > 0
        mask = load_mask(str(folder), row, gt.shape)
        overlay = np.zeros_like(rgb)
        overlay[:, :, 2] = mask.astype(np.uint8) * 255
        overlay[:, :, 1] = gt.astype(np.uint8) * 255
        marked = rgb.copy()
        marked[mask | gt] = cv2.addWeighted(rgb, 0.6, overlay, 0.4, 0)[mask | gt]
        path = results / f"failure_{row['scene']}_{row['idx']}_{row['cam']}.jpg"
        if not cv2.imwrite(str(path), marked):
            raise OSError(f"Could not write {path}")
    if protocol:
        from expansion_protocol import verify_pilot
        verify_pilot(root, protocol["protected_pilot_files"])
    print(f"Masks saved to {folder}\nScores and failure overlays saved to {results}", flush=True)


if __name__ == "__main__":
    main()
