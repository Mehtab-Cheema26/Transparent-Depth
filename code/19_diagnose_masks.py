"""Trace frozen DINO/SAM inference on selected pilot cases, preserving all saved masks."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import zlib

from expansion_protocol import PROTOCOL_PATH, json_digest, read_rows
from mask_trace import MaskTrace, write_json

ROOT = Path(__file__).resolve().parent.parent


def module(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def choose_cases(root, all_empty):
    folder = root / "controls/pilot_masks"
    smoke = read_rows(folder / "smoke_frames.json")
    rows = read_rows(folder / "empty_frames.json") + [row for row in smoke if row["case"] == "nonempty"] if all_empty else smoke
    key = lambda row: (row["scene"], row["idx"], row["cam"])
    pilot = {key(row) for row in read_rows(root / "manifest.json")}
    if len({key(row) for row in rows}) != len(rows) or not all(key(row) in pilot for row in rows):
        raise ValueError("Diagnostics must use unique original pilot frames")
    return rows


def check_source(path, entry):
    if not path.is_file():
        raise FileNotFoundError(f"Missing diagnostic input: {path}")
    data = path.read_bytes()
    if len(data) != entry["size"] or f"{zlib.crc32(data) & 0xffffffff:08x}" != entry["zip_crc32"]:
        raise ValueError(f"Input differs from the frozen dataset receipt: {path}")
    return hashlib.sha256(data).hexdigest()


def inputs_for(root, data_root, rows, protocol):
    receipt = json.loads((root / "results/expanded_52/dataset_acquisition.json").read_text())
    if receipt["protocol_sha256"] != json_digest(protocol):
        raise ValueError("Dataset receipt uses a different protocol")
    inventory = {row["path"]: row for row in receipt["files"]}
    groups = {}
    for path, row in inventory.items():
        name = path.removeprefix("data_expansion_52/")
        match = re.search(r"/scene(\d+)/", name)
        group = str((int(match[1]) - 1) // 10 + 1) if match else "info"
        groups.setdefault(group, []).append((name, row["size"], int(row["zip_crc32"], 16)))
    if len(inventory) != len(receipt["files"]) or set(groups) != set(protocol["archives"]):
        raise ValueError("Dataset receipt coverage differs")
    for group, entries in groups.items():
        if json_digest(sorted(entries)) != protocol["archives"][group]["selected_signature"]:
            raise ValueError(f"Dataset receipt entry signature differs for archive {group}")
    result = []
    for row in rows:
        scene, idx, cam = (row[name] for name in ("scene", "idx", "cam"))
        relative = Path(f"scene{scene}/{idx}")
        rgb, gt = data_root / relative / f"rgb{cam}.png", data_root / relative / f"depth{cam}-gt-mask.png"
        hashes = {}
        for label, path in (("rgb", rgb), ("reference", gt)):
            key = f"{protocol['data_directory']}/{relative.as_posix()}/{path.name}"
            hashes[label + "_sha256"] = check_source(path, inventory[key])
        result.append(dict(frame=row, rgb=rgb, reference=gt,
                           saved=root / f"masks/gdino_sam2_glass_dilate3/{scene}_{idx}_{cam}.png", **hashes))
    return result


def output_folder(root, name):
    name = name or datetime.now(timezone.utc).strftime("pilot_%Y%m%dT%H%M%SZ_") + str(os.getpid())
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,80}", name):
        raise ValueError("Run name must be a safe single directory name")
    folder = root / "diagnostics/mask_pipeline" / name
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def check_gpu_idle():
    result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                            check=True, capture_output=True, text=True)
    others = [line for line in result.stdout.splitlines() if line.strip() and line.split(",")[0].strip() != str(os.getpid())]
    if others:
        raise RuntimeError("GPU compute processes are already active; coordinate before retrying:\n" + "\n".join(others))


def load_models(settings):
    from secure_models import retired_inference
    retired_inference()
    check_gpu_idle()
    import torch
    import transformers
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, Sam2Processor, Sam2Model

    expected_torch = json.loads((ROOT / "masks/gdino_sam2_glass_dilate3/versions.json").read_text())["torch"]
    if transformers.__version__ != settings["transformers"] or torch.__version__ != expected_torch:
        raise ValueError(f"Use the original segmentation environment: torch={expected_torch}, transformers={settings['transformers']}")
    if not torch.cuda.is_available():
        raise ValueError("PyTorch cannot use CUDA in this environment")
    detector_options = dict(revision=settings["detector_revision"], local_files_only=True)
    sam_options = dict(revision=settings["segmenter_revision"], local_files_only=True)
    detector_processor = AutoProcessor.from_pretrained(settings["detector"], **detector_options)
    detector = AutoModelForZeroShotObjectDetection.from_pretrained(settings["detector"], **detector_options).to("cuda").eval()
    sam_processor = Sam2Processor.from_pretrained(settings["segmenter"], **sam_options)
    sam = Sam2Model.from_pretrained(settings["segmenter"], **sam_options).to("cuda").eval()
    versions = dict(torch=torch.__version__, transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0),
                    reported_detector_revision=getattr(detector.config, "_commit_hash", None),
                    reported_segmenter_revision=getattr(sam.config, "_commit_hash", None))
    for key in ("detector", "segmenter"):
        reported = versions["reported_" + key + "_revision"]
        if reported is not None and reported != settings[key + "_revision"]:
            raise ValueError(f"Unexpected resolved {key} revision")
    return (detector_processor, detector, sam_processor, sam), versions


def main():
    import cv2
    import numpy as np
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, help="Directory containing sceneN folders; defaults to the existing expanded subset")
    parser.add_argument("--all-empty", action="store_true", help="Trace all 14 pilot empties plus two nonempty controls")
    parser.add_argument("--check-data", action="store_true", help="CPU-only preservation/input check; no model loading")
    parser.add_argument("--run-name", help="Unique name under diagnostics/mask_pipeline/")
    args = parser.parse_args()
    preservation = module("18_verify_masks")
    preservation.verify(ROOT)
    protocol = json.loads((ROOT / PROTOCOL_PATH).read_text())
    settings = protocol["settings"]
    rows = choose_cases(ROOT, args.all_empty)
    data_root = (args.data_root or ROOT / protocol["data_directory"]).resolve()
    sources = inputs_for(ROOT, data_root, rows, protocol)
    print(f"Verified RGB/reference inputs for {len(rows)} selected pilot cases", flush=True)
    if args.check_data:
        return
    folder = output_folder(ROOT, args.run_name)
    run = dict(status="RUNNING", settings=settings, frames=rows, protocol_sha256=json_digest(protocol),
               selection="All 14 pilot empties and two nonempty controls" if args.all_empty else "Four existing pilot smoke cases",
               interpretation="A diagnostic rerun at frozen settings; historical intermediates were not saved",
               completed=[])
    write_json(folder / "run.json", run)
    print(f"Diagnostic output: {folder}", flush=True)
    try:
        models, versions = load_models(settings)
        write_json(folder / "versions.json", versions)
        predictor = module("11_predict_masks")
        frozen_args = argparse.Namespace(prompt=settings["prompt"], box_threshold=settings["box_threshold"],
                                        text_threshold=settings["text_threshold"], device="cuda")
        for source in sources:
            row = source["frame"]
            identifier = f"{row['scene']}_{row['idx']}_{row['cam']}"
            with Image.open(source["rgb"]) as opened:
                image = opened.convert("RGB")
            reference = cv2.imread(str(source["reference"]), cv2.IMREAD_UNCHANGED)
            saved = cv2.imread(str(source["saved"]), cv2.IMREAD_UNCHANGED)
            if image.size != (1280, 720) or reference is None or saved is None or reference.shape != (720, 1280) or saved.shape != reference.shape:
                raise ValueError(f"Unexpected RGB/reference/saved-mask dimensions for {identifier}")
            trace = MaskTrace(folder / identifier, image)
            raw = predictor.predict(image, frozen_args, *models, trace=trace)
            record = dict(scene=row["scene"], idx=row["idx"], cam=row["cam"],
                          camera={1: "D435", 2: "L515"}[row["cam"]],
                          rgb_sha256=source["rgb_sha256"], reference_sha256=source["reference_sha256"],
                          **trace.finish(raw, reference > 0, saved > 0, settings["dilation_radius"]))
            write_json(trace.folder / "case.json", record)
            run["completed"].append(record)
            write_json(folder / "run.json", run)
            print(f"{identifier}: {record['stage_outcome']}; boxes={record['detector_boxes']}, "
                  f"foreground={record['final_foreground_pixels']}, changed pixels={record['changed_pixels']}", flush=True)
        preservation.verify(ROOT)
        with (folder / "summary.csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(run["completed"][0]))
            writer.writeheader()
            writer.writerows(run["completed"])
        lines = ["# Fixed setting mask diagnostics", "", "These are selected pilot cases, not an estimate of overall failure frequency.", "",
                 "A trace explains the current rerun. Historical intermediate outputs are unavailable, even when the final mask is reproduced.", "",
                 "| Frame | Retained boxes | Empty SAM boxes | Final pixels | Changed from saved mask | Rerun outcome |",
                 "|---|---:|---:|---:|---:|---|"]
        for row in run["completed"]:
            lines.append(f"| {row['scene']}_{row['idx']}_{row['cam']} | {row['detector_boxes']} | {row['empty_sam_boxes']} | "
                         f"{row['final_foreground_pixels']} | {row['changed_pixels']} | {row['stage_outcome']} |")
        (folder / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        run["status"] = "COMPLETE"
        write_json(folder / "run.json", run)
        print(f"COMPLETE: {folder / 'SUMMARY.md'}", flush=True)
    except BaseException as error:
        run["status"] = "FAILED"
        run["error"] = repr(error)
        write_json(folder / "run.json", run)
        raise


if __name__ == "__main__":
    main()
