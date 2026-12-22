"""Create a separate, fully recorded 152-frame DA3 diagnostic cache; never overwrite old caches."""
import argparse
import json
import os
from pathlib import Path
import platform
import time

import cleargrasp_masks as cm
import da3_runtime

MANIFEST_SHA256 = "8687675134654ca5c203c0d8efea350b0d9e343acce75e0567fde66fbb162bcd"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", nargs="+", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=cm.ROOT / "cache/da3_standalone_fresh_v1")
    parser.add_argument("--prepare-model-only", action="store_true")
    args = parser.parse_args()
    if args.prepare_model_only:
        os.environ.pop("HF_HUB_OFFLINE", None)
        path, identity = da3_runtime.checkpoint(online=True)
        print(json.dumps(identity, indent=2), flush=True)
        print(f"READY: pinned DA3 checkpoint cached at {path}", flush=True)
        return
    if not args.data_root:
        parser.error("--data-root is required for prediction")
    import cv2
    import numpy as np
    from secure_models import retired_inference
    retired_inference()
    import torch
    import common
    if cm.sha256(cm.ROOT / "manifest.json") != MANIFEST_SHA256:
        raise ValueError("The frozen pilot manifest changed")
    frames = json.loads((cm.ROOT / "manifest.json").read_text())
    original = json.loads((cm.ROOT / "results/anchord_pilot_v1/inputs.json").read_text())
    common.DATA_DIRS[:] = [str(path.resolve()) for path in args.data_root]
    inputs = {}
    for row in frames:
        key = f"{row['scene']}_{row['idx']}_{row['cam']}"
        base = Path(common.scene_dir(row["scene"])) / str(row["idx"])
        names = [f"rgb{row['cam']}.png"] + [f"depth{row['cam']}{suffix}.png" for suffix in ("", "-gt", "-gt-mask")]
        inputs[key] = {name: cm.sha256(base / name) for name in names}
        if any(inputs[key][name] != original[key][name] for name in names[1:]):
            raise ValueError(f"Original input hash differs: {key}")
    diagnostic = cm.module("19_diagnose_masks")
    diagnostic.check_gpu_idle()
    if not torch.cuda.is_available() or torch.__version__ != "2.8.0+cu126":
        raise ValueError("Use the verified torch CUDA environment")
    _, weights = da3_runtime.checkpoint(online=False)
    identity = dict(kind="fresh_transcg_da3_diagnostic_v1", manifest_sha256=MANIFEST_SHA256,
                    n_frames=152, inputs=inputs, checkpoint=weights, da3_source=da3_runtime.source_identity(),
                    inference=dict(model="mono", process_res="image_width", resize="nearest", dtype="float32"),
                    versions=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__, opencv=cv2.__version__),
                    device=torch.cuda.get_device_name(0),
                    protocol_sha256=cm.sha256(cm.ROOT / "controls/final_checks_fresh_v1/PROTOCOL.md"),
                    code_sha256={name: cm.sha256(Path(__file__).with_name(name)) for name in
                                 ("34_cache_transcg_da3.py", "da3_runtime.py", "common.py")})
    out = args.cache_dir.resolve()
    identity_path = out / "identity.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            raise ValueError("Existing fresh-cache identity changed; preserve it and use a new folder")
    elif out.exists() and any(out.iterdir()):
        raise ValueError("Refusing to write an unconfigured or historical cache")
    out.mkdir(parents=True, exist_ok=True)
    cm.write_json(identity_path, identity)
    receipt_path = out / "receipt.json"
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else dict(frames={}, complete=False)
    cache = out / "DA3MONO-LARGE"
    cache.mkdir(exist_ok=True)
    pending = []
    for row in frames:
        key = f"{row['scene']}_{row['idx']}_{row['cam']}"
        destination = cache / f"{key}_s1.0.npy"
        entry = receipt["frames"].get(key)
        if destination.exists():
            if entry is None or cm.sha256(destination) != entry["sha256"]:
                raise ValueError(f"Unrecorded or modified cached prediction: {key}")
        else:
            if entry is not None:
                raise ValueError(f"Recorded cached prediction is missing: {key}")
            pending.append(row)
    print(f"PASS: verified inputs; {152 - len(pending)} existing predictions, {len(pending)} to generate", flush=True)
    if pending:
        model, _ = da3_runtime.load("cuda")
    for number, row in enumerate(pending, 1):
        key = f"{row['scene']}_{row['idx']}_{row['cam']}"
        started = time.perf_counter()
        base = Path(common.scene_dir(row["scene"])) / str(row["idx"])
        rgb = cv2.cvtColor(cv2.imread(str(base / f"rgb{row['cam']}.png")), cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        prior = model.inference([rgb], process_res=width).depth[0]
        prior = cv2.resize(prior, (width, height), interpolation=cv2.INTER_NEAREST).astype(np.float32)
        if not np.isfinite(prior).all():
            raise ValueError(f"Nonfinite fresh prediction: {key}")
        destination = cache / f"{key}_s1.0.npy"
        temporary = cache / f"{key}_s1.0.tmp.npy"
        np.save(temporary, prior)
        temporary.replace(destination)
        checksum = cm.sha256(destination)
        receipt["frames"][key] = dict(sha256=checksum, shape=[height, width],
                                      matches_original=checksum == original[key]["da3_cache"])
        receipt["complete"] = len(receipt["frames"]) == 152
        cm.write_json(receipt_path, receipt)
        print(f"[{number}/{len(pending)}] {key}, {time.perf_counter() - started:.1f}s", flush=True)
    expected_keys = {f"{row['scene']}_{row['idx']}_{row['cam']}" for row in frames}
    if set(receipt["frames"]) != expected_keys or not receipt["complete"]:
        raise ValueError("Fresh cache is incomplete")
    matches = sum(row["matches_original"] for row in receipt["frames"].values())
    print(f"COMPLETE: 152 separately recorded priors; {matches}/152 byte-match the historical cache", flush=True)


if __name__ == "__main__":
    main()
