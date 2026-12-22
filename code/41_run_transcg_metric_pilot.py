"""Corrected-unit L515 pilot: 76 fixed frames x five seeds x four conditions.

Requires the passing corrected smoke evidence. Saves full lossless arrays and resumes
only with identical sources, inputs, software, GPU and solver. No historical overwrites.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

os.environ["JAX_ENABLE_X64"] = "true"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
FLAGS = "--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0"
os.environ.setdefault("XLA_FLAGS", FLAGS)

import numpy as np
import cv2
import anchord_control as ac
from common import metrics
from maskio import mask_scores
from transcg_metric import DEPTH_UNITS_PER_METRE, load_frame
from metric_run_support import keep_npz
from metric_pilot_support import (CONDITIONS, SEEDS, depth_payload, output_path, pilot_frames,
                                  validate_pilot_inputs, validate_smoke, validate_unit_set, verify_row)

ROOT = Path(__file__).resolve().parent.parent


def load_helpers():
    spec = importlib.util.spec_from_file_location("historical_identity_helpers", ROOT / "code/19_anchord_controlled.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--data-root", type=Path, nargs="+", required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--smoke-run", type=Path, required=True)
    parser.add_argument("--stop-after", type=int, default=0)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    seeds = list(SEEDS)
    if args.stop_after < 0:
        parser.error("--stop-after must be nonnegative")
    frames = pilot_frames(ROOT)
    smoke = validate_smoke(ROOT, args.smoke_run)
    inventory, locations = validate_pilot_inputs(ROOT, args.data_root, args.cache_dir, frames)
    out = output_path(ROOT, args.out)
    if args.check_inputs:
        print("PASS: 72-call smoke rechecked; 76 L515 frames, both frozen masks and corrected inputs verified")
        return
    if os.environ["XLA_FLAGS"] != FLAGS:
        raise ValueError("Use the recorded deterministic XLA flags")

    # This account overlays PyTorch's CUDA dependencies from the original venv.
    # Load them before JAX, as in the successful recorded setup/timing checks.
    from secure_models import retired_inference
    retired_inference()
    import torch
    if torch.__version__ != "2.8.0+cu126" or not torch.cuda.is_available():
        raise RuntimeError("Requires the recorded PyTorch 2.8.0+cu126 CUDA environment")
    torch.ones(1, device="cuda")
    import jax
    import anchord
    import anchord.anchord as backend
    from anchord import AnchorD
    if jax.__version__ != "0.7.1" or jax.devices()[0].platform != "gpu":
        raise RuntimeError("Requires JAX 0.7.1 on the GPU; CPU fallback is not allowed")
    helper = load_helpers()
    source = helper.anchord_identity(anchord)
    historical = json.loads((ROOT / "results/anchord_pilot_v1/identity.json").read_text())
    if source["source_sha256"] != historical["anchord"]["source_sha256"]:
        raise ValueError("AnchorD source differs from the frozen source")
    solver = AnchorD(width=1280, height=720, mde_device="cuda")
    solver_id = helper.solver_identity(solver)
    if solver_id != historical["solver"]:
        raise ValueError("Solver parameters differ from the historical pilot")
    calibration = {}
    release = json.loads((ROOT / "calibration/transcg/release_inspection.json").read_text())
    for entry in release:
        if entry["member"].endswith(".npy"):
            path = ROOT / "calibration/transcg" / Path(entry["member"]).name
            if ac.digest_file(path) != entry["sha256"]:
                raise ValueError("Released intrinsic file changed")
            calibration[int(path.name[0])] = (path, np.load(path, allow_pickle=False))
    code_names = (Path(__file__).name, "42_analyze_transcg_metric_pilot.py", "21_analyze_anchord_pilot.py",
                  "stats.py", "align.py", "prior_checks.py", "metric_pilot_support.py", "metric_run_support.py",
                  "transcg_metric.py", "anchord_control.py", "common.py", "maskio.py", "19_anchord_controlled.py")
    identity = dict(kind="unit_corrected_transcg_l515_pilot_v1", loader="transcg_metric.load_frame",
                    depth_units_per_metre=DEPTH_UNITS_PER_METRE, output_units="metres",
                    protocol_sha256=ac.digest_file(ROOT / "controls/transcg_metric_pilot_v1/PROTOCOL.md"),
                    frames_sha256=ac.digest_json(sorted(frames, key=lambda f: (f["scene"], f["idx"], f["cam"]))),
                    n_frames=76, seeds=sorted(seeds), conditions=sorted(CONDITIONS), scale=1.0, uncontrolled=False,
                    inputs_sha256=ac.digest_json(inventory), save_depth=True,
                    calibration_sha256={cam:ac.digest_file(path) for cam,(path,_) in calibration.items()},
                    code_sha256={name:ac.digest_file(ROOT / "code" / name) for name in code_names},
                    anchord=source, solver=solver_id,
                    versions=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                                  **{name:helper.package_version(name) for name in ("jax","jaxlib","jaxls","jaxlie","jax_dataclasses")}),
                    device=dict(platform="gpu", kind=jax.devices()[0].device_kind, xla_flags=os.environ["XLA_FLAGS"],
                                driver=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version",
                                                                "--format=csv,noheader"],text=True).strip()),
                    cuda_import_order="initialize torch CUDA before importing JAX",
                    key_rule=historical["key_rule"], smoke_gate=smoke,
                    storage="lossless byte-shuffled NumPy float arrays; no quantization")
    identity = json.loads(json.dumps(identity))
    for field in ("versions", "device", "solver", "anchord", "key_rule", "depth_units_per_metre", "calibration_sha256"):
        if identity[field] != smoke["identity"][field]:
            raise ValueError(f"Runtime differs from passing smoke: {field}")
    smoke_reference = json.loads((args.smoke_run / "reference/rows.jsonl").read_text().splitlines()[0])
    if smoke_reference["key"] != ac.key_words(ac.frame_key(smoke_reference["seed"], smoke_reference["scene"],
                                                       smoke_reference["idx"], smoke_reference["cam"])):
        raise ValueError("Recorded smoke key does not follow the declared key rule")
    ledger = out / "rows.jsonl"
    rows = ac.read_ledger(ledger)
    if out.exists() and not (out / "identity.json").exists() and any(out.iterdir()):
        raise ValueError("Unidentified existing output; choose a new name")
    out.mkdir(parents=True, exist_ok=True)
    ac.check_identity(out / "identity.json", identity, bool(rows))
    (out / "inputs.json").write_text(json.dumps(inventory, indent=2)+"\n")
    units = ac.plan_units(frames, seeds, CONDITIONS)
    expected = {(f["scene"],f["idx"],f["cam"],seed,condition) for f,seed,condition in units}
    done = {ac.unit_id(row) for row in rows}
    if not done <= expected:
        raise ValueError("Existing ledger contains units outside the declared selection")
    validate_unit_set(rows, frames, complete=False)
    for row in rows:
        verify_row(out, row)
    todo = [(f,s,c) for f,s,c in units if (f["scene"],f["idx"],f["cam"],s,c) not in done]
    ac.append_row(out / "runlog.jsonl", dict(event="start", argv=sys.argv[1:], already_done=len(done), to_do=len(todo),
                                            utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())))
    print(f"{len(done)} done; {len(todo)} remaining -> {out}", flush=True)
    original_sample = backend.compute_s_b_sampled
    drawn = {}

    def record_sample(*values, **kwargs):
        s,b = original_sample(*values, **kwargs)
        drawn.update(s=s,b=b)
        return s,b

    backend.compute_s_b_sampled = record_sample
    try:
        loaded, new = {}, 0
        for frame, seed, condition in todo:
            if args.stop_after and new >= args.stop_after:
                break
            key = f"{frame['scene']}_{frame['idx']}_{frame['cam']}"
            if loaded.get("key") != key:
                fr = load_frame(args.data_root, **frame)
                mask = cv2.imread(str(locations[key]["predicted_mask"]), cv2.IMREAD_UNCHANGED) > 0
                exact_mask = cv2.imread(str(locations[key]["unexpanded_mask"]), cv2.IMREAD_UNCHANGED) > 0
                mde = np.load(locations[key]["cache"], allow_pickle=False)
                bundle = f"frames/{key}.npz"
                checksum = keep_npz(out / bundle, rgb=fr["rgb"], sensor_m=fr["sen"], reference_m=fr["gt"],
                                    reference_mask=fr["mask"], predicted_mask=mask, unexpanded_mask=exact_mask, relative_prior=mde,
                                    intrinsics=calibration[frame["cam"]][1])
                loaded = dict(key=key, frame=fr, mask=mask, exact_mask=exact_mask, mde=mde, bundle=bundle, bundle_sha256=checksum)
            fr = loaded["frame"]
            method,name = ac.parse_condition(condition)
            mask = (None if name is None else fr["mask"] if name == "oracle" else
                    loaded["mask"] if name == "gdino_sam2_glass_dilate3" else loaded["exact_mask"])
            sensor = ac.sensor_input(fr["sen"], mask)
            rng = ac.frame_key(seed, **frame)
            drawn.clear()
            started = time.perf_counter()
            depth = ac.predict_with_key(solver, rng, loaded["mde"], sensor)
            seconds = time.perf_counter() - started
            if not drawn:
                raise RuntimeError("Initialization sampling was not recorded")
            region = fr["mask"] & (fr["gt"] > 0)
            scores = metrics(depth, fr["gt"], region)
            if scores is None or scores["n"] != int(region.sum()) or not all(np.isfinite(value) for value in scores.values()):
                raise ValueError("Missing/nonfinite scored glass depth; no unit is skipped")
            depth_file = f"depth/{key}_seed{seed}_{condition.replace(':','-')}.npz"
            depth_hash = keep_npz(out / depth_file, **depth_payload(depth))
            row = dict(**frame, seed=seed, condition=condition, method=method, mask_name=name,
                       key=ac.key_words(rng), init_s=drawn["s"], init_b=drawn["b"],
                       mask_pixels=0 if mask is None else int(mask.sum()), valid_sensor_pixels=int(np.isfinite(sensor).sum()),
                       **ac.describe_input("sensor",sensor), **ac.describe_input("mde",loaded["mde"]),
                       **(mask_scores(mask,fr["mask"]) if mask is not None else {}), cov=1.0, **scores,
                       seconds=seconds, output_units="metres", depth_file=depth_file, depth_file_sha256=depth_hash,
                       input_bundle=loaded["bundle"], input_bundle_sha256=loaded["bundle_sha256"])
            ac.append_row(ledger,row)
            new += 1
            print(f"[{new}/{len(todo)}] {key} seed={seed} {condition}: {row['mae']*100:.4f} cm",flush=True)
    finally:
        backend.compute_s_b_sampled = original_sample
    final = ac.read_ledger(ledger)
    print(f"{len(final)}/{len(units)} units finished; arrays retained",flush=True)


if __name__ == "__main__":
    # Kernel-released lock: no stale lock cleanup is required after a killed process.
    import fcntl
    lock_dir = ROOT / "results/transcg_metric_pilot_v1"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / ".runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another corrected pilot is already running in this checkout")
        main()
