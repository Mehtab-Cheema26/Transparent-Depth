"""Full-resolution, uncached TransCG pipeline timing on the four fixed smoke frames.

Run once per grounding variant in separate processes. See controls/final_checks_v1/PROTOCOL.md.
No existing predictions, masks or depth results are overwritten.
"""
import time
PROCESS_START = time.perf_counter()
import argparse
import csv
import json
import os
from pathlib import Path
import platform
from importlib import metadata
from types import SimpleNamespace

os.environ.setdefault("JAX_ENABLE_X64", "true")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import cleargrasp_masks as cm


def smoke_frames():
    rows = json.loads((cm.ROOT / "controls/pilot_masks/smoke_frames.json").read_text())
    result = [{name: int(row[name]) for name in ("scene", "idx", "cam")} for row in rows]
    expected = {(98, 0, 1), (94, 90, 2), (41, 216, 1), (41, 216, 2)}
    if {tuple(row.values()) for row in result} != expected or len(result) != 4:
        raise ValueError("The declared four-frame timing sample changed")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", nargs="+", type=Path, required=True)
    parser.add_argument("--grounding", choices=["global", "anchord"], required=True)
    parser.add_argument("--check-data", action="store_true")
    args = parser.parse_args()
    import cv2
    import numpy as np
    from PIL import Image
    import common
    from align import apply_affine, fit_affine, fuse, valid_mask
    common.DATA_DIRS[:] = [str(path.resolve()) for path in args.data_root]
    rows = smoke_frames()
    sources, inputs = {}, {}
    baseline = json.loads((cm.ROOT / "results/anchord_pilot_v1/inputs.json").read_text())
    for row in rows:
        key = f"{row['scene']}_{row['idx']}_{row['cam']}"
        base = Path(common.scene_dir(row["scene"])) / str(row["idx"])
        rgb, sensor = base / f"rgb{row['cam']}.png", base / f"depth{row['cam']}.png"
        saved = cm.ROOT / "masks/gdino_sam2_glass_dilate3" / (key + ".png")
        inputs[key] = dict(rgb_sha256=cm.sha256(rgb), sensor_sha256=cm.sha256(sensor),
                           saved_mask_sha256=cm.sha256(saved))
        if (inputs[key]["sensor_sha256"] != baseline[key][sensor.name] or
                inputs[key]["saved_mask_sha256"] != baseline[key]["mask:gdino_sam2_glass_dilate3"]):
            raise ValueError(f"Timing input differs from the controlled pilot: {key}")
        sources[key] = (rgb, sensor, saved)
    if args.check_data:
        print("PASS: four fixed timing frames and preserved masks present; no models loaded")
        return
    out = cm.ROOT / "results/pipeline_timing_v1" / args.grounding
    if out.exists():
        raise ValueError(f"Preserve existing timing results rather than overwrite: {out}")
    frozen = cm.settings()
    diagnostic = cm.module("19_diagnose_masks")
    models, versions = diagnostic.load_models(frozen)
    from secure_models import retired_inference
    retired_inference()
    import torch
    import anchord
    import da3_runtime
    runner19 = cm.module("19_anchord_controlled")
    source_identity = runner19.anchord_identity(anchord)
    expected_source = json.loads((cm.ROOT / "results/anchord_pilot_v1/identity.json").read_text())["anchord"]
    if source_identity["source_sha256"] != expected_source["source_sha256"]:
        raise ValueError("Use the recorded AnchorD source for this timing protocol")
    da3, da3_identity = da3_runtime.load("cuda")
    solvers = {}
    if args.grounding == "anchord":
        import jax
        import anchord_control as ac
        from anchord import AnchorD
        if jax.__version__ != "0.7.1" or jax.devices()[0].platform != "gpu":
            raise ValueError("AnchorD timing requires the recorded JAX 0.7.1 GPU environment")
        if os.environ["XLA_FLAGS"] != "--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0":
            raise ValueError("Use the recorded deterministic XLA flags")
        solvers[(720, 1280)] = AnchorD(width=1280, height=720, mde_device="cuda")
    predictor = cm.module("11_predict_masks")
    predict_args = SimpleNamespace(prompt="glass", box_threshold=.30, text_threshold=.25, device="cuda")

    def synchronize():
        torch.cuda.synchronize()

    def measured(function):
        synchronize()
        started = time.perf_counter()
        value = function()
        synchronize()
        return value, time.perf_counter() - started

    def run_frame(row):
        key = f"{row['scene']}_{row['idx']}_{row['cam']}"
        rgb_path, sensor_path, saved_path = sources[key]

        def read():
            colour = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
            depth = cv2.imread(str(sensor_path), cv2.IMREAD_UNCHANGED)
            if colour is None or depth is None:
                raise ValueError(f"Unreadable frame: {key}")
            return cv2.cvtColor(colour, cv2.COLOR_BGR2RGB), depth.astype(np.float32) / 1000.

        synchronize()
        started = time.perf_counter()
        (rgb, sensor), read_s = measured(read)

        def segment():
            return cm.dilate(predictor.predict(Image.fromarray(rgb), predict_args, *models), 3)

        mask, mask_s = measured(segment)

        def estimate():
            height, width = sensor.shape
            prediction = da3.inference([rgb], process_res=width).depth[0]
            return cv2.resize(prediction, (width, height), interpolation=cv2.INTER_NEAREST).astype(np.float32)

        prior, da3_s = measured(estimate)
        if prior.shape != sensor.shape or not np.isfinite(prior).all():
            raise ValueError(f"Invalid fresh DA3 prediction: {key}")

        def ground():
            if args.grounding == "global":
                trusted = valid_mask(sensor) & ~mask
                parameters = fit_affine(prior, sensor, trusted, space="depth")
                if parameters is None:
                    raise ValueError(f"Too few trusted measurements: {key}")
                return fuse(apply_affine(prior, parameters, space="depth"), sensor, trusted)
            solver = solvers[sensor.shape]
            return ac.predict_with_key(solver, ac.frame_key(0, **row), prior, ac.sensor_input(sensor, mask))

        depth, grounding_s = measured(ground)
        pipeline_s = time.perf_counter() - started
        if depth.shape != sensor.shape:
            raise ValueError("Grounding changed output dimensions")
        saved = cm.load_prediction(saved_path, sensor.shape)
        return dict(frame_key=key, **row, camera=common.CAMS[row["cam"]], read_s=read_s,
                    mask_s=mask_s, da3_s=da3_s, grounding_s=grounding_s, pipeline_s=pipeline_s,
                    foreground_pixels=int(mask.sum()), changed_mask_pixels=int((mask != saved).sum()))

    synchronize()
    startup_s = time.perf_counter() - PROCESS_START
    warmup_start = time.perf_counter()
    warmup = run_frame(dict(scene=41, idx=216, cam=1))
    warmup_s = time.perf_counter() - warmup_start
    records = []
    for repeat in range(3):
        for row in rows:
            record = dict(repeat=repeat, grounding=args.grounding, **run_frame(row))
            records.append(record)
            print(f"repeat={repeat} {record['frame_key']} {args.grounding} "
                  f"pipeline={record['pipeline_s']:.3f}s mask={record['mask_s']:.3f}s "
                  f"DA3={record['da3_s']:.3f}s grounding={record['grounding_s']:.3f}s", flush=True)
    out.mkdir(parents=True)
    with (out / "per_frame.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    fields = ("read_s", "mask_s", "da3_s", "grounding_s", "pipeline_s")
    summary = {name: dict(mean=float(np.mean([r[name] for r in records])),
                          median=float(np.median([r[name] for r in records])),
                          minimum=min(r[name] for r in records), maximum=max(r[name] for r in records))
               for name in fields}
    versions.update(python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__)
    for package in ("depth-anything-3", "torchvision", "pillow", "scipy", "jaxlib"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    if args.grounding == "anchord":
        versions.update(jax=jax.__version__, device_kind=jax.devices()[0].device_kind)
    cm.write_json(out / "summary.json", dict(grounding=args.grounding, frames=4, repetitions=3,
                  startup_s=startup_s, warmup_s=warmup_s, stages=summary,
                  changed_mask_pixels=sum(r["changed_mask_pixels"] for r in records)))
    cm.write_json(out / "identity.json", dict(inputs=inputs, versions=versions, settings=frozen,
                  anchord=source_identity, da3=da3_identity, xla_flags=os.environ["XLA_FLAGS"], seed=0,
                  protocol_sha256=cm.sha256(cm.ROOT / "controls/final_checks_fresh_v1/PROTOCOL.md"),
                  code_sha256={name: cm.sha256(Path(__file__).with_name(name)) for name in
                               ("31_time_pipeline.py", "11_predict_masks.py", "cleargrasp_masks.py", "align.py", "da3_runtime.py")},
                  warmup=warmup))
    lines = [f"# Full-pipeline timing: {args.grounding}", "",
             "Four fixed diagnostic frames, three repetitions, one separate nonempty warmup.",
             "No cached masks or DA3 priors used for timed inference. No accuracy conclusion is drawn.",
             f"Startup from script entry: {startup_s:.3f} s. Warmup: {warmup_s:.3f} s.", "",
             "| Stage | Mean (s) | Median (s) | Min (s) | Max (s) |", "|---|---:|---:|---:|---:|"]
    for name, values in summary.items():
        lines.append(f"| {name} | {values['mean']:.3f} | {values['median']:.3f} | "
                     f"{values['minimum']:.3f} | {values['maximum']:.3f} |")
    lines += ["", "CUDA work is synchronized; AnchorD output is materialized before its timer stops.",
              "Timing excludes scoring/reference-depth loading and disk output. Startup excludes interpreter launch and network cold downloads.",
              "The selected empty/nonempty examples are not a representative runtime sample.",
              f"Changed mask pixels across measured calls: {sum(r['changed_mask_pixels'] for r in records)}."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    cm.write_json(out / "elapsed.json", dict(script_elapsed_s=time.perf_counter() - PROCESS_START))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
