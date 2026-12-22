"""Verify saved TransCG and ClearGrasp evidence using CPU only; no model inference.

This checks existing evidence, not completion of the unperformed proposal items.
Usage: python code/23_verify_project.py [--out NEW_JSON_PATH]
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "true"

import cv2
import numpy as np
import pandas as pd
import anchord_control as ac
from stats import scene_bootstrap

ROOT = Path(__file__).resolve().parent.parent


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "code" / (name + ".py"))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identifier(row):
    return f"{row['scene']}_{row['idx']}_{row['cam']}"


def mask(path):
    value = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    require(value is not None and value.shape == (720, 1280), f"Invalid mask dimensions: {path}")
    require(set(np.unique(value)).issubset({0, 255}), f"Nonbinary mask: {path}")
    return value > 0


def verify_controlled():
    run = ROOT / "results/anchord_pilot_v1"
    identity, inputs = read(run / "identity.json"), read(run / "inputs.json")
    frames = read(ROOT / "manifest.json")
    require(identity["frames_sha256"] == ac.digest_json(sorted(frames, key=identifier)), "Pilot frame identity differs")
    require(identity["inputs_sha256"] == ac.digest_json(inputs), "Pilot input identity differs")
    require(identity["seeds"] == list(range(5)) and identity["scale"] == 1 and not identity["uncontrolled"], "Unexpected pilot settings")
    records = [json.loads(line) for line in (run / "rows.jsonl").read_text().splitlines()]
    df = pd.DataFrame(records)
    analysis = module("21_analyze_anchord_pilot")
    analysis.check_complete(df, identity)
    expected = {(r["scene"], r["idx"], r["cam"], s, c) for r in frames for s in range(5) for c in identity["conditions"]}
    require({ac.unit_id(row) for row in records} == expected and len(records) == 3040, "Pilot unit coverage differs")
    require(np.isfinite(df[["init_s", "init_b"]].to_numpy()).all(), "Nonfinite initialization")
    by_unit, count = {}, 0
    for row in records:
        key = ac.key_words(ac.frame_key(row["seed"], row["scene"], row["idx"], row["cam"]))
        require(row["key"] == key, f"Wrong random key: {ac.unit_id(row)}")
        by_unit[ac.unit_id(row)] = row
    for frame in frames:
        name = identifier(frame)
        for folder in ("gdino_sam2_glass", "gdino_sam2_glass_dilate3"):
            require(ac.digest_file(ROOT / "masks" / folder / (name + ".png")) == inputs[name]["mask:" + folder], "Pilot mask input differs")
    for row in records:
        if row["condition"].startswith("G:gdino") and row["mask_pixels"] == 0:
            ref = by_unit[(row["scene"], row["idx"], row["cam"], row["seed"], "F")]
            require(not ac.input_differences(ref, row), "Empty-mask inputs differ")
            require(abs(row["mae"] - ref["mae"]) <= ac.MAE_TOL_M, "Empty-mask MAEs differ")
            count += 1
    require(count == 140, "Unexpected empty-mask comparison count")
    control = ROOT / "controls/anchord_pilot_v1/gpu_checks/smoke_20261128_225012"
    reference_identity = read(control / "1_reference/identity.json")
    for field in ("code_sha256", "anchord", "solver", "versions", "device", "key_rule", "scale", "uncontrolled"):
        require(identity[field] == reference_identity[field], f"Pilot differs from passing controls: {field}")
    require(read(control / "report.json")["passed"], "Archived GPU controls did not pass")
    for name, expected_hash in identity["code_sha256"].items():
        from historical_source import source_bytes
        data = source_bytes("code/" + name)
        import hashlib
        candidates = {hashlib.sha256(value).hexdigest() for value in (data, data.replace(b"\r\n", b"\n"))}
        require(expected_hash in candidates, f"Inference source differs: {name}")
    provenance = read(run / "d_provenance.json")
    d_paths = dict(oracle=run / "d_results/all_oracle.csv",
                   gdino_sam2_glass_dilate3=ROOT / "results/lab_predicted/all_gdino_sam2_glass_dilate3.csv",
                   gdino_sam2_glass=ROOT / "results/lab_predicted/all_gdino_sam2_glass.csv")
    direct, omitted = analysis.load_verified_d([f"{name}={path}" for name, path in d_paths.items()], provenance, identity)
    require(not omitted and len(direct) == 3, f"D provenance mismatch: {omitted}")
    text, pairs = analysis.analyze(df, identity, direct)
    require(text == (run / "analysis.md").read_text(), "Saved controlled analysis differs")
    names = ["scene", "idx", "cam", "seed", "camera", "comparison"]
    old = pd.read_csv(run / "paired.csv").set_index(names).sort_index()
    new = pairs.set_index(names).sort_index()
    require(old.index.equals(new.index), "Paired result keys differ")
    np.testing.assert_allclose(old.diff_cm, new.diff_cm, atol=1e-12, rtol=1e-12)
    return dict(calls=len(df), frames=len(frames), seeds=5, paired_rows=len(pairs), empty_pairs=count,
                minimum_recorded_coverage=float(df["cov"].min()),
                d_validation="Receipt/source hashes verified; raw-data recalculation remains documented lab evidence")


def verify_diagnostics():
    folder = ROOT / "results/mask_diagnostics/pilot_20261128T212040Z_402198"
    inventory = read(folder / "source_sha256.json")
    for name, expected in inventory.items():
        require(ac.digest_file(folder / "raw" / name) == expected, f"Diagnostic evidence differs: {name}")
    run = read(folder / "raw/run.json")
    require(run["status"] == "COMPLETE" and len(run["completed"]) == 16, "Diagnostic run incomplete")
    empty = 0
    for row in run["completed"]:
        name = identifier(row)
        source = folder / "raw" / name
        require(read(source / "case.json") == row, "Diagnostic case record differs")
        union = np.zeros((720, 1280), bool)
        boxes = read(source / "sam_boxes.json")
        for box in boxes:
            part = mask(source / box["mask_file"])
            require(int(part.sum()) == box["foreground_pixels"], "Per-box area differs")
            union |= part
        require(np.array_equal(union, mask(source / "sam_union.png")), "SAM union differs")
        final = cv2.dilate(union.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
        require(np.array_equal(final, mask(source / "final_dilate3.png")), "Diagnostic dilation differs")
        require(np.array_equal(final, mask(ROOT / "masks/gdino_sam2_glass_dilate3" / (name + ".png"))), "Diagnostic no longer reproduces mask")
        detector = read(source / "detector.json")
        if not final.any():
            require(detector["retained_count"] == 0 and detector["top_raw_queries"][0]["max_token_score"] < .30, "Empty path differs")
            empty += 1
    require(empty == 14, "Unexpected diagnostic empty count")
    return dict(frames=16, empty_frames=empty, original_files=len(inventory))


def verify_expansion():
    table = pd.read_csv(ROOT / "results/predicted_masks/expanded_52_glass_dilate3/per_frame.csv")
    expected = read(ROOT / "manifests/transcg_52.json")
    require(len(table) == 1036 and {identifier(row) for row in table.to_dict("records")} == {identifier(row) for row in expected}, "Expansion coverage differs")
    quality = pd.read_csv(ROOT / "results/expanded_52/mask_quality.csv")
    pilot_scenes = {row["scene"] for row in read(ROOT / "manifest.json")}
    for row in table.to_dict("records"):
        require(int(mask(ROOT / "masks/expanded_52_glass_dilate3" / (identifier(row) + ".png")).sum()) == row["predicted_pixels"], "Expanded mask area differs")
    for row in quality.to_dict("records"):
        selected = table if row["cohort"] == "all_52" else table[~table.scene.isin(pilot_scenes)]
        if row["camera"] != "overall":
            selected = selected[selected.camera == row["camera"]]
        require(len(selected) == row["frames"], "Cohort frame count differs")
        for metric in ("iou", "precision", "recall"):
            mean, low, high, _ = scene_bootstrap(selected[metric], selected.scene)
            np.testing.assert_allclose([mean, low, high], [row[metric], row[metric + "_ci_low"], row[metric + "_ci_high"]], atol=1e-10, rtol=1e-10)
    return dict(frames=1036, scenes=52, new_scene_frames=780, cohort_rows=len(quality))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Save a receipt to a new file; existing files are never overwritten")
    args = parser.parse_args()
    if args.out and args.out.exists():
        raise FileExistsError(args.out)
    module("18_verify_masks").verify(ROOT)
    result = dict(core_artifacts="PASS", preserved_mask_pngs=1948,
                  controlled=verify_controlled(), diagnostics=verify_diagnostics(), expansion=verify_expansion(),
                  supplementary=module("35_verify_supplement").verify(),
                  cleargrasp_depth=module("37_verify_cleargrasp_depth").verify(),
                  physical_depth_units=dict(status="CORRECTION_REQUIRED", camera="TransCG L515",
                                            historical_divisor=1000, official_divisor=4000,
                                            note="Historical integrity does not validate metric labels; see TRANSCG_DEPTH_UNITS_AUDIT.md"),
                  proposal_complete=False,
                  outstanding=["Unit-corrected TransCG L515 evaluation and report claims",
                               "Controlled depth and calibrated point-cloud examples",
                               "Instructor-requested Depth Pro comparison", "Final report integration and submission review"])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
