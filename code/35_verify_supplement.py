"""Check published ClearGrasp masks, prior diagnostics and timings without inference.

Requires NumPy and Pillow. Verifies integrity and metric arithmetic, not accuracy
against raw reference images. Original experiment outputs are never rewritten.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import statistics
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
NAME = "cleargrasp_glass_dilate3"
PREFIXES = (f"masks/{NAME}", f"results/predicted_masks/{NAME}")

def require(condition, message):
    if not condition:
        raise ValueError(message)

def digest(data):
    return hashlib.sha256(data).hexdigest()

sha = digest

def committed(name):
    from historical_source import source_bytes
    data = source_bytes(name)
    # Hash source text with the LF bytes recorded by Git and the Linux runs.
    # PNGs and score CSVs use their original bytes through `content` instead.
    return data.replace(b"\r\n", b"\n")

def near(a, b, name):
    require(math.isclose(float(a), float(b), abs_tol=1e-10, rel_tol=1e-10),
            f"Numerical mismatch: {name}")

def verify_cleargrasp():
    content = {p.relative_to(ROOT).as_posix(): p.read_bytes()
               for prefix in PREFIXES for p in (ROOT / prefix).rglob("*") if p.is_file()}
    get_json = lambda name: json.loads(content[name])
    mask_root, report_root = PREFIXES
    get_json = lambda name: json.loads(content[name])
    manifest_bytes = committed("cleargrasp_manifest.json")
    frames = json.loads(manifest_bytes)["frames"]
    by_key = {f"cg_{row['split']}_{row['camera']}_{row['id']}": row for row in frames}
    pngs = {name for name in content if name.startswith(mask_root + "/") and name.endswith(".png")}
    require(pngs == {f"{mask_root}/{key}.png" for key in by_key}, "PNG coverage differs from the 286-frame manifest")
    config = get_json(f"{mask_root}/config.json")
    frozen = json.loads(committed("manifests/transcg_52_protocol.json"))["settings"]
    require(config["settings"] == frozen, "Frozen settings changed")
    require(config["manifest_sha256"] == digest(manifest_bytes), "Manifest bytes changed")
    required_code = {"29_cleargrasp_masks.py", "cleargrasp_masks.py", "11_predict_masks.py", "cleargrasp_data.py", "maskio.py"}
    require(set(config["code_sha256"]) == required_code, "Unexpected code identity fields")
    for name, checksum in config["code_sha256"].items():
        require(digest(committed("code/" + name)) == checksum, f"Inference/scoring code differs: {name}")
    receipt = get_json(f"{mask_root}/mask_receipt.json")
    require(set(receipt) == set(by_key), "PNG receipt coverage differs")
    identity = get_json(f"{report_root}/identity.json")
    require(identity["config"] == config and identity["frames"] == 286 and identity["complete"], "Incomplete/wrong run identity")
    per_frame_bytes = content[f"{report_root}/per_frame.csv"]
    require(digest(per_frame_bytes) == identity["per_frame_sha256"], "Per-frame CSV hash mismatch")
    records = list(csv.DictReader(io.StringIO(per_frame_bytes.decode())))
    require(len(records) == 286 and {r["frame_key"] for r in records} == set(by_key), "Per-frame score coverage mismatch")
    for row in records:
        key = row["frame_key"]
        original = by_key[key]
        require(all(row[field] == original[field] for field in ("split", "camera", "id")), f"Frame identity mismatch: {key}")
        raw = content[f"{mask_root}/{key}.png"]
        checksum = digest(raw)
        require(checksum == receipt[key]["png_sha256"] == row["png_sha256"], f"Mask hash mismatch: {key}")
        with Image.open(io.BytesIO(raw)) as image:
            require(image.mode == "L" and image.format == "PNG", f"Mask is not single-channel PNG: {key}")
            mask = np.asarray(image)
        require(mask.shape == tuple(receipt[key]["shape"]) == tuple(identity["inputs"][key]["shape"])
                == (int(row["height"]), int(row["width"])), f"Full image dimensions disagree: {key}")
        require(np.isin(mask, [0, 255]).all(), f"Nonbinary pixels: {key}")
        p, g = int((mask > 0).sum()), int(row["gt_pixels"])
        require(p == int(row["predicted_pixels"]) == receipt[key]["predicted_pixels"], f"Mask area mismatch: {key}")
        require(0 <= g <= mask.size, f"Invalid reference area: {key}")
        require(receipt[key]["input_sha256"] == original["sha256"], f"Receipt input hashes differ: {key}")
        require(all(identity["inputs"][key][kind] == checksum for kind, checksum in original["sha256"].items()),
                f"Input identity differs: {key}")
        scores = {name: float(row[name]) for name in ("iou", "precision", "recall")}
        require(all(math.isfinite(value) and 0 <= value <= 1 for value in scores.values()), f"Invalid scores: {key}")
        tp = scores["recall"] * g
        require(abs(tp - round(tp)) < 1e-5 and 0 <= round(tp) <= min(p, g), f"Impossible true-positive count: {key}")
        tp = round(tp)
        expected = dict(iou=tp / (p + g - tp) if p + g - tp else 1.,
                        precision=tp / p if p else 0., recall=tp / g if g else 0.)
        require(all(abs(scores[name] - expected[name]) < 1e-10 for name in scores), f"Inconsistent metrics: {key}")
    versions = get_json(f"{mask_root}/versions.json")
    require(versions["torch"] == "2.8.0+cu126" and versions["transformers"] == "4.57.1", "Software versions differ")
    for kind in ("detector", "segmenter"):
        reported = versions["reported_" + kind + "_revision"]
        require(reported is None or reported == frozen[kind + "_revision"], f"Resolved {kind} revision differs")
    groups = {("real-test", "d415"), ("real-test", "d435"), ("real-val", "d435"), ("all", "all")}
    summary = list(csv.DictReader(io.StringIO(content[f"{report_root}/summary.csv"].decode())))
    require({(r["split"], r["camera"]) for r in summary} == groups, "Summary groups differ")
    for group in summary:
        selected = [r for r in records if group["split"] == "all" or
                    (r["split"], r["camera"]) == (group["split"], group["camera"])]
        require(int(group["frames"]) == len(selected), "Summary frame count differs")
        require(int(group["empty"]) == sum(int(r["predicted_pixels"]) == 0 for r in selected), "Empty count differs")
        for name in ("iou", "precision", "recall"):
            require(abs(float(group[name]) - sum(float(r[name]) for r in selected) / len(selected)) < 1e-12,
                    f"Summary {name} differs")
    test = [r for r in records if r["split"] == "real-test"]
    test_summary = dict(frames=len(test), empty=sum(int(r["predicted_pixels"]) == 0 for r in test),
                        **{name: sum(float(r[name]) for r in test) / len(test) for name in ("iou", "precision", "recall")})
    return dict(masks=len(records), real_test_only=test_summary)

def verify_final_checks():
    content = {p.relative_to(ROOT).as_posix(): p.read_bytes()
               for prefix in ("results/standalone_da3_fresh_v1", "results/pipeline_timing_v1")
               for p in (ROOT / prefix).rglob("*") if p.is_file()}
    for old, new in (("identity.json", "cache_identity.json"), ("receipt.json", "cache_receipt.json")):
        content["cache/da3_standalone_fresh_v1/" + old] = committed("results/standalone_da3_fresh_v1/" + new)
    data = lambda name: json.loads(content[name])
    table = lambda name: list(csv.DictReader(io.StringIO(content[name].decode())))
    manifest = json.loads(committed("manifest.json"))
    by_key = {f"{r['scene']}_{r['idx']}_{r['cam']}": r for r in manifest}
    baseline = json.loads(committed("results/anchord_pilot_v1/inputs.json"))
    source = "cache/da3_standalone_fresh_v1"
    cache_id, receipt = data(source + "/identity.json"), data(source + "/receipt.json")
    require(cache_id["kind"] == "fresh_transcg_da3_diagnostic_v1" and cache_id["n_frames"] == 152, "Wrong cache identity")
    require(cache_id["manifest_sha256"] == sha(committed("manifest.json")), "Pilot manifest changed")
    require(receipt["complete"] and set(receipt["frames"]) == set(by_key), "Fresh cache incomplete")
    require(cache_id["checkpoint"]["repo_id"] == "depth-anything/DA3MONO-LARGE" and
            cache_id["checkpoint"]["revision"] == "f465978e618db8cc79c83b8bbf24964857db1875", "DA3 checkpoint changed")
    require(cache_id["da3_source"]["commit"] == "10c00f31ea73211019a3095226d60627922bb9d9", "DA3 source changed")
    protocol_hash = sha(committed("controls/final_checks_fresh_v1/PROTOCOL.md"))
    require(cache_id["protocol_sha256"] == protocol_hash, "Fresh cache protocol changed")

    def check_code(identity):
        for name, checksum in identity["code_sha256"].items():
            require(PurePosixPath(name).name == name and name.endswith(".py"), "Invalid source filename")
            require(sha(committed("code/" + name)) == checksum, f"Code fingerprint differs: {name}")

    check_code(cache_id)
    matches = 0
    for key, entry in receipt["frames"].items():
        row = by_key[key]
        require(entry["shape"] == [720, 1280], "Fresh cache shape changed")
        require(len(entry["sha256"]) == 64, "Invalid cache checksum")
        match = entry["sha256"] == baseline[key]["da3_cache"]
        require(entry["matches_original"] == match, "Historical match flag incorrect")
        matches += match
        for suffix in ("", "-gt", "-gt-mask"):
            filename = f"depth{row['cam']}{suffix}.png"
            require(cache_id["inputs"][key][filename] == baseline[key][filename], f"Original data changed: {key}")
    require(matches == 152, "Fresh priors no longer match all historical cache hashes")
    prior_root = "results/standalone_da3_fresh_v1"
    identity = data(prior_root + "/identity.json")
    require(identity["cache_kind"] == "fresh" and identity["fresh_cache_identity"] == cache_id, "Standalone cache provenance changed")
    require(identity["historical_cache_matches"] == matches and identity["protocol_sha256"] == protocol_hash, "Standalone provenance inconsistent")
    check_code(identity)
    rows = table(prior_root + "/per_frame.csv")
    require(len(rows) == 152 and {r["frame_key"] for r in rows} == set(by_key), "Standalone frame coverage changed")
    for row in rows:
        key = row["frame_key"]
        require(identity["inputs"][key]["da3_cache"] == receipt["frames"][key]["sha256"], "Scored prior differs from fresh receipt")
        original = by_key[key]
        require(row["camera"] == {1: "D435", 2: "L515"}[original["cam"]], "Standalone camera label changed")
        for suffix in ("", "-gt", "-gt-mask"):
            filename = f"depth{original['cam']}{suffix}.png"
            require(identity["inputs"][key][filename] == baseline[key][filename], "Standalone sensor/reference input differs")
        near(row["n"], row["reference_pixels"], "geometry pixel count")
        for prefix in ("sensor_all", "sensor_oracle_excluded"):
            values = {name: float(row[f"{prefix}_{name}"]) for name in ("mae", "rmse", "rel", "d105", "d110", "d125", "coverage", "n")}
            require(all(math.isfinite(v) and v >= 0 for v in values.values()), "Invalid standalone metric")
            require(values["rmse"] + 1e-10 >= values["mae"], "RMSE below MAE")
            require(0 <= values["d105"] <= values["d110"] <= values["d125"] <= 1, "Threshold rates out of order")
            near(values["coverage"], values["n"] / int(row["reference_pixels"]), "prior coverage")
        require(float(row["reference_affine_rmse_m"]) <= float(row["reference_constant_rmse_m"]) + 1e-10, "Affine least squares exceeds constant RMSE")
        require((row["negative_scale"] == "True") == (float(row["fitted_scale"]) < 0), "Wrong negative-scale flag")
        if row["spearman"]:
            require(-1 <= float(row["spearman"]) <= 1, "Invalid Spearman value")
    prior_summary = data(prior_root + "/summary.json")
    names = ("sensor_all_mae", "sensor_oracle_excluded_mae", "sensor_all_coverage", "sensor_oracle_excluded_coverage",
             "reference_affine_mae_m", "reference_constant_mae_m", "spearman")
    for summary in prior_summary:
        selected = [r for r in rows if summary["camera"] == "overall" or r["camera"] == summary["camera"]]
        require(summary["frames"] == len(selected), "Wrong standalone aggregate count")
        require(summary["undefined_spearman"] == sum(not r["spearman"] for r in selected), "Undefined correlations omitted")
        require(summary["negative_scales"] == sum(r["negative_scale"] == "True" for r in selected), "Negative-scale count differs")
        for name in names:
            values = [float(r[name]) for r in selected if r[name]]
            if values:
                near(summary[name], statistics.mean(values), "prior summary " + name)
            else:
                require(summary[name] is None, "Undefined summary is not missing")
    timings = {}
    for method in ("global", "anchord"):
        prefix = f"results/pipeline_timing_v1/{method}"
        ident, summary = data(prefix + "/identity.json"), data(prefix + "/summary.json")
        measured = table(prefix + "/per_frame.csv")
        require(len(measured) == 12 and summary["frames"] == 4 and summary["repetitions"] == 3, "Timing sample changed")
        require(ident["da3"]["checkpoint"] == cache_id["checkpoint"] and ident["protocol_sha256"] == protocol_hash, "Timing DA3 identity differs")
        require(ident["settings"] == json.loads(committed("manifests/transcg_52_protocol.json"))["settings"], "Timing mask settings changed")
        require(ident["seed"] == 0, "Timing seed changed")
        require(summary["grounding"] == method, "Timing grounder identity changed")
        check_code(ident)
        expected = {(str(repeat), key) for repeat in range(3) for key in ("98_0_1", "94_90_2", "41_216_1", "41_216_2")}
        require({(r["repeat"], r["frame_key"]) for r in measured} == expected, "Timing units changed")
        fields = ("read_s", "mask_s", "da3_s", "grounding_s", "pipeline_s")
        for row in measured:
            require(row["grounding"] == method and all(math.isfinite(float(row[f])) and float(row[f]) >= 0 for f in fields), "Invalid timing row")
            require(float(row["pipeline_s"]) + 1e-8 >= sum(float(row[f]) for f in fields[:-1]), "Pipeline excludes a measured stage")
        for name in fields:
            values = [float(r[name]) for r in measured]
            for stat, expected_value in (("mean", statistics.mean(values)), ("median", statistics.median(values)), ("minimum", min(values)), ("maximum", max(values))):
                near(summary["stages"][name][stat], expected_value, "timing summary " + name)
        require(summary["changed_mask_pixels"] == sum(int(r["changed_mask_pixels"]) for r in measured), "Mask repeat count differs")
        require(summary["changed_mask_pixels"] == 0, "Timed masks no longer reproduce preserved masks")
        timings[method] = summary
    return dict(priors=len(rows), historical_cache_matches=matches, timing_calls_per_method=12)

def verify():
    return dict(status="PASS", cleargrasp=verify_cleargrasp(), supplementary=verify_final_checks(),
                limits="Saved-artifact identity and arithmetic checks only; no raw-image pixel rescoring or model inference.")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Optional new receipt; refuses an existing destination")
    args = parser.parse_args()
    result = verify()
    text = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as output:
            output.write(text)
    print(text, end="")

if __name__ == "__main__":
    main()
