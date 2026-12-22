"""Verify published ClearGrasp depth evidence and regenerate analysis in a temporary folder.

CPU only. Requires NumPy, pandas and OpenCV. Does not load models or raw images.
Original run records and numerical summaries are never overwritten.
"""
import argparse
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest_json(value):
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def text_hashes(name):
    from historical_source import source_bytes
    raw = source_bytes(name)
    lf = raw.replace(b"\r\n", b"\n")
    # The two labs recorded Windows and Linux checkouts. Only newline variants
    # are allowed; substantive source/manifest changes still fail verification.
    return {sha(raw), sha(lf), sha(lf.replace(b"\n", b"\r\n"))}


def verify():
    spec = importlib.util.spec_from_file_location("cleargrasp_analysis", ROOT / "code/36_analyze_cleargrasp.py")
    analysis = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analysis)
    manifest = read("cleargrasp_manifest.json")
    frames = {f"cg_{r['split']}_{r['camera']}_{r['id']}": r for r in manifest["frames"]}
    require(len(frames) == 286, "ClearGrasp manifest size changed")
    runs = {key: analysis.load(name) for key, name in analysis.RUNS.items()}
    analysis.check(runs)
    receipts = read("masks/cleargrasp_glass_dilate3/mask_receipt.json")
    indexed = {}
    for name, (rows, identity, inputs) in runs.items():
        require(identity["manifest_sha256"] in text_hashes("cleargrasp_manifest.json"), "Manifest differs")
        require(identity["inputs_sha256"] == digest_json(inputs), "Input inventory hash differs")
        require(identity["frames_sha256"] == digest_json(sorted(frames)), "Declared frame keys differ")
        for filename, checksum in identity["code_sha256"].items():
            require(Path(filename).name == filename and checksum in text_hashes("code/" + filename),
                    f"Recorded inference source differs: {filename}")
        for key, original in frames.items():
            require(all(inputs[key][kind] == checksum for kind, checksum in original["sha256"].items()),
                    f"Original input differs: {key}")
        indexed[name] = rows.set_index(["frame_key", "seed"]).sort_index()
    base = indexed["F"]
    for name in ("Gp", "Go"):
        rows = indexed[name]
        for column in ("key", "mde_shape", "mde_dtype", "mde_sha256", "mde_nan_sha256"):
            require(rows[column].tolist() == base[column].tolist(), f"Paired keys/prior inputs differ: {column}")
    predicted = indexed["Gp"]
    empty_keys = []
    for key, receipt in receipts.items():
        require(sha((ROOT / "masks" / analysis.MASK / (key + ".png")).read_bytes()) == receipt["png_sha256"],
                "Local predicted PNG differs from its published receipt")
        require(runs["Gp"][2][key]["mask:" + analysis.MASK] == receipt["png_sha256"], "Predicted mask identity differs")
        require((predicted.loc[key]["mask_pixels"] == receipt["predicted_pixels"]).all(), "Mask area differs")
        if receipt["predicted_pixels"] == 0:
            empty_keys.append(key)
    require(len(empty_keys) == 15, "Empty-mask count differs")
    empty = predicted.loc[empty_keys]
    baseline_empty = base.loc[empty.index]
    for column in ("sensor_sha256", "sensor_nan_sha256", "valid_sensor_pixels", "init_s", "init_b"):
        require(empty[column].tolist() == baseline_empty[column].tolist(), f"Empty-mask input/init differs: {column}")
    individual_diff = float(((empty.mae - baseline_empty.mae).abs() * 100).max())
    averaged_diff = float(((empty.mae - baseline_empty.mae).groupby(level=0).mean().abs() * 100).max())
    require(individual_diff <= .01, "Empty-mask MAE difference exceeds the declared 0.01 cm tolerance")
    for mask in ("oracle", analysis.MASK):
        prefix = "results/cleargrasp_simple/" + mask
        identity = read(prefix + ".identity.json")
        csv_path = ROOT / (prefix + ".csv")
        require(identity["csv_sha256"] == sha(csv_path.read_bytes()), "Simple-method CSV differs")
        require(identity["manifest_sha256"] in text_hashes("cleargrasp_manifest.json"), "Simple manifest differs")
        for filename, checksum in identity["code_sha256"].items():
            require(Path(filename).name == filename and checksum in text_hashes("code/" + filename),
                    f"Simple-method inference source differs: {filename}")
        inputs = {key: dict(value) for key, value in runs["F"][2].items()}
        if mask != "oracle":
            # The historical simple runner stores the predicted PNG under mask,
            # replacing the reference-mask field in its input hash dictionary.
            for key in inputs:
                inputs[key]["mask"] = receipts[key]["png_sha256"]
        require(identity["inputs_sha256"] == digest_json(inputs), "Simple input inventory differs")
        simple = pd.read_csv(csv_path)
        expected = {(key, method) for key in frames for method in ("A", "B", "C", "C2", "D", "E0", "E")}
        require(len(simple) == 2002 and set(zip(simple.frame_key, simple.method)) == expected, "Simple frame/method coverage differs")
        numeric = simple[["mae", "rmse", "rel", "d105", "d110", "d125", "cov", "n"]]
        require(np.isfinite(numeric.to_numpy()).all() and (numeric >= 0).all().all(), "Invalid simple-method metrics")
        require(((simple.rmse + 1e-10 >= simple.mae) & (simple.d105 <= simple.d110) &
                 (simple.d110 <= simple.d125) & (simple.d125 <= 1) & (simple["cov"] <= 1)).all(),
                "Inconsistent simple-method metrics")
        for key, original in frames.items():
            selected = simple[simple.frame_key == key]
            require((selected.split == original["split"]).all() and (selected.camera == original["camera"]).all(),
                    "Simple folder/camera labels differ from the manifest")
        for method in ("C", "C2", "D", "E0", "E"):
            selected = simple[simple.method == method].set_index("frame_key").sort_index()
            require((selected["cov"] == 1).all(), "Incomplete simple-method coverage")
            require(selected["n"].tolist() == base.xs(0, level="seed")["n"].tolist(), "Simple/AnchorD scoring counts differ")
    with tempfile.TemporaryDirectory(prefix="cleargrasp_review_") as folder:
        analysis.OUT = folder
        with redirect_stdout(io.StringIO()):
            analysis.main()
        for filename in ("per_frame.csv", "summary.csv", "paired.csv", "by_area.csv", "by_iou.csv"):
            old = pd.read_csv(ROOT / "results/cleargrasp_results" / filename)
            new = pd.read_csv(Path(folder) / filename)
            pd.testing.assert_frame_equal(old, new, check_dtype=False, check_exact=False, rtol=1e-10, atol=1e-12)
    controls = read("results/cleargrasp_anchord/checks_gpu/report.json")
    return dict(status="PASS", frames=286, seeds=5, anchord_calls=4290, simple_rows=4004,
                coverage=1.0, empty_frames=len(empty_keys), empty_seed_pairs=len(empty),
                max_empty_individual_mae_difference_cm=individual_diff,
                max_empty_seed_averaged_mae_difference_cm=averaged_diff,
                numerical_analysis_csvs_reproduced=5, archived_gpu_controls_passed=controls["passed"],
                limits="Saved identities and arithmetic verified; raw priors, depth arrays and input images were not rescored locally. GPU controls retained their recorded per-pixel failures.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Optional new receipt, never overwritten")
    args = parser.parse_args()
    result = verify()
    text = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as output:
            output.write(text)
    print(text, end="")
