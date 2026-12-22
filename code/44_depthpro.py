"""Depth Pro against DA3 Mono as the monocular depth model, on the same frames, masks, scoring and grounding code.
Usage: python 44_depthpro.py --dataset cleargrasp --data-root CLEARGRASP_ROOT --cache-dir CACHE [--device cuda]
       python 44_depthpro.py --dataset transcg --data-root ROOT [ROOT ...] --cache-dir CACHE [--device cuda]
CACHE must already hold the DA3 predictions (CACHE/DA3MONO-LARGE). Depth Pro predictions are cached in CACHE/DepthPro.
Writes results/depthpro/<dataset>.csv and <dataset>.identity.json.

Depth Pro predicts metres and estimates the focal length itself (no camera intrinsics are given, as for DA3 Mono).
TransCG depth is decoded with the corrected camera-specific units (transcg_metric.py).
Methods, per prior (DepthPro, DA3) and per mask (pred = frozen radius-3 predicted mask, ref = dataset glass mask):
  prior_raw      the model's own metres, no sensor at all (DepthPro only; DA3 Mono has no metric scale)
  prior_aligned  the prior fitted to the trusted sensor pixels (method D's fit), sensor values not copied
  C, C2, D, E    as in align.py
sensor is the raw sensor, scored only where it reads. Scoring: dataset glass pixels with valid reference depth."""
import argparse, hashlib, json, os, platform, time
import cleargrasp_data as cg          # sets OPENCV_IO_ENABLE_OPENEXR before cv2 loads
import cv2, numpy as np, pandas as pd
from common import ROOT, metrics
from align import run_methods, run_patchwise, apply_affine, valid_mask
from maskio import load_mask
import transcg_metric

MODEL = "apple/DepthPro-hf"
CAMS = {1: "D435", 2: "L515"}
PRED_MASKS = {"cleargrasp": "cleargrasp_glass_dilate3", "transcg": "gdino_sam2_glass_dilate3"}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cleargrasp_frames(data_root):
    for r in json.load(open(os.path.join(ROOT, "cleargrasp_manifest.json")))["frames"]:
        key = cg.frame_key(r)
        mask_file = os.path.join(ROOT, "masks", PRED_MASKS["cleargrasp"], key + ".png")

        def load(r=r, key=key, mask_file=mask_file):
            if sha(cg.file_path(data_root, r, "rgb")) != r["sha256"]["rgb"]:
                raise SystemExit(f"{key}: RGB file differs from cleargrasp_manifest.json")
            fr = cg.load_frame(data_root, r)
            m = cv2.imread(mask_file, cv2.IMREAD_UNCHANGED)
            if m is None or m.ndim != 2 or m.shape != fr["mask"].shape:
                raise SystemExit(f"missing or wrongly sized mask: {mask_file}")
            return fr, m > 0

        yield dict(key=key, group=f"{r['split']}/{r['camera']}", cluster=key, load=load)


def transcg_frames(data_roots):
    mask_dir = os.path.join(ROOT, "masks", PRED_MASKS["transcg"])
    for r in json.load(open(os.path.join(ROOT, "manifest.json"))):
        key = f"{r['scene']}_{r['idx']}_{r['cam']}"

        def load(r=r):
            fr = transcg_metric.load_frame(data_roots, r["scene"], r["idx"], r["cam"])
            return fr, load_mask(mask_dir, r, fr["mask"].shape)

        yield dict(key=key, group=CAMS[r["cam"]], cluster=f"scene{r['scene']}", load=load)


class DepthPro:
    def __init__(self, device):
        from secure_models import retired_inference
        retired_inference()
        import torch, transformers
        from transformers import AutoImageProcessor, DepthProForDepthEstimation
        if device == "cuda" and not torch.cuda.is_available():
            raise SystemExit("--device cuda but PyTorch sees no GPU")
        self.torch, self.device = torch, device
        self.processor = AutoImageProcessor.from_pretrained(MODEL)
        self.model = DepthProForDepthEstimation.from_pretrained(MODEL).to(device).eval()
        self.identity = dict(model=MODEL, revision=getattr(self.model.config, "_commit_hash", None),
                             torch=torch.__version__, transformers=transformers.__version__, device=device)

    def __call__(self, rgb):
        inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            out = self.model(**inputs)
        post = self.processor.post_process_depth_estimation(out, target_sizes=[rgb.shape[:2]])[0]
        focal = post.get("focal_length")
        return post["predicted_depth"].float().cpu().numpy().astype(np.float32), None if focal is None else float(focal)


def score(frame, priors, fr, pred_mask):
    """All rows for one frame."""
    gt, sen, gt_mask = fr["gt"], fr["sen"], fr["mask"]
    region = gt_mask & (gt > 0)
    rows = []

    def add(prior, mask_name, method, depth):
        m = metrics(depth, gt, region)
        if m is None:
            if method == "sensor":          # a sensor with no reading on the glass is a real outcome
                return
            raise SystemExit(f"{frame['key']} {prior} {method}: no scorable glass pixels")
        rows.append(dict(key=frame["key"], group=frame["group"], cluster=frame["cluster"], prior=prior, mask=mask_name,
                         method=method, cov=float(np.isfinite(depth[region]).mean()), **m))

    add("none", "none", "sensor", np.where(valid_mask(sen), sen, np.nan))
    add("DepthPro", "none", "prior_raw", priors["DepthPro"])
    for prior, depth in priors.items():
        for mask_name, mask in (("pred", pred_mask), ("ref", gt_mask)):
            res, params = run_methods(depth, sen, mask, "depth")
            patch = run_patchwise(depth, sen, mask, "depth", patch=96)
            if res is None or patch is None:
                raise SystemExit(f"{frame['key']}: too few trusted pixels to fit; no frame is skipped silently")
            add(prior, mask_name, "prior_aligned", apply_affine(depth, params["D"], "depth"))
            for method in ("C", "C2", "D"):
                add(prior, mask_name, method, res[method])
            add(prior, mask_name, "E", patch["E"])
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["cleargrasp", "transcg"])
    ap.add_argument("--data-root", required=True, nargs="+")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--keys", help="comma separated frame keys, for tests; results go to <dataset>_subset.csv")
    a = ap.parse_args()
    frames = list(cleargrasp_frames(a.data_root[0]) if a.dataset == "cleargrasp" else transcg_frames(a.data_root))
    name = a.dataset
    if a.keys:
        wanted = a.keys.split(",")
        frames = [f for f in frames if f["key"] in wanted]
        if len(frames) != len(wanted):
            raise SystemExit("unknown frame key in --keys")
        name += "_subset"
    out_dir = os.path.join(ROOT, "results", "depthpro")
    out = os.path.join(out_dir, f"{name}.csv")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; results are not overwritten")
    da3 = {f["key"]: os.path.join(a.cache_dir, "DA3MONO-LARGE", f"{f['key']}_s1.0.npy") for f in frames}
    missing = [p for p in da3.values() if not os.path.isfile(p)]
    if missing:
        raise SystemExit(f"{len(missing)} DA3 predictions missing, e.g. {missing[0]}")
    cache = os.path.join(a.cache_dir, "DepthPro")
    os.makedirs(cache, exist_ok=True)

    model, rows, inputs = None, [], {}
    for n, frame in enumerate(frames, 1):
        t0 = time.time()
        fr, pred_mask = frame["load"]()
        path = os.path.join(cache, f"{frame['key']}.npy")
        meta = path[:-4] + ".json"
        if not (os.path.isfile(path) and os.path.isfile(meta)):
            model = model or DepthPro(a.device)
            depth, focal = model(fr["rgb"])
            if depth.shape != fr["sen"].shape or not (np.isfinite(depth).all() and (depth > 0).all()):
                raise SystemExit(f"{frame['key']}: Depth Pro output is the wrong size or not finite and positive")
            np.save(path + ".tmp.npy", depth)
            os.replace(path + ".tmp.npy", path)                       # no half-written cache files
            with open(meta, "w") as f:
                json.dump(dict(model.identity, focal_length_px=focal, npy_sha256=sha(path)), f)
        info = json.load(open(meta))
        if sha(path) != info["npy_sha256"]:
            raise SystemExit(f"{path} does not match its recorded hash; delete it and rerun")
        priors = dict(DepthPro=np.load(path), DA3=np.load(da3[frame["key"]]))
        rows += score(frame, priors, fr, pred_mask)
        inputs[frame["key"]] = dict(depthpro=info, da3_sha256=sha(da3[frame["key"]]))
        print(f"[{n}/{len(frames)}] {frame['key']} {time.time() - t0:.1f}s", flush=True)

    table = pd.DataFrame(rows)
    table.insert(0, "dataset", a.dataset)
    os.makedirs(out_dir, exist_ok=True)
    table.to_csv(out, index=False)
    code = os.path.dirname(os.path.abspath(__file__))
    with open(out[:-4] + ".identity.json", "w") as f:
        json.dump(dict(dataset=a.dataset, n_frames=len(frames), csv_sha256=sha(out), pred_mask=PRED_MASKS[a.dataset],
                       python=platform.python_version(), numpy=np.__version__,
                       code_sha256={c: sha(os.path.join(code, c)) for c in
                                    ("44_depthpro.py", "align.py", "common.py", "cleargrasp_data.py", "maskio.py",
                                     "transcg_metric.py")}, inputs=inputs), f, indent=1)

    shown = table[table["mask"].isin(["pred", "none"])]
    print("\nMean glass MAE in cm (predicted masks)")
    print((shown.pivot_table(index=["prior", "method"], columns="group", values="mae") * 100).round(2).to_string())
    print(f"\nwrote {out}: {len(table)} rows")


if __name__ == "__main__":
    main()
