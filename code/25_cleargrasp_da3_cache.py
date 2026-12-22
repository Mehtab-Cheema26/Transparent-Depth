"""DA3 Mono predictions for the ClearGrasp frames, made exactly as 05_run_all_da3.py makes them for TransCG.
Usage: python 25_cleargrasp_da3_cache.py --data-root CLEARGRASP_ROOT [--device cuda] [--cache-dir ../cache] [--limit N]
Writes CACHE/DA3MONO-LARGE/<frame key>_s1.0.npy and CACHE/DA3MONO-LARGE/cleargrasp_cache.jsonl (one hash line per
frame). Resumable: existing predictions are kept. Input files must match cleargrasp_manifest.json."""
import argparse, hashlib, json, os, time
import cleargrasp_data as cg          # sets OPENCV_IO_ENABLE_OPENEXR before cv2 loads
import cv2, numpy as np
from common import ROOT

sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cache-dir", default=os.path.join(ROOT, "cache"))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    manifest = json.load(open(os.path.join(ROOT, "cleargrasp_manifest.json")))
    frames = manifest["frames"][:a.limit or None]
    changed = [cg.frame_key(r) for r in frames if sha(cg.file_path(a.data_root, r, "rgb")) != r["sha256"]["rgb"]]
    if changed:
        raise SystemExit(f"{len(changed)} RGB files differ from the manifest, e.g. {changed[0]}")
    out = os.path.join(a.cache_dir, "DA3MONO-LARGE")
    os.makedirs(out, exist_ok=True)
    log = os.path.join(out, "cleargrasp_cache.jsonl")
    todo = [r for r in frames if not os.path.isfile(os.path.join(out, f"{cg.frame_key(r)}_s1.0.npy"))]
    print(f"{len(frames) - len(todo)} cached, {len(todo)} to make -> {out}", flush=True)
    if not todo:
        return
    from secure_models import retired_inference
    retired_inference()
    from anchord.models import get_da3
    da3 = get_da3(model="mono", device=a.device)
    for n, r in enumerate(todo, 1):
        t0 = time.time()
        rgb = cg.load_frame(a.data_root, r)["rgb"]
        H, W = rgb.shape[:2]
        mde = da3.inference([rgb], process_res=W).depth[0]                       # same call as 05_run_all_da3.py
        mde = cv2.resize(mde, (W, H), interpolation=cv2.INTER_NEAREST).astype(np.float32)
        if not np.isfinite(mde).all():
            raise SystemExit(f"{cg.frame_key(r)}: DA3 returned non-finite values")
        path = os.path.join(out, f"{cg.frame_key(r)}_s1.0.npy")
        np.save(path + ".tmp.npy", mde)
        os.replace(path + ".tmp.npy", path)                                     # no half-written cache files
        with open(log, "a") as f:
            f.write(json.dumps(dict(key=cg.frame_key(r), rgb_sha256=r["sha256"]["rgb"], npy_sha256=sha(path),
                                    shape=[H, W], device=a.device, seconds=round(time.time() - t0, 2))) + "\n")
        print(f"[{n}/{len(todo)}] {cg.frame_key(r)} {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
