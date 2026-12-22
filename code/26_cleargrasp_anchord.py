"""AnchorD F and G on ClearGrasp, with the same per-call random-state control as 19_anchord_controlled.py (TransCG).
Usage: python 26_cleargrasp_anchord.py --out NAME --seeds 0,1,2,3,4 --conditions F [G:oracle G:empty G:<mask folder>]
       --data-root CLEARGRASP_ROOT [--cache-dir ../cache] [--mask-root ../masks] [--device cuda] [--keys K1,K2]
Writes results/cleargrasp_anchord/NAME/: identity.json, inputs.json, rows.jsonl, runlog.jsonl (resumable, like 19).
G:empty uses an all-zero mask; it exists only for control checks. Frames are identified as
scene = folder number (1 real-test/d415, 2 real-test/d435, 3 real-val/d435), idx = image number, cam = 415 or 435,
so the key rule is unchanged: fold_in(fold_in(fold_in(PRNGKey(seed), scene), idx), cam).
Scoring: reference glass pixels (dataset mask) with valid reference depth, as on TransCG."""
import argparse, importlib, json, os, platform, sys, time
os.environ["JAX_ENABLE_X64"] = "true"; os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import cleargrasp_data as cg
import cv2, numpy as np
from common import ROOT, metrics
from maskio import mask_scores
import anchord_control as ac

CODE = os.path.dirname(os.path.abspath(__file__))
FOLDER_ID = {(s, c): n for n, (s, c) in enumerate(cg.FOLDERS, 1)}
SIZE = {"d415": (480, 848), "d435": (720, 1280)}
runner19 = importlib.import_module("19_anchord_controlled")      # reuse its identity helpers; its main() is not run


def unit_frame(r):
    return dict(scene=FOLDER_ID[(r["split"], r["camera"])], idx=int(r["id"]), cam=int(r["camera"][1:]))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", required=True)
    p.add_argument("--conditions", nargs="+", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--cache-dir", default=os.path.join(ROOT, "cache"))
    p.add_argument("--mask-root", default=os.path.join(ROOT, "masks"))
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--keys", help="comma separated frame keys (control checks); default all 286")
    p.add_argument("--scale", type=float, default=1.0, help="CPU logic tests only")
    p.add_argument("--reverse-frames", action="store_true")
    p.add_argument("--reverse-methods", action="store_true")
    p.add_argument("--stop-after", type=int, default=0)
    p.add_argument("--save-depth", action="store_true")
    a = p.parse_args()
    a.seeds = [int(s) for s in a.seeds.split(",")]
    if len(set(a.seeds)) != len(a.seeds) or len(set(a.conditions)) != len(a.conditions):
        p.error("seeds and conditions must not repeat")
    for c in a.conditions:
        if c != "F":
            ac.parse_condition(c)
    return a


def main():
    a = parse_args()
    manifest = json.load(open(os.path.join(ROOT, "cleargrasp_manifest.json")))
    frames = manifest["frames"]
    if a.keys:
        wanted = a.keys.split(",")
        by_key = {cg.frame_key(r): r for r in frames}
        unknown = [k for k in wanted if k not in by_key]
        if unknown:
            raise SystemExit(f"unknown frame keys: {unknown}")
        frames = [by_key[k] for k in wanted]
    masks = [c[2:] for c in a.conditions if c.startswith("G:") and c not in ("G:oracle", "G:empty")]
    cache = {cg.frame_key(r): os.path.join(a.cache_dir, "DA3MONO-LARGE", f"{cg.frame_key(r)}_s1.0.npy") for r in frames}
    missing = [p for p in cache.values() if not os.path.isfile(p)]
    missing += [os.path.join(a.mask_root, m, cg.frame_key(r) + ".png") for m in masks for r in frames
                if not os.path.isfile(os.path.join(a.mask_root, m, cg.frame_key(r) + ".png"))]
    if missing:
        raise SystemExit(f"{len(missing)} input files missing, e.g. {missing[0]}")

    inputs = {}
    for r in frames:
        k = cg.frame_key(r)
        d = dict(da3_cache=ac.digest_file(cache[k]))
        for kind in cg.FILES:
            d[kind] = ac.digest_file(cg.file_path(a.data_root, r, kind))
            if d[kind] != r["sha256"][kind]:
                raise SystemExit(f"{k}: {kind} file differs from cleargrasp_manifest.json")
        for m in masks:
            d[f"mask:{m}"] = ac.digest_file(os.path.join(a.mask_root, m, k + ".png"))
        inputs[k] = d

    from secure_models import retired_inference
    retired_inference()
    import jax, anchord
    import anchord.anchord as anchord_module
    from anchord import AnchorD
    drawn = {}
    original_sample = anchord_module.compute_s_b_sampled

    def recording_sample(*args, **kwargs):
        s, b = original_sample(*args, **kwargs)
        drawn.update(s=s, b=b)
        return s, b

    anchord_module.compute_s_b_sampled = recording_sample
    rs = lambda x, interp: x if a.scale == 1 else cv2.resize(x, None, fx=a.scale, fy=a.scale, interpolation=interp)
    shrink = lambda m: rs(m.astype(np.uint8), cv2.INTER_NEAREST) > 0
    solvers = {}

    def solver_for(shape):
        if shape not in solvers:
            solvers[shape] = AnchorD(width=shape[1], height=shape[0], mde_device=a.device)
        return solvers[shape]

    platform_name = jax.devices()[0].platform
    if a.device == "cuda" and platform_name != "gpu":
        raise SystemExit(f"--device cuda but JAX is on {platform_name}")
    sizes = sorted({rs(np.zeros(SIZE[r["camera"]], np.float32), cv2.INTER_NEAREST).shape for r in frames})
    probe = solver_for(sizes[0])
    identity = json.loads(json.dumps(dict(
        dataset="cleargrasp", manifest_sha256=ac.digest_file(os.path.join(ROOT, "cleargrasp_manifest.json")),
        frames_sha256=ac.digest_json(sorted(cg.frame_key(r) for r in frames)), n_frames=len(frames),
        seeds=sorted(a.seeds), conditions=sorted(a.conditions), scale=a.scale, uncontrolled=False,
        inputs_sha256=ac.digest_json(inputs),
        code_sha256={n: ac.digest_file(os.path.join(CODE, n)) for n in
                     ("26_cleargrasp_anchord.py", "anchord_control.py", "cleargrasp_data.py", "common.py", "maskio.py")},
        anchord=runner19.anchord_identity(anchord),
        solver=dict(runner19.solver_identity(probe), sizes=[list(s) for s in sizes]),
        versions=dict(python=platform.python_version(), numpy=np.__version__,
                      **{n: runner19.package_version(n) for n in ("jax", "jaxlib", "jaxls", "jaxlie", "jax_dataclasses")}),
        device=dict(platform=platform_name, kind=jax.devices()[0].device_kind, xla_flags=os.environ.get("XLA_FLAGS", "")),
        key_rule="fold_in(fold_in(fold_in(PRNGKey(seed), folder number), image number), 415 or 435)")))
    identity["solver"]["anchord"].pop("height"); identity["solver"]["anchord"].pop("width")   # per size, see sizes

    out = os.path.join(ROOT, "results", "cleargrasp_anchord", a.out)
    os.makedirs(out, exist_ok=True)
    ledger = os.path.join(out, "rows.jsonl")
    rows = ac.read_ledger(ledger)
    ac.check_identity(os.path.join(out, "identity.json"), identity, bool(rows))
    with open(os.path.join(out, "inputs.json"), "w") as f:
        json.dump(inputs, f, indent=1)
    done = {ac.unit_id(r) for r in rows}
    by_frame = {tuple(unit_frame(r).values()): r for r in frames}
    units = ac.plan_units([unit_frame(r) for r in frames], a.seeds, a.conditions, a.reverse_frames, a.reverse_methods)
    todo = [u for u in units if (u[0]["scene"], u[0]["idx"], u[0]["cam"], u[1], u[2]) not in done]
    ac.append_row(os.path.join(out, "runlog.jsonl"), dict(event="start", argv=sys.argv[1:], already_done=len(done),
                                                          to_do=len(todo), time=time.strftime("%Y-%m-%d %H:%M:%S")))
    print(f"{len(done)} units already done, {len(todo)} to run -> {out}", flush=True)

    loaded, new = {}, 0
    for frame, seed, condition in todo:
        if a.stop_after and new >= a.stop_after:
            print(f"stopping after {new} units as requested", flush=True)
            break
        r = by_frame[(frame["scene"], frame["idx"], frame["cam"])]
        k = cg.frame_key(r)
        if loaded.get("k") != k:
            fr = cg.load_frame(a.data_root, r)
            loaded = dict(k=k, fr=fr, sen=rs(fr["sen"], cv2.INTER_NEAREST), gt=rs(fr["gt"], cv2.INTER_NEAREST),
                          gt_mask=shrink(fr["mask"]), mde=rs(np.load(cache[k]), cv2.INTER_NEAREST))
        method, name = ("F", None) if condition == "F" else ac.parse_condition(condition)
        if name is None:
            mask = None
        elif name == "oracle":
            mask = loaded["gt_mask"]
        elif name == "empty":
            mask = np.zeros_like(loaded["gt_mask"])
        else:
            m = cv2.imread(os.path.join(a.mask_root, name, k + ".png"), cv2.IMREAD_UNCHANGED)
            if m is None or m.ndim != 2 or m.shape != loaded["fr"]["mask"].shape:
                raise SystemExit(f"bad mask for {k} in {name}")
            mask = shrink(m > 0)
        sensor = ac.sensor_input(loaded["sen"], mask)
        key = ac.frame_key(seed, **frame)
        drawn.clear()
        t0 = time.time()
        try:
            depth = ac.predict_with_key(solver_for(sensor.shape), key, loaded["mde"], sensor)
            seconds = time.time() - t0
            if not drawn:
                raise RuntimeError("AnchorD's sampling function was not called")
            scored = loaded["gt_mask"] & (loaded["gt"] > 0)
            mt = metrics(depth, loaded["gt"], scored)
            if mt is None:
                raise RuntimeError(f"{k}: no scorable glass pixels")
        except Exception as e:
            ac.append_row(os.path.join(out, "failures.jsonl"), dict(**frame, seed=seed, condition=condition,
                          error=f"{type(e).__name__}: {e}", time=time.strftime("%Y-%m-%d %H:%M:%S")))
            raise
        row = dict(**frame, frame_key=k, seed=seed, condition=condition, method=method, mask_name=name,
                   key=ac.key_words(key), init_s=drawn["s"], init_b=drawn["b"],
                   mask_pixels=0 if mask is None else int(mask.sum()), valid_sensor_pixels=int(np.isfinite(sensor).sum()),
                   **ac.describe_input("sensor", sensor), **ac.describe_input("mde", loaded["mde"]),
                   **(mask_scores(mask, loaded["gt_mask"]) if mask is not None else {}),
                   cov=float(np.isfinite(depth[scored]).mean()), **mt, seconds=seconds)
        if a.save_depth:
            os.makedirs(os.path.join(out, "depth"), exist_ok=True)
            np.savez_compressed(os.path.join(out, "depth", f"{frame['scene']}_{frame['idx']}_{frame['cam']}_seed{seed}_"
                                                           f"{condition.replace(':', '-')}.npz"), depth=depth)
        ac.append_row(ledger, row)
        new += 1
        print(f"[{new}/{len(todo)}] {k} seed={seed} {condition} mae={row['mae'] * 100:.3f}cm {seconds:.1f}s", flush=True)

    rows = ac.read_ledger(ledger)
    print(f"{len(rows)}/{len(units)} units finished" + (" (complete)" if len(rows) == len(units) else ""), flush=True)


if __name__ == "__main__":
    main()
