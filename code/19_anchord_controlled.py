"""AnchorD F and G with explicit per-frame, per-seed random state. Resumable. A-E are deterministic and not rerun.
Usage: python 19_anchord_controlled.py --out NAME --seeds 0,1 --conditions F G:oracle G:gdino_sam2_glass_dilate3
       [--frames LIST.json] [--data-root DIR] [--cache-dir DIR] [--device cuda] [--scale 1.0]
Writes results/anchord_controlled/NAME/: identity.json (everything a resume must match), rows.jsonl, runlog.jsonl.
Mono depth is only READ from the cache, so every run uses the same DA3 predictions. Scoring uses ground-truth glass."""
import argparse, inspect,json, os, platform, re, subprocess, sys, time
os.environ["JAX_ENABLE_X64"] = "true"; os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
from importlib import metadata
import cv2, numpy as np
import common
from common import ROOT, load_frame, metrics
from maskio import check_all_present, load_mask, mask_scores
import anchord_control as ac

CODE = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", required=True, help="comma separated repeat seeds, e.g. 0,1")
    p.add_argument("--conditions", nargs="+", required=True)
    p.add_argument("--frames", default=os.path.join(ROOT, "manifest.json"))
    p.add_argument("--mask-root", default=os.path.join(ROOT, "masks"))
    p.add_argument("--data-root", nargs="+", help="folder(s) containing sceneN/ directories")
    p.add_argument("--cache-dir", default=os.path.join(ROOT, "cache"))
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--reverse-frames", action="store_true")
    p.add_argument("--reverse-methods", action="store_true")
    p.add_argument("--stop-after", type=int, default=0, help="stop after N new units (simulates an interrupted run)")
    p.add_argument("--save-depth", action="store_true", help="keep full predicted depth arrays (control checks only)")
    p.add_argument("--uncontrolled", action="store_true",
                   help="diagnostic only: leave AnchorD's random state alone, as 05_run_all_da3.py did")
    a = p.parse_args()
    a.seeds = [int(s) for s in a.seeds.split(",")]
    if len(set(a.seeds)) != len(a.seeds) or len(set(a.conditions)) != len(a.conditions):
        p.error("seeds and conditions must not repeat")
    return a


def package_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def anchord_identity(module):
    src = os.path.dirname(os.path.abspath(module.__file__))
    files = {f: ac.digest_file(os.path.join(src, f)) for f in sorted(os.listdir(src)) if f.endswith(".py")}

    def git(*args):
        r = subprocess.run(["git", "-C", src, *args], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None

    return dict(commit=git("rev-parse", "HEAD"), local_changes=git("status", "--porcelain", "--", "."), source_sha256=files)


def solver_identity(solver):
    names = ("height", "width", "patch_size", "sensor_cost_weight", "mde_cost_weight", "slope_cost_weight",
             "huber_delta_unary", "huber_delta_slope", "patch_slope_multiplier", "gaussian_sigma")
    sig = inspect.signature(type(solver.analyzed_problem).solve)
    defaults = {k: re.sub(r"0x[0-9a-fA-F]+", "0x?", repr(v.default)) for k, v in sig.parameters.items()
                if v.default is not inspect.Parameter.empty}
    return dict(anchord={n: getattr(solver, n) for n in names}, jaxls_solve_defaults=defaults)


def main():
    a = parse_args()
    if a.data_root:
        common.DATA_DIRS[:] = [os.path.abspath(d) for d in a.data_root]
    with open(a.frames) as f:
        frames = [{k: int(r[k]) for k in ("scene", "idx", "cam")} for r in json.load(f)]
    parsed = {c: ac.parse_condition(c) for c in a.conditions}
    for _, name in parsed.values():
        if name and name != "oracle":
            check_all_present(os.path.join(a.mask_root, name), frames)

    key_of = lambda r: f"{r['scene']}_{r['idx']}_{r['cam']}"
    cache = {key_of(r): os.path.join(a.cache_dir, "DA3MONO-LARGE", f"{key_of(r)}_s{a.scale}.npy") for r in frames}
    absent = sorted({r["scene"] for r in frames
                     if not any(os.path.isdir(os.path.join(d, f"scene{r['scene']}")) for d in common.DATA_DIRS)})
    if absent:
        raise SystemExit(f"scene folders not found for {absent}. Searched: {common.DATA_DIRS}. "
                         "--data-root must be the folder(s) that directly contain sceneN/.")
    missing = [p for p in cache.values() if not os.path.isfile(p)]
    if missing:
        raise SystemExit(f"{len(missing)}/{len(frames)} cached DA3 predictions missing, e.g. {missing[0]}. "
                         "Point --cache-dir at the cache of the earlier run; this script never creates new ones.")

    inputs = {}
    for r in frames:
        base = os.path.join(common.scene_dir(r["scene"]), str(r["idx"]))
        d = dict(da3_cache=ac.digest_file(cache[key_of(r)]))
        for n in (f"depth{r['cam']}.png", f"depth{r['cam']}-gt.png", f"depth{r['cam']}-gt-mask.png"):
            d[n] = ac.digest_file(os.path.join(base, n))
        for _, name in parsed.values():
            if name and name != "oracle":
                d[f"mask:{name}"] = ac.digest_file(os.path.join(a.mask_root, name, f"{key_of(r)}.png"))
        inputs[key_of(r)] = d

    from secure_models import retired_inference
    retired_inference()
    import jax, anchord
    import anchord.anchord as anchord_module
    from anchord import AnchorD

    # record the initial scale and bias AnchorD draws for each call
    drawn = {}
    original_sample = anchord_module.compute_s_b_sampled

    def recording_sample(*args, **kwargs):
        s, b = original_sample(*args, **kwargs)
        drawn.update(s=s, b=b)
        return s, b

    anchord_module.compute_s_b_sampled = recording_sample

    first = load_frame(**frames[0])
    H, W = first["sen"].shape
    if a.scale != 1:
        H, W = cv2.resize(first["sen"], None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_NEAREST).shape
    solver = AnchorD(width=W, height=H, mde_device=a.device)
    platform_name = jax.devices()[0].platform
    if a.device == "cuda" and platform_name != "gpu":
        raise SystemExit(f"--device cuda but JAX is on {platform_name}")

    identity = dict(
        frames_sha256=ac.digest_json(sorted(frames, key=key_of)), n_frames=len(frames), seeds=sorted(a.seeds),
        conditions=sorted(a.conditions), scale=a.scale, uncontrolled=a.uncontrolled, inputs_sha256=ac.digest_json(inputs),
        code_sha256={n: ac.digest_file(os.path.join(CODE, n)) for n in
                     ("19_anchord_controlled.py", "anchord_control.py", "common.py", "maskio.py")},
        anchord=anchord_identity(anchord), solver=solver_identity(solver),
        versions=dict(python=platform.python_version(), numpy=np.__version__,
                      **{n: package_version(n) for n in ("jax", "jaxlib", "jaxls", "jaxlie", "jax_dataclasses")}),
        device=dict(platform=platform_name, kind=jax.devices()[0].device_kind, xla_flags=os.environ.get("XLA_FLAGS", "")),
        key_rule="fold_in(fold_in(fold_in(PRNGKey(seed), scene), idx), cam); same for every method and mask")
    identity = json.loads(json.dumps(identity))

    out = os.path.join(ROOT, "results", "anchord_controlled", a.out)
    os.makedirs(out, exist_ok=True)
    ledger = os.path.join(out, "rows.jsonl")
    rows = ac.read_ledger(ledger)
    ac.check_identity(os.path.join(out, "identity.json"), identity, bool(rows))
    with open(os.path.join(out, "inputs.json"), "w") as f:
        json.dump(inputs, f, indent=1)
    done = {ac.unit_id(r) for r in rows}
    units = ac.plan_units(frames, a.seeds, a.conditions, a.reverse_frames, a.reverse_methods)
    todo = [u for u in units if (u[0]["scene"], u[0]["idx"], u[0]["cam"], u[1], u[2]) not in done]
    ac.append_row(os.path.join(out, "runlog.jsonl"), dict(
        event="start", argv=sys.argv[1:], already_done=len(done), to_do=len(todo), time=time.strftime("%Y-%m-%d %H:%M:%S")))
    print(f"{len(done)} units already done, {len(todo)} to run -> {out}", flush=True)

    rs = lambda x, interp: x if a.scale == 1 else cv2.resize(x, None, fx=a.scale, fy=a.scale, interpolation=interp)
    shrink = lambda m: rs(m.astype(np.uint8), cv2.INTER_NEAREST) > 0
    loaded = {}
    new = 0
    for frame, seed, condition in todo:
        if a.stop_after and new >= a.stop_after:
            print(f"stopping after {new} units as requested", flush=True)
            break
        k = key_of(frame)
        if loaded.get("k") != k:
            fr = load_frame(**frame)
            loaded = dict(k=k, fr=fr, sen=rs(fr["sen"], cv2.INTER_NEAREST), gt=rs(fr["gt"], cv2.INTER_NEAREST),
                          gt_mask=shrink(fr["mask"]), mde=np.load(cache[k]))
        method, name = parsed[condition]
        if name is None:
            mask = None
        elif name == "oracle":
            mask = loaded["gt_mask"]
        else:
            mask = shrink(load_mask(os.path.join(a.mask_root, name), frame, loaded["fr"]["mask"].shape))
        sensor = ac.sensor_input(loaded["sen"], mask)
        key = ac.frame_key(seed, **frame)
        drawn.clear()
        t0 = time.time()
        try:
            if a.uncontrolled:
                depth = np.asarray(solver.predict(mde_depth=loaded["mde"], sensor_depth=sensor))
            else:
                depth = ac.predict_with_key(solver, key, loaded["mde"], sensor)
            seconds = time.time() - t0
            if not drawn:
                raise RuntimeError("AnchorD's sampling function was not called; cannot record its initial state")
            mt = metrics(depth, loaded["gt"], loaded["gt_mask"] & (loaded["gt"] > 0))
            if mt is None:
                raise RuntimeError(f"{k}: no scorable glass pixels")
        except Exception as e:
            # recorded, then the run stops: a unit is never skipped silently, and a resume retries it
            ac.append_row(os.path.join(out, "failures.jsonl"), dict(
                **frame, seed=seed, condition=condition, error=f"{type(e).__name__}: {e}",
                time=time.strftime("%Y-%m-%d %H:%M:%S")))
            raise
        row = dict(**frame, seed=seed, condition=condition, method=method, mask_name=name,
                   key=None if a.uncontrolled else ac.key_words(key), init_s=drawn["s"], init_b=drawn["b"],
                   mask_pixels=0 if mask is None else int(mask.sum()), valid_sensor_pixels=int(np.isfinite(sensor).sum()),
                   **ac.describe_input("sensor", sensor), **ac.describe_input("mde", loaded["mde"]),
                   **(mask_scores(mask, loaded["gt_mask"]) if mask is not None else {}),
                   cov=float(np.isfinite(depth[loaded["gt_mask"] & (loaded["gt"] > 0)]).mean()), **mt, seconds=seconds)
        if a.save_depth:
            os.makedirs(os.path.join(out, "depth"), exist_ok=True)
            np.savez_compressed(os.path.join(out, "depth", f"{k}_seed{seed}_{condition.replace(':', '-')}.npz"), depth=depth)
        ac.append_row(ledger, row)
        new += 1
        print(f"[{new}/{len(todo)}] {k} seed={seed} {condition} mae={row['mae'] * 100:.3f}cm {seconds:.1f}s", flush=True)

    rows = ac.read_ledger(ledger)
    complete = len(rows) == len(units)
    if complete:
        import pandas as pd
        pd.DataFrame(rows).sort_values(["seed", "scene", "idx", "cam", "condition"]).to_csv(os.path.join(out, "rows.csv"), index=False)
    print(f"{len(rows)}/{len(units)} units finished" + (" (complete)" if complete else ""), flush=True)


if __name__ == "__main__":
    main()
