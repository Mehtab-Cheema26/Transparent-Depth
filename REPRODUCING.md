# Current offline checks

New inference uses the [supported runtime](SECURITY.md). The historical GPU
commands and version freezes further below are archival context and must not
be used to install or run the affected environment. Model/AnchorD inference
entry points now reject those runs. Offline verification checks preserved
source text against the original receipts; numerical results are unchanged.

Run these from the repository root with the project dependencies installed:

```bash
python code/46_verify_background.py
python code/47_verify_corrected_timing.py
python code/43_verify_transcg_metric_results.py
python code/37_verify_cleargrasp_depth.py
```

These commands verify background statistics, corrected timing, corrected
TransCG results and ClearGrasp depth evidence without neural inference or
overwriting archived receipts. NumPy/pandas support background statistics;
the timing verifier additionally uses the project OpenCV helpers.
Depth Pro tables regenerate with `python code/45_analyze_depthpro.py`, which
rewrites its own summary files; preserve originals before regeneration.
No Depth Pro/AnchorD experiment is included.

See [scientific figures](reports/final_report/README.md),
[background scope](results/background_analysis_v1/README.md),
[timing instructions](docs/running/TIMING.md) and [submission checks](README.md).

---

The earlier verification guide follows. References to legacy results remain
historical and do not supersede current corrected findings.

# Verify and reproduce the saved project

**December 7 corrected supplement:** run `python code/43_verify_transcg_metric_results.py` to verify the [completed corrected L515 metadata and statistical analysis](results/transcg_metric_l515_v1/README.md) without a GPU, raw data or model weights. The [launch guide](docs/running/CORRECTED_DEPTH.md) distinguishes full-array lab review from metadata verification. Historical L515 records below are preserved, not silently rescaled or overwritten.

**Depth units:** divide both released sensor and reference PNG values by 1,000 for D435 and 4,000 for L515, using `code/transcg_metric.py`. Historical `common.py` uses the wrong L515 divisor. The [corrected L515 records](results/transcg_metric_l515_v1/README.md) supersede the old physical-depth claims; preserve original recorded outputs rather than relabeling them.

The completed core and December 5 supplements can be checked locally without raw RGB-D files or pretrained weights. New inference needs lab data, fingerprinted priors and a coordinated GPU. Preserve experiment identities and original outputs. All 152 freshly generated diagnostic priors matched the historical cache hashes; this does not certify a new environment for historical AnchorD reruns.

## CPU checks

Python with NumPy, SciPy, pandas, OpenCV, Pillow, Matplotlib and JAX 0.7.1/jaxlib 0.7.1 is sufficient for the offline checks. A recorded Linux GPU environment is in [lab_pip_freeze.txt](results/anchord_pilot_v1/lab_pip_freeze.txt); it is evidence, not a portable Windows installation command.

```bash
python code/23_verify_project.py
python code/35_verify_supplement.py
python code/37_verify_cleargrasp_depth.py
python -m unittest discover -s code -p test_acquire_transcg.py -v
python -m unittest discover -s code -p test_expansion.py -v
python -m unittest discover -s code -p test_overnight.py -v
python -m unittest discover -s code -p test_mask_diagnostics.py -v
python code/test_stats.py
python code/test_anchord_control.py
python code/test_anchord_analysis.py
python -m unittest discover -s code -p test_cleargrasp_masks.py -v
python -m unittest discover -s code -p test_final_checks.py -v
python -m unittest discover -s code -p test_cleargrasp_analysis.py -v
python -m unittest discover -s code -p test_transcg_metric.py -v
```

The first four unittest suites contain 41 tests. The three scripts exercise additional numerical/control assertions; the newer mask/prior suites check the supplementary code. The shell tests use Bash (Git Bash on Windows). The obsolete uncontrolled single-frame integration demo has been removed; the retained offline tests use synthetic inputs or saved records.

`35_verify_supplement.py` needs only NumPy and Pillow. It checks all 286 mask PNGs, their input/model/source identities, score arithmetic and split summaries; the 152 prior receipts and historical hash matches; and all timing rows and summary arithmetic. `23_verify_project.py` includes this supplement in the combined check. These verify saved records, not fresh inference or independent pixel rescoring. They read original results without changing them; `--out NEW_JSON_PATH` can save a new receipt.

`37_verify_cleargrasp_depth.py` checks the 4,290 ClearGrasp AnchorD calls, all frame/seed identities, source/input hashes, published mask identities, matching scoring support, empty-mask numerical differences and 4,004 simple-method rows. It regenerates and compares all five numerical analysis CSVs in a temporary directory. It does not rerun the GPU or declare the archived failed per-pixel controls passed. The combined verifier also includes this check.

To inspect regenerated ClearGrasp summaries separately, use a new output folder:

```bash
python code/36_analyze_cleargrasp.py --out results/cleargrasp_analysis_review
```

The default command without `--out` rewrites the published derived summaries. Preserve the original inference ledgers, masks and identity files. Text source fingerprints accept only known LF/CRLF checkout variants; numerical result files keep their original bytes.

## Report and figures

The paper is maintained and submitted separately. Its LaTeX sources and
report-only checker are excluded from this repository. The experiment code,
result records, analysis verification and scientific figures remain available.
See [the figure guide](reports/final_report/README.md) for the report artwork
and the final-submission notes in [README.md](README.md).

## Rebuild the controlled analysis without changing evidence

Copy `results/anchord_pilot_v1/` to a new local directory, for example `results/anchord_controlled/review_copy/`. The analysis script writes `analysis.md` and `paired.csv`, so keep the committed originals intact.

```bash
python code/21_analyze_anchord_pilot.py \
  --run results/anchord_controlled/review_copy \
  --d-results oracle=results/anchord_pilot_v1/d_results/all_oracle.csv \
  gdino_sam2_glass_dilate3=results/lab_predicted/all_gdino_sam2_glass_dilate3.csv \
  gdino_sam2_glass=results/lab_predicted/all_gdino_sam2_glass.csv
```

The existing provenance record must accompany the copy. The script rejects nonfinite metrics and omits D files that do not match their verified file hashes and run inputs. The legacy oracle schema exception is disclosed in [the protocol](https://github.com/Mehtab-Cheema26/CSC478-Transparent-Depth/blob/e2be214e312885d5d0e3cefac657164cba0f17db/controls/anchord_pilot_v1/PROTOCOL.md): it compares reproduced MAE, scored-pixel count, coverage and reference-mask area because that old file has no mask columns.

Obsolete supplementary plots and preliminary review outputs are excluded from the current tree. L515 physical-depth claims must use the corrected records linked above; original experiment ledgers and required control evidence remain preserved.

## Reuse the lab assets

Known lab project layouts have included `~/csc478` for the depth work and `~/CSC478-Transparent-Depth` / `~/CSC478-Expansion` for the mask work. These names do not establish that the same user account has both datasets and caches. Check the actual machine and paths before running anything.

The controlled depth runner requires:

- Original 152-frame raw sensor depth, reference depth, reference mask and RGB files.
- The original `cache/DA3MONO-LARGE/<scene>_<idx>_<cam>_s1.0.npy` priors.
- Frozen predicted masks already in this repository.
- AnchorD commit `040d835d9b2e78e6778cb71d90ec3d296033874c`, with the passed environment and solver settings.
- `XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0"`, JAX x64, and one active writer per output directory.

Historical caches without the `_s1.0` naming convention must not be silently relabelled or substituted for a run's fingerprinted priors. The original cache-generation shortcut has been retired. The current F/G runner never generates missing cache files. A new cache or software environment requires a new identity and control checks.

## Corrected qualitative examples

Corrected-unit depth panels and calibrated point-cloud illustrations are
available in [the qualitative results](results/qualitative_corrected_v1/README.md).
They use fixed diagnostic inputs and are not a robotic manipulation benchmark.
Full arrays remain on the lab. Do not run the historical shared decoder to
create new L515 metric geometry: use the corrected camera-specific input loader.
The [corrected depth guide](docs/running/CORRECTED_DEPTH.md) covers the smoke gate and pilot.

## Fresh environments

Prefer reusing the verified environment. `setup_lab.sh` is for a **new** Python 3.12 Linux/CUDA environment and refuses an existing destination. Its pinned direct requirements are a starting point for reproduction; rerun the full control checks on any newly installed environment before collecting results. Do not install a complete unrelated notebook environment from the recorded `pip freeze` merely to read CSVs.

## Historical sources and current execution

Obsolete transfer packers, uncontrolled batch/demo runners, early model
experiments and superseded plotting scripts are excluded from the current
code tree. Their historical outputs are preserved as evidence, not current
physical-depth or controlled AnchorD claims. Use the corrected runners and
analysis entry points described in this guide.

Some original sources remain necessary for recorded hash checks or are imported
by current methods. In particular, `19_anchord_controlled.py` supplies helpers
and the retained D435 experiment; `31_time_pipeline.py` and `32_check_da3_prior.py`
support verification of archived diagnostic records. Their old L515 decoding
must not be used as a new metric benchmark. Use `41_run_transcg_metric_pilot.py`
for corrected L515 inference and `44_time_metric_pipeline.py` for current timing.

## Setup and data entry points

Use [dataset acquisition](docs/running/DATA.md) for the fixed TransCG inputs,
[mask generation](#mask-generation-and-verification) for the mask entry points,
and [corrected timing](docs/running/TIMING.md) for current pipeline measurements.
All commands in these guides run from the repository root.

`code/setup_depth_checks.sh` records the original account-specific diagnostic
environment. It reuses an existing segmentation environment and is not a
portable installer. Inspect its paths before using it. `setup_lab.sh` and
`requirements-lab.txt` describe a fresh pinned environment; repeat the GPU
control checks before treating any new installation as a compatible rerun.

Recorded protocols, required source snapshots, source manifests and retained
generated reports remain unchanged.
Their old filenames and dated status statements describe their collection
context. Guides link to protocol commit permalinks where necessary so those
original references can be read in the same repository tree.

## Mask generation and verification

Mask PNGs are already included. To check raw inputs without loading models,
run from the repository root with the existing compatible environment:

```bash
python code/11_predict_masks.py --prompt glass --dilate 3 --data-root PATH_TO_TRANSCG --check-data
python code/29_cleargrasp_masks.py --data-root PATH_TO_CLEARGRASP --check-data
python code/19_diagnose_masks.py --data-root PATH_TO_TRANSCG --check-data
```

ClearGrasp acquisition is `code/30_acquire_cleargrasp.py`; inspect `--help`
before downloading. Expanded input preparation is `code/13_prepare_expansion.py`
with `--plan`, `--download` and `--verify`. Inference/orchestration entry points
are `11_predict_masks.py`, `29_cleargrasp_masks.py`, `run_expansion_masks.sh`
and `19_diagnose_masks.py`; use their argument definitions and recorded settings.
Generate new experiments only in a separate checkout/output namespace.
The frozen primary setting is prompt `glass`, box threshold 0.30, text threshold
0.25 and radius-three dilation, with the recorded DINO/SAM checkpoint revisions.
Do not retune on new scenes or alter reference masks, including attached fixtures.

`code/23_verify_project.py` verifies the historical combined record. Its printed
completion-status fields describe that older audit, not current outstanding
work. Use the current corrected checks at the top of this guide for L515,
ClearGrasp, background and timing evidence. Recorded per-pixel GPU-control
failures remain disclosed in the experiment records.
