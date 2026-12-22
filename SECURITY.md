# Supported runtime and model loading

New inference uses PyTorch **2.14.1**, torchvision **0.29.1**, Transformers
**5.27.1**, huggingface-hub **2.8.0** and safetensors **0.8.0**. These versions
were checked against OSV on December 22, 2026; no advisories were returned
for those five versions. This is a dated check, not a guarantee of security.
The previously recorded PyTorch 2.8.0 and Transformers 4.57.1 environments
must not be used for new inference.
The supported requirements also override the old setuptools offered by the
PyTorch wheel index with **84.2.1**.

## Fresh environment

Use Python 3.12 and a new virtual environment. On Linux with CUDA 12.6,
`bash setup_lab.sh venv-secure` installs the supported runtime and offline
verification dependencies. It refuses to replace an existing environment.
`code/setup_depth_checks.sh` uses the same fresh setup, without old site-package overlays.

For CPU inference, including Windows:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-models.txt
python -m pip check
```

## New image inference

Preparation is the only step that downloads model files. Public official
model IDs and immutable revisions are fixed in `code/secure_models.py`.
Downloads exclude Python and pickle checkpoints. Inference requires local
safetensors weights, disables remote model code and rejects custom code
configuration. Missing weights cause an error, with no `.bin` fallback.
The runtime checks installed package versions before importing model libraries.

```bash
python code/secure_inference.py mask --prepare-models
python code/secure_inference.py mask --image /path/to/image.png --output-name mask-review

python code/secure_inference.py depth --prepare-models
python code/secure_inference.py depth --image /path/to/image.png --output-name depth-review
```

CPU is the default; use `--device cuda` when available. Models are large;
preparation needs network access and disk space, and CPU inference can be slow.
Mask output is an undilated binary PNG, using box/text thresholds 0.30/0.25.
Depth Pro output is a float32 depth array in metres. Each run gets an identity
record with model revisions, package versions, input digest and settings.
Outputs are restricted to a new `runs/NAME/` directory; existing runs are refused.
Load generated depth arrays with `numpy.load(path, allow_pickle=False)`.

## Archived experiments

Saved results, manifests, masks, protocols and environment receipts are unchanged.
Old version numbers in these records describe the experiments that produced them;
they are not installation instructions. Historical model/AnchorD inference and
timing entry points now stop before loading models. Their batch launchers are
retired. Data checks, scoring existing masks and offline evidence verification
remain available.

The pinned AnchorD `rgb` extra explicitly requires the affected PyTorch version.
The supported setup therefore does **not** install that extra or the historical
DA3/AnchorD inference stack. Re-enabling these GPU experiments requires a separate
compatibility migration and fresh numerical controls on the original datasets.
New mask/Depth Pro image inference is not certified as numerically equivalent
to the archived experiments and does not regenerate their published scores.

Original changed source files are preserved as `.txt` under
`docs/historical_source/`, with their original LF digests and commit recorded.
Offline verifiers check these inert copies against the existing result receipts;
they never execute those copies. This keeps old evidence verifiable without
claiming it was produced by the updated code. Do not execute historical source
snapshots or install archived environment freezes.

Pillow 13.0.0 has a separately reported, unpatched
[`ImageMath` crash advisory](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9).
This project does not use ImageMath, but arbitrary image decoding is not sandboxed.
Use trusted input images; this change does not claim every dependency is free of
known issues. No external checkpoint or pretrained weights are needed for the
local security tests.

```bash
python -m unittest discover -s code -p test_secure_models.py -v
python -m unittest discover -s code -p test_secure_model_roundtrip.py -v
```

Validation of this change: the 137-test regression suite passed (two mocked
shell tests required a workspace temporary directory under the Windows sandbox).
The combined project, corrected L515 and corrected timing verifiers passed
without changing result records. A tiny randomly initialized Grounding DINO
model was saved, reloaded through the supported loader and run on CPU; SAM 2
and Depth Pro postprocessing APIs were also exercised. The installed 59-package
CPU environment passed dependency compatibility checks; its advisory scan,
after updating setuptools, retains the Pillow issue described above.
Full pretrained inference and the original Linux/GPU experiments were not run.
