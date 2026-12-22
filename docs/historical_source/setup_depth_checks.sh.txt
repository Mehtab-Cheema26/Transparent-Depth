#!/usr/bin/env bash
# Separate depth dependencies; reuse existing PyTorch read-only to stay within the home quota.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE_PYTHON="$HOME/CSC478-Transparent-Depth/venv/bin/python"
ENV_DIR="$ROOT/venv-depth-checks"
ANCHOR_DIR="$ROOT/third_party/AnchorD"
ANCHOR_COMMIT=040d835d9b2e78e6778cb71d90ec3d296033874c
mkdir -p "$ROOT/results/depth_setup_v1"
"$SOURCE_PYTHON" - <<'PY'
import sys, torch, transformers
assert sys.version_info[:2] == (3, 12), sys.version
assert torch.__version__ == '2.8.0+cu126', torch.__version__
assert transformers.__version__ == '4.57.1', transformers.__version__
PY
BEFORE="$ROOT/results/depth_setup_v1/mask_environment_before.txt"
if [ ! -f "$BEFORE" ]; then
  "$SOURCE_PYTHON" -m pip freeze > "$BEFORE"
fi
SOURCE_SITE="$("$SOURCE_PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
if [ ! -d "$ENV_DIR" ]; then
  "$SOURCE_PYTHON" -m venv "$ENV_DIR"
fi
"$ENV_DIR/bin/python" - "$ENV_DIR" "$SOURCE_SITE" <<'PY'
from pathlib import Path
import sys, sysconfig
assert Path(sys.prefix).resolve() == Path(sys.argv[1]).resolve(), sys.prefix
assert sys.version_info[:2] == (3, 12), sys.version
path = Path(sysconfig.get_paths()['purelib']) / 'existing_mask_packages.pth'
content = str(Path(sys.argv[2]).resolve()) + '\n'
if path.exists() and path.read_text() != content:
    raise SystemExit('Existing overlay points elsewhere; preserve it and investigate')
path.write_text(content)
PY
if [ ! -d "$ANCHOR_DIR" ]; then
  mkdir -p "$ROOT/third_party"
  git clone --no-checkout https://github.com/robot-learning-freiburg/AnchorD.git "$ANCHOR_DIR"
  git -C "$ANCHOR_DIR" checkout --detach "$ANCHOR_COMMIT"
fi
[ "$(git -C "$ANCHOR_DIR" rev-parse HEAD)" = "$ANCHOR_COMMIT" ]
[ -z "$(git -C "$ANCHOR_DIR" status --porcelain -- src/anchord)" ]
CONSTRAINTS="$ROOT/results/depth_setup_v1/shared_constraints.txt"
printf '%s\n' 'torch==2.8.0+cu126' 'torchvision==0.23.0+cu126' 'transformers==4.57.1' > "$CONSTRAINTS"
"$ENV_DIR/bin/python" -m pip install --no-cache-dir --no-deps \
  torchvision==0.23.0+cu126 --index-url https://download.pytorch.org/whl/cu126
"$ENV_DIR/bin/python" -m pip install --no-cache-dir -c "$CONSTRAINTS" \
  -r "$ROOT/requirements-lab.txt" -e "$ANCHOR_DIR[rgb]"
"$ENV_DIR/bin/python" -m pip check
"$SOURCE_PYTHON" -m pip freeze > "$ROOT/results/depth_setup_v1/mask_environment_after.txt"
cmp "$BEFORE" "$ROOT/results/depth_setup_v1/mask_environment_after.txt"
JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false \
XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0" \
"$ENV_DIR/bin/python" - <<'PY'
import sys, torch, torchvision, transformers, jax
from anchord.models import get_da3
from depth_anything_3.api import DepthAnything3
assert torch.__version__ == '2.8.0+cu126'
assert transformers.__version__ == '4.57.1'
assert jax.__version__ == '0.7.1'
assert torch.cuda.is_available(), 'PyTorch CUDA unavailable'
assert jax.devices()[0].platform == 'gpu', jax.devices()
print('Depth Python:', sys.executable, flush=True)
print('Torch source:', torch.__file__, flush=True)
print('GPU:', torch.cuda.get_device_name(0), flush=True)
print('CUDA:', (torch.ones(2, device='cuda') + 1).tolist(), flush=True)
print('JAX:', jax.devices(), flush=True)
print('PASS: original mask environment package versions unchanged', flush=True)
PY
printf 'READY: source "%s/bin/activate"\n' "$ENV_DIR"
