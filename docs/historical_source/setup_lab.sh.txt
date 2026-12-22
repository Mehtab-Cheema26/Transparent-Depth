#!/bin/bash
# Fresh Python 3.12 Linux/CUDA environment only. Reuse an existing verified venv instead.
set -euo pipefail
PROJECT="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT"
ENV_DIR="${1:-venv}"
PYTHON_BIN="${PYTHON_BIN:-python3.12}"
ANCHOR_DIR="$PROJECT/third_party/AnchorD"
ANCHOR_COMMIT=040d835d9b2e78e6778cb71d90ec3d296033874c
if [ -e "$ENV_DIR" ]; then
  echo "Existing environment: $ENV_DIR. Activate and verify it; this script will not replace it."
  exit 1
fi
"$PYTHON_BIN" -c 'import sys; assert sys.version_info[:2] == (3, 12), "Use the recorded Python 3.12 environment"'
if [ -e "$ANCHOR_DIR" ]; then
  [ "$(git -C "$ANCHOR_DIR" rev-parse HEAD)" = "$ANCHOR_COMMIT" ] || { echo 'AnchorD revision differs; preserve it and use a separate checkout.'; exit 1; }
  [ -z "$(git -C "$ANCHOR_DIR" status --porcelain)" ] || { echo 'AnchorD has local changes; preserve them.'; exit 1; }
else
  mkdir -p "$PROJECT/third_party"
  git clone --no-checkout https://github.com/robot-learning-freiburg/AnchorD.git "$ANCHOR_DIR"
  git -C "$ANCHOR_DIR" checkout --detach "$ANCHOR_COMMIT"
fi
"$PYTHON_BIN" -m venv "$ENV_DIR"
source "$ENV_DIR/bin/activate"
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-lab.txt -e "$ANCHOR_DIR[rgb]"
python -m pip check
JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false python -c 'import jax,torch; print("JAX:",jax.devices()); print("PyTorch CUDA:",torch.cuda.is_available())'
echo 'Installation finished. Re-run the recorded GPU controls before collecting results; see REPRODUCING.md.'
