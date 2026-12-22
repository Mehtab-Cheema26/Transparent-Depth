#!/usr/bin/env bash
# Fresh supported Python 3.12 / Linux CUDA environment; never overlays a legacy venv.
set -euo pipefail
PROJECT="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT"
ENV_DIR="${1:-venv}"
PYTHON_BIN="${PYTHON_BIN:-python3.12}"
if [ -e "$ENV_DIR" ]; then
  echo "Existing environment: $ENV_DIR. Use a new path; this script will not replace it."
  exit 1
fi
"$PYTHON_BIN" -c 'import sys; assert sys.version_info[:2] == (3, 12), "Use Python 3.12"'
"$PYTHON_BIN" -m venv "$ENV_DIR"
source "$ENV_DIR/bin/activate"
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-lab.txt
python -m pip check
PYTHONPATH="$PROJECT/code" python -c 'from secure_models import check_runtime; print(check_runtime())'
echo 'Supported inference environment ready. See SECURITY.md for model preparation and verification limits.'
