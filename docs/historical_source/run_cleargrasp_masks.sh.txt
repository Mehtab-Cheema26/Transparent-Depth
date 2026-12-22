#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source "$HOME/CSC478-Transparent-Depth/venv/bin/activate"
DATA_ROOT="${1:-$ROOT/data_cleargrasp}"
mkdir -p results/cleargrasp_launch
LOG="results/cleargrasp_launch/run_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
STATUS="results/cleargrasp_launch/status.txt"
exec > >(tee -a "$LOG") 2>&1
STAGE="environment check"
trap 'printf "FAILED: %s (exit %s)\nLog: %s\n" "$STAGE" "$?" "$LOG" > "$STATUS"' ERR
stage() {
  STAGE="$1"
  printf 'RUNNING: %s\nLog: %s\n' "$STAGE" "$LOG" > "$STATUS"
  printf '\n[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$STAGE"
}
stage "CUDA and frozen environment check"
python - <<'PY'
import torch, transformers
assert torch.__version__ == '2.8.0+cu126', torch.__version__
assert transformers.__version__ == '4.57.1', transformers.__version__
assert torch.cuda.is_available(), 'CUDA unavailable'
print('GPU:', torch.cuda.get_device_name(0), flush=True)
print('CUDA test:', (torch.ones(2, device='cuda') + 1).tolist(), flush=True)
PY
stage "acquire or reuse verified ClearGrasp data"
python -u code/30_acquire_cleargrasp.py --data-root "$DATA_ROOT"
stage "verify all 286 frame inputs"
python -u code/29_cleargrasp_masks.py --data-root "$DATA_ROOT" --check-data
stage "check or fill frozen segmentation model caches"
python -u code/33_cache_mask_models.py
stage "two-frame inference check with frozen settings"
python -u code/29_cleargrasp_masks.py --data-root "$DATA_ROOT" --limit 2
stage "generate and score all 286 masks"
python -u code/29_cleargrasp_masks.py --data-root "$DATA_ROOT"
stage "package masks and scores"
tar -czf results/cleargrasp_masks_handoff.tar.gz \
  masks/cleargrasp_glass_dilate3 \
  results/predicted_masks/cleargrasp_glass_dilate3
sha256sum results/cleargrasp_masks_handoff.tar.gz
printf 'COMPLETE: all 286 masks and scores are ready\nPackage: results/cleargrasp_masks_handoff.tar.gz\nLog: %s\n' "$LOG" > "$STATUS"
cat "$STATUS"
