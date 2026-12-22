#!/bin/bash
# Depth Pro comparison on the lab: ClearGrasp (286 frames), then TransCG (152 frames). Runs in the background.
# From ~/csc478:  unzip -o depthpro.zip && bash depthpro/run_depthpro.sh        later: bash depthpro/run_depthpro.sh status
# Needs the earlier ~/csc478/venv, the ClearGrasp data, the TransCG data and the DA3 predictions in ~/csc478/cache.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; LAB="$(dirname "$HERE")"
LOG="$HERE/run.log"; PIDFILE="$HERE/run.pid"
running() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }
if [ "${1:-}" = "status" ]; then
  if running; then echo "STILL RUNNING"; else echo "NOT RUNNING"; fi
  [ -f "$LOG" ] && grep -E '^(STEP|DONE|wrote)|Traceback|Error|missing|differs' "$LOG" | tail -n 8
  [ -f "$LOG" ] && tail -n 1 "$LOG"
  [ -f "$LOG" ] && grep -q '^DONE' "$LOG" && sed -n '/^Mean glass MAE/,/^wrote/p' "$LOG"
  exit 0
fi
if running; then echo "Already running. Use: bash depthpro/run_depthpro.sh status"; exit 1; fi
CG="$LAB/cleargrasp/data/cleargrasp-dataset-test-val"
[ -x "$LAB/venv/bin/python" ] || { echo "Missing $LAB/venv"; exit 1; }
[ -d "$CG/real-val" ] || { echo "Missing ClearGrasp data at $CG"; exit 1; }
mapfile -t TG < <(find "$LAB" -maxdepth 5 -type d -name 'scene[0-9]*' -printf '%h\n' 2>/dev/null | sort -u)
[ "${#TG[@]}" -gt 0 ] || { echo "No TransCG scene folders found under $LAB"; exit 1; }
echo "TransCG data: ${TG[*]}"
free_gb=$(df -Pk "$HERE" | awk 'NR==2{print int($4/1048576)}')
[ "$free_gb" -ge 5 ] || { echo "Only ${free_gb} GB free; about 5 GB is needed (model 2 GB, predictions 1.5 GB)."; exit 1; }
# A small extra environment on top of the existing one, so the verified packages are not changed.
[ -x "$HERE/venv/bin/python" ] || "$LAB/venv/bin/python" -m venv "$HERE/venv"
base=$("$LAB/venv/bin/python" -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')
mine=$("$HERE/venv/bin/python" -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')
echo "$base" > "$mine/base.pth"
if ! "$HERE/venv/bin/python" -c 'from transformers import DepthProForDepthEstimation' 2>/dev/null; then
  echo "Installing transformers with Depth Pro support..."
  "$HERE/venv/bin/python" -m pip install -q "transformers==4.57.1"
fi
"$HERE/venv/bin/python" -c 'import torch; assert torch.cuda.is_available(), "PyTorch sees no GPU"; from transformers import DepthProForDepthEstimation'
unset HF_HUB_OFFLINE || true
cd "$HERE/code"
nohup bash -c '
set -e
PY="$1"; CG="$2"; CACHE="$3"; shift 3
echo "STEP 1/2 ClearGrasp"
[ -f ../results/depthpro/cleargrasp.csv ] || "$PY" -u 44_depthpro.py --dataset cleargrasp --data-root "$CG" --cache-dir "$CACHE"
echo "STEP 2/2 TransCG"
[ -f ../results/depthpro/transcg.csv ] || "$PY" -u 44_depthpro.py --dataset transcg --data-root "$@" --cache-dir "$CACHE"
echo "DONE"
' _ "$HERE/venv/bin/python" "$CG" "$LAB/cache" "${TG[@]}" > "$LOG" 2>&1 &
echo $! > "$PIDFILE"
echo "Running. You can disconnect. Check with: bash depthpro/run_depthpro.sh status"
