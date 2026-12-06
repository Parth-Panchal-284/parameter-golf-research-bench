#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; source scripts/lib.sh
GPUS="$(physical_gpus)"; echo "[stack-alt] physical GPU slots: $GPUS"
args=(--sweep configs/sweeps/final_alt_loo.yaml --gpus "$GPUS")
[[ "${RECLAIM:-0}" == "1" ]] && args+=(--reclaim)
python -m nanolm.sweep "${args[@]}"
python -m nanolm.analyze outputs/nanolm/sweeps/golf_final_alt --baseline final_stack --metric val_bpb
python scripts/analyze_stack.py --mode alt
cp outputs/nanolm/sweeps/golf_final_alt/summary.csv results/final/nanolm_final_alt_summary.csv 2>/dev/null || true
cp outputs/nanolm/sweeps/golf_final_alt/summary.md results/final/nanolm_final_alt_summary.md 2>/dev/null || true
