#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; source scripts/lib.sh
GPUS="$(physical_gpus)"
echo "[screen] physical GPU slots: $GPUS"
args=(--sweep configs/sweeps/single_ablation.yaml --gpus "$GPUS")
[[ "${RECLAIM:-0}" == "1" ]] && args+=(--reclaim)
python -m nanolm.sweep "${args[@]}"
python -m nanolm.analyze outputs/nanolm/sweeps/golf_single --baseline baseline --metric val_bpb
python scripts/analyze_screen.py
cp outputs/nanolm/sweeps/golf_single/summary.csv results/final/nanolm_single_summary.csv 2>/dev/null || true
cp outputs/nanolm/sweeps/golf_single/summary.md results/final/nanolm_single_summary.md 2>/dev/null || true
echo "[screen] complete -- inspect results/final/single_ablation_summary.csv and screen_decision.txt"
