#!/usr/bin/env bash
set -euo pipefail
MODE="${1:-}"
if [[ "$MODE" != "core" && "$MODE" != "alt" ]]; then echo "usage: bash scripts/run_03_compress.sh core|alt" >&2; exit 2; fi
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; source scripts/lib.sh
GPUS="$(physical_gpus)"; echo "[bytes] mode=$MODE physical GPU slots: $GPUS"
python scripts/compress_final_parallel.py --mode "$MODE" --gpus "$GPUS"
python scripts/analyze_compression.py --mode "$MODE"
python scripts/quant_sliding_parallel.py --mode "$MODE" --gpus "$GPUS"
python scripts/analyze_leaderboard.py --mode "$MODE"
echo "[bytes] complete -> results/final/leaderboard_row.md"
