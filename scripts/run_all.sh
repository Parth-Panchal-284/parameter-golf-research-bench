#!/usr/bin/env bash
set -euo pipefail
MODE="${1:-screen}"
case "$MODE" in
  screen) bash scripts/run_01_screen.sh ;;
  core) bash scripts/run_02_final_core.sh && bash scripts/run_03_compress.sh core ;;
  alt) bash scripts/run_02_final_alt.sh && bash scripts/run_03_compress.sh alt ;;
  *) echo "usage: bash scripts/run_all.sh [screen|core|alt]" >&2; exit 2 ;;
esac
bash scripts/capture_environment.sh
