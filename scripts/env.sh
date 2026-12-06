#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UP="$ROOT/../_deps/DeepDataMiningLearning/DeepDataMiningLearning/llm"
export PYTHONPATH="$UP${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export TIKTOKEN_CACHE_DIR="${TIKTOKEN_CACHE_DIR:-$HOME/.cache/tiktoken}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$TIKTOKEN_CACHE_DIR" "$HF_HOME"
