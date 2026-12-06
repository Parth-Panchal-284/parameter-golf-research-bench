#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEP_ROOT="$ROOT/../_deps"
UP="$DEP_ROOT/DeepDataMiningLearning"
PIN="$ROOT/references/upstream_commit.txt"
mkdir -p "$DEP_ROOT"

if [[ ! -d "$UP/.git" ]]; then
  echo "[bootstrap] cloning upstream -> $UP"
  git clone https://github.com/lkk688/DeepDataMiningLearning.git "$UP"
fi

COMMIT="$(tr -d '[:space:]' < "$PIN")"
echo "[bootstrap] pinned upstream: $COMMIT"
git -C "$UP" fetch origin "$COMMIT" || true
git -C "$UP" checkout --detach "$COMMIT"
git -C "$UP" reset --hard "$COMMIT"
git -C "$UP" clean -fd

python "$ROOT/scripts/apply_alt_local_patch.py"

git -C "$UP" diff -- \
  DeepDataMiningLearning/llm/nanolm/config.py \
  DeepDataMiningLearning/llm/nanolm/models/gpt.py \
  DeepDataMiningLearning/llm/nanolm/tests/test_nanolm.py \
  > "$ROOT/references/alt_local_patch.diff"

echo "[bootstrap] patch diff -> references/alt_local_patch.diff"
echo "[bootstrap] nanolm -> $UP/DeepDataMiningLearning/llm/nanolm"
