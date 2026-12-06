#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; source scripts/env.sh
python scripts/check_env.py
python scripts/validate_project.py
python -m pytest "$ROOT/../_deps/DeepDataMiningLearning/DeepDataMiningLearning/llm/nanolm/tests/test_nanolm.py" -q
python - <<'PY'
from nanolm.config import ModelConfig
from nanolm.models import build_model
import torch
cfg = ModelConfig(vocab_size=97, dim=32, n_layers=4, n_heads=4, max_seq_len=64,
                  alt_local_window=8)
m = build_model(cfg).eval()
assert [b.attn.local_window for b in m.blocks] == [8, 0, 8, 0]
y = m(torch.randint(0, 97, (2, 24)))
print("custom feature smoke:", tuple(y.shape))
PY
echo "[smoke] success"
