#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/env.sh"

physical_gpus() {
  if [[ -n "${NANOLM_GPUS:-}" ]]; then
    printf '%s\n' "$NANOLM_GPUS"
    return
  fi
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    echo "[runner] CUDA_VISIBLE_DEVICES is set. Avoid nested remapping:" >&2
    echo "  unset CUDA_VISIBLE_DEVICES; export NANOLM_GPUS=<physical ids>" >&2
    return 2
  fi
  python - <<'PY'
import torch
print(",".join(str(i) for i in range(torch.cuda.device_count())))
PY
}

sweep_reclaim_flag() {
  if [[ "${RECLAIM:-0}" == "1" ]]; then
    printf '%s\n' "--reclaim"
  fi
}
