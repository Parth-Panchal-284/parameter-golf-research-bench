#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; source scripts/env.sh
mkdir -p results/final
{
  echo "project_commit=$(git rev-parse HEAD 2>/dev/null || echo uncommitted)"
  echo "upstream_commit=$(cat references/upstream_commit.txt)"
  echo "upstream_dirty=$(git -C ../_deps/DeepDataMiningLearning status --porcelain | wc -l | tr -d ' ')"
  python - <<'PY'
import platform, torch, numpy, pandas, scipy, yaml
print("python=" + platform.python_version())
print("platform=" + platform.platform())
print("torch=" + torch.__version__)
print("cuda=" + str(torch.version.cuda))
print("numpy=" + numpy.__version__)
print("pandas=" + pandas.__version__)
print("scipy=" + scipy.__version__)
print("pyyaml=" + yaml.__version__)
if torch.cuda.is_available():
    print("gpu=" + torch.cuda.get_device_name(0))
PY
} | tee results/final/environment.txt
