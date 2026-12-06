#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; source scripts/env.sh
python -m nanolm.prepare --golf-shards 1 --dest data/golf
printf '[prepare] one FineWeb training shard + validation shard + tokenizer ready\n'
