#!/usr/bin/env python3
from pathlib import Path
from nanolm.sweep import plan
from nanolm.config import load_config

ROOT = Path(__file__).resolve().parents[1]
for p in sorted((ROOT / "configs" / "sweeps").glob("*.yaml")):
    info, jobs = plan(str(p))
    assert jobs
    print("[validate]", p.relative_to(ROOT), "jobs=", len(jobs), "root=", info["root"])

for p in sorted((ROOT / "configs" / "final").glob("*.yaml")):
    cfg = load_config(p)
    assert cfg.train.max_steps <= 2500
    assert cfg.eval.final_eval_tokens == 2097152
    assert cfg.export.budget_mb == 6.5
    print("[validate]", p.relative_to(ROOT), cfg.name)

# The new key must be typed and present in the patched upstream model config.
cfg = load_config(None, ["model.alt_local_window=8"])
assert cfg.model.alt_local_window == 8
print("[validate] custom key model.alt_local_window OK")
