#!/usr/bin/env python3
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RUNROOT = ROOT / "outputs/nanolm/sweeps/golf_single"
OUT = ROOT / "results/final"; FIG = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)

rows = []
for p in sorted(RUNROOT.glob("*/metrics.json")):
    m = json.loads(p.read_text())
    name = p.parent.name.rsplit("_s", 1)[0]
    seed = int(p.parent.name.rsplit("_s", 1)[1])
    rows.append({
        "name": name, "seed": seed, "val_bpb": m["val_bpb"],
        "params": m.get("params"), "tokens_seen": m.get("tokens_seen"),
        "train_time_sec": m.get("train_time_sec"), "run_dir": str(p.parent.relative_to(ROOT)),
    })
df = pd.DataFrame(rows)
if df.empty: raise SystemExit("no screen metrics found")
df.to_csv(OUT / "single_ablation_runs.csv", index=False)
base = df[df.name == "baseline"].set_index("seed")["val_bpb"]
summary = []
for name, g in df.groupby("name"):
    vals = g.set_index("seed")["val_bpb"].reindex(base.index)
    delta = vals - base
    pval = float(stats.ttest_rel(vals, base).pvalue) if name != "baseline" else np.nan
    summary.append({
        "name": name, "n_seeds": len(g), "val_bpb_mean": g.val_bpb.mean(),
        "val_bpb_std": g.val_bpb.std(ddof=1), "delta_vs_baseline": delta.mean(),
        "paired_p": pval, "params": g.params.dropna().iloc[0] if g.params.notna().any() else np.nan,
        "train_min_mean": g.train_time_sec.mean()/60 if g.train_time_sec.notna().any() else np.nan,
    })
s = pd.DataFrame(summary).sort_values("val_bpb_mean")
s.to_csv(OUT / "single_ablation_summary.csv", index=False)
(OUT / "single_ablation_summary.md").write_text(s.to_markdown(index=False, floatfmt=".6f") + "\n")

stds = s.val_bpb_std.dropna().values
noise = float(np.median(stds)) if len(stds) else float("nan")
alt = s[s.name == "alt_local"].iloc[0]
criterion = (alt.delta_vs_baseline < -2*noise) if math.isfinite(noise) else False
rec = (
    f"noise_floor_std={noise:.6f}\n"
    f"alt_local_delta={alt.delta_vs_baseline:+.6f}\n"
    f"alt_local_p={alt.paired_p:.6f}\n"
    f"recommendation={'include alt_local in final stack' if criterion else 'use core stack; keep alt_local as measured negative/uncertain result'}\n"
)
(OUT / "screen_decision.txt").write_text(rec)

# Summary figure.
plot = s.sort_values("val_bpb_mean", ascending=True)
fig, ax = plt.subplots(figsize=(8.3, 4.8))
ax.errorbar(plot.val_bpb_mean, range(len(plot)), xerr=plot.val_bpb_std, fmt="o", capsize=3)
ax.set_yticks(range(len(plot)), plot.name)
ax.axvline(float(base.mean()), linestyle="--", linewidth=1, label="baseline mean")
ax.set_xlabel("Validation bits per byte (first 2M tokens; lower is better)")
ax.set_ylabel("Configuration")
ax.legend()
fig.tight_layout(); fig.savefig(FIG / "single_ablation.png", dpi=180); plt.close(fig)

# Learning curves from eval logs, averaged across seeds by step.
records = []
for d in sorted(RUNROOT.iterdir() if RUNROOT.exists() else []):
    f = d / "eval_log.jsonl"
    if not f.exists(): continue
    name = d.name.rsplit("_s", 1)[0]; seed = int(d.name.rsplit("_s", 1)[1])
    for line in f.read_text().splitlines():
        if not line.strip(): continue
        r = json.loads(line)
        bpb = r.get("val_bpb", r.get("bpb"))
        step = r.get("step")
        tokens = r.get("tokens_seen")
        if bpb is not None and step is not None:
            records.append({"name":name,"seed":seed,"step":step,"tokens":tokens,"bpb":bpb})
if records:
    c = pd.DataFrame(records)
    fig, ax = plt.subplots(figsize=(8.3, 5.0))
    for name, g in c.groupby("name"):
        z = g.groupby("step").agg(bpb=("bpb","mean"), tokens=("tokens","mean")).reset_index()
        x = z.tokens/1e6 if z.tokens.notna().all() else z.step
        ax.plot(x, z.bpb, marker="o", markersize=2.5, label=name)
    ax.set_xlabel("Training tokens (millions)" if c.tokens.notna().all() else "Training step")
    ax.set_ylabel("Validation bits per byte")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(FIG / "single_ablation_learning_curves.png", dpi=180); plt.close(fig)

print(s.to_string(index=False))
print("\n" + rec)
print("[analysis] screen ready")
