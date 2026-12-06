#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("--mode", choices=["core","alt"], required=True); args = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]
SWEEP = "golf_final_core" if args.mode == "core" else "golf_final_alt"
RUNROOT = ROOT / "outputs/nanolm/sweeps" / SWEEP
OUT = ROOT / "results/final"; FIG = ROOT / "figures"; OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
rows=[]
for p in sorted(RUNROOT.glob("*/metrics.json")):
    m=json.loads(p.read_text()); name=p.parent.name.rsplit("_s",1)[0]; seed=int(p.parent.name.rsplit("_s",1)[1])
    rows.append({"name":name,"seed":seed,"val_bpb":m["val_bpb"],"params":m.get("params"),"tokens_seen":m.get("tokens_seen"),"train_time_sec":m.get("train_time_sec"),"run_dir":str(p.parent.relative_to(ROOT))})
df=pd.DataFrame(rows)
if df.empty: raise SystemExit("no stack metrics found")
df.to_csv(OUT/f"{SWEEP}_runs.csv",index=False)
full=df[df.name=="final_stack"].set_index("seed")["val_bpb"]
summary=[]
for name,g in df.groupby("name"):
    vals=g.set_index("seed")["val_bpb"].reindex(full.index); delta=vals-full
    p=float(stats.ttest_rel(vals,full).pvalue) if name!="final_stack" else np.nan
    summary.append({"name":name,"n_seeds":len(g),"val_bpb_mean":g.val_bpb.mean(),"val_bpb_std":g.val_bpb.std(ddof=1),"delta_vs_full_stack":delta.mean(),"paired_p":p,"params":g.params.dropna().iloc[0] if g.params.notna().any() else np.nan,"train_min_mean":g.train_time_sec.mean()/60})
s=pd.DataFrame(summary).sort_values("val_bpb_mean")
s.to_csv(OUT/f"{SWEEP}_summary.csv",index=False); (OUT/f"{SWEEP}_summary.md").write_text(s.to_markdown(index=False,floatfmt=".6f")+"\n")

# Additivity check against Phase-1 single effects for techniques in the selected stack.
screen=pd.read_csv(OUT/"single_ablation_summary.csv").set_index("name")
techs=["leaky_relu2","mlp3x","value_residual","recurrence","xsa"] + (["alt_local"] if args.mode=="alt" else [])
pred=float(screen.loc[techs,"delta_vs_baseline"].sum())
base=float(screen.loc["baseline","val_bpb_mean"]); actual=float(s[s.name=="final_stack"].iloc[0].val_bpb_mean-base)
interaction=actual-pred
inter={"mode":args.mode,"techniques":techs,"baseline_mean":base,"predicted_additive_delta":pred,"actual_stack_delta":actual,"interaction_residual":interaction}
(OUT/f"{SWEEP}_interaction.json").write_text(json.dumps(inter,indent=2)+"\n")
(OUT/f"{SWEEP}_interaction.md").write_text(
    f"# Stack additivity ({args.mode})\n\n- Sum of single-technique deltas: {pred:+.6f} bpb\n- Actual stack delta: {actual:+.6f} bpb\n- Interaction residual (actual - additive): {interaction:+.6f} bpb\n")

plot=s.sort_values("delta_vs_full_stack",ascending=True)
fig,ax=plt.subplots(figsize=(8.0,4.8)); ax.errorbar(plot.delta_vs_full_stack,range(len(plot)),xerr=plot.val_bpb_std,fmt="o",capsize=3); ax.axvline(0,linestyle="--",linewidth=1); ax.set_yticks(range(len(plot)),plot.name); ax.set_xlabel("bpb change relative to full stack (positive = removal hurts)"); ax.set_ylabel("Leave-one-out configuration"); fig.tight_layout(); fig.savefig(FIG/f"{SWEEP}_leave_one_out.png",dpi=180); plt.close(fig)
print(s.to_string(index=False)); print("\nadditivity:",json.dumps(inter,indent=2)); print("[analysis] stack ready")
