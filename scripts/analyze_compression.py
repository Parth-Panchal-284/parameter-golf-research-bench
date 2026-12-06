#!/usr/bin/env python3
from __future__ import annotations
import argparse,json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ap=argparse.ArgumentParser(); ap.add_argument("--mode",choices=["core","alt"],required=True); args=ap.parse_args()
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/"results/final"; FIG=ROOT/"figures"; sweep="golf_final_core" if args.mode=="core" else "golf_final_alt"; base=ROOT/"outputs/nanolm/sweeps"/sweep
q=[]; st=[]
for seed in (1337,42,2026):
    d=json.loads((base/f"final_stack_s{seed}"/"compress.json").read_text())
    for r in d["quant"]: q.append({"seed":seed,**r})
    for r in d["stride"]: st.append({"seed":seed,**r})
q=pd.DataFrame(q); st=pd.DataFrame(st)
q.to_csv(OUT/f"{sweep}_compression_runs.csv",index=False); st.to_csv(OUT/f"{sweep}_stride_runs.csv",index=False)
qs=q.groupby(["bits","compressor"]).agg(size_MB_mean=("bytes",lambda x:x.mean()/1e6),size_MB_max=("bytes",lambda x:x.max()/1e6),bpb_mean=("bpb","mean"),bpb_std=("bpb","std"),gap_mean=("gap","mean"),gap_std=("gap","std"),bits_per_param_mean=("bits_per_param","mean")).reset_index()
ss=st.groupby("stride").agg(bpb_mean=("bpb","mean"),bpb_std=("bpb","std"),sec_mean=("sec","mean")).reset_index().sort_values("stride")
qs.to_csv(OUT/f"{sweep}_compression_summary.csv",index=False); ss.to_csv(OUT/f"{sweep}_stride_summary.csv",index=False)
viable=qs[qs.size_MB_max<=6.5].sort_values(["bpb_mean","size_MB_max"])
if viable.empty: raise SystemExit("no compression setting satisfies 6.5 MB on all three seeds")
choice=viable.iloc[0]
best_stride=ss.sort_values("bpb_mean").iloc[0]
sel={"mode":args.mode,"sweep":sweep,"bits":int(choice.bits),"compressor":str(choice.compressor),"size_MB_mean":float(choice.size_MB_mean),"size_MB_max":float(choice.size_MB_max),"quant_non_sliding_bpb_mean":float(choice.bpb_mean),"quant_gap_mean":float(choice.gap_mean),"stride":int(best_stride.stride),"full_precision_sliding_bpb_mean":float(best_stride.bpb_mean)}
(OUT/"compression_choice.json").write_text(json.dumps(sel,indent=2)+"\n")

# Selected config is generated from the chosen evidence.
model_lines=["  mlp: leaky_relu2","  mlp_mult: 3","  value_residual: true","  recur_layers: [2, 3]","  recur_start_frac: 0.35","  xsa_last_n: 3"]
if args.mode=="alt": model_lines.append("  alt_local_window: 256")
text="\n".join([
"defaults: [../../../_deps/DeepDataMiningLearning/DeepDataMiningLearning/llm/nanolm/configs/laptop/L5_golf_mini.yaml]",
"name: selected_final_stack","model:",*model_lines,
"train:","  max_steps: 2500","  max_time_sec: 0",
"eval:","  final_eval_tokens: 2097152",f"  sliding_stride: {int(best_stride.stride)}",
"export:",f"  quant_bits: {int(choice.bits)}",f"  compressor: {choice.compressor}","  budget_mb: 6.5",""])
(ROOT/"configs/final/selected_final.yaml").write_text(text)

fig,ax=plt.subplots(figsize=(7.2,4.8));
for comp,g in qs.groupby("compressor"):
    ax.plot(g.size_MB_mean,g.gap_mean,marker="o",label=comp)
    for _,r in g.iterrows(): ax.annotate(f"{int(r.bits)}b",(r.size_MB_mean,r.gap_mean),fontsize=8)
ax.axvline(6.5,linestyle="--",linewidth=1,label="6.5 MB budget"); ax.set_xlabel("Compressed artifact size (MB)"); ax.set_ylabel("Quantization bpb cost (non-sliding)"); ax.legend(); fig.tight_layout(); fig.savefig(FIG/f"{sweep}_compression_tradeoff.png",dpi=180); plt.close(fig)
print(qs.to_string(index=False)); print("\nstrides\n",ss.to_string(index=False)); print("\nchoice\n",json.dumps(sel,indent=2))
