#!/usr/bin/env python3
from __future__ import annotations
import argparse,json
from pathlib import Path
import pandas as pd
ap=argparse.ArgumentParser(); ap.add_argument("--mode",choices=["core","alt"],required=True); args=ap.parse_args()
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/"results/final"; choice=json.loads((OUT/"compression_choice.json").read_text()); sweep="golf_final_core" if args.mode=="core" else "golf_final_alt"; base=ROOT/"outputs/nanolm/sweeps"/sweep
rows=[]
for seed in (1337,42,2026):
    d=json.loads((base/f"final_stack_s{seed}"/"quant_sliding.json").read_text())
    for r in d["rows"]: rows.append({"seed":seed,"artifact_MB":d["artifact_MB"],"bits":d["bits"],"compressor":d["compressor"],**r})
df=pd.DataFrame(rows); df.to_csv(OUT/"final_quant_sliding_runs.csv",index=False)
s=df.groupby("stride").agg(bpb_mean=("bpb","mean"),bpb_std=("bpb","std"),artifact_MB_mean=("artifact_MB","mean"),artifact_MB_max=("artifact_MB","max")).reset_index(); s.to_csv(OUT/"final_quant_sliding_summary.csv",index=False)
best=s[s.stride==choice["stride"]]
if best.empty: best=s.sort_values("bpb_mean").head(1)
b=best.iloc[0]
row={"final_bpb_mean":float(b.bpb_mean),"final_bpb_std":float(b.bpb_std),"artifact_MB_mean":float(b.artifact_MB_mean),"artifact_MB_max":float(b.artifact_MB_max),"quant_bits":choice["bits"],"compressor":choice["compressor"],"sliding_stride":int(b.stride),"config":"configs/final/selected_final.yaml","seeds":"1337,42,2026"}
pd.DataFrame([row]).to_csv(OUT/"leaderboard_row.csv",index=False); (OUT/"leaderboard_row.md").write_text("| final bpb (mean +/- std) | artifact size (max) | export | stride | config |\n|---:|---:|---|---:|---|\n"+f"| {row['final_bpb_mean']:.6f} +/- {row['final_bpb_std']:.6f} | {row['artifact_MB_max']:.3f} MB | int{row['quant_bits']} + {row['compressor']} | {row['sliding_stride']} | `{row['config']}` |\n")
print(s.to_string(index=False)); print("\nLEADERBOARD\n",json.dumps(row,indent=2))
