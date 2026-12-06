#!/usr/bin/env python3
from __future__ import annotations
import argparse,json
from pathlib import Path
import torch
from nanolm.config import from_dict, RunConfig
from nanolm.data import TokenData, byte_lut_tensors
from nanolm.device import get_device
from nanolm.evaluate import evaluate
from nanolm.models import build_model
from nanolm.quant import export_artifact

ap=argparse.ArgumentParser(); ap.add_argument("run_dir"); ap.add_argument("--bits",type=int,required=True); ap.add_argument("--compressor",required=True); ap.add_argument("--strides",type=int,nargs="+",default=[0,256,128,64]); ap.add_argument("--eval-tokens",type=int,default=2097152); ap.add_argument("--device",default="auto"); args=ap.parse_args()
run=Path(args.run_dir); ckpt=torch.load(run/"model.pt",map_location="cpu",weights_only=False); cfg=from_dict(RunConfig,ckpt["config"]); dinfo=get_device(args.device,cfg.precision); model=build_model(cfg.model).to(dinfo.device); model.recur_active=bool(cfg.model.recur_layers); model.load_state_dict(ckpt["model"])
blob,deq=export_artifact(model,args.bits,args.compressor); model.load_state_dict({k:v.to(dinfo.device) for k,v in deq.items()}); data=TokenData(ckpt["data_meta"]); luts=byte_lut_tensors(ckpt["data_meta"],dinfo.device); T=cfg.eval.eval_seq_len or cfg.train.seq_len; val=data.val_windows(T,args.eval_tokens); rows=[]
for stride in args.strides:
    r=evaluate(model,val,T,cfg.eval.batch_size,luts,dinfo,stride=stride); rows.append({"stride":stride,"bpb":r["bpb"],"loss":r["loss"]}); print(f"stride {stride}: quantized bpb {r['bpb']:.6f}")
out={"run_dir":str(run),"bits":args.bits,"compressor":args.compressor,"artifact_bytes":len(blob),"artifact_MB":len(blob)/1e6,"eval_tokens":args.eval_tokens,"rows":rows}; (run/"quant_sliding.json").write_text(json.dumps(out,indent=2)+"\n"); print("->",run/"quant_sliding.json")
