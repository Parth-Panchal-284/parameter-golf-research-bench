#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,os,subprocess,sys,time
from pathlib import Path
ap=argparse.ArgumentParser(); ap.add_argument("--mode",choices=["core","alt"],required=True); ap.add_argument("--gpus",required=True); args=ap.parse_args()
ROOT=Path(__file__).resolve().parents[1]; choice=json.loads((ROOT/"results/final/compression_choice.json").read_text()); sweep="golf_final_core" if args.mode=="core" else "golf_final_alt"; base=ROOT/"outputs/nanolm/sweeps"/sweep
jobs=[]
for seed in (1337,42,2026):
    run=base/f"final_stack_s{seed}"; out=run/"quant_sliding.json"
    if out.exists(): continue
    jobs.append((run,out))
slots=args.gpus.split(","); running={}; queue=list(jobs)
while queue or running:
    for gpu in slots:
        if gpu in running or not queue: continue
        run,out=queue.pop(0); env=dict(os.environ); env["CUDA_VISIBLE_DEVICES"]=gpu
        log=open(run/"quant_sliding_stdout.log","w")
        cmd=[sys.executable,str(ROOT/"scripts/evaluate_quantized_sliding.py"),str(run),"--bits",str(choice["bits"]),"--compressor",choice["compressor"],"--strides","0","256","128","64","--eval-tokens","2097152","--device","cuda"]
        print(f"[quant-slide] start {run.name} on gpu {gpu}"); running[gpu]=(run,subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT),log)
    time.sleep(2)
    for gpu,(run,p,log) in list(running.items()):
        if p.poll() is None: continue
        log.close(); del running[gpu]
        if p.returncode or not (run/"quant_sliding.json").exists(): raise SystemExit(f"quant sliding failed: {run}")
        print(f"[quant-slide] done {run.name}")
