#!/usr/bin/env python3
from __future__ import annotations
import argparse, os, subprocess, sys, time
from pathlib import Path

ap=argparse.ArgumentParser(); ap.add_argument("--mode",choices=["core","alt"],required=True); ap.add_argument("--gpus",required=True); args=ap.parse_args()
ROOT=Path(__file__).resolve().parents[1]; sweep="golf_final_core" if args.mode=="core" else "golf_final_alt"; base=ROOT/"outputs/nanolm/sweeps"/sweep
jobs=[]
for seed in (1337,42,2026):
    run=base/f"final_stack_s{seed}"
    if not (run/"metrics.json").exists(): raise FileNotFoundError(f"missing final stack run: {run}")
    if (run/"compress.json").exists(): continue
    jobs.append(run)
slots=args.gpus.split(","); running={}; queue=list(jobs)
print(f"[compress] {len(jobs)} jobs; GPU slots {slots}")
while queue or running:
    for gpu in slots:
        if gpu in running or not queue: continue
        run=queue.pop(0); env=dict(os.environ); env["CUDA_VISIBLE_DEVICES"]=gpu
        log=open(run/"compress_stdout.log","w")
        cmd=[sys.executable,"-m","nanolm.compress",str(run),"--bits","8","6","5","4","--compressors","zlib","lzma","--strides","0","256","128","64","--eval-tokens","2097152","--device","cuda"]
        print(f"[compress] start {run.name} on gpu {gpu}"); running[gpu]=(run,subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT),log)
    time.sleep(2)
    for gpu,(run,p,log) in list(running.items()):
        if p.poll() is None: continue
        log.close(); del running[gpu]
        if p.returncode or not (run/"compress.json").exists(): raise SystemExit(f"compress failed: {run}; see {run/'compress_stdout.log'}")
        print(f"[compress] done {run.name}")
