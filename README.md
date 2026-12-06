# Parameter Golf Research Bench

A controlled, reproducible architecture-research loop for a laptop-scale Parameter Golf challenge: minimize FineWeb validation bits-per-byte while keeping the compressed model artifact at or below **6.5 MB** and never exceeding the `L5_golf_mini` training-token budget.

The repository separates three questions:

1. **What helps alone?** Baseline + one-at-a-time 3-seed ablations.
2. **What helps in a stack?** A 3-seed final stack + leave-one-out interaction study.
3. **What fits?** Quantization/compressor sweep followed by evaluation of the selected compressed artifact under sliding-window evaluation.

## Research matrix

All controlled comparisons use seeds `1337, 42, 2026` and exactly **2,500 steps = 40,960,000 training tokens**.

| Study | Configurations | Training runs |
|---|---|---:|
| Baseline + single ablations | baseline; LeakyReLU^2; recurrence; value residual; MLP 3x; XSA; custom alternating-local attention | 21 |
| Core stack leave-one-out | full 5-technique stack + remove each technique | 18 |
| Core + custom leave-one-out | full 6-technique stack + remove each technique | 21 |
| Compression | bits 8/6/5/4 x zlib/lzma; strides 0/256/128/64 | no retraining |

Only **one** of the two leave-one-out sweeps should be run. Phase 1 determines whether the custom feature belongs in the final stack.

## Custom architecture idea: alternating local attention

This project adds a typed config key:

```yaml
model:
  alt_local_window: 256
```

When `alt_local_window > 0`, even-numbered Transformer layers use a causal local window of that size while odd-numbered layers retain full causal attention. The feature adds no model parameters and preserves a global path every other layer.

`scripts/bootstrap_upstream.sh` patches the pinned upstream checkout and writes the exact diff to `references/alt_local_patch.diff`. The patch also:

- adds the key to `ModelConfig`;
- implements the mask in `models/gpt.py`;
- registers it in `GOLF_FEATURES`;
- adds `test_alt_local_attention_causality_and_pattern` to `tests/test_nanolm.py`.

## Environment

PyTorch is installed separately so the correct CUDA wheel can be used on the cluster. The validated SJSU environment uses Python 3.11 and PyTorch 2.6.0+cu124.

```bash
source ~/.venvs/lm-arch-bench/bin/activate
python -m pip install -r requirements.txt
```

## Bootstrap and correctness checks

```bash
bash scripts/bootstrap_upstream.sh
bash scripts/smoke.sh
```

The upstream source is pinned in `references/upstream_commit.txt`. `smoke.sh` validates all sweep configs, runs the upstream unit tests including the new causality test, and checks the custom alternating local/global layer pattern.

## Prepare data

On a network-enabled login node:

```bash
export http_proxy=http://172.16.1.2:3128
export https_proxy=http://172.16.1.2:3128
bash scripts/prepare_data.sh
```

This downloads one FineWeb training shard, the validation shard, and the 1024-piece tokenizer. Training reads only the training shard; final evaluation uses the first 2,097,152 validation tokens.

## Phase 1 - baseline + one-at-a-time ablations

Request three healthy GPUs, then:

```bash
unset CUDA_VISIBLE_DEVICES
export NANOLM_GPUS=0,1,2
bash scripts/run_all.sh screen
```

The sweep is resumable. If Slurm kills the parent process and leaves stale claim files, resume with:

```bash
RECLAIM=1 bash scripts/run_all.sh screen
```

Key outputs:

- `results/final/single_ablation_summary.csv`
- `results/final/screen_decision.txt`
- `figures/single_ablation.png`
- `figures/single_ablation_learning_curves.png`

## Phase 2 - final stack + leave-one-out

After Phase 1, choose exactly one:

```bash
# Use when custom alternating-local attention does not clearly survive the screen.
bash scripts/run_all.sh core

# Use when the custom feature clearly survives and should be part of the final stack.
bash scripts/run_all.sh alt
```

Each path runs the corresponding leave-one-out sweep and then the complete byte/compression stage.

## Compression and leaderboard score

For all three final-stack seeds, the byte stage runs:

```text
quantization bits: 8, 6, 5, 4
compressors:       zlib, lzma
FP strides:        0, 256, 128, 64
validation tokens: 2,097,152
```

A setting is eligible only if its **largest artifact over the three seeds** is <= 6.5 MB. The selected compressed weights are then re-evaluated at strides `0, 256, 128, 64`, so the final leaderboard bpb is measured on the actual quantized/dequantized artifact rather than inferred by adding two separate deltas.

Final output:

```text
results/final/leaderboard_row.csv
results/final/leaderboard_row.md
configs/final/selected_final.yaml
```

## Output policy

Committed:

- configs and scripts;
- custom patch/diff;
- `results/final/` compact tables;
- `figures/`;
- final report.

Ignored:

- FineWeb shards;
- checkpoints;
- raw run directories;
- caches.

## Experimental hygiene

- Every architectural technique in the final stack is first tested alone against the same L5 baseline.
- All claims use three paired seeds.
- Differences below roughly twice the measured seed noise floor are described as unresolved.
- Training uses exactly 40.96M tokens per run; `train.max_time_sec` is disabled so slower techniques do not receive fewer tokens.
- Sliding evaluation is reported separately from non-sliding architecture effects.
- Quantization cost is measured directly after round-trip export.
- Validation data is never used for training.
