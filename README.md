# Parameter Golf Research Bench

A controlled architecture-research loop for a laptop-scale Parameter Golf setting: minimize FineWeb validation bits-per-byte while keeping the final compressed artifact at or below **6.5 MB** and never exceeding the `L5_golf_mini` training-token budget.

## Final result

| Metric | Result |
|---|---:|
| Final bpb | **1.556002 +/- 0.002346** |
| Largest artifact across 3 seeds | **5.576 MB** |
| Export | **int6 + LZMA** |
| Sliding stride | **64 tokens** |
| Selected config | `configs/final/selected_final.yaml` |
| Seeds | `1337, 42, 2026` |

The leaderboard score is measured by reloading the selected quantized/dequantized weights and evaluating them directly with stride-64 sliding windows. It is not estimated by adding a quantization delta to a separate full-precision sliding result.

## What the study found

The 3-seed L5 baseline reproduced at **1.636303 +/- 0.003831 bpb**. The five-technique final stack reached **1.602924 +/- 0.002127 bpb** before compression and sliding evaluation, a **-0.033379 bpb** architecture/training improvement under the same non-sliding metric.

The central result is an interaction effect. The single-technique deltas predict only **-0.022285 bpb** if they add linearly, while the observed stack improves by **-0.033379 bpb**. The residual interaction is **-0.011094 bpb**, so the stack is about **1.50x stronger than the additive prediction**.

Most notably, **MLP 3x is slightly worse alone but useful inside the stack**:

- alone: `+0.001176 bpb` vs baseline;
- removing it from the full stack: `+0.007186 bpb` degradation.

This is why the project includes both one-at-a-time ablations and a leave-one-out study.

## Single-technique screen

All controlled comparisons use the same three seeds and exactly 40.96M training tokens per run.

| Technique | Mean bpb +/- std | Delta vs baseline | Paired p |
|---|---:|---:|---:|
| XSA | **1.627647 +/- 0.000211** | **-0.008656** | 0.0571 |
| LeakyReLU2 | 1.630125 +/- 0.002984 | -0.006178 | 0.0198 |
| Value residual | 1.631333 +/- 0.002576 | -0.004970 | 0.0250 |
| Recurrence | 1.632645 +/- 0.005517 | -0.003658 | 0.0853 |
| Baseline | 1.636303 +/- 0.003831 | 0 | - |
| MLP 3x | 1.637478 +/- 0.003579 | +0.001176 | 0.7120 |
| Alternating local attention | 1.639190 +/- 0.003358 | +0.002887 | 0.3500 |

The median within-experiment standard deviation is **0.003358 bpb**. Following the project rule, effects below roughly twice this noise floor are not described as resolved.

## Custom architecture idea: alternating local attention

The project adds a typed config key that is not present in the tutorial:

```yaml
model:
  alt_local_window: 256
```

When enabled, even-numbered Transformer blocks use causal local attention and odd-numbered blocks retain full causal attention. The feature adds no model parameters and preserves a global information path every other layer.

`scripts/bootstrap_upstream.sh` applies the project patch to the pinned upstream checkout. The patch:

- adds `alt_local_window` to `ModelConfig`;
- implements the local causal mask in `models/gpt.py`;
- registers the feature in `GOLF_FEATURES`;
- adds `test_alt_local_attention_causality_and_pattern` to `tests/test_nanolm.py`.

Correctness before training:

```text
32 passed, 1 skipped
custom feature smoke: (2, 24, 97)
```

The custom variant did not survive the Phase-1 screen. Its measured delta was slightly unfavorable and smaller than the conservative resolution threshold, so it is retained as a **negative/uncertain result at this scale**, not forced into the final stack.

## Final stack and leave-one-out

The final stack is:

```yaml
model:
  mlp: leaky_relu2
  mlp_mult: 3
  value_residual: true
  recur_layers: [2, 3]
  recur_start_frac: 0.35
  xsa_last_n: 3
```

Leave-one-out results:

| Removed technique | Mean bpb +/- std | Delta vs full stack | Paired p |
|---|---:|---:|---:|
| None - full stack | **1.602924 +/- 0.002127** | 0 | - |
| Recurrence | 1.607817 +/- 0.001579 | +0.004893 | 0.0183 |
| LeakyReLU2 | 1.608617 +/- 0.002530 | +0.005693 | 0.0036 |
| MLP 3x | 1.610110 +/- 0.002243 | +0.007186 | 0.0821 |
| XSA | 1.613018 +/- 0.001963 | +0.010094 | 0.0498 |
| Value residual | 1.616490 +/- 0.004106 | +0.013567 | 0.0492 |

The leave-one-out noise floor is about **0.002243 bpb**, and every removal worsens the stack by more than twice that scale.

## Compression

`nanolm.compress` was run for `bits in {4,5,6,8}` and both `zlib` and `lzma` on all three final-stack seeds.

| Bits | Compressor | Mean MB | Max MB | Non-sliding bpb | Quantization cost |
|---:|---|---:|---:|---:|---:|
| 4 | LZMA | 3.759 | 3.761 | 1.627138 | +0.024214 |
| 4 | zlib | 4.024 | 4.027 | 1.627138 | +0.024214 |
| 5 | LZMA | 4.690 | 4.697 | 1.608281 | +0.005358 |
| 5 | zlib | 5.085 | 5.087 | 1.608281 | +0.005358 |
| **6** | **LZMA** | **5.571** | **5.576** | **1.604243** | **+0.001319** |
| 6 | zlib | 5.804 | 5.805 | 1.604243 | +0.001319 |
| 8 | LZMA | 7.613 | 7.616 | 1.603003 | +0.000079 |
| 8 | zlib | 7.611 | 7.616 | 1.603003 | +0.000079 |

Eight-bit export preserves quality but misses the 6.5 MB budget. Six-bit LZMA is the best high-precision feasible point.

## Sliding evaluation

The final selected int6 artifact was re-evaluated directly at each stride:

| Stride | Full precision bpb | int6 bpb |
|---:|---:|---:|
| 0 | 1.602924 +/- 0.002127 | 1.604243 +/- 0.002150 |
| **64** | **1.554647 +/- 0.002309** | **1.556002 +/- 0.002346** |
| 128 | 1.556434 +/- 0.002269 | 1.557771 +/- 0.002303 |
| 256 | 1.561643 +/- 0.002237 | 1.562965 +/- 0.002278 |

Sliding evaluation is reported separately from the architecture effect because it is a test-time context change, not a training improvement.

## Fixed experimental constraints

- Baseline: upstream `laptop/L5_golf_mini.yaml`.
- Training: **2,500 steps = 40,960,000 tokens** per run.
- Validation: first **2,097,152 validation tokens**.
- Seeds: `1337, 42, 2026` for every controlled claim.
- Device used for the reported runs: NVIDIA A100-PCIE-40GB.
- Validation data is never used for training.
- Final artifact must be <= 6.5 MB; feasibility is checked using the largest artifact across seeds.

## Reproduction

Bootstrap the pinned upstream implementation and correctness tests:

```bash
bash scripts/bootstrap_upstream.sh
bash scripts/smoke.sh
```

Prepare one FineWeb train shard plus the held-out validation shard:

```bash
bash scripts/prepare_data.sh
```

Run the 3-seed single-technique screen:

```bash
unset CUDA_VISIBLE_DEVICES
export NANOLM_GPUS=0,1,2
bash scripts/run_all.sh screen
```

The custom feature did not survive the screen, so the final study uses the core path:

```bash
bash scripts/run_all.sh core
```

The runner is resumable and writes compact result tables under `results/final/`.

## Key artifacts

```text
configs/final/selected_final.yaml
results/final/single_ablation_summary.csv
results/final/golf_final_core_summary.csv
results/final/golf_final_core_interaction.json
results/final/golf_final_core_compression_summary.csv
results/final/final_quant_sliding_summary.csv
results/final/leaderboard_row.csv
figures/single_ablation_learning_curves.png
figures/single_ablation.png
figures/golf_final_core_leave_one_out.png
figures/golf_final_core_compression_tradeoff.png
report/Parameter_Golf_Final_Report.pdf
```

## Provenance

- Frozen experiment-results commit: `12bb9bf8394fcff4d6c17292a19ce8852bfb66e2`
- Run-time project commit recorded by the experiments: `56542a8e32f4ab46bb2484371a32c6df914781c1`
- Pinned upstream commit: `8418fc1bae85657190f11749483bf2e729b9702c`
- Python 3.11.13, PyTorch 2.6.0+cu124, CUDA 12.4, NumPy 2.2.6

The final report discusses the statistical interpretation, the custom negative result, stack non-additivity, and limitations in detail.
