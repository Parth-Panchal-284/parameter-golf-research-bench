# Parameter Golf Research Plan

## Fixed constraints

- Baseline: upstream `laptop/L5_golf_mini.yaml`.
- Training budget: exactly 2,500 optimizer steps = 40,960,000 training tokens per run.
- Validation: first 2,097,152 validation tokens.
- Seeds for every controlled claim: 1337, 42, 2026.
- No validation data is used for training.
- Final compressed artifact must be <= 6.5 MB (decimal MB, matching `nanolm.compress`).

## Phase 1: one-at-a-time screen

Against L5, test each technique alone:

1. LeakyReLU(0.5)^2
2. depth recurrence on layers 2-3, enabled after 35% progress
3. value residual
4. MLP 3x
5. XSA on the last 3 layers
6. alternating local attention (new key: `model.alt_local_window`)

The custom feature gives even-numbered layers causal local attention and odd-numbered layers full causal attention. It adds no parameters. The bootstrap patch adds the typed config key, implementation, and a dedicated causality/pattern test.

## Phase 2: stack and leave-one-out

The tutorial core stack is the five established techniques above (excluding the custom feature). We run one of two prebuilt sweeps:

- `final_core_loo.yaml`: five-technique core + five leave-one-out variants.
- `final_alt_loo.yaml`: core + custom local attention + six leave-one-out variants.

The custom feature is included in the final stack only if Phase 1 supports it. This keeps the final stack evidence-driven while preserving the tutorial's known interaction test for MLP 3x.

## Phase 3: bytes and final score

For the three final-stack checkpoints:

- `nanolm.compress`: bits {8,6,5,4} x compressors {zlib,lzma}; full-precision strides {0,256,128,64}; first 2M validation tokens.
- Select the lowest-loss export whose **largest** artifact across the three seeds is <= 6.5 MB.
- Re-evaluate that quantized/dequantized artifact with sliding strides {0,256,128,64} on all 3 seeds.
- Final leaderboard score is the selected compressed artifact under the best allowed sliding stride, mean +/- sample std over 3 seeds.
