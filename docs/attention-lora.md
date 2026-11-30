# Attention LoRA on the 2B Distilled CUDA worker

The original profile trains self-attention in block 27. The current trainer also accepts an ordered selection from blocks 24 through 27. See the [multi-block action experiment](multiblock-taxi/report.md) for the measured two-block profile. Reading the local SafeTensors header confirmed all four matrices under `model.diffusion_model.transformer_blocks.27.attn1`: `to_q.weight`, `to_k.weight`, `to_v.weight`, and `to_out.0.weight`, each 2048 × 2048. Select one or more of them. Both text- and image-conditioned streamed DiT builders receive the overlay before constructing the block. The existing output-head v1 format remains supported.

## PowerShell

From the repo root, write an attention config and a video manifest. All video paths are relative to the manifest. The example below uses the local experiment data. Substitute your own licensed videos and matching captions for training on other subjects. The optional `start_seconds` selects the start of each clip. Each record supplies nine frames at 24 FPS, cropped to 384 × 256.

```powershell
$dir = 'artifacts/attention-2b'
$worker = 'target/ltx/release/aster-ltx.exe'
$models = 'models/ltx-0.9.8-2b'
$env:ASTER_PREFETCH = '1'
$env:ASTER_PREFETCH_RAM_PERCENT = '3'
$env:ASTER_PREFETCH_VRAM_PERCENT = '20'
$env:ASTER_WEIGHT_MODE = 'stream'
$env:ASTER_T5_TRIM_PADDING = '1'
New-Item -ItemType Directory -Force $dir | Out-Null
'{"rank":8,"alpha":8,"learning_rate":0.05,"targets":["to_q","to_k","to_v","to_out.0"],"batch_size":2,"gradient_accumulation":2}' | Set-Content "$dir/config.json" -Encoding utf8
'[{"video":"../lora-2b-pilot/baseline.mp4","caption":"A close-up of crimson silk rippling gently in the wind."},{"video":"silk-base.mp4","caption":"Red silk ripples in a light breeze."}]' | Set-Content "$dir/train.json" -Encoding utf8
.\target\release\aster.exe train-lora --worker $worker $models "$dir/train.json" "$dir/my-step1.safetensors" 1 --attention "$dir/config.json"
.\target\release\aster.exe train-lora --worker $worker $models "$dir/train.json" "$dir/my-step3.safetensors" 2 --attention "$dir/config.json" "$dir/my-step1.safetensors"
.\target\release\aster.exe quality --prompt 'A single white swan glides slowly across a blue lake. Still camera.' --output "$dir/my-swan.mp4" --worker $worker --profile corrected --seed 95 --lora "$dir/my-step3.safetensors" --lora-scale 1
```

The positional step count is the number of additional optimizer updates. Use fresh output paths. Rank 1–64, positive alpha up to 128, learning rate (0,1], batch size 1–2, accumulation 1–32. Each forward really batches the specified number of examples with distinct deterministic noise and times. A step averages the gradients of the requested number of these batches. Resume checks the entire config. Keep data, captions, ordering, tokenizer and base model fixed for reproducibility. Omit both inference flags for the original generation path; scale 0 checks adapter compatibility and bypasses its update.

## Gradient and memory path

The weight visible to the selected linear layer is W + scale × alpha/r × B A. The overlay constructs this tensor from F32 A/B and rounds once to the BF16 dtype used by the frozen projection. The source W remains in the original streaming cache. A fresh overlay belongs to each block forward. Only A/B enter SGD. The tail of the actual graph includes RoPE, normalized Q/K attention, residuals, cross-attention, feed-forward and the output projection. Frozen operations still participate in differentiation. Candle can materialize temporary cotangents for constants. The attention trainer never calls the output-head method which detaches its input.

The 27 earlier blocks have no trainable inputs or parameters and require no retained backward graph. The last block retains activations until each backward completes. The existing query-sliced self-attention visits all keys and uses FP32 scores. VAE and T5 preparation, CPU staging and bounded GPU weight caching reuse the existing streaming pipeline. Accumulation releases each microbatch graph before constructing the next. SGD has no persistent moment buffers. Dense merged weights and their backward intermediates are additional to the low-rank parameter count. Allocator reuse is handled by the existing backend. Activation checkpointing, custom allocator changes and backward-state offload were unnecessary for this measured last-block experiment; earlier trainable blocks require separate memory and gradient tests. Admission requires 8 GiB free GPU memory and, on Windows, 4 GiB available host memory. These are preflight checks; sampling does not measure every transient allocation.

## Measured experiment

Locally generated training media consisted of two separately generated silk clips. Each record contributed the first 9 frames. Neither the person nor swan prompt or video appeared in training. Fixed evaluation settings per scene: 2B Distilled, corrected profile, 384 × 256, 25 frames, 24 FPS, 7 steps. Seeds: silk 64, woman 84, swan 95. All models were already installed. The sampling unit for learning was a four-example effective batch; the two clips repeat with different noise. Three updates were split as 1 + 2 with checkpoint reload.

The 131072 trainable F32 values occupy 524288 bytes; their gradients and the accumulation buffer each require another 524288 bytes. In the resumed run step 2 took 38.99 s and step 3 took 39.00 s. Step 1 took 39.15 s. This includes data preparation, VAE, CPU text encoding, streamed DiT, backward and optimizer. Peak process working set across the split run was 1179594752 bytes. Maximum sampled device-wide VRAM was 3301 MiB, baseline 880 MiB in the first process. The full gradient norms and sampled memory are in first.log and resumed.log. The MSE values were 0.91755, 0.84333 and 0.88605 on different noise samples. On updates two and three both A and B had nonzero gradients for all four projections.

| Scene | PSNR between generated MP4s | Mean absolute luma change between adjacent frames (base / adapter, 8-bit levels) | Visual review |
|---|---:|---:|---|
| Silk | 43.17 dB | 1.028 / 1.007 | Red folds remain recognizable in both. Little visible movement. |
| Woman raising her hand (held out) | 38.63 dB | 0.977 / 0.969 | Face, hair and background remain recognizable. The hand raise is not visible in either clip. |
| Swan gliding (held out) | 24.90 dB | 4.165 / 4.311 | Both show a white swan on water. The adapted outline and reflection differ. Motion remains subtle in both. |

The comparison sheets show frames 0, 8, 16 and 24, baseline above and adapted below. Luma differences use all 24 adjacent frame pairs. These are same-seed comparisons, not ground-truth scores. This pilot demonstrates learning and transfer of an observable change to held-out prompts. It does not establish improved realism, motion, identity, action success or absence of overfitting. Two synthetic subjects held out for a one-second test are insufficient for that judgment.

## 13B Dev feasibility

Its on-disk block 47 has the same four self-attention names, each 4096 × 4096. Four rank-8 adapters would have 262144 F32 parameters (1 MiB), plus gradients and accumulation. A single full F32 update matrix would be 64 MiB per projection vs 16 MiB on 2B. The streamed 13B block payload observed in inference is 537059328 bytes vs 134311936 on 2B. Attention scores scale with heads and sequence length, and downstream backward storage scales with the trainable block's position. These numbers cannot determine a total training peak. A separate experiment needs a 13B-specific base signature, config and admission path, a bounded last-block backward and numerical gradient validation. No additional CUDA operation was identified from the four weight shapes; availability and peak cost of the entire 13B backward path remain unverified. No 13B training was run.


## Reproducing local acceptance tests

With the verified 2B/13B models and a CUDA-built worker, set `ASTER_ATTENTION_FIXTURE` to the pilot directory containing train.json, config.json and the three-step resumed.safetensors. Run `cargo test --offline -p aster-cli --test attention_lora -- --ignored` from the root. The test creates a fresh validation directory, retrains three steps, compares the checkpoint bytes, checks RAM/VRAM observations and renders held-out base, zero-scale and adapted videos. It decodes all frames for per-frame hash comparison. In the separate worker crate, the ignored `cuda_attention_gradients` test checks the A/B gradients through small self-attention by central differences on the CUDA device. The matching CPU test runs by default. The model-free tests cover compatibility, non-finite values, round-trip serialization and admission bounds.

Regression check: invoking the historical single-pass 13B Dev portrait profile at seed 44 reproduced all 25 RGB frames of artifacts/13b-dev-local/person-13b.mp4. Both decoded streams hashed to 56b95d977e68e514443b3d2dd8142ff1ef9871b1f05df5356ca2a568b1a8aa66. This checks inference only.

In the opt-in integration, uninterrupted training reproduced the checkpoint bytes of the 1+2 run, SHA-256 4faba65bac5d4dac07abd37fb20aad78a852bc37d8811997aae9a437d002734e. New training step times were 36.75, 36.81 and 36.66 s; sampled device peak 3295 MiB, peak process working set 1221644288 bytes. All 25 held-out swan frames matched between base and zero scale. Scale 1 changed the decoded stream. Both the CPU and CUDA central-difference tests passed.

### Held-out hand raise, two additional seeds

Generated four new 2B clips under artifacts/attention-2b/heldout-wave-v1. Fixed full-body hand-raise prompt, corrected profile, 384×256, 25 frames at 24 FPS. Paired base versus the previous silk adapter at scale 1, seeds 131 and 257. The .params.txt files preserve the exact prompt and settings. Reviewed all 25 frames per clip in chronological 5×5 sheets. At 131 the woman's right arm rises from a lowered position and the hand reaches above her head in both variants. The first frames crop her hands; moving hand detail is blurred. At 257 both arms already start overhead in both variants; neither performs the requested transition. Visible unilateral raise: 1/2 seeds in each condition. Full body and both hands visible throughout: 0/2 in each. This sample provides no action-success advantage for the adapter. A pose-labelled training set and independent subject-level test split would be needed to evaluate learning this gesture specifically.

Acceptance audit: both complete test suites passed with hardware-dependent tests enabled (38 workspace, 35 worker). A K-only test uses unequal rank and alpha and a non-unit scale to check the effective K value, the untouched original and identity of the three unselected projection tensors. The fresh CUDA validation (validation-15168) again reproduced the saved checkpoint with 36.63–36.89 s steps, 3332 MiB peak sampled whole-card VRAM and 1193361408 bytes peak working set.
