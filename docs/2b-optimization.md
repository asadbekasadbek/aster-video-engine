# RTX 4070 local 2B optimization experiment

The [29 November follow-up](performance-audit-2026-11-29.md) isolates the current 2B settings, measures a native portrait run and records an intermittent decoded mismatch with caption caching.

The accepted 13B Dev two-pass 2 s portrait remains the visual baseline (982.834 s). Its saved record lacks per-stage measurements. All new executions below use LTX-Video 0.9.8 2B Distilled. These times only compare the 2B workload.

The quality CLI used reference704-fullvae, the same portrait crop, seed 44, 704×384, 25 frames at 24 fps, seven FlowMatch Euler steps, streamed BF16 DiT/VAE and CPU Q5_K_M T5, with 256 text positions. The source photo and prompt are fixed. The log and .params.txt next to each MP4 in artifacts/optimization-2b contain the full configuration. The source checkpoint and T5 file are verified before every run. Generation times omit this verification. Whole-run elapsed times include it. The first control includes cold file reads. D: is an HDD on this host. Weight payload read by the worker can come from the OS file cache.

## Reproduce

Run in PowerShell from the repo root. Use a fresh output filename for each run. These process variables apply to the launched worker. For the original control use 0 for trim, caption reuse and exact slots, 65 for RAM and 80 for VRAM. Enable one change at a time. Query chunk defaults to 512.

```powershell
$env:ASTER_PROFILE_STAGES = '1'
$env:ASTER_WEIGHT_MODE = 'stream'
$env:ASTER_PREFETCH = '1'
$env:ASTER_T5_TRIM_PADDING = '1'
$env:ASTER_REUSE_CAPTION = '1'
$env:ASTER_PREFETCH_EXACT_SLOTS = '1'
$env:ASTER_PREFETCH_RAM_PERCENT = '3'
$env:ASTER_PREFETCH_VRAM_PERCENT = '20'
$env:ASTER_ATTENTION_QUERY_CHUNK = '512'
.\target\release\aster.exe quality --prompt 'The man looks up from his phone and smiles slightly. The camera stays still.' --output "artifacts/optimization-2b/trial-$(Get-Date -Format yyyyMMdd-HHmmss).mp4" --worker target/ltx/release/aster-ltx.exe --models models/ltx-0.9.8-2b --profile reference704-fullvae --image artifacts/quality-reference/portrait-crop.png --seed 44
```

## Interpretation

Stage profiling synchronizes the GPU at measurement boundaries. Streamed block wall time includes dispatch, block construction and kernel completion. Weight wait/upload includes producer waits and H2D completion. CPU background reads can overlap computation. Peaks are process working set (RAM) and sampled total device memory (VRAM), including other GPU users. Brief VRAM peaks can be missed.

Trim processes 18 active text positions instead of 256 and pads the output back to the original conditioning shape. It saves 238 positions per T5 layer on this prompt. It has no benefit for a completely full prompt. Caption reuse saves six of seven two-layer caption projections within this denoising pass. A different input tensor invalidates the single cached entry. Weight caching changes the volume of data transferred. All seven rounds of 28 video transformer blocks still execute.

Exact slot accounting computes the largest BF16 block payload from checkpoint tensor shapes and preserves the reserved activation headroom and per-block loading limit. The existing queue setting of zero bypasses CPU read-ahead. Percentages describe limits on free memory; they do not guarantee a particular occupancy.

The transformer uses global self-attention. A changed token can affect the softmax and values seen by every other query. A World State bounding box therefore cannot certify unchanged hidden states in later blocks or diffusion steps. Query slicing retains all keys and values. Changing the slice size may change floating-point results and kernel dispatch overhead. No spatial mask, precision change, frame cache or approximation is used in the verified recommendations. Quantizing BF16 weights would require independent error and motion evaluation. Reusing mutable activation buffers requires proving lifetimes across asynchronous launches and is outside the changes measured here.

## Stage profile

Warm control B took 27.746 s including 4.942 s before the generation timer (primarily checkpoint verification). Generation took 22.804 s. Text conditioning took 12.073 s, photo and VAE encoding 1.606 s, denoising 6.990 s, VAE decoding 1.969 s, and RGB extraction/MP4 0.165 s. Within denoising, the seven forwards spent a combined 1.729 s waiting for/uploading weights and 5.137 s in synchronized block execution. These nested intervals overlap neither one another nor the other top-level stages. The 2B workload has no spatial upscaler. The cold control took 54.674 s total, with a similar 23.069 s generation interval.

Only the padding optimization has a multi-second standalone neural compute benefit measured here. Caption reuse removes 6 projections (12 linear layer evaluations); its standalone timing difference was under 0.2 s against warm control B, with only one isolated reuse run. The baseline executes 196 DiT block evaluations. It loads 82 block payloads, each 134311936 bytes; keeping all blocks cuts this to 28, saving 7252844544 bytes of host-to-device block payload per clip. Physical disk I/O, hardware instruction counts and energy were not measured. The AMP/precision and allocator defaults were kept throughout.

## Fixed-workload results

Each row is one separate process. Wall time includes checkpoint verification. Warm and cold files have substantially different verification times. All 20 MP4s produced the same SHA-256 for the entire decoded RGB24 stream: c30400bd4efb7549011f8dd3d570b8e678a42e68978b3299d89160b196cbfb5d. They match the 2B control at every pixel in every frame. This comparison covers one prompt, image and seed.

| Run | Generation ms | Whole run ms | RAM MiB | Device VRAM MiB | Cached blocks | Block loads | Skipped T5 rows | Caption hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| control-a | 23069 | 54674 | 1859 | 4139 | 19 | 82 | 0 | 0 |
| control-b | 22804 | 27746 | 1892 | 4140 | 19 | 82 | 0 | 0 |
| trim-a | 18360 | 23252 | 1890 | 4140 | 19 | 82 | 238 | 0 |
| trim-b | 17694 | 22591 | 1891 | 4141 | 19 | 82 | 238 | 0 |
| reuse | 22607 | 27494 | 1891 | 4139 | 19 | 82 | 0 | 6 |
| both | 18033 | 22881 | 1892 | 4142 | 19 | 82 | 238 | 6 |
| both-b | 17799 | 22710 | 1891 | 4144 | 19 | 82 | 238 | 6 |
| exact | 18674 | 23559 | 916 | 5162 | 28 | 28 | 238 | 6 |
| exact-b | 16752 | 21661 | 916 | 5169 | 28 | 28 | 238 | 6 |
| lean | 18225 | 23059 | 915 | 5194 | 28 | 28 | 238 | 6 |
| balanced | 17504 | 22377 | 915 | 5161 | 28 | 28 | 238 | 6 |
| balanced-b | 17344 | 22239 | 915 | 5161 | 28 | 28 | 238 | 6 |
| low | 21867 | 26763 | 914 | 3249 | 12 | 124 | 238 | 6 |
| low-b | 22014 | 26917 | 915 | 3249 | 12 | 124 | 238 | 6 |
| chunk | 21903 | 26771 | 914 | 3249 | 12 | 124 | 238 | 6 |
| chunk-b | 22057 | 26974 | 915 | 3249 | 12 | 124 | 238 | 6 |
| mid | 20806 | 25683 | 915 | 3889 | 17 | 94 | 238 | 6 |
| mid-b | 21387 | 26207 | 915 | 3889 | 17 | 94 | 238 | 6 |
| mid-queue | 19263 | 24082 | 995 | 3889 | 17 | 94 | 238 | 6 |
| mid-queue-b | 18829 | 23662 | 994 | 3888 | 17 | 94 | 238 | 6 |

control = original settings; trim and reuse isolate each neural optimization; both combines them. exact adds metadata-based GPU cache sizing. lean changes only the RAM prefetch percentage to 0. balanced changes only the GPU percentage to 40 (still fits all 28). low lowers that to 15. chunk changes only query slice size from 512 to 256 against low. mid uses GPU 20 versus low 15. mid-queue enables RAM read-ahead at 3 percent versus mid 0. A suffix denotes a repeat. The first exact run had a 1.496 s RGB/MP4 outlier during concurrent workspace validation. Report both runs.

For a compromise on this machine use mid-queue (RAM 3, VRAM 20). For speed use balanced (RAM 0, VRAM 40). For lower VRAM use low (RAM 0, VRAM 15). Keep the default 512 query slice: the alternate slice did not lower the observed peak on this workload.
