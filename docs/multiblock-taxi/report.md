# LTX-Video 2B multi-block action experiment

## Reproduction

Run the native CUDA worker from the project root with the 0.9.8 distilled 2B weights and FFmpeg on PATH. The local experiment directory is `artifacts/multiblock-taxi`. It holds the media, model outputs, per-segment command parameters, logs, decoded frame sheets and SHA-bound visual observations. Window definitions and the exact two training configurations are preserved beside this report. Copy those three JSON files to the experiment directory to resolve media paths. Supply the local generated fixtures referenced in windows.json to reproduce the split.

```powershell
$d = 'artifacts/multiblock-taxi'
$w = 'target/ltx/release/aster-ltx.exe'
$m = 'models/ltx-0.9.8-2b'
$env:ASTER_WEIGHT_MODE = 'stream'
$env:ASTER_PREFETCH = '1'
$env:ASTER_PREFETCH_RAM_PERCENT = '3'
$env:ASTER_PREFETCH_VRAM_PERCENT = '20'
$env:ASTER_T5_TRIM_PADDING = '1'
& $w prepare-actions "$d/windows.json" "$d/splits-new"
& $w train-lora $m "$d/splits-new/train.json" "$d/first.safetensors" 1 --attention "$d/C.json"
& $w train-lora $m "$d/splits-new/train.json" "$d/fourth.safetensors" 3 --attention "$d/C.json" "$d/first.safetensors"
& $w review-actions "$d/market-C.review.json"
```

## Training and data

Eight nine-frame windows at 384 × 256 supply one pass across the training set. Each window carries its own sampling rate for frame selection and temporal coordinates. Split preparation checks source identifiers, scene identifiers, exact file digests and decodability. This prevents known overlap; recompressions with misleading identifiers still require human review. Two validation windows were reserved and decoded. The fixed configuration was chosen before test generation, without validation-based selection.

Weights are streamed into the BF16 frozen DiT. F32 A/B matrices receive SGD updates from the flow velocity MSE. Rank and alpha are 8, learning rate is 0.05, batch size is 1, accumulation is 2. Four updates covered eight windows. The multi-block run trained Q/K/V/output in blocks 24 and 27, crossing frozen blocks 25 and 26. The single-block matched run used the same data order, RNG and optimizer settings. Mixed precision, streamed frozen weights, query-sliced attention and accumulation are active. This run retained the trainable suffix graph on GPU. Activation recomputation and CPU offload of backward activations remain unmeasured alternatives for longer suffixes.

| Training | Step time | Maximum sampled device VRAM | Peak process working set | Last velocity MSE |
| --- | ---: | ---: | ---: | ---: |
| Matched block 27 | 19.52–19.78 s | 3287 MiB | 1,236,541,440 B | 1.55177259 |
| Blocks 24, 27 (1 + 3) | 19.65–20.34 s | 5270 MiB | 1,238,421,504 B | 1.55163467 |

For two blocks, trainable parameters occupy 1,048,576 bytes, gradients another 1,048,576 bytes; plain SGD has zero moment bytes. At the fourth update all 16 matrix gradients had finite nonzero norms. The four losses correspond to different windows and noise samples. They do not measure held-out action accuracy. GPU memory is sampled device-wide; very brief spikes may be missed.

### Media provenance

- Local Aster-generated footage of the blue-jacket pedestrian supplied arm rise and approaching-car training windows. The station and market anchors are separate held-out scenes.
- US Army Signal Corps archival footage and US Department of Energy official footage have public-domain source records preserved in the experiment directory. The archival sedan already has an open rear door at entry. The shot cuts before a verified closure. The training labels record the visible approach, entry and holding actions. [Army footage](https://commons.wikimedia.org/wiki/File:Eisenhower_Visits_Patton%27s_Grave,_Luxembourg,_1946-09-28-ADC-6219.ogv) · [Department of Energy footage](https://commons.wikimedia.org/wiki/File:Dr._Dave_Danielson_Test_Drives_a_Fuel_Cell_Electric_Vehicle.webm)
- Validation includes an Aster-generated arm raise and a sampled laboratory door experiment. The latter is Movie S3 by Tang, Nicolle, Pantelic, Klettner, Su, Kalliomäki, Saarinen, Koskela, Reijula, Mustakallio, Cheong, Sekhar and Tham. Attribution and source metadata are retained. The extracted window was resampled and cropped. [Movie S3](https://doi.org/10.1371/journal.pone.0066663.s003) · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)

## Held-out generation

Each trial uses three connected 72-frame segments at 704 × 384, 24 FPS, seven Euler steps, CFG 1 and full-temporal VAE decode. For each scene all arms receive the same first anchor, prompts and segment seeds (301/302/303 or 409/410/411). Later segments receive their own preceding final frame, so any drift accumulates. Nine-second clips were concatenated without re-encoding. The two seeds use different scenes, so this experiment cannot isolate seed sensitivity from scene difficulty.

A uses the base, B the previously trained silk block-27 adapter, C the new action-trained blocks 24 and 27. Bmatched isolates the effect of adding block 24 by holding the action-training setup fixed. The manual review tool checks video SHA-256, decoded frame count and ordered evidence. It does not perform semantic recognition. An occlusion alone cannot verify entry. A camera move alone cannot establish departure. Scores are descriptive counts for these clips.

## Next controlled experiment

Obtain continuous licensed side views containing the hand on the handle, rear door rotation, seat entry and rear door closure, with stable car identity and visibility. Label the missing transitions explicitly. Test the existing start-frame conditioning against a Rust implementation of timed latent anchors for the same car in open, occupied and closed states. Keep prompt, input view, model, steps and seeds fixed. Evaluate motion between anchors; exclude supplied anchor frames as proof of the generated action. Track the hand and door as supporting evidence where visible. Depth and pose can constrain spatial layout but do not verify occupancy through occlusion. The official implementation demonstrates timed media conditioning and documents pose/depth control workflows. Local 2B compatibility for those controls remains to be tested. [Lightricks upstream](https://github.com/Lightricks/LTX-Video#for-video-generation-with-multiple-conditions)
Both new adapters use the same initialization seed. Matrices are drawn in block order, so the random initial A of block 27 differs when block 24 is present. Both runs begin with zero B and the same effective base weights. A stronger ablation would also match the shared initial A tensor and repeat training across seeds.

## Recorded comparisons

Times sum three worker segments. Elapsed includes startup and verification; the matched-control run resumed after an interruption with a cold cache. Excludes anchor creation, concatenation and review. The interrupted partial segment is excluded.

| Scene and arm | Generation (s) | Worker elapsed (s) | GPU peak (MiB) | Process peak (B) | Confirmed |
| --- | ---: | ---: | ---: | ---: | ---: |
| market-A | 106.58 | 121.26 | 3384 | 1177071616 | 2/7 |
| market-B | 105.95 | 120.66 | 3409 | 1177092096 | 2/7 |
| market-Bmatched | 124.64 | 190.91 | 3406 | 1176616960 | 2/7 |
| market-C | 104.65 | 119.25 | 3380 | 1177018368 | 2/7 |
| station-A | 106.26 | 121.03 | 3449 | 1177030656 | 1/7 |
| station-B | 105.74 | 120.47 | 3384 | 1176719360 | 1/7 |
| station-Bmatched | 127.16 | 142.77 | 3248 | 1171206144 | 1/7 |
| station-C | 104.74 | 119.08 | 3375 | 1177440256 | 1/7 |

On the market, every variant shows a hail and rightward departure. The car hides the pedestrian's body; no shot resolves the hand on the rear handle, a rotating panel or a seated person. At the station, the red-jacket pedestrian hails, then walks along the pavement as the yellow sedan passes. In Bmatched a door-shaped yellow panel appears separated from the vehicle. In C the dark upright shape is closer to another vehicle. No arm passes the full event chain. Clothing colour and environmental landmarks generally persist; distant or occluded faces prevent an identity claim. The additional training block shows no action or realism advantage here. Review used decoded overview frames at 2 FPS, supplemented for C by 8 FPS crops in the interaction interval. Ambiguous short events are recorded as unconfirmed. Per-clip review JSON is archived alongside this report; place a review next to its matching MP4 to verify it.

The base checkpoint was rehashed after training. SHA-256 remained 76aa8c4786af752fa6f951947129d5290c3c6c0b2fadcadea6b5e114ae2cad8f.

## Reproducibility audit

The original multi-block rollout uses the resumed checkpoint 4ece981905486686849d210dc836c34aaea81cd3e23082deaeec7e678f4d3c83e. On 16 November, four uninterrupted steps and a fresh one-plus-three sequence produced exactly the same SHA-256, 43b78c9e09fadc64c929a0f90ca20c12e1bfeb74d14a18157d56256edea3a337. Today's first step reproduced across the archived worker and the newly built worker, including a run via the ordinary CLI, but differed from the archived first step. Old binaries and checkpoint files are preserved. Cause of cross-session numeric drift remains open. The historical block-27 silk fixture also differs byte-for-byte on retraining. Distinguish this historical parity check from a same-environment resume check. The primary A/B/C trials were produced together; five matched-control segments were finished in the later session, an additional confound for that arm. No cross-day speed or pixel parity claim follows.

The continuous second multi-block trial took 124.25 s by the telemetry monitor, with a 5354 MiB device-wide sample peak and 1,158,873,088 B peak process working set. Earlier figures in the table pertain to the adapter actually used in the taxi videos.
The local visual comparisons market-comparison.mp4 and station-comparison.mp4 contain 216 frames at 1408 × 768. Top left is A, top right B, bottom left Bmatched, bottom right C. Uncombined full-resolution source videos remain beside them. Rechecked all eight training-window source hashes on 16 November. Runtime metadata and checkpoint hashes are in reproducibility.json.
Final test run on the independently trained fresh legacy fixture: 38 workspace tests and 38 worker tests passed, including CUDA gradients, upscaler, MP4 decode, checkpoint resume and adapter application. Both 3-step legacy runs hash to 2e52adcc8f3ec6152b03b5ba5f21530db893101ccdc03514c51fb5e2be0727d3. The archived result has a different hash. Original and saved regression 13B videos both decode to RGB SHA-256 56b95d977e68e514443b3d2dd8142ff1ef9871b1f05df5356ca2a568b1a8aa66. No new 13B training was run.
