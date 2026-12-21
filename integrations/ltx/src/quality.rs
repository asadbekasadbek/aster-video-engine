//! Bounded one-second quality experiments; no scene/identity or efficiency claims.
use crate::{
    inference,
    reference::{
        regional_vae::{Persistence, Scope},
        revision_cache,
        scene_cache::file_digest,
    },
    weights::{self, Result},
};
use aster_core::{mp4, video::VideoSpec};
use candle_core::Device;
use candle_video::utils::deterministic_rng::Pcg32;
use sha2::{Digest, Sha256};
use std::{
    fs::{File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};

#[derive(Debug, Clone, Copy)]
pub struct Profile {
    pub width: usize,
    pub height: usize,
    pub normalized_noise: bool,
    pub text_tokens: usize,
}
impl Profile {
    pub fn named(name: &str) -> Result<Self> {
        let base = Self {
            width: 384,
            height: 256,
            normalized_noise: true,
            text_tokens: 128,
        };
        Ok(match name {
            "legacy" => Self {
                normalized_noise: false,
                ..base
            },
            "corrected" => base,
            "native576" => Self {
                width: 576,
                height: 384,
                ..base
            },
            "native576-t5-256" | "text576-fullvae" => Self {
                width: 576,
                height: 384,
                text_tokens: 256,
                ..base
            },
            "text960-fullvae" => Self {
                width: 960,
                height: 640,
                text_tokens: 256,
                ..base
            },
            "reference960-fullvae" | "reference960-3s-fullvae" | "reference960-4s-fullvae" => {
                Self {
                    width: 960,
                    height: 544,
                    text_tokens: 256,
                    ..base
                }
            }
            "reference13b-704-fullvae"
            | "reference13b-704-2s-fullvae"
            | "reference704"
            | "reference704-fullvae"
            | "reference704-3s-fullvae" => Self {
                width: 704,
                height: 384,
                text_tokens: 256,
                ..base
            },
            _ => {
                return Err(
                    "quality profiles:legacy|corrected|native576|native576-t5-256|reference13b-multiscale-2s|reference13b-704-fullvae|reference13b-704-2s-fullvae|reference704|reference704-fullvae|reference704-3s-fullvae|reference960-fullvae|reference960-3s-fullvae|reference960-4s-fullvae|text576-fullvae|text960-fullvae"
                        .into(),
                );
            }
        })
    }
}

pub(crate) fn model_frames(profile: &str) -> usize {
    match profile {
        "reference13b-multiscale-2s" | "reference13b-704-2s-fullvae" => 49,
        "reference704-3s-fullvae" | "reference960-3s-fullvae" => 73,
        "reference960-4s-fullvae" | "reference13b-multiscale-4s" => 97,
        _ => 25,
    }
}

pub struct Options<'a> {
    pub seed: u64,
    pub image: Option<&'a Path>,
    pub export: mp4::ExportOptions,
    pub keyframes: Option<&'a Path>,
    /// Optional lossless RGB24 tap before resizing and H.264 compression.
    pub native_rgb: Option<&'a Path>,
}

pub(crate) fn rgb_tap(path: Option<&Path>) -> Result<Option<File>> {
    path.map(|p| {
        if p.extension().and_then(|s| s.to_str()) != Some("rgb") {
            return Err("native RGB output must be a new .rgb file".into());
        }
        Ok(File::create_new(p)?)
    })
    .transpose()
}

#[derive(Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Keyframe {
    pub(crate) frame: usize,
    pub(crate) image: PathBuf,
}

fn parse_keyframes(data: &[u8], folder: &Path, frames: usize) -> Result<Vec<Keyframe>> {
    let mut keys: Vec<Keyframe> = serde_json::from_slice(data)?;
    if !(1..=5).contains(&keys.len())
        || keys[0].frame == 0
        || keys.last().is_some_and(|key| key.frame >= frames)
        || keys.windows(2).any(|pair| pair[0].frame >= pair[1].frame)
    {
        return Err(
            "supply 1..=5 strictly ordered keyframes after frame zero within the output".into(),
        );
    }
    for key in &mut keys {
        if key.image.as_os_str().is_empty() {
            return Err("keyframe image path cannot be empty".into());
        }
        key.image = folder.join(&key.image);
    }
    Ok(keys)
}

pub(crate) fn read_keyframes(manifest: &Path, frames: usize) -> Result<Vec<Keyframe>> {
    let file = File::open(manifest)?;
    let meta = file.metadata()?;
    const LIMIT: u64 = 16 * 1024;
    if !meta.is_file() || meta.len() > LIMIT {
        return Err("keyframe manifest must be a regular JSON file <=16 KiB".into());
    }
    let mut data = Vec::new();
    file.take(LIMIT + 1).read_to_end(&mut data)?;
    if data.len() as u64 > LIMIT {
        return Err("keyframe manifest exceeds 16 KiB".into());
    }
    let keys = parse_keyframes(&data, manifest.parent().unwrap_or(Path::new("")), frames)?;
    for key in &keys {
        validate_image_file(&key.image)?;
    }
    Ok(keys)
}

pub fn generate(
    prompt: &str,
    models: &Path,
    output: &Path,
    ffmpeg: &Path,
    profile: &str,
    options: Options<'_>,
) -> Result<()> {
    let Options {
        seed,
        image,
        export,
        keyframes,
        native_rgb,
    } = options;
    let experiment = |name: &str| -> Result<bool> {
        match std::env::var(name).as_deref() {
            Ok("0") | Err(std::env::VarError::NotPresent) => Ok(false),
            Ok("1") => Ok(true),
            _ => Err(format!("{name} must be 0 or 1").into()),
        }
    };
    let grouped_timesteps = experiment("ASTER_EXPERIMENT_GROUPED_TIMESTEPS")?;
    let fused_softmax = experiment("ASTER_EXPERIMENT_FUSED_SELF_SOFTMAX")?;
    let stream_tiles = experiment("ASTER_EXPERIMENT_VAE_STREAM_TILES")?;
    let uncached_verify = experiment("ASTER_EXPERIMENT_UNCACHED_VERIFY")?;
    let probe_h2d = experiment("ASTER_EXPERIMENT_PROBE_H2D")?;
    let reuse_stg_prefix = experiment("ASTER_EXPERIMENT_STG_PREFIX")?;
    let layerwise_guidance = experiment("ASTER_EXPERIMENT_LAYERWISE_GUIDANCE")?;
    let multiscale = matches!(
        profile,
        "reference13b-multiscale-2s" | "reference13b-multiscale-4s"
    );
    if (reuse_stg_prefix || layerwise_guidance) && !multiscale {
        return Err("guidance experiments require a reference13b-multiscale profile".into());
    }
    if fused_softmax && !cfg!(feature = "teacher-cuda") {
        return Err("fused self-attention softmax requires a teacher-cuda build".into());
    }
    let reference_2b = image.is_some() && !profile.starts_with("reference13b");
    if probe_h2d
        && (!cfg!(all(windows, feature = "cuda")) || !reference_2b || !weights::streaming()?)
    {
        return Err("transfer probe requires Windows, CUDA and streamed 2B image-to-video".into());
    }
    if uncached_verify && (!cfg!(windows) || !reference_2b) {
        return Err(
            "uncached verification experiment requires Windows and 2B image-to-video".into(),
        );
    }
    if (grouped_timesteps || fused_softmax) && !reference_2b {
        return Err("timestep and self-attention experiments require 2B image-to-video".into());
    }
    let temporal_tiling = !multiscale && !profile.ends_with("-fullvae");
    let mut p = if multiscale {
        Profile::named("reference13b-704-fullvae")?
    } else {
        Profile::named(profile)?
    };
    if export.is_portrait() {
        std::mem::swap(&mut p.width, &mut p.height);
    }
    let scope = Scope::from_env(
        reference_2b && !temporal_tiling && weights::streaming()?,
        [p.height, p.width],
    )?;
    let (scope_name, revision) = match scope {
        Scope::Standard => ("standard", None),
        Scope::Global => ("global", None),
        Scope::Local(revision) => ("local", Some(revision)),
    };
    if keyframes.is_some() && (image.is_none() || temporal_tiling || revision.is_some()) {
        return Err(
            "keyframes require an image, a full temporal VAE profile and no local revision mode"
                .into(),
        );
    }
    if stream_tiles && (!reference_2b || temporal_tiling || !weights::streaming()?) {
        return Err("VAE tile streaming experiment requires 2B image-to-video, a fullvae profile and stream mode".into());
    }
    if multiscale {
        return crate::reference::multiscale::generate(
            prompt,
            models,
            output,
            ffmpeg,
            options,
            crate::reference::multiscale::Settings {
                profile,
                reuse_stg_prefix,
                layerwise_guidance,
            },
        );
    }
    let dev = matches!(
        profile,
        "reference13b-704-fullvae" | "reference13b-704-2s-fullvae"
    );
    if dev && !weights::streaming()? {
        return Err("13B requires ASTER_WEIGHT_MODE=stream".into());
    }
    let (name, hash, bytes) = if dev {
        (
            "ltxv-13b-0.9.8-dev",
            "56b39a874ef9d0c7ad4099954f0ee4fa7e600ce83a24b3736f9e12223e7c71be",
            28579183340u64,
        )
    } else {
        (
            "ltxv-2b-0.9.8-distilled",
            "76aa8c4786af752fa6f951947129d5290c3c6c0b2fadcadea6b5e114ae2cad8f",
            6340744492,
        )
    };
    let sigmas = if dev {
        crate::reference::latent::dev_sigmas()
            .iter()
            .map(f32::to_string)
            .collect::<Vec<_>>()
            .join(",")
    } else {
        "1,0.9937,0.9875,0.9812,0.9750,0.9094,0.7250".into()
    };
    let steps = if dev { 30 } else { 7 };
    let model_frames = model_frames(profile);
    let (output_frames, tile) = if model_frames >= 49 {
        (model_frames - 1, 256)
    } else {
        (model_frames, 512)
    };
    let keyframes = keyframes
        .map(|manifest| read_keyframes(manifest, output_frames))
        .transpose()?
        .unwrap_or_default();
    let spec = VideoSpec {
        width: p.width,
        height: p.height,
        frames: output_frames,
        fps_num: 24,
        fps_den: 1,
    };
    let output_spec = export.output_spec(spec)?;
    aster_core::planner::validate_prompt(prompt)?;
    if profile.starts_with("text") && image.is_some() {
        return Err("text-only profile cannot use an image".into());
    }
    if profile.starts_with("reference") && image.is_none() {
        return Err("reference profiles require --image".into());
    }
    if output.exists()
        || output.extension().and_then(|s| s.to_str()) != Some("mp4")
        || !ffmpeg.is_file()
    {
        return Err("need new MP4 and installed FFmpeg".into());
    }
    // Conservative admission, not a claim to account for every CUDA allocation.
    let mut query = Command::new("nvidia-smi");
    query.args([
        "--id=0",
        "--query-gpu=memory.free",
        "--format=csv,noheader,nounits",
    ]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        query.creation_flags(0x08000000);
    }
    let free = query.output()?;
    if !free.status.success() {
        return Err("cannot verify available GPU memory".into());
    }
    let free: u64 = std::str::from_utf8(&free.stdout)?.trim().parse()?;
    let required = if p.width.max(p.height) > 384 {
        10240
    } else {
        7168
    };
    if free < required {
        return Err(format!(
            "quality profile requires {required}MiB free headroom; observed {free}"
        )
        .into());
    }
    let mut tap = rgb_tap(native_rgb)?;
    let mut record = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output.with_extension("params.txt"))?;
    writeln!(record, "grouped_timesteps={grouped_timesteps}")?;
    writeln!(record, "generation_scope={scope_name}")?;
    writeln!(
        record,
        "fused_self_softmax={fused_softmax}\nvae_stream_tiles={stream_tiles}"
    )?;
    writeln!(
        record,
        "uncached_verify={uncached_verify}\nprobe_h2d={probe_h2d}"
    )?;
    if let Some((path, scale)) = crate::lora::request() {
        writeln!(
            record,
            "lora_target=see_adapter_tensor_keys\nlora_file={path:?}\nlora_scale={scale}"
        )?;
    }
    writeln!(
        record,
        "status=planned\nprofile={profile}\nprompt={prompt:?}\nseed={seed}\nrng=PCG32-stream1442695040888963407-not-torch-generator\nmodel={name}\nmodel_sha256={hash}\ntext_encoder=t5-v1_1-xxl-encoder-Q5_K_M.gguf\ntext_encoder_sha256=b51cbb10b1a7aac6dd1c3b62f0ed908bfd06e0b42d2f3577d43e061361f51dae\ntext_max_tokens={}\nwidth={}\nheight={}\nframes={output_frames}\nmodel_frames={model_frames}\nfps=24\nprecision_dit_vae=BF16\nprecision_scheduler=F32\nweight_quantization=none-for-DiT-VAE,T5-Q5_K_M\nsigmas={sigmas},terminal0\nscheduler=FlowMatchEuler-explicit-sigmas-no-terminal-stretch\nsteps={steps}\nCFG=1\nSTG=0\nstochastic_sampling=false\nnegative_prompt=unused-CFG1\ndecode_timestep=0.05\ndecode_noise_scale=0.025\nnoise_before_denormalization={}\nvae=checkpoint-bundled-per-channel-normalization\nvae_spatial_tile={tile}\nvae_temporal_tile=16-stride8\nvae_slicing=true\npasses=1\nlearned_upscaler=false\nprompt_enhancement=false\ninitial_free_gpu_mib={free}\ntelemetry=sampled-device-wide-stdout-log\n",
        p.text_tokens, p.width, p.height, p.normalized_noise
    )?;
    let monitor = crate::telemetry::Monitor::start();
    writeln!(
        record,
        "weight_mode={}",
        if weights::streaming()? {
            "stream"
        } else {
            "resident"
        }
    )?;
    writeln!(
        record,
        "output_width={}\noutput_height={}\nh264_crf={}",
        output_spec.width,
        output_spec.height,
        export.quality.crf()
    )?;
    let device = Device::new_cuda(0)?;
    let start = Instant::now();
    let model = if dev {
        std::env::var_os("ASTER_13B_CHECKPOINT")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                models
                    .with_file_name("ltxv-13b-0.9.8-dev")
                    .join(format!("{name}.safetensors"))
            })
    } else {
        models.join(format!("{name}.safetensors"))
    };
    let t5 = models.join("text_encoder_gguf/t5-v1_1-xxl-encoder-Q5_K_M.gguf");
    for (component, path, bytes, hash) in [
        ("ltx", model.as_path(), bytes, hash),
        (
            "t5",
            t5.as_path(),
            3_386_856_640,
            "b51cbb10b1a7aac6dd1c3b62f0ed908bfd06e0b42d2f3577d43e061361f51dae",
        ),
    ] {
        let verify_start = Instant::now();
        weights::verify_with_io(path, bytes, hash, uncached_verify)?;
        if crate::telemetry::profiling() {
            println!(
                "profile_verify component={component} uncached={uncached_verify} bytes={bytes} elapsed_ms={}",
                verify_start.elapsed().as_millis()
            );
        }
    }
    let generation = Instant::now();
    let mut stage = generation;
    let encode_base_text = |stage: &mut Instant| -> Result<_> {
        let text = inference::encode_prompt_tokens(prompt, models, p.text_tokens)?;
        println!(
            "stage=text_encoded process_peak_working_set_bytes={:?}",
            aster_core::memory::peak_working_set_bytes()?
        );
        crate::telemetry::stage(&device, stage, "text_encoder")?;
        Ok(text)
    };
    let mut rng = Pcg32::new(seed, 1442695040888963407);
    let mut cache = None;
    let mut entry = None;
    let mut retained_reference = None;
    let (latents, replacement) = if let Some(image) = image {
        validate_image_file(image)?;
        let image_digest = file_digest(image)?;
        writeln!(
            record,
            "mode=image-to-video\nimage_path={}\nimage_sha256={:x}\nimage_resize=lanczos-aspect-fill-center-crop\nconditioning_strength=1\nimage_conditioning_noise=0",
            image.display(),
            sha2::digest::Output::<Sha256>::from(image_digest)
        )?;
        if let Some(path) = revision.as_ref().and_then(|r| r.cache_dir.as_deref()) {
            let store = revision_cache::Cache::new(
                path,
                revision_cache::Source {
                    prompt,
                    image_digest: &image_digest,
                    profile,
                    model_digest: hash,
                    seed,
                    size: [p.height, p.width],
                    frames: model_frames,
                },
                models,
                ffmpeg,
                &device,
            )?;
            entry = store.load()?;
            cache = Some(store);
            writeln!(record, "revision_source_reused={}", entry.is_some())?;
            crate::telemetry::stage(&device, &mut stage, "revision_cache_read")?;
        }
        let (reference, text) = if let Some(saved) = &entry {
            (saved.reference.clone(), None)
        } else {
            let text = encode_base_text(&mut stage)?;
            let input = load_image(ffmpeg, image, p.height, p.width)?;
            if cache.is_some() && file_digest(image)? != image_digest {
                return Err("source image changed while opening the revision cache".into());
            }
            let reference = crate::reference::latent::encode_frame_sized(
                &model,
                &input,
                &device,
                [p.height, p.width],
            )?;
            crate::telemetry::stage(&device, &mut stage, "image_and_vae_encoder")?;
            (reference, Some(text))
        };
        let mut timed = Vec::with_capacity(keyframes.len());
        for key in keyframes {
            let digest = file_digest(&key.image)?;
            let frame = load_image(ffmpeg, &key.image, p.height, p.width)?;
            if file_digest(&key.image)? != digest {
                return Err("keyframe changed while it was being read".into());
            }
            let latent = crate::reference::latent::encode_frame_sized(
                &model,
                &frame,
                &device,
                [p.height, p.width],
            )?;
            writeln!(
                record,
                "conditioning_keyframe={} image={:?} sha256={:x}",
                key.frame,
                key.image,
                sha2::digest::Output::<Sha256>::from(digest)
            )?;
            timed.push((key.frame, latent));
        }
        if !timed.is_empty() {
            crate::telemetry::stage(&device, &mut stage, "keyframe_vae_encoder")?;
        }
        monitor.set_stage(crate::telemetry::GpuStage::Denoise);
        let denoise = |text: &(candle_core::Tensor, candle_core::Tensor), rng: &mut Pcg32| {
            crate::reference::latent::denoise_model(
                crate::reference::latent::Request {
                    model: &model,
                    text,
                    reference: Some(&reference),
                    frames: model_frames,
                },
                &device,
                rng,
                [p.height, p.width],
                crate::reference::latent::DenoiseOptions {
                    dev,
                    grouped_timesteps,
                    fused_softmax,
                    probe_h2d,
                    keyframes: &timed,
                },
            )
        };
        let base = if let Some(text) = text {
            let base_start = Instant::now();
            let base = denoise(&text, &mut rng)?;
            if revision.is_some() && crate::telemetry::profiling() {
                println!(
                    "profile_revision=dit_base elapsed_ms={}",
                    base_start.elapsed().as_millis()
                );
            }
            base
        } else {
            println!("revision_base=restored skipped=text_encoder,image_encoder,dit");
            entry
                .as_ref()
                .ok_or("missing cached original latent")?
                .base
                .clone()
        };
        let replacement = revision
            .as_ref()
            .map(|revision| -> Result<_> {
                writeln!(record, "latent_revision={revision:?}")?;
                let candidate = cache
                    .as_ref()
                    .map(|cache| cache.candidate(&revision.prompt, &reference))
                    .transpose()?;
                if entry.is_some()
                    && let Some(candidate) = &candidate
                    && let Some(latents) = candidate.load()?
                {
                    writeln!(record, "revision_candidate_reused=true")?;
                    println!("revision_edit=restored skipped=text_encoder,dit");
                    return Ok(latents);
                }
                let mut edit_rng = Pcg32::new(seed, 1442695040888963407);
                let text =
                    inference::encode_prompt_tokens(&revision.prompt, models, p.text_tokens)?;
                let edit_start = Instant::now();
                let latents = denoise(&text, &mut edit_rng)?;
                if crate::telemetry::profiling() {
                    println!(
                        "profile_revision=dit_edit elapsed_ms={}",
                        edit_start.elapsed().as_millis()
                    );
                }
                if let Some(candidate) = candidate {
                    candidate.save(&latents)?;
                }
                writeln!(record, "revision_candidate_reused=false")?;
                Ok(latents)
            })
            .transpose()?;
        if cache.is_some() {
            retained_reference = Some(reference);
        }
        (base, replacement)
    } else {
        let (embeddings, mask) = encode_base_text(&mut stage)?;
        writeln!(record, "mode=text-to-video")?;
        monitor.set_stage(crate::telemetry::GpuStage::Denoise);
        let latents = inference::denoise(
            &model,
            embeddings,
            mask,
            &device,
            &mut rng,
            [model_frames, p.height, p.width],
        )?;
        (latents, None)
    };
    crate::telemetry::stage(&device, &mut stage, "denoise")?;
    writeln!(record, "vae_temporal_tiling_enabled={temporal_tiling}")?;
    monitor.set_stage(crate::telemetry::GpuStage::VaeDecode);
    let pixel_mask = revision.as_ref().and_then(|revision| revision.mask);
    let persistence = cache
        .as_ref()
        .zip(retained_reference)
        .map(|(cache, reference)| Persistence {
            cache,
            reference,
            entry,
        });
    let (prior, video) = if let Some((revision, replacement)) = revision.zip(replacement) {
        revision.decode(
            &model,
            [latents, replacement],
            &device,
            &mut rng,
            stream_tiles,
            persistence,
        )?
    } else {
        (
            None,
            inference::decode_quality_options(
                &model,
                latents,
                &device,
                &mut rng,
                p.normalized_noise,
                temporal_tiling,
                stream_tiles,
            )?,
        )
    };
    crate::telemetry::stage(&device, &mut stage, "vae_decoder")?;
    monitor.set_stage(crate::telemetry::GpuStage::Other);
    if video.dims() != [1, 3, model_frames, p.height, p.width] {
        return Err("quality decoded shape mismatch".into());
    }
    let composite = pixel_mask
        .zip(prior.as_ref())
        .map(|(mask, prior)| (mask.raster(p.width, p.height), prior));
    if pixel_mask.is_some() && composite.is_none() {
        return Err("masked revision requires decoded original frames".into());
    }
    let mut masked_rgb_hash = composite.as_ref().map(|_| Sha256::new());
    mp4::encode_with_options(ffmpeg, output, spec, export, |writer| {
        for i in 0..output_frames {
            let mut rgb = inference::frame_rgb(&video, i)?;
            if let Some(((alpha, prior), hash)) = composite.as_ref().zip(masked_rgb_hash.as_mut()) {
                let source = inference::frame_rgb(prior, i)?;
                crate::reference::revision_review::compose_rgb(&source, &mut rgb, alpha)?;
                hash.update(&rgb);
            }
            if let Some(file) = &mut tap {
                file.write_all(&rgb)?;
            }
            writer.write_frame(i, &rgb)?;
        }
        Ok(())
    })?;
    crate::telemetry::stage(&device, &mut stage, "rgb_and_mp4")?;
    if let Some(hash) = masked_rgb_hash {
        let digest = hash.finalize();
        println!("masked_rgb_before_encoding_sha256={digest:x}");
        writeln!(record, "masked_rgb_before_encoding_sha256={digest:x}")?;
    }
    let summary = format!(
        "status=generated_not_quality_accepted elapsed_ms={} generation_ms={} process_peak_working_set_bytes={:?}",
        start.elapsed().as_millis(),
        generation.elapsed().as_millis(),
        aster_core::memory::peak_working_set_bytes()?
    );
    println!(
        "{summary} profile={profile} seed={seed} width={} height={} frames={output_frames}",
        output_spec.width, output_spec.height
    );
    writeln!(record, "{summary}")?;
    record.sync_all()?;
    Ok(())
}

pub(crate) fn load_image(
    ffmpeg: &Path,
    image: &Path,
    height: usize,
    width: usize,
) -> Result<candle_core::Tensor> {
    validate_image_file(image)?;
    let output = Command::new(ffmpeg).args(["-v", "error", "-nostdin", "-i"]).arg(image)
        .args(["-vf", &format!("scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,crop={width}:{height}"), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]).output()?;
    if !output.status.success() || output.stdout.len() != width * height * 3 {
        return Err("reference image decode failed or wrong extent".into());
    }
    image_tensor(&output.stdout, height, width)
}

fn validate_image_file(image: &Path) -> Result<()> {
    let metadata = std::fs::metadata(image)?;
    if !metadata.is_file() || metadata.len() > 20 * 1024 * 1024 {
        return Err("reference must be an image file <=20MiB".into());
    }
    Ok(())
}

fn image_tensor(bytes: &[u8], height: usize, width: usize) -> Result<candle_core::Tensor> {
    if !crate::reference::latent::supports_reference_size([height, width])
        || bytes.len() != height * width * 3
    {
        return Err("invalid image dimensions/extent".into());
    }
    let pixels: Vec<f32> = bytes.iter().map(|v| *v as f32 / 127.5 - 1.).collect();
    Ok(
        candle_core::Tensor::from_vec(pixels, (height, width, 3), &Device::Cpu)?
            .permute((2, 0, 1))?
            .unsqueeze(0)?
            .unsqueeze(2)?
            .contiguous()?,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_rgb_is_opt_in_and_cannot_replace_an_existing_file() -> Result<()> {
        assert!(rgb_tap(None)?.is_none());
        assert!(rgb_tap(Some(Path::new("clip.mp4"))).is_err());
        let path = PathBuf::from(format!("target/test-output-{}.rgb", std::process::id()));
        let path = if Path::new("target").is_dir() {
            path
        } else {
            PathBuf::from(path.file_name().unwrap())
        };
        let mut f = rgb_tap(Some(&path))?.unwrap();
        f.write_all(&[1, 2, 3])?;
        drop(f);
        assert!(rgb_tap(Some(&path)).is_err());
        assert_eq!(std::fs::read(&path)?, [1, 2, 3]);
        std::fs::remove_file(path)?;
        Ok(())
    }
    use candle_core::Tensor;
    #[test]
    fn keyframe_manifest_binds_order_to_output_and_resolves_paths() -> Result<()> {
        let dir = Path::new("reference");
        let keys = parse_keyframes(br#"[{"frame":5,"image":"door.png"}]"#, dir, 9)?;
        assert_eq!(keys[0].frame, 5);
        assert_eq!(keys[0].image, dir.join("door.png"));
        for data in [
            "[]",
            r#"[{"frame":0,"image":"a"}]"#,
            r#"[{"frame":9,"image":"a"}]"#,
            r#"[{"frame":2,"image":"a"},{"frame":2,"image":"b"}]"#,
            r#"[{"frame":4,"image":"a"},{"frame":2,"image":"b"}]"#,
        ] {
            assert!(parse_keyframes(data.as_bytes(), dir, 9).is_err());
        }
        Ok(())
    }
    #[test]
    fn four_second_profile_accepts_five_ordered_actions_within_96_frames() -> Result<()> {
        let name = "reference960-4s-fullvae";
        let p = Profile::named(name)?;
        assert_eq!((p.width, p.height, model_frames(name)), (960, 544, 97));
        assert!(inference::quality_small_tiles(13));
        let data = br#"[{"frame":20,"image":"open.png"},{"frame":42,"image":"step.png"},{"frame":62,"image":"seated.png"},{"frame":78,"image":"shut.png"},{"frame":95,"image":"roll.png"}]"#;
        assert_eq!(
            parse_keyframes(data, Path::new(""), model_frames(name) - 1)?.len(),
            5
        );
        Ok(())
    }
    #[test]
    fn image_input_shape_range_and_extent() {
        let mut pixels = vec![0_u8; 256 * 384 * 3];
        pixels[0] = 255;
        let t = image_tensor(&pixels, 256, 384).unwrap();
        assert_eq!(t.dims(), [1, 3, 1, 256, 384]);
        assert_eq!(t.flatten_all().unwrap().to_vec1::<f32>().unwrap()[0], 1.);
        assert_eq!(t.min_all().unwrap().to_scalar::<f32>().unwrap(), -1.);
        assert!(image_tensor(&pixels[..12], 256, 384).is_err());
        assert_eq!(
            image_tensor(&pixels, 384, 256).unwrap().dims(),
            [1, 3, 1, 384, 256]
        );
        assert!(image_tensor(&pixels, 128, 768).is_err());
    }
    #[test]
    fn profiles_are_bounded_and_noise_is_mixed_in_normalized_space() {
        assert!(Profile::named("13b").is_err());
        assert_eq!(Profile::named("native576").unwrap().width, 576);
        let x = Tensor::new(&[2_f32], &Device::Cpu).unwrap();
        let n = Tensor::new(&[4_f32], &Device::Cpu).unwrap();
        let official = inference::mix_decode_noise(&x, &n)
            .unwrap()
            .affine(3., 5.)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()[0];
        let old = inference::mix_decode_noise(&x.affine(3., 5.).unwrap(), &n)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()[0];
        assert!((official - 11.15).abs() < 1e-5);
        assert!((old - 10.825).abs() < 1e-5);
    }
}
