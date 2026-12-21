//! 13B Dev two-pass image-conditioned inference; stages mirror the upstream 0.9.8 YAML.
use super::{
    latent,
    scene_cache::file_digest,
    transformer::{ForwardInput, LtxVideoTransformer3DModel, Timestep},
    upscaler,
};
use crate::{
    inference, quality, telemetry,
    weights::{self, Result},
};
use aster_core::{mp4, video::VideoSpec};
use candle_core::{DType, Device, Tensor};
use candle_video::{
    models::ltx_video::{configs::presets, t2v_pipeline::LtxPipeline},
    utils::deterministic_rng::Pcg32,
};
use sha2::Sha256;
use std::{
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};
const NEGATIVE: &str = "worst quality, inconsistent motion, blurry, jittery, distorted";
type Text = (Tensor, Tensor);

fn profile_branch<T>(
    device: &Device,
    scale: &str,
    step: usize,
    branch: &str,
    run: impl FnOnce() -> candle_core::Result<T>,
) -> candle_core::Result<T> {
    let start = Instant::now();
    let output = run()?;
    if telemetry::profiling() {
        device.synchronize()?;
        println!(
            "profile_branch scale={scale} step={step} branch={branch} elapsed_us={}",
            start.elapsed().as_micros()
        );
    }
    Ok(output)
}

fn guidance(sigma: f32, high: bool) -> (f64, f64, f64, &'static [usize]) {
    if high {
        return (1., 1., 1., &[27]);
    }
    let i = [1., 0.996, 0.9933, 0.9850, 0.9767, 0.9008, 0.6180]
        .iter()
        .position(|&s| s <= sigma)
        .unwrap_or(6);
    let blocks: &[&[usize]] = &[
        &[],
        &[11, 25, 35, 39],
        &[22, 35, 39],
        &[28],
        &[28],
        &[28],
        &[28],
    ];
    (
        [1., 1., 6., 8., 6., 1., 1.][i],
        [0., 0., 4., 4., 4., 2., 1.][i],
        [1., 1., 0.5, 0.5, 1., 1., 1.][i],
        blocks[i],
    )
}

struct Pass<'a> {
    model: &'a Path,
    device: &'a Device,
    positive: &'a Text,
    negative: &'a Text,
    photo: &'a Path,
    keyframes: &'a [(quality::Keyframe, [u8; 32])],
    frames: usize,
    ffmpeg: &'a Path,
    portrait: bool,
    monitor: &'a telemetry::Monitor,
    reuse_stg_prefix: bool,
    layerwise_guidance: bool,
}
impl Pass<'_> {
    fn run(&self, initial: Option<Tensor>, rng: &mut Pcg32) -> Result<Tensor> {
        let high = initial.is_some();
        let scale = if high { "high" } else { "low" };
        let (h, w) = if high { (14, 28) } else { (7, 14) };
        let (h, w) = if self.portrait { (w, h) } else { (h, w) };
        let d = self.device;
        let depth = (self.frames - 1) / 8 + 1;
        let size = [h * 32, w * 32];
        let mut stage = Instant::now();
        let image = quality::load_image(self.ffmpeg, self.photo, size[0], size[1])?;
        let reference = latent::encode_frame_sized(self.model, &image, d, size)?;
        let reference = LtxPipeline::pack_latents(&reference.to_device(d)?, 1, 1)?;
        let mut timed = Vec::with_capacity(self.keyframes.len());
        for (key, digest) in self.keyframes {
            let image = quality::load_image(self.ffmpeg, &key.image, size[0], size[1])?;
            if file_digest(&key.image)? != *digest {
                return Err("keyframe changed during multiscale generation".into());
            }
            timed.push((
                key.frame,
                latent::encode_frame_sized(self.model, &image, d, size)?,
            ));
        }
        telemetry::stage(d, &mut stage, &format!("{scale}_reference"))?;
        self.monitor.set_stage(telemetry::GpuStage::Denoise);
        let config = presets::v0_9_8_dev_13b();
        let net = LtxVideoTransformer3DModel::from_disk(&config.transformer, self.model, d, false)?;
        let steps = latent::dev_sigmas();
        let schedule = if high { &steps[17..] } else { &steps[..27] };
        let s = f64::from(schedule[0]);
        let noise = rng.randn((1, 128, depth, h, w), d)?;
        let start = match initial {
            Some(x) => (x.affine(1. - s, 0.)? + noise.affine(s, 0.)?)?,
            None => noise,
        };
        let mut x = LtxPipeline::pack_latents(&start, 1, 1)?;
        let mut coords = inference::coordinates(depth, h, w, 24, d)?;
        let mut extra = None;
        let mut extra_len = 0;
        if let Some((tokens, times)) = latent::timed_tokens(&timed, self.frames, [h, w], d)? {
            extra_len = tokens.dim(1)?;
            x = Tensor::cat(&[&tokens, &x], 1)?;
            coords = Tensor::cat(&[times, coords], 1)?;
            extra = Some(tokens);
            println!("scale={scale} fixed_keyframe_tokens={extra_len}");
        }
        drop(timed);
        let ref_len = h * w;
        let fixed = extra_len + ref_len;
        let sequence = extra_len + depth * ref_len;
        let tail = |x: &Tensor| x.narrow(1, fixed, (depth - 1) * ref_len);
        telemetry::stage(d, &mut stage, &format!("{scale}_dit_setup"))?;
        let profile = telemetry::profiling();
        for (i, &sigma) in schedule.iter().enumerate() {
            let step_start = Instant::now();
            let s = f64::from(sigma);
            let ref_noise = rng.randn(reference.shape(), d)?.affine(0.15 * s * s, 0.)?;
            let noisy_ref = (&reference + ref_noise)?;
            x = match &extra {
                Some(tokens) => Tensor::cat(&[tokens, &noisy_ref, &tail(&x)?], 1)?,
                None => Tensor::cat(&[noisy_ref, tail(&x)?], 1)?,
            };
            let input = x.to_dtype(DType::BF16)?;
            let mut time = vec![sigma * 1000.; sequence];
            time[..fixed].fill(0.);
            let time = Tensor::from_vec(time, (1, sequence), d)?;
            let positive_input = ForwardInput {
                latents: &input,
                text: &self.positive.0,
                timestep: Timestep::Dense(&time),
                mask: Some(&self.positive.1),
                grid: [depth, h, w],
                rope_scale: None,
                coords: Some(&coords),
            };
            let (cfg, stg, rescale, blocks) = guidance(sigma, high);
            let negative_input = (cfg > 1.).then_some(ForwardInput {
                text: &self.negative.0,
                mask: Some(&self.negative.1),
                ..positive_input
            });
            let (positive, negative_prediction, stg_prediction, continuation) =
                if self.layerwise_guidance {
                    let predictions = profile_branch(d, scale, i + 1, "layerwise", || {
                        net.forward_guidance_by_layer(
                            positive_input,
                            negative_input,
                            (stg > 0.).then_some(blocks),
                            self.reuse_stg_prefix,
                        )
                    })?;
                    (
                        predictions.positive,
                        predictions.negative,
                        predictions.stg,
                        None,
                    )
                } else {
                    let (prediction, continuation) =
                        profile_branch(d, scale, i + 1, "positive", || {
                            if self.reuse_stg_prefix && stg > 0. {
                                let (prediction, prefix) =
                                    net.forward_with_stg_prefix(positive_input, blocks)?;
                                Ok((prediction, Some(prefix)))
                            } else {
                                Ok((net.forward_guided(positive_input, &[])?, None))
                            }
                        })?;
                    (prediction, None, None, continuation)
                };
            let positive = positive.to_dtype(DType::F32)?;
            let mut pred = positive.clone();
            if let Some(negative_input) = negative_input {
                let neg = match negative_prediction {
                    Some(prediction) => prediction.to_dtype(DType::F32)?,
                    None => profile_branch(d, scale, i + 1, "negative", || {
                        net.forward_guided(negative_input, &[])?
                            .to_dtype(DType::F32)
                    })?,
                };
                let alpha = ((&positive * &neg)?.sum_all()?.to_scalar::<f32>()?)
                    / (neg.sqr()?.sum_all()?.to_scalar::<f32>()? + 1e-8);
                let base = neg.affine(f64::from(alpha), 0.)?;
                pred = (&base + (&positive - &base)?.affine(cfg, 0.)?)?;
            }
            if stg > 0. {
                let perturbed = match stg_prediction {
                    Some(prediction) => prediction.to_dtype(DType::F32)?,
                    None => profile_branch(d, scale, i + 1, "stg", || {
                        let out = match continuation {
                            Some(prefix) => prefix.finish()?,
                            None => net.forward_guided(positive_input, blocks)?,
                        };
                        out.to_dtype(DType::F32)
                    })?,
                };
                pred = (pred + (&positive - perturbed)?.affine(stg, 0.)?)?;
                if rescale != 1. {
                    let std = |a: &Tensor| a.flatten_all()?.var(0)?.sqrt()?.to_scalar::<f32>();
                    pred = pred.affine(
                        1. - rescale + rescale * f64::from(std(&positive)? / std(&pred)?.max(1e-8)),
                        0.,
                    )?;
                }
            }
            let next = f64::from(schedule.get(i + 1).copied().unwrap_or(0.));
            let updated = (tail(&x)? + tail(&pred)?.affine(next - s, 0.)?)?;
            x = Tensor::cat(&[x.narrow(1, 0, fixed)?, updated], 1)?;
            println!(
                "scale={} step={}/{} sigma={sigma}",
                scale,
                i + 1,
                schedule.len()
            );
            if profile {
                d.synchronize()?;
                println!(
                    "profile_dit_step scale={scale} step={} elapsed_us={}",
                    i + 1,
                    step_start.elapsed().as_micros()
                );
            }
        }
        telemetry::stage(d, &mut stage, &format!("{scale}_dit"))?;
        self.monitor.set_stage(telemetry::GpuStage::Other);
        if extra_len > 0 {
            x = x.narrow(1, extra_len, depth * ref_len)?;
        }
        Ok(LtxPipeline::unpack_latents(&x, depth, h, w, 1, 1)?)
    }
}

pub(crate) struct Settings<'a> {
    pub profile: &'a str,
    pub reuse_stg_prefix: bool,
    pub layerwise_guidance: bool,
}

pub(crate) fn generate(
    prompt: &str,
    models: &Path,
    output: &Path,
    ffmpeg: &Path,
    options: quality::Options<'_>,
    settings: Settings<'_>,
) -> Result<()> {
    let Settings {
        profile,
        reuse_stg_prefix,
        layerwise_guidance,
    } = settings;
    let quality::Options {
        seed,
        image,
        export,
        keyframes,
        native_rgb,
    } = options;
    let photo = image.ok_or("reference image required")?;
    let portrait = export.is_portrait();
    let frames = quality::model_frames(profile);
    let (mut width, mut height, high_w, high_h) = if portrait {
        (384, 704, 448, 896)
    } else {
        (704, 384, 896, 448)
    };
    if frames > 49 || native_rgb.is_some() {
        (width, height) = (high_w, high_h);
    }
    let spec = VideoSpec {
        width,
        height,
        frames: frames - 1,
        fps_num: 24,
        fps_den: 1,
    };
    let keys = keyframes
        .map(|manifest| quality::read_keyframes(manifest, spec.frames))
        .transpose()?
        .unwrap_or_default()
        .into_iter()
        .map(|key| {
            let digest = file_digest(&key.image)?;
            Ok((key, digest))
        })
        .collect::<Result<Vec<_>>>()?;
    let target = export.output_spec(spec)?;
    if !weights::streaming()?
        || output.exists()
        || output.extension().and_then(|s| s.to_str()) != Some("mp4")
    {
        return Err("multiscale requires streamed weights and a new MP4 path".into());
    }
    aster_core::planner::validate_prompt(prompt)?;
    let d = Device::new_cuda(0)?;
    let free = crate::prefetch::free_vram(&d)?;
    let required = if frames > 49 { 10 } else { 8 };
    if free < required * 1024usize.pow(3) {
        return Err(format!("multiscale requires {required} GiB free GPU memory").into());
    }
    let model = std::env::var_os("ASTER_13B_CHECKPOINT")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            models
                .with_file_name("ltxv-13b-0.9.8-dev")
                .join("ltxv-13b-0.9.8-dev.safetensors")
        });
    let up = model.with_file_name("ltxv-spatial-upscaler-0.9.8.safetensors");
    let mut verification = Instant::now();
    weights::verify(
        &up,
        505024432,
        "5b076031c6f860db9037a54f3bb819f10bfb5532ea26a6d30062292428a0c208",
    )?;
    telemetry::stage(&d, &mut verification, "verify_upscaler")?;
    weights::verify(
        &model,
        28579183340,
        "56b39a874ef9d0c7ad4099954f0ee4fa7e600ce83a24b3736f9e12223e7c71be",
    )?;
    telemetry::stage(&d, &mut verification, "verify_dit_vae")?;
    weights::verify(
        &models.join("text_encoder_gguf/t5-v1_1-xxl-encoder-Q5_K_M.gguf"),
        3386856640,
        "b51cbb10b1a7aac6dd1c3b62f0ed908bfd06e0b42d2f3577d43e061361f51dae",
    )?;
    telemetry::stage(&d, &mut verification, "verify_t5")?;
    let mut tap = quality::rgb_tap(native_rgb)?;
    let mut record = std::fs::File::create_new(output.with_extension("params.txt"))?;
    writeln!(record, "reuse_stg_prefix={reuse_stg_prefix}")?;
    writeln!(record, "layerwise_guidance={layerwise_guidance}")?;
    writeln!(
        record,
        "profile={profile}\nmodel={}\nupscaler={}\nphoto={}\nprompt={prompt:?}\nnegative_prompt={NEGATIVE}\nseed={seed}\nrng=PCG32\ntext=T5-XXL-Q5_K_M-256\nprompt_enhancement=false\nprecision=BF16\nscheduler=LinearQuadratic30\nlow={}x{} steps=0..26\nhigh={high_w}x{high_h} steps=17..29\nCFG-star=true STG=attention_values rescale=dynamic AdaIN=true\nimage_cond_noise=0.15 decode_timestep=0.05 decode_noise=0.025\noutput={}x{} fps=24 model_frames={frames} encoded_frames={}\nh264_crf={}",
        model.display(),
        up.display(),
        photo.display(),
        high_w / 2,
        high_h / 2,
        target.width,
        target.height,
        spec.frames,
        export.quality.crf(),
    )?;
    for (key, digest) in &keys {
        writeln!(
            record,
            "conditioning_keyframe={} image={:?} sha256={:x}",
            key.frame,
            key.image,
            sha2::digest::Output::<Sha256>::from(*digest)
        )?;
    }
    let monitor = telemetry::Monitor::start();
    let start = Instant::now();
    let mut stage = start;
    let encode = |s: &str| -> Result<Text> {
        let (x, m) = inference::encode_prompt_tokens(s, models, 256)?;
        Ok((
            x.to_device(&d)?.to_dtype(DType::BF16)?,
            m.to_device(&d)?.to_dtype(DType::BF16)?,
        ))
    };
    let positive = encode(prompt)?;
    telemetry::stage(&d, &mut stage, "t5_positive")?;
    let negative = encode(NEGATIVE)?;
    telemetry::stage(&d, &mut stage, "t5_negative")?;
    let pass = Pass {
        model: &model,
        device: &d,
        photo,
        keyframes: &keys,
        frames,
        ffmpeg,
        positive: &positive,
        negative: &negative,
        portrait,
        monitor: &monitor,
        reuse_stg_prefix,
        layerwise_guidance,
    };
    let mut rng = Pcg32::new(seed, 1442695040888963407);
    let low = pass.run(None, &mut rng)?;
    telemetry::stage(&d, &mut stage, "low_pass_total")?;
    let high = upscaler::upscale(&low, &up, &model, &d)?;
    telemetry::stage(&d, &mut stage, "spatial_upscaler")?;
    let final_latent = pass.run(Some(high), &mut rng)?;
    telemetry::stage(&d, &mut stage, "high_pass_total")?;
    monitor.set_stage(telemetry::GpuStage::VaeDecode);
    let video =
        inference::decode_quality_options(&model, final_latent, &d, &mut rng, true, false, false)?;
    telemetry::stage(&d, &mut stage, "vae_decoder")?;
    monitor.set_stage(telemetry::GpuStage::Other);
    if video.dims() != [1, 3, frames, high_h, high_w] {
        return Err("unexpected decoded shape".into());
    }
    let resized = if (width, height) == (high_w, high_h) {
        video
    } else {
        video
            .squeeze(0)?
            .transpose(0, 1)?
            .contiguous()?
            .to_dtype(DType::F32)?
            .upsample_bilinear2d(height, width, false)?
            .transpose(0, 1)?
            .unsqueeze(0)?
    };
    telemetry::stage(&d, &mut stage, "resize")?;
    mp4::encode_with_options(ffmpeg, output, spec, export, |writer| {
        for i in 0..spec.frames {
            let rgb = inference::frame_rgb(&resized, i)?;
            if let Some(file) = &mut tap {
                file.write_all(&rgb)?;
            }
            writer.write_frame(i, &rgb)?;
        }
        Ok(())
    })?;
    telemetry::stage(&d, &mut stage, "rgb_and_mp4")?;
    writeln!(
        record,
        "generation_ms={} peak_process_bytes={:?}",
        start.elapsed().as_millis(),
        aster_core::memory::peak_working_set_bytes()?
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lookup_uses_next_lower_threshold_and_distinct_refinement_block() {
        assert_eq!(guidance(1., false), (1., 0., 1., &[][..]));
        assert_eq!(guidance(0.99, false), (8., 4., 0.5, &[28][..]));
        assert_eq!(guidance(0.3, true), (1., 1., 1., &[27][..]));
    }

    #[test]
    fn multiscale_schedule_has_1011_shared_block_calls() {
        let sigmas = latent::dev_sigmas();
        let count = |steps: &[f32], high| {
            steps
                .iter()
                .map(|sigma| {
                    let (cfg, stg, _, blocks) = guidance(*sigma, high);
                    let calls = 1 + usize::from(cfg > 1.) + usize::from(stg > 0.);
                    let shared = if stg > 0. {
                        *blocks.iter().min().unwrap()
                    } else {
                        0
                    };
                    (calls * 48, shared)
                })
                .fold((0, 0), |(calls, shared), (next, skipped)| {
                    (calls + next, shared + skipped)
                })
        };
        assert_eq!(count(&sigmas[..27], false), (2976, 660));
        assert_eq!(count(&sigmas[17..], true), (1248, 351));
    }
}
