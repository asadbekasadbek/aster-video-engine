//! Bounded final-projection LoRA pilot with stateless SGD and a frozen BF16 backbone.
use crate::{
    inference,
    lora::{BASE, Head},
    reference::{latent, transformer::LtxVideoTransformer3DModel},
    weights::{self, Result},
};
use candle_core::{DType, Device, Tensor, Var};
use candle_video::{
    models::ltx_video::{configs::presets, t2v_pipeline::LtxPipeline},
    utils::deterministic_rng::Pcg32,
};
use std::{fs, path::Path, process::Command, time::Instant};

struct Sample {
    video: std::path::PathBuf,
    caption: String,
    start_seconds: f64,
    fps: u32,
}
fn dataset(path: &Path) -> Result<Vec<Sample>> {
    if fs::metadata(path)?.len() > 1024 * 1024 {
        return Err("manifest exceeds 1 MiB".into());
    }
    let records: Vec<serde_json::Value> = serde_json::from_slice(&fs::read(path)?)?;
    if records.is_empty() || records.len() > 4096 {
        return Err("expected 1..4096 video/caption records".into());
    }
    records
        .iter()
        .map(|r| {
            let caption = r["caption"].as_str().ok_or("missing caption")?;
            aster_core::planner::validate_prompt(caption)?;
            let video = path
                .parent()
                .unwrap_or(Path::new("."))
                .join(r["video"].as_str().ok_or("missing video")?);
            if !video.is_file() {
                return Err(format!("missing video {}", video.display()).into());
            }
            let start_seconds = match r.get("start_seconds") {
                None => 0.,
                Some(t) => t
                    .as_f64()
                    .filter(|v| v.is_finite() && *v >= 0.)
                    .ok_or("invalid start_seconds")?,
            };
            let fps = match r.get("sample_fps") {
                None => 24,
                Some(v) => v
                    .as_u64()
                    .filter(|v| (1..=24).contains(v))
                    .ok_or("sample_fps must be 1..24")? as u32,
            };
            Ok(Sample {
                fps,
                start_seconds,
                video,
                caption: caption.to_string(),
            })
        })
        .collect()
}

pub(crate) fn frames(path: &Path, start_seconds: f64, fps: u32) -> Result<Tensor> {
    let output = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-ss",
            &start_seconds.to_string(),
            "-i",
        ])
        .arg(path)
        .args([
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            &format!("fps={fps},scale=384:256:force_original_aspect_ratio=increase,crop=384:256"),
            "-frames:v",
            "9",
            "-threads",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ])
        .output()?;
    if !output.status.success() || output.stdout.len() != 9 * 384 * 256 * 3 {
        return Err(
            "training video must decode to nine frames at the selected sampling rate".into(),
        );
    }
    let rgb = Tensor::from_vec(output.stdout, (1, 9, 256, 384, 3), &Device::Cpu)?
        .permute((0, 4, 1, 2, 3))?
        .contiguous()?
        .to_dtype(DType::F32)?;
    Ok(rgb.affine(2. / 255., -1.)?)
}

fn free_memory() -> Result<()> {
    let out = Command::new("nvidia-smi")
        .args([
            "--id=0",
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output()?;
    if !out.status.success() || std::str::from_utf8(&out.stdout)?.trim().parse::<u64>()? < 8192 {
        return Err("2B training requires at least 8192 MiB free on GPU 0 before launch".into());
    }
    Ok(())
}

pub fn run(args: &[String]) -> Result<()> {
    let [models, manifest, output, count, rest @ ..] = args else {
        return Err("train-lora MODELS MANIFEST.json NEW.safetensors ADDITIONAL_STEPS [PREVIOUS.safetensors]".into());
    };
    let count = count.parse::<u32>()?;
    let output = Path::new(output);
    if count == 0
        || count > 10000
        || (rest.len() > 1 && !matches!(rest, [flag,_] | [flag,_,_] if flag=="--attention"))
        || output.exists()
        || output.extension().and_then(|e| e.to_str()) != Some("safetensors")
        || !weights::streaming()?
    {
        return Err("expected stream mode, 1..10000 steps, a fresh .safetensors output and optional checkpoint".into());
    }
    let data = dataset(Path::new(manifest))?;
    free_memory()?;
    let models = Path::new(models);
    let model = models.join("ltxv-2b-0.9.8-distilled.safetensors");
    weights::verify(&model, 6340744492, BASE)?;
    weights::verify(
        &models.join("text_encoder_gguf/t5-v1_1-xxl-encoder-Q5_K_M.gguf"),
        3386856640,
        "b51cbb10b1a7aac6dd1c3b62f0ed908bfd06e0b42d2f3577d43e061361f51dae",
    )?;
    let _monitor = crate::telemetry::Monitor::start();
    let dev = Device::new_cuda(0)?;
    if let [flag, config, resume @ ..] = rest
        && flag == "--attention"
    {
        return attention_train(
            &model,
            models,
            &data,
            output,
            count,
            Path::new(config),
            resume.first(),
            &dev,
        );
    }
    let (initial, step) = if let Some(checkpoint) = rest.first() {
        Head::load(Path::new(checkpoint), &dev, 2048, 128, 1.)?
    } else {
        let mut rng = Pcg32::new(73, 1442695040888963407);
        (
            Head {
                a: rng
                    .randn((8, 2048), &dev)?
                    .affine(1. / (2048f64).sqrt(), 0.)?,
                b: Tensor::zeros((128, 8), DType::F32, &dev)?,
                scale: 1.,
            },
            0,
        )
    };
    let end = step.checked_add(count).ok_or("step counter overflow")?;
    let a = Var::from_tensor(&initial.a)?;
    let b = Var::from_tensor(&initial.b)?;
    use candle_nn::Optimizer;
    let mut optimizer = candle_nn::SGD::from_slice(&[&a, &b], 0.05)?;
    let head = || Head {
        a: a.as_tensor().clone(),
        b: b.as_tensor().clone(),
        scale: 1.,
    };
    let bytes = 4 * (a.elem_count() + b.elem_count());
    println!(
        "target=proj_out rank={} parameter_bytes={bytes} gradient_bytes={bytes} optimizer_state_bytes=0 optimizer=sgd lr=0.05",
        a.dim(0)?
    );
    for i in step..end {
        let start = Instant::now();
        let sample = &data[i as usize % data.len()];
        let pixels = frames(&sample.video, sample.start_seconds, sample.fps)?;
        let decode = start.elapsed();
        let clean = latent::encode_frame_sized(&model, &pixels, &dev, [256, 384])?;
        let clean = LtxPipeline::pack_latents(&clean.to_device(&dev)?, 1, 1)?;
        let (text, mask) = inference::encode_prompt_tokens(&sample.caption, models, 128)?;
        let mut rng = Pcg32::new(8301 + u64::from(i), 1442695040888963407);
        let sigma = 0.05 + 0.90 * f64::from(rng.next_f32());
        let noise = rng.randn(clean.shape(), &dev)?;
        let noisy =
            (clean.affine(1. - sigma, 0.)? + noise.affine(sigma, 0.)?)?.to_dtype(DType::BF16)?;
        let target = (&noise - &clean)?;
        let cfg = presets::v0_9_8_distilled_2b();
        let mut model =
            LtxVideoTransformer3DModel::from_disk(&cfg.transformer, &model, &dev, false)?;
        model.adapter = Some(head());
        let coords = inference::coordinates(2, 8, 12, sample.fps, &dev)?;
        let pred = model.forward(
            &noisy,
            &text.to_device(&dev)?.to_dtype(DType::BF16)?,
            &Tensor::full((sigma * 1000.) as f32, (1,), &dev)?,
            Some(&mask.to_device(&dev)?.to_dtype(DType::BF16)?),
            2,
            8,
            12,
            None,
            Some(&coords),
            None,
        )?;
        let loss = (pred.to_dtype(DType::F32)? - target)?.sqr()?.mean_all()?;
        let value = loss.to_scalar::<f32>()?;
        let grad = loss.backward()?;
        let mut norms = Vec::new();
        for var in [&a, &b] {
            let g = grad.get(var).ok_or("missing LoRA gradient")?;
            norms.push(g.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt());
        }
        if !value.is_finite()
            || norms.iter().any(|x| !x.is_finite())
            || norms.iter().all(|x| *x == 0.)
        {
            return Err("invalid training loss or gradients".into());
        }
        optimizer.step(&grad)?;
        dev.synchronize()?;
        println!(
            "step={} sigma={sigma:.5} velocity_mse={value:.8} grad_norm_a={} grad_norm_b={} decode_ms={} decoded_frames_per_s={:.2} step_ms={} peak_process_bytes={:?}",
            i + 1,
            norms[0],
            norms[1],
            decode.as_millis(),
            9. / decode.as_secs_f64(),
            start.elapsed().as_millis(),
            aster_core::memory::peak_working_set_bytes()?
        );
    }
    head().save(output, end)?;
    Ok(())
}
fn valid_update(loss: f32, norms: &[f32]) -> bool {
    loss.is_finite() && norms.iter().all(|n| n.is_finite()) && norms.iter().any(|n| *n > 0.)
}
#[allow(clippy::too_many_arguments)]
fn attention_train(
    model: &Path,
    models: &Path,
    data: &[Sample],
    output: &Path,
    count: u32,
    config_path: &Path,
    resume: Option<&String>,
    dev: &Device,
) -> Result<()> {
    use crate::attention_lora::{Adapter, Config};
    use candle_nn::Optimizer;
    if fs::metadata(config_path)?.len() > 8192 {
        return Err("attention configuration exceeds 8 KiB".into());
    }
    let config: Config = serde_json::from_slice(&fs::read(config_path)?)?;
    config.validate()?;
    // Bound the differentiable suffix at the tested clip size and batch cap.
    if config.blocks[0] < 24 {
        return Err("training on this 12 GiB profile supports blocks 24..=27".into());
    }
    #[cfg(windows)]
    if !crate::attention_lora::memory_available(
        crate::prefetch::free_ram()?,
        crate::prefetch::free_vram(dev)?,
    ) {
        return Err(
            "attention training requires 4 GiB available RAM and 8 GiB free CUDA memory".into(),
        );
    }
    let (mut adapter, start) = if let Some(p) = resume {
        let (adapter, step) = Adapter::load(crate::lora::read_map(Path::new(p))?, dev, 1.)?;
        if adapter.config != config {
            return Err("checkpoint configuration mismatch".into());
        }
        (adapter, step)
    } else {
        (Adapter::init(config.clone(), dev)?, 0)
    };
    let end = start.checked_add(count).ok_or("step overflow")?;
    let vars = adapter.trainable()?;
    let mut optimizer = candle_nn::SGD::new(vars.clone(), config.learning_rate)?;
    let param_bytes = vars.iter().map(|v| v.elem_count() * 4).sum::<usize>();
    println!(
        "target=selected_blocks.attn1 config={} trainable_bytes={param_bytes} gradient_bytes={param_bytes} optimizer_state_bytes=0",
        serde_json::to_string(&config)?
    );

    for step in start..end {
        let timer = Instant::now();
        let mut sum: Vec<Tensor> = Vec::new();
        let mut mean = 0.;
        for micro in 0..config.gradient_accumulation {
            let mut noisy = Vec::new();
            let mut targets = Vec::new();
            let mut texts = Vec::new();
            let mut masks = Vec::new();
            let mut times = Vec::new();
            let mut coords = Vec::new();
            for j in 0..config.batch_size {
                let idx =
                    (step as usize * config.gradient_accumulation + micro) * config.batch_size + j;
                let record = &data[idx % data.len()];
                let pixels = frames(&record.video, record.start_seconds, record.fps)?;
                coords.push(inference::coordinates(2, 8, 12, record.fps, dev)?);
                let clean = latent::encode_frame_sized(model, &pixels, dev, [256, 384])?;
                let clean = LtxPipeline::pack_latents(&clean.to_device(dev)?, 1, 1)?;
                let (text, mask) = inference::encode_prompt_tokens(&record.caption, models, 128)?;
                texts.push(text);
                masks.push(mask);
                let mut rng = Pcg32::new(8301 + idx as u64, 1442695040888963407);
                let sigma = 0.05 + 0.90 * f64::from(rng.next_f32());
                times.push((sigma * 1000.) as f32);
                let noise = rng.randn(clean.shape(), dev)?;
                noisy.push(
                    (clean.affine(1. - sigma, 0.)? + noise.affine(sigma, 0.)?)?
                        .to_dtype(DType::BF16)?,
                );
                targets.push((&noise - &clean)?);
            }
            let mut dit = LtxVideoTransformer3DModel::from_disk(
                &presets::v0_9_8_distilled_2b().transformer,
                model,
                dev,
                false,
            )?;
            dit.attention_adapter = Some(adapter.clone());
            let pred = dit.forward(
                &Tensor::cat(&noisy, 0)?,
                &Tensor::cat(&texts, 0)?
                    .to_device(dev)?
                    .to_dtype(DType::BF16)?,
                &Tensor::new(times.as_slice(), dev)?,
                Some(
                    &Tensor::cat(&masks, 0)?
                        .to_device(dev)?
                        .to_dtype(DType::BF16)?,
                ),
                2,
                8,
                12,
                None,
                Some(&Tensor::cat(&coords, 0)?),
                None,
            )?;
            let loss = (pred.to_dtype(DType::F32)? - Tensor::cat(&targets, 0)?)?
                .sqr()?
                .mean_all()?;
            let value = loss.to_scalar::<f32>()?;
            if !value.is_finite() {
                return Err("nonfinite attention loss".into());
            }
            mean += value / config.gradient_accumulation as f32;
            let mut gradients = loss.backward()?;
            for (k, var) in vars.iter().enumerate() {
                let g = gradients
                    .get(var)
                    .ok_or("missing attention gradient")?
                    .detach()
                    .affine(1. / config.gradient_accumulation as f64, 0.)?;
                if micro == 0 {
                    sum.push(g)
                } else {
                    sum[k] = (&sum[k] + g)?;
                }
            }
            if micro + 1 == config.gradient_accumulation {
                let norms = sum
                    .iter()
                    .map(|g| Ok(g.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt()))
                    .collect::<candle_core::Result<Vec<_>>>()?;
                if !valid_update(mean, &norms) {
                    return Err("invalid attention gradients".into());
                }
                for (v, g) in vars.iter().zip(sum.drain(..)) {
                    gradients.insert(v, g);
                }
                optimizer.step(&gradients)?;
                dev.synchronize()?;
                println!(
                    "step={} velocity_mse={mean:.8} grad_norms={norms:?} step_ms={} peak_process_bytes={:?}",
                    step + 1,
                    timer.elapsed().as_millis(),
                    aster_core::memory::peak_working_set_bytes()?
                );
            }
        }
    }
    adapter.save(output, end)
}
#[cfg(test)]
mod gradient_tests {
    use super::*;
    #[test]
    fn rejects_nonfinite_or_disconnected_updates() {
        assert!(valid_update(0.25, &[0., 0.1]));
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(!valid_update(bad, &[1.]));
            assert!(!valid_update(0.25, &[1., bad]));
        }
        assert!(!valid_update(0.25, &[0., 0.]));
    }
}
