use crate::{
    inference,
    weights::{self, Result},
};
use aster_core::{adaptive, continuity::ReferenceStamp, planner, video::VideoSpec};
use candle_core::{Device, Tensor};
use candle_video::utils::deterministic_rng::Pcg32;
use std::{path::Path, time::Instant};

use super::scene_cache::{Cache, Segment};

const IDENTITY: &str = "A man with short brown hair wears a blue jacket and dark trousers. A yellow taxi with black wheels is beside a grey city sidewalk. Daylight, fixed wide camera, same man and taxi.";

fn action_text(action: &str) -> Result<&'static str> {
    Ok(match action {
        "initial" => {
            "A full-body adult man stands clearly visible in the foreground on a sidewalk. He has short brown hair and wears a blue jacket and black trousers. His entire body is visible from head to shoes. Beside him on the street is a yellow sedan taxi with black wheels. He faces the rear passenger door. Realistic daylight, stationary camera, side view."
        }
        "hail" => {
            "The man standing outside the taxi raises his right arm and waves to hail the approaching taxi."
        }
        "approach" => {
            "The yellow taxi moves toward the waiting man and stops beside him at the curb."
        }
        "open_door" => {
            "The man standing outside reaches for the rear passenger door handle and pulls the door open."
        }
        "enter" => {
            "The man bends down and steps through the open rear passenger door, then sits inside the taxi."
        }
        "close_door" => {
            "The man is seated inside the taxi. He pulls the rear passenger door closed."
        }
        "depart" => {
            "With the man seated inside and all doors closed, the yellow taxi accelerates away along the street."
        }
        _ => return Err("unsupported event action".into()),
    })
}

pub struct Options<'a> {
    pub frames: usize,
    pub reuse: bool,
    pub events: usize,
    pub seed: u64,
    pub cache: Option<&'a Path>,
    pub edit: Option<(usize, &'a str)>,
}

pub fn generate(
    prompt: &str,
    models: &Path,
    output: &Path,
    ffmpeg: &Path,
    options: Options<'_>,
) -> Result<()> {
    let Options {
        frames,
        reuse,
        events,
        seed,
        cache,
        edit,
    } = options;
    seed.checked_add(events as u64)
        .ok_or("event seed overflow")?;
    inference::validate_frames(frames)?;
    let mut plan = planner::plan(prompt)?;
    if events > plan.events.len() {
        return Err("events exceeds planned sequence length".into());
    }
    if let Some((phase, text)) = edit {
        if !(1..=events).contains(&phase) {
            return Err("edited event must be in 1..=events".into());
        }
        planner::validate_prompt(text)?;
    }
    plan.events.truncate(events);
    if output.exists()
        || output.extension().and_then(|v| v.to_str()) != Some("mp4")
        || !ffmpeg.is_file()
    {
        return Err("need a new MP4 path and installed FFmpeg".into());
    }
    let _monitor = crate::telemetry::Monitor::start();
    let device = Device::new_cuda(0)?;
    let start = Instant::now();
    let model = models.join("ltxv-2b-0.9.8-distilled.safetensors");
    println!("stage=integrity_check");
    weights::verify(
        &model,
        6_340_744_492,
        "76aa8c4786af752fa6f951947129d5290c3c6c0b2fadcadea6b5e114ae2cad8f",
    )?;
    weights::verify(
        &models.join("text_encoder_gguf/t5-v1_1-xxl-encoder-Q5_K_M.gguf"),
        3_386_856_640,
        "b51cbb10b1a7aac6dd1c3b62f0ed908bfd06e0b42d2f3577d43e061361f51dae",
    )?;
    println!(
        "stage=integrity_check elapsed_ms={}",
        start.elapsed().as_millis()
    );
    let cache = cache
        .map(|path| Cache::open(path, models, frames))
        .transpose()?;
    let generation_start = Instant::now();
    let output_frames = frames + plan.events.len() * (frames - 1);
    let spec = VideoSpec {
        width: inference::WIDTH,
        height: inference::HEIGHT,
        frames: output_frames,
        fps_num: 24,
        fps_den: 1,
    };
    let mut last_frame: Option<Tensor> = None;
    let mut last_pixels: Option<Vec<u8>> = None;
    let mut stamp = ReferenceStamp::for_snapshot(plan.world.current());
    let mut output_index = 0;
    let mut references = 0;
    let mut generated = 0;
    let mut reused = 0;
    aster_core::mp4::encode(ffmpeg, output, spec, |writer| {
        let perform = || -> Result<()> {
            for phase in 0..=plan.events.len() {
                let stage = Instant::now();
                let before = plan.world.current().clone();
                let (action, can_reference) = if phase == 0 {
                    ("initial", false)
                } else {
                    let e = &plan.events[phase - 1];
                    plan.world
                        .apply_scene(e.tick, &e.updates, Some(&e.relations), None)?;
                    let changes = adaptive::detect(&before, plan.world.current(), &[], false);
                    let valid = reuse && stamp.can_condition(&before, &changes);
                    println!(
                        "event={} world_tick={} affected={:?} temporal_reference={} spatial_mode=FULL",
                        e.action, e.tick, changes.affected, valid
                    );
                    (e.action, valid)
                };
                let text = if phase == 0 {
                    action_text(action)?.to_owned()
                } else {
                    let description = match edit {
                        Some((index, text)) if phase == index => text,
                        _ => action_text(action)?,
                    };
                    format!("{description} {IDENTITY}")
                };
                let incoming = if can_reference {
                    Some(last_frame.as_ref().ok_or("missing neural reference")?)
                } else {
                    None
                };
                let stage_seed = seed + phase as u64;
                let entry = cache
                    .as_ref()
                    .map(|cache| {
                        cache
                            .key(&text, stage_seed, &before, plan.world.current(), incoming)
                            .map(|key| (cache, key))
                    })
                    .transpose()?;
                let cached = match entry {
                    Some((cache, key)) => cache.load(key)?,
                    None => None,
                };
                let frame_bytes = spec.height * spec.width * 3;
                let segment = if let Some(segment) = cached {
                    reused += 1;
                    println!("event={action} sequence_cache=hit");
                    segment
                } else {
                    generated += 1;
                    println!(
                        "event={action} sequence_cache={}",
                        if entry.is_some() { "miss" } else { "off" }
                    );
                    let embeddings = inference::encode_prompt(&text, models)?;
                    let reference = incoming
                        .map(|prior| {
                            references += 1;
                            super::latent::encode_frame(&model, prior, &device)
                        })
                        .transpose()?;
                    let mut rng = Pcg32::new(stage_seed, 1442695040888963407);
                    let latents = super::latent::denoise(
                        super::latent::Request {
                            model: &model,
                            text: &embeddings,
                            reference: reference.as_ref(),
                            frames,
                        },
                        &device,
                        &mut rng,
                    )?;
                    let video = inference::decode(&model, latents, &device, &mut rng)?;
                    if video.dims() != [1, 3, frames, spec.height, spec.width] {
                        return Err("invalid scene video shape".into());
                    }
                    let mut rgb = Vec::with_capacity(frame_bytes * frames);
                    for frame in 0..frames {
                        rgb.extend(inference::frame_rgb(&video, frame)?);
                    }
                    let reference = video
                        .narrow(2, frames - 1, 1)?
                        .contiguous()?
                        .to_device(&Device::Cpu)?
                        .to_dtype(candle_core::DType::F32)?
                        .clamp(-1_f32, 1_f32)?;
                    let segment = Segment { rgb, reference };
                    if let Some((cache, key)) = entry {
                        cache.save(key, &segment)?;
                    }
                    segment
                };
                // The first generated reference frame overlaps the previous segment;
                // omit it equally in both reference and independent baselines.
                for frame in usize::from(phase > 0)..frames {
                    let pixels = &segment.rgb[frame * frame_bytes..(frame + 1) * frame_bytes];
                    if phase > 0 && frame == 1 {
                        let old = last_pixels.as_ref().ok_or("missing previous RGB frame")?;
                        let mae = old
                            .iter()
                            .zip(pixels)
                            .map(|(a, b)| f64::from(a.abs_diff(*b)) / 255.0)
                            .sum::<f64>()
                            / pixels.len() as f64;
                        println!(
                            "event={action} boundary_rgb_mae={mae} metric_scope=continuity_not_semantics"
                        );
                    }
                    writer.write_frame(output_index, pixels)?;
                    output_index += 1;
                    if frame == frames - 1 {
                        last_pixels = Some(pixels.to_vec());
                    }
                }
                last_frame = Some(segment.reference);
                stamp = ReferenceStamp::for_snapshot(plan.world.current());
                println!(
                    "event={action} elapsed_ms={} output_frames={output_index}",
                    stage.elapsed().as_millis()
                );
            }
            Ok(())
        };
        let mut perform = perform;
        perform().map_err(|e| std::io::Error::other(e.to_string()))
    })?;
    println!(
        "kind=event_neural_video frames={output_frames} references_encoded={references} segments_generated={generated} segments_reused={reused} transformer_forwards={} skipped_transformer_forwards={} elapsed_ms={} generation_ms={} process_peak_working_set_bytes={:?}",
        7 * generated,
        7 * reused,
        start.elapsed().as_millis(),
        generation_start.elapsed().as_millis(),
        aster_core::memory::peak_working_set_bytes()?
    );
    Ok(())
}
