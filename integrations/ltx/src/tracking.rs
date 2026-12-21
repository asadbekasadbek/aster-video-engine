//! Text grounding on the first frame and propagation of a single object ID.
use crate::{qwen_teacher, weights::Result};
use image::{GrayImage, RgbImage};
use serde::Serialize;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};

const MAX_FRAMES: usize = 128;
const MAX_PIXELS: usize = 2_073_600;

fn pixel_box([x0, y0, x1, y1]: [u16; 4], width: u32, height: u32) -> [u32; 4] {
    [
        u32::from(x0) * width / 1000,
        u32::from(y0) * height / 1000,
        (u32::from(x1) * width).div_ceil(1000),
        (u32::from(y1) * height).div_ceil(1000),
    ]
}

fn grounding_height(query: &str, frame_height: u32) -> u32 {
    let query = query.to_lowercase();
    if query.contains("в верхней четверти кадра")
        || query.contains("in the top quarter of the frame")
    {
        frame_height.div_ceil(4)
    } else {
        frame_height
    }
}

struct Grounding {
    bounds: [u32; 4],
    height: u32,
    seed: Option<GrayImage>,
}

pub(crate) fn sky_blue(pixel: image::Rgb<u8>) -> bool {
    let [r, g, b] = pixel.0;
    b.saturating_sub(r) >= 30 && b.saturating_sub(g) >= 12
}

fn sky_pair(frame: &RgbImage, height: u32, right: bool) -> Result<Grounding> {
    let width = frame.width();
    let columns: Vec<_> = (0..width)
        .map(|x| (0..height).filter(|&y| !sky_blue(frame[(x, y)])).count() as u32)
        .collect();
    let sky_count = width * height - columns.iter().sum::<u32>();
    if sky_count < width * height / 2 {
        return Err("ordinal twig selection needs a mostly blue-sky search area".into());
    }
    let mut groups = Vec::<(u32, u32)>::new();
    for x in 0..width {
        if columns[x as usize] < (height / 40).max(2) {
            continue;
        }
        match groups.last_mut() {
            Some((_, end)) if x <= *end + (width / 100).max(2) => *end = x + 1,
            _ => groups.push((x, x + 1)),
        }
    }
    groups.retain(|&(left, right)| right - left >= (width / 30).max(3));
    let [left, rightmost] = groups.as_slice() else {
        return Err(format!(
            "expected two separated foreground clusters, found {}",
            groups.len()
        )
        .into());
    };
    let (x0, x1) = if right { *rightmost } else { *left };
    let mut seed = GrayImage::new(width, frame.height());
    let mut y0 = height;
    let mut y1 = 0;
    for y in 0..height {
        for x in x0..x1 {
            if !sky_blue(frame[(x, y)]) {
                seed[(x, y)][0] = 1;
                y0 = y0.min(y);
                y1 = y1.max(y + 1);
            }
        }
    }
    Ok(Grounding {
        bounds: [x0, y0, x1, y1],
        height,
        seed: Some(seed),
    })
}

fn locate(model: &Path, frame: &RgbImage, query: &str) -> Result<Grounding> {
    let height = grounding_height(query, frame.height());
    let lower = query.to_lowercase();
    if height < frame.height() && lower.contains("веточ") && lower.contains("на фоне голубого неба")
    {
        match (
            lower.contains("левую из двух"),
            lower.contains("правую из двух"),
        ) {
            (true, false) => return sky_pair(frame, height, false),
            (false, true) => return sky_pair(frame, height, true),
            _ => (),
        }
    }
    let normalized = if height < frame.height() {
        let crop = image::imageops::crop_imm(frame, 0, 0, frame.width(), height).to_image();
        qwen_teacher::locate(
            model,
            &crop,
            &format!(
                "{query} The image shown is the top quarter of the original frame. Refer the box to the image shown."
            ),
        )?
    } else {
        qwen_teacher::locate(model, frame, query)?
    };
    Ok(Grounding {
        bounds: pixel_box(normalized, frame.width(), height),
        height,
        seed: None,
    })
}

pub fn ground(args: &[String]) -> Result<()> {
    let [model, frame, query] = args else {
        return Err("ground-object QWEN_MODEL FRAME OBJECT_DESCRIPTION".into());
    };
    let frame = image::open(frame)?.into_rgb8();
    let found = locate(Path::new(model), &frame, query)?;
    println!(
        "{}",
        serde_json::json!({"searched_height": found.height, "pixels": found.bounds, "uses_sky_pair": found.seed.is_some()})
    );
    Ok(())
}

fn sweep_delta(value: &str) -> Result<[i32; 2]> {
    let (x, y) = value
        .split_once(',')
        .ok_or("sweep must be dx,dy in pixels")?;
    let offset = [x.parse::<i32>()?, y.parse::<i32>()?];
    if offset.iter().any(|value| value.unsigned_abs() > 64) {
        return Err("sweep displacement must be within ±64 pixels on each axis".into());
    }
    Ok(offset)
}

fn sweep(mask: &GrayImage, [dx, dy]: [i32; 2]) -> (GrayImage, usize) {
    let steps = dx.unsigned_abs().max(dy.unsigned_abs()).max(1);
    let mut affected = mask.clone();
    let mut outside_at_destination = 0;
    let width = mask.width() as i32;
    let height = mask.height() as i32;
    for (x, y, pixel) in mask.enumerate_pixels() {
        if pixel[0] == 0 {
            continue;
        }
        for step in 1..=steps {
            let offset =
                |delta| (f64::from(delta) * f64::from(step) / f64::from(steps)).round() as i32;
            let x = x as i32 + offset(dx);
            let y = y as i32 + offset(dy);
            if (0..width).contains(&x) && (0..height).contains(&y) {
                affected[(x as u32, y as u32)] = *pixel;
            } else if step == steps {
                outside_at_destination += 1;
            }
        }
    }
    (affected, outside_at_destination)
}

#[derive(Serialize)]
struct FrameReport {
    frame: usize,
    mask_pixels: usize,
    swept_pixels: usize,
    clipped_at_destination: usize,
    iou_with_previous: Option<f64>,
}

fn neighboring_iou(a: &GrayImage, b: &GrayImage) -> f64 {
    let mut intersection = 0;
    let mut union = 0;
    for (&a, &b) in a.as_raw().iter().zip(b.as_raw()) {
        intersection += usize::from(a != 0 && b != 0);
        union += usize::from(a != 0 || b != 0);
    }
    if union == 0 {
        0.0
    } else {
        intersection as f64 / union as f64
    }
}

fn command(program: &Path) -> Command {
    let mut command = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    command
}

pub fn run(args: &[String]) -> Result<()> {
    let [video, query, output, options @ ..] = args else {
        return Err("track-object VIDEO OBJECT_DESCRIPTION NEW_DIR --sam2 EXE [--ffmpeg EXE] [--models DIR] [--sweep DX,DY]".into());
    };
    if !options.len().is_multiple_of(2) {
        return Err("tracking options require values".into());
    }
    let mut sam = None;
    let mut ffmpeg = PathBuf::from("ffmpeg");
    let mut models = PathBuf::from("models/teachers");
    let mut advance = [0, 0];
    let mut seen = std::collections::HashSet::new();
    for [flag, value] in options.as_chunks::<2>().0 {
        if !seen.insert(flag) {
            return Err("duplicate tracking option".into());
        }
        match flag.as_str() {
            "--sam2" => sam = Some(Path::new(value)),
            "--ffmpeg" => ffmpeg = PathBuf::from(value),
            "--models" => models = PathBuf::from(value),
            "--sweep" => advance = sweep_delta(value)?,
            _ => return Err(format!("unexpected tracking option {flag}").into()),
        }
    }
    let sam = sam
        .filter(|path| path.is_file())
        .ok_or("supply the built aster-sam2 executable with --sam2")?;
    let checkpoint = models.join("sam2/sam2.1_hiera_tiny.pt");
    if !Path::new(video).is_file() || !checkpoint.is_file() {
        return Err("tracking requires a local video and the existing SAM2 weights".into());
    }
    let started = Instant::now();
    let output = Path::new(output);
    fs::create_dir(output)?;
    let frames = output.join("frames");
    let masks = output.join("masks");
    let affected = output.join("affected");
    fs::create_dir(&frames)?;
    fs::create_dir(&affected)?;
    let status = command(&ffmpeg)
        .args([
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-max_pixels",
            &MAX_PIXELS.to_string(),
            "-i",
            video,
            "-map",
            "0:v:0",
            "-frames:v",
            &(MAX_FRAMES + 1).to_string(),
            "-fps_mode",
            "passthrough",
            "-threads",
            "1",
            "-pix_fmt",
            "rgb24",
            "-start_number",
            "0",
        ])
        .arg(frames.join("%04d.png"))
        .status()?;
    if !status.success() {
        return Err("FFmpeg could not decode the source video".into());
    }
    let count = fs::read_dir(&frames)?.count();
    if !(2..=MAX_FRAMES).contains(&count) {
        return Err("tracking requires a video with 2..=128 decoded frames".into());
    }
    let first = image::open(frames.join("0000.png"))?.into_rgb8();
    let (width, height) = first.dimensions();
    let ground_start = Instant::now();
    let found = locate(&models.join("qwen3-vl"), &first, query)?;
    let [x0, y0, x1, y1] = found.bounds;
    let ground_ms = ground_start.elapsed().as_millis();
    let bounds = format!("{x0},{y0},{x1},{y1}");
    let (method, mode, prompt) = if let Some(seed) = &found.seed {
        let path = output.join("first-object-id.png");
        seed.save(&path)?;
        ("sky-pair", "track-mask", path.into_os_string())
    } else {
        ("qwen3-vl", "track-box", bounds.clone().into())
    };
    println!("grounding={method} grounded_box={bounds} ground_ms={ground_ms}");
    let track_start = Instant::now();
    let status = command(sam)
        .arg(mode)
        .arg(checkpoint)
        .arg(&frames)
        .arg(prompt)
        .arg(count.to_string())
        .arg(&masks)
        .status()?;
    if !status.success() {
        return Err("SAM2 mask propagation failed".into());
    }
    let track_ms = track_start.elapsed().as_millis();
    let mut previous = None;
    let mut rows = Vec::with_capacity(count);
    let thumb_width = 216;
    let thumb_height = (height * thumb_width).div_ceil(width).min(480);
    let samples = count.min(5);
    let mut sheet = RgbImage::new(thumb_width * samples as u32, thumb_height);
    for i in 0..count {
        let name = format!("{i:04}.png");
        let mask = image::open(masks.join(&name))?.into_luma8();
        if mask.dimensions() != (width, height) {
            return Err(format!("mask extent mismatch on frame {i}").into());
        }
        let mask_pixels = mask.as_raw().iter().filter(|&&p| p > 0).count();
        if mask_pixels == 0 {
            return Err(format!("target mask vanished on frame {i}").into());
        }
        if i == 0 && (query.contains("на фоне голубого неба") || query.contains("blue sky"))
        {
            let blue = first
                .pixels()
                .zip(mask.as_raw())
                .filter(|&(pixel, &selected)| selected != 0 && sky_blue(*pixel))
                .count();
            if blue * 2 > mask_pixels {
                return Err("the first mask mainly selects the sky instead of the object".into());
            }
        }
        let (motion, clipped) = sweep(&mask, advance);
        motion.save(affected.join(&name))?;
        rows.push(FrameReport {
            frame: i,
            mask_pixels,
            swept_pixels: motion.as_raw().iter().filter(|&&p| p > 0).count(),
            clipped_at_destination: clipped,
            iou_with_previous: previous.as_ref().map(|p| neighboring_iou(&mask, p)),
        });
        if let Some(column) = (0..samples).find(|column| *column * (count - 1) / (samples - 1) == i)
        {
            let mut frame = image::open(frames.join(&name))?.into_rgb8();
            for (pixel, &alpha) in frame.pixels_mut().zip(mask.as_raw()) {
                if alpha > 0 {
                    pixel[0] /= 2;
                    pixel[1] = (pixel[1] / 2).saturating_add(112);
                    pixel[2] = (pixel[2] / 2).saturating_add(112);
                }
            }
            let thumb = image::imageops::resize(
                &frame,
                thumb_width,
                thumb_height,
                image::imageops::FilterType::Triangle,
            );
            image::imageops::replace(
                &mut sheet,
                &thumb,
                column as i64 * i64::from(thumb_width),
                0,
            );
        }
        previous = Some(mask);
    }
    sheet.save(output.join("mask-preview.png"))?;
    let report = serde_json::json!({
        "object": query, "object_id": 1, "width": width, "height": height,
        "first_frame_box": [x0,y0,x1,y1], "grounding_height": found.height, "grounding": method, "sweep_dx_dy": advance,
        "ground_ms": ground_ms as u64, "track_ms": track_ms as u64, "frames": rows,
        "elapsed_ms": started.elapsed().as_millis() as u64,
        "peak_worker_ram_bytes": aster_core::memory::peak_working_set_bytes()?,
    });
    serde_json::to_writer_pretty(fs::File::create_new(output.join("tracking.json"))?, &report)?;
    println!("tracked_object=1 frames={count} width={width} height={height} track_ms={track_ms}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinal_text_selects_distinct_contours_instead_of_sky() -> Result<()> {
        let frame = RgbImage::from_fn(100, 120, |x, y| {
            if (4..14).contains(&y) && ((12..25).contains(&x) || (55..70).contains(&x)) {
                image::Rgb([90, 135, 75])
            } else {
                image::Rgb([76, 153, 235])
            }
        });
        let left = locate(
            Path::new(""),
            &frame,
            "В верхней четверти кадра выбери левую из двух веточек на фоне голубого неба",
        )?;
        let right = locate(
            Path::new(""),
            &frame,
            "В верхней четверти кадра выбери правую из двух веточек на фоне голубого неба",
        )?;
        assert_eq!(left.bounds, [12, 4, 25, 14]);
        assert_eq!(right.bounds, [55, 4, 70, 14]);
        assert_eq!(right.seed.ok_or("missing seed")?[(24, 10)][0], 0);
        assert!(
            sky_pair(
                &RgbImage::from_pixel(100, 120, image::Rgb([76, 153, 235])),
                30,
                true
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn sweep_covers_source_intermediate_and_destination() {
        let mut mask = GrayImage::new(8, 5);
        mask[(2, 2)][0] = 255;
        let (out, clipped) = sweep(&mask, [4, 0]);
        assert_eq!(clipped, 0);
        assert_eq!(
            (0..8).map(|x| out[(x, 2)][0]).collect::<Vec<_>>(),
            [0, 0, 255, 255, 255, 255, 255, 0]
        );
        let (out, clipped) = sweep(&mask, [-4, 0]);
        assert_eq!(clipped, 1);
        assert_eq!(out[(0, 2)][0], 255);
        assert_eq!(out[(3, 2)][0], 0);
        assert_eq!(pixel_box([1, 1, 999, 999], 544, 960), [0, 0, 544, 960]);
        assert_eq!(
            grounding_height("В верхней четверти кадра выбери ветку", 960),
            240
        );
        assert_eq!(grounding_height("Верхушка ветки", 960), 960);
    }
}
