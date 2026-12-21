//! Keyframed horizontal bend for an isolated tracked twig over smooth sky.
use crate::{tracking::sky_blue, weights::Result};
use aster_core::{mp4, video::VideoSpec};
use image::{GrayImage, Rgb, RgbImage};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
    time::Instant,
};

const FRINGE: u8 = 9;
const SOLID_FRINGE: u8 = 5;

#[derive(Deserialize)]
struct Track {
    width: u32,
    height: u32,
    sweep_dx_dy: [i32; 2],
    frames: Vec<TrackFrame>,
}

#[derive(Deserialize)]
struct TrackFrame {
    frame: usize,
}

impl Track {
    fn read(dir: &Path) -> Result<Self> {
        let mut data = Vec::new();
        fs::File::open(dir.join("tracking.json"))?
            .take(256 * 1024 + 1)
            .read_to_end(&mut data)?;
        if data.len() > 256 * 1024 {
            return Err("tracking manifest exceeds 256 KiB".into());
        }
        let track: Track = serde_json::from_slice(&data)?;
        if !(3..=128).contains(&track.frames.len())
            || !track
                .frames
                .iter()
                .enumerate()
                .all(|(i, frame)| frame.frame == i)
            || track.width < 2
            || track.height < 2
            || !track.width.is_multiple_of(2)
            || !track.height.is_multiple_of(2)
            || u64::from(track.width) * u64::from(track.height) > 2_073_600
        {
            return Err("invalid tracked frame sequence or dimensions".into());
        }
        Ok(track)
    }
}

fn control_offsets(value: &str, advance: [i32; 2]) -> Result<[i32; 3]> {
    let offsets = value
        .split(',')
        .map(str::parse)
        .collect::<std::result::Result<Vec<i32>, _>>()?;
    let [start, middle, end] = offsets.as_slice() else {
        return Err("give three horizontal offsets in pixels: start,middle,end".into());
    };
    let [dx, dy] = advance;
    if dy != 0
        || dx.unsigned_abs() > 64
        || offsets
            .iter()
            .any(|&x| !(dx.min(0)..=dx.max(0)).contains(&x))
    {
        return Err(
            "control offsets must be within the horizontal sweep saved by track-object".into(),
        );
    }
    Ok([*start, *middle, *end])
}

fn smooth(t: f64) -> f64 {
    t * t * (3.0 - 2.0 * t)
}

fn trajectory(keys: [i32; 3], frame: usize, last: usize) -> f64 {
    let middle = last / 2;
    let (from, to, phase) = if frame <= middle {
        (keys[0], keys[1], frame as f64 / middle as f64)
    } else {
        (
            keys[1],
            keys[2],
            (frame - middle) as f64 / (last - middle) as f64,
        )
    };
    f64::from(from) + f64::from(to - from) * smooth(phase)
}

fn extent(mask: &[u8]) -> Option<(usize, usize)> {
    Some((
        mask.iter().position(|&x| x != 0)?,
        mask.iter().rposition(|&x| x != 0)?,
    ))
}

/// Distance in pixels to the nearest selected pixel, capped beyond the matte.
fn distances(mask: &GrayImage) -> Vec<u8> {
    let width = mask.width() as usize;
    let height = mask.height() as usize;
    let mut distance: Vec<_> = mask
        .as_raw()
        .iter()
        .map(|&alpha| if alpha == 0 { FRINGE + 1 } else { 0 })
        .collect();
    for y in 0..height {
        for x in 0..width {
            let i = y * width + x;
            if x > 0 {
                distance[i] = distance[i].min(distance[i - 1] + 1);
            }
            if y > 0 {
                let row = (y - 1) * width;
                for column in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                    distance[i] = distance[i].min(distance[row + column] + 1);
                }
            }
        }
    }
    for y in (0..height).rev() {
        for x in (0..width).rev() {
            let i = y * width + x;
            if x + 1 < width {
                distance[i] = distance[i].min(distance[i + 1] + 1);
            }
            if y + 1 < height {
                let row = (y + 1) * width;
                for column in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                    distance[i] = distance[i].min(distance[row + column] + 1);
                }
            }
        }
    }
    distance
}

type SkySample = (f64, [f64; 3]);

fn sky_sample(frame: &RgbImage, y: u32, xs: impl Iterator<Item = usize>) -> Option<SkySample> {
    let (mut position, mut color, mut count) = (0.0, [0.0; 3], 0);
    for x in xs {
        let rgb = frame[(x as u32, y)];
        if sky_blue(rgb) {
            position += x as f64;
            for (sum, value) in color.iter_mut().zip(rgb.0) {
                *sum += f64::from(value);
            }
            count += 1;
            if count == 6 {
                break;
            }
        }
    }
    (count >= 2).then(|| {
        (
            position / f64::from(count),
            color.map(|v| v / f64::from(count)),
        )
    })
}

fn row_sky(frame: &RgbImage, row: u32, left: usize, right: usize) -> Result<[SkySample; 2]> {
    let w = frame.width() as usize;
    let before = sky_sample(
        frame,
        row,
        (left.saturating_sub(64)..left.saturating_sub(2)).rev(),
    );
    let after = sky_sample(frame, row, (right + 3).min(w)..(right + 65).min(w));
    match (before, after) {
        (Some(a), Some(b)) => Ok([a, b]),
        (Some(a), None) | (None, Some(a)) => Ok([a, a]),
        _ => Err(format!("no clear sky near the moving branch on row {row}").into()),
    }
}

fn interpolate([a, b]: [SkySample; 2], x: usize) -> [f64; 3] {
    let mix = if a.0 == b.0 {
        0.0
    } else {
        ((x as f64 - a.0) / (b.0 - a.0)).clamp(0.0, 1.0)
    };
    std::array::from_fn(|i| a.1[i] + mix * (b.1[i] - a.1[i]))
}

fn sample<T: Copy>(values: &[T], x: isize, default: T) -> T {
    usize::try_from(x)
        .ok()
        .and_then(|x| values.get(x))
        .copied()
        .unwrap_or(default)
}

fn mask_center(mask: &GrayImage, rows: std::ops::RangeInclusive<u32>) -> Result<f64> {
    let (mut moment, mut weight) = (0_u64, 0_u64);
    for y in rows {
        for x in 0..mask.width() {
            let alpha = u64::from(mask[(x, y)][0]);
            moment += u64::from(x) * alpha;
            weight += alpha;
        }
    }
    if weight == 0 {
        return Err("empty branch endpoint".into());
    }
    Ok(moment as f64 / weight as f64)
}

struct Bend {
    rgb: RgbImage,
    mask: GrayImage,
    relative_tip_dx: f64,
    base_dx: f64,
}

fn bend_frame(original: &RgbImage, mask: &GrayImage, tip_offset: f64) -> Result<Bend> {
    let (width, height) = original.dimensions();
    let w = width as usize;
    if mask.dimensions() != (width, height) {
        return Err("branch mask and image extents differ".into());
    }
    let (first, last) = extent(mask.as_raw()).ok_or("empty branch mask")?;
    let top = (first / w) as u32;
    let bottom = (last / w) as u32;
    let height = bottom - top;
    if height < 16 {
        return Err("branch must have at least 17 rows to separate its tip and base".into());
    }
    let base = bottom - (height / 8).max(2);
    let matte: Vec<_> = distances(mask)
        .into_iter()
        .map(|distance| {
            let t = f64::from(
                distance
                    .saturating_sub(SOLID_FRINGE)
                    .min(FRINGE - SOLID_FRINGE),
            ) / f64::from(FRINGE - SOLID_FRINGE);
            (255.0 * (1.0 - smooth(t))).round() as u8
        })
        .collect();
    let mut rgb = original.clone();
    let mut moved = mask.clone();
    let mut residual = vec![[0.0; 3]; w];
    for y in top.saturating_sub(u32::from(FRINGE))..base {
        let t = f64::from(base - y) / f64::from(base - top);
        let dx = tip_offset * smooth(t.min(1.0));
        if dx == 0.0 {
            continue;
        }
        let row = y as usize * w;
        let original_mask = &mask.as_raw()[row..row + w];
        let source_alpha = &matte[row..row + w];
        let Some((left, right)) = extent(source_alpha) else {
            continue;
        };
        let start = left as f64 + dx.min(0.0);
        let end = right as f64 + dx.max(0.0);
        if start < 0.0 || end > f64::from(width - 1) {
            return Err(format!("branch movement leaves the frame on row {y}").into());
        }
        let sky = row_sky(original, y, left, right)?;
        residual.fill([0.0; 3]);
        for x in left..=right {
            if source_alpha[x] == 0 {
                continue;
            }
            let clear = interpolate(sky, x);
            let pixel = original[(x as u32, y)].0;
            residual[x] = std::array::from_fn(|c| {
                (f64::from(pixel[c]) - clear[c]) * f64::from(source_alpha[x]) / 255.0
            });
        }
        for x in start.floor() as usize..=end.ceil() as usize {
            let from = x as f64 - dx;
            let low = from.floor() as isize;
            let frac = from - low as f64;
            let a = sample(&residual, low, [0.0; 3]);
            let b = sample(&residual, low + 1, [0.0; 3]);
            let point = (x as u32, y);
            let old = original[point].0;
            // Transport the signed foreground contribution above the local sky.
            // Sampling it backwards with linear weights avoids holes at subpixel offsets.
            rgb[point] = Rgb(std::array::from_fn(|c| {
                (f64::from(old[c]) - residual[x][c] + a[c] + (b[c] - a[c]) * frac)
                    .round()
                    .clamp(0.0, 255.0) as u8
            }));
            let a = f64::from(sample(original_mask, low, 0));
            let b = f64::from(sample(original_mask, low + 1, 0));
            moved[point][0] = (a + (b - a) * frac).round() as u8;
        }
    }
    let tip = top..=top + 3;
    let foot = base..=bottom;
    let base_dx = mask_center(&moved, foot.clone())? - mask_center(mask, foot)?;
    let relative_tip_dx = mask_center(&moved, tip.clone())? - mask_center(mask, tip)? - base_dx;
    Ok(Bend {
        rgb,
        mask: moved,
        relative_tip_dx,
        base_dx,
    })
}

#[derive(Serialize)]
struct FrameCheck {
    frame: usize,
    tip_request_dx: f64,
    tip_measured_relative_dx: f64,
    base_dx: f64,
    changed_rgb_pixels: usize,
    changed_outside: usize,
    changed_protected: Option<usize>,
}

pub(crate) fn run(args: &[String]) -> Result<()> {
    let [input, output, keys, options @ ..] = args else {
        return Err("bend-branch TRACK_DIR NEW_DIR START,MID,END --ffmpeg EXE [--protect TRACK_DIR] [--fps N]".into());
    };
    let mut ffmpeg = None;
    let mut protect = None;
    let mut fps: u32 = 24;
    let mut seen = std::collections::HashSet::new();
    if !options.len().is_multiple_of(2) {
        return Err("bend options require values".into());
    }
    for [key, value] in options.as_chunks::<2>().0 {
        if !seen.insert(key) {
            return Err("duplicate bend option".into());
        }
        match key.as_str() {
            "--ffmpeg" => ffmpeg = Some(Path::new(value)),
            "--protect" => protect = Some(PathBuf::from(value)),
            "--fps" => fps = value.parse()?,
            _ => return Err(format!("unknown bend option {key}").into()),
        }
    }
    let ffmpeg = ffmpeg
        .filter(|path| path.is_file())
        .ok_or("supply installed FFmpeg with --ffmpeg")?;
    if !(1..=120).contains(&fps) {
        return Err("FPS must be 1..=120".into());
    }
    let started = Instant::now();
    let input = Path::new(input);
    let track = Track::read(input)?;
    let offsets = control_offsets(keys, track.sweep_dx_dy)?;
    let dims = (track.width, track.height);
    let count = track.frames.len();
    if let Some(protect) = &protect {
        let other = Track::read(protect)?;
        if (other.width, other.height) != dims || other.frames.len() != count {
            return Err("protected track must describe the same clip".into());
        }
    }
    let output = Path::new(output);
    fs::create_dir(output)?;
    let frames_out = output.join("frames");
    let masks_out = output.join("moved");
    let edit_masks_out = output.join("edit-masks");
    fs::create_dir(&frames_out)?;
    fs::create_dir(&masks_out)?;
    fs::create_dir(&edit_masks_out)?;
    let mut checks = Vec::with_capacity(count);
    for i in 0..count {
        let name = format!("{i:04}.png");
        let frame = image::open(input.join("frames").join(&name))?.into_rgb8();
        let mask = image::open(input.join("masks").join(&name))?.into_luma8();
        let allowed = image::open(input.join("affected").join(&name))?.into_luma8();
        if frame.dimensions() != dims || allowed.dimensions() != dims {
            return Err(
                format!("source frame or allowed mask dimensions changed at frame {i}").into(),
            );
        }
        let protected = protect
            .as_ref()
            .map(|dir| -> Result<_> {
                let reference = image::open(dir.join("frames").join(&name))?.into_rgb8();
                let protected = image::open(dir.join("masks").join(&name))?.into_luma8();
                if reference != frame || protected.dimensions() != dims {
                    return Err(format!("protection data differs from input frame {i}").into());
                }
                Ok(protected)
            })
            .transpose()?;
        let requested = trajectory(offsets, i, count - 1);
        let edit_mask = GrayImage::from_raw(
            dims.0,
            dims.1,
            distances(&allowed)
                .into_iter()
                .map(|d| if d < FRINGE { 255 } else { 0 })
                .collect(),
        )
        .ok_or("invalid feathered edit mask extent")?;
        let bent =
            bend_frame(&frame, &mask, requested).map_err(|error| format!("frame {i}: {error}"))?;
        let (mut changed, mut outside, mut neighbor) = (0, 0, 0);
        for (index, (old, new)) in frame.pixels().zip(bent.rgb.pixels()).enumerate() {
            if old != new {
                changed += 1;
                outside += usize::from(edit_mask.as_raw()[index] == 0);
                neighbor += usize::from(protected.as_ref().is_some_and(|m| m.as_raw()[index] != 0));
            }
        }
        if outside != 0 || neighbor != 0 {
            return Err(format!("frame {i} changed {outside} pixels outside the swept mask and {neighbor} protected pixels").into());
        }
        bent.rgb.save(frames_out.join(&name))?;
        bent.mask.save(masks_out.join(&name))?;
        edit_mask.save(edit_masks_out.join(&name))?;
        checks.push(FrameCheck {
            frame: i,
            tip_request_dx: requested,
            tip_measured_relative_dx: bent.relative_tip_dx,
            base_dx: bent.base_dx,
            changed_rgb_pixels: changed,
            changed_outside: outside,
            changed_protected: protected.as_ref().map(|_| neighbor),
        });
    }
    let spec = VideoSpec {
        width: track.width as usize,
        height: track.height as usize,
        frames: count,
        fps_num: fps,
        fps_den: 1,
    };
    mp4::encode_with_options(
        ffmpeg,
        &output.join("bend.mp4"),
        spec,
        mp4::ExportOptions::new(None, None, mp4::Quality::High)?,
        |writer| {
            for i in 0..count {
                let rgb = image::open(frames_out.join(format!("{i:04}.png")))
                    .map_err(io::Error::other)?
                    .into_rgb8();
                writer.write_frame(i, rgb.as_raw())?;
            }
            Ok::<(), io::Error>(())
        },
    )?;
    let report = serde_json::json!({"input": input, "width": dims.0, "height": dims.1, "fps": fps,
        "control_frames": [0, (count - 1) / 2, count - 1], "control_offsets_px": offsets,
        "protected_track": protect, "feather_radius_px": FRINGE, "frames": checks, "elapsed_ms": started.elapsed().as_millis() as u64,
        "peak_worker_ram_bytes": aster_core::memory::peak_working_set_bytes()?});
    serde_json::to_writer_pretty(fs::File::create_new(output.join("motion.json"))?, &report)?;
    if protect.is_some() {
        println!("bent_frames={count} outside_changes=0 protected_changes=0");
    } else {
        println!("bent_frames={count} outside_changes=0");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smooth_trajectory_hits_three_keys_within_sweep() -> Result<()> {
        let keys = control_offsets("0,24,6", [24, 0])?;
        assert_eq!(
            [
                trajectory(keys, 0, 24),
                trajectory(keys, 12, 24),
                trajectory(keys, 24, 24)
            ],
            [0.0, 24.0, 6.0]
        );
        assert!(trajectory(keys, 11, 24) > 23.0);
        assert!(control_offsets("0,25,6", [24, 0]).is_err());
        assert!(control_offsets("0,-1,0", [24, 0]).is_err());
        Ok(())
    }

    #[test]
    fn branch_tip_moves_and_base_and_exterior_stay_fixed() -> Result<()> {
        let sky = Rgb([80, 150, 228]);
        let soft_edge = Rgb([82, 148, 192]);
        let mut original = RgbImage::from_pixel(48, 32, sky);
        let mut mask = GrayImage::new(48, 32);
        for y in 4..28 {
            for x in [9, 10, 18, 19] {
                original[(x, y)] = soft_edge;
            }
            for x in 11..18 {
                original[(x, y)] = Rgb([88, 144, 56]);
                mask[(x, y)][0] = 255;
            }
        }
        let bent = bend_frame(&original, &mask, 8.0)?;
        assert!((bent.relative_tip_dx - 8.0).abs() < 0.3);
        assert_eq!(bent.base_dx, 0.0);
        assert_eq!(bent.rgb[(10, 4)], sky);
        assert_eq!(bent.rgb[(13, 4)], sky);
        assert_eq!(bent.rgb[(18, 4)], soft_edge);
        assert_eq!(bent.rgb[(21, 4)], original[(13, 4)]);
        assert_eq!(bent.rgb[(13, 27)], original[(13, 27)]);
        for (x, y, pixel) in bent.rgb.enumerate_pixels() {
            if !(9..28).contains(&x) || !(4..28).contains(&y) {
                assert_eq!(*pixel, original[(x, y)]);
            }
        }
        assert_eq!(bend_frame(&original, &mask, 0.0)?.rgb, original);
        Ok(())
    }
}
