//! Local corrections for a calibrated, rolling vehicle in a fixed shot.
pub(crate) mod departure;
use crate::weights::Result;
use aster_core::{mp4, video::VideoSpec};
use image::{GrayImage, Rgb, RgbImage};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::{self, Read},
    path::Path,
};

#[cfg_attr(test, derive(Clone))]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Wheel {
    center: [u32; 2],
    rim_radius: [u32; 2],
    rolling_radius: f64,
    #[serde(default)]
    trajectory: Vec<WheelKey>,
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct WheelKey {
    frame: usize,
    center: [f64; 2],
    rim_radius: [f64; 2],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Geometry {
    anchor: usize,
    max_shift: u32,
    landmarks: Vec<[u32; 4]>,
    wheels: Vec<Wheel>,
    glass: Vec<[u32; 2]>,
}

fn inside([x, y, w, h]: [u32; 4], [width, height]: [u32; 2], extra: u32) -> bool {
    w > 0
        && h > 0
        && u64::from(x) + u64::from(w) + u64::from(extra) <= u64::from(width)
        && u64::from(y) + u64::from(h) <= u64::from(height)
}

fn cross(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

impl Geometry {
    fn projected(&self) -> bool {
        self.wheels.iter().all(|wheel| !wheel.trajectory.is_empty())
    }

    fn validate(&self, size: [u32; 2], frames: usize) -> Result<()> {
        if self.anchor >= frames.saturating_sub(1) || self.wheels.len() != 2 {
            return Err("invalid side-view calibration range or landmark count".into());
        }
        let projected = self.projected();
        if projected {
            if self.max_shift != 0 || !self.landmarks.is_empty() || !self.glass.is_empty() {
                return Err(
                    "projected rims use wheel trajectories and no body or window calibration"
                        .into(),
                );
            }
        } else if self.wheels.iter().any(|wheel| !wheel.trajectory.is_empty())
            || !(1..=160).contains(&self.max_shift)
            || !(2..=6).contains(&self.landmarks.len())
            || !(3..=8).contains(&self.glass.len())
        {
            return Err("invalid side-view calibration range or landmark count".into());
        }
        for &[x, y, w, h] in &self.landmarks {
            if !(12..=96).contains(&w)
                || !(12..=96).contains(&h)
                || !inside([x, y, w, h], size, self.max_shift)
            {
                return Err(
                    "landmark must fit in every position within the calibrated sweep".into(),
                );
            }
        }
        for wheel in &self.wheels {
            let [x, y] = wheel.center;
            let [rx, ry] = wheel.rim_radius;
            if !(12..=100).contains(&rx)
                || !(12..=100).contains(&ry)
                || !(f64::from(ry)..=150.0).contains(&wheel.rolling_radius)
                || x < rx
                || y < ry
                || !inside(
                    [x - rx, y - ry, 2 * rx + 1, 2 * ry + 1],
                    size,
                    self.max_shift,
                )
            {
                return Err(
                    "wheel radius or calibrated sweep lies outside the supported range".into(),
                );
            }
            if projected {
                let keys = &wheel.trajectory;
                if !(2..=32).contains(&keys.len())
                    || keys[0].frame != self.anchor
                    || keys[0].center != wheel.center.map(f64::from)
                    || keys[0].rim_radius != wheel.rim_radius.map(f64::from)
                    || keys.last().is_none_or(|key| key.frame != frames - 1)
                    || keys
                        .windows(2)
                        .any(|p| p[0].frame >= p[1].frame || p[0].center[0] > p[1].center[0])
                {
                    return Err("wheel trajectories must begin at the anchor and progress through the last frame".into());
                }
                for pose in keys {
                    for (axis, extent) in size.into_iter().enumerate() {
                        if !(0.0..f64::from(extent)).contains(&pose.center[axis])
                            || !(12.0..=100.0).contains(&pose.rim_radius[axis])
                        {
                            return Err("invalid projected wheel center or radius".into());
                        }
                    }
                }
            }
        }
        for (i, &a) in self.glass.iter().enumerate() {
            let b = self.glass[(i + 1) % self.glass.len()];
            if !inside([a[0], a[1], 1, 1], size, self.max_shift)
                || self.glass.iter().enumerate().any(|(j, &p)| {
                    j != i
                        && j != (i + 1) % self.glass.len()
                        && cross(a.map(f64::from), b.map(f64::from), p.map(f64::from)) <= 0.0
                })
            {
                return Err(
                    "window requires a convex clockwise polygon inside the calibrated sweep".into(),
                );
            }
        }
        Ok(())
    }
}

fn projected_wheel(wheel: &Wheel, frame: usize) -> (WheelKey, f64, f64) {
    let mut angle = 0.0;
    let base = wheel.trajectory[0];
    for pair in wheel.trajectory.windows(2) {
        let [a, b] = [pair[0], pair[1]];
        let phase = (frame.saturating_sub(a.frame) as f64 / (b.frame - a.frame) as f64).min(1.0);
        let interpolate =
            |x: [f64; 2], y: [f64; 2]| std::array::from_fn(|i| x[i] + (y[i] - x[i]) * phase);
        let center = interpolate(a.center, b.center);
        let rim_radius = interpolate(a.rim_radius, b.rim_radius);
        let mean_radius =
            wheel.rolling_radius * (a.rim_radius[0] + rim_radius[0]) * 0.5 / base.rim_radius[0];
        angle += (center[0] - a.center[0]) / mean_radius;
        if frame <= b.frame {
            return (
                WheelKey {
                    frame,
                    center,
                    rim_radius,
                },
                angle,
                (center[0] - base.center[0]) / 2.0,
            );
        }
    }
    unreachable!("validated trajectories include last frame")
}

fn match_cost(anchor: &RgbImage, frame: &RgbImage, areas: &[[u32; 4]], shift: u32) -> f64 {
    let mut cost = 0.0;
    for &[x, y, w, h] in areas {
        let mut diff = 0_u32;
        for row in (y..y + h).step_by(2) {
            for col in (x..x + w).step_by(2) {
                diff += anchor[(col, row)]
                    .0
                    .iter()
                    .zip(frame[(col + shift, row)].0)
                    .map(|(&a, b)| u32::from(a.abs_diff(b)))
                    .sum::<u32>();
            }
        }
        cost += f64::from(diff) / f64::from(w.div_ceil(2) * h.div_ceil(2) * 3);
    }
    cost / areas.len() as f64
}

fn track(anchor: &RgbImage, frame: &RgbImage, geometry: &Geometry, previous: f64) -> (f64, f64) {
    let lo = (previous.round() as u32).saturating_sub(2);
    let hi = (lo + 20).min(geometry.max_shift);
    let cost = |x| match_cost(anchor, frame, &geometry.landmarks, x);
    let (shift, best) = (lo..=hi)
        .map(|x| (x, cost(x)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .expect("bounded nonempty window");
    let offset = if shift > lo && shift < hi {
        let (a, b) = (cost(shift - 1), cost(shift + 1));
        let curvature = a + b - 2.0 * best;
        if curvature > 0.0 {
            ((a - b) / (2.0 * curvature)).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    } else {
        0.0
    };
    ((f64::from(shift) + offset).max(previous), best)
}

fn sample(source: &RgbImage, x: f64, y: f64) -> [f64; 3] {
    let x = x.clamp(0.0, f64::from(source.width() - 1));
    let y = y.clamp(0.0, f64::from(source.height() - 1));
    let (ix, iy) = (x.floor() as u32, y.floor() as u32);
    let (nx, ny) = (
        (ix + 1).min(source.width() - 1),
        (iy + 1).min(source.height() - 1),
    );
    let (dx, dy) = (x - f64::from(ix), y - f64::from(iy));
    std::array::from_fn(|c| {
        let a = f64::from(source[(ix, iy)][c]) * (1.0 - dx) + f64::from(source[(nx, iy)][c]) * dx;
        let b = f64::from(source[(ix, ny)][c]) * (1.0 - dx) + f64::from(source[(nx, ny)][c]) * dx;
        a * (1.0 - dy) + b * dy
    })
}

fn blend(target: &mut RgbImage, mask: &mut GrayImage, p: (u32, u32), color: [f64; 3], amount: f64) {
    let alpha = amount.clamp(0.0, 1.0);
    let alpha = alpha * alpha * (3.0 - 2.0 * alpha);
    if alpha > 0.0 {
        let old = target[p].0;
        target[p] = Rgb(std::array::from_fn(|c| {
            (f64::from(old[c]) * (1.0 - alpha) + color[c] * alpha).round() as u8
        }));
        mask[p][0] = 255;
    }
}

fn render_wheel(
    anchor: &RgbImage,
    current: &mut RgbImage,
    mask: &mut GrayImage,
    wheel: &Wheel,
    pose: WheelKey,
    angle: f64,
    ramp: f64,
) {
    let [cx, cy] = wheel.center.map(f64::from);
    let [rx, ry] = wheel.rim_radius.map(f64::from);
    let [x0, y0] = pose.center;
    let [rw, rh] = pose.rim_radius;
    let (sin, cos) = angle.sin_cos();
    for y in (y0 - rh).floor() as u32..=((y0 + rh).ceil() as u32).min(current.height() - 1) {
        for x in (x0 - rw).floor() as u32..=((x0 + rw).ceil() as u32).min(current.width() - 1) {
            let u = (f64::from(x) - x0) / rw;
            let v = (f64::from(y) - y0) / rh;
            let distance = u.hypot(v);
            if distance < 1.0 {
                let sx = cx + rx * (cos * u + sin * v);
                let sy = cy + ry * (cos * v - sin * u);
                blend(
                    current,
                    mask,
                    (x, y),
                    sample(anchor, sx, sy),
                    ((1.0 - distance) * 7.0).min(ramp.min(1.0)),
                );
            }
        }
    }
}

fn repair(anchor: &RgbImage, current: &mut RgbImage, mask: &mut GrayImage, g: &Geometry, dx: f64) {
    if dx < 0.2 {
        return;
    }
    let ramp = (dx / 2.0).min(1.0);
    for wheel in &g.wheels {
        let [x, y] = wheel.center.map(f64::from);
        let pose = WheelKey {
            frame: 0,
            center: [x + dx, y],
            rim_radius: wheel.rim_radius.map(f64::from),
        };
        render_wheel(
            anchor,
            current,
            mask,
            wheel,
            pose,
            dx / wheel.rolling_radius,
            ramp,
        );
    }
    let (mut low, mut high) = ([u32::MAX; 2], [0; 2]);
    for &point in &g.glass {
        for i in 0..2 {
            low[i] = low[i].min(point[i]);
            high[i] = high[i].max(point[i]);
        }
    }
    let edges: Vec<_> = g
        .glass
        .iter()
        .zip(g.glass.iter().cycle().skip(1))
        .map(|(&a, &b)| {
            let (a, b) = (a.map(f64::from), b.map(f64::from));
            (a, b, (b[0] - a[0]).hypot(b[1] - a[1]).recip())
        })
        .collect();
    for y in low[1]..=high[1] {
        for x in low[0] + dx.floor() as u32..=high[0] + dx.ceil() as u32 {
            let point = [f64::from(x) - dx, f64::from(y)];
            let interior = edges
                .iter()
                .map(|&(a, b, scale)| cross(a, b, point) * scale)
                .fold(f64::INFINITY, f64::min);
            if interior > 0.0 {
                blend(
                    current,
                    mask,
                    (x, y),
                    sample(anchor, point[0], point[1]),
                    (interior / 7.0).min(ramp),
                );
            }
        }
    }
}

#[derive(Serialize)]
struct Check {
    frame: usize,
    shift_px: f64,
    average_landmark_error_rgb8: f64,
    changed_pixels: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    rims: Vec<WheelKey>,
}

pub(crate) fn run(args: &[String]) -> Result<()> {
    let [source, spec, output, flag, ffmpeg] = args else {
        return Err("stabilize-car PNG_DIR CALIBRATION.json NEW_DIR --ffmpeg EXE (24 FPS)".into());
    };
    let ffmpeg = Path::new(ffmpeg);
    if flag != "--ffmpeg" || !ffmpeg.is_file() {
        return Err("supply the installed FFmpeg executable".into());
    }
    let mut data = Vec::new();
    fs::File::open(spec)?.take(32_769).read_to_end(&mut data)?;
    if data.len() > 32_768 {
        return Err("calibration exceeds 32 KiB".into());
    }
    let geometry: Geometry = serde_json::from_slice(&data)?;
    let source = Path::new(source);
    let count = fs::read_dir(source)?.count();
    if !(2..=128).contains(&count) {
        return Err("expected 2..128 contiguous PNG frames".into());
    }
    let load = |i| -> Result<RgbImage> {
        Ok(image::open(source.join(format!("{i:04}.png")))?.into_rgb8())
    };
    let anchor = load(geometry.anchor)?;
    let (width, height) = anchor.dimensions();
    if u64::from(width) * u64::from(height) > 2_073_600 {
        return Err("frame exceeds 2,073,600 pixels".into());
    }
    geometry.validate([width, height], count)?;
    let out = Path::new(output);
    fs::create_dir(out)?;
    fs::create_dir(out.join("frames"))?;
    fs::create_dir(out.join("masks"))?;
    let mut shifts = vec![(0.0, 0.0); count];
    let mut previous = 0.0;
    let projected = geometry.projected();
    for (i, row) in shifts
        .iter_mut()
        .enumerate()
        .skip(geometry.anchor + 1)
        .filter(|_| !projected)
    {
        let frame = load(i)?;
        if frame.dimensions() != (width, height) {
            return Err("image dimensions changed mid-clip".into());
        }
        let (dx, cost) = track(&anchor, &frame, &geometry, previous);
        if cost > 35.0 || dx - previous > 12.0 {
            return Err(format!(
                "ambiguous vehicle translation on frame {i}: dx={dx:.2}, error={cost:.2}"
            )
            .into());
        }
        *row = (dx, cost);
        previous = dx;
    }
    let mut checks = Vec::with_capacity(count);
    for (i, &(dx, cost)) in shifts.iter().enumerate() {
        let mut frame = load(i)?;
        if frame.dimensions() != (width, height) {
            return Err("image dimensions changed mid-clip".into());
        }
        let mut mask = GrayImage::new(width, height);
        let mut changed_pixels = 0;
        let mut shift = if i > geometry.anchor && i + 1 < count {
            (shifts[i - 1].0 + 2.0 * dx + shifts[i + 1].0) * 0.25
        } else {
            dx
        };
        let mut rims = Vec::new();
        if i > geometry.anchor {
            let original = frame.clone();
            if projected {
                for wheel in &geometry.wheels {
                    let (pose, angle, ramp) = projected_wheel(wheel, i);
                    shift = shift.max(pose.center[0] - f64::from(wheel.center[0]));
                    render_wheel(&anchor, &mut frame, &mut mask, wheel, pose, angle, ramp);
                    rims.push(pose);
                }
            } else {
                repair(&anchor, &mut frame, &mut mask, &geometry, shift);
            }
            for (index, (a, b)) in original.pixels().zip(frame.pixels()).enumerate() {
                if a != b {
                    if mask.as_raw()[index] == 0 {
                        return Err("repair changed unmasked RGB".into());
                    }
                    changed_pixels += 1;
                }
            }
        }
        let name = format!("{i:04}.png");
        frame.save(out.join("frames").join(&name))?;
        mask.save(out.join("masks").join(&name))?;
        checks.push(Check {
            frame: i,
            shift_px: shift,
            average_landmark_error_rgb8: cost,
            changed_pixels,
            rims,
        });
    }
    let video = VideoSpec {
        width: width as usize,
        height: height as usize,
        frames: count,
        fps_num: 24,
        fps_den: 1,
    };
    mp4::encode_with_options(
        ffmpeg,
        &out.join("stabilized.mp4"),
        video,
        mp4::ExportOptions::new(None, None, mp4::Quality::High)?,
        |writer| {
            for i in 0..count {
                let frame = image::open(out.join(format!("frames/{i:04}.png")))
                    .map_err(io::Error::other)?
                    .into_rgb8();
                writer.write_frame(i, frame.as_raw())?;
            }
            Ok(())
        },
    )?;
    serde_json::to_writer_pretty(fs::File::create_new(out.join("motion.json"))?, &checks)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projected_rim_changes_position_and_scale_and_rolls_only_forward() -> Result<()> {
        let wheel = Wheel {
            center: [30, 35],
            rim_radius: [12, 16],
            rolling_radius: 20.0,
            trajectory: vec![
                WheelKey {
                    frame: 2,
                    center: [30.0, 35.0],
                    rim_radius: [12.0, 16.0],
                },
                WheelKey {
                    frame: 6,
                    center: [54.0, 39.0],
                    rim_radius: [16.0, 20.0],
                },
                WheelKey {
                    frame: 8,
                    center: [60.0, 42.0],
                    rim_radius: [16.0, 20.0],
                },
            ],
        };
        let (middle, angle, _) = projected_wheel(&wheel, 4);
        assert_eq!(middle.center, [42.0, 37.0]);
        assert_eq!(middle.rim_radius, [14.0, 18.0]);
        assert!((angle - 12.0 / (20.0 * 13.0 / 12.0)).abs() < 1e-12);
        let (_, end_angle, _) = projected_wheel(&wheel, 8);
        assert!(
            (end_angle - (24.0 / (20.0 * 14.0 / 12.0) + 6.0 / (20.0 * 16.0 / 12.0))).abs() < 1e-12
        );
        let geometry = Geometry {
            anchor: 2,
            max_shift: 0,
            landmarks: Vec::new(),
            glass: Vec::new(),
            wheels: vec![wheel.clone(), wheel],
        };
        geometry.validate([100, 90], 9)?;
        assert!(geometry.validate([100, 90], 10).is_err());
        Ok(())
    }

    #[test]
    fn tracks_translation_and_rotates_rim_without_changing_the_exterior() -> Result<()> {
        let mut anchor = RgbImage::new(200, 120);
        for (x, y, p) in anchor.enumerate_pixels_mut() {
            *p = Rgb([
                ((x * 31 + y * 29) % 251) as u8,
                (x ^ y) as u8,
                (x * 5 % 233) as u8,
            ]);
        }
        let wheel = |x| Wheel {
            center: [x, 87],
            rim_radius: [13, 13],
            rolling_radius: 20.0,
            trajectory: Vec::new(),
        };
        let geometry = Geometry {
            anchor: 0,
            max_shift: 18,
            landmarks: vec![[20, 20, 20, 20], [100, 20, 20, 20]],
            wheels: vec![wheel(40), wheel(120)],
            glass: vec![[23, 23], [55, 23], [55, 45], [23, 45]],
        };
        geometry.validate([200, 120], 2)?;
        let mut moved = RgbImage::new(200, 120);
        for (x, y, p) in moved.enumerate_pixels_mut() {
            if x >= 8 {
                *p = anchor[(x - 8, y)];
            }
        }
        let (shift, error) = track(&anchor, &moved, &geometry, 0.0);
        assert!(error < 1.0 && (shift - 8.0).abs() < 0.03);
        let original = moved.clone();
        let mut mask = GrayImage::new(200, 120);
        repair(&anchor, &mut moved, &mut mask, &geometry, 8.0);
        assert_ne!(moved[(53, 87)], original[(53, 87)]);
        assert_eq!(moved[(68, 87)], original[(68, 87)]);
        assert_eq!(moved[(58, 29)], original[(58, 29)]);
        assert!(
            original
                .pixels()
                .zip(moved.pixels())
                .zip(mask.pixels())
                .all(|((a, b), p)| a == b || p[0] != 0)
        );
        Ok(())
    }
}
