//! Calibrated fixed-camera taxi shot. Only the *closed*, occupied vehicle is rigid.
//! The boarding frames come from the neural video. The extension is a textured
//! 3-D surface reconstructed from its last frame with independent rolling rims.
use super::{Result, sample};
use crate::shot_depth::raster_samples;
use aster_core::{mp4, video::VideoSpec};
use image::{GrayImage, Rgb, RgbImage};
use serde::Deserialize;
use std::{
    fs::{self, File},
    io::{self, Read, Seek, SeekFrom},
    path::Path,
    time::Instant,
};

mod boarding;
mod street;
const W: usize = 896;
const H: usize = 448;
type P = [f64; 3];
type Uv = [f64; 2];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Axle {
    center: Uv,
    radius_px: f64,
    rim: Uv,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Shot {
    focal_px: f64,
    radius_m: f64,
    wheels: [Axle; 2],
    duration_frames: usize,
    travel_m: f64,
    live_right_px: f64,
    outline: Vec<Uv>,
}

fn smooth(x: f64) -> f64 {
    let t = x.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn blend(a: [u8; 3], b: P, t: f64) -> Rgb<u8> {
    Rgb(std::array::from_fn(|i| {
        (f64::from(a[i]) * (1. - t) + b[i] * t).round() as u8
    }))
}

impl Shot {
    fn validate(&self) -> Result<()> {
        let within = |[x, y]: Uv| (0.0..W as f64).contains(&x) && (0.0..H as f64).contains(&y);
        if !(800.0..=2200.).contains(&self.focal_px)
            || !(0.25..=0.42).contains(&self.radius_m)
            || !(40..=96).contains(&self.duration_frames)
            || !(4.0..=7.0).contains(&self.travel_m)
            || !(260.0..=470.).contains(&self.live_right_px)
            || !(12..=200).contains(&self.outline.len())
            || !self.outline.iter().copied().all(within)
        {
            return Err("invalid taxi shot calibration".into());
        }
        for axle in &self.wheels {
            let [x, y] = axle.center;
            if !(50.0..=83.).contains(&axle.radius_px)
                || !(300.0..390.).contains(&y)
                || !axle
                    .rim
                    .into_iter()
                    .all(|r| (30.0..axle.radius_px).contains(&r))
                || !within([x - axle.rim[0], y - axle.rim[1]])
                || !within([x + axle.rim[0], y + axle.rim[1]])
            {
                return Err("invalid axle geometry".into());
            }
        }
        let [rear, front] = &self.wheels;
        if !(400.0..=540.).contains(&(front.center[0] - rear.center[0]))
            || !(1.0..=1.24).contains(&(front.radius_px / rear.radius_px))
            || !(2.1..=3.25).contains(&self.wheelbase())
        {
            return Err("inconsistent wheelbase or perspective".into());
        }
        let end = self.translation(self.travel_m);
        for v in self.mesh() {
            let p = self.project(v.pos, end);
            if p[2] <= 0. || p[2] > 1. {
                return Err("vehicle would cross camera near plane".into());
            }
        }
        Ok(())
    }

    fn unproject(&self, [x, y]: Uv, z: f64) -> P {
        [
            (x - W as f64 * 0.5) * z / self.focal_px,
            (y - H as f64 * 0.5) * z / self.focal_px,
            z,
        ]
    }

    fn project(&self, p: P, shift: P) -> P {
        let z = p[2] + shift[2];
        [
            W as f64 * 0.5 + self.focal_px * (p[0] + shift[0]) / z,
            H as f64 * 0.5 + self.focal_px * (p[1] + shift[1]) / z,
            z.recip(),
        ]
    }

    fn axles(&self) -> [P; 2] {
        self.wheels
            .each_ref()
            .map(|w| self.unproject(w.center, self.focal_px * self.radius_m / w.radius_px))
    }

    fn axis(&self) -> P {
        let [a, b] = self.axles();
        std::array::from_fn(|i| b[i] - a[i])
    }

    fn wheelbase(&self) -> f64 {
        self.axis().into_iter().map(|v| v * v).sum::<f64>().sqrt()
    }

    fn translation(&self, distance: f64) -> P {
        let scale = distance / self.wheelbase();
        self.axis().map(|v| v * scale)
    }

    // The wheels constrain the near side plane. Recess the glazing, roof
    // and nose behind it. These offsets are specific to this camera angle.
    fn surface(&self, [x, y]: Uv) -> P {
        let [rear, front] = &self.wheels;
        let t = (x - rear.center[0]) / (front.center[0] - rear.center[0]);
        let radius = rear.radius_px + (front.radius_px - rear.radius_px) * t;
        let glass = smooth((199. - y) / 114.);
        let hood = smooth((x - 541.) / 166.) * smooth((255. - y) / 87.);
        let nose = smooth((x - 725.) / 169.);
        let z = self.focal_px * self.radius_m / radius + 0.31 * glass + 0.35 * hood + 0.55 * nose;
        self.unproject([x, y], z)
    }

    fn mesh(&self) -> Vec<Vertex> {
        (0..=H / 8)
            .flat_map(|j| {
                (0..=W / 8).map(move |i| {
                    let uv = [(8 * i) as f64, (8 * j) as f64];
                    Vertex {
                        uv,
                        pos: self.surface(uv),
                    }
                })
            })
            .collect()
    }

    // Integrate constant acceleration from rest. Source frame is t=0.
    fn distance(&self, frame: usize) -> f64 {
        self.travel_m * (frame as f64 / self.duration_frames as f64).powi(2)
    }

    fn motion(&self, frame: usize) -> Motion {
        let distance = self.distance(frame);
        let shift = self.translation(distance);
        let centers = self.axles().map(|p| self.project(p, shift));
        Motion {
            frame,
            distance_m: distance,
            shift,
            centers,
            angle_rad: distance / self.radius_m,
        }
    }

    fn alpha(&self, scale: u32) -> GrayImage {
        // Scan-convert the body silhouette at four vertical samples per row.
        let s = f64::from(scale);
        let mut mask = GrayImage::new(W as u32 * scale, H as u32 * scale);
        let mut intersections = Vec::new();
        for y in 0..mask.height() {
            for j in 0..4 {
                let v = (f64::from(y) + (f64::from(j) + 0.5) * 0.25) / s;
                intersections.clear();
                for (&[ax, ay], &[bx, by]) in
                    self.outline.iter().zip(self.outline.iter().cycle().skip(1))
                {
                    if (ay > v) != (by > v) {
                        intersections.push(s * (ax + (bx - ax) * (v - ay) / (by - ay)));
                    }
                }
                intersections.sort_by(f64::total_cmp);
                for pair in intersections.as_chunks::<2>().0 {
                    for x in pair[0].floor() as u32..pair[1].ceil() as u32 {
                        let start = f64::from(x);
                        let cover = (pair[1].min(start + 1.) - pair[0].max(start)).clamp(0., 1.);
                        let a = &mut mask[(x, y)][0];
                        *a = a.saturating_add((cover * 64.).round() as u8);
                    }
                }
            }
        }
        mask
    }
}

#[derive(serde::Serialize)]
struct Motion {
    frame: usize,
    distance_m: f64,
    shift: P,
    centers: [P; 2],
    angle_rad: f64,
}

struct Vertex {
    uv: Uv,
    pos: P,
}

struct Renderer<'a> {
    shot: &'a Shot,
    scale: f64,
    mask: GrayImage,
    vehicle: &'a RgbImage,
    street: RgbImage,
    vertices: Vec<Vertex>,
}

impl<'a> Renderer<'a> {
    fn new(shot: &'a Shot, vehicle: &'a RgbImage, scale: u32) -> Self {
        let mask = shot.alpha(scale);
        let street = street::background(vehicle, &mask, scale);
        Self {
            shot,
            mask,
            vehicle,
            street,
            scale: f64::from(scale),
            vertices: shot.mesh(),
        }
    }

    fn texture(&self, [x, y]: Uv, motion: &Motion, (sin, cos): (f64, f64)) -> P {
        let s = self.scale;
        let get = |u: f64, v: f64| sample(self.vehicle, u * s - 0.5, v * s - 0.5);
        for wheel in &self.shot.wheels {
            let [cx, cy] = wheel.center;
            let [rx, ry] = wheel.rim;
            let (u, v) = ((x - cx) / rx, (y - cy) / ry);
            let r2 = u * u + v * v;
            if r2 <= 1. {
                let c = get(cx + rx * (cos * u + sin * v), cy + ry * (cos * v - sin * u));
                if r2 < 0.84 {
                    return c;
                }
                let t = smooth((1. - r2) / 0.16);
                let original = get(x, y);
                return std::array::from_fn(|i| t * c[i] + (1. - t) * original[i]);
            }
        }
        let mut c = get(x, y);
        // Broad environment reflection passes across the glazing as the car moves.
        let window = smooth((y - 105.) / 24.)
            * smooth((187. + 0.053 * (x - 164.) - y) / 10.)
            * smooth((x - 156. - (185. - y) * 0.95) / 12.)
            * smooth((556. - (208. - y) * 1.16 - x) / 12.);
        if window > 0. {
            let shine = |v: f64| (-((v - 495.) / 88.).powi(2)).exp();
            let u = x + y * 0.28;
            let light = window * 15. * (shine(u + motion.distance_m * 210.) - shine(u));
            c = c.map(|v| v + light);
        }
        c
    }

    fn render(&self, motion: &Motion) -> (RgbImage, usize) {
        let (w, h) = self.vehicle.dimensions();
        let size = [w as usize, h as usize];
        let mut frame = street::shadow(&self.street, motion, self.shot, self.scale);
        // Transition the parked shadow before drawing the current vehicle.
        // A dissolve after rasterization would leave a double rim/letter edge.
        let amount = smooth(motion.distance_m / 0.05);
        if amount < 1. {
            for ((pixel, old), &coverage) in frame
                .pixels_mut()
                .zip(self.vehicle.pixels())
                .zip(self.mask.as_raw())
            {
                if coverage == 0 {
                    *pixel = blend(old.0, pixel.0.map(f64::from), amount);
                }
            }
        }
        let mut buffer = vec![0.; (w * h) as usize];
        let s = self.scale;
        let points: Vec<_> = self
            .vertices
            .iter()
            .map(|v| {
                let [x, y, inv] = self.shot.project(v.pos, motion.shift);
                [x * s, y * s, inv]
            })
            .collect();
        let rotation = motion.angle_rad.sin_cos();
        let mut visible = 0;
        let stride = W / 8 + 1;
        for row in 0..H / 8 {
            for col in 0..W / 8 {
                let a = row * stride + col;
                for indices in [[a, a + 1, a + stride], [a + 1, a + stride + 1, a + stride]] {
                    let triangle = indices.map(|i| points[i]);
                    let uv = indices.map(|i| self.vertices[i].uv);
                    raster_samples(triangle, size, |index, inv, b| {
                        if buffer[index] >= inv {
                            return;
                        }
                        let [u, v]: Uv = std::array::from_fn(|n| {
                            (b[0] * triangle[0][2] * uv[0][n]
                                + b[1] * triangle[1][2] * uv[1][n]
                                + b[2] * triangle[2][2] * uv[2][n])
                                / inv
                        });
                        let alpha = image::imageops::interpolate_bilinear(
                            &self.mask,
                            (u * s - 0.5) as f32,
                            (v * s - 0.5) as f32,
                        )
                        .map_or(0, |p| p[0]);
                        if alpha == 0 {
                            return;
                        }
                        if buffer[index] == 0. {
                            visible += 1;
                        }
                        buffer[index] = inv;
                        let pos = (index % size[0], index / size[0]);
                        let pixel = &mut frame[(pos.0 as u32, pos.1 as u32)];
                        let color = self.texture([u, v], motion, rotation);
                        *pixel = blend(pixel.0, color, f64::from(alpha) / 255.);
                    });
                }
            }
        }
        (frame, visible)
    }
}

fn frame_at(input: &mut File, w: u32, h: u32, i: usize) -> io::Result<RgbImage> {
    let mut frame = RgbImage::new(w, h);
    input.seek(SeekFrom::Start(i as u64 * u64::from(w * h * 3)))?;
    input.read_exact(frame.as_mut())?;
    Ok(frame)
}

fn live_area(frame: &mut RgbImage, anchor: &RgbImage, right: f64, scale: f64) {
    for (x, y, pixel) in frame.enumerate_pixels_mut() {
        let x0 = f64::from(x) / scale;
        let y0 = f64::from(y) / scale;
        let live = smooth((right - x0) / 15.) * smooth((x0 - 15.) / 25.) * smooth((443. - y0) / 9.);
        if live < 1. {
            *pixel = blend(anchor[(x, y)].0, pixel.0.map(f64::from), live);
        }
    }
}

pub(crate) fn run(args: &[String]) -> Result<()> {
    let [raw, scale, calibration, out, flag, ffmpeg, rest @ ..] = args else {
        return Err("drive-away BOARDING.rgb SCALE_1_OR_2 SHOT.json NEW_DIR --ffmpeg PATH [--boarding-reference CLOSED.png]".into());
    };
    let start = Instant::now();
    let scale = scale.parse::<u32>()?;
    let ffmpeg = Path::new(ffmpeg);
    if !(1..=2).contains(&scale) || flag != "--ffmpeg" || !ffmpeg.is_file() {
        return Err("expected scale 1 or 2 and an installed FFmpeg executable".into());
    }
    let mut data = Vec::new();
    File::open(calibration)?
        .take(16385)
        .read_to_end(&mut data)?;
    if data.len() > 16384 {
        return Err("shot exceeds 16 KiB".into());
    }
    let shot: Shot = serde_json::from_slice(&data)?;
    shot.validate()?;
    let (w, h) = (W as u32 * scale, H as u32 * scale);
    let mut input = File::open(raw)?;
    let meta = input.metadata()?;
    let stride = u64::from(w * h * 3);
    let count = meta.len() / stride;
    if !meta.is_file() || !(1..=129).contains(&count) || !meta.len().is_multiple_of(stride) {
        return Err("expected 1..129 complete calibrated RGB24 frames".into());
    }
    let n = count as usize;
    let correction = match rest {
        [] => None,
        [opt, plate] if opt == "--boarding-reference" && n == 96 => Some(boarding::Layers::new(
            Path::new(plate),
            frame_at(&mut input, w, h, 52)?,
            scale,
        )?),
        _ => return Err("optional --boarding-reference requires the 96-frame taxi shot".into()),
    };
    let mut anchor = frame_at(&mut input, w, h, n - 1)?;
    if let Some(ref layers) = correction {
        layers.apply(&mut anchor, n - 1);
    }
    let renderer = Renderer::new(&shot, &anchor, scale);
    let motion: Vec<_> = (1..=shot.duration_frames).map(|i| shot.motion(i)).collect();
    if renderer.render(motion.last().unwrap()).1 > 0 {
        return Err("increase travel distance: car still in frame".into());
    }
    let spec = VideoSpec {
        width: w as usize,
        height: h as usize,
        frames: n + shot.duration_frames,
        fps_num: 24,
        fps_den: 1,
    };
    let options = mp4::ExportOptions::new(None, None, mp4::Quality::High)?;
    spec.frame_bytes()?;
    let dir = Path::new(out);
    fs::create_dir(dir)?;
    fs::write(dir.join("calibration.json"), data)?;
    fs::write(dir.join("motion.json"), serde_json::to_vec_pretty(&motion)?)?;
    renderer.street.save(dir.join("street.png"))?;
    renderer.mask.save(dir.join("matte.png"))?;
    mp4::encode_with_options(ffmpeg, &dir.join("taxi.mp4"), spec, options, |writer| {
        for i in 0..n {
            let mut frame = frame_at(&mut input, w, h, i)?;
            if let Some(ref layers) = correction {
                layers.apply(&mut frame, i);
            }
            live_area(&mut frame, &anchor, shot.live_right_px, renderer.scale);
            writer.write_frame(i, frame.as_raw())?;
        }
        for m in &motion {
            let (frame, visible) = renderer.render(m);
            if m.frame == 1 || m.frame % 8 == 0 {
                println!(
                    "drive_frame={} distance_m={:.4} visible_pixels={visible}",
                    m.frame, m.distance_m
                );
            }
            writer.write_frame(n + m.frame - 1, frame.as_raw())?;
        }
        Ok(())
    })?;
    println!(
        "boarding_frames={n} exit_frames={} wheelbase_m={:.4} elapsed_ms={} peak_worker_bytes={:?}",
        shot.duration_frames,
        shot.wheelbase(),
        start.elapsed().as_millis(),
        aster_core::memory::peak_working_set_bytes()?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Shot {
        serde_json::from_str(include_str!("../../../../examples/taxi-exit.json")).unwrap()
    }

    #[test]
    fn rigid_projection_rolls_and_leaves_frame() {
        let shot = fixture();
        shot.validate().unwrap();
        let mut last = 0.;
        for i in 0..=shot.duration_frames {
            let m = shot.motion(i);
            let [a, b] = m
                .centers
                .map(|[x, y, inv]| shot.unproject([x, y], inv.recip()));
            let length = (0..3)
                .map(|axis| (a[axis] - b[axis]).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!((length - shot.wheelbase()).abs() < 1e-9);
            assert!((shot.radius_m * m.angle_rad - m.distance_m).abs() < 1e-9);
            assert!(m.centers[0][0] > last);
            last = m.centers[0][0];
        }
        let anchor = RgbImage::from_pixel(W as u32, H as u32, Rgb([5, 110, 255]));
        let renderer = Renderer::new(&shot, &anchor, 1);
        let (parked, visible) = renderer.render(&shot.motion(0));
        assert!(visible > 140000);
        assert_eq!(parked[(440, 270)], anchor[(440, 270)]);
        assert_eq!(renderer.render(&shot.motion(shot.duration_frames)).1, 0);
    }

    #[test]
    fn short_motion_preserves_single_letter_edge() {
        let shot = fixture();
        let anchor = RgbImage::from_fn(W as u32, H as u32, |x, _| {
            Rgb([if x >= 440 { 250 } else { 0 }; 3])
        });
        let renderer = Renderer::new(&shot, &anchor, 1);
        let (frame, _) = renderer.render(&shot.motion(4));
        let line: Vec<_> = (432..456).map(|x| frame[(x, 255)][0]).collect();
        assert_eq!(frame[(441, 255)][0], 0);
        assert!(line.windows(2).all(|p| p[0] <= p[1]));
        assert!(line.iter().filter(|&&v| v > 0 && v < 250).count() <= 1);
    }

    #[test]
    fn rejects_invalid_travel_or_wheels_and_preserves_live_pixels() {
        let mut shot = fixture();
        shot.travel_m = f64::NAN;
        assert!(shot.validate().is_err());
        let mut shot = fixture();
        shot.wheels[0].radius_px = 0.;
        assert!(shot.validate().is_err());
        let anchor = RgbImage::new(896, 448);
        let mut frame = RgbImage::from_pixel(896, 448, Rgb([45, 54, 4]));
        live_area(&mut frame, &anchor, 363., 1.);
        assert_eq!(frame[(230, 400)], Rgb([45, 54, 4]));
        assert_eq!(frame[(620, 230)], Rgb([0; 3]));
    }
}
