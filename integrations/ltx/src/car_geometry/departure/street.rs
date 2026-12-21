//! One stationary background for the brick-wall shot. Complete hidden regions
//! from visible courses, stone, curb and road in the same neural frame.
use super::{GrayImage, Motion, Rgb, RgbImage, Shot, blend, sample, smooth};

fn mirror(x: f64, d: f64) -> f64 {
    d - (x.rem_euclid(2. * d) - d).abs()
}

// Offset overlapping rows of road texture to avoid repeating road debris.
fn asphalt(get: &impl Fn(f64, f64) -> [f64; 3], x: f64, y: f64) -> [f64; 3] {
    let row = (y / 15.).floor();
    let v = y - 15. * row;
    let patch = |index: f64, dy: f64| {
        let shift = (index * 7.283).sin() * 183.;
        let u = 4. + mirror(x + shift, 361.);
        let c = get(u, 426. + dy);
        let mean = (c[0] + c[1] + c[2]) / 3.;
        c.map(|k| k + mean.clamp(104., 150.) - mean)
    };
    let a = patch(row, v + 4.);
    if v >= 4. {
        return a;
    }
    let b = patch(row - 1., v + 19.);
    let t = smooth(v / 4.);
    std::array::from_fn(|i| b[i] * (1. - t) + a[i] * t)
}

pub(super) fn background(anchor: &RgbImage, mask: &GrayImage, scale: u32) -> RgbImage {
    let s = f64::from(scale);
    let get = |x: f64, y: f64| sample(anchor, x * s - 0.5, y * s - 0.5);
    let (w, h) = anchor.dimensions();
    let top: Vec<_> = (0..w)
        .map(|x| {
            let range = x.saturating_sub(scale * 5)..(x + scale * 5 + 1).min(w);
            let first = range
                .map(|a| (0..h).find(|&b| mask[(a, b)][0] > 0).unwrap_or(h))
                .min()
                .unwrap();
            let u = f64::from(x) / s;
            // Align the fill with horizontal mortar rather than tracing the car.
            let fill = smooth((u - 81.) / 46.) * smooth((715. - u) / 52.);
            let limit = 204. - 99. * fill;
            (f64::from(first) / s - 3.).min(limit)
        })
        .collect();
    RgbImage::from_fn(w, h, |i, j| {
        let (x, y) = ((f64::from(i) + 0.5) / s, (f64::from(j) + 0.5) / s);
        let original = anchor[(i, j)].0;
        let fade = if y >= 160. { 18. } else { 6. };
        let mut alpha = smooth((y - top[i as usize] + fade) / fade);
        // Keep the vent and the sill on the far right as the hood passes.
        // Extend the vertical bars into the hidden lower corner.
        if x > 800. && y <= 254. {
            if x >= 852. && y > 234. {
                let source = if x < 865. { x + 20. } else { x };
                return blend(original, get(source, y), smooth((y - 234.) / 10.));
            }
            let keep = smooth((x - 800.) / 42.) * smooth((234. - y) / 13.);
            let vent = smooth((x - 847.) / 5.) * smooth((246. - y) / 11.);
            alpha *= 1. - keep.max(vent);
        }
        if alpha == 0. {
            return Rgb(original);
        }
        let wall = y - 0.022 * x;
        let ground = y - 0.051 * x;
        let c = if wall < 150. {
            // Brick courses under and between the window sills.
            let u = 22. + (x - 22.).rem_euclid(100.);
            let v = wall + u * 0.022;
            let c = get(u, v);
            let bottom = smooth((wall - 145.) / 5.);
            c.map(|k| k + bottom * 6.)
        } else if ground < 272. {
            let u = 4. + mirror(x - 4., 24.);
            let v = y
                - (x - u)
                    * (0.022
                        + 0.009 * smooth((wall - 150.) / 56.)
                        + 0.020 * smooth((ground - 200.) / 70.));
            let color = get(u, v.clamp(151., 269.));
            let grain = get(
                6. + mirror(x * 0.83 + y * 0.16, 22.),
                208. + mirror(1.2 * y + x * 0.29, 44.),
            )[1] - 118.;
            let joint = (x + 19.).rem_euclid(173.);
            let seam = if joint < 1.3 {
                -14.
            } else if joint < 2.6 {
                5.
            } else {
                0.
            };
            color.map(|k| {
                k + seam + grain * 0.45 + 3. * (x * 0.029).sin()
                    - 15. * smooth((ground - 263.) / 9.)
            })
        } else if ground < 342. {
            let u = 1. + mirror(x - 1., 25.);
            let v = ground + 0.051 * u;
            let c = get(u, v.max(282.));
            let seam = if (x + 0.65 * (ground - 272.)).rem_euclid(145.) < 1.6 {
                -14.
            } else {
                0.
            };
            c.map(|k| k + seam + 2.8 * (x * 0.017).cos() - 27. * smooth((282. - v) / 10.))
        } else {
            let road = asphalt(&get, x, y);
            let stripe = smooth((ground - 353.) / 1.4) * smooth((361. - ground) / 1.5);
            let shadow = smooth((350. - ground) / 9.);
            let live = smooth((y - 411. - x * 0.037) / 10.) * smooth((480. - x) / 64.);
            std::array::from_fn(|n| {
                (road[n] * (1. - live) + f64::from(original[n]) * live) * (1. - 0.33 * shadow)
                    + stripe * 53.
            })
        };
        blend(original, c, alpha)
    })
}

pub(super) fn shadow(street: &RgbImage, motion: &Motion, shot: &Shot, scale: f64) -> RgbImage {
    let mut frame = street.clone();
    let [[x0, y0, z0], [x1, y1, z1]] = motion.centers;
    let r0 = shot.focal_px * shot.radius_m * z0;
    let r1 = shot.focal_px * shot.radius_m * z1;
    let dx = x1 - x0;
    let lo = ((x0 - 2.65 * r0) * scale).max(0.) as u32;
    for j in (scale * 299.) as u32..frame.height() {
        let y = (f64::from(j) + 0.5) / scale;
        for i in lo..frame.width() {
            let x = (f64::from(i) + 0.5) / scale;
            let t = (x - x0) / dx;
            let r = r0 + (r1 - r0) * t;
            let v = (y - y0 - (y1 - y0) * t) / r;
            let side = smooth((x - x0 + 2.25 * r0) / (1.52 * r0))
                * smooth((x1 + 3.95 * r1 - x) / (1.96 * r1));
            let mut darkness = 0.94 * side * smooth((v - 0.07) / 0.37) * smooth((1.25 - v) / 0.56);
            for (cx, cy, r) in [(x0, y0, r0), (x1, y1, r1)] {
                let radial = ((x - cx) / r).powi(2) + ((y - cy - r * 0.96) / (r * 0.21)).powi(2);
                darkness = darkness.max(0.94 * smooth((1.6 - radial) / 1.58));
            }
            let pixel = &mut frame[(i, j)];
            *pixel = Rgb(pixel
                .0
                .map(|c| (f64::from(c) * (1. - darkness)).round() as u8));
        }
    }
    frame
}
