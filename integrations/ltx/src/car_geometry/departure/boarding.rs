//! Optional masks calibrated for the 96-frame parked 13B take only.
use super::{Path, Result, RgbImage, blend, sample, smooth};
use image::imageops;

pub(super) struct Layers {
    open: RgbImage,
    occupied: RgbImage,
    scale: u32,
}

impl Layers {
    pub(super) fn new(path: &Path, open: RgbImage, scale: u32) -> Result<Self> {
        if path.metadata()?.len() > 4 * 1024 * 1024 || image::image_dimensions(path)? != (764, 335)
        {
            return Err("expected the 764x335 closed-door conditioning image".into());
        }
        let occupied = imageops::resize(
            &image::open(path)?.into_rgb8(),
            1022 * scale,
            448 * scale,
            imageops::FilterType::Lanczos3,
        );
        Ok(Self {
            open,
            occupied,
            scale,
        })
    }

    pub(super) fn apply(&self, frame: &mut RgbImage, index: usize) {
        let t = index as f64;
        let s = self.scale;
        // Short, local inverse filters. Only a spatial line in the current
        // frame is sampled, avoiding temporal trails from neighbouring poses.
        match index {
            8..=18 => restore_edges(frame, s, [147, 144, 240, 235], [1.8, 1.6], ramp(t, 8., 18.)),
            38..=51 => restore_edges(frame, s, [182, 28, 317, 183], [1.2, 3.2], ramp(t, 38., 51.)),
            52..=69 => restore_edges(
                frame,
                s,
                [174, 304, 279, 431],
                [0.3, 3.4],
                ramp(t, 52., 69.),
            ),
            _ => {}
        }
        if (39..=51).contains(&index) {
            // The head is behind the door frame. Preserve that foreground
            // metal strip only. The glass and the body remain live.
            for j in 97 * s..130 * s {
                for i in 231 * s..303 * s {
                    let (x, y) = (f64::from(i) / f64::from(s), f64::from(j) / f64::from(s));
                    let top = 106. + 0.035 * (x - 256.) + 0.011 * (254. - x).max(0.).powi(2);
                    let a = ramp(t, 39., 51.)
                        * smooth((x - 231.) / 12.)
                        * smooth((303. - x) / 9.)
                        * smooth((y - top + 0.9) / 2.)
                        * smooth((top + 11. - y) / 2.);
                    frame[(i, j)] = blend(frame[(i, j)].0, self.open[(i, j)].0.map(f64::from), a);
                }
            }
        }
        if index < 86 {
            return;
        }
        // During closure a moving sky reflection can wipe out the occupant.
        // Recover the cabin from the same I2V key. Keep the moving glass
        // boundary, chrome and actual changes of reflected light.
        let ready = smooth((t - 85.) / 3.);
        let closed = smooth((t - 88.) / 6.);
        for j in 110 * s..197 * s {
            for i in 177 * s..347 * s {
                let x = f64::from(i) / f64::from(s);
                let y = f64::from(j) / f64::from(s);
                let pane = smooth((x - (183. + (181. - y) * 0.96)) / 7.)
                    * smooth((339. - 0.20 * (y - 110.) - x) / 8.)
                    * smooth((y - 111.) / 8.)
                    * smooth((183. + 0.069 * (x - 180.) - y) / 6.);
                let weight = ready * pane;
                let original = frame[(i, j)].0;
                let plate = self.occupied[(i + 63 * s, j)].0;
                frame[(i, j)] = blend(
                    original,
                    plate.map(f64::from),
                    weight * (0.66 + 0.27 * closed),
                );
            }
        }
    }
}

fn ramp(t: f64, a: f64, b: f64) -> f64 {
    smooth((t - a) / 3.) * smooth((b - t) / 3.)
}

fn restore_edges(
    frame: &mut RgbImage,
    s: u32,
    [x0, y0, x1, y1]: [u32; 4],
    axis: [f64; 2],
    amount: f64,
) {
    if amount <= 0. {
        return;
    }
    let patch = imageops::crop_imm(frame, x0 * s, y0 * s, (x1 - x0) * s, (y1 - y0) * s).to_image();
    let (w, h) = patch.dimensions();
    let [dx, dy] = axis.map(|v| v * f64::from(s));
    let mut estimate = patch.clone();
    let mut next = patch.clone();
    // Damped residual iterations for a three-tap line spread model. Clamp
    // corrections by local contrast and absolute RGB8 magnitude.
    for _ in 0..4 {
        for (i, j, p) in next.enumerate_pixels_mut() {
            let (x, y) = (f64::from(i), f64::from(j));
            let a = sample(&estimate, x - dx, y - dy);
            let b = sample(&estimate, x + dx, y + dy);
            for c in 0..3 {
                let source = f64::from(patch[(i, j)][c]);
                let old = f64::from(estimate[(i, j)][c]);
                let error = source - (0.25 * a[c] + 0.5 * old + 0.25 * b[c]);
                let limit = (0.16 * (b[c] - a[c]).abs()).min(14.);
                p[c] = (source + (old + 0.85 * error - source).clamp(-limit, limit)).round() as u8;
            }
        }
        std::mem::swap(&mut next, &mut estimate);
    }
    for (i, j, p) in estimate.enumerate_pixels() {
        let edge = i.min(w - 1 - i).min(j).min(h - 1 - j);
        let a = amount * smooth(f64::from(edge) / f64::from(s * 13));
        frame[(i + x0 * s, j + y0 * s)] = blend(patch[(i, j)].0, p.0.map(f64::from), a);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_edge_correction_is_bounded_and_leaves_constant_areas_alone() {
        let mut frame = RgbImage::from_fn(96, 96, |_, y| {
            image::Rgb([if y < 48 { 40 } else { 180 }; 3])
        });
        let original = frame.clone();
        restore_edges(&mut frame, 1, [6, 6, 90, 90], [0., 3.], 1.);
        assert_ne!(original[(47, 47)], frame[(47, 47)]);
        for (x, y, p) in frame.enumerate_pixels() {
            let diff = original[(x, y)][0].abs_diff(p[0]);
            assert!(diff <= 14);
            if !(6..90).contains(&x) || !(30..66).contains(&y) {
                assert_eq!(diff, 0);
            }
        }
    }
}
