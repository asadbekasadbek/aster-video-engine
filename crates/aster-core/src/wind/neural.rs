//! Transfer the model's local motion and low-frequency colour to the
//! detailed surface. Reject patches with incompatible appearance instead
//! of crossfading two silhouettes. Displacements are in Full HD pixels.
use super::{H, N, Projection, V, W, invalid, point, smooth};
use std::io;

const STEP: usize = 24;
const COLS: usize = W / STEP + 1;
const ROWS: usize = H / STEP + 1;

#[derive(Clone, Copy, Default)]
struct Match {
    dx: f32,
    dy: f32,
    delta: V,
}

impl Match {
    fn mix(self, b: Self, t: f32) -> Self {
        Self {
            dx: self.dx + (b.dx - self.dx) * t,
            dy: self.dy + (b.dy - self.dy) * t,
            delta: self.delta * (1. - t) + b.delta * t,
        }
    }
}

fn rgb(bytes: &[u8], i: usize) -> V {
    V(
        bytes[3 * i] as f32,
        bytes[3 * i + 1] as f32,
        bytes[3 * i + 2] as f32,
    )
}
fn estimate(p: &Projection, neural: &[u8], x: i32, y: i32) -> Match {
    if p.matte[point(x, y)] < 48 {
        return Match::default();
    }
    let mut best = Match::default();
    let mut score = f32::MAX;
    for dy in [-4, -2, 0, 2, 4] {
        for dx in [-4, -2, 0, 2, 4] {
            let mut sum = V::default();
            let mut error = 0.;
            let mut count = 0.;
            for v in (-12..=12).step_by(4) {
                for u in (-12..=12).step_by(4) {
                    let j = point(x + u + dx, y + v + dy);
                    if p.matte[j] < 128 {
                        continue;
                    }
                    let nx = (x + u).clamp(0, 1919) as usize / 2;
                    let ny = (y + v).clamp(0, 1079) as usize * 544 / H;
                    let diff = rgb(neural, ny * 960 + nx) - rgb(&p.rgb, j);
                    sum = sum + diff;
                    error += diff.dot(diff);
                    count += 1.;
                }
            }
            if count < 10. {
                continue;
            }
            let mse = error / (3. * count);
            let loss = mse + 8. * (dx * dx + dy * dy) as f32;
            if loss < score {
                score = loss;
                let trust = smooth((52. - mse.sqrt()) / 34.);
                let delta = sum * (1. / count);
                let bound = |a: f32| a.clamp(-20., 20.) * 0.75 * trust;
                best = Match {
                    dx: dx as f32 * trust,
                    dy: dy as f32 * trust,
                    delta: V(bound(delta.0), bound(delta.1), bound(delta.2)),
                };
            }
        }
    }
    best
}

pub struct NeuralMotion {
    history: Vec<Match>,
}

impl Default for NeuralMotion {
    fn default() -> Self {
        Self {
            history: vec![Match::default(); COLS * ROWS],
        }
    }
}

impl NeuralMotion {
    /// Consume consecutive projected frames and uncompressed 960x544 LTX frames.
    /// Return the rendered frame and the number of pixels changed by LTX.
    pub fn apply(&mut self, p: Projection, neural: &[u8]) -> io::Result<(Vec<u8>, usize)> {
        if p.rgb.len() != 3 * N || p.matte.len() != N || neural.len() != 960 * 544 * 3 {
            return Err(invalid("invalid projection or model RGB size"));
        }
        for (i, old) in self.history.iter_mut().enumerate() {
            let m = estimate(
                &p,
                neural,
                ((i % COLS) * STEP) as i32,
                ((i / COLS) * STEP) as i32,
            );
            *old = old.mix(m, 0.32);
        }
        let mut out = p.rgb.clone();
        let mut changed = 0;
        for (i, pixel) in out.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            if p.matte[i] == 0 {
                continue;
            }
            let (x, y) = (i % W, i / W);
            let j = y / STEP * COLS + x / STEP;
            let u = (x % STEP) as f32 / STEP as f32;
            let row = |k: usize| self.history[k].mix(self.history[k + 1], u);
            let m = row(j).mix(row(j + COLS), (y % STEP) as f32 / STEP as f32);
            let gate = p.matte[i] as f32 / 255. * smooth((1045. - y as f32) / 200.);
            let (sx, sy) = (x as f32 + m.dx * gate, y as f32 + m.dy * gate);
            let (a, b) = (sx.floor() as i32, sy.floor() as i32);
            let (fx, fy) = (sx - a as f32, sy - b as f32);
            let line = |r| rgb(&p.rgb, point(a, r)) * (1. - fx) + rgb(&p.rgb, point(a + 1, r)) * fx;
            let result = (line(b) * (1. - fy) + line(b + 1) * fy + m.delta * gate).rgb();
            changed += usize::from(*pixel != result);
            pixel.copy_from_slice(&result);
        }
        Ok((out, changed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn patch_search_tracks_displacement_and_keeps_inactive_pixels_byte_exact() {
        let mut p = Projection {
            rgb: vec![50; N * 3],
            matte: vec![0; N],
        };
        let mut model = vec![50; 960 * 544 * 3];
        for y in 70..130 {
            for x in 70..130 {
                // Several stripes with the same colour on each pair of
                // pixels survive 2:1 decimation. A single step edge between
                // search samples can have multiple equally good matches.
                let c = [50, 95, 100, 165, 90, 75, 180][x / 2 % 7];
                p.matte[y * W + x] = 255;
                p.rgb[3 * (y * W + x)..3 * (y * W + x) + 3].fill(c);
                let k = 3 * ((y * 544 / H) * 960 + (x + 2) / 2);
                model[k..k + 3].fill(c);
            }
        }
        let m = estimate(&p, &model, 96, 96);
        assert_eq!((m.dx, m.dy), (-2., 0.));
        let (out, changed) = NeuralMotion::default().apply(p, &model).unwrap();
        assert!(changed > 0);
        for (i, c) in out.as_chunks::<3>().0.iter().enumerate() {
            if !(70..130).contains(&(i % W)) || !(70..130).contains(&(i / W)) {
                assert_eq!(c, &[50; 3]);
            }
        }
    }

    #[test]
    fn neural_light_rejects_unrelated_patches_and_leaves_background_untouched() {
        let mut p = Projection {
            rgb: vec![80; N * 3],
            matte: vec![0; N],
        };
        let model = vec![92; 960 * 544 * 3];
        assert_eq!(estimate(&p, &model, 100, 100).delta.0, 0.);
        p.matte.fill(255);
        assert_eq!(estimate(&p, &model, 100, 100).delta.0, 9.);
        assert_eq!(estimate(&p, &vec![220; model.len()], 100, 100).delta.0, 0.);
        assert!(NeuralMotion::default().apply(p, &model[..30]).is_err());
    }
}
