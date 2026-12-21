//! Fixed-camera plant motion for 1920x1080 shots. Relative depth provides
//! a surface, not metric 3D or a semantic plant detector.
mod neural;
pub use neural::NeuralMotion;
use safetensors::{Dtype, SafeTensors};
use std::{
    io,
    ops::{Add, Mul, Sub},
};
const W: usize = 1920;
const H: usize = 1080;
const N: usize = W * H;
const FPS: f32 = 24.;
const F: f32 = 3200.;
const ROOT: f32 = 1079.;
#[derive(Clone, Copy, Default)]
struct V(f32, f32, f32);
impl Add for V {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self(self.0 + b.0, self.1 + b.1, self.2 + b.2)
    }
}
impl Sub for V {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        Self(self.0 - b.0, self.1 - b.1, self.2 - b.2)
    }
}
impl Mul<f32> for V {
    type Output = Self;
    fn mul(self, s: f32) -> Self {
        Self(self.0 * s, self.1 * s, self.2 * s)
    }
}
impl V {
    fn dot(self, b: Self) -> f32 {
        self.0 * b.0 + self.1 * b.1 + self.2 * b.2
    }
    fn norm(self) -> Self {
        self * (1. / self.dot(self).sqrt().max(1e-5))
    }
    fn cross(self, b: Self) -> Self {
        V(
            self.1 * b.2 - self.2 * b.1,
            self.2 * b.0 - self.0 * b.2,
            self.0 * b.1 - self.1 * b.0,
        )
    }
    fn rgb(self) -> [u8; 3] {
        [
            (self.0 + 0.5) as u8,
            (self.1 + 0.5) as u8,
            (self.2 + 0.5) as u8,
        ]
    }
}
fn smooth(x: f32) -> f32 {
    let a = x.clamp(0., 1.);
    a * a * (3. - 2. * a)
}
fn point(x: i32, y: i32) -> usize {
    y.clamp(0, H as i32 - 1) as usize * W + x.clamp(0, W as i32 - 1) as usize
}
fn sample<T: Copy + Mul<f32, Output = T> + Add<Output = T>>(a: &[T], x: f32, y: f32) -> T {
    let i = x.floor() as i32;
    let j = y.floor() as i32;
    let u = x - i as f32;
    let v = y - j as f32;
    (a[point(i, j)] * (1. - u) + a[point(i + 1, j)] * u) * (1. - v)
        + (a[point(i, j + 1)] * (1. - u) + a[point(i + 1, j + 1)] * u) * v
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
fn normalized(bytes: &[u8]) -> io::Result<Vec<f32>> {
    let tensors = SafeTensors::deserialize(bytes).map_err(io::Error::other)?;
    let map = tensors.tensor("relative_depth").map_err(io::Error::other)?;
    if map.dtype() != Dtype::F32 || map.shape() != [518, 518] {
        return Err(invalid("expected 518x518 F32 relative_depth"));
    }
    let mut a: Vec<_> = map
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    if a.iter().any(|v| !v.is_finite()) {
        return Err(invalid("nonfinite relative depth"));
    }
    let mut ordered = a.clone();
    ordered.sort_unstable_by(f32::total_cmp);
    let low = ordered[a.len() / 100];
    let range = ordered[a.len() * 99 / 100] - low;
    if !range.is_finite() || range < 1e-5 {
        return Err(invalid("no depth contrast for wind"));
    }
    for v in &mut a {
        *v = ((*v - low) / range).clamp(0., 1.1);
    }
    Ok(a)
}
fn relief(maps: [&[u8]; 3]) -> io::Result<Vec<f32>> {
    let mut d = vec![0.; N];
    let mut weights = vec![0.; N];
    for (offset, bytes) in [0, 420, 840].into_iter().zip(maps) {
        let a = normalized(bytes)?;
        for y in 0..H {
            for x in 0..H {
                let u = ((x as f32 + 0.5) * 518. / 1080. - 0.5).clamp(0., 516.9999);
                let v = ((y as f32 + 0.5) * 518. / 1080. - 0.5).clamp(0., 516.9999);
                let j = v as usize * 518 + u as usize;
                let (s, t) = (u.fract(), v.fract());
                let z = (a[j] * (1. - s) + a[j + 1] * s) * (1. - t)
                    + (a[j + 518] * (1. - s) + a[j + 519] * s) * t;
                let wn = if offset == 0 && x < 540 || offset == 840 && x > 540 {
                    1.
                } else {
                    smooth((x.min(1079 - x) as f32 + 1.) / 360.)
                };
                let i = y * W + x + offset;
                d[i] += wn * z;
                weights[i] += wn;
            }
        }
    }
    for (v, w) in d.iter_mut().zip(weights) {
        *v /= w;
    }
    Ok(d)
}

// Locate groups by foreground mass above the lower foliage. Separate groups
// only at stable valleys, never by assuming a specific count or hue.
#[derive(Debug)]
struct Stem {
    x: f32,
    top: f32,
    left: f32,
}
fn stems(mask: &[f32]) -> io::Result<Vec<Stem>> {
    let mut mass = vec![0.; W];
    for row in mask.as_chunks::<W>().0.iter().take(H * 3 / 5) {
        for (a, b) in mass.iter_mut().zip(row) {
            *a += *b;
        }
    }
    let mut blur = vec![0.; W];
    for (x, b) in blur.iter_mut().enumerate() {
        let span = &mass[x.saturating_sub(17)..(x + 18).min(W)];
        *b = span.iter().sum::<f32>() / span.len() as f32;
    }
    let mut groups: Vec<(usize, usize)> = vec![];
    for (x, &m) in blur.iter().enumerate() {
        if m < H as f32 * 0.145 {
            continue;
        }
        if let Some(last) = groups.last_mut()
            && x < last.1 + 32
        {
            last.1 = x;
        } else {
            groups.push((x, x));
        }
    }
    groups.retain(|(a, b)| b - a >= 36);
    if groups.is_empty() || groups.len() > 20 || mask.iter().filter(|&&v| v < 0.08).count() < N / 25
    {
        return Err(invalid(
            "no separated foreground for wind, try --motion natural",
        ));
    }
    let mut prev = 0;
    Ok(groups
        .into_iter()
        .map(|(a, b)| {
            let top = mask
                .as_chunks::<W>()
                .0
                .iter()
                .position(|r| r[a..=b].iter().sum::<f32>() > 6.)
                .unwrap_or(0)
                .min(H / 2);
            let left = if prev == 0 { 0 } else { (a + prev) / 2 };
            prev = b;
            Stem {
                x: (a + b) as f32 / 2.,
                top: top as f32,
                left: left as f32,
            }
        })
        .collect())
}

// Use sharp RGB boundaries where depth interpolation has mixed two surfaces.
fn matte(tex: &[V], depth: &[f32], i: usize) -> f32 {
    let d = depth[i];
    let prior = smooth((d - 0.23) / 0.32);
    if !(0.065..0.73).contains(&d) {
        return prior;
    }
    let (x, y) = ((i % W) as i32, (i / W) as i32);
    let (mut far, mut near) = (f32::MAX, f32::MAX);
    for v in [-12, -6, 0, 6, 12] {
        for u in [-12, -6, 0, 6, 12] {
            let j = point(x + u, y + v);
            let diff = tex[j] - tex[i];
            let cost = diff.dot(diff) + 100.;
            if depth[j] < 0.13 {
                far = far.min(cost)
            }
            if depth[j] > 0.56 {
                near = near.min(cost)
            }
        }
    }
    if far == f32::MAX || near == f32::MAX {
        return prior;
    }
    smooth(0.3 * prior + 0.7 * far / (near + far))
}

// A 2-3 pixel stem can disappear entirely in a 518px depth prediction.
// Recover sharp local texture close to the surface, then cover the antialiased
// edge too. Do not spread foreground across a flat, out-of-focus background.
fn refine_edges(tex: &[V], alpha: &mut [f32]) {
    let mut detail = alpha.to_vec();
    for (i, a) in detail.iter_mut().enumerate() {
        if *a > 0.99 {
            continue;
        }
        let (x, y) = ((i % W) as i32, (i / W) as i32);
        let mut avg = V::default();
        for v in [-5, 0, 5] {
            for u in [-5, 0, 5] {
                avg = avg + tex[point(x + u, y + v)];
            }
        }
        let d = tex[i] - avg * (1. / 9.);
        let contrast = smooth((d.dot(d).sqrt() - 12.) / 23.);
        if contrast > 0.
            && (-21..=21).step_by(3).any(|v| {
                (-21..=21)
                    .step_by(3)
                    .any(|u| alpha[point(x + u, y + v)] > 0.66)
            })
        {
            *a = a.max(contrast);
        }
    }
    for (i, a) in alpha.iter_mut().enumerate() {
        let (x, y) = ((i % W) as i32, (i / W) as i32);
        *a = detail[i];
        if *a < 0.99 {
            for v in -2..=2 {
                for u in -2..=2 {
                    let w = if u * u + v * v <= 2 { 1. } else { 0.45 };
                    *a = a.max(w * detail[point(x + u, y + v)]);
                }
            }
        }
    }
}

pub struct WindScene {
    stems: Vec<Stem>,
    motion: Vec<Vec<Plant>>,
    tex: Vec<V>,
    alpha: Vec<f32>,
    bg: Vec<V>,
    depth: Vec<f32>,
}

impl WindScene {
    pub fn new(b: &[u8], maps: [&[u8]; 3], from_right: bool) -> io::Result<Self> {
        if b.len() != N * 3 {
            return Err(invalid("wind needs a Full HD RGB24 frame"));
        }
        let tex: Vec<V> = b
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| V(c[0] as f32, c[1] as f32, c[2] as f32))
            .collect();

        let depth = relief(maps)?;
        let mut alpha: Vec<_> = (0..N).map(|i| matte(&tex, &depth, i)).collect();
        // Separate stems before expanding thin edges or two neighbouring
        // flowers can acquire the same bending axis.
        let stems = stems(&alpha)?;
        refine_edges(&tex, &mut alpha);
        let holes = alpha.clone();
        let mut visited = vec![false; N];
        for i in 0..N {
            if visited[i] || alpha[i] < 0.05 {
                continue;
            }
            let mut pixels = vec![i];
            visited[i] = true;
            let mut k = 0;
            while k < pixels.len() {
                let (x, y) = ((pixels[k] % W) as i32, (pixels[k] / W) as i32);
                for v in -1..=1 {
                    for u in -1..=1 {
                        let j = point(x + u, y + v);
                        if !visited[j] && alpha[j] >= 0.05 {
                            visited[j] = true;
                            pixels.push(j)
                        }
                    }
                }
                k += 1;
            }
            if pixels.len() < 115 {
                for j in pixels {
                    alpha[j] = 0.;
                }
            }
        }
        // Extend distant garden colors behind the 3D surfaces. Only disoccluded
        // pixels ever use the extension. Known background samples stay fixed.
        let mut bg = tex.clone();
        let mut filled = vec![false; N];
        let mut queue = std::collections::VecDeque::new();
        for i in 0..N {
            let x = (i % W) as i32;

            let y = (i / W) as i32;
            if alpha[i] < 0.025
                && depth[i] < 0.2
                && (-6..=6).all(|u| (-6..=6).all(|v| holes[point(x + u, y + v)] < 0.08))
            {
                filled[i] = true;
                queue.push_back(i)
            }
        }
        if queue.is_empty() {
            return Err(invalid("no stable background for wind"));
        }
        let motion = states(&stems, from_right);
        let known = filled.clone();
        while let Some(i) = queue.pop_front() {
            let x = (i % W) as i32;
            let y = (i / W) as i32;
            for j in [
                point(x - 1, y),
                point(x + 1, y),
                point(x, y - 1),
                point(x, y + 1),
            ] {
                if !filled[j] {
                    filled[j] = true;
                    bg[j] = bg[i];
                    queue.push_back(j)
                }
            }
        }
        let mut tmp = bg.clone();
        for radius in [14, 11, 9, 7, 5, 4, 3, 2, 1] {
            for i in 0..N {
                if !known[i] {
                    let x = (i % W) as i32;
                    let y = (i / W) as i32;
                    let mut s = V::default();
                    for v in [-radius, 0, radius] {
                        for u in [-radius, 0, radius] {
                            s = s + bg[point(x + u, y + v)];
                        }
                    }
                    tmp[i] = s * (1. / 9.);
                }
            }
            std::mem::swap(&mut tmp, &mut bg);
        }
        for (i, a) in alpha.iter_mut().enumerate() {
            // Fade the recovered fringe where it resembles the estimated
            // background, otherwise it brings a halo along with the buds.
            if depth[i] < 0.65 && *a > 0. {
                let delta = tex[i] - bg[i];
                let contrast = smooth((delta.dot(delta).sqrt() - 10.) / 37.);
                let core = smooth((depth[i] - 0.37) / 0.28);
                *a *= core.max(contrast);
            }
            let anchor = smooth((i as f32 / W as f32 - 815.) / 135.);
            *a += anchor * (1. - *a);
        }

        Ok(Self {
            tex,
            alpha,
            bg,
            depth,
            stems,
            motion,
        })
    }
    pub fn centers(&self) -> Vec<f32> {
        self.stems.iter().map(|s| s.x).collect()
    }
    pub fn render(&self, frame: usize) -> io::Result<Projection> {
        let plants = self
            .motion
            .get(frame)
            .ok_or_else(|| invalid("wind frame out of range"))?;
        Ok(draw(self, plants, frame))
    }
}
#[derive(Default, Clone, Copy)]
struct Mode {
    q: f32,
    dq: f32,
}
impl Mode {
    fn update(&mut self, force: f32, hz: f32, damping: f32, dt: f32) {
        let omega = hz * std::f32::consts::TAU;
        self.dq += (omega * omega * (force - self.q) - 2. * damping * omega * self.dq) * dt;
        self.q += self.dq * dt;
    }
}
#[derive(Default, Clone, Copy)]
struct Plant {
    lean: Mode,
    surge: Mode,
    twist: Mode,
    secondary: Mode,
}
fn wind(stem: &Stem, from_right: bool, t: f32, p: &mut Plant, dt: f32) {
    let f = 6. * stem.x / W as f32;
    let phase = t - (if from_right { 6. - f } else { f }) * 0.082;
    let gust = |time: f32, sigma: f32| (-0.5 * ((phase - time) / sigma).powi(2)).exp();
    let speed = 0.30
        + 0.62 * gust(0.72, 0.365)
        + 0.27 * gust(1.61, 0.19)
        + 0.41 * gust(2.62, 0.32)
        + 0.68 * gust(4.27, 0.48)
        + 0.17 * gust(5.08, 0.13)
        + 0.10 * (3.8 * phase + 1.3 * f).sin()
        + 0.07 * (7.5 * phase + 2.83 * f).sin()
        + 0.037 * (13.2 * t + 1.2 * f).sin();
    let load = speed * speed;
    let hz = 1.02 + 0.17 * (f * 3.4).sin();
    let strength =
        (1. - stem.top / ROOT) * (49. + 8. * (f * 4.2).cos()) * (if from_right { -1. } else { 1. });
    p.lean.update(load * strength, hz, 0.43, dt);
    p.surge.update(
        18. * load * (1.65 * t + f * 1.24).cos() + 4. * (phase * 7.2 + f).sin(),
        hz * 1.03,
        0.49,
        dt,
    );
    p.twist.update(
        0.069 * speed * (5.2 * phase + f * 1.37).sin() + 0.018 * (8.1 * t - f).cos(),
        hz * 1.7,
        0.48,
        dt,
    );
    p.secondary.update(
        3.9 * speed * (9.1 * phase + f * 2.1).cos() + 0.65 * (18.6 * t + f).sin(),
        2.46 + 0.15 * f,
        0.36,
        dt,
    );
}
fn states(stems: &[Stem], from_right: bool) -> Vec<Vec<Plant>> {
    let mut p = vec![Plant::default(); stems.len()];
    let mut v = Vec::new();
    for step in -720..1440 {
        for (k, s) in p.iter_mut().enumerate() {
            wind(&stems[k], from_right, step as f32 / 240., s, 1. / 240.)
        }
        if step >= 0 && step % 10 == 0 {
            v.push(p.clone())
        }
    }
    v
}

#[derive(Copy, Clone, Default)]
struct Ring {
    center: V,
    up: V,
    across: V,
    outward: V,
    s: f32,
}
fn axis(stem: &Stem, plant: Plant) -> Vec<Ring> {
    let len = ROOT - stem.top;
    let mut rings = vec![Ring::default(); H];
    let mut center = V(stem.x - 960., 540. - ROOT, F);
    for y in (0..H).rev() {
        let s = (ROOT - y as f32) / len;
        let derivative = 1.5 * s * (2. - s) / len;
        let vibration = (5.6 * s).sin() * s * s;
        let up = V(
            plant.lean.q * derivative + vibration * plant.secondary.q * 0.0105,
            1.,
            plant.surge.q * derivative,
        )
        .norm();
        let front = V(1., 0., 0.).cross(up).norm();
        let base = up.cross(front);
        let (sa, ca) = (s * plant.twist.q).sin_cos();
        let across = base * ca + front * sa;
        let outward = across.cross(up);
        rings[y] = Ring {
            center,
            up,
            across,
            outward,
            s,
        };
        center = center + up;
    }
    rings
}
#[derive(Copy, Clone, Default)]
struct Vertex {
    pos: V,
    uv: V,
}
fn vertex(scene: &WindScene, k: usize, x: f32, y: f32, ring: Ring, t: f32) -> Vertex {
    let Ring {
        center,
        across,
        up,
        outward,
        s,
    } = ring;
    let mut avg = 0.;
    let mut wt = 0.;
    for v in [-9., -4., 0., 4., 9.] {
        for u in [-9., -4., 0., 4., 9.] {
            let j = point((x + u) as i32, (y + v) as i32);
            let a = scene.alpha[j] * smooth((scene.depth[j] - 0.54) / 0.25);
            avg += a * scene.depth[j];
            wt += a;
        }
    }
    let z = ((1. - (avg + 2.) / (wt + 2.)) * 125.).clamp(-19., 24.);
    // Back-project depth in perspective and attach to the cross section.
    let u = x - scene.stems[k].x + z * (x - 960.) / F;
    let h = z * (540. - y) / F;
    let phase = 5.6 * t + 0.046 * x + 0.012 * y + k as f32 * 1.1;
    let f1 = (phase + 0.9 * (y * 0.083 + t * 2.7).sin()).sin();
    let f2 = (phase * 1.77 + 0.72 * (x * 0.067 - t * 3.1).sin()).sin();
    let a = s * s * (0.66 + 0.30 * (3.3 * t + k as f32).sin());
    let pulse = 0.64 * f1 + 0.32 * f2;
    let xyz =
        center + across * (u + a * pulse) + up * (h + a * 0.61 * f2) + outward * (z + a * 2.1 * f1);
    let gain = 1. + 0.2 * across.2 + 0.1 * up.0 + 0.021 * a * pulse;
    Vertex {
        pos: V(960. + F * xyz.0 / xyz.2, 540. - F * xyz.1 / xyz.2, xyz.2),
        uv: V(x, y, gain),
    }
}
struct Frame<'a> {
    scene: &'a WindScene,
    color: Vec<V>,
    z: Vec<f32>,
    matte: Vec<u8>,
}
impl Frame<'_> {
    fn triangle(&mut self, a: Vertex, b: Vertex, c: Vertex) {
        let l = b.pos - a.pos;
        let m = c.pos - a.pos;
        let det = l.0 * m.1 - m.0 * l.1;
        if det < 0.001 {
            return;
        }
        let x0 = a.pos.0.min(b.pos.0).min(c.pos.0).ceil().max(0.) as usize;
        let x1 = a
            .pos
            .0
            .max(b.pos.0)
            .max(c.pos.0)
            .floor()
            .min((W - 1) as f32) as usize;
        let y0 = a.pos.1.min(b.pos.1).min(c.pos.1).ceil().max(0.) as usize;
        let y1 = a
            .pos
            .1
            .max(b.pos.1)
            .max(c.pos.1)
            .floor()
            .min((H - 1) as f32) as usize;
        for y in y0..=y1 {
            for x in x0..=x1 {
                let i = y * W + x;
                let (dx, dy) = (x as f32 - a.pos.0, y as f32 - a.pos.1);
                let (u, v) = ((dx * m.1 - dy * m.0) / det, (dy * l.0 - dx * l.1) / det);
                if u < -0.0002 || v < -0.0002 || u + v > 1.0002 {
                    continue;
                }
                let d = a.pos.2 + u * l.2 + v * m.2;
                if d >= self.z[i] {
                    continue;
                }
                let V(s, t, gain) = a.uv + (b.uv - a.uv) * u + (c.uv - a.uv) * v;
                let opacity = sample(&self.scene.alpha, s, t);
                if opacity < 0.001 {
                    continue;
                }
                let light = sample(&self.scene.tex, s, t) * gain;
                self.color[i] = self.scene.bg[i] * (1. - opacity) + light * opacity;
                self.z[i] = d;
                self.matte[i] = (opacity * 255.) as u8;
            }
        }
    }
}
pub struct Projection {
    pub rgb: Vec<u8>,
    pub matte: Vec<u8>,
}
fn draw(scene: &WindScene, plants: &[Plant], frame: usize) -> Projection {
    let mut film = Frame {
        scene,
        color: scene.bg.clone(),
        matte: vec![0; N],
        z: vec![f32::MAX; N],
    };
    let axes: Vec<_> = plants
        .iter()
        .enumerate()
        .map(|(k, &p)| axis(&scene.stems[k], p))
        .collect();
    let mut prev = Vec::<Vertex>::new();
    for y in (0..=H).step_by(5) {
        let mut row = Vec::new();
        for x in (0..=W).step_by(5) {
            let k = (1..plants.len())
                .filter(|&k| scene.stems[k].left <= x as f32)
                .count();
            let at = |k: usize| {
                vertex(
                    scene,
                    k,
                    x as f32,
                    y as f32,
                    axes[k][y.min(H - 1)],
                    frame as f32 / FPS,
                )
            };
            let mut v = at(k);
            let margin = 36. + 12. * smooth((y as f32 - 250.) / 400.);
            for other in [k.saturating_sub(1), (k + 1).min(plants.len() - 1)] {
                if other == k {
                    continue;
                }
                let dist = (x as f32 - scene.stems[k.max(other)].left).abs();
                if dist < margin {
                    let b = at(other);
                    let w = smooth(0.5 * (1. - dist / margin));
                    v.pos = v.pos * (1. - w) + b.pos * w;
                    v.uv = v.uv * (1. - w) + b.uv * w;
                }
            }
            let lock = smooth((y as f32 - 845.) / 200.);
            v.pos.0 += (x as f32 - v.pos.0) * lock;
            v.pos.1 += (y as f32 - v.pos.1) * lock;
            v.uv.2 += (1. - v.uv.2) * lock;
            let j = row.len();
            if y > 0 && j > 0 {
                film.triangle(prev[j - 1], prev[j], v);
                film.triangle(prev[j - 1], v, row[j - 1]);
            }
            row.push(v);
        }
        prev = row;
    }
    Projection {
        rgb: film.color.into_iter().flat_map(V::rgb).collect(),
        matte: film.matte,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovers_separate_foreground_groups_and_rejects_flat_scenes() {
        let mut mask = vec![0.; N];
        assert!(stems(&mask).is_err());
        for row in mask.as_chunks_mut::<W>().0.iter_mut().skip(75).take(700) {
            for x in [113, 530, 1490] {
                row[x..x + 100].fill(1.);
            }
        }
        let found = stems(&mask).unwrap();
        assert_eq!(found.len(), 3);
        assert_eq!(found[1].top, 75.);
        assert!((found[1].x - 580.).abs() < 5.);
        mask.fill(1.);
        assert!(stems(&mask).is_err());
        assert!(normalized(b"invalid").is_err());
    }

    #[test]
    fn recovers_a_fine_stem_beside_depth_support_but_not_a_distant_edge() {
        let mut alpha = vec![0.; N];
        let mut tex = vec![V(20., 40., 20.); N];
        for y in 200..240 {
            alpha[y * W + 100..y * W + 106].fill(1.);
            for x in [117, 400] {
                tex[y * W + x] = V(220., 240., 110.);
            }
        }
        refine_edges(&tex, &mut alpha);
        assert_eq!(alpha[215 * W + 117], 1.);
        assert_eq!(alpha[215 * W + 400], 0.);
        assert_eq!(alpha[215 * W + 125], 0.);
    }

    #[test]
    fn gusts_reverse_direction_and_roots_do_not_slide() {
        let stem = Stem {
            x: 960.,
            top: 75.,
            left: 0.,
        };
        let stems = std::slice::from_ref(&stem);
        let left = states(stems, true);
        let right = states(stems, false);
        assert_eq!(left.len(), 144);
        assert!(left.iter().any(|p| p[0].lean.q < -20.));
        for (a, b) in left.iter().zip(right) {
            assert!((a[0].lean.q + b[0].lean.q).abs() < 0.001);
            let root = axis(&stem, a[0])[H - 1].center;
            assert_eq!((root.0, root.1, root.2), (0., 540. - ROOT, F));
        }
    }
}
