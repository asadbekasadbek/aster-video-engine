//! Render explicit shot geometry into a depth reference for video conditioning.
use crate::weights::Result;
use aster_core::{mp4, video::VideoSpec};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{self, Read},
    path::Path,
};

type Point = [f64; 3];
type Triangle = [Point; 3];
mod contacts;
const UNIT: [Point; 3] = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
const FPS: u32 = 24;

fn add(a: Point, b: Point) -> Point {
    std::array::from_fn(|i| a[i] + b[i])
}

fn sub(a: Point, b: Point) -> Point {
    std::array::from_fn(|i| a[i] - b[i])
}

fn mul(a: Point, t: f64) -> Point {
    a.map(|x| x * t)
}

fn dot(a: Point, b: Point) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalized(v: Point) -> Result<Point> {
    let length = dot(v, v).sqrt();
    if length <= 1e-8 {
        return Err("direction is degenerate".into());
    }
    Ok(mul(v, length.recip()))
}

fn finite_position(p: Point) -> bool {
    p.into_iter().all(|v| (-100.0..=100.0).contains(&v))
}

#[derive(Clone, Copy)]
struct Transform {
    translation: Point,
    basis: [Point; 3],
}

impl Transform {
    fn from_pose(translation: Point, rotation: Point) -> Self {
        let [(sx, cx), (sy, cy), (sz, cz)] = rotation.map(|v| v.to_radians().sin_cos());
        let basis = UNIT.map(|[x, y, z]| {
            let (y, z) = (cx * y - sx * z, sx * y + cx * z);
            let (x, z) = (cy * x + sy * z, -sy * x + cy * z);
            [cz * x - sz * y, sz * x + cz * y, z]
        });
        Self { translation, basis }
    }

    fn vector(self, [x, y, z]: Point) -> Point {
        let [a, b, c] = self.basis;
        add(add(mul(a, x), mul(b, y)), mul(c, z))
    }

    fn point(self, v: Point) -> Point {
        add(self.translation, self.vector(v))
    }

    fn child(self, local: Self) -> Self {
        Self {
            translation: self.point(local.translation),
            basis: local.basis.map(|v| self.vector(v)),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Camera {
    eye: Point,
    target: Point,
    fov_y: f64,
    depth_near: f64,
    depth_far: f64,
}

struct View {
    eye: Point,
    basis: [Point; 3],
    center: [f64; 2],
    focal: f64,
    near: f64,
    far: f64,
}

impl Camera {
    fn view(&self, width: usize, height: usize) -> Result<View> {
        if !finite_position(self.eye)
            || !finite_position(self.target)
            || !(10.0..=100.0).contains(&self.fov_y)
            || !(0.1..=20.0).contains(&self.depth_near)
            || !(self.depth_near + 0.5..=250.0).contains(&self.depth_far)
        {
            return Err("camera outside supported range".into());
        }
        let forward = normalized(sub(self.target, self.eye))?;
        let right = normalized(cross([0., 1., 0.], forward))?;
        Ok(View {
            eye: self.eye,
            basis: [right, cross(forward, right), forward],
            center: [width as f64 * 0.5, height as f64 * 0.5],
            focal: height as f64 * 0.5 / (self.fov_y.to_radians() * 0.5).tan(),
            near: self.depth_near,
            far: self.depth_far,
        })
    }
}

impl View {
    fn project(&self, p: Point) -> Result<Point> {
        let local = sub(p, self.eye);
        let [x, y, distance] = self.basis.map(|axis| dot(local, axis));
        if distance < 0.1 {
            return Err("shot mesh crosses the camera near plane".into());
        }
        let inv = distance.recip();
        Ok([
            self.center[0] + self.focal * x * inv,
            self.center[1] - self.focal * y * inv,
            inv,
        ])
    }

    fn gray(&self, inv: f64) -> u8 {
        let near_inv = self.near.recip();
        let far_inv = self.far.recip();
        (((inv - far_inv) / (near_inv - far_inv)).clamp(0., 1.) * 255.).round() as u8
    }
}

#[derive(Deserialize)]
#[serde(tag = "shape", rename_all = "snake_case", deny_unknown_fields)]
enum Shape {
    Box {
        center: Point,
        half: Point,
    },
    Cylinder {
        center: Point,
        radius: f64,
        half_length: f64,
    },
}

impl Shape {
    fn triangles(&self) -> Result<Vec<Triangle>> {
        let size = |v: f64| (0.005..=24.0).contains(&v);
        match *self {
            Self::Box { center, half } if finite_position(center) && half.into_iter().all(size) => {
                let vertices: [Point; 8] = std::array::from_fn(|index| {
                    std::array::from_fn(|axis| {
                        let sign = if index & (1 << axis) == 0 { -1.0 } else { 1.0 };
                        center[axis] + sign * half[axis]
                    })
                });
                let faces = [
                    [0, 1, 3, 2],
                    [4, 5, 7, 6],
                    [0, 1, 5, 4],
                    [2, 3, 7, 6],
                    [0, 2, 6, 4],
                    [1, 3, 7, 5],
                ];
                Ok(faces
                    .into_iter()
                    .flat_map(|face| {
                        let [a, b, c, d] = face.map(|i| vertices[i]);
                        [[a, b, c], [a, c, d]]
                    })
                    .collect())
            }
            Self::Cylinder {
                center,
                radius,
                half_length,
            } if finite_position(center) && size(radius) && size(half_length) => {
                const SIDES: usize = 24;
                let ring = |index: usize, z: f64| {
                    let angle = std::f64::consts::TAU * index as f64 / SIDES as f64;
                    let (sin, cos) = angle.sin_cos();
                    add(center, [radius * cos, radius * sin, z])
                };
                let bottom = add(center, [0., 0., -half_length]);
                let top = add(center, [0., 0., half_length]);
                Ok((0..SIDES)
                    .flat_map(|i| {
                        let j = (i + 1) % SIDES;
                        let (a, b) = (ring(i, -half_length), ring(j, -half_length));
                        let (c, d) = (ring(j, half_length), ring(i, half_length));
                        [[bottom, a, b], [top, c, d], [a, b, c], [a, c, d]]
                    })
                    .collect())
            }
            _ => Err("invalid mesh dimensions".into()),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Key {
    frame: usize,
    #[serde(default)]
    offset: Point,
    #[serde(default)]
    rotation: Point,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LeanSample {
    frame: usize,
    source_frame: usize,
    hip: [u32; 2],
    upper_back: [u32; 2],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TorsoReference {
    node: String,
    source_url: String,
    source_sha256: String,
    sample_size: [u32; 2],
    pitch_scale: f64,
    samples: Vec<LeanSample>,
}

impl TorsoReference {
    fn apply(&self, nodes: &mut [Node]) -> Result<()> {
        let node = nodes
            .iter_mut()
            .find(|node| node.id == self.node)
            .ok_or("unknown torso node for source motion")?;
        if !self.source_url.starts_with("https://")
            || self.source_url.len() > 512
            || self.source_sha256.len() != 64
            || !self
                .source_sha256
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit())
            || self
                .sample_size
                .into_iter()
                .any(|size| !(1..=4096).contains(&size))
            || !(-2.0..=2.0).contains(&self.pitch_scale)
            || self.pitch_scale == 0.
            || !(2..=32).contains(&self.samples.len())
            || self.samples.windows(2).any(|pair| {
                pair[0].frame >= pair[1].frame || pair[0].source_frame >= pair[1].source_frame
            })
        {
            return Err("invalid source motion metadata or sample order".into());
        }
        let inside = |position: [u32; 2]| {
            position
                .into_iter()
                .zip(self.sample_size)
                .all(|(coordinate, extent)| coordinate < extent)
        };
        for sample in &self.samples {
            if !inside(sample.hip)
                || !inside(sample.upper_back)
                || sample.upper_back[1] >= sample.hip[1]
            {
                return Err("invalid visible source landmarks".into());
            }
            let dx = f64::from(sample.upper_back[0]) - f64::from(sample.hip[0]);
            let dy = f64::from(sample.hip[1] - sample.upper_back[1]);
            let key = node
                .keys
                .iter_mut()
                .find(|key| key.frame == sample.frame)
                .ok_or("source motion must map to an explicit pose key")?;
            key.rotation[0] = dx.atan2(dy).to_degrees() * self.pitch_scale;
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Node {
    id: String,
    parent: Option<String>,
    origin: Point,
    #[serde(default)]
    keys: Vec<Key>,
    rolling_radius: Option<f64>,
    #[serde(default)]
    mesh: Vec<Shape>,
}

impl Node {
    fn pose(&self, frame: usize) -> (Point, Point) {
        let next = self.keys.partition_point(|key| key.frame <= frame);
        if next == 0 {
            return (self.origin, [0.; 3]);
        }
        let a = &self.keys[next - 1];
        if let Some(b) = self.keys.get(next) {
            let t = (frame - a.frame) as f64 / (b.frame - a.frame) as f64;
            let t = t * t * (3.0 - 2.0 * t);
            let offset = add(a.offset, mul(sub(b.offset, a.offset), t));
            let rotation = add(a.rotation, mul(sub(b.rotation, a.rotation), t));
            (add(self.origin, offset), rotation)
        } else {
            (add(self.origin, a.offset), a.rotation)
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    size: [usize; 2],
    frames: usize,
    camera: Camera,
    nodes: Vec<Node>,
    #[serde(default)]
    contacts: Vec<contacts::Spec>,
    torso_reference: Option<TorsoReference>,
}

struct Rig {
    plan: Plan,
    view: View,
    parents: Vec<Option<usize>>,
    geometry: Vec<Vec<Triangle>>,
    contacts: Vec<contacts::Contact>,
}

#[derive(Serialize)]
struct ContactReport<'a> {
    end: &'a str,
    active_frames: usize,
    unconstrained_max_m: f64,
    solved_max_m: f64,
}

impl Rig {
    fn new(mut plan: Plan) -> Result<Self> {
        let [w, h] = plan.size;
        if [w, h]
            .into_iter()
            .any(|v| !(64..=1536).contains(&v) || !v.is_multiple_of(32))
            || w * h > 1_000_000
            || !(9..=129).contains(&plan.frames)
            || !(plan.frames - 1).is_multiple_of(8)
            || !(1..=64).contains(&plan.nodes.len())
            || plan.contacts.len() > 16
            || !(1..=96).contains(&plan.nodes.iter().map(|n| n.mesh.len()).sum::<usize>())
        {
            return Err("shot dimensions, frame count or scene size are out of bounds".into());
        }
        if let Some(reference) = &plan.torso_reference {
            reference.apply(&mut plan.nodes)?;
        }
        let view = plan.camera.view(w, h)?;
        let mut ids = HashMap::new();
        let mut parents = Vec::with_capacity(plan.nodes.len());
        let mut geometry = Vec::with_capacity(plan.nodes.len());
        for (i, node) in plan.nodes.iter().enumerate() {
            let parent = node
                .parent
                .as_ref()
                .map(|id| {
                    ids.get(id.as_str())
                        .copied()
                        .ok_or("parents must precede their children")
                })
                .transpose()?;
            if node.id.is_empty()
                || node.id.len() > 64
                || ids.insert(node.id.as_str(), i).is_some()
                || !finite_position(node.origin)
                || node.keys.len() > plan.frames
                || node.keys.first().is_some_and(|key| key.frame != 0)
                || node
                    .keys
                    .windows(2)
                    .any(|keys| keys[0].frame >= keys[1].frame)
                || node.keys.iter().any(|key| {
                    key.frame >= plan.frames
                        || !finite_position(key.offset)
                        || key
                            .rotation
                            .into_iter()
                            .any(|deg| !(-720.0..=720.0).contains(&deg))
                })
                || node.rolling_radius.is_some_and(|r| {
                    parent.is_none() || !(0.025..=3.0).contains(&r) || !node.keys.is_empty()
                })
            {
                return Err(format!("invalid node or motion track {:?}", node.id).into());
            }
            parents.push(parent);
            let triangles = node
                .mesh
                .iter()
                .map(Shape::triangles)
                .collect::<Result<Vec<_>>>()?;
            geometry.push(triangles.into_iter().flatten().collect());
        }
        let resolved = plan
            .contacts
            .iter()
            .map(|spec| spec.resolve(&ids, &parents, plan.frames))
            .collect::<Result<Vec<_>>>()?;
        contacts::validate_interactions(&resolved, &parents)?;
        Ok(Self {
            plan,
            view,
            parents,
            geometry,
            contacts: resolved,
        })
    }

    fn authored_transforms(&self, frame: usize) -> Vec<Transform> {
        let mut poses: Vec<Transform> = Vec::with_capacity(self.parents.len());
        for (node, parent) in self.plan.nodes.iter().zip(&self.parents) {
            let (position, mut rotation) = node.pose(frame);
            if let (Some(parent), Some(radius)) = (*parent, node.rolling_radius) {
                let driver = &self.plan.nodes[parent];
                let travel = driver.pose(frame).0[0] - driver.pose(0).0[0];
                rotation[2] = (-travel / radius).to_degrees();
            }
            let local = Transform::from_pose(position, rotation);
            poses.push(parent.map_or(local, |p| poses[p].child(local)));
        }
        poses
    }

    fn transforms(&self, frame: usize) -> Result<Vec<Transform>> {
        let mut poses = self.authored_transforms(frame);
        for contact in &self.contacts {
            contact.apply(frame, &mut poses)?;
        }
        Ok(poses)
    }

    fn contact_report(&self) -> Result<Vec<ContactReport<'_>>> {
        let mut reports: Vec<_> = self
            .contacts
            .iter()
            .map(|contact| ContactReport {
                end: &self.plan.nodes[contact.end()].id,
                active_frames: 0,
                unconstrained_max_m: 0.,
                solved_max_m: 0.,
            })
            .collect();
        if reports.is_empty() {
            return Ok(reports);
        }
        for frame in 0..self.plan.frames {
            let authored = self.authored_transforms(frame);
            let solved = self.transforms(frame)?;
            for (contact, report) in self.contacts.iter().zip(&mut reports) {
                if contact.active(frame) {
                    report.active_frames += 1;
                    report.unconstrained_max_m =
                        report.unconstrained_max_m.max(contact.error(&authored));
                    report.solved_max_m = report.solved_max_m.max(contact.error(&solved));
                }
            }
        }
        Ok(reports)
    }

    fn render(&self, index: usize, depth: &mut [f64], gray: &mut [u8]) -> Result<()> {
        depth.fill(0.);
        for (transform, triangles) in self.transforms(index)?.into_iter().zip(&self.geometry) {
            for &[a, b, c] in triangles {
                let projected = [
                    self.view.project(transform.point(a))?,
                    self.view.project(transform.point(b))?,
                    self.view.project(transform.point(c))?,
                ];
                rasterize(projected, self.plan.size, depth);
            }
        }
        for (pixel, &inv_depth) in gray.iter_mut().zip(&*depth) {
            *pixel = self.view.gray(inv_depth);
        }
        Ok(())
    }
}

fn edge(a: Point, b: Point, x: f64, y: f64) -> f64 {
    (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
}

fn rasterize(projected: Triangle, size: [usize; 2], depth: &mut [f64]) {
    raster_samples(projected, size, |index, inverse, _| {
        depth[index] = depth[index].max(inverse);
    });
}

/// Pixel index, inverse camera depth and barycentric weights in screen space.
pub(crate) fn raster_samples(
    [a, b, c]: Triangle,
    [w, h]: [usize; 2],
    mut visit: impl FnMut(usize, f64, [f64; 3]),
) {
    let area = edge(a, b, c[0], c[1]);
    if area.abs() < 1e-8 {
        return;
    }
    let bounds = |axis: usize, n: usize| {
        let low = a[axis]
            .min(b[axis])
            .min(c[axis])
            .floor()
            .clamp(0., n as f64);
        let high = a[axis].max(b[axis]).max(c[axis]).ceil().clamp(0., n as f64);
        low as usize..high as usize
    };
    let x_range = bounds(0, w);
    for y in bounds(1, h) {
        let cy = y as f64 + 0.5;
        for x in x_range.clone() {
            let cx = x as f64 + 0.5;
            let wa = edge(b, c, cx, cy) / area;
            let wb = edge(c, a, cx, cy) / area;
            let wc = 1.0 - wa - wb;
            if wa.min(wb).min(wc) >= -1e-9 {
                let inverse = wa * a[2] + wb * b[2] + wc * c[2];
                visit(y * w + x, inverse, [wa, wb, wc]);
            }
        }
    }
}

pub(crate) fn run(args: &[String]) -> Result<()> {
    let [plan, output, flag, ffmpeg] = args else {
        return Err("shot-depth SHOT.json NEW_DIR --ffmpeg PATH".into());
    };
    let ffmpeg = Path::new(ffmpeg);
    if flag != "--ffmpeg" || !ffmpeg.is_file() {
        return Err("supply an installed FFmpeg executable with --ffmpeg".into());
    }
    let file = File::open(plan)?;
    if !file.metadata()?.is_file() {
        return Err("shot plan must be a regular file".into());
    }
    let mut json = Vec::new();
    file.take(131_073).read_to_end(&mut json)?;
    if json.len() > 131_072 {
        return Err("shot plan exceeds 128 KiB".into());
    }
    let rig = Rig::new(serde_json::from_slice(&json)?)?;
    let started = std::time::Instant::now();
    let report = rig.contact_report()?;
    let [width, height] = rig.plan.size;
    let spec = VideoSpec {
        width,
        height,
        frames: rig.plan.frames,
        fps_num: FPS,
        fps_den: 1,
    };
    let dir = Path::new(output);
    fs::create_dir(dir)?;
    let frames = dir.join("frames");
    fs::create_dir(&frames)?;
    let mut depth = vec![0.; width * height];
    let mut gray = vec![0; width * height];
    let mut rgb = vec![0; 3 * width * height];
    mp4::encode_with_options(
        ffmpeg,
        &dir.join("depth.mp4"),
        spec,
        mp4::ExportOptions::new(None, None, mp4::Quality::High)?,
        |writer| {
            for index in 0..spec.frames {
                rig.render(index, &mut depth, &mut gray)
                    .map_err(|error| io::Error::other(error.to_string()))?;
                image::save_buffer(
                    frames.join(format!("{index:04}.png")),
                    &gray,
                    width as u32,
                    height as u32,
                    image::ColorType::L8,
                )
                .map_err(io::Error::other)?;
                for (pixel, &value) in rgb.as_chunks_mut::<3>().0.iter_mut().zip(&gray) {
                    pixel.fill(value);
                }
                writer.write_frame(index, &rgb)?;
            }
            Ok(())
        },
    )?;
    fs::write(dir.join("shot.json"), json)?;
    if !report.is_empty() {
        serde_json::to_writer_pretty(File::create(dir.join("contacts.json"))?, &report)?;
    }
    println!(
        "status=depth_conditioning_exported width={width} height={height} frames={} fps={FPS} elapsed_ms={} worker_peak_working_set_bytes={:?}",
        spec.frames,
        started.elapsed().as_millis(),
        aster_core::memory::peak_working_set_bytes()?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const TAXI_SHOT: &str = include_str!("../../../examples/taxi-shot.json");

    fn length(p: Point) -> f64 {
        dot(p, p).sqrt()
    }

    #[test]
    fn nearest_surface_wins_independent_of_triangle_order() {
        let near = [[0., 0., 0.5], [8., 0., 0.5], [0., 8., 0.5]];
        let far = near.map(|[x, y, _]| [x, y, 0.25]);
        for [first, second] in [[near, far], [far, near]] {
            let mut depth = [0.; 64];
            rasterize(first, [8, 8], &mut depth);
            rasterize(second, [8, 8], &mut depth);
            assert_eq!(depth[9], 0.5);
            assert_eq!(depth[63], 0.);
        }
    }

    #[test]
    fn shot_rejects_missing_parents_and_duplicate_keyframes() -> Result<()> {
        let mut invalid: Plan = serde_json::from_str(TAXI_SHOT)?;
        invalid.nodes[0].parent = Some("rear_door".into());
        assert!(Rig::new(invalid).is_err());
        let mut invalid: Plan = serde_json::from_str(TAXI_SHOT)?;
        invalid.nodes[2].keys[1].frame = 0;
        assert!(Rig::new(invalid).is_err());
        Ok(())
    }

    #[test]
    fn impossible_or_conflicting_contacts_cannot_be_exported() -> Result<()> {
        let mut impossible: serde_json::Value = serde_json::from_str(TAXI_SHOT)?;
        impossible["contacts"][0]["goal"]["point"] = serde_json::json!([10., 0., 0.]);
        let rig = Rig::new(serde_json::from_value(impossible)?)?;
        assert!(rig.contact_report().is_err());

        let mut conflicting: serde_json::Value = serde_json::from_str(TAXI_SHOT)?;
        conflicting["contacts"][3]["frames"] = serde_json::json!([12, 23]);
        assert!(Rig::new(serde_json::from_value(conflicting)?).is_err());
        Ok(())
    }

    #[test]
    fn taxi_preserves_wheelbase_hinge_and_occupancy() -> Result<()> {
        let rig = Rig::new(serde_json::from_str(TAXI_SHOT)?)?;
        let index = |id: &str| {
            rig.plan
                .nodes
                .iter()
                .position(|node| node.id == id)
                .unwrap()
        };
        let taxi = index("taxi");
        let door = index("rear_door");
        let front = index("wheel_front_near");
        let rear = index("wheel_rear_near");
        let passenger = index("passenger");
        let feet = [index("foot_lead"), index("foot_trail")];
        let body = [
            passenger,
            index("torso"),
            index("head"),
            index("thigh_lead"),
            index("thigh_trail"),
            index("shin_lead"),
            index("shin_trail"),
            feet[0],
            feet[1],
        ];
        let pull_arm = index("arm_far")..=index("hand_far");
        let start = rig.transforms(0)?;
        let hinge = sub(start[door].translation, start[taxi].translation);
        let wheelbase = length(sub(start[front].translation, start[rear].translation));
        let door_tip = [-1., 0., 0.];
        let mut crossed_opening = false;
        for frame in 0..rig.plan.frames {
            let pose = rig.transforms(frame)?;
            let origin = pose[taxi].translation;
            assert!(length(sub(sub(pose[door].translation, origin), hinge)) < 1e-10);
            assert!(
                (length(sub(pose[front].translation, pose[rear].translation)) - wheelbase).abs()
                    < 1e-10
            );
            assert!(
                (length(sub(pose[door].point(door_tip), pose[door].translation)) - 1.).abs()
                    < 1e-10
            );
            if frame <= 81 {
                assert_eq!(origin, start[taxi].translation);
            }
            if (22..=62).contains(&frame) {
                assert!(pose[door].point(door_tip)[2] < -1.60);
            }
            if frame >= 68 {
                for (i, (part, geometry)) in
                    pose.iter().zip(&rig.geometry).enumerate().skip(passenger)
                {
                    if frame < 80 && pull_arm.contains(&i) {
                        continue;
                    }
                    for &vertex in geometry.iter().flatten() {
                        let [x, y, z] = sub(part.point(vertex), origin);
                        assert!(
                            (-1.15..=0.65).contains(&x)
                                && (0.23..=1.53).contains(&y)
                                && (-0.7..=0.7).contains(&z),
                            "seated geometry outside the cabin at frame {frame}: {x:.3}, {y:.3}, {z:.3}"
                        );
                    }
                }
            }
            if frame >= 80 {
                assert_eq!(pose[door].basis, start[door].basis);
            }
            let plane = hinge[2];
            for i in body {
                for triangle in &rig.geometry[i] {
                    let points = triangle.map(|p| sub(pose[i].point(p), origin));
                    for (a, b) in points.into_iter().zip([points[1], points[2], points[0]]) {
                        if (a[2] < plane) == (b[2] < plane) {
                            continue;
                        }
                        crossed_opening = true;
                        let t = (plane - a[2]) / (b[2] - a[2]);
                        let [x, y, _] = add(a, mul(sub(b, a), t));
                        assert!(
                            (-1.055..=-0.15).contains(&x) && (0.25..=1.531).contains(&y),
                            "{} crosses the side outside the doorway at frame {frame}: ({x:.3}, {y:.3})",
                            rig.plan.nodes[i].id,
                        );
                        assert!(
                            (22..=66).contains(&frame),
                            "door is moving while body crosses at frame {frame}"
                        );
                    }
                }
            }
            for i in feet {
                let shoe_low = rig.geometry[i]
                    .iter()
                    .flatten()
                    .map(|&corner| pose[i].point(corner)[1])
                    .fold(f64::INFINITY, f64::min);
                assert!(
                    shoe_low >= -0.015,
                    "{} penetrates the ground at frame {frame}: {shoe_low:.3} m",
                    rig.plan.nodes[i].id
                );
                if frame == 0 {
                    assert!(shoe_low.abs() < 0.015);
                }
            }
        }
        assert!(crossed_opening);
        let last = rig.transforms(96)?;
        let turn = -(1.55_f64 / 0.325);
        assert!((last[front].basis[0][0] - turn.cos()).abs() < 1e-10);
        assert!((last[front].basis[0][1] - turn.sin()).abs() < 1e-10);
        let [w, h] = rig.plan.size;
        let mut depth = vec![0.; w * h];
        let mut still = vec![0; w * h];
        let mut moving = vec![0; w * h];
        rig.render(0, &mut depth, &mut still)?;
        rig.render(96, &mut depth, &mut moving)?;
        assert_ne!(still, moving);
        assert!(moving.iter().any(|&pixel| pixel > 45));
        Ok(())
    }

    #[test]
    fn source_lean_and_contacts_survive_retargeting() -> Result<()> {
        let input: Plan = serde_json::from_str(TAXI_SHOT)?;
        let rig = Rig::new(input)?;
        let reference = rig.plan.torso_reference.as_ref().unwrap();
        let torso = rig
            .plan
            .nodes
            .iter()
            .find(|node| node.id == reference.node)
            .unwrap();
        assert!((torso.pose(48).1[0] - 46.73).abs() < 0.3);
        let report = rig.contact_report()?;
        assert_eq!(
            report
                .iter()
                .map(|value| value.active_frames)
                .collect::<Vec<_>>(),
            [18, 65, 61, 13]
        );
        assert!(
            report
                .iter()
                .all(|r| r.solved_max_m <= 1e-8 && r.unconstrained_max_m > 0.03)
        );
        let find = |id: &str| {
            rig.plan
                .nodes
                .iter()
                .position(|node| node.id == id)
                .unwrap()
        };
        let chains = [
            ["arm_far", "forearm_far", "hand_far"].map(find),
            ["thigh_trail", "shin_trail", "foot_trail"].map(find),
        ];
        for frame in 0..rig.plan.frames {
            let pose = rig.transforms(frame)?;
            for [a, b, c] in chains {
                assert!(
                    (length(sub(pose[a].translation, pose[b].translation))
                        - length(rig.plan.nodes[b].origin))
                    .abs()
                        < 1e-8
                );
                assert!(
                    (length(sub(pose[b].translation, pose[c].translation))
                        - length(rig.plan.nodes[c].origin))
                    .abs()
                        < 1e-8
                );
            }
            if frame <= 42 {
                let (name, anchor) = match frame {
                    0..=13 => ("foot_trail", [-1.019, 0.053, -1.247]),
                    14..=21 => ("foot_lead", [-0.621, 0.053, -1.343]),
                    _ => ("foot_trail", [-0.799, 0.053, -1.397]),
                };
                let foot = pose[find(name)];
                assert!(
                    foot.basis
                        .into_iter()
                        .zip(UNIT)
                        .all(|(a, b)| length(sub(a, b)) < 1e-10)
                );
                assert!(length(sub(foot.translation, anchor)) < 1e-10);
            }
        }
        Ok(())
    }
}
