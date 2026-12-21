//! Two-bone inverse kinematics for frame-scoped contacts.
use super::{
    Point, Result, Transform, UNIT, add, cross, dot, finite_position, mul, normalized, sub,
};
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Goal {
    node: Option<String>,
    point: Point,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Spec {
    chain: [String; 3],
    frames: [usize; 2],
    #[serde(default)]
    fade: usize,
    goal: Goal,
    pole: Point,
    #[serde(default)]
    level_end: bool,
}

pub(super) struct Contact {
    chain: [usize; 3],
    frames: [usize; 2],
    fade: usize,
    goal_node: Option<usize>,
    goal_point: Point,
    pole: Point,
    level_end: bool,
}

impl Spec {
    pub(super) fn resolve(
        &self,
        ids: &HashMap<&str, usize>,
        parents: &[Option<usize>],
        frames: usize,
    ) -> Result<Contact> {
        let index = |id: &str| ids.get(id).copied().ok_or("unknown node in contact");
        let [upper, lower, end] = [
            index(&self.chain[0])?,
            index(&self.chain[1])?,
            index(&self.chain[2])?,
        ];
        let [start, finish] = self.frames;
        if start >= finish
            || finish >= frames
            || self.fade > 12
            || parents[lower] != Some(upper)
            || parents[end] != Some(lower)
            || parents.iter().enumerate().any(|(i, p)| {
                (*p == Some(upper) && i != lower)
                    || (*p == Some(lower) && i != end)
                    || *p == Some(end)
            })
            || !finite_position(self.goal.point)
            || !finite_position(self.pole)
        {
            return Err("invalid contact interval, point or three-node chain".into());
        }
        let goal_node = self.goal.node.as_deref().map(index).transpose()?;
        Ok(Contact {
            chain: [upper, lower, end],
            frames: self.frames,
            fade: self.fade,
            goal_node,
            goal_point: self.goal.point,
            pole: normalized(self.pole)?,
            level_end: self.level_end,
        })
    }
}

pub(super) fn validate_interactions(contacts: &[Contact], parents: &[Option<usize>]) -> Result<()> {
    for (i, a) in contacts.iter().enumerate() {
        if contacts.iter().any(|b| {
            let mut node = a.goal_node;
            while let Some(index) = node {
                if b.chain.contains(&index) {
                    return true;
                }
                node = parents[index];
            }
            false
        }) {
            return Err("a contact target cannot belong to a driven chain".into());
        }
        for b in &contacts[..i] {
            let (a_lo, a_hi) = a.span();
            let (b_lo, b_hi) = b.span();
            if a_lo <= b_hi && b_lo <= a_hi && a.chain.iter().any(|node| b.chain.contains(node)) {
                return Err("overlapping contacts cannot drive the same chain".into());
            }
        }
    }
    Ok(())
}

fn norm(v: Point) -> f64 {
    dot(v, v).sqrt()
}

fn mix(a: Point, b: Point, t: f64) -> Point {
    add(a, mul(sub(b, a), t))
}

fn reject(v: Point, axis: Point) -> Point {
    sub(v, mul(axis, dot(v, axis)))
}

fn rotate(from: Point, to: Point, v: Point) -> Result<Point> {
    let c = dot(from, to).clamp(-1., 1.);
    if c <= -1.0 + 1e-10 {
        let perpendicular = UNIT
            .into_iter()
            .min_by(|&a, &b| dot(a, from).abs().total_cmp(&dot(b, from).abs()))
            .expect("three basis vectors");
        let axis = normalized(cross(from, perpendicular))?;
        return Ok(sub(mul(axis, 2.0 * dot(axis, v)), v));
    }
    let axis = cross(from, to);
    let first = cross(axis, v);
    Ok(add(
        add(v, first),
        mul(cross(axis, first), (1.0 + c).recip()),
    ))
}

fn aimed(
    pose: Transform,
    start: Point,
    original_dir: Point,
    solved_dir: Point,
) -> Result<Transform> {
    let from = normalized(original_dir)?;
    let to = normalized(solved_dir)?;
    let [x, y, z] = pose.basis;
    Ok(Transform {
        translation: start,
        basis: [
            rotate(from, to, x)?,
            rotate(from, to, y)?,
            rotate(from, to, z)?,
        ],
    })
}

impl Contact {
    fn span(&self) -> (usize, usize) {
        (
            self.frames[0].saturating_sub(self.fade),
            self.frames[1] + self.fade,
        )
    }

    pub(super) fn active(&self, frame: usize) -> bool {
        (self.frames[0]..=self.frames[1]).contains(&frame)
    }

    fn goal(&self, poses: &[Transform]) -> Point {
        self.goal_node
            .map_or(self.goal_point, |node| poses[node].point(self.goal_point))
    }

    pub(super) fn error(&self, poses: &[Transform]) -> f64 {
        norm(sub(poses[self.chain[2]].translation, self.goal(poses)))
    }

    pub(super) fn end(&self) -> usize {
        self.chain[2]
    }

    pub(super) fn apply(&self, frame: usize, poses: &mut [Transform]) -> Result<()> {
        let [start, finish] = self.frames;
        let distance = start
            .saturating_sub(frame)
            .max(frame.saturating_sub(finish));
        let strength = if distance == 0 {
            1.
        } else if distance >= self.fade {
            return Ok(());
        } else {
            let t = 1.0 - distance as f64 / self.fade as f64;
            t * t * (3.0 - 2.0 * t)
        };
        let [upper, lower, end] = self.chain;
        let root = poses[upper].translation;
        let joint = poses[lower].translation;
        let original_end = poses[end].translation;
        let target = mix(original_end, self.goal(poses), strength);
        let upper_vector = sub(joint, root);
        let lower_vector = sub(original_end, joint);
        let a = norm(upper_vector);
        let b = norm(lower_vector);
        let offset = sub(target, root);
        let reach = norm(offset);
        if a.min(b).min(reach) < 1e-6 || reach > a + b + 1e-8 || reach < (a - b).abs() - 1e-8 {
            return Err(format!("contact for node {end} at frame {frame} is outside limb reach ({reach:.4} m, max {:.4} m)", a + b).into());
        }
        let direction = mul(offset, reach.recip());
        let along = (a * a + reach * reach - b * b) / (2. * reach);
        let height = (a * a - along * along).max(0.).sqrt();
        let desired_side = normalized(reject(self.pole, direction))?;
        let original_bend = reject(upper_vector, direction);
        let side = if strength >= 1. || norm(original_bend) < 1e-8 {
            desired_side
        } else {
            let original_side = normalized(original_bend)?;
            let angle = dot(cross(original_side, desired_side), direction)
                .atan2(dot(original_side, desired_side))
                * strength;
            let (sin, cos) = angle.sin_cos();
            add(
                mul(original_side, cos),
                mul(cross(direction, original_side), sin),
            )
        };
        let elbow = add(root, add(mul(direction, along), mul(side, height)));
        poses[upper] = aimed(poses[upper], root, upper_vector, sub(elbow, root))?;
        poses[lower] = aimed(poses[lower], elbow, lower_vector, sub(target, elbow))?;
        poses[end] = aimed(poses[end], target, lower_vector, sub(target, elbow))?;
        if self.level_end {
            let [u, v, _] = poses[end].basis;
            let x = normalized(mix(u, UNIT[0], strength))?;
            let y = normalized(reject(mix(v, UNIT[1], strength), x))?;
            poses[end].basis = [x, y, cross(x, y)];
        }
        Ok(())
    }
}
