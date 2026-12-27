// SPDX-License-Identifier: GPL-3.0-or-later
//! Finite object-space rays through raster sample centers.
use crate::{
    analytic::solve_3x3,
    instancing::{quat_to_mat3, Trs},
    math::Vec3,
};

pub enum Depth {
    /// NDC depth = scale * z - bias.
    Parallel { scale: f64, bias: f64 },
    /// NDC depth = a - b / (1 + inverse_distance * z).
    Perspective {
        inverse_distance: f64,
        a: f64,
        b: f64,
    },
}

/// Camera coordinates are relative to the center and divided by radius.
/// Fit and pan include the raster crop. Angles are yaw then pitch in radians.
pub struct RasterView {
    pub size: [u32; 2],
    pub angles: [f64; 2],
    pub center: [f64; 3],
    pub radius: f64,
    pub fit: [f64; 2],
    pub pan: [f64; 2],
    pub depth: Depth,
}

pub struct Segment {
    pub origin: Vec3,
    pub direction: Vec3,
    pub far: f64,
}

impl RasterView {
    /// Top-left pixel indices. Unproject both clip planes (-1, +1) before
    /// measuring the interval, since the object can be nonuniformly scaled.
    pub fn segment(&self, pixel: [u32; 2], pose: &Trs) -> Option<Segment> {
        if (0..2).any(|i| pixel[i] >= self.size[i] || self.fit[i] <= 0.)
            || self.radius <= 0.
            || self
                .angles
                .iter()
                .chain(&self.center)
                .chain(&self.fit)
                .chain(&self.pan)
                .chain([&self.radius])
                .any(|x| !x.is_finite())
            || !valid_pose(pose)
        {
            return None;
        }
        let uv = |i: usize| (pixel[i] as f64 + 0.5) / self.size[i] as f64;
        let x = (2. * uv(0) - 1. - self.pan[0]) / self.fit[0];
        let y = (1. - 2. * uv(1) - self.pan[1]) / self.fit[1];
        let [(s, c), (t, d)] = self.angles.map(f64::sin_cos);
        let rotation = quat_to_mat3(pose.rotation);
        let endpoint = |depth: f64| {
            let (z, w) = match self.depth {
                Depth::Parallel { scale, bias } if scale > 0. => ((depth + bias) / scale, 1.),
                Depth::Perspective {
                    inverse_distance,
                    a,
                    b,
                } if inverse_distance > 0. && a > 1. && b > 0. => {
                    let w = b / (a - depth);
                    if w <= 0. {
                        return None;
                    }
                    ((w - 1.) / inverse_distance, w)
                }
                _ => return None,
            };
            let forward = d * z - t * y * w;
            let delta = [
                c * x * w + s * forward,
                d * y * w + t * z,
                c * forward - s * x * w,
            ];
            let offset = std::array::from_fn(|i| {
                self.center[i] + self.radius * delta[i] - pose.translation[i]
            });
            // Invert the supplied coefficients, including rounded quaternions.
            let local = solve_3x3(rotation, offset)?;
            let p = Vec3::from_array(std::array::from_fn(|i| local[i] / pose.scale[i]));
            p.is_finite().then_some(p)
        };
        Segment::between(endpoint(-1.)?, endpoint(1.)?)
    }
}

fn valid_pose(pose: &Trs) -> bool {
    pose.translation.iter().chain(&pose.rotation).chain(&pose.scale).all(|x| x.is_finite())
        && (pose.rotation.iter().map(|q| q * q).sum::<f64>() - 1.).abs() <= 1e-6
        && !pose.scale.contains(&0.)
}

impl Segment {
    /// Unproject a top-left pixel center using the actual column-major
    /// world-to-clip coefficients and a zero-to-one depth interval.
    pub fn from_clip(
        size: [u32; 2],
        pixel: [u32; 2],
        columns: [[f32; 4]; 4],
        pose: &Trs,
    ) -> Option<Self> {
        if (0..2).any(|i| pixel[i] >= size[i])
            || columns.iter().flatten().any(|x| !x.is_finite())
            || !valid_pose(pose)
        {
            return None;
        }
        let m = columns.map(|c| c.map(f64::from));
        let rotation = quat_to_mat3(pose.rotation);
        let ndc = |i: usize| (2. * pixel[i] as f64 + 1.) / size[i] as f64 - 1.;
        let endpoint = |depth: f64| {
            let target = [ndc(0), -ndc(1), depth];
            // Solve clip.xyz - target * clip.w = 0 for a finite world point.
            let coefficient = |r: usize, c: usize| m[c][r] - target[r] * m[c][3];
            let matrix = std::array::from_fn(|r| std::array::from_fn(|c| coefficient(r, c)));
            let world = solve_3x3(matrix, std::array::from_fn(|r| -coefficient(r, 3)))?;
            let w = (0..3).fold(m[3][3], |v, i| v + m[i][3] * world[i]);
            if !w.is_finite() || w <= 0. {
                return None;
            }
            let offset = std::array::from_fn(|i| world[i] - pose.translation[i]);
            let local = solve_3x3(rotation, offset)?;
            let p = Vec3::from_array(std::array::from_fn(|i| local[i] / pose.scale[i]));
            p.is_finite().then_some(p)
        };
        Self::between(endpoint(0.)?, endpoint(1.)?)
    }

    fn between(origin: Vec3, end: Vec3) -> Option<Self> {
        let delta = end - origin;
        let far = delta.len();
        if far <= 0. || !far.is_finite() {
            return None;
        }
        Some(Segment {
            origin,
            direction: delta / far,
            far,
        })
    }

    /// Restore a signed axis permutation and a source-space pivot. Translation
    /// applies only to the point. The direction and distance remain metric.
    pub fn in_frame(self, axes: [i8; 3], pivot: Vec3) -> Option<Self> {
        let [point, direction] = super::signed_axes(&[self.origin, self.direction], axes)
            .ok()?
            .try_into()
            .ok()?;
        let origin = point + pivot;
        origin.is_finite().then_some(Self {
            origin,
            direction,
            far: self.far,
        })
    }
}
