//! Non-mutating fits for a single face. Results follow face corner order.
//! Callers must validate the affected surface before committing any positions.
//!
//! Based on Blender Authors' Flatten (best fit) and Circularize (fixed center,
//! preserve angles) semantics, bmo_flatten.cc and bmo_circularize.cc,
//! fbe6228777e7, GPL-2.0-or-later. Independent Rust implementation.

use crate::{math::Vec3, mesh::PolyMesh};

fn centered(mesh: &PolyMesh, face: usize, factor: f64) -> Result<Vec<Vec3>, String> {
    let ids = &mesh.faces.get(face).ok_or("missing face")?.verts;
    let mut seen = std::collections::HashSet::new();
    if !(0.0..=1.0).contains(&factor)
        || ids.len() < 4
        || ids
            .iter()
            .any(|&v| !seen.insert(v) || v >= mesh.verts.len() || !mesh.verts[v].is_finite())
    {
        return Err("expected distinct valid vertices and factor in [0, 1]".into());
    }
    let origin = mesh.verts[ids[0]];
    let mut sum = Vec3::ZERO;
    for &v in ids {
        sum += mesh.verts[v] - origin;
    }
    let center = origin + sum / ids.len() as f64;
    let offsets: Vec<_> = ids.iter().map(|&v| mesh.verts[v] - center).collect();
    if offsets.iter().any(|p| !p.len_sq().is_finite()) {
        return Err("non-finite centered coordinates".into());
    }
    Ok(offsets)
}

// One-sided Jacobi SVD of the centered point cloud. Rotate the three basis
// vectors until the projections are orthogonal, then take the least spread.
fn least_axis(offsets: &[Vec3]) -> Result<Vec3, String> {
    let mut axes = [Vec3::X, Vec3::Y, Vec3::Z];
    for _ in 0..16 {
        let mut changed = false;
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            let (u, v) = (axes[i], axes[j]);
            let (mut a, mut b, mut d) = (0., 0., 0.);
            for &p in offsets {
                let (x, y) = (p.dot(u), p.dot(v));
                a += x * x;
                b += x * y;
                d += y * y;
            }
            if b.abs() <= 8. * f64::EPSILON * a.max(d) {
                continue;
            }
            let angle = 0.5 * (2. * b).atan2(d - a);
            let (s, c) = angle.sin_cos();
            axes[i] = u * c - v * s;
            axes[j] = u * s + v * c;
            changed = true;
        }
        if !changed {
            let mut spread = axes.map(|axis| {
                let sum: f64 = offsets.iter().map(|p| p.dot(axis).powi(2)).sum();
                (sum.sqrt(), axis)
            });
            spread.sort_by(|a, b| a.0.total_cmp(&b.0));
            if !spread[2].0.is_finite()
                || spread[1].0 - spread[0].0 <= 1e-8_f64.max(spread[2].0 * 1e-6)
            {
                return Err("no unique best-fit plane".into());
            }
            return Ok(spread[0].1.normalized());
        }
    }
    Err("plane fit did not converge".into())
}

impl PolyMesh {
    /// Move a polygon toward the least-squares plane of its vertices with equal
    /// vertex weights. Reject ambiguous plane normals. Factor 1 projects fully.
    pub fn flatten_face_positions(&self, face: usize, factor: f64) -> Result<Vec<Vec3>, String> {
        let offsets = centered(self, face, factor)?;
        let normal = least_axis(&offsets)?;
        Ok(self.faces[face]
            .verts
            .iter()
            .zip(offsets)
            .map(|(&id, p)| self.verts[id] - normal * (factor * p.dot(normal)))
            .collect())
    }

    /// Equalize radii about the centroid, retaining polar angles. Requires a
    /// convex planar even polygon with opposite radii paired within 1e-7 mesh units.
    /// Factor 1 uses the mean radius. No regular spacing or topology change.
    pub fn circularize_face_positions(
        &self,
        face: usize,
        factor: f64,
    ) -> Result<Vec<Vec3>, String> {
        let offsets = centered(self, face, factor)?;
        let n = offsets.len();
        if n % 2 != 0 {
            return Err("expected an even polygon".into());
        }
        let mut area = Vec3::ZERO;
        let mut radius = 0.;
        for (i, &p) in offsets.iter().enumerate() {
            if p.len() <= 1e-7 || (p + offsets[(i + n / 2) % n]).len() > 1e-7 {
                return Err("expected nonzero opposite radius pairs".into());
            }
            area += p.cross(offsets[(i + 1) % n]);
            radius += p.len();
        }
        let normal = area.normalized();
        let mut turn = 0.;
        for (i, &p) in offsets.iter().enumerate() {
            let a = p - offsets[(i + n - 1) % n];
            let b = offsets[(i + 1) % n] - p;
            let cross = a.cross(b).dot(normal);
            if p.dot(normal).abs() > 1e-7 || cross <= 0. {
                return Err("expected a planar convex polygon".into());
            }
            turn += cross.atan2(a.dot(b));
        }
        if (turn - std::f64::consts::TAU).abs() > 1e-6 || !turn.is_finite() {
            return Err("expected a simple loop".into());
        }
        radius /= n as f64;
        Ok(self.faces[face]
            .verts
            .iter()
            .zip(offsets)
            .map(|(&id, p)| self.verts[id] + p * ((radius / p.len() - 1.) * factor))
            .collect())
    }
}
