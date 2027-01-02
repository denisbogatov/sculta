// SPDX-License-Identifier: GPL-2.0-or-later
//! Shared loft checks and cyclic rim construction for Pipe and graph operands.

use crate::boolean::{OverlapCheck, SELF_INTERSECTION_BUDGET, check_self_intersections};
use crate::{MeshInvariants, PolyMesh, math::Vec3};
use std::collections::{HashMap, HashSet};

pub fn turn(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> f64 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

pub fn contour(points: &[(f64, f64)], closed: bool) -> Result<bool, String> {
    let n = points.len();
    let edges = if closed { n } else { n - 1 };
    let mut area = 0.0;
    for i in 0..edges {
        let (a, b) = (points[i], points[(i + 1) % n]);
        if i > 0 || closed {
            let prev = points[(i + n - 1) % n];
            if turn(prev, a, b).abs() < 1e-14
                && (prev.0 - a.0) * (b.0 - a.0) + (prev.1 - a.1) * (b.1 - a.1) > 0.
            {
                return Err("loft: overlapping adjacent edges".into());
            }
        }
        area += turn(points[0], a, b);
        for j in i + 2..edges {
            if closed && i == 0 && j == n - 1 {
                continue;
            }
            let (c, d) = (points[j], points[(j + 1) % n]);
            if a.0.min(b.0) <= c.0.max(d.0)
                && c.0.min(d.0) <= a.0.max(b.0)
                && a.1.min(b.1) <= c.1.max(d.1)
                && c.1.min(d.1) <= a.1.max(b.1)
                && turn(a, b, c) * turn(a, b, d) <= 0.0
                && turn(c, d, a) * turn(c, d, b) <= 0.0
            {
                return Err("loft: crossing profile edges".into());
            }
        }
    }
    if closed && area.abs() < 1e-14 {
        return Err("loft: collapsed closed profile".into());
    }
    Ok(closed && area < 0.0)
}

pub fn push_face<const N: usize>(
    mesh: &mut PolyMesh,
    op: u32,
    mut ids: [usize; N],
    mut uv: [[f32; 2]; N],
    reverse: bool,
    tag: &str,
) {
    if reverse {
        ids[1..].reverse();
        uv[1..].reverse();
    }
    let index = mesh.add_face(ids.to_vec(), op, Some(tag));
    mesh.faces[index].uvs = uv.to_vec();
}

fn validate(mesh: &PolyMesh, caps: bool, components: usize) -> Result<(), String> {
    let inv = MeshInvariants::compute(mesh);
    if inv.components != components
        || inv.degenerate_faces != 0
        || inv.non_manifold_edges != 0
        || inv.non_manifold_verts != 0
        || !inv.consistent_winding
        || (caps && !inv.is_valid_solid())
    {
        return Err(format!(
            "loft: invalid profile topology ({} components, expected {components})",
            inv.components
        ));
    }
    if check_self_intersections(mesh, SELF_INTERSECTION_BUDGET) != OverlapCheck::Clear {
        return Err("loft: intersecting or unverified surface".into());
    }
    Ok(())
}

pub fn finish(mesh: PolyMesh, caps: bool, components: usize) -> Result<PolyMesh, String> {
    let mut unique = HashSet::new();
    let key = |x: f64| {
        if x as f32 == 0. {
            0
        } else {
            (x as f32).to_bits()
        }
    };
    for p in &mesh.verts {
        if !unique.insert([key(p.x), key(p.y), key(p.z)]) {
            return Err("loft: coincident points at Studio precision".into());
        }
    }
    validate(&mesh, caps, components)?;
    // Distinct rounded points alone do not rule out a collapsed triangle.
    let mut rounded = mesh.clone();
    for p in &mut rounded.verts {
        *p = Vec3::new(p.x as f32 as f64, p.y as f32 as f64, p.z as f32 as f64);
    }
    for face in &mesh.faces {
        let ids = &face.verts;
        for i in 0..ids.len() {
            let cross = |m: &PolyMesh| {
                let at = |j: usize| m.verts[ids[(i + j) % ids.len()]];
                (at(1) - at(0)).cross(at(2) - at(1))
            };
            if cross(&mesh).dot(cross(&rounded)) <= 0. {
                return Err("loft: face collapsed or reversed at Studio precision".into());
            }
        }
    }
    validate(&rounded, caps, components)?;
    Ok(mesh)
}

pub struct Rim {
    pub path: Vec<(f64, f64)>,
    pub profile: Vec<(f64, f64)>,
    pub seam: Option<usize>,
    pub mode: f64,
    pub shared: f64,
    pub limit: f64,
    pub scale: f64,
    pub doors: HashMap<usize, (f64, f64)>,
}

impl Rim {
    pub fn build(self, op: u32) -> Result<PolyMesh, String> {
        let Rim {
            path,
            profile,
            seam,
            mode,
            shared,
            limit,
            scale,
            doors,
        } = self;
        let n = profile.len();
        let m = path.len();
        if seam.is_some_and(|k| k == 0 || k >= n) || (!doors.is_empty() && n != 4) {
            return Err("rim: invalid seam or opening profile".into());
        }
        if n == 2 && (mode != 1. || profile[0].1 != profile[1].1 || profile[0].0 == profile[1].0) {
            return Err(
                "rim: two points require a flat strip of nonzero width in Max Edge mode".into(),
            );
        }
        if !(2..=64).contains(&n)
            || !(3..=4096 / n).contains(&m)
            || !path.iter().all(|&(x, y)| x.abs() <= 1e6 && y.abs() <= 1e6)
            || !profile
                .iter()
                .all(|&(out, z)| out.abs() <= 2. && z.abs() <= 64.)
        {
            return Err("rim: invalid plan, profile or 4096 point budget".into());
        }
        if contour(&path, true)? {
            return Err("rim: expected a counterclockwise exterior footprint".into());
        }
        contour(&profile, false)?;
        let plan: Vec<_> = path.iter().map(|&(x, y)| Vec3::new(x, y, 0.)).collect();
        let mut miters = Vec::with_capacity(m);
        let right = |t: Vec3| Vec3::new(t.y, -t.x, 0.);
        for i in 0..m {
            let incoming = (plan[i] - plan[(i + m - 1) % m]).normalized();
            let outgoing = (plan[(i + 1) % m] - plan[i]).normalized();
            let divisor = 1. + incoming.dot(outgoing);
            if divisor <= 1e-10 || incoming.len_sq() < 0.5 || outgoing.len_sq() < 0.5 {
                return Err("rim: collapsed edge or reversing miter".into());
            }
            miters.push(right(incoming + outgoing) / divisor);
        }
        let mut breaks = HashSet::new();
        let reach = profile.iter().map(|p| p.0.abs()).fold(shared, f64::max);
        let mut mesh = PolyMesh::new();
        mesh.smooth_angle_deg = None;
        let mut starts = Vec::with_capacity(m + 1);
        for i in 0..m {
            starts.push(mesh.verts.len());
            let next = (i + 1) % m;
            let delta = plan[next] - plan[i];
            let length = delta.len();
            let tangent = delta.normalized();
            let (a, b) = (miters[i], miters[next]);
            let mut longest = 0_f64;
            for &(out, _) in &profile {
                let actual = delta + (b - a) * out;
                if actual.dot(tangent) <= 1e-6 {
                    return Err("rim: offset reverses an edge".into());
                }
                longest = longest.max(actual.len());
            }
            if let Some(&(lo, hi)) = doors.get(&i) {
                if hi >= length || mesh.verts.len() + 3 * n + doors.len() * 2 > 4096 {
                    return Err("rim: street opening outside edge or point budget".into());
                }
                // The common quad validator rejects a span requiring additional
                // Max Edge cuts. Do not silently clamp an interval to a miter.
                breaks.insert(mesh.verts.len() + n);
                for (along, offset) in [(0., a), (lo, right(tangent)), (hi, right(tangent))] {
                    for &(out, z) in &profile {
                        if along == 0.
                            && (lo <= out * a.dot(tangent) || hi >= length + out * b.dot(tangent))
                        {
                            return Err("rim: door crosses the miter".into());
                        }
                        mesh.verts
                            .push(plan[i] + tangent * along + offset * out + Vec3::new(0., 0., z));
                    }
                }
                continue;
            }
            // Shared Even cuts are normal to the footprint edge, excluding
            // the miter zones. Max Edge interpolates the actual endpoint rings.
            let left = reach * a.dot(tangent).abs();
            let right_end = reach * b.dot(tangent).abs();
            let count = if mode == 0. {
                let usable = limit - 0.02 - left.max(right_end);
                if usable <= 0. {
                    return Err("rim: insufficient miter clearance".into());
                }
                (length / usable - 1e-9).ceil().max(1.)
            } else {
                (longest / limit).ceil().max(1.)
            };
            if mode == 1. && count > 512. {
                return Err("rim: Max Edge exceeds 512 strips on one edge".into());
            }
            if count > 4096. {
                return Err("rim: too many cuts".into());
            }
            for step in 0..count as usize {
                let t = step as f64 / count;
                let offset = if step == 0 {
                    a
                } else if mode == 0. {
                    if length * t <= left + 0.05 || length * (1. - t) <= right_end + 0.05 {
                        continue;
                    }
                    right(tangent)
                } else {
                    a.lerp(b, t)
                };
                if mesh.verts.len() + n > 4096 {
                    return Err("rim: exceeds 4096 points".into());
                }
                let location = plan[i] + delta * t;
                for &(out, z) in &profile {
                    mesh.verts
                        .push(location + offset * out + Vec3::new(0., 0., z));
                }
            }
        }
        let rows_end = mesh.verts.len();
        if rows_end + 2 * breaks.len() > 4096 {
            return Err("rim: exceeds 4096 points".into());
        }
        starts.push(rows_end);
        // Preserve edge → profile → longitudinal strip → profile segment order.
        let split = seam.unwrap_or(n - 1);
        for edge in starts.windows(2) {
            for segments in [0..split, split..n - 1] {
                if segments.is_empty() {
                    continue;
                }
                for i in (edge[0]..edge[1]).step_by(n) {
                    let next = (i + n) % rows_end;
                    if breaks.contains(&i) {
                        for (row, reverse) in [(i, true), (next, false)] {
                            let at = mesh.verts[row + 2];
                            let ground = mesh.add_vert(Vec3::new(at.x, at.y, 0.));
                            let mut ids = [row, row + 1, row + 2, ground];
                            if reverse {
                                ids[1..].reverse();
                            }
                            rim_quad(&mut mesh, op, ids, limit, scale, "caps")?;
                        }
                        continue;
                    }
                    for j in segments.clone() {
                        let ids = [i + j, next + j, next + j + 1, i + j + 1];
                        rim_quad(&mut mesh, op, ids, limit, scale, "surface")?;
                        if seam.is_some() {
                            let tag = if j < split {
                                "studio:rim_0"
                            } else {
                                "studio:rim_1"
                            };
                            mesh.faces.last_mut().unwrap().add_tag(tag);
                        }
                    }
                }
            }
        }
        if !doors.is_empty()
            && mesh.faces.iter().filter(|f| f.has_tag("caps")).count() != 2 * doors.len()
        {
            return Err("rim: expected a front cap on each side of every opening".into());
        }
        // Removing k disjoint intervals from a cyclic ring leaves k runs.
        finish(mesh, false, breaks.len().max(1))
    }
}

fn rim_quad(
    mesh: &mut PolyMesh,
    op: u32,
    ids: [usize; 4],
    limit: f64,
    scale: f64,
    tag: &str,
) -> Result<(), String> {
    let points = ids.map(|k| mesh.verts[k]);
    let normal = (points[1] - points[0])
        .cross(points[2] - points[0])
        .normalized();
    if normal.dot(points[3] - points[0]).abs() > 0.001 {
        return Err("rim: folded surface".into());
    }
    for k in 0..4 {
        let a = points[(k + 1) % 4] - points[k];
        let b = points[(k + 3) % 4] - points[k];
        if a.len() > limit + 1e-6
            || a.cross(b).dot(normal) <= 1e-14
            || a.normalized().dot(b.normalized()) > 10_f64.to_radians().cos()
        {
            return Err("rim: excessive edge, acute or nonconvex corner".into());
        }
    }
    let reference = if normal.z.abs() > 0.9 {
        Vec3::new(0., 1., 0.)
    } else {
        Vec3::new(0., 0., 1.)
    };
    let u = reference.cross(normal).normalized();
    let v = normal.cross(u);
    let uv = points.map(|p| [(p.dot(u) * scale) as f32, (p.dot(v) * scale) as f32]);
    for k in 0..4 {
        let xy = |i: usize| (uv[i % 4][0] as f64, uv[i % 4][1] as f64);
        let area = turn(xy(k), xy(k + 1), xy(k + 2));
        if !area.is_finite() || area <= 0. {
            return Err("rim: invalid UV at Studio precision".into());
        }
    }
    push_face(mesh, op, ids, uv, false, tag);
    Ok(())
}
