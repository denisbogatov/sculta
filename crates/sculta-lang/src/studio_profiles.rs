//! Ordered section lofts in the generator frame. A section is
//! (position, [pitch, yaw, roll] in degrees, local XY profile). All lengths
//! are metres. This variant never reorders, aligns or resamples a profile.

use super::{KwArgs, PolyMesh, Val, Vec3};
use sculta_core::studio_rim::{Rim, contour, finish, push_face, turn};

/// Ordered mesh concatenation, without boolean operations or vertex welding.
/// A single output cannot represent different part-level shading or pivots.
pub(super) fn join_meshes(args: &[Val], max_faces: usize) -> Result<PolyMesh, String> {
    let [Val::List(items)] = args else {
        return Err("join_meshes expects a list of meshes".into());
    };
    if !(2..=super::MAX_BATCH_POINTS).contains(&items.len()) {
        return Err("join_meshes requires 2..512 meshes".into());
    }
    let limit = if max_faces == 0 {
        20_000
    } else {
        max_faces.min(20_000)
    };
    let mut total = 0usize;
    let mut verts = 0usize;
    let mut corners = 0usize;
    let mut layers = None;
    let mut joined = PolyMesh::new();
    for (index, item) in items.iter().enumerate() {
        let Val::Mesh(mesh) = item else {
            return Err(format!("join_meshes item {index} is not a mesh"));
        };
        total = total.saturating_add(mesh.faces.len());
        verts = verts.saturating_add(mesh.verts.len());
        if total > limit || verts > 400_000 || mesh.faces.is_empty() || mesh.verts.is_empty() {
            return Err("join_meshes requires nonempty meshes within the part budget".into());
        }
        if mesh.pivot.is_some()
            || mesh.render_meta.is_some()
            || !mesh.materials.is_empty()
            || mesh.placement_count > 1
        {
            return Err("join_meshes requires simple inputs without pivots, render metadata, materials or patterns".into());
        }
        if index == 0 {
            joined.smooth_angle_deg = mesh.smooth_angle_deg;
            joined.weighted_normals = mesh.weighted_normals;
        } else if joined.smooth_angle_deg != mesh.smooth_angle_deg
            || joined.weighted_normals != mesh.weighted_normals
        {
            return Err("join_meshes requires matching shading".into());
        }
        for f in &mesh.faces {
            let layout = (!f.uvs.is_empty(), !f.colors.is_empty());
            if *layers.get_or_insert(layout) != layout
                || (layout.0 && f.uvs.len() != f.verts.len())
                || (layout.1 && f.colors.len() != f.verts.len())
            {
                return Err("join_meshes requires complete matching UV and color layers".into());
            }
            corners = corners.saturating_add(f.verts.len());
            if corners > 1_000_000 || f.mat_id != 0 {
                return Err(
                    "join_meshes exceeds the corner budget or has material bindings".into(),
                );
            }
        }
        joined.append_mesh(mesh);
    }
    Ok(joined)
}

const KEYS: [&str; 7] = [
    "placed",
    "closed",
    "caps",
    "min_segments",
    "max_edge",
    "preserve_quads",
    "cap_mode",
];
const RIM_KEYS: [&str; 7] = [
    "openings",
    "rim",
    "path",
    "cut_mode",
    "shared_reach",
    "uv_scale",
    "max_edge",
];

pub(super) fn requested(kw: &KwArgs) -> bool {
    KEYS.iter()
        .chain(RIM_KEYS.iter())
        .any(|key| kw.contains_key(*key))
}

/// Mark exactly the original cylinder caps before any axis transformation.
/// The shared normal accumulator uses this opt-in boundary independently
/// of the angle between neighboring side faces.
pub(super) fn sharp_caps(mesh: &mut PolyMesh, flag: Option<&Val>) -> Result<(), String> {
    match flag {
        None | Some(Val::Bool(false)) => return Ok(()),
        Some(Val::Bool(true)) => (),
        _ => return Err("cyl: sharp_caps must be a boolean".into()),
    }
    let mut ids = Vec::new();
    for tag in ["bottom", "top"] {
        let mut found = mesh
            .faces
            .iter()
            .enumerate()
            .filter(|(_, f)| f.has_tag(tag));
        let (id, cap) = found
            .next()
            .ok_or_else(|| format!("cyl: missing {tag} cap"))?;
        if found.next().is_some()
            || cap.has_tag("side")
            || ids.contains(&id)
            || cap.verts.len() != mesh.faces.len().saturating_sub(2)
        {
            return Err("cyl: ambiguous cap topology".into());
        }
        ids.push(id);
    }
    for id in ids {
        mesh.faces[id].add_tag("studio:sharp_cap");
    }
    Ok(())
}

struct Section {
    origin: Vec3,
    normal: Vec3,
    axes: [Vec3; 2],
    local: Vec<(f64, f64)>,
    points: Vec<Vec3>,
    clockwise: bool,
}

fn section(value: &Val, closed: bool, ctx: &str) -> Result<Section, String> {
    let Val::List(parts) = value else {
        return Err("loft: expected placed section".into());
    };
    let [pos, rotation, profile] = parts.as_slice() else {
        return Err("loft: expected (position, rotation, profile)".into());
    };
    let origin = pos.as_vec3(ctx)?;
    let angle = rotation.as_vec3(ctx)?;
    let local = profile.as_vec2_list(ctx)?;
    let bounded = |v: f64| v.abs() <= 1e6;
    // Two open segments form a single Grid quad before inset and solidify.
    let minimum = if closed { 3 } else { 2 };
    if !(minimum..=64).contains(&local.len())
        || ![origin.x, origin.y, origin.z, angle.x, angle.y, angle.z]
            .into_iter()
            .all(bounded)
        || !local.iter().all(|&(u, v)| bounded(u) && bounded(v))
    {
        return Err(format!(
            "loft: expected {minimum}..64 points and finite section values within ±1000000"
        ));
    }
    let clockwise = contour(&local, closed)?;
    // Compose Ry(yaw) Rx(pitch) Rz(roll) in the source Y-up frame.
    let rotate = |p: Vec3| {
        p.rotate_z(angle.z.to_radians())
            .rotate_x(angle.x.to_radians())
            .rotate_y(angle.y.to_radians())
    };
    let normal = rotate(Vec3::new(0., 0., 1.));
    let points = local
        .iter()
        .map(|&(u, v)| {
            let p = origin + rotate(Vec3::new(u, v, 0.));
            Vec3::new(p.x, p.z, p.y)
        })
        .collect();
    Ok(Section {
        origin,
        normal,
        axes: [rotate(Vec3::new(1., 0., 0.)), rotate(Vec3::new(0., 1., 0.))],
        local,
        points,
        clockwise,
    })
}

#[derive(Clone, Copy, PartialEq)]
enum CapMode {
    Open,
    Partition,
    Ngon,
    Fan,
}

fn cap(
    mesh: &mut PolyMesh,
    op: u32,
    section: &Section,
    start: usize,
    first: bool,
    mode: CapMode,
) -> Result<(), String> {
    let mut xy: Vec<_> = section.local.iter().map(|&(x, y)| [x, y]).collect();
    let n = xy.len();
    let mut vertices: Vec<_> = (start..start + n).collect();
    let cells = if mode == CapMode::Partition {
        sculta_core::studio_cap_indices(&xy)?
    } else {
        // A single face or a center fan is unambiguous only on a strictly
        // convex ring. The contour check already rejected crossings.
        let p = &section.local;
        let sign = if section.clockwise { -1. } else { 1. };
        if (0..n).any(|i| sign * turn(p[i], p[(i + 1) % n], p[(i + 2) % n]) <= 1e-14) {
            return Err("loft: explicit caps require strictly convex ends".into());
        }
        if mode == CapMode::Ngon {
            vec![(0..n).collect()]
        } else {
            let center = section
                .points
                .iter()
                .fold(Vec3::new(0., 0., 0.), |s, &q| s + q)
                / n as f64;
            vertices.push(mesh.add_vert(center));
            let uv = [0, 1].map(|k| xy.iter().map(|q| q[k]).sum::<f64>() / n as f64);
            xy.push(uv);
            (0..n).map(|i| vec![i, (i + 1) % n, n]).collect()
        }
    };
    for mut cell in cells {
        // The contour solver preserves source winding. The axis swap and
        // opposite end normals determine the final oriented corner order.
        if !(3..=if mode == CapMode::Ngon { n } else { 4 }).contains(&cell.len())
            || cell.iter().any(|&i| i >= xy.len())
        {
            return Err("loft: invalid cap partition".into());
        }
        if first == section.clockwise {
            cell[1..].reverse();
        }
        let ids: Vec<_> = cell.iter().map(|&i| vertices[i]).collect();
        let index = mesh.add_face(ids, op, Some("caps"));
        if mode != CapMode::Partition {
            mesh.faces[index].add_tag(if first { "bottom" } else { "top" });
        }
        mesh.faces[index].uvs = cell
            .into_iter()
            .map(|i| {
                let [u, v] = xy[i];
                [(if first { -u } else { u }) as f32, v as f32]
            })
            .collect();
    }
    Ok(())
}

struct Row {
    perimeter: Vec<f64>,
    distance: f64,
}

impl Row {
    fn new(profile: &[(f64, f64)], distance: f64) -> Self {
        let mut perimeter = vec![0.];
        for i in 0..profile.len() {
            let (x, y) = profile[i];
            let (u, v) = profile[(i + 1) % profile.len()];
            perimeter.push(perimeter[i] + (u - x).hypot(v - y));
        }
        Self {
            perimeter,
            distance,
        }
    }

    fn interpolate(a: &Section, b: &Section, t: f64, distance: f64) -> Result<Self, String> {
        // Positions interpolate in world space. U follows the local frame at
        // that station, V follows the centres, including across bent spans.
        let basis = [0, 1].map(|i| a.axes[i].lerp(b.axes[i], t).normalized());
        if basis.iter().any(|axis| axis.len_sq() < 0.5) {
            return Err("loft: undefined intermediate frame".into());
        }
        let origin = a.origin.lerp(b.origin, t);
        let profile: Vec<_> = a
            .points
            .iter()
            .zip(&b.points)
            .map(|(&x, &y)| {
                let p = x.lerp(y, t);
                let d = Vec3::new(p.x, p.z, p.y) - origin;
                (d.dot(basis[0]), d.dot(basis[1]))
            })
            .collect();
        Ok(Self::new(&profile, distance))
    }
}

fn strip(
    mesh: &mut PolyMesh,
    op: u32,
    from: &Row,
    to: &Row,
    closed: bool,
    reverse: bool,
    preserve_quads: bool,
) -> Result<(), String> {
    let n = from.perimeter.len() - 1;
    let start = mesh.verts.len() - 2 * n;
    for i in 0..if closed { n } else { n - 1 } {
        let j = (i + 1) % n;
        let ids = [start + i, start + j, start + n + j, start + n + i];
        let [a, b, c, d] = ids.map(|id| mesh.verts[id]);
        // Keep the terminal UV at the perimeter even on the wrap edge.
        let uv = [
            [from.perimeter[i] as f32, from.distance as f32],
            [from.perimeter[i + 1] as f32, from.distance as f32],
            [to.perimeter[i + 1] as f32, to.distance as f32],
            [to.perimeter[i] as f32, to.distance as f32],
        ];
        if uv[1][0] <= uv[0][0] || uv[2][0] <= uv[3][0] || uv[2][1] <= uv[1][1] {
            return Err("loft: strip UV collapsed at Studio precision".into());
        }
        let normal = (b - a).cross(c - a);
        let other = (c - a).cross(d - a);
        if normal.len_sq() < 1e-28 || other.len_sq() < 1e-28 || normal.dot(other) <= 0. {
            return Err("loft: collapsed or folded strip".into());
        }
        // Sweeps keep one face per pair of adjacent samples. Both possible
        // triangulations must agree on winding when an exporter picks a diagonal.
        if preserve_quads {
            let plane = normal + other;
            let left = (b - a).cross(d - a);
            let right = (c - b).cross(d - b);
            if left.len_sq() < 1e-28
                || right.len_sq() < 1e-28
                || left.dot(right) <= 0.
                || left.dot(plane) <= 0.
                || right.dot(plane) <= 0.
            {
                return Err("loft: invalid alternate strip diagonal".into());
            }
        }
        if preserve_quads || normal.normalized().dot(d - a).abs() <= 1e-5 {
            push_face(mesh, op, ids, uv, reverse, "side");
        } else {
            for tri in [[0, 1, 2], [0, 2, 3]] {
                push_face(
                    mesh,
                    op,
                    tri.map(|k| ids[k]),
                    tri.map(|k| uv[k]),
                    reverse,
                    "side",
                );
            }
        }
    }
    Ok(())
}

// Reject a pinch between stations, even if no sampled ring falls on it.
// Projecting the signed area onto the bisector gives a quadratic in t.
fn check_span(a: &Section, b: &Section) -> Result<(), String> {
    let axis = a.normal + b.normal;
    let axis = Vec3::new(axis.x, axis.z, axis.y) * if a.clockwise { 1. } else { -1. };
    let area = |t| {
        let at = |i: usize| a.points[i].lerp(b.points[i], t);
        let origin = at(0);
        (1..a.points.len() - 1)
            .map(|i| (at(i) - origin).cross(at(i + 1) - origin).dot(axis))
            .sum::<f64>()
    };
    let (start, mid, end) = (area(0.), area(0.5), area(1.));
    let quadratic = 2. * (start + end - 2. * mid);
    if quadratic > 0. {
        let t = (quadratic + start - end) / (2. * quadratic);
        if (0.0..1.0).contains(&t) && area(t) <= 1e-14 {
            return Err("loft: section winding reverses within span".into());
        }
    }
    Ok(())
}

pub(super) fn loft(
    pos: &[Val],
    kw: &KwArgs,
    op: u32,
    ctx: &str,
) -> Result<PolyMesh, String> {
    if kw.contains_key("rim") {
        if !pos.is_empty() || kw.keys().any(|k| !RIM_KEYS.contains(&k)) {
            return Err("loft: rim cannot mix with placed or standard loft options".into());
        }
        return rim(kw, op, ctx);
    }
    if !pos.is_empty() || kw.keys().any(|k| !KEYS.contains(&k)) {
        return Err("loft: placed sections cannot mix with standard loft options".into());
    }
    let flag = |name| match kw.get(name) {
        Some(Val::Bool(v)) => Ok(*v),
        _ => Err(format!("loft: expected explicit boolean {name}")),
    };
    let closed = flag("closed")?;
    let caps = flag("caps")?;
    let preserve_quads = kw.contains_key("preserve_quads") && flag("preserve_quads")?;
    if caps && !closed {
        return Err("loft: end caps require a closed profile".into());
    }
    let mode = match kw.get("cap_mode") {
        None if !caps => CapMode::Open,
        None => CapMode::Partition,
        Some(Val::Str(s)) if caps && s == "ngon" => CapMode::Ngon,
        Some(Val::Str(s)) if caps && s == "fan" => CapMode::Fan,
        _ => return Err("loft: cap_mode requires capped closed sections and ngon or fan".into()),
    };
    let number = |name| kw.get(name).map(|v| v.as_num(ctx)).unwrap_or(Ok(0.));
    let minimum = number("min_segments")?;
    let limit = number("max_edge")?;
    if !(0.0..=512.0).contains(&minimum)
        || minimum.fract() != 0.
        || (limit != 0. && !(0.05..=100.).contains(&limit))
    {
        return Err(
            "loft: expected integer min_segments 0..512 and max_edge 0 or 0.05..100 m".into(),
        );
    }
    let Some(Val::List(items)) = kw.get("placed") else {
        return Err("loft: expected placed sections".into());
    };
    if !(2..=32).contains(&items.len()) {
        return Err("loft: expected 2..32 sections".into());
    }
    let sections = items
        .iter()
        .map(|v| section(v, closed, ctx))
        .collect::<Result<Vec<_>, _>>()?;
    // A nonplanar quad can be triangulated along a different diagonal by
    // the exporter. Keep the original intersection and precision checks
    // on the split representation as well as validating the retained faces.
    if preserve_quads {
        placed(&sections, op, closed, mode, minimum, limit, false)?;
    }
    placed(&sections, op, closed, mode, minimum, limit, preserve_quads)
}

fn placed(
    sections: &[Section],
    op: u32,
    closed: bool,
    mode: CapMode,
    minimum: f64,
    limit: f64,
    preserve_quads: bool,
) -> Result<PolyMesh, String> {
    let first = &sections[0];
    let n = first.points.len();
    let mut mesh = PolyMesh::new();
    mesh.smooth_angle_deg = None;
    mesh.verts.extend_from_slice(&first.points);
    let mut row = Row::new(&first.local, 0.);
    for pair in sections.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        let delta = b.origin - a.origin;
        if b.points.len() != n
            || b.clockwise != first.clockwise
            || delta.dot(a.normal) <= 1e-6
            || delta.dot(b.normal) <= 1e-6
        {
            return Err(
                "loft: match point counts and winding and advance along both normals".into(),
            );
        }
        // Generator segment counts use single precision throughout. In
        // particular (0.4 - 0.1) / 0.1 must not create a fourth strip.
        let length = a
            .points
            .iter()
            .zip(&b.points)
            .map(|(&x, &y)| {
                let dx = y.x as f32 - x.x as f32;
                let dy = y.y as f32 - x.y as f32;
                let dz = y.z as f32 - x.z as f32;
                (dx * dx + dy * dy + dz * dz).sqrt()
            })
            .fold(0., f32::max);
        if closed {
            check_span(a, b)?;
        }
        let required = if limit > 0. {
            (length / limit as f32).ceil() as f64
        } else {
            1.
        };
        let steps = required.max(minimum).max(1.);
        if steps > 512. || mesh.verts.len() / n + steps as usize > 1024 {
            return Err("loft: exceeds 512 steps per span or 1024 sections".into());
        }
        let distance = row.distance;
        for k in 1..=steps as usize {
            for (&x, &y) in a.points.iter().zip(&b.points) {
                mesh.verts.push(if k == steps as usize {
                    y
                } else {
                    x.lerp(y, k as f64 / steps)
                });
            }
            // Swapping the Y and Z axes reverses handedness exactly once.
            let t = k as f64 / steps;
            let at = distance + delta.len() * t;
            let next = if k == steps as usize {
                Row::new(&b.local, at)
            } else {
                Row::interpolate(a, b, t, at)?
            };
            strip(
                &mut mesh,
                op,
                &row,
                &next,
                closed,
                !first.clockwise,
                preserve_quads,
            )?;
            row = next;
        }
    }
    let caps = mode != CapMode::Open;
    if caps {
        let end = mesh.verts.len() - n;
        cap(&mut mesh, op, first, 0, true, mode)?;
        cap(&mut mesh, op, sections.last().unwrap(), end, false, mode)?;
    }
    finish(mesh, caps, 1)
}

// A single uninterrupted rim on a complete directed cyclic plan. The
// caller supplies the footprint, with all outgoing edges in source order.
// Only adjacent profile points create faces, never a back wall or end caps.
fn rim(kw: &KwArgs, op: u32, ctx: &str) -> Result<PolyMesh, String> {
    let list = |name| {
        kw.get(name)
            .ok_or_else(|| format!("loft: missing {name}"))?
            .as_vec2_list(ctx)
    };
    let number = |name, default| kw.get(name).map(|v| v.as_num(ctx)).unwrap_or(Ok(default));
    let path = list("path")?;
    let mode = number("cut_mode", 0.)?;
    let shared = number("shared_reach", 0.)?;
    let limit = number("max_edge", 4.)?;
    let scale = number("uv_scale", 1.)?;
    if (mode != 0. && mode != 1.)
        || !(0.5..=4.).contains(&limit)
        || !(0.0..=2.).contains(&shared)
        || !(scale > 0. && scale <= 1000.)
    {
        return Err("rim: cut_mode 0 or 1, max_edge 0.5..4 m, shared_reach 0..2 m and uv_scale in (0,1000] required".into());
    }
    // Two bands share a row only when both builders would choose the same
    // cuts. Never bridge separated ends or infer an approximate weld.
    let (profile, seam) = match kw.get("rim") {
        Some(Val::List(pair))
            if pair.len() == 2
                && matches!(&pair[0], Val::List(p) if matches!(p.first(), Some(Val::List(_)))) =>
        {
            let mut first = pair[0].as_vec2_list(ctx)?;
            let second = pair[1].as_vec2_list(ctx)?;
            if mode != 0.
                || first.len() < 3
                || second.len() < 3
                || first.last() != second.first()
                || first.iter().chain(&second).any(|p| p.0.abs() > shared)
            {
                return Err("rim: need adjacent profiles with a common Shared Even reach".into());
            }
            let seam = first.len() - 1;
            first.extend_from_slice(&second[1..]);
            (first, Some(seam))
        }
        _ => (list("rim")?, None),
    };
    // One uninterrupted jamb on either side of a street door. The front
    // returns stop at the first contact with the wall, above the ground.
    let mut doors = std::collections::HashMap::new();
    let n = profile.len();
    let m = path.len();
    if let Some(value) = kw.get("openings") {
        let Val::List(entries) = value else {
            return Err("rim: expected opening intervals".into());
        };
        if mode != 1.
            || seam.is_some()
            || n != 4
            || entries.is_empty()
            || entries.len() > m
            || profile[0].1 != 0.
            || profile[0].0 <= 0.
            || profile[1].0 <= 0.
            || profile[2].0 != 0.
            || profile[3].0 != 0.
            || profile.windows(2).any(|p| p[0].1 >= p[1].1)
        {
            return Err("rim: unsupported street profile or cut mode".into());
        }
        for item in entries {
            let q = item.as_vec3(ctx)?;
            if !(0. ..m as f64).contains(&q.x)
                || q.x.fract() != 0.
                || !(q.y > 0. && q.y < q.z)
                || doors.insert(q.x as usize, (q.y, q.z)).is_some()
            {
                return Err("rim: expected one ordered opening per directed edge".into());
            }
        }
    }
    Rim {
        path,
        profile,
        seam,
        mode,
        shared,
        limit,
        scale,
        doors,
    }
    .build(op)
}
