//! Native side of Studio's geometry-only replacement, inside the Pipe transaction.
//! The live part owns its render metadata, slots, face attributes and lineage.
//! Studio owns the incoming polygon soup and its separate delivery material graph.

use sculta_core::math::Vec3;
use sculta_core::{Face, Material, PolyMesh, Scene};
use std::collections::{HashMap, HashSet};

// Studio reads the six-decimal native OBJ as doubles, then stores float32 points.
// Reproduce that exact boundary rather than merging nearby, distinct corners.
fn studio_point(point: [f64; 3]) -> [f32; 3] {
    sculta_core::quad_ring::obj_position(Vec3::from_array(point)).map(|x| x as f32)
}

fn key(point: [f32; 3]) -> [u32; 3] {
    point.map(|x| if x == 0.0 { 0 } else { x.to_bits() })
}

use sculta_core::spatial::ordered_sources as ordered_points;

// A reindexed translation can share an affine fit with a different point
// permutation. Require a complete bijection and all directed faces before
// allowing the translated point set to override positional coincidences.
fn translated_points(
    old: &PolyMesh,
    new: &PolyMesh,
    points: &[[f32; 3]],
) -> Option<Vec<usize>> {
    let source: Vec<_> = points.iter().map(|p| p.map(f64::from)).collect();
    let target: Vec<_> = new.verts.iter().map(|p| p.to_f32_array().map(f64::from)).collect();
    let src: Vec<_> = old.faces.iter().map(|f| f.verts.as_slice()).collect();
    let dst: Vec<_> = new.faces.iter().map(|f| f.verts.as_slice()).collect();
    sculta_core::spatial::translated_sources(&source, &target, &src, &dst, 2e-6)
}

use sculta_core::spatial::{ChartIndex, FaceCoverage};

// Corner containment implies containment of every child edge only for a
// convex planar parent. For other polygons require a single native triangle
// covering the complete child, so an edge cannot bridge a notch or a fold.
fn convex_plane(mesh: &PolyMesh, face: &Face, normal: Vec3) -> bool {
    convex_plane_at_precision(mesh, face, normal, 0.0)
}

fn convex_plane_at_precision(mesh: &PolyMesh, face: &Face, normal: Vec3, sample_eps: f64) -> bool {
    let points: Vec<_> = face.verts.iter().map(|&v| mesh.verts[v]).collect();
    sculta_core::boundary::PackingError::convex_domain(&points, normal, sample_eps)
}

#[derive(Default)]
struct SplitReport {
    children: usize,
    parents: usize,
    ambiguous: usize,
    limited: bool,
    invalid_surfaces: usize,
}

// Exact ordered Level 1 corners share the inverse's four-donor chart.
// Barycentric projection onto one triangle loses the opposite UV at the centre.
fn quarter<const N: usize>(values: [[f32; N]; 4], i: usize) -> [[f32; N]; 4] {
    sculta_core::quad_refine::incoming_first(sculta_core::quad_refine::quad_charts(values)[i])
}

fn transfer_children(
    old: &PolyMesh,
    studio: &[[f32; 3]],
    new: &mut PolyMesh,
    pending: &mut Vec<usize>,
    retained: &[bool],
) -> SplitReport {
    let mut report = SplitReport::default();
    if pending.is_empty() || retained.iter().all(|&b| b) {
        return report;
    }
    let points: Vec<_> = studio
        .iter()
        .map(|p| Vec3::from_array(p.map(f64::from)))
        .collect();
    let Ok(mut charts) = ChartIndex::new(old, &points, retained, 96_000_000, 8_000_000) else {
        report.limited = true;
        return report;
    };
    let mut donated = vec![false; old.faces.len()];
    pending.retain(|&j| {
        if report.limited {
            return true;
        }
        let child: Vec<_> = new.faces[j].verts.iter().map(|&v| new.verts[v]).collect();
        let (i, mapped, on_surface) = match charts.find(&child, new.face_normal(j)) {
            FaceCoverage::Unique { polygon, samples, on_surface } => (polygon, samples, on_surface),
            FaceCoverage::Conflict => { report.ambiguous += 1; return true; }
            FaceCoverage::Exhausted => { report.limited = true; return true; }
            FaceCoverage::Missing => return true,
        };
        let source = &old.faces[i];
        let valid = |count: usize| count == 0 || count == source.verts.len();
        if !valid(source.uvs.len()) || !valid(source.colors.len()) {
            return true;
        }
        let level_one = new.faces.len() == 24 && new.verts.len() == 26;
        let face = &mut new.faces[j];
        // Keep the freshly allocated lineage, never copy a parent's id to siblings.
        face.mat_id = source.mat_id;
        face.tags.clone_from(&source.tags);
        face.op_id = source.op_id;
        let quarter_panel = old.verts.len() == 8 && old.faces.len() == 6 && level_one
            && j / 4 == i && source.uvs.len() == 4 && child.len() == 4
            && quarter(std::array::from_fn(|k| studio[source.verts[k]]), j % 4)
                == std::array::from_fn(|k| child[k].to_f32_array());
        if quarter_panel {
            face.uvs = quarter(std::array::from_fn(|k| source.uvs[k]), j % 4).into_iter().collect();
        } else if !source.uvs.is_empty() {
            face.uvs = mapped.iter().map(|s| s.evaluate(&source.uvs)).collect();
        }
        if quarter_panel && source.colors.len() == 4 {
            face.colors = quarter(std::array::from_fn(|k| source.colors[k]), j % 4).into_iter().collect();
        } else if !source.colors.is_empty() {
            face.colors = mapped
                .iter()
                .map(|s| s.evaluate(&source.colors))
                .collect();
        }
        if let Some(surface) = source.surface {
            if on_surface {
                face.surface = Some(surface);
            } else {
                report.invalid_surfaces += 1;
            }
        }
        donated[i] = true;
        report.children += 1;
        false
    });
    report.parents = donated.into_iter().filter(|&b| b).count();
    report
}

// A closed Level 1 box has one independent chart per original panel.
// Reconstruct all four children before assigning any corner. Equal UVs
// across a geometric seam never establish point or face correspondence.
fn recover_box_panels(old: &PolyMesh, new: &mut PolyMesh, pairs: &[Option<usize>],
                      points: &[[f32; 3]]) -> Option<()> {
    let anchored = old.anchor_loops().ok()?;
    let old = &anchored;
    let anchors = pairs.iter().copied().collect::<Option<Vec<_>>>()?;
    let mut used: HashSet<_> = anchors.iter().copied().collect();
    if used.len() != 8 || (0..3).any(|axis| {
        anchors.iter().map(|&v| key(points[v])[axis]).collect::<HashSet<_>>().len() != 2
    }) {
        return None;
    }
    let mut midpoints = HashMap::new();
    let mut edges = HashSet::new();
    let mut charts = Vec::new();
    for (f, panel) in new.faces.iter().enumerate() {
        let group = &old.faces[4*f..4*f+4];
        let first = &group[0];
        if panel.verts.len() != 4 || !panel.uvs.is_empty() || !panel.colors.is_empty()
            || panel.surface.is_some() || group.iter().any(|q| {
                q.verts.len() != 4 || q.uvs.len() != 4 || q.colors.len() != first.colors.len()
                    || !matches!(q.colors.len(), 0 | 4)
                    || q.colors.iter().flatten().any(|x| !(0.0..=1.0).contains(x))
                    || q.surface.is_some() || q.tags != first.tags || q.mat_id != first.mat_id
                    || q.op_id != first.op_id || q.uvs.iter().flatten().any(|x| !x.is_finite())
            }) {
            return None;
        }
        let centre = first.verts[2];
        let ids: [usize; 4] = std::array::from_fn(|i| anchors[panel.verts[i]]);
        let uv: [[f32; 2]; 4] = std::array::from_fn(|i| group[i].uvs[0]);
        let avg = |x: f32, y: f32| ((x as f64 + y as f64) * 0.5) as f32;
        let mean = |v: [f32; 4]| (v.into_iter().map(f64::from).sum::<f64>() * 0.25) as f32;
        // Anchor positions came from the Studio import. Derived stations were
        // written as binary f32, before Studio rounded its display mesh to 1 µm.
        if !used.insert(centre) || ids.into_iter().collect::<HashSet<_>>().len() != 4
            || old.verts[centre].to_f32_array() != std::array::from_fn(|k| mean(ids.map(|i| points[i][k]))) {
            return None;
        }
        for i in 0..4 {
            let j = (i + 1) % 4;
            let prev = (i + 3) % 4;
            let (a, b) = (ids[i], ids[j]);
            let mid = group[i].verts[1];
            let edge = (a.min(b), a.max(b));
            if !edges.insert((a, b)) || (0..3).filter(|&k| points[a][k] != points[b][k]).count() != 1
                || old.verts[mid].to_f32_array() != std::array::from_fn(|k| avg(points[a][k], points[b][k]))
                || group[i].verts.as_slice() != [a, mid, centre, group[prev].verts[1]] {
                return None;
            }
            match midpoints.insert(edge, mid) {
                Some(other) if other != mid => return None,
                None if !used.insert(mid) => return None,
                _ => {}
            }
            let expected = sculta_core::quad_refine::anchor_first(quarter(uv, i));
            if group[i].uvs.iter().zip(expected).any(|(x, y)| x.map(f32::to_bits) != y.map(f32::to_bits)) {
                return None;
            }
        }
        if !first.colors.is_empty() {
            let rgba = std::array::from_fn(|i| group[i].colors[0]);
            for (i, q) in group.iter().enumerate() {
                if q.colors.iter().zip(sculta_core::quad_refine::anchor_first(quarter(rgba, i))).any(|(x, y)| x.map(f32::to_bits) != y.map(f32::to_bits)) {
                    return None;
                }
            }
        }
        charts.push(uv);
    }
    if used.len() != 26 || midpoints.len() != 12 || edges.iter().any(|&(a, b)| !edges.contains(&(b, a))) {
        return None;
    }
    for ((panel, uv), group) in new.faces.iter_mut().zip(charts).zip(old.faces.chunks_exact(4)) {
        panel.tags.clone_from(&group[0].tags);
        panel.mat_id = group[0].mat_id;
        panel.op_id = group[0].op_id;
        panel.uvs = uv.into_iter().collect();
        panel.colors = group.iter().filter_map(|q| q.colors.first().copied()).collect();
    }
    Some(())
}

// A reroute can span several non-coplanar donors. Prove a single oriented
// disk with unchanged boundary vertices and a continuous chart before moving
// any corner. Keep fresh face lineages and never bridge a material or UV seam.
fn disk(loops: &[Vec<usize>]) -> Option<HashSet<(usize, usize)>> {
    let mut edges = HashSet::new();
    let mut vertices = HashSet::new();
    for row in loops {
        if !(3..=4).contains(&row.len()) {
            return None;
        }
        for (&a, &b) in row.iter().zip(row.iter().cycle().skip(1)) {
            if a == b || !edges.insert((a, b)) {
                return None;
            }
            vertices.insert(a);
        }
    }
    let rim: HashSet<_> = edges.iter().copied().filter(|&(a, b)| !edges.contains(&(b, a))).collect();
    if rim.len() != vertices.len() || edges.len() != rim.len() + 2 * (loops.len() - 1) {
        return None;
    }
    let next: HashMap<_, _> = rim.iter().copied().collect();
    let start = *vertices.iter().next()?;
    let mut at = start;
    while vertices.remove(&at) {
        at = *next.get(&at)?;
    }
    (at == start && vertices.is_empty()).then_some(rim)
}

// A linear box cut can be dissolved without discarding the two collinear
// corners. Prove the original directed rim, then the same affine chart on
// both halves. This is not a general n-gon reroute.
fn half_panel<const N: usize>(rim: &[[f32; N]; 6], start: usize) -> bool {
    let at = |i: usize, k: usize| rim[(start + i) % 6][k] as f64;
    (0..N).all(|k| {
        2.0 * at(1, k) == at(0, k) + at(2, k)
            && 2.0 * at(4, k) == at(3, k) + at(5, k)
            && at(0, k) + at(3, k) == at(2, k) + at(5, k)
    }) && (0..N).any(|i| (i + 1..N).any(|j| {
        let u = |k| at(2, k) - at(0, k);
        let v = |k| at(5, k) - at(0, k);
        (u(i) * v(j) - u(j) * v(i)).abs() > 1e-12
    }))
}

fn reroute(old: &PolyMesh, new: &mut PolyMesh, pending: &[usize], retained: &[bool],
           pairs: &[Option<usize>], points: &[[f32; 3]]) -> Option<()> {
    if pending.is_empty() || pending.len() > 64 || old.verts.len() != new.verts.len() {
        return None;
    }
    let donors: Vec<_> = old.faces.iter().zip(retained).filter_map(|(f, &keep)| (!keep).then_some(f)).collect();
    let first = *donors.first()?;
    if !(2..=64).contains(&donors.len()) {
        return None;
    }
    if pairs.iter().copied().flatten().collect::<HashSet<_>>().len() != old.verts.len()
        || pending.iter().any(|&j| {
            let face = &new.faces[j];
            !face.uvs.is_empty() || !face.colors.is_empty() || face.surface.is_some()
        }) {
        return None;
    }
    let mut corners = HashMap::new();
    for face in &donors {
        if face.surface.is_some() || face.tags != first.tags || face.mat_id != first.mat_id
            || face.op_id != first.op_id || face.uvs.is_empty() != first.uvs.is_empty()
            || face.colors.is_empty() != first.colors.is_empty()
            || (!face.uvs.is_empty() && face.uvs.len() != face.verts.len())
            || (!face.colors.is_empty() && face.colors.len() != face.verts.len()) {
            return None;
        }
        for (k, &v) in face.verts.iter().enumerate() {
            let value = (face.uvs.get(k).copied(), face.colors.get(k).copied());
            if corners.insert(v, value).is_some_and(|prior| prior != value) {
                return None;
            }
        }
    }
    let before: Vec<_> = donors.iter().map(|f| f.verts.to_vec()).collect();
    let after: Vec<Vec<_>> = pending.iter().map(|&j| new.faces[j].verts.iter().map(|&v| {
        let i = pairs[v]?;
        (new.verts[v].to_f32_array() == points[i]).then_some(i)
    }).collect()).collect::<Option<_>>()?;
    let rim = disk(&before)?;
    if after.len() == 1 && after[0].len() == 6 {
        let row = &after[0];
        if before.len() != 2 || before.iter().any(|q| q.len() != 4)
            || first.uvs.is_empty() || !first.colors.is_empty()
            || row.iter().copied().collect::<HashSet<_>>().len() != 6
            || !(0..6).all(|k| rim.contains(&(row[k], row[(k + 1) % 6]))) {
            return None;
        }
        let xyz = std::array::from_fn(|i| points[row[i]]);
        let mut uv = [[0.0; 2]; 6];
        for (i, v) in row.iter().enumerate() {
            uv[i] = corners.get(v)?.0?;
        }
        if !(0..3).any(|i| {
            let a = row[i + 1];
            let b = row[i + 4];
            before.iter().all(|q| q.contains(&a) && q.contains(&b))
                && half_panel(&xyz, i) && half_panel(&uv, i)
        }) {
            return None;
        }
    } else if rim != disk(&after)? {
        return None;
    }
    for (&j, row) in pending.iter().zip(after) {
        let face = &mut new.faces[j];
        face.mat_id = first.mat_id;
        face.tags.clone_from(&first.tags);
        face.op_id = first.op_id;
        face.uvs = row.iter().filter_map(|v| corners[v].0).collect();
        face.colors = row.iter().filter_map(|v| corners[v].1).collect();
    }
    Some(())
}

/// A v1 Mirror retains the first corner of every reflected face. Stock
/// mirror_mesh reverses the complete loop, including its corner channels.
pub(super) fn mirror_pair(
    scene: &Scene,
    name: &str,
    replacement: PolyMesh,
) -> Result<PolyMesh, String> {
    let fail = "Studio Mirror requires one separated positive-X solid";
    let part = scene.get_part(name).map_err(|e| e.to_string())?;
    let old = part.as_ref();
    if old.verts.len() > 10000 || old.faces.len() > 10000 || old.render_meta.is_some()
        || old.placement_count > 1 || old.verts.iter().any(|v| !v.is_finite() || studio_point(v.to_array())[0] <= 0.0)
    {
        return Err(fail.into());
    }
    let inv = sculta_core::MeshInvariants::compute(old);
    if !inv.is_valid_solid() || inv.components != 1 || inv.degenerate_faces != 0
        || old.verts.iter().map(|p| key(studio_point(p.to_array()))).collect::<HashSet<_>>().len() != old.verts.len()
    {
        return Err(fail.into());
    }
    let mut other = sculta_core::ops::mirror_mesh(old, 'x', false, 0)?;
    for (face, source) in other.faces.iter_mut().zip(&old.faces) {
        let n = source.verts.len();
        if n < 3 || face.verts.len() != n || face.surface.is_some() != source.surface.is_some()
            || (!face.uvs.is_empty() && face.uvs.len() != n)
            || (!face.colors.is_empty() && face.colors.len() != n)
        {
            return Err(fail.into());
        }
        face.verts.rotate_right(1);
        if !face.uvs.is_empty() {
            face.uvs.rotate_right(1);
        }
        if !face.colors.is_empty() {
            face.colors.rotate_right(1);
        }
    }
    let mut pair = old.clone();
    pair.append_mesh(&other);
    let ids = ordered_points(&pair, &replacement).ok_or(fail)?;
    if replacement.verts.iter().zip(ids).any(|(p, i)| {
        studio_point(pair.verts[i].to_array()) != p.to_f32_array()
    }) {
        return Err(fail.into());
    }
    // Only a proven, strictly separated pair carries this placement intent.
    pair.placement_count = 2;
    Ok(pair)
}

/// Keep Sculta's native placement intent, surfaces, tags and lineage. The
/// Studio payload is a witness, never a source of native material metadata.
pub(super) fn array_copies(
    scene: &Scene,
    name: &str,
    replacement: PolyMesh,
    step: &str,
) -> Result<PolyMesh, String> {
    let fail = "Studio Array needs an ordered separated copies on X";
    let (step, count) = match step.strip_suffix(":3") {
        Some(value) => (value, 3),
        None => (step, 2),
    };
    let x = step.parse::<f64>().map_err(|_| fail)?;
    let part = scene.get_part(name).map_err(|e| e.to_string())?;
    let old = part.as_ref();
    let n = replacement.verts.len() / count;
    let m = replacement.faces.len() / count;
    if !(0.0..=100.0).contains(&x) || n == 0 || m == 0 || n > 20000 / count || m > 20000 / count
        || old.render_meta.is_some() || replacement.verts.len() != count * n
        || replacement.faces.len() != count * m
    {
        return Err(fail.into());
    }
    let revise = old.verts.len() == count * n && old.faces.len() == count * m;
    let mut base = old.clone();
    if revise {
        // A revision keeps the original fixed count and each copy's lineage.
        let dx = old.verts[n].x - old.verts[0].x;
        if old.placement_count != count || old.surfaces.len() % count != 0 {
            return Err(fail.into());
        }
        for k in 1..count {
            if old.faces[..m].iter().zip(&old.faces[k * m..]).any(|(a, b)| {
                a.verts.iter().map(|v| *v + k * n).ne(b.verts.iter().copied())
                    || a.tags != b.tags || a.mat_id != b.mat_id
            }) || old.verts[..n].iter().zip(&old.verts[k * n..]).any(|(a, b)| {
                a.y != b.y || a.z != b.z || (b.x - a.x - k as f64 * dx).abs() > 1e-10
            }) {
                return Err(fail.into());
            }
        }
        base.verts.truncate(n);
        base.faces.truncate(m);
        base.surfaces.truncate(old.surfaces.len() / count);
        base.placement_count = 1;
        if dx <= base.aabb().size().x {
            return Err(fail.into());
        }
    }
    if base.verts.len() != n || base.faces.len() != m || base.placement_count > 1
        || x <= base.aabb().size().x || base.faces.iter().any(|f| f.verts.iter().any(|&v| v >= n))
    {
        return Err(fail.into());
    }
    let mut pair = sculta_core::ops::array_linear_bounded(
        &base, count, Vec3::new(x, 0.0, 0.0), false, 20000, 0,
    )?;
    let ids = ordered_points(&pair, &replacement).ok_or(fail)?;
    if replacement.verts.iter().zip(ids).any(|(p, i)| {
        studio_point(pair.verts[i].to_array()) != p.to_f32_array()
    }) {
        return Err(fail.into());
    }
    if revise {
        for (face, prior) in pair.faces[m..].iter_mut().zip(&old.faces[m..]) {
            face.lineage = prior.lineage;
        }
    }
    Ok(pair)
}

// A fresh projection may replace a loft's UVs, but never its native
// geometry, ancestry or face metadata. SPI1 renumbers in first-use order.
/// Read the operand without undoing any edits on the live scene. The caller
/// supplies the complete ordered operand, never just a history offset.
pub(super) fn bevel_base(
    scene: &Scene,
    name: &str,
    operand: PolyMesh,
    depth: &str,
) -> Result<PolyMesh, String> {
    let fail = "Bevel operand does not match the retained history";
    let count = depth.parse::<usize>().map_err(|_| fail)?;
    if !(1..=64).contains(&count) {
        return Err(fail.into());
    }
    let current = scene.get_part(name).map_err(|e| e.to_string())?;
    let mut previous = scene.clone();
    for _ in 0..count {
        previous.undo().map_err(|_| fail)?;
    }
    let source = previous.get_part(name).map_err(|_| fail)?.as_ref();
    let ids = ordered_points(source, &operand).ok_or(fail)?;
    if current.faces.len() < source.faces.len()
        || current.faces[source.faces.len()..].iter().any(|f| {
            !f.has_tag("bevel") && !f.has_tag("bevel_corner")
        })
        || current.faces.iter().zip(&source.faces).any(|(a, b)| {
            a.mat_id != b.mat_id || a.tags != b.tags || a.op_id != b.op_id
        })
        || operand.verts.iter().zip(ids).any(|(p, i)| {
            p.to_f32_array() != studio_point(source.verts[i].to_array())
        })
    {
        return Err(fail.into());
    }
    Ok(source.clone())
}

pub(super) fn project_uv(
    scene: &Scene,
    name: &str,
    projection: PolyMesh,
) -> Result<PolyMesh, String> {
    let source = scene.get_part(name).map_err(|e| e.to_string())?;
    let old = source.as_ref();
    sculta_core::uv::layout::with_corner_uv(old, projection)
}

pub(super) fn transfer(
    scene: &mut Scene,
    name: &str,
    replacement: PolyMesh,
) -> Result<PolyMesh, String> {
    transfer_chamfer(scene, name, replacement, None)
}

pub(super) fn transfer_chamfer(
    scene: &mut Scene, name: &str, mut replacement: PolyMesh, proof: Option<&str>,
) -> Result<PolyMesh, String> {
    let previous = scene.get_part(name).map_err(|e| e.to_string())?.clone();
    let old = previous.as_ref();
    let replay = if let Some(spec) = proof {
        if let Some(grid) = spec.strip_prefix("vp:") {
            return studio_band_attributes::vertex_grid(old, &replacement, grid)
                .ok_or_else(|| "Vertex grid differs from verified replay".to_string());
        }
        Some(studio_band_attributes::prove_chamfer(old, &replacement, spec)
            .ok_or("Chamfer differs from verified replay")?)
    } else { None };
    let points: Vec<_> = old
        .verts
        .iter()
        .map(|p| studio_point(p.to_array()))
        .collect();
    let ordered = ordered_points(old, &replacement);
    if let Some(ids) = &ordered {
        if replacement
            .verts
            .iter()
            .zip(ids)
            .all(|(p, &i)| p.to_f32_array() == points[i])
        {
            // Preserve full precision, vertex order, analytic surfaces and certificates.
            return Ok(old.clone());
        }
        // The fit accounts for six decimal places and float32 storage at both ends.
        if let Some((scale, offset)) = sculta_core::spatial::resize_fit(
            old, &replacement, ids, 1e-6, 2.0 * f64::from(f32::EPSILON),
        ) {
            let mut result = old.clone();
            result.scale(scale);
            result.translate(offset);
            // Keep the requested positions exactly. The fit only carries metadata.
            for (&i, &p) in ids.iter().zip(&replacement.verts) {
                result.verts[i] = p;
            }
            let cleared = old
                .faces
                .iter()
                .zip(&result.faces)
                .filter(|(a, b)| a.surface.is_some() && b.surface.is_none())
                .count();
            if cleared > 0 {
                scene.push_warning(format!(
                    "Studio attributes '{name}': cleared {cleared} analytic face references incompatible with scale"
                ));
            }
            return Ok(result);
        }
    }

    if proof.is_none() {
        if let Some(panel) = sculta_core::box_grid::shifted_panel_or_edge(old, &replacement, &points)
            .or_else(|| sculta_core::box_grid::shifted_recess(old, &replacement, &points))
            .or_else(|| sculta_core::box_grid::shifted_diagonal(old, &replacement, &points))
            .or_else(|| shifted_placements(old, &replacement, &points))
        {
            return Ok(panel);
        }
    }

    let mut positions = HashMap::with_capacity(points.len());
    for (i, &p) in points.iter().enumerate() {
        positions
            .entry(key(p))
            .and_modify(|v| *v = None)
            .or_insert(Some(i));
    }
    let mut pairs: Vec<_> = replacement
        .verts
        .iter()
        .map(|p| positions.get(&key(p.to_f32_array())).copied().flatten())
        .collect();
    if let Some(ids) = translated_points(old, &replacement, &points) {
        pairs = ids.into_iter().map(Some).collect();
    } else if let Some(ids) = ordered {
        // A reordering of symmetric geometry can have identical connectivity.
        // Never override a surviving point that contradicts the ordered mapping.
        if pairs
            .iter()
            .zip(&ids)
            .all(|(&found, &i)| found.is_none_or(|j| i == j))
        {
            pairs = ids.into_iter().map(Some).collect();
        }
    }

    if old.verts.len() == replacement.verts.len() && old.faces.len() == replacement.faces.len()
        && pairs.iter().any(Option::is_none)
    {
        let src: Vec<_> = old.faces.iter().map(|f| f.verts.as_slice()).collect();
        let dst: Vec<_> = replacement.faces.iter().map(|f| f.verts.as_slice()).collect();
        let xyz: Vec<_> = replacement.verts.iter().map(|p| p.to_f32_array()).collect();
        if let Some(ids) = sculta_core::studio_deform::recover(&src, &dst, &points, &xyz, &pairs) {
            pairs = ids.into_iter().map(Some).collect();
        }
    }

    let mut donors = sculta_core::mesh::DirectedFaceIndex::new(
        old.faces.iter().map(|face| face.verts.as_slice()),
    );

    // Cloning preserves the private next_lineage counter. New faces must never
    // reuse the OBJ reader's synthetic ids alongside surviving native ids.
    let mut result = old.clone();
    let mut faces = std::mem::take(&mut result.faces);
    let common = old
        .faces
        .first()
        .map(|f| f.mat_id)
        .filter(|&id| old.faces.iter().all(|f| f.mat_id == id));
    let mut pending = Vec::new();
    let mut retained = vec![false; old.faces.len()];
    let reserved: HashSet<_> = old.faces.iter().map(|f| f.lineage).collect();
    let inset = studio_band_attributes::translated_inset(old, &replacement, &pairs);
    let mut matched = 0;
    let mut moved = 0;
    let mut invalid_surfaces = 0;
    for (j, face) in replacement.faces.iter_mut().enumerate() {
        let vertices = face
            .verts
            .iter()
            .map(|&v| pairs[v])
            .collect::<Option<Vec<_>>>();
        let Some((i, offset)) = vertices.and_then(|ids| donors.take(&ids)) else {
            // Some native operations carry explicit ids from another mesh.
            loop {
                face.lineage = result.alloc_lineage();
                if !reserved.contains(&face.lineage) {
                    break;
                }
            }
            pending.push(j);
            continue;
        };
        matched += 1;
        retained[i] = true;
        let source = &mut faces[i];
        if source.uvs.len() == source.verts.len() {
            source.uvs.rotate_left(offset);
        }
        if source.colors.len() == source.verts.len() {
            source.colors.rotate_left(offset);
        }
        let changed = face
            .verts
            .iter()
            .any(|&v| pairs[v].is_none_or(|a| replacement.verts[v].to_f32_array() != points[a]));
        if changed {
            moved += 1;
            if !studio_extrude::translate_cap(old, i, source, face, &replacement.verts, offset, &mut result) && !inset.as_ref().is_some_and(|band| band.contains(&i)) && !studio_band_attributes::keeps_plane(old, i, face, &replacement.verts, offset) && source.surface.take().is_some() {
                invalid_surfaces += 1;
            }
        }
        std::mem::swap(&mut face.verts, &mut source.verts);
        std::mem::swap(face, source);
    }

    if old.verts.len() == 26 && old.faces.len() == 24 && replacement.verts.len() == 8
        && replacement.faces.len() == 6 && pending.len() == 6
        && old.faces.iter().all(|q| q.verts.len() == 4)
        && replacement.faces.iter().all(|q| q.verts.len() == 4)
        && (0..3).all(|axis| replacement.verts.iter().map(|p| key(p.to_f32_array())[axis])
            .collect::<HashSet<_>>().len() == 2)
        && old.faces.iter().any(|q| !q.uvs.is_empty())
    {
        recover_box_panels(old, &mut replacement, &pairs, &points)
            .ok_or("Cannot recover the six exact Level 1 box charts")?;
        matched = old.faces.len();
        pending.clear();
    } else if reroute(old, &mut replacement, &pending, &retained, &pairs, &points).is_some() {
        matched = old.faces.len();
        pending.clear();
    }
    if studio_extrude::transfer(old, &mut replacement, &pairs, &pending, &retained, &mut result, scene) {
        matched += 1;
        moved += 1;
        pending.clear();
    }
    if let Some(parents) = studio_partition::transfer(old, &mut replacement, &pairs, &pending, &retained) {
        matched += parents;
        pending.clear();
    }
    if let Some((parents, moved_edge)) = studio_band_attributes::transfer(proof.is_some(), old, &mut replacement, &pairs, &pending, &retained) {
        if let Some(mesh) = replay.filter(|_| proof.is_some_and(|s| s.starts_with("ep:"))) {
            for (i, face) in replacement.faces.iter_mut().take(old.faces.len()).enumerate() {
                let Some(sr) = face.surface else { continue };
                let original = old.surfaces.get(sr.id as usize).ok_or("Missing source plane")?;
                if face.verts.iter().all(|&v| original.signed_distance(replacement.verts[v]).abs() <= 2e-6) {
                    continue;
                }
                let mut next = mesh.faces[i].surface.ok_or("Missing projected bevel plane")?;
                let plane = *mesh.surfaces.get(next.id as usize).ok_or("Invalid projected plane")?;
                if !matches!(plane, sculta_core::AnalyticSurface::Plane { .. })
                    || face.verts.iter().any(|&v| plane.signed_distance(replacement.verts[v]).abs() > 2e-6) {
                    return Err("Invalid projected bevel support".into());
                }
                next.id = result.add_surface(plane);
                face.surface = Some(next);
            }
        }
        matched += parents;
        moved += usize::from(moved_edge);
        pending.clear();
    }
    let split = transfer_children(old, &points, &mut replacement, &mut pending, &retained);
    let unmapped = pending.len();
    let removed = old.faces.len() - matched - split.parents;
    invalid_surfaces += split.invalid_surfaces;
    let mut warnings = Vec::new();
    if unmapped > 0 {
        let fallback = if let Some(slot) = common {
            slot
        } else {
            if result.materials.len() > u16::MAX as usize {
                return Err(format!("Studio attributes '{name}': no free material slot"));
            }
            result.add_material(Material::default())
        };
        for j in pending {
            replacement.faces[j].mat_id = fallback;
        }
    }
    if unmapped > 0 || removed > 0 {
        result.placement_count = replacement.placement_count;
        warnings.push(format!(
            "{unmapped} unmapped new faces, {removed} unmatched source faces, \
             {} mapped children. Unmapped faces lack source tags, UVs and colors",
            split.children
        ));
        if split.ambiguous > 0 {
            warnings.push(format!(
                "{} ambiguous or retained source overlaps",
                split.ambiguous
            ));
        }
        if split.limited {
            warnings.push("surface transfer search budget exhausted".into());
        }
        if unmapped > 0 && common.is_none() {
            warnings.push("new faces use the default material".into());
        }
    }
    if invalid_surfaces > 0 {
        warnings.push(format!(
            "cleared {invalid_surfaces} incompatible analytic face references"
        ));
    }
    if (moved + unmapped + removed > 0)
        && result.render_meta.as_ref().is_some_and(|meta| {
            !meta.decal_anchors.is_empty()
                || matches!(
                    meta.tangent_mode,
                    Some(sculta_core::TangentMode::Radial { .. })
                )
        })
    {
        warnings.push("check decal and radial tangent frames retained in model coordinates".into());
    }
    if !warnings.is_empty() {
        scene.push_warning(format!(
            "Studio attributes '{name}': {}",
            warnings.join("; ")
        ));
    }
    result.verts = replacement.verts;
    result.faces = replacement.faces;
    Ok(result)
}

// Included only by the pinned fork adapter.
pub(super) fn collapse_edge(
    scene: &Scene,
    name: &str,
    replacement: PolyMesh,
    spec: &str,
) -> Result<PolyMesh, String> {
    use sculta_core::mesh::EdgePlacement;

    let fail = "Directed collapse does not match the saved polygon mesh";
    let old = scene.get_part(name).map_err(|e| e.to_string())?;
    let old = old.as_ref();
    let mut fields = spec.split(':');
    let placement = match fields.next() {
        Some("target") => EdgePlacement::Target,
        Some("midpoint") => EdgePlacement::Midpoint,
        _ => return Err(fail.into()),
    };
    let mut seen = HashSet::new();
    let order: Vec<_> = old
        .faces
        .iter()
        .flat_map(|f| f.verts.iter().copied())
        .filter(|&v| seen.insert(v))
        .collect();
    let mut endpoint = || {
        fields
            .next()?
            .parse::<usize>()
            .ok()
            .and_then(|i| order.get(i).copied())
    };
    let edge = [endpoint().ok_or(fail)?, endpoint().ok_or(fail)?];
    if fields.next().is_some() || old.render_meta.is_some() || old.placement_count > 1 {
        return Err(fail.into());
    }
    let out = old.collapse_polygon_edge(edge, placement)?.mesh;
    let pairs = ordered_points(&out, &replacement).ok_or(fail)?;
    for (p, id) in replacement.verts.iter().zip(pairs) {
        if studio_point(out.verts[id].to_array()) != studio_point(p.to_array()) {
            return Err(fail.into());
        }
    }
    Ok(out)
}

/// Replay a directed division from the inspected source and prove that the
/// proposed mesh carries exactly that geometry before returning its charts.
pub(super) fn divide_edges(
    scene: &Scene,
    name: &str,
    proposal: PolyMesh,
    spec: &str,
) -> Result<PolyMesh, String> {
    let source = scene.get_part(name).map_err(|e| e.to_string())?;
    let fail = "Invalid directed edge division";
    let mut fields = spec.split(':');
    let cuts = fields.next().and_then(|v| v.parse::<usize>().ok()).ok_or(fail)?;
    let mut edges = Vec::new();
    while let Some(a) = fields.next() {
        let b = fields.next().ok_or(fail)?;
        if edges.len() >= 12 {
            return Err(fail.into());
        }
        edges.push([a.parse().map_err(|_| fail)?, b.parse().map_err(|_| fail)?]);
    }
    if source.render_meta.is_some() || source.placement_count > 1 {
        return Err(fail.into());
    }
    // The imported worker keeps decimal doubles. Bind the operation to the
    // inspected f32 operand only if that conversion preserves the native read.
    let mut operand = source.as_ref().clone();
    for p in &mut operand.verts {
        let v = p.to_f32_array();
        if v != studio_point(p.to_array()) {
            return Err(fail.into());
        }
        *p = Vec3::from_array(v.map(f64::from));
    }
    let mut out = sculta_core::edge_split::verify_division(&operand, &proposal, &edges, cuts)?;
    out.verts[..source.verts.len()].copy_from_slice(&source.verts);
    Ok(out)
}

// The Pipe adapter flattened a placement into one ordered mesh. Prove the
// original disjoint analytic ranges before evaluating edits shell by shell.
fn shifted_placements(
    old: &PolyMesh,
    replacement: &PolyMesh,
    packed: &[[f32; 3]],
) -> Option<PolyMesh> {
    let count = old.placement_count;
    if !(2..=3).contains(&count) || old.render_meta.is_some()
        || old.verts.len() != 8 * count || old.faces.len() != 6 * count
        || old.surfaces.len() != 6 * count || packed.len() != old.verts.len()
    {
        return None;
    }
    let ids = ordered_points(old, replacement)?;
    let mut result = old.clone();
    for (&id, &p) in ids.iter().zip(&replacement.verts) {
        result.verts[id] = p;
    }
    let mut changed = false;
    for shell in 0..count {
        let v = 8 * shell;
        let f = 6 * shell;
        let mut source = old.clone();
        source.placement_count = 1;
        source.verts = old.verts[v..v + 8].to_vec();
        source.faces = old.faces[f..f + 6].to_vec();
        source.surfaces = old.surfaces[f..f + 6].to_vec();
        for face in &mut source.faces {
            for id in &mut face.verts {
                *id = id.checked_sub(v).filter(|&i| i < 8)?;
            }
            let surface = &mut face.surface.as_mut()?.id;
            *surface = surface.checked_sub(f as u32).filter(|&i| i < 6)?;
        }
        let points = &packed[v..v + 8];
        let output = &mut result.verts[v..v + 8];
        if output.iter().zip(points).all(|(p, q)| p.to_f32_array() == *q) {
            output.copy_from_slice(&source.verts);
            continue;
        }
        let mut target = source.clone();
        target.verts.copy_from_slice(output);
        // The whole assembly need not have one affine fit. Apply the same
        // packed-position proof as transfer() to this disjoint range only.
        let moved = sculta_core::box_grid::shifted_panel_or_edge(&source, &target, points)
            .or_else(|| {
                let (scale, offset) = sculta_core::spatial::resize_fit(
                    &source, &target, &[0, 1, 2, 3, 4, 5, 6, 7],
                    1e-6, 2.0 * f64::from(f32::EPSILON),
                )?;
                let mut fitted = source.clone();
                fitted.scale(scale);
                fitted.translate(offset);
                // Only carry analytic surfaces. The requested XYZs are
                // already in result and must not be replaced by the fit.
                if fitted.surfaces.len() != source.surfaces.len()
                    || fitted.faces.iter().zip(&source.faces).any(|(a, b)| {
                        a.surface.as_ref().map(|s| s.id) != b.surface.as_ref().map(|s| s.id)
                    })
                {
                    return None;
                }
                Some(fitted)
            })?;
        result.surfaces[f..f + 6].copy_from_slice(&moved.surfaces);
        changed = true;
    }
    changed.then_some(result)
}

#[path = "studio_extrude.rs"]
mod studio_extrude;

#[path = "studio_partition.rs"]
mod studio_partition;

#[path = "studio_band_attributes.rs"]
mod studio_band_attributes;

pub(super) use studio_band_attributes::resegment;
