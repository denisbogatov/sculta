//! Sharp surface grid for a single axis-aligned box (no volume allocation).

use crate::math::Vec3;
use crate::mesh::PolyMesh;
use std::collections::HashMap;

/// Geometry and ancestry only. Use `source_faces` to transfer face attributes
/// and evaluate corner layers in each source rectangle's own parameterization.
pub struct BoxGrid {
    pub mesh: PolyMesh,
    /// Input face index for each output quad, in output face order.
    pub source_faces: Vec<usize>,
}

/// Remesh six outward-facing rectangular panels on a centred cubic lattice.
///
/// The longest dimension occupies `fill` of the lattice width (2^depth cells).
/// A surface cell has a single dual point. Constrained coordinates lie on
/// the exact box planes, and unconstrained ones lie halfway between samples.
/// Vertices are shared across faces, including at ridges and corners.
///
/// Accepts depths 1 through 7 and 0 < fill < 1. Rejects ambiguous signs
/// within 0.0001 cells of a sample plane. Input layers are never modified.
/// Unlike voxel remeshing, this does not round edges or reconstruct other shapes.
pub fn sharp_box_grid(
    input: &PolyMesh,
    depth: u8,
    fill: f64,
    op_id: u32,
) -> Result<BoxGrid, String> {
    if !(1..=7).contains(&depth) || !(0.0 < fill && fill < 1.0) {
        return Err("box grid: expected depth 1..=7 and fill strictly between zero and one".into());
    }
    let panels = box_panels(input)?;
    let bounds = input.aabb();
    let lower = bounds.min.to_array();
    let upper = bounds.max.to_array();
    let lengths = bounds.size().to_array();
    let cell = lengths.into_iter().fold(0.0, f64::max) / (fill * f64::from(1u32 << depth));
    if !(cell > 0.0 && cell.is_finite()) {
        return Err("box grid: invalid cell width".into());
    }

    let mid = bounds.center().to_array();
    let mut ticks = Vec::with_capacity(3);
    for axis in 0..3 {
        let radius = lengths[axis] / (2.0 * cell);
        if (radius - radius.round()).abs() < 1e-4 {
            return Err("box grid: boundary too close to a lattice sample".into());
        }
        let count = radius.floor() as i32;
        let mut line = vec![lower[axis]];
        line.extend((-count..count).map(|k| mid[axis] + (k as f64 + 0.5) * cell));
        line.push(upper[axis]);
        if !line.windows(2).all(|pair| pair[0] < pair[1]) {
            return Err("box grid: coordinates cannot resolve the requested spacing".into());
        }
        ticks.push(line);
    }

    let mut mesh = PolyMesh::new();
    let mut source_faces = Vec::new();
    let mut shared = HashMap::new();
    for (index, (axis, side)) in panels.into_iter().enumerate() {
        let mut key = [0usize; 3];
        key[axis] = if side == 0 { 0 } else { ticks[axis].len() - 1 };
        let mut axes = [(axis + 1) % 3, (axis + 2) % 3];
        if side == 0 {
            axes.reverse();
        }
        let [u, v] = axes;
        for i in 1..ticks[u].len() {
            for j in 1..ticks[v].len() {
                let mut corners = [0; 4];
                for (id, (x, y)) in
                    corners
                        .iter_mut()
                        .zip([(i - 1, j - 1), (i, j - 1), (i, j), (i - 1, j)])
                {
                    key[u] = x;
                    key[v] = y;
                    *id = *shared.entry(key).or_insert_with(|| {
                        let [x, y, z] = key;
                        mesh.add_vert(Vec3::new(ticks[0][x], ticks[1][y], ticks[2][z]))
                    });
                }
                mesh.add_face(corners, op_id, None);
                source_faces.push(index);
            }
        }
    }
    Ok(BoxGrid { mesh, source_faces })
}

/// Validate six outward axis-aligned rectangles. Return (axis, side) per face.
pub fn box_panels(input: &PolyMesh) -> Result<Vec<(usize, usize)>, String> {
    if input.verts.len() != 8
        || input.faces.len() != 6
        || input.verts.iter().any(|p| !p.is_finite())
    {
        return Err("box grid: expected eight finite corners and six faces".into());
    }
    let bounds = input.aabb();
    let lower = bounds.min.to_array();
    let upper = bounds.max.to_array();
    // Encode the input corners as three bits, independent of vertex numbering.
    let mut codes = [0usize; 8];
    let mut occupied = [false; 8];
    for (code, vertex) in codes.iter_mut().zip(&input.verts) {
        for (axis, x) in vertex.to_array().into_iter().enumerate() {
            if x == upper[axis] {
                *code |= 1 << axis;
            } else if x != lower[axis] {
                return Err("box grid: vertex is not a box corner".into());
            }
        }
        if std::mem::replace(&mut occupied[*code], true) {
            return Err("box grid: repeated corner".into());
        }
    }

    let mut result = Vec::with_capacity(6);
    let mut planes = [false; 6];
    for face in &input.faces {
        let [a, b, c, d]: [usize; 4] = face
            .verts
            .as_slice()
            .try_into()
            .map_err(|_| "box grid: expected quads")?;
        if [a, b, c, d].iter().any(|&v| v >= 8) {
            return Err("box grid: invalid corner index".into());
        }
        let [p, q, r, s] = [a, b, c, d].map(|i| codes[i]);
        let du = p ^ q;
        let dv = p ^ s;
        if !du.is_power_of_two() || !dv.is_power_of_two() || du == dv || (r ^ s) != du {
            return Err("box grid: invalid rectangle".into());
        }
        let axis = (7 ^ du ^ dv).trailing_zeros() as usize;
        let side = (p >> axis) & 1;
        // A cyclic pair of positive basis directions has positive normal.
        // Each descending edge reverses its sign.
        let cyclic = (du.trailing_zeros() + 1) % 3 == dv.trailing_zeros();
        let positive = cyclic ^ (p & du != 0) ^ (p & dv != 0);
        if positive != (side == 1) || std::mem::replace(&mut planes[2 * axis + side], true) {
            return Err("box grid: duplicate or inward panel".into());
        }

        result.push((axis, side));
    }
    Ok(result)
}

/// Preserve the support plane of a rectangular recess when its entire
/// inner quad moves normally or its uniform border changes width at
/// fixed depth. All four walls must retain their
/// directed edges and the inner quad must stay strictly inside the box.
pub fn shifted_recess(
    source: &PolyMesh,
    target: &PolyMesh,
    packed: &[[f32; 3]],
) -> Option<PolyMesh> {
    use crate::analytic::AnalyticSurface;
    use crate::boundary::PackingError;

    if packed.len() != 12 || source.verts.len() != 12 || source.faces.len() != 10
        || source.placement_count != 1 || source.render_meta.is_some()
        || source.faces.iter().any(|f| f.verts.len() != 4)
    {
        return None;
    }
    let ids = crate::spatial::ordered_sources(source, target)?;
    let cap = source.faces.iter().position(|f| f.has_tag("inner"))?;
    let first = cap.checked_sub(4)?;
    let face = &source.faces[cap];
    let key = face.surface?;
    let plane = source.surfaces.get(key.id as usize)?;
    if !plane.is_valid() || source.faces.iter().enumerate().any(|(i, f)| {
        i != cap && (f.has_tag("inner") || f.surface.is_some_and(|s| s.id == key.id))
    }) {
        return None;
    }
    // Reconstruct just the outer shell to verify the box independently of
    // vertex numbering, including the missing donor polygon and its winding.
    let mut shell = PolyMesh::new();
    let mut outer = [None; 12];
    for (i, &v) in source.verts.iter().enumerate() {
        if !face.verts.contains(&i) {
            outer[i] = Some(shell.add_vert(v));
        }
    }
    let mut donor = face.clone();
    for i in 0..4 {
        let wall = &source.faces[first + i];
        let next = (i + 1) % 4;
        if !wall.has_tag("rim") || wall.op_id != face.op_id || wall.surface.is_some()
            || wall.verts[1] != source.faces[first + next].verts[0]
            || wall.verts[2] != face.verts[next] || wall.verts[3] != face.verts[i]
        {
            return None;
        }
        donor.verts[i] = wall.verts[0];
    }
    shell.faces.clone_from(&source.faces);
    shell.faces.splice(first..=cap, [donor]);
    for f in &mut shell.faces {
        for v in &mut f.verts {
            *v = outer[*v]?;
        }
    }
    let axis = box_panels(&shell).ok()?[first].0;
    let bounds = shell.aabb();
    let normal = shell.face_normal(first);
    let aligned = |mesh: &PolyMesh| {
        let depth = mesh.verts[face.verts[0]].to_array()[axis];
        mesh.face_normal(cap).dot(normal) > 0.0
            && (first..=cap).all(|i| crate::quad_ring::planar_convex_quad(mesh, i))
            && face.verts.iter().all(|&id| {
                let p = mesh.verts[id].to_array();
                p[axis] == depth && (0..3).all(|k| {
                    bounds.min.to_array()[k] < p[k] && p[k] < bounds.max.to_array()[k]
                })
            })
    };
    if !aligned(source) || !plane.same_oriented_plane(
        key.same_sense, &AnalyticSurface::plane(source.verts[face.verts[0]], normal), true, 1e-6,
    ) {
        return None;
    }
    let mut result = source.clone();
    let mut axial = None;
    for (&id, &p) in ids.iter().zip(&target.verts) {
        let old = packed[id];
        let new = p.to_f32_array();
        if !p.is_finite() || crate::quad_ring::obj_position(source.verts[id]).map(|x| x as f32) != old
            || packed.iter().filter(|&&v| v == old).count() != 1
        {
            return None;
        }
        if face.verts.contains(&id) {
            let moved = new[axis] != old[axis];
            if *axial.get_or_insert(moved) != moved
                || (0..3).filter(|&k| k != axis).any(|k| (new[k] != old[k]) == moved)
            {
                return None;
            }
            result.verts[id] = p;
        } else if new != old {
            return None;
        }
    }
    if !aligned(&result) {
        return None;
    }
    if !axial? {
        // At fixed depth the old analytic plane must still contain the cap.
        // Each directed inner corner must follow both incident offsets.
        // Intersect the possible border widths at OBJ/f32 precision.
        let uniform = |mesh: &PolyMesh| {
            let mut low = 0_f64;
            let mut high = f64::INFINITY;
            for (i, &v) in face.verts.iter().enumerate() {
                let p = mesh.verts[v];
                if plane.signed_distance(p).abs() > 1e-6 {
                    return false;
                }
                let outer = source.verts[source.faces[first + i].verts[0]].to_array();
                for (k, value) in p.to_array().into_iter().enumerate() {
                    if k == axis {
                        continue;
                    }
                    let width = (outer[k] - value).abs();
                    let error = 0.5e-6 + f64::from(f32::EPSILON) * value.abs();
                    low = low.max(width - error);
                    high = high.min(width + error);
                }
            }
            low > 0. && low <= high
        };
        return (uniform(source) && uniform(&result)).then_some(result);
    }
    let corners = |mesh: &PolyMesh| face.verts.iter().map(|&i| mesh.verts[i]).collect::<Vec<_>>();
    result.surfaces[key.id as usize] = PackingError::support(
        plane, normal, &corners(source), &corners(&result), None, 1e-6,
    )?;
    Some(result)
}

/// Carry the two sides of a diagonally split box panel through a fold.
/// Only the common diagonal may move. Its two triangles inherit separate
/// plane supports. No existing surface or directed corner is rewritten.
pub fn shifted_diagonal(
    source: &PolyMesh,
    target: &PolyMesh,
    packed: &[[f32; 3]],
) -> Option<PolyMesh> {
    diagonal_from_panel(source, target, packed, true)
}

fn diagonal_from_panel(
    source: &PolyMesh,
    target: &PolyMesh,
    packed: &[[f32; 3]],
    can_resume: bool,
) -> Option<PolyMesh> {
    use crate::{AnalyticSurface, boolean, invariants::MeshInvariants};

    if source.verts.len() != 12
        || packed.len() != 12
        || source.faces.len() != 11
        || source.placement_count != 1
        || source.render_meta.is_some()
    {
        return None;
    }
    let ids = crate::spatial::ordered_sources(source, target)?;
    let mut result = source.clone();
    let mut moved = Vec::new();
    for (&id, &p) in ids.iter().zip(&target.verts) {
        let q = packed[id];
        if !p.is_finite()
            || crate::quad_ring::obj_position(source.verts[id]).map(|x| x as f32) != q
            || packed.iter().filter(|&&v| v == q).count() != 1
        {
            return None;
        }
        if p.to_f32_array() != q {
            if packed.contains(&p.to_f32_array()) {
                return None;
            }
            moved.push(id);
            result.verts[id] = p;
        }
    }
    let [a, b]: [usize; 2] = moved.try_into().ok()?;

    // A prior fold has two dedicated supports. Recover its flat donor only
    // when replay of the original fold proves the entire support table.
    if can_resume {
        let mut triangles = source
            .faces
            .iter()
            .enumerate()
            .filter(|(_, f)| f.verts.len() == 3);
        let (i, left) = triangles.next()?;
        let (j, right) = triangles.next()?;
        let mut key = left.surface?;
        let other = right.surface?;
        if key.id != other.id {
            let n = source.surfaces.len().checked_sub(2)?;
            if triangles.next().is_some()
                || key.same_sense != other.same_sense
                || key.id as usize != n
                || other.id as usize != n + 1
                || ![left, right]
                    .iter()
                    .all(|f| f.verts.contains(&a) && f.verts.contains(&b))
            {
                return None;
            }
            let remaining =
                |f: &crate::mesh::Face| f.verts.iter().copied().find(|&v| v != a && v != b);
            let c = source.verts[remaining(left)?].to_array();
            let d = source.verts[remaining(right)?].to_array();
            let mut fixed = (0..3).filter(|&k| c[k] == d[k]);
            let axis = fixed.next()?;
            if fixed.next().is_some()
                || source.verts[a].to_array()[axis] != source.verts[b].to_array()[axis]
            {
                return None;
            }
            let mut flat = source.clone();
            flat.surfaces.truncate(n);
            for v in [a, b] {
                let mut p = source.verts[v].to_array();
                p[axis] = c[axis];
                flat.verts[v] = Vec3::from_array(p);
            }
            let normal = flat.face_normal(i);
            let panel = AnalyticSurface::plane(flat.verts[a], normal);
            let mut donors = flat.surfaces.iter().enumerate().filter(|(_, s)| {
                s.is_valid() && s.same_oriented_plane(key.same_sense, &panel, true, 1e-6)
            });
            key.id = donors.next()?.0 as u32;
            if donors.next().is_some() {
                return None;
            }
            flat.faces[i].surface = Some(key);
            flat.faces[j].surface = Some(key);
            let input: Vec<_> = flat
                .verts
                .iter()
                .map(|&p| crate::quad_ring::obj_position(p).map(|x| x as f32))
                .collect();
            let mut witness = source.clone();
            for (p, q) in witness.verts.iter_mut().zip(packed) {
                *p = Vec3::from_array(q.map(f64::from));
            }
            for v in [a, b] {
                witness.verts[v] = source.verts[v];
            }
            let prior = diagonal_from_panel(&flat, &witness, &input, false)?;
            if prior.surfaces != source.surfaces || prior.verts != source.verts {
                return None;
            }
            return diagonal_from_panel(&flat, target, &input, false);
        }
    }

    // Reconstruct the donor rectangle from the two opposite traversals.
    let mut halves = [None; 2];
    let mut shell = PolyMesh::new();
    let cap = source.faces.iter().position(|f| f.has_tag("inner"))?;
    let first = cap.checked_sub(4)?;
    let inner = &source.faces[cap];
    if inner.verts.len() != 4 || inner.surface.is_none() {
        return None;
    }
    let mut outer = [None; 12];
    for (i, &p) in source.verts.iter().enumerate() {
        if !inner.verts.contains(&i) {
            outer[i] = Some(shell.add_vert(p));
        }
    }
    let mut donor = inner.clone();
    for k in 0..4 {
        let wall = &source.faces[first + k];
        let next = (k + 1) % 4;
        if wall.verts.len() != 4
            || !wall.has_tag("rim")
            || wall.surface.is_some()
            || wall.op_id != inner.op_id
            || wall.verts[1] != *source.faces[first + next].verts.first()?
            || wall.verts[2] != inner.verts[next]
            || wall.verts[3] != inner.verts[k]
            || !crate::quad_ring::planar_convex_quad(source, first + k)
        {
            return None;
        }
        donor.verts[k] = wall.verts[0];
    }
    shell.faces.push(donor);
    for (i, face) in source.faces.iter().enumerate() {
        if (first..=cap).contains(&i) {
            continue;
        }
        if face.verts.len() == 4 {
            shell.faces.push(face.clone());
            continue;
        }
        if face.verts.len() != 3 {
            return None;
        }
        let k = face.verts.iter().position(|&v| v == a)?;
        let c = face.verts[(k + 1) % 3];
        let d = face.verts[(k + 2) % 3];
        let side = usize::from(c == b);
        if (c != b && d != b) || halves[side].replace((i, if side == 0 { c } else { d })).is_some() {
            return None;
        }
    }
    let (left, c) = halves[0]?;
    let (right, d) = halves[1]?;
    let key = source.faces[left].surface?;
    let other = source.faces[right].surface?;
    if key.id != other.id || key.same_sense != other.same_sense {
        return None;
    }
    shell.add_face([a, c, b, d], 0, None);
    for f in &mut shell.faces {
        for v in &mut f.verts {
            *v = outer[*v]?;
        }
    }
    let panels = box_panels(&shell).ok()?;
    let axis = panels.last()?.0;
    let bounds = shell.aabb();
    if panels.first()?.0 == axis
        || !inner.verts.iter().all(|&id| {
            let p = source.verts[id].to_array();
            (0..3).all(|k| bounds.min.to_array()[k] < p[k] && p[k] < bounds.max.to_array()[k])
        })
    {
        return None;
    }
    let depth = result.verts[a].to_array()[axis];
    for v in [a, b] {
        let p = result.verts[v];
        if p.to_array()[axis] != depth
            || p.to_f32_array()[axis] == packed[v][axis]
            || (0..3).any(|k| k != axis && p.to_f32_array()[k] != packed[v][k])
        {
            return None;
        }
        // OBJ transport rounds the other coordinates. Keep the exact native
        // coordinates on the two adjacent analytic planes.
        let mut next = source.verts[v].to_array();
        next[axis] = depth;
        result.verts[v] = Vec3::from_array(next);
    }

    // Test the saved diagonal as well as either downstream tessellation.
    // All four projected turns must stay positive, including on an unowned rim.
    let mut saved = PolyMesh::new();
    saved.verts.clone_from(&result.verts);
    let mut alternate = saved.clone();
    for (i, face) in source.faces.iter().enumerate() {
        let normal = source.face_normal(i);
        let after = result.face_normal(i);
        if normal.dot(after) <= 0. {
            return None;
        }
        let n = face.verts.len();
        for k in 0..n {
            let at = |j: usize| result.verts[face.verts[(k + j) % n]];
            let cross = (at(1) - at(0)).cross(at(2) - at(0));
            if cross.dot(normal) <= 0. || cross.dot(after) <= 0. {
                return None;
            }
        }
        let triangles = source.triangulate_face_corners(i);
        if triangles.len() != n - 2 {
            return None;
        }
        let rim = (first..cap).contains(&i);
        for tri in triangles {
            saved.add_face(tri.map(|k| face.verts[k]).to_vec(), 0, None);
            // Rotating the four corner addresses swaps the two diagonals.
            alternate.add_face(tri.map(|k| face.verts[(k + usize::from(rim)) % n]).to_vec(), 0, None);
        }
        if rim {
            continue;
        }
        let mut reference = face.surface?;
        let original = source.surfaces.get(reference.id as usize)?;
        let origin = source.verts[face.verts[0]];
        if !original.is_valid()
            || !original.same_oriented_plane(
                reference.same_sense,
                &AnalyticSurface::plane(origin, normal),
                true,
                1e-6,
            )
            || face
                .verts
                .iter()
                .any(|&v| original.signed_distance(source.verts[v]).abs() > 1e-6)
        {
            return None;
        }
        if i == left || i == right {
            let plane = AnalyticSurface::plane(
                result.verts[face.verts[0]],
                if reference.same_sense { after } else { -after },
            );
            if !plane.is_valid()
                || face
                    .verts
                    .iter()
                    .any(|&v| plane.signed_distance(result.verts[v]).abs() > 1e-10)
            {
                return None;
            }
            reference.id = result.add_surface(plane);
            result.faces[i].surface = Some(reference);
        } else if reference.id == key.id
            || face
                .verts
                .iter()
                .any(|&v| original.signed_distance(result.verts[v]).abs() > 1e-6)
        {
            return None;
        }
    }
    for mesh in [&result, &saved, &alternate] {
        if !MeshInvariants::compute(mesh).is_valid_solid() || boolean::has_self_intersections(mesh) {
            return None;
        }
    }
    Some(result)
}

/// Carry six distinct plane keys through a uniform displacement of one
/// complete box panel. Ordered corner correspondence is mandatory. The
/// untouched opposite panel pins the permutation and the outward half-spaces
/// rule out collapse or inversion. No input is changed on failure.
pub fn shifted_panel(
    source: &PolyMesh,
    target: &PolyMesh,
    packed: &[[f32; 3]],
) -> Option<PolyMesh> {
    shifted_feature(source, target, packed, false)
}

// The two panels meeting at an inserted vertex may themselves be split.
// Prove a slide on their common edge without discarding either support.
fn slid_split_edge(
    source: &PolyMesh,
    target: &PolyMesh,
    packed: &[[f32; 3]],
) -> Option<PolyMesh> {
    if source.surfaces.len() != 6 || packed.len() != 9 || source.placement_count != 1
        || source.render_meta.is_some() || !matches!(source.faces.len(), 7 | 8)
    {
        return None;
    }
    let ids = crate::spatial::ordered_sources(source, target)?;
    let mut moved = None;
    for (&id, &p) in ids.iter().zip(&target.verts) {
        if !p.is_finite() || crate::quad_ring::obj_position(source.verts[id]).map(|x| x as f32) != packed[id]
            || packed.iter().filter(|&&v| v == packed[id]).count() != 1
        {
            return None;
        }
        if p.to_f32_array() != packed[id] && moved.replace((id, p)).is_some() {
            return None;
        }
    }
    let (id, point) = moved?;
    let old = packed[id];
    let new = point.to_f32_array();
    let axis = (0..3).find(|&j| old[j] != new[j])?;
    if !new[axis].is_finite() || (0..3).any(|j| j != axis && old[j] != new[j]) {
        return None;
    }
    let mut result = source.clone();
    result.verts[id] = point;
    let mut ends = [None; 2];
    let mut supports = [0; 6];
    for (i, face) in source.faces.iter().enumerate() {
        let v = &face.verts;
        let n = v.len();
        if !(3..=5).contains(&n) {
            return None;
        }
        let Some(k) = v.iter().position(|&a| a == id) else { continue };
        let index = face.surface?.id as usize;
        let plane = source.surfaces.get(index)?;
        let pair = |j: usize| [source.verts[v[j]], result.verts[v[j]]];
        if !crate::boundary::planar_revision(plane, source.face_normal(i), n, pair, None, 1e-6) {
            return None;
        }
        supports[index] += 1;
        for j in [v[(k + n - 1) % n], v[(k + 1) % n]] {
            let end = packed[j];
            if (0..3).any(|d| d != axis && old[d] != end[d]) {
                continue;
            }
            let high = old[axis] < end[axis];
            if new[axis] == end[axis] || (new[axis] < end[axis]) != high {
                return None;
            }
            let other = ends[usize::from(high)].get_or_insert(j);
            if *other != j {
                return None;
            }
        }
    }
    if ends.contains(&None) || supports.iter().filter(|&&n| n != 0).count() != 2
        || supports.iter().any(|&n| n > 2) || !supports.contains(&2)
    {
        return None;
    }
    Some(result)
}

/// Refit one translated panel, two opposite translated panels, or a single
/// edge of an analytic box. A shift
/// along the edge warps both end faces and must not inherit their planes.
/// Two different displacements can occur when a soft move reaches the
/// opposite side. Each side must still be a translation, and all six
/// supports must pass the same orientation, convexity and plane checks.
///
/// ```
/// use sculta_core::{box_grid::shifted_panel_or_edge, primitives::make_box};
/// let b = make_box(2., 2., 2., 0);
/// let packed: Vec<_> = b.verts.iter().map(|p| p.to_f32_array()).collect();
/// let mut target = b.clone();
/// let low = b.aabb().min.z;
/// for p in &mut target.verts {
///     p.x += if p.z == low { 0.125 } else { 0.25 };
/// }
/// let moved = shifted_panel_or_edge(&b, &target, &packed).unwrap();
/// assert_eq!(moved.verts, target.verts);
/// for f in &moved.faces {
///     let plane = &moved.surfaces[f.surface.unwrap().id as usize];
///     assert!(f.verts.iter().all(|&id| plane.signed_distance(moved.verts[id]).abs() < 1e-12));
/// }
/// // A second pass starts from the first shear, not a straight cuboid.
/// let packed: Vec<_> = moved.verts.iter().map(|p| p.to_f32_array()).collect();
/// for p in &mut target.verts {
///     p.x += if p.z == low { 0.0625 } else { 0.125 };
/// }
/// let next = shifted_panel_or_edge(&moved, &target, &packed).unwrap();
/// assert_eq!(next.verts, target.verts);
/// for f in &next.faces {
///     let plane = &next.surfaces[f.surface.unwrap().id as usize];
///     assert!(f.verts.iter().all(|&id| plane.signed_distance(next.verts[id]).abs() < 1e-12));
/// }
/// target.verts[0].y += 0.001;
/// assert!(shifted_panel_or_edge(&moved, &target, &packed).is_none());
/// ```
///
/// A divided edge also permits sliding its inserted vertex between the
/// original ends after a diagonal cut on one or both incident panels.
///
/// ```
/// use sculta_core::{box_grid::shifted_panel_or_edge, primitives::make_box};
/// let mut m = make_box(2., 2., 2., 1).bisect_edges(&[[0, 1]]).unwrap();
/// let i = m.faces.iter().position(|f| f.verts.len() == 5).unwrap();
/// let mut child = m.faces[i].clone();
/// let k = child.verts.iter().position(|&v| v == 8).unwrap();
/// child.verts.rotate_left(k);
/// m.faces[i].verts = child.verts[..3].to_vec().into();
/// child.verts.remove(1);
/// m.faces.push(child);
/// let packed: Vec<_> = m.verts.iter().map(|p| p.to_f32_array()).collect();
/// let mut moved = m.clone();
/// moved.verts[8].x = 0.25;
/// assert!(shifted_panel_or_edge(&m, &moved, &packed).is_some());
/// moved.verts[8].y += 0.001;
/// assert!(shifted_panel_or_edge(&m, &moved, &packed).is_none());
/// ```
///
/// A quarter turn moves a whole cuboid between perpendicular planes.
/// A reflected or distorted set of corners cannot use that correspondence.
///
/// ```
/// use sculta_core::{box_grid::shifted_panel_or_edge, primitives::make_box};
/// let b = make_box(2., 3., 1., 0);
/// let packed: Vec<_> = b.verts.iter().map(|p| p.to_f32_array()).collect();
/// let mut target = b.clone();
/// for v in &mut target.verts { (v.x, v.y) = (-v.y, v.x); }
/// let turned = shifted_panel_or_edge(&b, &target, &packed).unwrap();
/// assert_eq!(turned.verts, target.verts);
/// for f in &turned.faces {
///     let plane = &turned.surfaces[f.surface.unwrap().id as usize];
///     assert!(f.verts.iter().all(|&i| plane.signed_distance(turned.verts[i]) == 0.));
/// }
/// target.verts[0].x += 0.001;
/// assert!(shifted_panel_or_edge(&b, &target, &packed).is_none());
/// for (p, q) in target.verts.iter_mut().zip(&b.verts) { *p = -*q; }
/// assert!(shifted_panel_or_edge(&b, &target, &packed).is_none());
/// ```
///
/// Repeating a shear of the same cap retains the box's directed supports.
/// A single corner moving an extra float step breaks that rectangle.
///
/// ```
/// use sculta_core::{box_grid::shifted_panel_or_edge, primitives::make_box, quad_ring::obj_position};
/// let mut m = make_box(0.4, 0.2, 0.3, 1);
/// for mm in [13.062861, 2.5] {
///     let packed: Vec<_> = m.verts.iter().map(|&p| obj_position(p).map(|x| x as f32)).collect();
///     let mut next = m.clone();
///     for v in &mut next.verts {
///         *v = sculta_core::math::Vec3::from_array(v.to_f32_array().map(f64::from));
///         if v.y > 0. { v.x = ((v.x + mm * 0.001) as f32) as f64; }
///     }
///     if mm == 2.5 {
///         let mut bent = next.clone();
///         bent.verts[6].x = f32::from_bits((bent.verts[6].x as f32).to_bits() + 1) as f64;
///         assert!(shifted_panel_or_edge(&m, &bent, &packed).is_none());
///     }
///     m = shifted_panel_or_edge(&m, &next, &packed).unwrap();
///     assert_eq!(m.verts, next.verts);
/// }
/// ```
pub fn shifted_panel_or_edge(
    source: &PolyMesh,
    target: &PolyMesh,
    packed: &[[f32; 3]],
) -> Option<PolyMesh> {
    if source.verts.len() == 9 {
        return slid_split_edge(source, target, packed);
    }
    shifted_feature(source, target, packed, true)
}

/// Prove a previous cap translation without treating a general hexahedron as a box.
/// Restore each moved corner's two tangential coordinates from its opposite
/// neighbour, then verify the original six directed loops on that straight box.
fn repeated_cap(source: &PolyMesh, result: &PolyMesh, changed: &[bool; 8]) -> Option<()> {
    use crate::boundary::PackingError;

    let moving = source.faces.iter().find(|f| f.verts.iter().all(|&v| changed[v]))?;
    let fixed = source.faces.iter().find(|f| f.verts.iter().all(|&v| !changed[v]))?;
    let a = source.verts[moving.verts[0]].to_array();
    let b = source.verts[fixed.verts[0]].to_array();
    let axis = (0..3).find(|&k| a[k] != b[k] && source.verts.iter().enumerate().all(|(i, v)| {
        v.to_array()[k] == if changed[i] { a[k] } else { b[k] }
    }))?;
    let mut straight = source.clone();
    let mut translation = None;
    for (i, &p) in source.verts.iter().enumerate() {
        if !changed[i] {
            continue;
        }
        let opposite = source.faces.iter().find_map(|f| {
            let j = f.verts.iter().position(|&v| v == i)?;
            let v = f.verts[(j + 1) % 4];
            (!changed[v]).then_some(v)
        })?;
        let mut base = source.verts[opposite].to_array();
        base[axis] = a[axis];
        let corner = Vec3::from_array(base);
        straight.verts[i] = corner;
        let delta = p - corner;
        let error = PackingError::between(p, corner);
        let (first, bound) = *translation.get_or_insert((delta, error));
        if !bound.union(error).contains(delta - first) {
            return None;
        }
    }
    box_panels(&straight).ok()?;
    // A single displaced corner may still fall inside a packing bound.
    // Both rectangles must preserve exactly the same directed coordinate runs.
    for &i in &moving.verts {
        for &j in &moving.verts {
            for axis in 0..3 {
                let order = |mesh: &PolyMesh| {
                    mesh.verts[i].to_array()[axis].partial_cmp(&mesh.verts[j].to_array()[axis])
                };
                if order(source) != order(&straight) || order(result) != order(&straight) {
                    return None;
                }
            }
        }
    }
    Some(())
}

fn shifted_feature(
    source: &PolyMesh,
    target: &PolyMesh,
    packed: &[[f32; 3]],
    allow_edge: bool,
) -> Option<PolyMesh> {
    use crate::analytic::AnalyticSurface;
    use crate::boundary::PackingError;

    if source.surfaces.len() != 6 || packed.len() != 8 || source.placement_count != 1
        || source.render_meta.is_some()
    {
        return None;
    }
    let repeated = box_panels(source).is_err();
    if repeated && (!allow_edge || source.verts.len() != 8 || source.faces.len() != 6
        || source.faces.iter().any(|f| f.verts.len() != 4))
    {
        return None;
    }
    let ids = crate::spatial::ordered_sources(source, target)?;
    let mut result = source.clone();
    let mut changed = [false; 8];
    let mut displacement = None;
    let mut uniform = true;
    for (&id, &p) in ids.iter().zip(&target.verts) {
        let q = Vec3::from_array(packed[id].map(f64::from));
        if !q.is_finite() || !p.is_finite()
            || crate::quad_ring::obj_position(source.verts[id]).map(|x| x as f32) != packed[id]
            || packed.iter().filter(|&&v| v == packed[id]).count() != 1
        {
            return None;
        }
        let next = p.to_f32_array();
        if next != packed[id] {
            if packed.contains(&next) {
                return None;
            }
            let delta = p - q;
            let (first, error) = *displacement.get_or_insert((delta, PackingError::between(p, q)));
            uniform &= error.union(PackingError::between(p, q)).contains(delta - first);
            changed[id] = true;
        }
        result.verts[id] = p;
    }
    let feature = match changed.iter().filter(|&&v| v).count() {
        4 => source.faces.iter().any(|f| f.verts.iter().all(|&id| changed[id])),
        2 if allow_edge => source.faces.iter().any(|face| {
            let v = &face.verts;
            (0..4).any(|k| changed[v[k]] && changed[v[(k + 1) % 4]])
        }),
        _ => false,
    };
    let moved = changed.iter().filter(|&&v| v).count();
    if repeated && moved != 8 {
        if !uniform || moved != 4 || (0..8).any(|i| !changed[i] && source.verts[i] != result.verts[i]) {
            return None;
        }
        repeated_cap(source, &result, &changed)?;
    }
    let turned = !repeated && allow_edge && moved >= 6
        && congruent_cuboid(source, &result.verts);
    if !turned && !(uniform && feature) {
        if !allow_edge || moved != 8 {
            return None;
        }
        // A straight box has exactly three pairs of disjoint quads. Group
        // by incidence, never by vertex numbering or rounded displacement.
        let translation = |id: usize| {
            let from = Vec3::from_array(packed[id].map(f64::from));
            let to = result.verts[id];
            (to - from, PackingError::between(from, to))
        };
        let rigid_panel = |ids: &[usize]| {
            let (delta, error) = translation(ids[0]);
            ids[1..].iter().all(|&id| {
                let (other, bound) = translation(id);
                error.union(bound).contains(other - delta)
            })
        };
        if !source.faces.iter().any(|a| {
            if !rigid_panel(&a.verts) {
                return false;
            }
            let side = std::array::from_fn(|i| a.verts.contains(&i));
            // Each cap must reconstruct the same box topology using the
            // opposite cap as its reference, even if neither stayed put.
            source.faces.iter().any(|b| {
                b.verts.iter().all(|&id| !side[id]) && rigid_panel(&b.verts)
            }) && repeated_cap(source, &result, &side).is_some()
                && repeated_cap(source, &result, &side.map(|v| !v)).is_some()
        }) {
            return None;
        }
    }
    let mut used = [false; 6];
    for (i, face) in source.faces.iter().enumerate() {
        let key = face.surface?;
        let index = key.id as usize;
        if std::mem::replace(used.get_mut(index)?, true)
            || !crate::quad_ring::planar_convex_quad(&result, i)
        {
            return None;
        }
        let original = source.surfaces[index];
        let reference = face.verts[0];
        let old_normal = source.face_normal(i);
        let expected = AnalyticSurface::plane(source.verts[reference], old_normal);
        if !original.is_valid() {
            return None;
        }
        // An oblique support created by the previous edit can have a nonzero
        // dot-product residual even when the entire analytic frame is identical.
        // Require exact reconstruction, including the origin and reference axis.
        let reproduced = repeated && original == AnalyticSurface::plane(
            source.verts[reference], if key.same_sense { old_normal } else { -old_normal },
        );
        if !reproduced && (!original.same_oriented_plane(key.same_sense, &expected, true, 0.)
            || face.verts.iter().any(|&v| original.signed_distance(source.verts[v]) != 0.))
        {
            // A previous resize can keep the analytic plane in doubles but
            // store its vertices as f32. Only a proven whole turn may use
            // this witness. Require the exact signed axis and coordinate
            // after packing, without a distance tolerance.
            let AnalyticSurface::Plane { origin, normal, .. } = original else {
                return None;
            };
            let outward = if key.same_sense { normal } else { -normal };
            if !turned || outward != old_normal || face.verts.iter().any(|&v| {
                let p = source.verts[v];
                p != Vec3::from_array(p.to_f32_array().map(f64::from))
                    || (origin.dot(outward) as f32) != (p.dot(outward) as f32)
            }) {
                return None;
            }
        }
        let normal = result.face_normal(i);
        if !turned && normal.dot(old_normal) <= 0. {
            return None;
        }
        let origin = result.verts[reference];
        let plane = AnalyticSurface::plane(origin, if key.same_sense { normal } else { -normal });
        if !plane.is_valid() {
            return None;
        }
        for (v, &p) in result.verts.iter().enumerate() {
            let d = (p - origin).dot(normal);
            if face.verts.contains(&v) {
                if d.abs() > 1e-10 * (p - origin).len() {
                    return None;
                }
            } else if d >= 0. {
                return None;
            }
        }
        // Even a stationary plane may move by the source packing error.
        // Keep its exact frame if all requested corners still lie on it.
        if face.verts.iter().any(|&v| original.signed_distance(result.verts[v]) != 0.) {
            result.surfaces[index] = plane;
        }
    }
    Some(result)
}

/// Build a closed frame along all twelve edges of an axis-aligned box.
///
/// `width` is the full inset span across a shared edge when the adjacent
/// panels are unfolded. The two ridge points at each box corner are also
/// `width` apart, along the unit body diagonal. Each directed panel edge
/// creates two quads, inner then outer, in input face and corner order.
/// Use `source_faces` to assign materials. No corner layers are synthesized.
///
/// Requires six outward quads and a positive width below every side length.
/// Input vertex labels and cyclic face starts are arbitrary.
pub fn box_frame(input: &PolyMesh, width: f64, op_id: u32) -> Result<BoxGrid, String> {
    let panels = box_panels(input)?;
    let bounds = input.aabb();
    let spans = bounds.size().to_array();
    if !(width > 0.0 && spans.iter().all(|&s| s.is_finite() && width < s)) {
        return Err("box frame: width must be positive and smaller than each dimension".into());
    }
    let half = width * 0.5;
    let outward = |v: usize| {
        let p = input.verts[v];
        let sign = |x, lo| if x == lo { -1.0 } else { 1.0 };
        Vec3::new(
            sign(p.x, bounds.min.x),
            sign(p.y, bounds.min.y),
            sign(p.z, bounds.min.z),
        )
    };
    let mut mesh = PolyMesh::new();
    for (panel, &(axis, _)) in input.faces.iter().zip(&panels) {
        for &v in &panel.verts {
            let mut delta = outward(v).to_array();
            delta[axis] = 0.0;
            let [x, y, z] = delta;
            mesh.add_vert(input.verts[v] - Vec3::new(x, y, z) * half);
        }
    }
    let inner = mesh.verts.len();
    let outer = inner + input.verts.len();
    for offset in [-half, half] {
        for (v, &corner) in input.verts.iter().enumerate() {
            let ridge = corner + outward(v).normalized() * offset;
            if !ridge.is_finite()
                || ridge.x == corner.x
                || ridge.y == corner.y
                || ridge.z == corner.z
            {
                return Err("box frame: cannot resolve ridge at this scale".into());
            }
            mesh.add_vert(ridge);
        }
    }
    let mut source_faces = Vec::with_capacity(48);
    for (index, panel) in input.faces.iter().enumerate() {
        for edge in 0..4 {
            let next = (edge + 1) % 4;
            let (a, b) = (4 * index + edge, 4 * index + next);
            let (u, v) = (panel.verts[edge], panel.verts[next]);
            if mesh.verts[a] == mesh.verts[b] {
                return Err("box frame: inset collapses at this scale".into());
            }
            mesh.add_face([a, b, inner + v, inner + u], op_id, None);
            mesh.add_face([b, a, outer + u, outer + v], op_id, None);
            source_faces.extend([index; 2]);
        }
    }
    Ok(BoxGrid { mesh, source_faces })
}

impl BoxGrid {
    /// Resolve each rail corner to the inset endpoint on its own source panel.
    /// Check the paired inner and outer ridges before returning any donors.
    pub fn frame_corner_origins(&self, source: &PolyMesh) -> Result<Vec<[usize; 4]>, String> {
        box_panels(source)?;
        let inner = source.faces.iter().map(|f| f.verts.len()).sum::<usize>();
        let outer = inner + source.verts.len();
        if self.mesh.verts.len() != outer + source.verts.len()
            || self.mesh.faces.len() != 2 * inner
            || self.source_faces.len() != self.mesh.faces.len()
        {
            return Err("invalid box frame dimensions".into());
        }
        let mut rows = Vec::with_capacity(self.mesh.faces.len());
        for (edge, strips) in self.mesh.faces.chunks_exact(2).enumerate() {
            let donor = edge / 4;
            let panel = &source.faces[donor].verts;
            for (side, strip) in strips.iter().enumerate() {
                let [a, b, c, d] = strip.verts.as_slice() else {
                    return Err("expected a quadrilateral rail".into());
                };
                let (a, b) = (*a, *b);
                let ridge = if side == 0 { inner } else { outer };
                let forward = if side == 0 { (a, b) } else { (b, a) };
                if self.source_faces[rows.len()] != donor || a / 4 != donor || b / 4 != donor
                    || forward.0 != edge || forward.1 % 4 != (edge + 1) % 4
                    || *c != ridge + panel[b % 4] || *d != ridge + panel[a % 4]
                {
                    return Err("inconsistent directed rail ancestry".into());
                }
                rows.push([a, b, b, a]);
            }
        }
        Ok(rows)
    }
}

/// Return (scale, translation) for one volume-preserving implicit smoothing
/// step on all eight corners of an axis-aligned box. Apply scale first.
/// The operation is independent of units and preserves the vertex centroid.
///
/// Reference: Blender Authors, GPL-2.0-or-later, Blender fbe6228777e7,
/// MOD_laplaciansmooth.cc (normalized cotangent weights, all axes).
/// Closed form for six rectangles only, with no sparse solver or mesh mutation.
pub fn laplacian_box_transform(input: &PolyMesh, strength: f64) -> Result<(Vec3, Vec3), String> {
    box_panels(input)?;
    if !(0.0..=1.0).contains(&strength) {
        return Err("box smoothing: expected strength in [0, 1]".into());
    }
    let bounds = input.aabb();
    let [x, y, z] = bounds.size().to_array();
    // Two adjacent rectangles contribute to each axis edge. The diagonals
    // have zero cotangent weight because the opposite angle is right.
    let weights = [(y + z) / x, (z + x) / y, (x + y) / z];
    let sum = weights.iter().sum::<f64>();
    if !sum.is_finite() || weights.iter().any(|&w| w <= 0.0) {
        return Err("box smoothing: invalid aspect ratio".into());
    }
    // A centered coordinate flips sign only across its own axis edge.
    // Invert its eigenvalue, then restore the determinant to one.
    let shrink = weights.map(|w| (1.0 + 2.0 * strength * (w / sum)).recip());
    let uniform = shrink.iter().product::<f64>().cbrt();
    let scale = shrink.map(|s| s / uniform);
    let center = bounds.center().to_array();
    let offset = std::array::from_fn(|i| center[i] * (1.0 - scale[i]));
    let translation = Vec3::from_array(offset);
    if !translation.is_finite() {
        return Err("box smoothing: non-finite translation".into());
    }
    Ok((Vec3::from_array(scale), translation))
}

/// An unchanged directed cuboid can rotate through a right angle without
/// reversing a panel. Prove the whole shape, including handedness, before
/// comparing corresponding normals in different frames.
pub(crate) fn congruent_cuboid(source: &PolyMesh, points: &[Vec3]) -> bool {
    if source.verts.len() != 8 || points.len() != 8 || source.faces.len() != 6 {
        return false;
    }
    let mut sample = source.clone();
    let mut error = 0.0;
    for vertices in [source.verts.as_slice(), points] {
        let mut peak = 0f32;
        for (out, &p) in sample.verts.iter_mut().zip(vertices) {
            let xyz = p.to_f32_array();
            *out = Vec3::from_array(xyz.map(f64::from));
            for x in xyz {
                peak = peak.max(x.abs());
            }
        }
        if check_packed_cuboid(&sample).is_err() {
            return false;
        }
        error += 2. * f64::from(peak.next_up() - peak);
    }
    for i in 0..8 {
        for j in 0..i {
            let before = (source.verts[i] - source.verts[j]).len();
            let after = (points[i] - points[j]).len();
            if (before - after).abs() > error.min(before * 1e-5) {
                return false;
            }
        }
    }
    true
}

/// Check an outward cuboid after a rigid transform and f32 storage.
/// Allows four steps of the largest packed magnitude along each world
/// axis for rectangle and support-plane tests. Does not alter coordinates
/// or enable axis-aligned grid operations on a rotated mesh.
///
/// ```
/// use sculta_core::{primitives::make_box, box_grid::check_packed_cuboid};
/// let mut m = make_box(2., 3., 1., 0);
/// for p in &mut m.verts {
///     (p.x, p.y) = ((0.8*p.x-0.6*p.y) as f32 as f64, (0.6*p.x+0.8*p.y) as f32 as f64);
/// }
/// assert!(check_packed_cuboid(&m).is_ok());
/// m.verts[0].z += 0.01;
/// assert!(check_packed_cuboid(&m).is_err());
/// ```
pub fn check_packed_cuboid(mesh: &PolyMesh) -> Result<(), String> {
    if mesh.verts.len() != 8 || mesh.faces.len() != 6 {
        return Err("expected eight corners and six panels".into());
    }
    let mut peak = [0f32; 3];
    for point in &mesh.verts {
        for (limit, x) in peak.iter_mut().zip(point.to_array()) {
            let value = x.abs() as f32;
            if value >= f32::MAX || f64::from(value) != x.abs() {
                return Err("expected finite packed corners".into());
            }
            *limit = limit.max(value);
        }
    }
    let envelope = peak.map(|x| 4.0 * f64::from(f32::from_bits(x.to_bits() + 1) - x));
    let bound = |v: Vec3| v.to_array().into_iter().zip(envelope)
        .map(|(x, e)| x.abs() * e).sum::<f64>();
    let mut uses = [0; 8];
    for (i, face) in mesh.faces.iter().enumerate() {
        let ids: [usize; 4] = face.verts.as_slice().try_into().map_err(|_| "expected quads")?;
        for (j, &v) in ids.iter().enumerate() {
            if v >= 8 || ids[..j].contains(&v) {
                return Err("invalid panel index".into());
            }
            uses[v] += 1;
        }
        let [a,b,c,d] = ids.map(|id| mesh.verts[id]);
        let (u, v) = (b-a, d-a);
        if (u+v-(c-a)).to_array().into_iter().zip(envelope).any(|(x,e)| x.abs() > e)
            || u.dot(v).abs() > bound(u) + bound(v) {
            return Err("nonrectangular panel".into());
        }
        let n = mesh.face_normal(i);
        let tolerance = bound(n);
        for (id, p) in mesh.verts.iter().enumerate() {
            let height = (*p-a).dot(n);
            let outside = if ids.contains(&id) { height.abs() > tolerance } else { height >= -tolerance };
            if outside {
                return Err("expected an outward supporting rectangle".into());
            }
        }
        if !mesh.faces.iter().any(|other| other.verts.iter().all(|id| !ids.contains(id))) {
            return Err("missing opposite panel".into());
        }
    }
    let topology = mesh.build_adjacency().surface_report()?;
    if uses != [3; 8] || topology.boundary_edges != 0 || topology.overused_edges != 0
        || topology.inconsistent_edges != 0 || !topology.disconnected_fans.is_empty() {
        return Err("invalid cuboid connectivity".into());
    }
    Ok(())
}

/// Check stored box stations independently of the Pipe scale/rotation sequence.
/// Coordinates are in metres with Z up. Input points are the eight corners of
/// a previously validated, axis-aligned box, in the same order as both samples.
pub enum BoxMotion {
    Segment {
        start: Vec3,
        end: Vec3,
    },
    Smooth {
        scale: Vec3,
        shift: Vec3,
        centered: bool,
    },
}

impl BoxMotion {
    pub fn check_smoothing_area(size: Vec3) -> Result<(), String> {
        let [x, y, z] = size.to_array();
        if !size.is_finite() || x.min(y).min(z) <= 0.0 || (x * y).min(y * z).min(z * x) < 2e-5 {
            return Err("the corner triangles are below the smoothing area threshold".into());
        }
        Ok(())
    }

    pub fn check(
        self,
        original: [Vec3; 8],
        previous: [Vec3; 8],
        stored: [Vec3; 8],
    ) -> Result<(), String> {
        use crate::spatial::Envelope;
        let bounds = Envelope::measure(original)?;
        let result = Envelope::measure(stored)?;
        if bounds.shortest <= 0.0 || previous.iter().any(|v| !v.is_finite()) {
            return Err("invalid box stations".into());
        }
        let (expected, span) = match self {
            Self::Segment { start, end } => {
                let delta = end - start;
                let length = delta.len();
                if !delta.is_finite()
                    || delta.x <= 0.0
                    || start.z != 0.0
                    || end.z != 0.0
                    || !(0.1..=10.0).contains(&(length / bounds.size.x))
                {
                    return Err(
                        "expected a horizontal +X path within the box stretch limits".into(),
                    );
                }
                let side = Vec3::Z.cross(delta / length);
                let samples = original.map(|p| {
                    let station = if p.x == bounds.bounds.min.x {
                        start
                    } else {
                        end
                    };
                    station + side * p.y + Vec3::Z * p.z
                });
                (samples, length)
            }
            Self::Smooth {
                scale,
                shift,
                centered,
            } => {
                Self::check_smoothing_area(bounds.size)?;
                if bounds.volume <= 0.0 || (result.volume / bounds.volume - 1.0).abs() > 1e-5 {
                    return Err("the stored micrometre grid would lose too much volume".into());
                }
                if centered {
                    let mean =
                        |rows: [Vec3; 8]| rows.into_iter().fold(Vec3::ZERO, |a, b| a + b) / 8.0;
                    let old = mean(original);
                    let drift = mean(stored) - old;
                    if drift
                        .to_array()
                        .into_iter()
                        .zip(old.to_array())
                        .any(|(d, c)| d.abs() > 5e-7 + 2e-7 * c.abs())
                    {
                        return Err("the stored Laplacian result moved the vertex centroid".into());
                    }
                }
                let samples = original
                    .map(|p| Vec3::new(p.x * scale.x, p.y * scale.y, p.z * scale.z) + shift);
                (samples, bounds.longest)
            }
        };
        if !span.is_finite() || expected.iter().any(|p| !p.is_finite()) {
            return Err("invalid transformed box".into());
        }
        // SPM1 rounds to micrometres before float32 storage.
        let peak = original
            .iter()
            .chain(&expected)
            .flat_map(|p| p.to_array())
            .fold(span, |v, x| v.max(x.abs()));
        let tolerance = 5e-7 + f64::from(f32::EPSILON) * peak;
        let matches = |rows: [Vec3; 8]| {
            rows.into_iter()
                .zip(expected)
                .all(|(p, q)| (p - q).to_array().iter().all(|d| d.abs() <= tolerance))
        };
        if !matches(stored) || matches(previous) {
            return Err(
                "the modifier must move the box while keeping all original corner stations".into(),
            );
        }
        Ok(())
    }
}

/// Ordered ancestry of an inward offset of five orthogonal panels.
pub struct OpenBoxShell {
    pub walls: Vec<usize>,
    /// Original point index, plus eight for its inset counterpart.
    pub stations: Vec<usize>,
    pub donors: Vec<usize>,
    pub rim: Vec<usize>,
}

/// Select the surviving walls before an inward offset. Opposing linings
/// must leave positive space along every axis, including the opening.
pub fn open_box_walls(
    source: &PolyMesh,
    axis: usize,
    thickness: f64,
) -> Result<Vec<usize>, String> {
    let planes = box_panels(source)?;
    let spans = source.aabb().size().to_array();
    if axis >= 3 || !thickness.is_finite() || thickness <= 0.
        || spans.iter().any(|&span| span <= 2. * thickness)
    {
        return Err("expected an open box with room for an even inset".into());
    }
    Ok(planes.into_iter().enumerate()
        .filter_map(|(i, plane)| (plane != (axis, 1)).then_some(i))
        .collect())
}

/// Check the stored surface independently of the offset solver. Each wall,
/// lining and rim is either one directed quad or two triangles on one diagonal.
pub fn open_box_shell(
    source: &PolyMesh,
    stored: &PolyMesh,
    normals: &[[f64; 3]],
    axis: usize,
    thickness: f64,
) -> Result<OpenBoxShell, String> {
    let walls = open_box_walls(source, axis, thickness)?;
    let bounds = source.aabb();
    let low = bounds.min.to_array();
    let high = bounds.max.to_array();
    if stored.verts.len() != 16 || !matches!(stored.faces.len(), 14 | 28)
    {
        return Err("expected an open box with room for an even inset".into());
    }
    let width = if stored.faces.len() == 14 { 4 } else { 3 };
    if normals.len() != width * stored.faces.len() {
        return Err("missing shell corner normals".into());
    }
    let mut expected = Vec::with_capacity(16);
    expected.extend(source.verts.iter().map(|p| p.to_array()));
    for point in &source.verts {
        let mut p = point.to_array();
        for k in 0..3 {
            if p[k] == low[k] {
                p[k] += thickness;
            } else if k != axis {
                p[k] -= thickness;
            }
        }
        expected.push(p);
    }
    let mut stations = Vec::with_capacity(16);
    let mut used = [false; 16];
    for point in &stored.verts {
        let p = point.to_array();
        let mut candidates = expected.iter().enumerate().filter(|(_, q)| {
            (0..3).all(|k| (p[k] - q[k]).abs() <= 6e-7 + 2e-7 * q[k].abs())
        });
        let (id, q) = candidates.next().ok_or("missing offset plane")?;
        if candidates.next().is_some() || std::mem::replace(&mut used[id], true)
            || (id < 8 && p != *q) || (q[axis] == high[axis] && p[axis] != high[axis])
        {
            return Err("ambiguous shell station or displaced exterior or rim".into());
        }
        stations.push(id);
    }
    let mut panels = Vec::new();
    for &i in &walls {
        let ring: [usize; 4] = source.faces[i].verts.as_slice().try_into().unwrap();
        panels.push((ring, i, false));
        let mut lining = ring.map(|v| v + 8);
        lining.reverse();
        panels.push((lining, i, false));
        for j in 0..4 {
            let (a, b) = (ring[j], ring[(j + 1) % 4]);
            if expected[a][axis] == high[axis] && expected[b][axis] == high[axis] {
                panels.push(([b, a, a + 8, b + 8], i, true));
            }
        }
    }
    let mut coverage = vec![0u8; panels.len()];
    let mut donors = Vec::new();
    let mut rim = Vec::new();
    for (i, face) in stored.faces.iter().enumerate() {
        if face.verts.len() != width || face.verts.iter().any(|&v| v >= 16) {
            return Err("invalid shell ring".into());
        }
        let ids: Vec<_> = face.verts.iter().map(|&v| stations[v]).collect();
        let (index, (ring, donor, strip)) = panels.iter().enumerate()
            .find(|(_, (ring, _, _))| ids.iter().all(|v| ring.contains(v)))
            .ok_or("shell face crossed a panel boundary")?;
        // A triangle begins at the first of three consecutive corners,
        // up to rotation. Its mate must begin two corners further on.
        let start = (0..4).find(|&j| (0..width).any(|r| {
            (0..width).all(|k| ids[(r + k) % width] == ring[(j + k) % 4])
        })).ok_or("reversed or folded shell panel")?;
        let bit = if width == 4 { 15 } else { 1 << start };
        if coverage[index] & bit != 0 { return Err("duplicate shell face".into()); }
        coverage[index] |= bit;
        let [a, b, c, _] = ring.map(|v| Vec3::from_array(expected[v]));
        let n = (b - a).cross(c - a).normalized();
        let [a, b, c] = [0, 1, 2].map(|j| stored.verts[face.verts[j]]);
        let actual = (b - a).cross(c - a).normalized();
        if !actual.is_finite() || actual.dot(n) < 0.999999
            || normals[i * width..(i + 1) * width].iter().any(|p| {
                (0..3).any(|k| !p[k].is_finite()
                    || (p[k] - actual.to_array()[k]).abs() > 1e-6 + 1e-5 * actual.to_array()[k].abs())
            })
        {
            return Err("expected flat directed shell normals".into());
        }
        donors.push(*donor);
        if *strip { rim.push(i); }
    }
    if coverage.len() != 14 || coverage.iter().any(|&m| {
        if width == 4 { m != 15 } else { m != 5 && m != 10 }
    }) {
        return Err("incomplete or overlapping shell panels".into());
    }
    Ok(OpenBoxShell { walls, stations, donors, rim })
}

/// Box-panel corner layers after a bevel or a through slot.
pub struct PanelTransfer {
    pub parents: Vec<Vec<usize>>,
    pub normals: Vec<[f64; 3]>,
    pub uv: Vec<[f64; 2]>,
}

fn convex_texels<T>(ring: &[[T; 2]], floor: T) -> bool
where
    T: Copy + PartialOrd + std::ops::Mul<Output = T> + std::ops::Sub<Output = T>
        + std::ops::Neg<Output = T>,
{
    let n = ring.len();
    let turn = |i: usize| {
        let [u, v] = ring[i];
        let [a, b] = ring[(i + 1) % n];
        let [c, d] = ring[(i + n - 1) % n];
        (a - u) * (d - v) - (b - v) * (c - u)
    };
    (0..n).all(|i| turn(i) > floor) || (0..n).all(|i| turn(i) < -floor)
}

impl PanelTransfer {
    fn new() -> Self {
        Self { parents: Vec::new(), normals: Vec::new(), uv: Vec::new() }
    }

    fn append(
        &mut self,
        fields: &[crate::boundary::CornerField],
        parents: Vec<usize>,
        points: &[Vec3],
        normal: Vec3,
        bevel: bool,
    ) -> Result<(), String> {
        let samples = fields.get(parents[0]).ok_or("missing donor chart")?
            .sample(points, 2e-6, 2e-5).ok_or("donor chart does not cover panel")?;
        let start = self.uv.len();
        for row in samples {
            let [u, v] = row.as_slice() else { return Err("expected UV pairs".into()); };
            self.uv.push([*u, *v]);
            self.normals.push(normal.to_array());
        }
        if bevel {
            let packed: Vec<_> = self.uv[start..].iter().map(|p| p.map(|x| x as f32)).collect();
            if !convex_texels(&packed, 1e-12) {
                return Err("collapsed or folded bevel UV chart".into());
            }
        }
        self.parents.push(parents);
        Ok(())
    }
}

fn stored_panel(mesh: &PolyMesh, i: usize) -> Result<(Vec<Vec3>, Vec3, f64), String> {
    let ids = &mesh.faces[i].verts;
    if ids.len() < 3 || ids.len() > mesh.verts.len() || ids.iter().any(|&v| v >= mesh.verts.len()) {
        return Err("invalid stored panel".into());
    }
    let points: Vec<_> = ids.iter().map(|&v| mesh.verts[v]).collect();
    let ring: Vec<_> = points.iter().map(|p| p.to_array()).collect();
    let frame = crate::boundary::PolygonFrame::measure(&ring, true, 1e-14)?;
    Ok((points, frame.normal, frame.magnitude))
}

/// Resolve the three trimmed stations at every original corner. Each belongs
/// to exactly one retained panel, two strips and one triangular corner.
pub fn chamfer_panels(
    source: &PolyMesh,
    stored: &PolyMesh,
    fields: &[crate::boundary::CornerField],
    amount: f64,
) -> Result<(Vec<[usize; 2]>, PanelTransfer), String> {
    let planes = box_panels(source)?;
    let bounds = source.aabb();
    if !amount.is_finite() || amount <= 0. || (bounds.max - bounds.min).to_array()
        .iter().any(|&d| d <= amount * 2.) || stored.verts.len() != 24 || stored.faces.len() != 26
    {
        return Err("expected a full box chamfer".into());
    }
    let mut stations = vec![[usize::MAX; 2]; 24];
    let mut counts = [0; 8];
    let mut transfer = PanelTransfer::new();
    for (i, face) in stored.faces.iter().enumerate() {
        let (points, normal, area) = stored_panel(stored, i)?;
        if area <= 1e-12 || points.len() != if i < 18 { 4 } else { 3 } {
            return Err("collapsed or malformed bevel face".into());
        }
        let mut parents = Vec::new();
        for &v in &face.verts {
            if i < 6 {
                let p = stored.verts[v].to_array();
                let mut candidates = source.verts.iter().enumerate().filter(|(_, origin)| {
                    let mut delta = std::array::from_fn::<_, 3, _>(|k| (p[k] - origin.to_array()[k]).abs());
                    delta.sort_by(f64::total_cmp);
                    delta[0] <= 2e-6 && (delta[1] - amount).abs() <= 2e-6
                        && (delta[2] - amount).abs() <= 2e-6
                });
                let (corner, origin) = candidates.next().ok_or("incorrect stored bevel width")?;
                let axis = planes[i].0;
                if candidates.next().is_some() || stations[v][0] != usize::MAX
                    || !source.faces[i].verts.contains(&corner)
                    || (p[axis] - origin.to_array()[axis]).abs() > 2e-6
                {
                    return Err("ambiguous bevel station".into());
                }
                stations[v] = [i, corner];
                counts[corner] += 1;
            }
            parents.push(stations[v][0]);
        }
        parents.sort_unstable();
        parents.dedup();
        if parents.len() != if i < 6 { 1 } else if i < 18 { 2 } else { 3 } {
            return Err("ambiguous bevel chart ancestry".into());
        }
        transfer.append(fields, parents, &points, normal, true)?;
    }
    if counts != [3; 8] {
        return Err("missing bevel station".into());
    }
    Ok((stations, transfer))
}

/// Rectangular cutter on the upper Y plane, spanning both Z planes.
pub struct ThroughSlot<'a> {
    source: &'a PolyMesh,
    pub center: [f64; 3],
    pub extent: [f64; 3],
    low: Vec3,
    high: Vec3,
    axes: Vec<(usize, usize)>,
}

pub struct SlotTransfer {
    pub addresses: Vec<[usize; 3]>,
    pub cuts: Vec<usize>,
    pub retained: Vec<(usize, usize)>,
    pub layers: PanelTransfer,
}

impl<'a> ThroughSlot<'a> {
    pub fn plan(
        source: &'a PolyMesh,
        charts: &[[[f64; 2]; 4]; 6],
        deep: bool,
    ) -> Result<Self, String> {
        let axes = box_panels(source)?;
        let bounds = source.aabb();
        let size = bounds.max - bounds.min;
        if size.to_array().iter().any(|d| !(0.01..=100.).contains(d))
            || charts.iter().any(|uv| !convex_texels(uv, 1e-10))
        {
            return Err("expected convex box charts and dimensions from 10 mm to 100 m".into());
        }
        let mut center = ((bounds.min + bounds.max) * 0.5).to_array();
        center[1] = bounds.max.y;
        let extent = [size.x / 4., if deep { size.y } else { size.y / 2. }, size.z * 2.];
        Ok(Self { source, center, extent, low: bounds.min, high: bounds.max, axes })
    }

    pub fn inspect(
        &self,
        stored: &PolyMesh,
        fields: &[crate::boundary::CornerField],
        tags: &[String],
        slots: &[usize],
    ) -> Result<SlotTransfer, String> {
        let source = self.source;
        if stored.verts.len() != 24 || stored.faces.len() != 18 || tags.len() != 18 || slots.len() != 18 {
            return Err("expected the through-slot topology".into());
        }
        let depth = self.extent[1] / 2.;
        let half = self.extent[0] / 2.;
        let grid: [&[f64]; 3] = [
            &[self.low.x, self.center[0] - half, self.center[0] + half, self.high.x],
            &[self.low.y, self.high.y - depth, self.high.y],
            &[self.low.z, self.high.z],
        ];
        let mut addresses = vec![[0; 3]; 24];
        for (k, expected) in grid.iter().enumerate() {
            let mut values: Vec<_> = stored.verts.iter().map(|p| p.to_array()[k]).collect();
            values.sort_by(f64::total_cmp);
            values.dedup();
            if values.len() != expected.len() || values.iter().zip(*expected)
                .any(|(&a, &b)| !a.is_finite() || (a - b).abs() > 1e-6)
            {
                return Err("stored stations differ from the inspected cutter".into());
            }
            for (p, address) in stored.verts.iter().zip(&mut addresses) {
                address[k] = values.iter().position(|&x| x == p.to_array()[k]).ok_or("missing station")?;
            }
        }
        if addresses.iter().enumerate().any(|(i, a)| addresses[..i].contains(a)) {
            return Err("duplicate slot station".into());
        }
        let mut retained = Vec::new();
        for (i, p) in source.verts.iter().enumerate() {
            let j = stored.verts.iter().position(|q| p.to_array() == q.to_array())
                .ok_or("missing original box corner")?;
            retained.push((j, i));
        }
        let mut cuts = Vec::new();
        let mut volume = 0.;
        let mut layers = PanelTransfer::new();
        for i in 0..18 {
            let (points, normal, area) = stored_panel(stored, i)?;
            volume += area * normal.dot(points[0] - self.low) / 6.;
            let donor = self.axes.iter().position(|&(axis, side)| {
                let mut n = [0.; 3];
                n[axis] = if side == 0 { -1. } else { 1. };
                normal.to_array() == n
            }).ok_or("missing directed slot donor")?;
            if tags[i] == "imported" {
                let origin = source.verts[source.faces[donor].verts[0]];
                if slots[i] != 0 || points.iter().any(|&p| (p - origin).dot(normal).abs() > 1e-6) {
                    return Err("trimmed panel left its original surface".into());
                }
            } else {
                let (axis, station, sign) = match tags[i].as_str() {
                    "left" => (0, 1, 1.),
                    "right" => (0, 2, -1.),
                    "bottom" => (1, 1, 1.),
                    _ => return Err("unexpected slot tag".into()),
                };
                if normal.to_array()[axis] != sign || stored.faces[i].verts.iter()
                    .any(|&v| addresses[v][axis] != station)
                {
                    return Err("unexpected tool plane or winding".into());
                }
                cuts.push(i);
            }
            layers.append(fields, vec![donor], &points, normal, false)?;
        }
        let size = self.high - self.low;
        let expected = size.x * size.y * size.z - self.extent[0] * depth * size.z;
        if cuts.len() != 3 || ["left", "right", "bottom"].iter().any(|tag| !tags.iter().any(|t| t == tag))
            || !volume.is_finite() || (volume - expected).abs() > 1e-12 + 2e-5 * expected.abs()
        {
            return Err("the slot changed its walls or expected volume".into());
        }
        Ok(SlotTransfer { addresses, cuts, retained, layers })
    }
}

/// Equal radii on the two axes perpendicular to the link.
pub fn square_profile(radius: f64) -> Result<[[f64; 2]; 4], String> {
    let r = radius;
    if !r.is_finite() || r <= 0. {
        return Err("expected positive skin radius".into());
    }
    Ok([[-r, -r], [r, -r], [r, r], [-r, r]])
}

/// Preserve the original sign and alignment test on stored quads without
/// replacing supplied face directions by normals recalculated after rounding.
pub fn check_stored_quads(
    mesh: &PolyMesh,
    normals: &[[f64; 3]],
) -> Result<(), String> {
    if mesh.faces.is_empty() || mesh.faces.len() != normals.len() {
        return Err("expected one direction per stored quad".into());
    }
    for (face, &normal) in mesh.faces.iter().zip(normals) {
        let ring: [usize; 4] = face.verts.as_slice().try_into().map_err(|_| "expected stored quad")?;
        if ring.iter().any(|&v| v >= mesh.verts.len()) {
            return Err("invalid stored corner".into());
        }
        let points = ring.map(|v| mesh.verts[v].to_array());
        let vector = Vec3::from_array(crate::boundary::polygon_vector(points, true));
        let magnitude = vector.len();
        let n = Vec3::from_array(normal);
        if !n.is_finite() || !magnitude.is_finite() || magnitude == 0.
            || vector.dot(n) < 0.999999 * magnitude
        {
            return Err("the stored mesh would lose its face directions".into());
        }
    }
    Ok(())
}

/// Recover station IDs and sample the six original charts along a single
/// axis-aligned link. The station numbers follow the directed source edge.
pub fn skin_panels(
    source: &PolyMesh,
    edge: [usize; 2],
    radius: f64,
    stored: &PolyMesh,
    normals: &[[f64; 3]],
    fields: &[crate::boundary::CornerField],
) -> Result<(Vec<[i32; 3]>, PanelTransfer), String> {
    let axes = box_panels(source)?;
    let path = source.skin_link_path(edge, radius)?;
    let count = path.len();
    let nf = 4 * (count - 1) + 2;
    if !(2..=17).contains(&count) || stored.verts.len() != count * 4
        || stored.faces.len() != nf || normals.len() != 4 * nf
    {
        return Err("unexpected skin stations or corners".into());
    }
    let start = path[0].to_array();
    let end = path[count - 1].to_array();
    let axis = (0..3).find(|&k| start[k] != end[k]).ok_or("collapsed skin edge")?;
    let mut addresses = Vec::new();
    for point in &stored.verts {
        if !point.is_finite() { return Err("nonfinite skin point".into()); }
        let p = point.to_array();
        let distance = |q: &Vec3| (q.to_array()[axis] - p[axis]).abs();
        let (id, station) = path.iter().enumerate()
            .min_by(|(_, a), (_, b)| distance(a).total_cmp(&distance(b))).ok_or("empty skin link")?;
        if distance(station) > 6e-7 + 2e-7 * p[axis].abs() {
            return Err("skin point left its station".into());
        }
        let mut address = [id as i32, 0, 0];
        let mut next = 1;
        for k in 0..3 {
            if k == axis { continue; }
            let delta = p[k] - start[k];
            if (delta.abs() - radius).abs() > 1e-6 {
                return Err("skin point left its square section".into());
            }
            address[next] = if delta < 0. { -1 } else { 1 };
            next += 1;
        }
        if addresses.contains(&address) { return Err("duplicate skin corner".into()); }
        addresses.push(address);
    }
    let before = source.aabb();
    let after = stored.aabb();
    let span = (after.max - after.min).to_array();
    let size = (before.max - before.min).to_array();
    if span.iter().any(|&d| d <= 0.) { return Err("collapsed skin extent".into()); }
    let mut layers = PanelTransfer::new();
    for (i, face) in stored.faces.iter().enumerate() {
        if face.verts.len() != 4 { return Err("expected skin quad".into()); }
        let (points, normal, _) = stored_panel(stored, i)?;
        let n = normal.to_array();
        let near = |a: [f64; 3], b: [f64; 3]| (0..3).all(|k| {
            (a[k] - b[k]).abs() <= 1e-6 + 1e-5 * b[k].abs()
        });
        if normals[4*i..4*i+4].iter().any(|&p| !near(n, p)) {
            return Err("expected flat skin wall normals".into());
        }
        let donor = axes.iter().position(|&(k, side)| {
            let mut direction = [0.; 3];
            direction[k] = if side == 0 { -1. } else { 1. };
            near(direction, n)
        }).ok_or("missing skin panel direction")?;
        let mapped: Vec<_> = points.iter().map(|&p| {
            let delta = (p - after.min).to_array();
            Vec3::from_array(std::array::from_fn(|k| before.min.to_array()[k] + delta[k] / span[k] * size[k]))
        }).collect();
        layers.append(fields, vec![donor], &mapped, normal, false)?;
    }
    Ok((addresses, layers))
}

/// Rectangular section of a closed revolution. Source coordinates use the
/// kernel's Z-up frame. Stored positions and normals use the Y-up frame.
pub struct RadialSection {
    pub profile: [[f64; 2]; 4],
    order: [usize; 4],
    source: [[f64; 3]; 4],
}

pub struct RevolutionMap {
    pub stations: Vec<[usize; 2]>,
    pub edges: Vec<[usize; 2]>,
    pub corners: Vec<usize>,
}

impl RadialSection {
    pub fn new(source: [[f64; 3]; 4]) -> Result<Self, String> {
        if source.iter().any(|p| p[2] != 0. || p[1] < 0.001 || !p.iter().all(|x| x.is_finite())) {
            return Err("select a radial panel on the zero plane".into());
        }
        let lo = |k: usize| source.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min);
        let hi = |k: usize| source.iter().map(|p| p[k]).fold(f64::NEG_INFINITY, f64::max);
        if lo(0) == hi(0) || lo(1) == hi(1) {
            return Err("collapsed radial section".into());
        }
        let profile = [[lo(1), lo(0)], [hi(1), lo(0)], [hi(1), hi(0)], [lo(1), hi(0)]];
        let mut order = [0; 4];
        for (i, [r, x]) in profile.into_iter().enumerate() {
            order[i] = source.iter().position(|p| *p == [x, r, 0.]).ok_or("missing radial corner")?;
        }
        if (0..4).any(|k| order[k].abs_diff(order[(k + 1) % 4]) == 2) {
            return Err("crossed radial perimeter".into());
        }
        Ok(Self { profile, order, source })
    }

    /// Keep analytic cylinder samples. Their alignment with the directed
    /// chord, not equality to the flat polygon normal, certifies the sweep.
    pub fn inspect(
        &self,
        mesh: &PolyMesh,
        steps: usize,
        normals: &[[f64; 3]],
    ) -> Result<RevolutionMap, String> {
        if !matches!(steps, 8 | 16) || mesh.verts.len() != 4 * steps
            || mesh.faces.len() != 4 * steps || normals.len() != 16 * steps
        {
            return Err("expected four complete revolution bands".into());
        }
        let mut stations = vec![[usize::MAX; 2]; mesh.verts.len()];
        let mut owners = vec![usize::MAX; mesh.verts.len()];
        let mut edges = Vec::new();
        let mut corners = Vec::new();
        for (i, face) in mesh.faces.iter().enumerate() {
            let band = i / steps;
            let j = i % steps;
            let next = (j + 1) % steps;
            let a = self.order[band];
            let b = self.order[(band + 1) % 4];
            edges.push([a, b]);
            if face.verts.len() != 4 { return Err("expected a revolution quad".into()); }
            for (&v, address) in face.verts.iter().zip([[a, j], [a, next], [b, next], [b, j]]) {
                let [corner, step] = address;
                let id = corner * steps + step;
                if v >= stations.len() || (owners[id] != usize::MAX && owners[id] != v)
                    || (stations[v][0] != usize::MAX && stations[v] != address)
                {
                    return Err("inconsistent revolution junction".into());
                }
                owners[id] = v;
                stations[v] = address;
                corners.push(corner);
            }
            let [p, q, r] = [0, 1, 2].map(|k| mesh.verts[face.verts[k]]);
            let axis = (q - p).cross(r - p).normalized();
            for &sample in &normals[4*i..4*i+4] {
                let n = Vec3::from_array(sample);
                if !n.is_finite() || (n.len() - 1.).abs() > 1.1e-5 || axis.dot(n) <= 0.97 {
                    return Err("revolved normal disagrees with wall winding".into());
                }
            }
        }
        for (&[corner, step], p) in stations.iter().zip(&mesh.verts) {
            let [x, radius, _] = *self.source.get(corner).ok_or("unused revolution point")?;
            let (sin, cos) = (step as f64 * std::f64::consts::TAU / steps as f64).sin_cos();
            let expected = [x, radius * sin, -radius * cos];
            if !p.is_finite() || (0..3).any(|k| {
                (p.to_array()[k] - expected[k]).abs() > 6e-7 + 2e-7 * expected[k].abs()
            }) {
                return Err("revolution stations disagree with the original profile".into());
            }
        }
        Ok(RevolutionMap { stations, edges, corners })
    }
}

/// Exact ancestry on the stored dual grid. The original eight corner IDs
/// drive selection. Retained IDs for a revision refer to the preceding grid.
pub struct GridTransfer {
    pub original: Vec<(usize, usize)>,
    pub points: Vec<(usize, usize)>,
    pub faces: Vec<(usize, usize)>,
    pub edges: Vec<[usize; 2]>,
    pub uv: Vec<[f64; 2]>,
}

fn exact_grid(mesh: &PolyMesh) -> Result<HashMap<[u64; 3], usize>, String> {
    let mut ids = HashMap::with_capacity(mesh.verts.len());
    for (i, p) in mesh.verts.iter().enumerate() {
        let key = p.to_array().map(|x| if x == 0. { 0 } else { x.to_bits() });
        if !p.is_finite() || ids.insert(key, i).is_some() {
            return Err("invalid or duplicate grid station".into());
        }
    }
    Ok(ids)
}

fn grid_quad(mesh: &PolyMesh, i: usize) -> Result<[usize; 4], String> {
    let q: [usize; 4] = mesh.faces[i].verts.as_slice().try_into().map_err(|_| "expected a grid quad")?;
    if q.iter().enumerate().any(|(i, v)| *v >= mesh.verts.len() || q[..i].contains(v)) {
        return Err("invalid grid quad".into());
    }
    Ok(q)
}

fn grid_borders(
    source: &PolyMesh,
    stored: &PolyMesh,
    donors: &[usize],
    selected: &[[usize; 2]],
) -> Result<Vec<[usize; 2]>, String> {
    if selected.is_empty() { return Ok(Vec::new()); }
    let edges = |m: &PolyMesh| crate::boundary::polygon_edges(m.faces.iter().map(|q| q.verts.as_slice()));
    let old = edges(source)?;
    let mut borders = HashMap::new();
    for &edge in selected {
        let mut key = edge;
        key.sort_unstable();
        let id = old.edges.iter().position(|&e| e == key).ok_or("missing selected box edge")?;
        let mut pair = old.owners[id].clone();
        pair.sort_unstable();
        borders.insert(pair, false);
    }
    let new = edges(stored)?;
    let mut result = Vec::new();
    for (edge, owners) in new.edges.into_iter().zip(new.owners) {
        let mut pair: Vec<_> = owners.into_iter().map(|i| donors[i]).collect();
        pair.sort_unstable();
        if let Some(found) = borders.get_mut(&pair) {
            *found = true;
            result.push(edge);
        }
    }
    if borders.values().any(|&v| !v) { return Err("selected box edge lost its panel boundary".into()); }
    Ok(result)
}

/// Sample each directed chart in the exact parameterization of the source
/// rectangle, after rounding to the saved mesh representation.
pub fn transfer_grid(
    source: &PolyMesh,
    previous: &PolyMesh,
    stored: &PolyMesh,
    donors: &[usize],
    normals: &[[f64; 3]],
    charts: &[[[f64; 2]; 4]; 6],
    selected: &[[usize; 2]],
) -> Result<GridTransfer, String> {
    box_panels(source)?;
    if stored.faces.len() != donors.len() || donors.len() != normals.len()
        || stored.verts.len() != donors.len() + 2 || previous.verts.len() >= stored.verts.len()
        || charts.iter().flatten().flatten().any(|x| !x.is_finite())
    {
        return Err("expected a finer dual grid and its panel sources".into());
    }
    let current = exact_grid(stored)?;
    let remap = |mesh: &PolyMesh| -> Result<Vec<_>, String> {
        let mut pairs: Vec<_> = exact_grid(mesh)?.into_iter()
            .filter_map(|(key, id)| current.get(&key).map(|&v| (v, id))).collect();
        pairs.sort_unstable();
        Ok(pairs)
    };
    let original = remap(source)?;
    if original.len() != 8 { return Err("missing original box corner".into()); }
    let points = remap(previous)?;
    let mut kept = vec![None; stored.verts.len()];
    for &(new, old) in &points { kept[new] = Some(old); }
    let mut previous_faces = HashMap::new();
    for i in 0..previous.faces.len() {
        let mut key = grid_quad(previous, i)?;
        key.sort_unstable();
        if previous_faces.insert(key, i).is_some() { return Err("duplicate previous grid face".into()); }
    }
    let mut faces = Vec::new();
    let mut uv = Vec::with_capacity(stored.faces.len() * 4);
    for (i, &id) in donors.iter().enumerate() {
        let quad = grid_quad(stored, i)?;
        if let [Some(a), Some(b), Some(c), Some(d)] = quad.map(|v| kept[v]) {
            let mut key = [a, b, c, d];
            key.sort_unstable();
            if let Some(&j) = previous_faces.get(&key) { faces.push((i, j)); }
        }
        if id >= 6 { return Err("missing grid donor".into()); }
        let [a, b, _, d] = grid_quad(source, id)?.map(|v| source.verts[v]);
        let (u, v) = (b - a, d - a);
        let normal = u.cross(v).normalized();
        if normal.to_array() != normals[i] { return Err("grid panel changed winding".into()); }
        let [p, q, r, w] = charts[id];
        for corner in quad {
            let offset = stored.verts[corner] - a;
            let s = offset.dot(u) / u.len_sq();
            let t = offset.dot(v) / v.len_sq();
            if offset.dot(normal) != 0. || !(0.0..=1.0).contains(&s) || !(0.0..=1.0).contains(&t) {
                return Err("dual corner left its source rectangle".into());
            }
            uv.push(std::array::from_fn(|k| {
                (1. - t) * ((1. - s) * p[k] + s * q[k]) + t * ((1. - s) * w[k] + s * r[k])
            }));
        }
    }
    let edges = grid_borders(source, stored, donors, selected)?;
    Ok(GridTransfer { original, points, faces, edges, uv })
}

/// Four pre-existing midpoints on parallel edges of a rectangular solid.
/// Indices refer to the unconnected input, except for the support edge
/// which addresses the reduced eight-corner mesh.
pub struct MidpointBand<'a> {
    split: &'a PolyMesh,
    pub stock: PolyMesh,
    pub edge: [usize; 2],
    joins: Vec<[usize; 2]>,
}

pub struct BandOrigins {
    pub points: Vec<usize>,
    pub corners: Vec<usize>,
    pub faces: Vec<usize>,
}

impl<'a> MidpointBand<'a> {
    pub fn inspect(
        split: &'a PolyMesh,
        mask: [usize; 4],
        charts: Option<&[Vec<[f64; 2]>]>,
    ) -> Result<Self, String> {
        use crate::boundary::polygon_edges;
        if split.verts.len() != 12
            || split.faces.len() != 6
            || charts.is_some_and(|c| c.len() != 6)
            || split
                .faces
                .iter()
                .any(|f| !matches!(f.verts.len(), 4 | 6) || f.verts.iter().any(|&v| v >= 12))
        {
            return Err("expected two end panels and four subdivided sides".into());
        }
        let topology = polygon_edges(split.faces.iter().map(|f| f.verts.as_slice()))?;
        let mut stations = mask;
        stations.sort_unstable();
        let actual: Vec<_> = (0..12)
            .filter(|v| topology.neighbors.get(v).is_some_and(|n| n.len() == 2))
            .collect();
        if actual != stations || topology.owners.iter().any(|owners| owners.len() != 2) {
            return Err("select the four degree-two vertices of a closed ring".into());
        }
        let mut stock = PolyMesh::new();
        let mut remap = [None; 12];
        let mut joins = Vec::new();
        for (i, f) in split.faces.iter().enumerate() {
            let row = f.verts.as_slice();
            if row.len() == 6 {
                let pts = std::array::from_fn(|j| split.verts[row[j]].to_array());
                let uv = charts
                    .map(|c| {
                        c[i].as_slice()
                            .try_into()
                            .map_err(|_| "missing midpoint chart")
                    })
                    .transpose()?;
                let [a, b] =
                    crate::spatial::half_stations(pts, uv)?.ok_or("missing opposite midpoints")?;
                let mut pair = [row[a], row[b]];
                if !pair.iter().all(|v| mask.contains(v)) {
                    return Err("unexpected station".into());
                }
                pair.sort_unstable();
                joins.push(pair);
            }
            let mut ids = Vec::new();
            for &v in row {
                if !mask.contains(&v) {
                    ids.push(*remap[v].get_or_insert_with(|| {
                        stock.verts.push(split.verts[v]);
                        stock.verts.len() - 1
                    }));
                }
            }
            if ids.len() != 4 {
                return Err("mask must leave four corners on each face".into());
            }
            stock.add_face(ids, 0, None);
        }
        box_panels(&stock)?;
        joins.sort_unstable();
        if joins.len() != 4 || joins.windows(2).any(|p| p[0] == p[1]) {
            return Err("incomplete station ring".into());
        }
        let mut ends = topology.neighbors[&mask[0]].clone();
        ends.sort_unstable();
        let edge = [
            remap[ends[0]].ok_or("missing start")?,
            remap[ends[1]].ok_or("missing end")?,
        ];
        Ok(Self {
            split,
            stock,
            edge,
            joins,
        })
    }

    /// Check the exact stored positions, directed side loops and all four
    /// connections, allowing independent renumbering and cyclic corner shifts.
    pub fn origins(
        &self,
        out: &PolyMesh,
        children: &[Vec<usize>],
        edges: &[[usize; 2]],
    ) -> Result<BandOrigins, String> {
        if out.verts.len() != 12 || out.faces.len() != 10 || children.len() != 6 || edges.len() != 4
        {
            return Err("incomplete band".into());
        }
        let source = exact_grid(self.split)?;
        let stored = exact_grid(out)?;
        let mut points = vec![0; 12];
        for (key, index) in stored {
            points[index] = *source.get(&key).ok_or("changed band position")?;
        }
        let mut actual = Vec::new();
        for &[a, b] in edges {
            let mut side = [
                *points.get(a).ok_or("invalid edge")?,
                *points.get(b).ok_or("invalid edge")?,
            ];
            side.sort_unstable();
            actual.push(side);
        }
        actual.sort_unstable();
        if self.joins != actual {
            return Err("incorrect band edges".into());
        }
        let mut faces = vec![usize::MAX; 10];
        let mut corners = vec![0; 40];
        let mut base = 0;
        for (i, group) in children.iter().enumerate() {
            let ring = self.split.faces[i].verts.as_slice();
            if group.len() != ring.len() / 2 - 1 {
                return Err("incorrect child count".into());
            }
            let mut rows = Vec::new();
            for &j in group {
                if j >= 10 || faces[j] != usize::MAX {
                    return Err("invalid or duplicate band child".into());
                }
                faces[j] = i;
                let q = grid_quad(out, j)?.map(|v| points[v]);
                for (k, v) in q.iter().enumerate() {
                    corners[4 * j + k] = base
                        + ring
                            .iter()
                            .position(|x| x == v)
                            .ok_or("wrong corner donor")?;
                }
                rows.push(q);
            }
            let mut rim = crate::spatial::patch_rim(
                &rows.iter().map(|q| q.as_slice()).collect::<Vec<_>>(),
                true,
            )?;
            let start = rim
                .iter()
                .position(|&v| v == ring[0])
                .ok_or("missing corner")?;
            rim.rotate_left(start);
            if rim != ring {
                return Err("changed face winding".into());
            }
            if rows.len() == 2 {
                let mut common: Vec<_> = rows[0]
                    .iter()
                    .copied()
                    .filter(|v| rows[1].contains(v))
                    .collect();
                common.sort_unstable();
                if !self.joins.iter().any(|e| common == *e) {
                    return Err("wrong midpoint diagonal".into());
                }
            }
            base += ring.len();
        }
        Ok(BandOrigins {
            points,
            corners,
            faces,
        })
    }
}

/// Directed samples of a four-edge opening. The wall order starts at
/// the smallest vertex, the closing polygon at the earliest donor corner.
pub struct QuadOpening {
    pub border: [[usize; 2]; 4],
    pub corners: [[usize; 2]; 4],
    pub first: usize,
    pub cap: [usize; 4],
}
impl QuadOpening {
    pub fn inspect(
        mesh: &PolyMesh,
        selection: &[[usize; 2]],
        rails: bool,
        rectangular: bool,
    ) -> Result<Self, String> {
        if mesh.faces.len() < 5
            || mesh.verts.len() != mesh.faces.len() + 3
            || selection.len() != if rails { 2 } else { 4 }
        {
            return Err("invalid opening size or selection".into());
        }
        exact_grid(mesh)?;
        let mut used = vec![false; mesh.verts.len()];
        for i in 0..mesh.faces.len() {
            for v in grid_quad(mesh, i)? {
                used[v] = true;
            }
        }
        if used.contains(&false)
            || !mesh
                .build_adjacency()
                .surface_report()?
                .disconnected_fans
                .is_empty()
        {
            return Err("unreferenced vertex or disconnected fan".into());
        }
        let rows: Vec<_> = mesh.faces.iter().map(|f| f.verts.to_vec()).collect();
        let outline = crate::boundary::patch_outline(&rows)?;
        let ring: [usize; 4] = outline
            .vertices
            .try_into()
            .map_err(|_| "expected a four-edge opening")?;
        let border: [[usize; 2]; 4] = std::array::from_fn(|i| [ring[i], ring[(i + 1) % 4]]);
        let mut picked = [false; 4];
        for &[a, b] in selection {
            let at = border
                .iter()
                .position(|&e| e == [a, b] || e == [b, a])
                .ok_or("selection outside opening")?;
            if std::mem::replace(&mut picked[at], true) {
                return Err("duplicate rim edge".into());
            }
        }
        if rails && picked[0] != picked[2] {
            return Err("expected opposite rails".into());
        }
        let mut corners = [[0; 2]; 4];
        for (i, &wall) in outline.walls.iter().enumerate() {
            let row = &rows[wall];
            let j = (0..4)
                .find(|&j| [row[j], row[(j + 1) % 4]] == border[i])
                .ok_or("missing wall edge")?;
            corners[i] = [4 * wall + j, 4 * wall + (j + 1) % 4];
        }
        let first = (0..4).min_by_key(|&i| corners[i]).unwrap();
        let cap = std::array::from_fn(|i| ring[(first + 4 - i) % 4]);
        if rectangular {
            let mut closed = mesh.clone();
            closed.add_face(cap.to_vec(), 0, None);
            box_panels(&closed)?;
        }
        Ok(Self {
            border,
            corners,
            first,
            cap,
        })
    }
}

/// Provenance for refilling a detached quad. The two cap orders may
/// start at different corners but must have the same directed edges.
/// Wall corners refer to the open mesh, before reinserting the face.
pub struct QuadRefill {
    pub border: [[usize; 2]; 4],
    pub corners: [[usize; 2]; 4],
    pub inspected: [usize; 4],
    pub generated: [usize; 4],
    pub donor: [usize; 4],
}

impl QuadRefill {
    /// Recover the donor order and the wall corners in the original face
    /// numbering. Only plain outgoing edges can receive an unmarked new cap.
    pub fn recover(
        &self,
        walls: &[[usize; 4]],
        slot: usize,
        selected: &[[usize; 2]],
        rails: bool,
        marks: Option<(&[[u32; 4]], [u32; 4], [u32; 4])>,
    ) -> Result<[[usize; 2]; 4], String> {
        let ring = self.donor;
        if slot > walls.len() || (0..4).any(|i| ring[..i].contains(&ring[i])) {
            return Err("Invalid detached quad".into());
        }
        let sides: [[usize; 2]; 4] = std::array::from_fn(|i| [ring[i], ring[(i + 1) % 4]]);
        let ordered = if rails {
            selected == [sides[0], sides[2]] || selected == [sides[1], sides[3]]
        } else {
            selected == sides
        };
        if !ordered {
            return Err(
                "Select ordered rails or the directed perimeter on the inspected side".into(),
            );
        }
        for cap in [self.inspected, self.generated] {
            if !(0..4).any(|k| (0..4).all(|i| cap[(i + k) % 4] == ring[i])) {
                return Err("Generated cap cannot inherit the detached chart".into());
            }
        }
        if let Some((flags, old, new)) = marks {
            if flags.len() != walls.len() || old != [0; 4] || old != new {
                return Err("Expected an unmarked cap and matching wall data".into());
            }
        }
        let mut lifted = self.corners;
        for (i, pair) in lifted.iter_mut().enumerate() {
            let [a, b] = *pair;
            let f = a / 4;
            let j = a % 4;
            let Some(row) = walls.get(f) else {
                return Err("Missing wall".into());
            };
            let edge = [row[j], row[(j + 1) % 4]];
            if b != 4 * f + (j + 1) % 4
                || edge != self.border[i]
                || edge[1] != self.border[(i + 1) % 4][0]
                || self.border[..i].contains(&edge)
                || !sides.contains(&[edge[1], edge[0]])
            {
                return Err("Wall corner does not oppose the cap".into());
            }
            if marks.is_some_and(|(flags, _, _)| flags[f][j] != 0) {
                return Err("The cap and outgoing wall edge flags disagree".into());
            }
            if f >= slot {
                *pair = [a + 4, b + 4];
            }
        }
        Ok(lifted)
    }
}
