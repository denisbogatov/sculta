//! Prove the complete local topology change before assigning band attributes.

use super::{Face, PolyMesh, Vec3, studio_point};
use sculta_core::mesh::DirectedFaceIndex;
use std::collections::{HashMap, HashSet};

// Each surviving rim runs opposite to the wall edge. Never interpolate across a seam.
fn channel<const N: usize>(
    sides: [(&Face, usize); 2],
    values: fn(&Face) -> &[[f32; N]],
) -> Option<Vec<[f32; N]>> {
    let mut out = Vec::new();
    for (face, k) in sides {
        let row = values(face);
        if row.is_empty() {
            continue;
        }
        if row.len() != face.verts.len() || !row.iter().flatten().all(|x| x.is_finite()) {
            return None;
        }
        out.extend([row[(k + 1) % row.len()], row[k]]);
    }
    matches!(out.len(), 0 | 4).then_some(out)
}

// Changing the triangulation must not change either child's attribute field.
fn uniform<const N: usize>(a: &[[f32; N]], b: &[[f32; N]]) -> bool {
    let Some(first) = a.first() else {
        return b.is_empty();
    };
    a.len() == 4
        && b.len() == 4
        && first.iter().all(|v| v.is_finite())
        && a.iter()
            .chain(b)
            .all(|p| p.map(f32::to_bits) == first.map(f32::to_bits))
}

fn dissolve(
    old: &PolyMesh,
    new: &mut PolyMesh,
    pairs: &[Option<usize>],
    pending: &[usize],
    retained: &[bool],
) -> Option<usize> {
    let count = pending.len();
    if !(3..=12).contains(&count)
        || old.verts.len() != new.verts.len() + count
        || old.faces.len() != new.faces.len() + count
        || retained.len() != old.faces.len()
        || retained.iter().filter(|&&yes| !yes).count() != 2 * count
        || pairs.len() != new.verts.len()
    {
        return None;
    }
    let studio = |i: usize| studio_point(old.verts[i].to_array()).map(f64::from);
    let mut kept = vec![false; old.verts.len()];
    for (p, &pair) in new.verts.iter().zip(pairs) {
        let i = pair?;
        if *kept.get(i)? || !p.is_finite() || p.to_array() != studio(i) {
            return None;
        }
        kept[i] = true;
    }
    let mut rings: Vec<Vec<usize>> = Vec::with_capacity(count);
    for &j in pending {
        let face = new.faces.get(j)?;
        if face.verts.len() != 4
            || !face.uvs.is_empty()
            || !face.colors.is_empty()
            || face.surface.is_some()
        {
            return None;
        }
        let ids = face
            .verts
            .iter()
            .map(|&v| pairs.get(v).copied().flatten())
            .collect::<Option<_>>()?;
        rings.push(ids);
    }
    let mut targets = DirectedFaceIndex::new(rings.iter().map(Vec::as_slice));

    // Index every missing quad as [a,m,n,d] with exactly m,n removed.
    let mut halves = HashMap::new();
    let mut forward = HashMap::new();
    for (face, &unchanged) in old.faces.iter().zip(retained) {
        let v = &face.verts;
        if unchanged {
            if v.iter().any(|&p| !kept[p]) {
                return None;
            }
            continue;
        }
        if v.len() != 4 {
            return None;
        }
        let k = (0..4).find(|&k| kept[v[k]] && !kept[v[(k + 1) % 4]])?;
        let [a, m, n, d] = std::array::from_fn(|i| v[(k + i) % 4]);
        if kept[n]
            || !kept[d]
            || halves.insert((m, n), (a, d, face)).is_some()
            || forward.insert((m, a), n).is_some()
        {
            return None;
        }
    }

    // Follow one rail and require the opposite rail to close in the same step.
    // Every removed vertex must have exactly two rail endpoints and two loop neighbours.
    let (&(m, n), &(a, _, _)) = halves.iter().min_by_key(|(edge, _)| **edge)?;
    let start = (m, a, halves.get(&(n, m))?.1);
    let mut current = start;
    let mut visited = HashSet::new();
    let mut plan = Vec::new();
    for _ in 0..count {
        let (m, a, b) = current;
        let &n = forward.get(&(m, a))?;
        let (_, d, left) = halves.remove(&(m, n))?;
        let (c, other, right) = halves.remove(&(n, m))?;
        if other != b
            || !visited.insert(m)
            || !visited.insert(a)
            || !visited.insert(b)
            || left.mat_id != right.mat_id
            || left.tags != right.tags
            || left.op_id != right.op_id
            || left.surface != right.surface
            || !uniform(&left.colors, &right.colors)
        {
            return None;
        }
        let (index, offset) = targets.take(&[a, b, c, d])?;
        let j = pending[index];
        let ids = [a, b, c, d, m, n];
        if let Some(reference) = left.surface {
            // A cut on a native box keeps the source analytic plane on both halves.
            let surface = old.surfaces.get(reference.id as usize)?;
            if !matches!(surface, sculta_core::AnalyticSurface::Plane { .. })
                || !ids.iter().all(|&i| {
                    surface.signed_distance(old.verts[i]).abs() <= 2e-6
                        && surface.signed_distance(Vec3::from_array(studio(i))).abs() <= 2e-6
                })
            {
                return None;
            }
        }
        if !sculta_core::quad_ring::same_quad_partition(
            ids.map(|i| old.verts[i]), ids.map(|i| Vec3::from_array(studio(i))),
        ) {
            return None;
        }
        let uvs = if uniform(&left.uvs, &right.uvs) {
            left.uvs.clone()
        } else {
            let rotate = |face: &Face, start: usize| {
                let k = face.verts.iter().position(|&p| p == start)?;
                let mut row: [[f32; 2]; 4] = face.uvs.as_slice().try_into().ok()?;
                row.rotate_left(k);
                Some(row)
            };
            let l = rotate(left, a)?;
            let r = rotate(right, m)?;
            let chart = sculta_core::quad_ring::dissolved_quad_uvs(ids.map(|i| old.verts[i]), l, r)?;
            sculta_core::quad_ring::dissolved_quad_uvs(
                ids.map(|i| Vec3::from_array(studio(i))), l, r,
            )?;
            let mut out = chart.to_vec();
            out.rotate_right(offset);
            out
        };
        plan.push((j, left, uvs));
        current = (n, d, c);
    }
    if current != start || !halves.is_empty() || plan.len() != pending.len() {
        return None;
    }
    for (j, source, uvs) in plan {
        let face = &mut new.faces[j];
        face.mat_id = source.mat_id;
        face.tags.clone_from(&source.tags);
        face.op_id = source.op_id;
        face.surface = source.surface;
        face.uvs = uvs;
        face.colors.clone_from(&source.colors);
    }
    Some(2 * count)
}

// A one-segment bevel replaces just the two endpoints. Each of the four
// incident quads keeps its slot and contributes one reverse edge to the wall.
fn bevel(
    old: &PolyMesh,
    new: &mut PolyMesh,
    pairs: &[Option<usize>],
    pending: &[usize],
    retained: &[bool],
) -> Option<usize> {
    let (&wall, trimmed) = pending.split_last()?;
    if trimmed.len() != 4
        || wall != old.faces.len()
        || new.faces.len() != wall + 1
        || retained.len() != wall
        || !trimmed
            .iter()
            .copied()
            .eq((0..wall).filter(|&i| !retained[i]))
        || pairs.len() != new.verts.len()
        || pairs.len() != old.verts.len() + 2
        || pending.iter().any(|&i| {
            let f = &new.faces[i];
            !f.uvs.is_empty() || !f.colors.is_empty() || f.surface.is_some()
        })
    {
        return None;
    }
    let studio: Vec<_> = old
        .verts
        .iter()
        .map(|p| studio_point(p.to_array()))
        .collect();
    let point = |i: usize| Vec3::from_array(studio[i].map(f64::from));
    let mut dst = vec![usize::MAX; studio.len()];
    let mut fresh = Vec::new();
    for (j, &pair) in pairs.iter().enumerate() {
        let p = new.verts[j];
        if !p.is_finite() {
            return None;
        }
        if let Some(i) = pair {
            if *dst.get(i)? != usize::MAX || p.to_array() != point(i).to_array() {
                return None;
            }
            dst[i] = j;
        } else {
            fresh.push(j);
        }
    }
    let lost: Vec<_> = (0..dst.len()).filter(|&i| dst[i] == usize::MAX).collect();
    let &[a, b] = lost.as_slice() else {
        return None;
    };
    let corners: [usize; 4] = fresh.as_slice().try_into().ok()?;
    sculta_core::spatial::StripMeasures::inspect([point(a), point(b)],
        corners.map(|j| new.verts[j]), 2).ok()?.width(None).ok()?;

    let mut sides = HashMap::new();
    let mut cuts = HashMap::new();
    let mut rim = HashSet::new();
    for (i, face) in old.faces.iter().enumerate() {
        let target = &new.faces[i].verts;
        if retained[i] {
            if !face
                .verts
                .iter()
                .map(|&v| dst[v])
                .eq(target.iter().copied())
            {
                return None;
            }
            continue;
        }
        if face.verts.len() != 4 {
            return None;
        }
        let mut ids = Vec::new();
        for (k, &v) in face.verts.iter().enumerate() {
            if dst[v] != usize::MAX {
                ids.push(dst[v]);
                continue;
            }
            let prev = face.verts[(k + 3) % 4];
            let next = face.verts[(k + 1) % 4];
            if dst[next] == usize::MAX && sides.insert((v, next), i).is_some() {
                return None;
            }
            // Replace a removed corner by its incoming and/or outgoing cut
            // in winding order. Both owners must use exactly the same point.
            for u in [prev, next] {
                if dst[u] == usize::MAX {
                    continue;
                }
                let mut hits = fresh
                    .iter()
                    .copied()
                    .filter(|&j| {
                        sculta_core::quad_ring::interior_fraction(point(v), point(u), new.verts[j]).is_some()
                    });
                let j = hits.next()?;
                let (id, flags) = cuts.entry((v, u)).or_insert((j, 0));
                if hits.next().is_some() || *id != j {
                    return None;
                }
                *flags |= if u == prev { 1 } else { 2 };
                ids.push(j);
            }
        }
        if !(4..=5).contains(&ids.len()) || DirectedFaceIndex::new([ids.as_slice()]).take(target).is_none() {
            return None;
        }
        for (k, &v) in target.iter().enumerate() {
            let u = target[(k + 1) % target.len()];
            if pairs[v].is_none() && pairs[u].is_none() {
                rim.insert((u, v));
            }
        }
    }
    let (&l, &r) = (sides.get(&(a, b))?, sides.get(&(b, a))?);
    let (left, right) = (&old.faces[l], &old.faces[r]);
    let strip = &new.faces[wall].verts;
    if sides.len() != 2
        || cuts.len() != 4
        || cuts.values().any(|&(_, flags)| flags != 3)
        || strip.len() != 4
        || fresh.iter().any(|v| !strip.contains(v))
        || rim.len() != 4
        || !(0..4).all(|k| rim.remove(&(strip[k], strip[(k + 1) % 4])))
        || left.mat_id != right.mat_id
        || left.op_id != right.op_id
        || !uniform(&left.uvs, &right.uvs)
        || !uniform(&left.colors, &right.colors)
    {
        return None;
    }
    let normal = new.face_normal(wall);
    let parents = [old.face_normal(l), old.face_normal(r)];
    if !sculta_core::spatial::StripMeasures::faces_crease(normal, parents)
        || !super::convex_plane(new, &new.faces[wall], normal)
    {
        return None;
    }

    // Let the normal child transfer prove all four donors, including their
    // analytic surfaces. Commit only when the wall alone remains unassigned.
    let mut local = PolyMesh::new();
    local.verts.clone_from(&new.verts);
    local.faces = pending.iter().map(|&i| new.faces[i].clone()).collect();
    let mut rest = (0..5).collect();
    let split = super::transfer_children(old, &studio, &mut local, &mut rest, retained);
    if rest != [4]
        || split.children != 4
        || split.parents != 4
        || split.limited
        || split.ambiguous != 0
        || split.invalid_surfaces != 0
    {
        return None;
    }
    for (&i, child) in trimmed.iter().zip(&local.faces) {
        let parent = &old.faces[i];
        if child.mat_id != parent.mat_id
            || child.op_id != parent.op_id
            || child.tags != parent.tags
            || child.surface != parent.surface
            || !child
                .uvs
                .iter()
                .flatten()
                .chain(child.colors.iter().flatten())
                .all(|x| x.is_finite())
        {
            return None;
        }
    }
    let face = &mut local.faces[4];
    face.tags.clear();
    face.add_tag("bevel");
    face.mat_id = left.mat_id;
    face.op_id = left.op_id;
    face.uvs.clone_from(&left.uvs);
    face.colors.clone_from(&left.colors);
    for (&i, child) in pending.iter().zip(local.faces) {
        new.faces[i] = child;
    }
    Some(4)
}

// The selection uses Studio's first-use vertex order. A bound replay must
// match every directed face loop and every point of the proposed mesh.
pub(super) fn prove_chamfer(old: &PolyMesh, new: &PolyMesh, proof: &str) -> Option<PolyMesh> {
    let mut fields = proof.split(':');
    let mut code = fields.next()?;
    let (segments, profile) = if code == "ep" && sculta_core::STUDIO_SQUARE_CORNER {
        code = fields.next()?;
        (fields.next()?.parse().ok()?, fields.next()?.parse().ok()?)
    } else { (1, 0.5) };
    let clamp = code.starts_with('c');
    let mode = match code.strip_prefix('c').unwrap_or(code) {
        "ro" if proof.starts_with("ro:") => "bevel",
        "o" if clamp || segments > 1 => "bevel",
        "p" => "bevelPercent",
        "a" => "bevelAbsolute",
        "w" => "bevelWidth",
        "d" => "bevelDepth",
        _ => return None,
    };
    let amount = fields.next()?.parse::<f64>().ok()?;
    let edges: Vec<[usize; 2]> = fields.map(|pair| {
        let (a, b) = pair.split_once(',')?;
        Some([a.parse().ok()?, b.parse().ok()?])
    }).collect::<Option<_>>()?;
    // A single plain offset may leave the original terminal under a cap.
    // Accept this proof only for that exact, ordered two-face extension.
    if code == "ro" {
        let n = old.faces.len();
        if edges.len() != 1 || new.verts.len() != old.verts.len() + 3
            || new.faces.len() != n + 2 || new.faces[n].verts.len() != 4
            || new.faces[n + 1].verts.len() != 3
        {
            return None;
        }
    }
    let mut source = canonical_source(old)?;
    let expected = sculta_core::studio_chamfer_replay(&mut source, &edges, amount, mode, clamp, segments, profile).ok()?;
    let order = super::ordered_points(&expected, new)?;
    new.verts.iter().zip(order).all(|(p, i)| {
        p.to_f32_array() == expected.verts[i].to_f32_array()
    }).then_some(expected)
}

// Require all directed parent pairs and children. Only an exact native
// replay can replace the generic planar, constant-distance proof.
fn bevel_set(
    proven: bool,
    old: &PolyMesh,
    new: &mut PolyMesh,
    pairs: &[Option<usize>],
    pending: &[usize],
    retained: &[bool],
) -> Option<usize> {
    let n = old.faces.len();
    let count = new.faces.len().checked_sub(n)?;
    if count == 0
        || new.faces.len() > 20_000
        || retained.len() != n
        || pairs.len() != new.verts.len()
        || !pending
            .iter()
            .copied()
            .eq((0..n).filter(|&i| !retained[i]).chain(n..n + count))
        || pending.iter().any(|&i| {
            let f = &new.faces[i];
            !f.uvs.is_empty() || !f.colors.is_empty() || f.surface.is_some()
        })
    {
        return None;
    }
    let studio: Vec<_> = old
        .verts
        .iter()
        .map(|p| studio_point(p.to_array()))
        .collect();
    let point = |i: usize| Vec3::from_array(studio[i].map(f64::from));
    let mut dst = vec![None; studio.len()];
    for (j, &pair) in pairs.iter().enumerate() {
        if let Some(i) = pair {
            if dst.get_mut(i)?.replace(j).is_some() || new.verts[j] != point(i) {
                return None;
            }
        }
    }
    let mut updates = Vec::new();
    for i in 0..n {
        if retained[i] {
            if !old.faces[i].verts.iter().map(|&v| dst[v]).eq(new.faces[i].verts.iter().copied().map(Some)) {
                return None;
            }
        } else {
            updates.push((i,i));
        }
    }
    let old_rings = old.faces.iter().map(|face| face.verts.as_slice()).collect::<Vec<_>>();
    let new_rings = new.faces.iter().map(|face| face.verts.as_slice()).collect::<Vec<_>>();
    let borders = sculta_core::boundary::TrimmedSides::inspect(&old_rings,&new_rings,&updates).ok()?;
    let trimmed = &borders.rim;
    let shared = &borders.shared;
    let mut local = PolyMesh::new();
    local.verts.clone_from(&new.verts);
    local.faces = pending.iter().map(|&i| new.faces[i].clone()).collect();
    let changed = pending.len() - count;
    // Square profile strips can share the original face plane. Prove
    // generated strips by their rails below, never as trimmed parents.
    let square = sculta_core::STUDIO_SQUARE_CORNER && count >= 2 && local.faces[changed].verts.len() == 4
        && trimmed.contains_key(&(local.faces[changed].verts[3], local.faces[changed].verts[0]))
        && !trimmed.contains_key(&(local.faces[changed].verts[1], local.faces[changed].verts[2]));
    let end = if square { changed } else { pending.len() };
    let mut rest = (0..end).collect();
    #[allow(unused_mut)]
    let mut split = super::transfer_children(old, &studio, &mut local, &mut rest, retained);
    // BEGIN fork vertex charts
    // A replayed sector can share one point across three or more trims.
    // Generic plane matching correctly rejects the two displaced sides.
    // Use their exact face indices from replay, never a nearest donor.
    if proven && square && !rest.is_empty() && !split.limited && split.ambiguous == 0
        && split.invalid_surfaces == 0 && split.parents == split.children
        && split.children + rest.len() == changed
    {
        let charts = sculta_core::ops::VertexCapCharts::new(old).ok()?;
        let mut cuts = HashSet::new();
        for &k in &rest {
            let i = *pending.get(k)?;
            let source = old.faces.get(i)?;
            let child = &mut local.faces[k];
            if source.verts.len() != 3 || !source.colors.is_empty() || source.uvs.len() != 3 { return None; }
            let ids: [usize; 3] = child.verts.as_slice().try_into().ok()?;
            let points = ids.map(|id| new.verts[id]);
            let cut = sculta_core::boundary::unique_plane_outlier(
                &points, point(source.verts[0]), old.face_normal(i), 2e-6,
            )?;
            let id = ids[cut];
            if pairs[id].is_some() { return None; }
            cuts.insert(id);
            // Retain the source binding until the caller installs the
            // verified Sculta replay's replacement plane in the result.
            if let Some(sr) = source.surface {
                let plane = old.surfaces.get(sr.id as usize)?;
                if !matches!(plane, sculta_core::AnalyticSurface::Plane { .. }) { return None; }
                child.surface = Some(sr);
            }
            let samples = charts.trim_samples(i, &points).ok()?;
            child.uvs = samples.uvs;
            child.mat_id = source.mat_id;
            child.op_id = source.op_id;
            child.tags.clone_from(&source.tags);
        }
        let mut rows = HashMap::<usize, Vec<(usize, usize)>>::new();
        for (k, face) in local.faces[..changed].iter().enumerate() {
            for (j, &v) in face.verts.iter().enumerate() {
                if cuts.contains(&v) { rows.entry(v).or_default().push((k, j)); }
            }
        }
        for group in rows.values() {
            let samples = group.iter().map(|&(k, j)| (pending[k], local.faces[k].uvs.get(j).copied()));
            let uv = sculta_core::boundary::shared_trim_uv(old, samples)?;
            for &(k, j) in group {
                local.faces[k].uvs[j] = uv;
            }
        }
        split.children += rest.len();
        split.parents += rest.len();
        rest.clear();
    }
    // END fork vertex charts
    if !rest.into_iter().eq(changed..end)
        || split.children != changed
        || split.parents != changed
        || split.limited
        || split.ambiguous != 0
        || split.invalid_surfaces != 0
    {
        return None;
    }
    let mut seen = HashSet::new();
    let mut endpoints = HashSet::new();
    let mut created = HashSet::new();
    let mut amount = None;
    for (k, &i) in pending[..changed].iter().enumerate() {
        let child = &local.faces[k];
        let source = &old.faces[i];
        if source.tags != child.tags
            || source.mat_id != child.mat_id
            || source.op_id != child.op_id
            || source.surface != child.surface
        {
            return None;
        }
    }
    // Each removed point expands into two corners per incident polygon.
    // Prove the cycle of each cap by the reverse of those directed pairs.
    if dst.iter().filter(|v| v.is_none()).count() == count
        && (0..n).all(|i| {
            let ring = &old.faces[i].verts;
            new.faces[i].verts.len() == ring.len() + ring.iter().filter(|&&v| dst[v].is_none()).count()
        })
    {
        let mut borders = HashMap::new();
        let mut rays = HashMap::new();
        for (index, &i) in pending[..changed].iter().enumerate() {
            let ring = &old.faces[i].verts;
            let child = &local.faces[index].verts;
            let mut cursor = 0;
            for (k, &v) in ring.iter().enumerate() {
                let a = *child.get(cursor)?;
                cursor += 1;
                if let Some(kept) = dst[v] {
                    if a != kept {
                        return None;
                    }
                    continue;
                }
                let b = *child.get(cursor)?;
                cursor += 1;
                if borders.insert((b, a), (v, index)).is_some() {
                    return None;
                }
                for (id, w) in [(a, ring[(k + ring.len() - 1) % ring.len()]),
                                (b, ring[(k + 1) % ring.len()])] {
                    let t = sculta_core::quad_ring::rail_fraction(
                        [point(v), point(w)], new.verts[id], 2e-6,
                    )?;
                    if pairs[id].is_some()
                        || rays.insert(id, (v, w, t)).is_some_and(|prior| prior != (v, w, t))
                    {
                        return None;
                    }
                }
            }
            if cursor != child.len() {
                return None;
            }
        }
        let (children, caps) = local.faces.split_at_mut(changed);
        for (&i, child) in pending[..changed].iter().zip(children.iter_mut()) {
            let face = &old.faces[i];
            vertex_layer(&face.verts, &face.uvs, &child.verts, &mut child.uvs, &rays)?;
            vertex_layer(&face.verts, &face.colors, &child.verts, &mut child.colors, &rays)?;
        }
        // BEGIN fork vertex charts
        let mut chart_source = old.clone();
        chart_source.verts = (0..studio.len()).map(point).collect();
        let charts = sculta_core::ops::VertexCapCharts::new(&chart_source).ok()?;
        // END fork vertex charts
        let mut centers = HashSet::new();
        for cap in caps {
            let q = &cap.verts;
            let mut neighbors = Vec::new();
            let mut center = None;
            for k in 0..q.len() {
                let (v, i) = borders.remove(&(q[k], q[(k + 1) % q.len()]))?;
                if center.replace(v).is_some_and(|prior| prior != v) {
                    return None;
                }
                neighbors.push(&children[i]);
            }
            if !centers.insert(center?) {
                return None;
            }
            // BEGIN fork vertex charts
            let cuts: Vec<_> = q.iter().map(|&id| local.verts[id]).collect();
            if let Some(chart) = charts.project(center?, &cuts).ok()? {
                let donor = old.faces.get(chart.face)?;
                cap.uvs = chart.uvs;
                cap.colors = chart.colors;
                cap.mat_id = donor.mat_id;
                cap.op_id = donor.op_id;
                cap.tags.clear();
                cap.add_tag("bevel_corner");
                continue;
            }
            // END fork vertex charts
            let first = *neighbors.first()?;
            if neighbors.iter().any(|f| f.mat_id != first.mat_id || f.op_id != first.op_id) {
                return None;
            }
            cap.uvs = patch_layer(&neighbors, q, |f| &f.uvs)?;
            cap.colors = patch_layer(&neighbors, q, |f| &f.colors)?;
            cap.mat_id = first.mat_id;
            cap.op_id = first.op_id;
            cap.tags.clear();
            cap.add_tag("bevel_corner");
        }
        if !borders.is_empty() || rays.len() != pairs.iter().filter(|v| v.is_none()).count() {
            return None;
        }
        for (&i, child) in pending.iter().zip(local.faces) {
            new.faces[i] = child;
        }
        return Some(changed);
    }
    // A profile ends either on a cap or on the reversed rail of the
    // other selected edge meeting the same original vertex.
    let removed = dst.iter().filter(|v| v.is_none()).count();
    let rows = local.faces[changed..].iter().map(|f| f.verts.as_slice()).collect::<Vec<_>>();
    let (segments, profiles) = borders.profile_prefix(&rows, sculta_core::STUDIO_EDGE_SEGMENT_MAX).ok()?;
    let strip_count = profiles.len() * segments;
    // Each run has the same directed corner order as Sculta's native
    // profile builder. Retain the existing continuous rail checks below.
    type Layers = (usize, Vec<[f32; 2]>, Vec<[f32; 4]>);
    // BEGIN fork vertex charts
    let mut operand = old.clone();
    operand.verts = (0..studio.len()).map(point).collect();
    let charts = sculta_core::ops::VertexCapCharts::new(&operand).ok()?;
    let separate = |a, b, run: &[Face], sampled: bool| -> Option<Option<Vec<Layers>>> {
        let binding = charts.edge_strip(a, b, run.len()).ok()?;
        let [i, j] = binding.faces;
        if !sampled && !binding.seam && old.faces[i].mat_id == old.faces[j].mat_id {
            return Some(None);
        }
        let quads: Vec<_> = run.iter().map(|f|
            std::array::from_fn(|k| new.verts[f.verts[k]])).collect();
        let layers = charts.strip_samples(a, b, &quads).ok()?;
        Some(Some(layers.into_iter().map(|s| (s.face, s.uvs, s.colors)).collect()))
    };
    let merge_uv = |trim: &mut [Face], strips: &mut [Face], patches: &mut [Face],
                    mut uv_corners: Vec<sculta_core::ops::ProfileUvCorner>,
                    mut uv_targets: Vec<(usize, usize, usize)>,
                    uv_origins: HashMap<usize, usize>| -> Option<()> {
        if !uv_corners.is_empty() {
            for (i, face) in trim.iter().enumerate() {
                for (k, &vertex) in face.verts.iter().enumerate() {
                    let Some(&source_vertex) = uv_origins.get(&vertex) else { continue; };
                    uv_targets.push((0, i, k));
                    uv_corners.push(sculta_core::ops::ProfileUvCorner {
                        vertex, source_vertex, source_face: pending[i], uv: *face.uvs.get(k)?,
                    });
                }
            }
            let merged = charts.merged_corner_uvs(&uv_corners).ok()?;
            for ((kind, i, k), uv) in uv_targets.into_iter().zip(merged) {
                let face = match kind {
                    0 => &mut trim[i],
                    1 => &mut strips[i],
                    _ => &mut patches[i],
                };
                face.uvs[k] = uv;
            }
        }
        Some(())
    };
    // END fork vertex charts
    if strip_count > 0 {
        let (trim, generated) = local.faces.split_at_mut(changed);
        let (strips, patches) = generated.split_at_mut(strip_count);
        let child = |index| trim.get(pending[..changed].binary_search(&index).ok()?);
        let mut rails = HashMap::<usize, Vec<(Vec<usize>, usize)>>::new();
        let mut strip_edges = Vec::new();
        for profile in &profiles {
            let [a,b,i,l] = profile.source;
            strip_edges.push((a, b));
            rails.entry(a).or_default().push((profile.lines[0].clone(), i));
            rails.entry(b).or_default().push((profile.lines[1].clone(), l));
        }
        // BEGIN fork vertex charts
        let layer_mask = charts.profile_layer_mask(&strip_edges).ok()?;
        let mut spokes = HashMap::new();
        let mut junctions = HashMap::new();
        for (run, (&(a, b), &active)) in strips.chunks_exact(segments)
            .zip(strip_edges.iter().zip(&layer_mask)) {
            if active {
                let first = &run[0].verts;
                let last = &run[segments - 1].verts;
                // The patch runs against each strip along its shared border.
                if spokes.insert((last[1], last[0]), (a, b)).is_some()
                    || spokes.insert((first[3], first[2]), (b, a)).is_some() { return None; }
            }
        }
        // END fork vertex charts
        let mut patch_samples = HashMap::new();
        // A square profile with an even segment count can retain the
        // source vertex exactly. Accept only the common midpoint of its
        // two rails, its terminal rail, or the center of all three sectors.
        let mut centers = HashSet::new();
        let half = segments / 2;
        let odd = segments % 2;
        let sector = half * (half + odd);
        let edges = profiles.iter().map(|p| [p.source[0], p.source[1]]).collect::<Vec<_>>();
        let order = sculta_core::spatial::BevelRuns::profile_order(&edges, &old_rings).ok()?;
        let mut valence = vec![0usize; old.verts.len()];
        let mut terminal_ids = HashSet::new();
        let mut fans = Vec::new();
        for (v, n, ends_here) in &order {
            valence[*v] = *n;
            let sides = rails.get(v)?;
            if *ends_here { terminal_ids.insert(*v); }
            if *ends_here || sides.len() >= 3 { fans.push((v, sides)); }
        }
        let terminal = |v: usize| terminal_ids.contains(&v);
        let terminals = fans.iter().filter(|entry| terminal(*entry.0)).count();
        let terminal_faces: usize = fans.iter().filter(|entry| terminal(*entry.0))
            .map(|entry| sculta_core::spatial::terminal_face_count(valence[*entry.0],segments)).sum();
        let inward = sculta_core::STUDIO_INWARD_CORNER && fans.len() > terminals
            && patches.len() == (fans.len() - terminals) * odd + terminal_faces;
        if inward && terminals > 0 { return None; }
        let mut cursor = 0;
        for (&v, ring) in fans {
            let sides = ring.len();
            if terminal(v) {
                // One strip terminates in either a triangle fan or an
                // n-gon. Verify both the profile and every support cut.
                let (rail, i) = &ring[0];
                let size = sculta_core::spatial::terminal_face_count(valence[v],segments);
                let grid:Vec<_> = patches.get(cursor..cursor + size)?.iter().map(|f| f.verts.as_slice()).collect();
                cursor += size;
                if dst[v].is_some() { return None; }
                let a = rail[0];
                let b = rail[segments];
                let (roots,owners)=sculta_core::spatial::terminal_border(
                    valence[v],rail,&grid,|edge|trimmed.get(&edge).copied()
                ).ok()?;
                if owners.iter().any(|&p| old.faces[p].mat_id != old.faces[*i].mat_id
                        || old.faces[p].op_id != old.faces[*i].op_id)
                { return None; }
                let left = child(owners[0])?;
                let right = child(*owners.last()?)?;
                for (&root, pair) in roots.iter().zip(owners.windows(2)) {
                    let &(x, y) = shared.get(&(pair[0], pair[1]))?;
                    let w = if x == v { y } else if y == v { x } else { return None; };
                    let delta = new.verts[root] - point(v);
                    let leg = point(w) - point(v);
                    sculta_core::spatial::check_spoke(leg,delta).ok()?;
                    let faces = [(&old.faces[*i], v), (left, a), (right, b), (child(pair[0])?, root)];
                    let sample = RailSample::Corner { faces, weights: [0., 0., 0., 1.] };
                    if patch_samples.insert(root, sample).is_some() { return None; }
                }
                let faces = [(&old.faces[*i], v), (left, a), (right, b), (left, roots[0])];
                let tri = [point(v), new.verts[a], new.verts[b]];
                for &id in rail {
                    let [x, y, z] = rail_weights(new.verts[id], tri)?;
                    let sample = RailSample::Corner { faces, weights: [x, y, z, 0.] };
                    if patch_samples.insert(id, sample).is_some() { return None; }
                }
                continue;
            }
            if inward && sides != 3 { return None; }
            let size = if inward { odd } else { sides * sector + odd };
            let point_count = if inward { 3 * (half + odd) + 1 - odd }
                else { sides * segments + sides * half * (half + odd - 1) + 1 - odd };
            let grid = patches.get(cursor..cursor + size)?;
            cursor += size;
            // BEGIN fork vertex charts
            if !inward && sides == valence[v] {
                let mut neighbors = Vec::new();
                for side in 0..sides {
                    let q = &grid[side * sector].verts;
                    if let Some(&(source, w)) = spokes.get(&(*q.first()?, *q.get(1)?)) {
                        if source != v { return None; }
                        neighbors.push(w);
                    }
                }
                if !neighbors.is_empty() {
                    let loops: Vec<Vec<_>> = grid.iter().map(|f|
                        f.verts.iter().map(|&id| new.verts[id]).collect()).collect();
                    let samples = charts.junction_samples(v, &neighbors, segments, &loops).ok()?;
                    for (j, row) in samples.into_iter().enumerate() {
                        junctions.insert(cursor - size + j, (v, row));
                    }
                }
            }
            // END fork vertex charts
            let mut bounds = Vec::with_capacity(sides);
            let key = if inward { half } else { 0 };
            let mut groups = HashSet::new();
            if size > 0 {
                for side in 0..sides {
                    let id = if inward { *grid[0].verts.get(side)? } else { *grid[side * sector].verts.first()? };
                    if !groups.insert(id) { return None; }
                }
            }
            if let Some(id) = dst[v] {
                if inward || !sculta_core::STUDIO_SQUARE_CORNER || odd != 0
                    || sides != 3 || !(1..=3).all(|k| grid[k * sector - 1].verts.get(2) == Some(&id))
                { return None; }
                centers.insert(id);
            }
            let mut border = HashSet::new();
            for (rail, parent) in ring {
                if (size != 0 && !groups.remove(&rail[key])) || !old.faces[*parent].verts.contains(&v) {
                    return None;
                }
                bounds.push((*parent, rail[0]));
                border.extend(rail.windows(2).map(|p| (p[1], p[0])));
            }
            // Every outer edge must reverse a strip. All inner edges
            // have exactly two opposite uses, including the odd center.
            let mut points = HashSet::new();
            let mut arcs = HashSet::new();
            for (pos, face) in grid.iter().enumerate() {
                let q = &face.verts;
                if q.len() != if inward || pos == sides*sector { sides } else { 4 } { return None; }
                for (j, &a) in q.iter().enumerate() {
                    let b = q[(j+1)%q.len()];
                    if a == b || !arcs.insert((a,b)) { return None; }
                    points.insert(a);
                }
            }
            if border.len() != sides*segments { return None; }
            if inward {
                // Opposite strip ends weld in reverse order. Only the
                // middle chord of each odd rail borders a new triangle.
                for (rail, _) in ring {
                    let other = &ring.iter().find(|(r, _)| r[segments] == rail[0])?.0;
                    if (1..=half).any(|k| rail[k] != other[segments-k]) { return None; }
                    points.extend(rail.iter().copied());
                }
                let all = border.clone();
                border.retain(|&(a, b)| !all.contains(&(b, a)));
                if border.len() != 3 * odd { return None; }
            }
            if points.len() != point_count
                || arcs.iter().any(|&(a,b)| !arcs.contains(&(b,a)) && !border.remove(&(a,b)))
                || !border.is_empty() { return None; }
            // Triangulate the support cycle for sparse affine chart samples.
            // Keep the original three-way donor order on archived cuts.
            if sides > 3 {
                let mut next: HashMap<_, _> = ring.iter().map(|(r, f)| (r[0], (*f, r[segments]))).collect();
                let mut id = bounds[0].1;
                for item in &mut bounds {
                    let (parent, end) = next.remove(&id)?;
                    *item = (parent, id);
                    id = end;
                }
                if id != bounds[0].1 { return None; }
            }
            let donors = bounds.iter().map(|&(i, u)| Some((child(i)?, u)))
                .collect::<Option<Vec<_>>>()?;
            let supports: Vec<_> = bounds.iter().map(|&(_, u)| new.verts[u]).collect();
            let ids: Vec<_> = points.into_iter().collect();
            let samples: Vec<_> = ids.iter().map(|&id| new.verts[id]).collect();
            let weights = sculta_core::spatial::ordered_junction_weights(
                point(v), &supports, &samples,
            ).ok()?;
            for (id, ([a, b, c], weights)) in ids.into_iter().zip(weights) {
                let faces = [(&old.faces[bounds[0].0], v), donors[a], donors[b], donors[c]];
                let sample = RailSample::Corner { faces, weights };
                if patch_samples.insert(id, sample).is_some() { return None; }
            }
        }
        let mut fresh = HashSet::new();
        let mut used = HashSet::new();
        let mut joins = HashMap::<usize, Vec<usize>>::new();
        // BEGIN fork vertex charts
        let mut uv_corners = Vec::new();
        let mut uv_targets = Vec::new();
        let mut uv_origins = HashMap::new();
        // END fork vertex charts
        for (_strip_index, walls) in strips.chunks_exact_mut(segments).enumerate() {
            let profile = &profiles[_strip_index];
            let [a,b,i,l] = profile.source;
            let layers = separate(a, b, walls, layer_mask[_strip_index])?;
            let mut donors = HashMap::new();
            for (at, v) in [a,b].into_iter().enumerate() {
                let rail = profile.lines[at].clone();
                let [left, right] = [profile.outer[at],profile.outer[at+2]];
                let cap = profile.caps[at];
                if let Some(id) = dst[v] {
                    if rails.get(&v)?.len() < 3 {
                        if !sculta_core::STUDIO_SQUARE_CORNER || odd != 0 || rail[half] != id {
                            return None;
                        }
                        centers.insert(id);
                    }
                }
                if rails.get(&v)?.len() >= 3 || terminal(v) {
                    if cap.is_some() { return None; }
                    used.insert(v);
                    for id in rail {
                        donors.insert(id, *patch_samples.get(&id)?);
                    }
                } else if let Some(c) = cap {
                    if !used.insert(v) || c == i || c == l || !old.faces[c].verts.contains(&v)
                        || (layers.is_none() && (old.faces[c].mat_id != old.faces[i].mat_id
                            || old.faces[c].op_id != old.faces[i].op_id))
                    {
                        return None;
                    }
                    let face = child(c)?;
                    for id in rail {
                        donors.insert(id, RailSample::Cap(face, id));
                    }
                } else {
                    if let Some(other) = joins.remove(&v) {
                        if !rail.iter().eq(other.iter().rev()) { return None; }
                    } else {
                        if !used.insert(v) { return None; }
                        joins.insert(v, rail.clone());
                    }
                    let tri = [point(v), new.verts[left], new.verts[right]];
                    for id in rail {
                        let weights = rail_weights(new.verts[id], tri)?;
                        donors.insert(id, RailSample::Weld {
                            faces: [(&old.faces[i], v), (child(i)?, left), (child(l)?, right)],
                            weights,
                        });
                    }
                }
            }
            if donors.len() != 2 * (segments + 1) || (layers.is_none() &&
                (old.faces[l].mat_id != old.faces[i].mat_id || old.faces[l].op_id != old.faces[i].op_id))
            {
                return None;
            }
            for (index, wall) in walls.iter_mut().enumerate() {
                let q = &wall.verts;
                if q.iter().any(|&v| pairs[v].is_some() && !centers.contains(&v)) { return None; }
                fresh.extend(q.iter().copied());
                if let Some(rows) = &layers {
                    let (donor, uv, colors) = rows.get(index)?;
                    wall.mat_id = old.faces[*donor].mat_id;
                    wall.op_id = old.faces[*donor].op_id;
                    wall.uvs.clone_from(uv);
                    wall.colors.clone_from(colors);
                    // BEGIN fork vertex charts
                    for (k, &uv) in uv.iter().enumerate() {
                        let source_vertex = if k < 2 { a } else { b };
                        if rails.get(&source_vertex)?.len() < 2 { continue; }
                        let vertex = wall.verts[k];
                        uv_origins.insert(vertex, source_vertex);
                        uv_targets.push((1, _strip_index * segments + index, k));
                        uv_corners.push(sculta_core::ops::ProfileUvCorner {
                            vertex, source_vertex, source_face: *donor, uv,
                        });
                    }
                    // END fork vertex charts
                } else {
                    wall.mat_id = old.faces[i].mat_id;
                    wall.op_id = old.faces[i].op_id;
                    wall.uvs = rail_layer(&donors, q, |f| &f.uvs)?;
                    wall.colors = rail_layer(&donors, q, |f| &f.colors)?;
                }
                wall.tags.clear();
                wall.add_tag("bevel");
            }
        }
        for (_index, patch) in patches.iter_mut().enumerate() {
            let q = &patch.verts;
            let RailSample::Corner { faces, .. } = patch_samples.get(&q[0])? else { return None; };
            let donor = faces[0].0;
            if q.iter().any(|&v| pairs[v].is_some() && !centers.contains(&v)) { return None; }
            fresh.extend(q.iter().copied());
            // BEGIN fork vertex charts
            if let Some((source_vertex, row)) = junctions.remove(&_index) {
                let parent = &old.faces[row.face];
                patch.mat_id = parent.mat_id;
                patch.op_id = parent.op_id;
                patch.uvs = row.uvs;
                patch.colors = row.colors;
                patch.tags.clear();
                patch.add_tag("bevel_corner");
                for (k, &uv) in patch.uvs.iter().enumerate() {
                    let vertex = patch.verts[k];
                    uv_origins.insert(vertex, source_vertex);
                    uv_targets.push((2, _index, k));
                    uv_corners.push(sculta_core::ops::ProfileUvCorner {
                        vertex, source_vertex, source_face: row.face, uv,
                    });
                }
                continue;
            }
            // END fork vertex charts
            patch.mat_id = donor.mat_id;
            patch.op_id = donor.op_id;
            patch.uvs = rail_layer(&patch_samples, q, |f| &f.uvs)?;
            patch.colors = rail_layer(&patch_samples, q, |f| &f.colors)?;
            patch.tags.clear();
            patch.add_tag("bevel_corner");
        }
        // BEGIN fork vertex charts
        merge_uv(trim, strips, patches, uv_corners, uv_targets, uv_origins)?;
        // END fork vertex charts
        if !centers.is_subset(&fresh) || fresh.len() - centers.len() != pairs.iter().filter(|v| v.is_none()).count()
            || cursor != patches.len() || used.len() != removed + centers.len() || !joins.is_empty() {
            return None;
        }
        for (&i, child) in pending.iter().zip(local.faces) {
            new.faces[i] = child;
        }
        return Some(changed);
    }
    let mut fans = sculta_core::boundary::WallFans::default();
    let mut single_sides = None;
    let strips = new.faces[n..]
        .iter()
        .take_while(|face| {
            let q = &face.verts;
            q.len() == 4 && (0..4).any(|k| trimmed.contains_key(&(q[k], q[(k + 1) % 4])))
        })
        .count();
    if strips == 0 {
        return None;
    }
    // BEGIN fork vertex charts
    let mut uv_corners = Vec::new();
    let mut uv_targets = Vec::new();
    let mut uv_origins = HashMap::new();
    let mut degree = vec![0usize; old.verts.len()];
    let mut straight = Vec::new();
    for face in &new.faces[n..n + strips] {
        let q = &face.verts;
        if let Some([a,b,_,_]) = borders.across(q,q) {
            degree[a] += 1;
            degree[b] += 1;
            straight.push((a, b));
        }
    }
    let mask = if straight.len() == strips { charts.profile_layer_mask(&straight).ok()? }
        else { vec![false; strips] };
    // END fork vertex charts
    for j in n..n + strips {
        let face = &new.faces[j];
        let q = &face.verts;
        if q.len() != 4 || q.iter().any(|&v| pairs[v].is_some()) {
            return None;
        }
        let [i,l,a,b,start] = borders.wall_pair(q, |_,_| true)?;
        if !seen.insert((a.min(b), a.max(b))) {
            return None;
        }
        let measures = sculta_core::spatial::StripMeasures::inspect(
            [point(a), point(b)], std::array::from_fn(|k| new.verts[q[k]]), 4).ok()?;
        measures.winding(new.face_normal(j), [old.face_normal(i), old.face_normal(l)], proven).ok()?;
        let percentage = count == 1 && changed == 4 && measures.proportional(
            [a, b], [&old.faces[i].verts, &old.faces[l].verts], point,
        );
        measures.resolved((!proven && !percentage).then_some(&mut amount)).ok()?;
        created.extend(q.iter().copied());
        endpoints.extend([a, b]);
        if strips == 1 {
            single_sides = Some([i, l]);
        }
        let (left, right) = (&old.faces[i], &old.faces[l]);
        let layers = if start == 1 {
            separate(b, a, std::slice::from_ref(face), mask[j - n])?
        } else { None };
        if layers.is_none() && (left.mat_id != right.mat_id || left.op_id != right.op_id) {
            return None;
        }
        let (trim, walls) = local.faces.split_at_mut(changed);
        let child = |id| pending[..changed].binary_search(&id).ok().map(|k| &trim[k]);
        let children = [child(i)?, child(l)?];
        let out = &mut walls[j - n];
        out.tags.clear();
        out.add_tag("bevel");
        if let Some(mut rows) = layers {
            let (donor, uv, colors) = rows.pop()?;
            out.mat_id = old.faces[donor].mat_id;
            out.op_id = old.faces[donor].op_id;
            out.uvs = uv;
            out.colors = colors;
            // BEGIN fork vertex charts
            for (k, &uv) in out.uvs.iter().enumerate() {
                let source_vertex = if k < 2 { b } else { a };
                if degree[source_vertex] < 2 { continue; }
                let vertex = q[k];
                uv_origins.insert(vertex, source_vertex);
                uv_targets.push((1, j - n, k));
                uv_corners.push(sculta_core::ops::ProfileUvCorner {
                    vertex, source_vertex, source_face: donor, uv,
                });
            }
            // END fork vertex charts
        } else {
            out.mat_id = left.mat_id;
            out.op_id = left.op_id;
            out.uvs = strip_layer([left, right], children, [a, b], q, start, |f| &f.uvs)?;
            out.colors = strip_layer([left, right], children, [a, b], q, start, |f| &f.colors)?;
        }
        fans.add(j,q,[a,b],start).ok()?;
    }
    for j in n + strips..new.faces.len() {
        let q = &new.faces[j].verts;
        // A single unprofiled strip can keep the original endpoint as a
        // triangular cap. Only a stamped replay may establish that identity.
        if proven && strips == 1 && count == 2 && q.len() == 3 && removed == 1 {
            let (root, center) = q.iter().find_map(|&id| pairs[id].map(|v| (id, v)))?;
            let incident: Vec<_> = old.faces.iter().enumerate().filter(|(_, f)| f.verts.contains(&center)).collect();
            let [a, b, c, d] = incident.as_slice() else { return None };
            let terminal = sculta_core::boundary::retained_terminal(
                root, q.as_slice().try_into().ok()?, new.faces[n].verts.as_slice().try_into().ok()?,
                single_sides?, [a.0, b.0, c.0, d.0], |edge| trimmed.get(&edge).copied(),
            ).ok()?;
            let (at, rail, supports) = (terminal.corner, terminal.rail, terminal.supports);
            let (wall, ends) = fans.at(rail[1], rail[0])?;
            if !ends.contains(&center) || !endpoints.remove(&center) {
                return None;
            }
            let (prior, patches) = local.faces.split_at_mut(changed + 1);
            let strip = &prior[changed + wall - n];
            if incident.iter().any(|(_, f)| {
                f.mat_id != strip.mat_id || f.op_id != strip.op_id
            }) {
                return None;
            }
            let child = |i| pending[..changed].binary_search(&i).ok().map(|k| &prior[k]);
            let mut neighbors = [strip; 3];
            neighbors[at] = child(supports[1])?;
            neighbors[(at + 2) % 3] = child(supports[0])?;
            let out = &mut patches[0];
            out.uvs = if mask[0] {
                let fan: Vec<_> = incident.iter().map(|(id, f)| (*id, f.verts.as_slice(), f.uvs.as_slice())).collect();
                sculta_core::boundary::retained_chart(
                    center, &fan, &supports, root, &strip.verts, &strip.uvs, &out.verts,
                    |id| new.verts.get(id).copied(),
                )?
            } else {
                patch_layer(&neighbors, q, |f| &f.uvs)?
            };
            out.colors = patch_layer(&neighbors, q, |f| &f.colors)?;
            out.mat_id = strip.mat_id;
            out.op_id = strip.op_id;
            out.tags.clear();
            out.add_tag("bevel_corner");
            continue;
        }
        if !(3..=256).contains(&q.len()) || q.iter().any(|v| !created.contains(v)) {
            return None;
        }
        let junction = fans.junction(q).ok()?;
        let (prior, patches) = local.faces.split_at_mut(changed + strips);
        // BEGIN fork vertex charts
        let center = junction.center;
        if degree[center] == q.len() && junction.walls.iter().all(|index| mask[*index - n]) {
            let cuts: Vec<_> = q.iter().map(|&id| new.verts[id]).collect();
            let row = charts.junction_samples(center, &junction.spokes, 1, &[cuts]).ok()?.pop()?;
            let out = &mut patches[j - n - strips];
            out.tags.clear();
            out.add_tag("bevel_corner");
            out.mat_id = old.faces[row.face].mat_id;
            out.op_id = old.faces[row.face].op_id;
            out.uvs = row.uvs;
            out.colors = row.colors;
            for (k, &uv) in out.uvs.iter().enumerate() {
                let vertex = q[k];
                uv_origins.insert(vertex, center);
                uv_targets.push((2, j - n - strips, k));
                uv_corners.push(sculta_core::ops::ProfileUvCorner {
                    vertex, source_vertex: center, source_face: row.face, uv,
                });
            }
            continue;
        }
        // END fork vertex charts
        let neighbors: Vec<_> = junction.walls
            .iter()
            .map(|index| &prior[changed + index - n])
            .collect();
        let first = neighbors[0];
        if neighbors
            .iter()
            .any(|f| f.mat_id != first.mat_id || f.op_id != first.op_id)
        {
            return None;
        }
        let out = &mut patches[j - n - strips];
        out.tags.clear();
        out.add_tag("bevel_corner");
        out.mat_id = first.mat_id;
        out.op_id = first.op_id;
        out.uvs = patch_layer(&neighbors, q, |f| &f.uvs)?;
        out.colors = patch_layer(&neighbors, q, |f| &f.colors)?;
    }
    // BEGIN fork vertex charts
    let (trim, generated) = local.faces.split_at_mut(changed);
    let (walls, patches) = generated.split_at_mut(strips);
    merge_uv(trim, walls, patches, uv_corners, uv_targets, uv_origins)?;
    // END fork vertex charts
    if dst
        .iter()
        .enumerate()
        .any(|(i, d)| d.is_none() != endpoints.contains(&i))
        || pairs
            .iter()
            .enumerate()
            .any(|(i, d)| d.is_none() != created.contains(&i))
    {
        return None;
    }
    for (&i, child) in pending.iter().zip(local.faces) {
        new.faces[i] = child;
    }
    Some(changed)
}

// Sample the same directed parent edge for both incident polygons.
// Independent barycentric projections can disagree by one ULP near a seam.
fn vertex_layer<const N: usize>(
    ring: &[usize],
    old: &[[f32; N]],
    child: &[usize],
    values: &mut [[f32; N]],
    rays: &HashMap<usize, (usize, usize, f64)>,
) -> Option<()> {
    if old.is_empty() && values.is_empty() {
        return Some(());
    }
    if old.len() != ring.len() || values.len() != child.len() {
        return None;
    }
    for (row, id) in values.iter_mut().zip(child) {
        if let Some(&(v, w, t)) = rays.get(id) {
            let a = old[ring.iter().position(|&i| i == v)?];
            let b = old[ring.iter().position(|&i| i == w)?];
            *row = std::array::from_fn(|k| {
                (f64::from(a[k]) * (1.0 - t) + f64::from(b[k]) * t) as f32
            });
        }
    }
    Some(())
}

#[derive(Clone, Copy)]
enum RailSample<'a> {
    Corner { faces: [(&'a Face, usize); 4], weights: [f64; 4] },
    Cap(&'a Face, usize),
    Weld { faces: [(&'a Face, usize); 3], weights: [f64; 3] },
}

fn rail_weights(p: Vec3, tri: [Vec3; 3]) -> Option<[f64; 3]> {
    sculta_core::spatial::clamped_patch(p, tri, sculta_core::STUDIO_CONCAVE_BEVEL, 2e-6)
}

fn rail_layer<const N: usize>(
    donors: &HashMap<usize, RailSample<'_>>,
    q: &[usize],
    values: fn(&Face) -> &[[f32; N]],
) -> Option<Vec<[f32; N]>> {
    if donors.values().all(|sample| match sample {
        RailSample::Cap(f, _) => values(f).is_empty(),
        RailSample::Corner { faces, .. } => faces.iter().all(|(f, _)| values(f).is_empty()),
        RailSample::Weld { faces, .. } => faces.iter().all(|(f, _)| values(f).is_empty()),
    }) {
        return Some(Vec::new());
    }
    let at = |(face, v): (&Face, usize)| {
        values(face).get(face.verts.iter().position(|id| *id == v)?).copied()
    };
    q.iter().map(|v| match donors.get(v)? {
        RailSample::Cap(f, id) => at((f, *id)),
        RailSample::Corner { faces, weights } => {
            let [a, b, c, d] = faces.map(at);
            let samples = [a?, b?, c?, d?];
            Some(std::array::from_fn(|i| (0..4).map(|k| weights[k] * f64::from(samples[k][i])).sum::<f64>() as f32))
        }
        RailSample::Weld { faces, weights } => {
            let [a, b, c] = faces.map(at);
            let samples = [a?, b?, c?];
            Some(sculta_core::spatial::CornerStencil { offsets: [0, 1, 2], coefficients: *weights }.evaluate(&samples))
        }
    }).collect()
}

fn patch_layer<const N: usize>(
    neighbors: &[&Face],
    ring: &[usize],
    values: fn(&Face) -> &[[f32; N]],
) -> Option<Vec<[f32; N]>> {
    if neighbors.iter().all(|f| values(f).is_empty()) {
        return Some(Vec::new());
    }
    ring.iter()
        .enumerate()
        .map(|(k, &v)| {
            let at = |i: usize| {
                let f = neighbors[i];
                values(f)
                    .get(f.verts.iter().position(|&id| id == v)?)
                    .copied()
            };
            let row = at(k)?;
            (row == at((k + ring.len() - 1) % ring.len())?).then_some(row)
        })
        .collect()
}

// Blender fbe6228777e7, bmesh_bevel.cc::bevel_build_edge_polygons,
// one segment without a seam. Each side inherits its own trimmed loops.
// The edge endpoints must agree across the old faces for that channel.
fn strip_layer<const N: usize>(
    parents: [&Face; 2],
    children: [&Face; 2],
    endpoints: [usize; 2],
    ring: &[usize],
    start: usize,
    values: fn(&Face) -> &[[f32; N]],
) -> Option<Vec<[f32; N]>> {
    if parents.iter().all(|f| values(f).is_empty()) {
        return Some(Vec::new());
    }
    let at = |f: &Face, id: usize| {
        let data = values(f);
        if data.len() != f.verts.len() {
            return None;
        }
        let v = data[f.verts.iter().position(|&i| i == id)?];
        v.iter().all(|x| x.is_finite()).then_some(v)
    };
    for v in endpoints {
        if at(parents[0], v)? != at(parents[1], v)? {
            return None;
        }
    }
    ring.iter()
        .enumerate()
        .map(|(k, &v)| {
            let side = ((k + 4 - start) % 4) / 2;
            at(children[side], v)
        })
        .collect()
}

// A translated flat inset stays on its support even when its four spokes
// change direction. Prove the cap and all four rim faces together.
pub(super) fn translated_inset(
    old: &PolyMesh,
    after: &PolyMesh,
    pairs: &[Option<usize>],
) -> Option<std::ops::Range<usize>> {
    use sculta_core::boundary::{band_order, planar_revision, PackingError};
    if old.verts.len() != after.verts.len()
        || pairs.len() != old.verts.len()
        || old.faces.len() != after.faces.len()
        || pairs.iter().enumerate().any(|(i, p)| *p != Some(i))
        || old
            .faces
            .iter()
            .zip(&after.faces)
            .any(|(a, b)| a.verts != b.verts)
    {
        return None;
    }
    let changes = |v: usize| studio_point(old.verts[v].to_array()) != after.verts[v].to_f32_array();
    let mut moved = (0..pairs.len()).filter(|&v| changes(v));
    let ids = [moved.next()?, moved.next()?, moved.next()?, moved.next()?];
    if moved.next().is_some() {
        return None;
    }
    let delta = |v: usize| after.verts[v] - old.verts[v];
    let span = ids
        .iter()
        .map(|&v| old.verts[v].len().max(after.verts[v].len()))
        .fold(0., f64::max);
    let tol = (2. * f64::from(f32::EPSILON) * span).min(1e-6);
    if ids.iter().any(|&v| (delta(v) - delta(ids[0])).len() > tol) {
        return None;
    }
    let index = old
        .faces
        .iter()
        .position(|f| f.verts.len() == 4 && ids.iter().all(|v| f.verts.contains(v)))?;
    let start = index.checked_sub(4)?;
    let cap = &old.faces[index];
    let plane = old.surfaces.get(cap.surface?.id as usize)?;
    let sculta_core::AnalyticSurface::Plane { normal, .. } = plane else {
        return None;
    };
    let axis = normal.to_array().iter().position(|v| v.abs() == 1.)?;
    if normal
        .to_array()
        .iter()
        .enumerate()
        .any(|(i, v)| i != axis && *v != 0.)
        || ids.iter().any(|&v| {
            studio_point(old.verts[v].to_array())[axis] != after.verts[v].to_f32_array()[axis]
        })
    {
        return None;
    }
    let rim = &old.faces[start..index];
    if rim
        .iter()
        .any(|f| f.verts.len() != 4 || f.mat_id != cap.mat_id || f.surface != cap.surface)
    {
        return None;
    }
    let outer: [_; 4] = std::array::from_fn(|k| rim[k].verts[0]);
    band_order(&outer, &cap.verts, rim.iter().map(|f| f.verts.as_slice()))?;
    let range = start..index + 1;
    for (i, face) in old.faces.iter().enumerate() {
        if !range.contains(&i) {
            if face.verts.iter().any(|v| ids.contains(v)) {
                return None;
            }
            continue;
        }
        let vertex = |k: usize| face.verts[k];
        let pair = |k| [old.verts[vertex(k)], after.verts[vertex(k)]];
        let ring: [_; 4] = std::array::from_fn(|k| pair(k)[1]);
        let normal = old.face_normal(i);
        if !planar_revision(plane, normal, 4, pair, None, 1e-6)
            || !PackingError::convex_domain(&ring, normal, 1e-6)
        {
            return None;
        }
    }
    Some(range)
}

// A cut through a planar wall leaves a pair of quads on the same
// support. Only the shared edge slides. Preserve the existing plane
// when both endpoints stay on their original rails and the opposite
// edge survives the exact Studio round trip.
fn sliding_panel(
    old: &PolyMesh,
    i: usize,
    face: &Face,
    points: &[Vec3],
    offset: usize,
) -> bool {
    let source = &old.faces[i];
    if source.verts.len() == 5 && face.verts.len() == 5 && points.len() == old.verts.len() {
        let Some(plane) = source.surface.and_then(|s| old.surfaces.get(s.id as usize)) else {
            return false;
        };
        return sculta_core::boundary::sliding_station(
            plane, old.face_normal(i),
            |k| [old.verts[source.verts[(k + offset) % 5]], points[face.verts[k]]],
            1e-6,
        );
    }
    if source.verts.len() != 4 || face.verts.len() != 4 || points.len() != old.verts.len() {
        return false;
    }
    let Some(plane @ sculta_core::AnalyticSurface::Plane { normal, .. }) =
        source.surface.and_then(|s| old.surfaces.get(s.id as usize))
    else {
        return false;
    };
    let Some(axis) = normal.to_array().iter().position(|v| v.abs() == 1.) else {
        return false;
    };
    if normal.to_array().iter().enumerate().any(|(i, v)| i != axis && *v != 0.) {
        return false;
    }
    let pair = |k: usize| [
        old.verts[source.verts[(k + offset) % 4]],
        points[face.verts[k]],
    ];
    let mut moved = [false; 4];
    for (k, changed) in moved.iter_mut().enumerate() {
        let [a, b] = pair(k);
        let packed = studio_point(a.to_array());
        if packed[axis] != b.to_f32_array()[axis] {
            return false;
        }
        *changed = packed != b.to_f32_array();
    }
    // A flat inset changes all four inner corners. Its preceding rim must
    // cover the reversed boundary on this very same oriented plane.
    if moved.iter().all(|&changed| changed) && i >= 4 {
        let q = &source.verts;
        let ring = &old.faces[i - 4..i];
        if ring.iter().all(|side| side.verts.len() == 4) && (0..4).all(|k| {
            let side = &ring[k];
            side.surface == source.surface && side.mat_id == source.mat_id
                && side.verts[3] == q[k]
                && side.verts[2] == q[(k + 1) % 4]
                && side.verts[1] == ring[(k + 1) % 4].verts[0]
        }) {
            return sculta_core::boundary::planar_revision(plane, old.face_normal(i), 4, pair, None, 1e-6);
        }
    }
    // Extruding the inner face retains its slot but appends the four walls.
    // The displaced cap can resize in its own plane only if both directed
    // bands still join the same rim. Wall storage order can differ from it.
    if source.has_tag("cap")
        && moved.iter().all(|&changed| changed)
        && i >= 4
        && i < old.faces.len().saturating_sub(4)
    {
        let rim = &old.faces[i - 4..i];
        let walls = &old.faces[old.faces.len() - 4..];
        if rim[0].surface.is_some()
            && rim[0].surface != source.surface
            && rim.iter().all(|f| f.verts.len() == 4 && f.surface == rim[0].surface && f.mat_id == source.mat_id)
            && walls.iter().all(|f| {
                f.has_tag("wall") && f.op_id == source.op_id && f.surface.is_none() && f.mat_id == source.mat_id
            })
        {
            use sculta_core::boundary::band_order;
            let base: [_; 4] = std::array::from_fn(|k| rim[k].verts[3]);
            let outer: [_; 4] = std::array::from_fn(|k| rim[k].verts[0]);
            if band_order(&outer, &base, rim.iter().map(|f| f.verts.as_slice())).is_some()
                && band_order(&base, &source.verts, walls.iter().map(|f| f.verts.as_slice())).is_some()
            {
                return sculta_core::boundary::planar_revision(plane, old.face_normal(i), 4, pair, None, 1e-6);
            }
        }
    }
    let Some(first) = (0..4).find(|&k| moved[k] && moved[(k + 1) % 4]) else {
        return false;
    };
    !moved[(first + 2) % 4] && !moved[(first + 3) % 4]
        && sculta_core::boundary::planar_revision(plane, old.face_normal(i), 4, pair, Some(first), 1e-6)
}

// A width revision slides the two corners shared with the last bevel wall.
// The directed cycle has already been matched by the caller. Only retain an
// analytic plane when both loops have the same support and orientation.
pub(super) fn keeps_plane(
    old: &PolyMesh,
    i: usize,
    face: &Face,
    points: &[Vec3],
    offset: usize,
) -> bool {
    let source = &old.faces[i];
    let n = source.verts.len();
    let Some(wall) = old.faces.last() else {
        return false;
    };
    if !wall.has_tag("bevel_corner") && !wall.has_tag("bevel") {
        return sliding_panel(old, i, face, points, offset);
    }
    if !(3..=256).contains(&n)
        || face.verts.len() != n
        || points.len() != old.verts.len()
        || !(wall.has_tag("bevel_corner") || (wall.verts.len() == 4 && wall.has_tag("bevel")))
        || wall.surface.is_some()
    {
        return false;
    }
    let Some(surface @ sculta_core::AnalyticSurface::Plane { .. }) =
        source.surface.and_then(|s| old.surfaces.get(s.id as usize))
    else {
        return false;
    };
    let id = |k: usize| source.verts[(k + offset) % n];
    let pair = |k: usize| [old.verts[id(k)], points[face.verts[k]]];
    let multiple = wall.has_tag("bevel_corner") || old
        .faces
        .iter()
        .rev()
        .take(2)
        .all(|f| f.has_tag("bevel_corner") || (f.has_tag("bevel") && f.verts.len() == 4));
    let sliding = if multiple {
        None
    } else {
        let shared = |k: usize| wall.verts.contains(&id(k));
        let Some(start) = (0..n).find(|&k| shared(k) && shared(k + 1)) else {
            return false;
        };
        if !(0..4).any(|k| wall.verts[k] == id(start + 1) && wall.verts[(k + 1) % 4] == id(start)) {
            return false;
        }
        for k in 0..n {
            if k != start && k != (start + 1) % n {
                let [a, b] = pair(k);
                if shared(k) || studio_point(a.to_array()) != b.to_f32_array() {
                    return false;
                }
            }
        }
        Some(start)
    };
    sculta_core::boundary::planar_revision(surface, old.face_normal(i), n, pair, sliding, 2e-6)
}


// A segment-count revision is a fresh evaluation of the same two rails.
// The Studio projection owns corner UVs only. Retained native faces keep
// their analytic supports and lineage. Never reuse retired strip IDs.
pub(in super::super) fn resegment(
    scene: &super::Scene,
    name: &str,
    projection: PolyMesh,
) -> Result<PolyMesh, String> {
    let fail = "Expected an isolated bevel profile on the original end planes";
    let source = scene.get_part(name).map_err(|e| e.to_string())?;
    let old = source.as_ref();
    let count = old.faces.iter().rev().take_while(|f| f.has_tag("bevel")).count();
    let n = old.faces.len() - count;
    let next = projection.faces.len().checked_sub(n).ok_or(fail)?;
    if count == next || count < 2 || next < 2 || projection.faces.len() > 20_000
        || old.render_meta.is_some() || !projection.materials.is_empty()
        || old.faces.iter().any(|f| !f.colors.is_empty())
        || projection.faces.iter().any(|f| f.mat_id != 0 || !f.colors.is_empty()
            || f.uvs.len() != f.verts.len() || f.uvs.iter().flatten().any(|x| !x.is_finite()))
    {
        return Err(fail.into());
    }
    let uses = sculta_core::spatial::revised_strip_rails(
        old, &projection, n, sculta_core::STUDIO_EDGE_SEGMENT_MAX, 2e-6,
    ).ok_or(fail)?;
    let donor = &old.faces[n];
    if old.faces[n..].iter().any(|f| f.tags != donor.tags || f.op_id != donor.op_id
        || f.surface.is_some() || f.mat_id != donor.mat_id)
    {
        return Err(fail.into());
    }
    let mut result = old.clone();
    result.faces.truncate(n);
    for ((a, b), runs) in result.faces.iter_mut().zip(&projection.faces).zip(uses) {
        if (runs > 0 && (a.mat_id != donor.mat_id || a.op_id != donor.op_id))
            || (runs == 0 && a.uvs != b.uvs)
        {
            return Err(fail.into());
        }
        a.verts.clone_from(&b.verts);
        a.uvs.clone_from(&b.uvs);
    }
    for f in &projection.faces[n..] {
        let mut row = donor.clone();
        row.lineage = result.alloc_lineage();
        row.verts.clone_from(&f.verts);
        row.uvs.clone_from(&f.uvs);
        result.faces.push(row);
    }
    result.verts = projection.verts;
    Ok(result)
}

pub(super) fn transfer(
    proven: bool,
    old: &PolyMesh,
    new: &mut PolyMesh,
    pairs: &[Option<usize>],
    pending: &[usize],
    retained: &[bool],
) -> Option<(usize, bool)> {
    if new.verts.len() < old.verts.len() {
        return dissolve(old, new, pairs, pending, retained).map(|parents| (parents, false));
    }
    if new.verts.len() > old.verts.len() {
        return bevel(old, new, pairs, pending, retained)
            .or_else(|| bevel_set(proven, old, new, pairs, pending, retained))
            .map(|parents| (parents, true));
    }
    let n = pending.len();
    let first = new.faces.len().checked_sub(n)?;
    let removed = old.faces.len().checked_sub(first)?;
    if !(3..=16).contains(&n)
        || n > pairs.len() / 2
        || !matches!(removed, 0 | 2)
        || retained.len() != old.faces.len()
        || !pending.iter().copied().eq(first..new.faces.len())
        || old.verts.len() != pairs.len()
        || new.verts.len() != pairs.len()
    {
        return None;
    }

    // Face counts differ, so the caller supplies only unique Studio position matches.
    let mut dst = vec![usize::MAX; pairs.len()];
    for (j, &pair) in pairs.iter().enumerate() {
        let i = pair?;
        if *dst.get(i)? != usize::MAX
            || !new.verts[j].is_finite()
            || new.verts[j].to_array() != studio_point(old.verts[i].to_array()).map(f64::from)
        {
            return None;
        }
        dst[i] = j;
    }

    let walls = &new.faces[first..];
    let mut seen = HashSet::new();
    let mut joins = HashSet::new();
    let mut rim = HashMap::new();
    let (mut left, mut right) = (Vec::new(), Vec::new());
    for (i, face) in walls.iter().enumerate() {
        let &[a, x, y, b] = face.verts.as_slice() else {
            return None;
        };
        let next = &walls[(i + 1) % n].verts;
        if next.first() != Some(&x)
            || next.get(3) != Some(&y)
            || !seen.insert(a)
            || !seen.insert(b)
            || !face.uvs.is_empty()
            || !face.colors.is_empty()
            || face.surface.is_some()
        {
            return None;
        }
        left.push(a);
        right.push(b);
        joins.insert((a.min(b), a.max(b)));
        rim.insert((x, a), None);
        rim.insert((b, y), None);
    }
    right.reverse();
    let mut caps = DirectedFaceIndex::new([left.as_slice(), right.as_slice()]);
    let mut prefix = new.faces[..first].iter();
    for (face, &kept) in old.faces.iter().zip(retained) {
        let mapped = face.verts.iter().map(|&v| dst.get(v).copied());
        if !kept {
            caps.take(&mapped.collect::<Option<Vec<_>>>()?)?;
            continue;
        }
        let ids = &prefix.next()?.verts;
        if !mapped.eq(ids.iter().copied().map(Some)) {
            return None;
        }
        for (k, &u) in ids.iter().enumerate() {
            let v = ids[(k + 1) % ids.len()];
            if joins.contains(&(u.min(v), u.max(v))) || rim.contains_key(&(v, u)) {
                return None;
            }
            let Some(owner) = rim.get_mut(&(u, v)) else {
                continue;
            };
            if owner.replace((face, k)).is_some() {
                return None;
            }
        }
    }
    if prefix.next().is_some() {
        return None;
    }

    let mut plan = Vec::with_capacity(n);
    for wall in walls {
        let v = &wall.verts;
        let sides = [rim[&(v[1], v[0])]?, rim[&(v[3], v[2])]?];
        let uvs = channel(sides, |f| f.uvs.as_slice())?;
        let colors = channel(sides, |f| f.colors.as_slice())?;
        plan.push((sides[0].0, uvs, colors));
    }
    // Keep the new lineage and no analytic surface. Side A owns the wall material.
    for (wall, (owner, uvs, colors)) in new.faces[first..].iter_mut().zip(plan) {
        wall.mat_id = owner.mat_id;
        wall.tags.clone_from(&owner.tags);
        wall.op_id = owner.op_id;
        wall.uvs = uvs;
        wall.colors = colors;
    }
    Some((removed, false))
}

fn canonical_source(old: &PolyMesh) -> Option<PolyMesh> {
    let mut source = old.clone();
    source.verts.clear();
    let mut ids = HashMap::new();
    for face in &mut source.faces {
        for v in &mut face.verts {
            let p = old.verts.get(*v)?;
            *v = *ids.entry(*v).or_insert_with(|| {
                source.verts.push(Vec3::from_array(studio_point(p.to_array()).map(f64::from)));
                source.verts.len() - 1
            });
        }
    }
    if source.verts.len() != old.verts.len() { return None; }
    Some(source)
}

// BEGIN fork vertex charts
pub(super) fn vertex_grid(old: &PolyMesh, new: &PolyMesh, proof: &str) -> Option<PolyMesh> {
    let mut fields = proof.split(':');
    let mode = fields.next()?;
    let amount = fields.next()?.parse().ok()?;
    let n = fields.next()?.parse().ok()?;
    let shape = fields.next()?.parse().ok()?;
    let clamp = match fields.next()? { "1" => true, "0" => false, _ => return None };
    let ids = fields.map(str::parse).collect::<Result<Vec<usize>, _>>().ok()?;
    let source = canonical_source(old)?;
    let mut expected = sculta_core::studio_vertex_grid(&source, &ids, mode, amount, n, shape, clamp).ok()?.mesh;
    let order = super::ordered_points(&expected, new)?;
    for (p, i) in new.verts.iter().zip(order) {
        if p.to_f32_array() != expected.verts[i].to_f32_array() { return None; }
        expected.verts[i] = *p;
    }
    Some(expected)
}
// END fork vertex charts
