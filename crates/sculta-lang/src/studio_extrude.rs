//! Recognize a single Sculta extrusion or recessed inset and its boundary before
//! transferring native channels through a geometry-only studio_replace.

use super::PolyMesh;
use sculta_core::SurfaceRef;

use sculta_core::boundary::{ComponentRemap, PackingError};

pub(super) fn transfer(
    old: &PolyMesh,
    new: &mut PolyMesh,
    pairs: &[Option<usize>],
    pending: &[usize],
    retained: &[bool],
    result: &mut PolyMesh,
    scene: &mut super::Scene,
) -> bool {
    let Some(&id) = pending.first() else {
        return false;
    };
    let base = old.faces.len();
    if id >= base
        || retained.len() != base
        || retained[id]
        || retained.iter().filter(|&&kept| !kept).count() != 1
    {
        return false;
    }
    let source = &old.faces[id];
    let n = source.verts.len();
    if !(3..=256).contains(&n)
        || !(source.colors.is_empty() || source.colors.len() == n)
        || new.faces.len() != base + n
        || new.verts.len() != old.verts.len() + n
        || pairs.len() != new.verts.len()
        || new.faces[id].verts.len() != n
        || pending.len() != n + 1
        || pending.iter().any(|&j| {
            let face = &new.faces[j];
            face.surface.is_some() || !face.uvs.is_empty() || !face.colors.is_empty()
        })
    {
        return false;
    }

    let paired: Vec<_> = pairs.iter().enumerate()
        .filter_map(|(j, &i)| i.map(|v| (j, v))).collect();
    let Ok(points) = ComponentRemap::new(old.verts.len(), new.verts.len(), &paired) else {
        return false;
    };
    let Some(recovered) = points.packed_band(old, new, id, pending) else {
        return false;
    };
    let inset = recovered.inset;
    if inset && (!source.colors.iter().all(|c| *c == source.colors[0] && c.iter().all(|x| x.is_finite()))
            || source.surface.is_some_and(|s| !matches!(old.surfaces.get(s.id as usize),
                Some(sculta_core::AnalyticSurface::Plane { .. }))))
    {
        return false;
    }
    let bottom = recovered.base;
    let proof = recovered.shift;
    let normal = old.face_normal(id);
    let cap_id = recovered.band.cap;
    let walls = recovered.band.walls;
    let top = &new.faces[cap_id].verts;

    let surface = if let Some(reference) = source.surface {
        let Some(surface) = old.surfaces.get(reference.id as usize) else {
            return false;
        };
        let base: Vec<_> = bottom.iter().map(|&v| new.verts[v]).collect();
        let cap: Vec<_> = top.iter().map(|&v| new.verts[v]).collect();
        let Some(moved) = PackingError::support(surface, normal, &base, &cap, Some(&proof), 1e-6) else {
            return false;
        };
        Some((moved, reference.same_sense))
    } else {
        None
    };

    // Determine all wall charts before allocating an operation or changing any face.
    let mut charts = Vec::new();
    if !source.uvs.is_empty() {
        // Each donor point already passed the independent per-axis plane
        // test above. Bound the chart check by the same budget and local scale.
        let sample_eps = proof.plane_error;
        // A proven recessed ring has the same reversed shared cap edges.
        // Unfold its sloped walls from the inner chart using the core API.
        if !super::convex_plane_at_precision(old, source, normal, sample_eps) {
            return false;
        }
        for &wall in &walls {
            let Ok(chart) = new.extrusion_wall_uvs(cap_id, wall, &source.uvs) else {
                return false;
            };
            charts.push(chart);
        }
    }

    // Sculta's seam selector compares the latest operation against older
    // neighbours. Allocate from the scene only after proving the whole ring.
    let next = scene.clone().next_op();
    if old.faces.iter().any(|f| f.op_id >= next) {
        return false;
    }
    let operation = scene.next_op();
    let mut cap = source.clone();
    cap.verts.clone_from(top);
    cap.add_tag(if inset { "inner" } else { "cap" });
    cap.op_id = operation;
    if let Some((moved, same_sense)) = surface {
        cap.surface = Some(SurfaceRef::new(result.add_surface(moved), same_sense));
    }

    new.faces[cap_id] = cap;
    for (i, &j) in walls.iter().enumerate() {
        let wall = &mut new.faces[j];
        wall.op_id = operation;
        wall.mat_id = source.mat_id;
        if let Some(chart) = charts.get(i) {
            wall.uvs = chart.to_vec();
        }
        wall.tags.clear();
        wall.add_tag(if inset { "rim" } else { "wall" });
        if !source.colors.is_empty() {
            let a = source.colors[i];
            let b = source.colors[(i + 1) % n];
            wall.colors = vec![a, b, b, a];
        }
    }
    true
}

/// Keep a cap's analytic surface when an extrusion control translates that
/// same polygon again. Any shape change follows the normal invalidation path.
pub(super) fn translate_cap(
    old: &PolyMesh,
    id: usize,
    source: &mut super::Face,
    face: &super::Face,
    points: &[super::Vec3],
    offset: usize,
    result: &mut PolyMesh,
) -> bool {
    if !source.has_tag("cap") || source.verts.len() != face.verts.len() {
        return false;
    }
    let Some(reference) = source.surface else {
        return false;
    };
    let Some(surface) = old.surfaces.get(reference.id as usize) else {
        return false;
    };
    let normal = old.face_normal(id);
    let base: Vec<_> = (0..source.verts.len())
        .map(|i| old.verts[source.verts[(i + offset) % source.verts.len()]])
        .collect();
    let cap: Vec<_> = face.verts.iter().map(|&v| points[v]).collect();
    let Some(surface) = PackingError::support(surface, normal, &base, &cap, None, 1e-6) else {
        return false;
    };
    source.surface = Some(SurfaceRef::new(
        result.add_surface(surface),
        reference.same_sense,
    ));
    true
}
