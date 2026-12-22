//! Linear cuts across a closed ring of planar quads.
//!
//! Reference for opposite-edge selection: Blender Authors (GPL-2.0-or-later),
//! editmesh_loopcut.cc, edgering_select and loopcut_exec (fbe6228777e7).
//! The fractions here are linear edge parameters, not a screen-space slide.

use crate::mesh::{edge_key, PolyMesh};
use crate::MeshInvariants;
use std::collections::HashSet;

/// Original vertices keep their indices. Face order follows the input.
pub struct RingCut {
    pub mesh: PolyMesh,
    /// Input face index for each output face, including unchanged faces.
    pub source_faces: Vec<usize>,
    /// Cross edges ordered by input face, then increasing cut fraction.
    pub edges: Vec<[usize; 2]>,
}

pub(crate) fn interpolate<const N: usize>(
    data: &[[f32; N]],
    i: usize,
    j: usize,
    t: f64,
) -> [f32; N] {
    std::array::from_fn(|k| (f64::from(data[i][k]) * (1.0 - t) + f64::from(data[j][k]) * t) as f32)
}

// Sample both sides from this face's own chart, even at a UV seam.
fn strip<const N: usize>(layer: &[[f32; N]], start: usize, lo: f64, hi: f64) -> Vec<[f32; N]> {
    if layer.is_empty() {
        return Vec::new();
    }
    let at = |i: usize, j: usize, t| interpolate(layer, (start + i) % 4, (start + j) % 4, t);
    vec![at(0, 1, lo), at(0, 1, hi), at(3, 2, hi), at(3, 2, lo)]
}

/// Subdivide a simple quad ring on a closed oriented solid. Each fraction
/// runs from the first seed vertex toward the second, carried consistently
/// across opposite edges. The fractions must increase strictly inside (0,1).
/// Children inherit face lineage, material, tags and surface references.
/// Rejects open, twisted, self-touching, nonconvex and nonplanar rings.
/// Rejects samples off a referenced analytic surface and more than one
/// million generated vertices. Does not check input self-intersections.
pub fn cut_quad_ring(
    input: &PolyMesh,
    seed: [usize; 2],
    fractions: &[f64],
    op_id: u32,
) -> Result<RingCut, String> {
    if fractions.is_empty()
        || !fractions.iter().all(|&t| 0.0 < t && t < 1.0)
        || fractions.windows(2).any(|p| p[0] >= p[1])
    {
        return Err("ring cut: expected increasing interior fractions".into());
    }
    if input.verts.iter().any(|p| !p.is_finite())
        || input
            .faces
            .iter()
            .any(|f| f.verts.len() < 3 || f.verts.iter().any(|&v| v >= input.verts.len()))
    {
        return Err("ring cut: invalid vertex or face".into());
    }
    let before = MeshInvariants::compute(input);
    if !before.is_valid_solid() || before.degenerate_faces != 0 {
        return Err("ring cut: expected a closed oriented solid".into());
    }

    let adjacency = input.build_adjacency();
    let mut visited = HashSet::new();
    let mut lanes = Vec::new();
    let mut placement = vec![None; input.faces.len()];
    let mut edge = seed;
    loop {
        let [a, b] = edge;
        if !visited.insert(a) || !visited.insert(b) {
            return Err("ring cut: repeated endpoint before closure".into());
        }
        let (id, start) = adjacency
            .edge_faces
            .get(&edge_key(a, b))
            .and_then(|owners| {
                owners.iter().find_map(|&id| {
                    let q = &input.faces[id].verts;
                    let start = q.iter().position(|&v| v == a)?;
                    (q[(start + 1) % q.len()] == b).then_some((id, start))
                })
            })
            .ok_or("ring cut: missing directed edge")?;
        let face = &input.faces[id];
        let q = &face.verts;
        if q.len() != 4 || placement[id].is_some() {
            return Err("ring cut: expected distinct quadrilaterals".into());
        }
        if (!face.uvs.is_empty() && face.uvs.len() != 4)
            || (!face.colors.is_empty() && face.colors.len() != 4)
            || face
                .uvs
                .iter()
                .flatten()
                .chain(face.colors.iter().flatten())
                .any(|x| !x.is_finite())
        {
            return Err("ring cut: incomplete or non-finite corner data".into());
        }
        let normal = input.face_normal(id);
        let point = |k: usize| input.verts[q[k % 4]];
        for k in 0..4 {
            let side = point(k + 1) - point(k);
            let across = point(k + 2) - point(k);
            if side.cross(across).dot(normal) <= 0.0 || side.dot(normal).abs() > 1e-10 * side.len()
            {
                return Err("ring cut: expected a planar convex quad".into());
            }
        }
        placement[id] = Some((lanes.len(), start));
        lanes.push(edge);
        edge = [q[(start + 3) % 4], q[(start + 2) % 4]];
        if edge == seed {
            break;
        }
    }
    if lanes.len() < 3 || lanes.len().saturating_mul(fractions.len()) > 1_000_000 {
        return Err("ring cut: invalid ring length or too many generated vertices".into());
    }

    let mut mesh = input.clone();
    mesh.faces.clear();
    let mut samples = Vec::with_capacity(lanes.len());
    for [a, b] in lanes {
        let mut row = vec![a];
        for &t in fractions {
            row.push(mesh.add_vert(input.verts[a].lerp(input.verts[b], t)));
        }
        row.push(b);
        samples.push(row);
    }
    let mut bounds = vec![0.0];
    bounds.extend_from_slice(fractions);
    bounds.push(1.0);
    let mut source_faces = Vec::new();
    let mut edges = Vec::new();
    for (id, face) in input.faces.iter().enumerate() {
        let Some((lane, start)) = placement[id] else {
            mesh.faces.push(face.clone());
            source_faces.push(id);
            continue;
        };
        let a = &samples[lane];
        let b = &samples[(lane + 1) % samples.len()];
        let area = input.face_area(id);
        let normal = input.face_normal(id);
        if let Some(reference) = face.surface {
            let surface = input
                .surfaces
                .get(reference.id as usize)
                .ok_or("ring cut: invalid surface reference")?;
            for &v in a.iter().chain(b) {
                let distance = surface.signed_distance(mesh.verts[v]);
                if !distance.is_finite() || distance.abs() > 1e-9 * area.sqrt() {
                    return Err("ring cut: sample off analytic surface".into());
                }
            }
        }
        let mut total = 0.0;
        for (i, ts) in bounds.windows(2).enumerate() {
            let mut child = face.clone();
            child
                .verts
                .copy_from_slice(&[a[i], a[i + 1], b[i + 1], b[i]]);
            child.op_id = op_id;
            child.uvs = strip(&face.uvs, start, ts[0], ts[1]);
            child.colors = strip(&face.colors, start, ts[0], ts[1]);
            let index = mesh.faces.len();
            mesh.faces.push(child);
            source_faces.push(id);
            if i != 0 {
                edges.push([a[i], b[i]]);
            }
            if mesh.face_normal(index).dot(normal) < 1.0 - 1e-9 {
                return Err("ring cut: child changed orientation".into());
            }
            total += mesh.face_area(index);
        }
        if !total.is_finite() || (area - total).abs() > area * 1e-9 {
            return Err("ring cut: inconsistent child areas".into());
        }
    }
    let after = MeshInvariants::compute(&mesh);
    if !after.is_valid_solid()
        || after.degenerate_faces != 0
        || before.euler != after.euler
        || before.components != after.components
    {
        return Err("ring cut: invalid result topology".into());
    }
    Ok(RingCut {
        mesh,
        source_faces,
        edges,
    })
}
