//! Open selected edges by separating the incident face fans at their endpoints.
//!
//! See Blender Authors, GPL-2.0-or-later, MOD_edgesplit.cc::doEdgeSplit
//! (fbe6228777e7). This implementation uses the same corner connectivity
//! primitives as MeshInvariants and leaves edge selection to the caller.

use crate::invariants::{dsu_find, dsu_union, MeshInvariants};
use crate::mesh::{edge_key, PolyMesh};
use std::collections::{HashMap, HashSet};

/// A cut surface. Faces, their lineage, and all ordered corner data are unchanged.
pub struct EdgeSplit {
    pub mesh: PolyMesh,
    /// Original vertex index for every output vertex, including retained ones.
    pub source_vertices: Vec<usize>,
}

/// Split a nonempty set of undirected edges of a closed oriented manifold.
///
/// The first occurrence of each vertex keeps its index. Later disconnected
/// fans get copies in face/corner order, independent of edge selection order.
/// Rejects duplicate or missing edges and cuts that cannot be represented
/// with vertex indices alone (e.g. a lone edge on a box). The result is open.
pub fn split_edge_fans(input: &PolyMesh, edges: &[(usize, usize)]) -> Result<EdgeSplit, String> {
    let cuts: HashSet<_> = edges.iter().map(|&(a, b)| edge_key(a, b)).collect();
    if cuts.is_empty() || cuts.len() != edges.len() {
        return Err("edge split: select distinct edges".into());
    }
    let count = input.verts.len();
    let mut directed = HashMap::new();
    let mut start = 0usize;
    for face in &input.faces {
        let n = face.verts.len();
        if n < 3 || start + n > u32::MAX as usize {
            return Err("edge split: invalid corner count".into());
        }
        let mut seen = HashSet::with_capacity(n);
        for (i, &v) in face.verts.iter().enumerate() {
            let j = (i + 1) % n;
            if v >= count || !seen.insert(v) {
                return Err("edge split: invalid or repeated vertex".into());
            }
            directed.insert((v, face.verts[j]), ((start + i) as u32, (start + j) as u32));
        }
        start += n;
    }
    if cuts.iter().any(|e| !directed.contains_key(e)) {
        return Err("edge split: missing edge".into());
    }
    let inv = MeshInvariants::compute(input);
    if !inv.is_valid_solid() || inv.degenerate_faces != 0 {
        return Err("edge split: expected a closed oriented manifold".into());
    }

    // Opposite half-edges join the two corners at their common endpoint.
    // Walking both directions also joins the corners at the other endpoint.
    let mut parent: Vec<u32> = (0..start as u32).collect();
    for (&(a, b), &(corner, _)) in &directed {
        if !cuts.contains(&edge_key(a, b)) {
            let &(_, other) = directed
                .get(&(b, a))
                .ok_or("edge split: missing opposite")?;
            dsu_union(&mut parent, corner, other);
        }
    }

    let mut mesh = input.clone();
    let mut source_vertices: Vec<_> = (0..count).collect();
    let mut first = vec![true; count];
    let mut assigned = vec![usize::MAX; start];
    for (i, v) in mesh
        .faces
        .iter_mut()
        .flat_map(|f| f.verts.iter_mut())
        .enumerate()
    {
        let slot = &mut assigned[dsu_find(&mut parent, i as u32) as usize];
        if *slot == usize::MAX {
            *slot = if std::mem::take(&mut first[*v]) {
                *v
            } else {
                source_vertices.push(*v);
                mesh.verts.push(input.verts[*v]);
                mesh.verts.len() - 1
            };
        }
        *v = *slot;
    }
    mesh.placement_count = 1;
    let out = MeshInvariants::compute(&mesh);
    if out.boundary_edges != 2 * edges.len() || out.non_manifold_verts != 0 {
        return Err("edge split: selection does not separate the requested fans".into());
    }
    Ok(EdgeSplit {
        mesh,
        source_vertices,
    })
}

/// Directed corner provenance for [PolyMesh::divide_edges]. Each inner vector
/// follows one output polygon, in the same order as the input faces.
pub struct Division {
    pub mesh: PolyMesh,
    /// Global source corner indices and the step along the current face edge.
    pub corners: Vec<Vec<([usize; 2], u8)>>,
}

/// Check that storing an edge division in f32 preserves distinct vertices and
/// keeps each inserted vertex on its source edge. The distance bound is relative
/// to the edge length. The transverse bound permits only arithmetic roundoff.
///
/// ```
/// use sculta_core::{primitives::make_box,edge_split::packed_division};
/// let b = make_box(2.,4.,6.,1);
/// let e = &b.faces[0].verts;
/// let d = packed_division(&b, &[[e[0], e[1]]], 2).unwrap();
/// assert_eq!(d.mesh.verts.len(), 10);
/// assert_eq!(d.mesh.faces[0].verts.len(), 6);
/// ```
pub fn packed_division(
    source: &PolyMesh,
    edges: &[[usize; 2]],
    cuts: usize,
) -> Result<Division, String> {
    let mut division = source.divide_edges(edges, cuts)?;
    let mut occupied = HashSet::new();
    let n = source.verts.len();
    for (i, p) in division.mesh.verts.iter_mut().enumerate() {
        let packed = p.to_f32_array();
        let stored = crate::math::Vec3::from_array(packed.map(f64::from));
        if !stored.is_finite() || !occupied.insert(packed.map(|v| (v + 0.).to_bits())) {
            return Err("edge division lost a point at single precision".into());
        }
        if i < n {
            if stored != *p {
                return Err("expected single precision input positions".into());
            }
        } else {
            let [a, b] = edges[(i - n) / cuts];
            let axis = source.verts[b] - source.verts[a];
            let delta = stored - *p;
            if delta.len() > axis.len() * 1e-6
                || delta.cross(axis).len() > axis.len_sq() * (8. * f64::EPSILON)
            {
                return Err("rounded point departs from its edge".into());
            }
            *p = stored;
        }
    }
    Ok(division)
}
