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
