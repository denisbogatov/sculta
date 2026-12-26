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
    split_fans(input, edges, None)
}

/// Separate selected fans without interleaving copies belonging to disconnected
/// components. Keep all original labels. Append copies by decreasing component
/// size (ties by first face), then in corner order within each component.
/// Return both original and copied seam labels in first occurrence order, plus the original component count.
pub fn component_fans(
    input: &PolyMesh,
    edges: &[(usize, usize)],
) -> Result<(EdgeSplit, Vec<usize>, usize), String> {
    use crate::boundary::{vertex_face_groups, LocalRings};
    let n = input.verts.len();
    let groups = vertex_face_groups(n, input.faces.iter().map(|f| f.verts.as_slice()))?;
    let components = groups.len();
    if edges.is_empty() {
        return Err("edge split: no selected edges".into());
    }
    let mut owners = vec![usize::MAX; n];
    for (g, ids) in groups.iter().enumerate() {
        for &face in ids {
            for &v in &input.faces[face].verts {
                owners[v] = g;
            }
        }
    }
    let mut requests = vec![Vec::new(); groups.len()];
    for &(a, b) in edges {
        if a >= n || b >= n || owners[a] == usize::MAX || owners[a] != owners[b] {
            return Err("edge split: edge outside component".into());
        }
        requests[owners[a]].push((a, b));
    }
    let mut mesh = input.clone();
    let mut source_vertices: Vec<_> = (0..n).collect();
    for (ids, cuts) in groups.into_iter().zip(requests) {
        if cuts.is_empty() {
            continue;
        }
        let rows: Vec<_> = ids.iter().map(|&i| input.faces[i].verts.to_vec()).collect();
        let LocalRings {
            mut vertices,
            rings,
        } = LocalRings::from_selection(n, &rows)?;
        let mut part = PolyMesh::new();
        part.verts = vertices.iter().map(|&i| input.verts[i]).collect();
        for (&idx, ring) in ids.iter().zip(rings) {
            let mut f = input.faces[idx].clone();
            f.verts = ring.into();
            part.faces.push(f);
        }
        let local = |v| {
            vertices
                .binary_search(&v)
                .map_err(|_| "edge split: missing endpoint")
        };
        let mapped = cuts
            .iter()
            .map(|&(a, b)| Ok((local(a)?, local(b)?)))
            .collect::<Result<Vec<_>, String>>()?;
        let split = split_edge_fans(&part, &mapped)?;
        for &i in &split.source_vertices[vertices.len()..] {
            let original = vertices[i];
            vertices.push(mesh.verts.len());
            source_vertices.push(original);
            mesh.verts.push(input.verts[original]);
        }
        for (&i, face) in ids.iter().zip(split.mesh.faces) {
            mesh.faces[i].verts = face.verts.iter().map(|&v| vertices[v]).collect();
        }
    }
    // Each original corner must still resolve to the same vertex. Count
    // exposed sides by original endpoints, not just by total boundary length.
    let mut used = vec![false; source_vertices.len()];
    let mut original = vec![false; n];
    for (&before, &after) in input
        .faces
        .iter()
        .flat_map(|f| &f.verts)
        .zip(mesh.faces.iter().flat_map(|f| &f.verts))
    {
        if source_vertices[after] != before || (!original[before] && before != after) {
            return Err("edge split: lost original corner".into());
        }
        original[before] = true;
        used[after] = true;
    }
    if used.contains(&false) {
        return Err("edge split: unreferenced vertex".into());
    }
    let mut counts = HashMap::new();
    for &(a, b) in edges {
        counts.insert(edge_key(a, b), 2usize);
    }
    let result = crate::boundary::polygon_edges(mesh.faces.iter().map(|f| f.verts.as_slice()))?;
    for ([a, b], users) in result.edges.into_iter().zip(result.owners) {
        if users.len() != 1 {
            continue;
        }
        let key = edge_key(source_vertices[a], source_vertices[b]);
        let left = counts
            .get_mut(&key)
            .ok_or("edge split: unexpected boundary")?;
        *left = left
            .checked_sub(1)
            .ok_or("edge split: duplicated boundary")?;
    }
    if counts.values().any(|&v| v != 0) {
        return Err("edge split: missing boundary".into());
    }
    let split: HashSet<_> = source_vertices[n..].iter().copied().collect();
    let mut seen = HashSet::new();
    let seam = mesh
        .faces
        .iter()
        .flat_map(|f| f.verts.iter().copied())
        .filter(|&v| split.contains(&source_vertices[v]) && seen.insert(v))
        .collect();
    mesh.placement_count = 1;
    Ok((
        EdgeSplit {
            mesh,
            source_vertices,
        },
        seam,
        components,
    ))
}

/// Split all the sides of one polygon in a single closed shell. Keep existing
/// vertex labels on the rest of the shell. New labels follow the polygon's
/// directed corners, even if it is the first polygon in the mesh.
/// The second result lists the other source corners of each rim vertex in
/// flattened face order. The caller must supply the inspected ring verbatim.
pub fn detach_polygon(
    input: &PolyMesh,
    face: usize,
    perimeter: &[(usize, usize)],
) -> Result<(EdgeSplit, Vec<Vec<usize>>), String> {
    let ring = &input
        .faces
        .get(face)
        .ok_or("edge split: missing polygon")?
        .verts;
    if ring.len() < 3
        || perimeter.len() != ring.len()
        || !ring
            .iter()
            .copied()
            .zip(ring.iter().copied().cycle().skip(1))
            .eq(perimeter.iter().copied())
    {
        return Err("edge split: expected the directed polygon perimeter".into());
    }
    let cut = split_fans(input, perimeter, Some(face))?;
    if crate::boolean::connected_face_groups(&cut.mesh).len() != 2 {
        return Err("edge split: expected one polygon and one connected exterior".into());
    }
    let n = input.verts.len();
    let mut slots = vec![None; n];
    for (slot, &label) in ring.iter().enumerate() {
        slots[label] = Some(slot);
    }
    let mut outside = vec![Vec::new(); ring.len()];
    let mut index = 0;
    for (fi, polygon) in cut.mesh.faces.iter().enumerate() {
        for (k, &label) in polygon.verts.iter().enumerate() {
            if fi == face {
                if label != n + k {
                    return Err("edge split: incomplete rim".into());
                }
            } else {
                if label != input.faces[fi].verts[k] {
                    return Err("edge split: exterior relabeled".into());
                }
                if let Some(slot) = slots[label] {
                    outside[slot].push(index)
                }
            }
            index += 1;
        }
    }
    Ok((cut, outside))
}

fn split_fans(
    input: &PolyMesh,
    edges: &[(usize, usize)],
    detached: Option<usize>,
) -> Result<EdgeSplit, String> {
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
    if let Some(fi) = detached {
        // Reserve new labels on these DSU roots before first-use numbering.
        let base: usize = input.faces[..fi].iter().map(|p| p.verts.len()).sum();
        for (k, &label) in input.faces[fi].verts.iter().enumerate() {
            let root = dsu_find(&mut parent, (base + k) as u32) as usize;
            assigned[root] = mesh.verts.len();
            source_vertices.push(label);
            mesh.verts.push(input.verts[label]);
        }
    }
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

/// First-use vertex correspondence after reading a divided surface back.
/// Selected segments use ascending endpoint pairs. The first segment keeps
/// the source selection slot and the remaining segments follow the split order.
pub struct DivisionReadback {
    /// Output vertex for each source vertex.
    pub retained: Vec<usize>,
    /// Inserted vertices in directed edge order.
    pub inserted: Vec<usize>,
    /// Face-local UVs of the divided source in directed polygon order.
    pub uvs: Vec<[f32; 2]>,
    pub selected: Vec<[usize; 2]>,
    /// Ordered source corner labels and interpolation numerators.
    pub corners: Vec<Vec<([usize; 2], u8)>>,
}

/// Verify a packed division, including the first corner and direction of
/// every face. The reader must number vertices in first-use order.
///
/// ```
/// use sculta_core::{primitives::make_box,edge_split::{packed_division,division_readback}};
/// let b = make_box(2.,4.,6.,1);
/// let q = &b.faces[0].verts;
/// let edges = [[q[0], q[1]], [q[0], q[3]]];
/// let mut m = packed_division(&b, &edges, 1).unwrap().mesh;
/// let mut ids = vec![usize::MAX; m.verts.len()];
/// let old = std::mem::take(&mut m.verts);
/// for f in &mut m.faces {
///     for v in &mut f.verts {
///         if ids[*v] == usize::MAX {
///             ids[*v] = m.verts.len();
///             m.verts.push(old[*v]);
///         }
///         *v = ids[*v];
///     }
/// }
/// let proof = division_readback(&b, &m, &edges, 1, &edges).unwrap();
/// assert_eq!(proof.selected, [[0,1],[0,5],[1,2],[4,5]]);
/// m.faces[0].verts.rotate_left(1);
/// assert!(division_readback(&b, &m, &edges, 1, &edges).is_err());
/// ```
pub fn division_readback(
    source: &PolyMesh,
    target: &PolyMesh,
    edges: &[[usize; 2]],
    cuts: usize,
    selected: &[[usize; 2]],
) -> Result<DivisionReadback, String> {
    division_readback_at(source, target, edges, cuts, selected, None)
}

/// Like [division_readback], but verify the exact decimal round trip of
/// inserted points as well. Never let a reader move an original point or
/// turn two distinct points into coincident vertices.
///
/// ```
/// use sculta_core::{primitives::make_box,quad_ring::stored_position,
///     edge_split::{division_readback_at,packed_division},math::Vec3};
/// let b = make_box(2.,4.,6.,1);
/// let e = [[b.faces[0].verts[0], b.faces[0].verts[1]]];
/// let mut m = packed_division(&b,&e,2).unwrap().mesh;
/// let mut ids = [usize::MAX; 10];
/// let old = std::mem::take(&mut m.verts);
/// for face in &mut m.faces {
///     for v in &mut face.verts {
///         if ids[*v] == usize::MAX {
///             ids[*v] = m.verts.len();
///             m.verts.push(Vec3::from_array(stored_position(old[*v], 6).unwrap()));
///         }
///         *v = ids[*v];
///     }
/// }
/// assert!(division_readback_at(&b,&m,&e,2,&e,Some(6)).is_ok());
/// m.verts[1].x += 1e-6;
/// assert!(division_readback_at(&b,&m,&e,2,&e,Some(6)).is_err());
/// ```
pub fn division_readback_at(
    source: &PolyMesh,
    target: &PolyMesh,
    edges: &[[usize; 2]],
    cuts: usize,
    selected: &[[usize; 2]],
    decimals: Option<usize>,
) -> Result<DivisionReadback, String> {
    let division = packed_division(source, edges, cuts)?;
    let expected = &division.mesh;
    if expected.verts.len() != target.verts.len() || expected.faces.len() != target.faces.len() {
        return Err("changed edge division dimensions".into());
    }
    let mut ids = vec![usize::MAX; expected.verts.len()];
    let mut points = Vec::with_capacity(ids.len());
    for (a, b) in expected.faces.iter().zip(&target.faces) {
        if a.verts.len() != b.verts.len() {
            return Err("changed division polygon".into());
        }
        for (&v, &actual) in a.verts.iter().zip(&b.verts) {
            let id = crate::quad_ring::first_use(v, &expected.verts, &mut ids, &mut points)?;
            if actual != id {
                return Err("changed division corner order".into());
            }
        }
    }
    if let Some(precision) = decimals {
        let mut distinct = HashSet::new();
        for (v, &id) in ids.iter().enumerate() {
            let p = points.get_mut(id).ok_or("unused division vertex")?;
            let packed = crate::quad_ring::stored_position(*p, precision)?;
            if v < source.verts.len() && p.to_array() != packed {
                return Err("reader moved original division point".into());
            }
            if !distinct.insert(packed.map(|x| (x + 0.).to_bits())) {
                return Err("reader merged subdivision points".into());
            }
            *p = crate::math::Vec3::from_array(packed);
        }
    }
    if points != target.verts {
        return Err("changed division positions".into());
    }
    let inserted = ids.split_off(source.verts.len());
    let split: HashMap<_, _> = edges
        .iter()
        .enumerate()
        .map(|(i, &[a, b])| (edge_key(a, b), (i, a)))
        .collect();
    let incidence = source.build_adjacency();
    let mut seen = HashSet::new();
    let mut picks = Vec::new();
    let pair = |a: usize, b: usize| [a.min(b), a.max(b)];
    for &[a, b] in selected {
        let key = edge_key(a, b);
        if !seen.insert(key) || !incidence.edge_faces.contains_key(&key) {
            return Err("missing or repeated selected edge".into());
        }
        picks.push(match split.get(&key) {
            Some(&(i, start)) => pair(ids[start], inserted[i * cuts]),
            None => pair(ids[a], ids[b]),
        });
    }
    for (i, &[a, b]) in edges.iter().enumerate() {
        if seen.contains(&edge_key(a, b)) {
            let row = &inserted[i * cuts..(i + 1) * cuts];
            picks.extend(row.windows(2).map(|p| pair(p[0], p[1])));
            picks.push(pair(row[cuts - 1], ids[b]));
        }
    }
    Ok(DivisionReadback {
        retained: ids,
        inserted,
        selected: picks,
        uvs: expected
            .faces
            .iter()
            .flat_map(|f| f.uvs.iter().copied())
            .collect(),
        corners: division.corners,
    })
}

/// Recover the exact per-face layers of a proposed packed division. The
/// source indices in the edge list follow first use. The proposal may use
/// any bijective vertex numbering but must preserve polygon and corner order.
///
/// ```
/// use sculta_core::{primitives::make_box,edge_split::{packed_division,verify_division}};
/// let b = make_box(2.,4.,6.,1);
/// let q = &b.faces[0].verts;
/// let mut m = packed_division(&b, &[[q[0], q[1]]], 2).unwrap().mesh;
/// assert!(verify_division(&b,&m,&[[0,1]],2).is_ok());
/// m.verts[8].x += 0.1;
/// assert!(verify_division(&b,&m,&[[0,1]],2).is_err());
/// ```
pub fn verify_division(
    source: &PolyMesh,
    proposal: &PolyMesh,
    edges: &[[usize; 2]],
    cuts: usize,
) -> Result<PolyMesh, String> {
    let mut seen = HashSet::new();
    let order: Vec<_> = source
        .faces
        .iter()
        .flat_map(|f| f.verts.iter().copied())
        .filter(|&v| seen.insert(v))
        .collect();
    let mut input = Vec::with_capacity(edges.len());
    for &[a, b] in edges {
        input.push([
            *order.get(a).ok_or("missing first endpoint")?,
            *order.get(b).ok_or("missing second endpoint")?,
        ]);
    }
    let out = packed_division(source, &input, cuts)?.mesh;
    if out.faces.len() != proposal.faces.len() || out.verts.len() != proposal.verts.len() {
        return Err("changed edge division dimensions".into());
    }
    let mut mapped = vec![None; out.verts.len()];
    let mut used = HashSet::new();
    for (a, b) in out.faces.iter().zip(&proposal.faces) {
        if a.verts.len() != b.verts.len() {
            return Err("changed edge division face".into());
        }
        for (&v, &w) in a.verts.iter().zip(&b.verts) {
            if let Some(id) = mapped[v] {
                if id != w {
                    return Err("split vertex disconnected".into());
                }
            } else if used.insert(w)
                && proposal
                    .verts
                    .get(w)
                    .is_some_and(|p| p.to_f32_array() == out.verts[v].to_f32_array())
            {
                mapped[v] = Some(w);
            } else {
                return Err("changed division position".into());
            }
        }
    }
    if used.len() != out.verts.len() {
        return Err("unused division vertex".into());
    }
    Ok(out)
}
