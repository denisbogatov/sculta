//! Read open borders without welding vertices or triangulating the mesh.
//! As in repair_mesh, the cap traverses each boundary edge opposite its wall.

use crate::mesh::EdgeAdjacency;
use std::collections::BTreeMap;

/// Undirected edges numbered by first use in the original face loops.
/// Each corner maps to the outgoing edge, including the closing edge.
/// Owner indices follow face order, even on non-manifold input.
#[derive(Debug, PartialEq, Eq)]
pub struct PolygonEdges {
    pub edges: Vec<[usize; 2]>,
    pub corner_edges: Vec<usize>,
    pub owners: Vec<Vec<usize>>,
    pub neighbors: std::collections::HashMap<usize, Vec<usize>>,
}

/// Index authoring polygons without welding or introducing diagonals.
/// Sparse labels are allowed. The map's values follow first edge use,
/// not angular order. This does not certify a manifold surface.
///
/// ```
/// use sculta_core::boundary::polygon_edges;
/// let topo = polygon_edges([&[4,9,2,7][..], &[2,9,6]]).unwrap();
/// assert_eq!(topo.edges[1], [2,9]);
/// assert_eq!(topo.corner_edges, [0,1,2,3,1,4,5]);
/// assert_eq!(topo.owners[1], [0,1]);
/// assert_eq!(topo.neighbors[&9], [4,2,6]);
/// assert!(polygon_edges([&[0,1,1][..]]).is_err());
/// ```
pub fn polygon_edges<'a>(
    faces: impl IntoIterator<Item = &'a [usize]>,
) -> Result<PolygonEdges, String> {
    use std::collections::HashMap;
    let mut corner_edges = Vec::new();
    let mut owners = Vec::<Vec<usize>>::new();
    let mut neighbors = HashMap::<usize, Vec<usize>>::new();
    let edges = ordered_pairs(faces, |i, id, [u, v]| {
        if id == owners.len() {
            owners.push(Vec::new());
            neighbors.entry(u).or_default().push(v);
            neighbors.entry(v).or_default().push(u);
        }
        owners[id].push(i);
        corner_edges.push(id);
    })?;
    Ok(PolygonEdges {
        edges,
        corner_edges,
        owners,
        neighbors,
    })
}

pub(crate) fn ordered_pairs<'a>(
    faces: impl IntoIterator<Item = &'a [usize]>,
    mut visit: impl FnMut(usize, usize, [usize; 2]),
) -> Result<Vec<[usize; 2]>, String> {
    let mut ids = std::collections::HashMap::new();
    let mut edges = Vec::new();
    for (i, row) in faces.into_iter().enumerate() {
        if row.len() < 3 {
            return Err("edges: incomplete face".into());
        }
        for (u, v) in sides(row) {
            if u == v {
                return Err("edges: repeated adjacent vertex".into());
            }
            let pair = crate::mesh::edge_key(u, v);
            let id = *ids.entry(pair).or_insert_with(|| {
                edges.push([pair.0, pair.1]);
                edges.len() - 1
            });
            visit(i, id, edges[id]);
        }
    }
    Ok(edges)
}

pub(crate) fn sides(row: &[usize]) -> impl Iterator<Item = (usize, usize)> + '_ {
    row.iter().copied().zip(row.iter().copied().cycle().skip(1))
}

/// A simple open border in cap winding, without a repeated closing vertex.
#[derive(Debug, PartialEq, Eq)]
pub struct CapLoop {
    /// Starts at the smallest vertex index.
    pub vertices: Vec<usize>,
    /// Face on the opposite side of each edge from i to (i + 1) % len.
    pub walls: Vec<usize>,
}

impl EdgeAdjacency {
    /// Trace all disjoint open borders in increasing order of first vertex.
    ///
    /// Call on the result of PolyMesh::build_adjacency. A closed surface
    /// returns an empty list. Rejects edges shared by more than two faces,
    /// inconsistent winding and borders meeting at a vertex. This is a
    /// topology query, not a planarity or self-intersection check.
    pub fn cap_loops(&self) -> Result<Vec<CapLoop>, String> {
        let mut next = BTreeMap::new();
        for (&(a, b), faces) in &self.edge_faces {
            let forward = self.directed_counts.get(&(a, b)).copied().unwrap_or(0);
            let reverse = self.directed_counts.get(&(b, a)).copied().unwrap_or(0);
            let (start, end) = match (faces.len(), forward, reverse) {
                (2, 1, 1) if faces[0] != faces[1] => continue,
                (1, 1, 0) => (b, a),
                (1, 0, 1) => (a, b),
                _ => return Err("cap loops: expected consistently oriented manifold edges".into()),
            };
            if next.insert(start, (end, faces[0])).is_some() {
                return Err("cap loops: borders share a vertex".into());
            }
        }
        let mut loops = Vec::new();
        while let Some((&start, _)) = next.first_key_value() {
            let mut vertices = Vec::new();
            let mut walls = Vec::new();
            let mut at = start;
            loop {
                let (to, wall) = next.remove(&at).ok_or("cap loops: incomplete border")?;
                vertices.push(at);
                walls.push(wall);
                at = to;
                if at == start {
                    break;
                }
            }
            loops.push(CapLoop { vertices, walls });
        }
        Ok(loops)
    }
}

/// Join plan for a coplanar quad pair. Corners are (face, local corner)
/// pairs in input order, including both donors at each end of the seam.
#[derive(Debug, PartialEq, Eq)]
pub struct QuadJoin {
    pub vertices: [usize; 6],
    pub corners: [Vec<(usize, usize)>; 6],
}

impl crate::mesh::PolyMesh {
    /// Plan dissolution of one shared edge without dropping collinear rim
    /// vertices. Only convex, coplanar unions with matching face attributes
    /// and continuous corner data qualify. The angle limit is exclusive,
    /// in radians. Does not mutate the mesh or assign new lineage.
    ///
    /// Selection semantics reference Blender Authors, bmo_dissolve.cc,
    /// bmo_dissolve_faces_exec (fbe6228777e7, GPL-2.0-or-later).
    pub fn planar_quad_join(
        &self,
        faces: [usize; 2],
        angle_limit: f64,
    ) -> Result<QuadJoin, String> {
        if faces[0] == faces[1] || !(angle_limit > 0. && angle_limit <= std::f64::consts::PI) {
            return Err("select two different quads and a positive angle up to pi".into());
        }
        let mut patch = Self::new();
        for id in faces {
            let f = self.faces.get(id).ok_or("invalid quad index")?;
            if f.verts.len() != 4
                || f.verts.iter().enumerate().any(|(i, v)| {
                    f.verts[..i].contains(v) || !self.verts.get(*v).is_some_and(|p| p.is_finite())
                })
                || !matches!(f.uvs.len(), 0 | 4)
                || !matches!(f.colors.len(), 0 | 4)
                || !f.uvs.iter().flatten().all(|v| v.is_finite())
                || !f.colors.iter().flatten().all(|v| v.is_finite())
            {
                return Err("invalid quad positions or corner data".into());
            }
            patch.faces.push(f.clone());
        }
        let (a, b) = (&patch.faces[0], &patch.faces[1]);
        if a.mat_id != b.mat_id || a.tags != b.tags || a.surface != b.surface {
            return Err("incompatible quad attributes".into());
        }
        let shared: Vec<_> = a
            .verts
            .iter()
            .copied()
            .filter(|v| b.verts.contains(v))
            .collect();
        if shared.len() != 2 {
            return Err("select quads sharing exactly one edge".into());
        }
        let edge = crate::mesh::edge_key(shared[0], shared[1]);
        let adj = self.build_adjacency();
        let owners = adj.edge_faces.get(&edge).ok_or("missing shared edge")?;
        if owners.len() != 2 || !faces.iter().all(|id| owners.contains(id)) {
            return Err("expected a manifold shared edge".into());
        }
        let [mut border] = <[_; 1]>::try_from(patch.build_adjacency().cap_loops()?)
            .map_err(|_| "expected a single quad pair boundary")?;
        border.vertices[1..].reverse();
        let vertices: [usize; 6] = border
            .vertices
            .try_into()
            .map_err(|_| "invalid quad pair perimeter")?;
        let corners = vertices.map(|v| {
            faces
                .iter()
                .filter_map(|&id| {
                    self.faces[id]
                        .verts
                        .iter()
                        .position(|&p| p == v)
                        .map(|k| (id, k))
                })
                .collect::<Vec<_>>()
        });
        for donors in &corners {
            if let &[(_, i), (_, j)] = donors.as_slice() {
                if a.uvs.get(i) != b.uvs.get(j) || a.colors.get(i) != b.colors.get(j) {
                    return Err("cannot dissolve a corner seam".into());
                }
            }
        }
        let normal = self.face_normal(faces[0]);
        let other = self.face_normal(faces[1]);
        let angle = normal.cross(other).len().atan2(normal.dot(other));
        if !angle.is_finite()
            || angle >= angle_limit
            || normal.len_sq() < 0.99
            || other.len_sq() < 0.99
        {
            return Err("invalid quad normals or angle limit exceeded".into());
        }
        let p = vertices.map(|v| self.verts[v] - self.verts[vertices[0]]);
        let extent = p.iter().map(|d| d.len()).fold(0., f64::max);
        let eps = 1e-10 * extent;
        if !extent.is_finite() || p.iter().any(|d| d.dot(normal).abs() > eps) {
            return Err("expected coplanar quads".into());
        }
        for i in 0..6 {
            let edge = p[(i + 1) % 6] - p[i];
            let length = edge.len();
            if length <= eps
                || p.iter()
                    .any(|&v| edge.cross(v - p[i]).dot(normal) < -eps * length)
            {
                return Err("expected a convex quad pair perimeter".into());
            }
        }
        Ok(QuadJoin { vertices, corners })
    }
}

/// Relative face orientation for one edge-connected component.
#[derive(Debug, PartialEq, Eq)]
pub struct WindingComponent {
    /// Input face indices in ascending order.
    pub faces: Vec<usize>,
    /// True when every edge in this component has two incident faces.
    pub closed: bool,
}

/// A topology-only plan. No point, face or corner data is rewritten.
#[derive(Debug, PartialEq, Eq)]
pub struct WindingPlan {
    pub components: Vec<WindingComponent>,
    /// Indexed by input face. The lowest face in each component stays fixed.
    pub flip: Vec<bool>,
}

/// Plan consistent polygon winding without welding, filling or changing indices.
///
/// Pass each polygon once, without a repeated closing vertex. The caller chooses
/// the final polarity of each component (e.g. by signed volume for closed solids).
/// Rejects repeated vertices, edges with more than two owners and contradictory
/// orientations. Does not check geometry or vertex fan connectivity.
pub fn winding_plan(rings: &[&[usize]]) -> Result<WindingPlan, String> {
    let mut seen = std::collections::HashSet::new();
    for ring in rings {
        seen.clear();
        if ring.len() < 3 || ring.iter().any(|&v| !seen.insert(v)) {
            return Err("winding requires simple polygons".into());
        }
    }
    let (mut plan, conflict) = propagate_winding(rings);
    if let Some(message) = conflict {
        return Err(message.into());
    }
    for component in &mut plan.components {
        component.faces.sort_unstable();
    }
    Ok(plan)
}

// Shared with repair_mesh stage 5, which keeps its best-effort traversal
// even when a strict topology query would reject the input.
pub(crate) fn propagate_winding(rings: &[&[usize]]) -> (WindingPlan, Option<&'static str>) {
    use crate::mesh::edge_key;
    use std::collections::{HashMap, VecDeque};

    let mut edges = HashMap::<_, Vec<_>>::new();
    for (fi, &ring) in rings.iter().enumerate() {
        for (i, &u) in ring.iter().enumerate() {
            let v = ring[(i + 1) % ring.len()];
            edges.entry(edge_key(u, v)).or_default().push((fi, u < v));
        }
    }
    let mut neighbors = vec![Vec::new(); rings.len()];
    let mut border = vec![false; rings.len()];
    let mut conflict = None;
    for owners in edges.values() {
        if let &[(a, da), (b, db)] = owners.as_slice() {
            // Adjacent faces must traverse their common edge in opposite directions.
            neighbors[a].push((b, da == db));
            neighbors[b].push((a, da == db));
        } else {
            if owners.len() > 2 {
                conflict = Some("winding requires at most two faces per edge");
            }
            for &(i, _) in owners {
                border[i] = true;
            }
        }
    }

    let mut components = Vec::new();
    let mut visited = vec![false; rings.len()];
    let mut flip = vec![false; rings.len()];
    for start in 0..rings.len() {
        if visited[start] {
            continue;
        }
        let mut faces = Vec::new();
        let mut closed = true;
        let mut queue = VecDeque::from([start]);
        visited[start] = true;
        while let Some(u) = queue.pop_front() {
            faces.push(u);
            closed &= !border[u];
            for &(v, same) in &neighbors[u] {
                let required = flip[u] ^ same;
                if !visited[v] {
                    visited[v] = true;
                    flip[v] = required;
                    queue.push_back(v);
                } else if flip[v] != required {
                    conflict = Some("contradictory winding around a face cycle");
                }
            }
        }
        components.push(WindingComponent { faces, closed });
    }
    (WindingPlan { components, flip }, conflict)
}
