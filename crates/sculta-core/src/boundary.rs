//! Read open borders without welding vertices or triangulating the mesh.
//! As in repair_mesh, the cap traverses each boundary edge opposite its wall.

use crate::mesh::EdgeAdjacency;
use std::collections::BTreeMap;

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
