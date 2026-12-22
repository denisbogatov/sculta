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
