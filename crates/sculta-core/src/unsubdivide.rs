//! Topological inverse of regular quad refinement.
//!
//! Reference for alternating passes: Blender Authors (GPL-2.0-or-later),
//! bmesh_decimate_unsubdivide.cc, BM_mesh_decimate_unsubdivide_ex (fbe6228777e7).
//! This restricted variant uses an explicit survivor instead of a traversal seed.

use crate::mesh::PolyMesh;
use std::collections::{BTreeMap, HashMap, VecDeque};

/// All indices refer to the unchanged input mesh, including after multiple passes.
#[derive(Debug)]
pub struct QuadReduction {
    /// Surviving vertex indices in ascending order after each pass.
    pub survivors: Vec<Vec<usize>>,
    /// Oriented final loops, ordered by the last dissolved vertex.
    pub quads: Vec<[usize; 4]>,
}

type Fans = BTreeMap<usize, BTreeMap<usize, usize>>;

// Each corner directs the outgoing neighbour to the incoming neighbour.
// Require a single closed cycle even at vertices which will survive.
fn fans(quads: &[[usize; 4]]) -> Result<Fans, String> {
    let mut links = Fans::new();
    for q in quads {
        for i in 0..4 {
            let v = q[i];
            if q[..i].contains(&v)
                || links
                    .entry(v)
                    .or_default()
                    .insert(q[(i + 1) % 4], q[(i + 3) % 4])
                    .is_some()
            {
                return Err("Repeated corner or directed edge".into());
            }
        }
    }
    for ring in links.values() {
        if ring.len() < 3 {
            return Err("Expected at least three neighbours per vertex".into());
        }
        let start = *ring.first_key_value().unwrap().0;
        let mut next = start;
        for i in 0..ring.len() {
            next = *ring.get(&next).ok_or("Open quad fan")?;
            if (next == start) != (i + 1 == ring.len()) {
                return Err("Non-manifold quad fan".into());
            }
        }
    }
    Ok(links)
}

impl PolyMesh {
    /// Plan alternating four-valent fan dissolves on one closed oriented quad shell.
    /// Two passes undo one regular refinement. Keep `anchor` in every pass.
    /// Returns an error if the requested number of passes cannot finish.
    /// Topology only. Callers must validate the embedding, assign face attributes
    /// and check chart boundaries before replacing any geometry.
    pub fn unsubdivide_plan(
        &self,
        anchor: usize,
        iterations: usize,
    ) -> Result<QuadReduction, String> {
        if iterations == 0 || anchor >= self.verts.len() {
            return Err("Choose a vertex to keep and a positive pass count".into());
        }
        let mut quads = Vec::with_capacity(self.faces.len());
        for f in &self.faces {
            let q: [usize; 4] = f
                .verts
                .as_slice()
                .try_into()
                .map_err(|_| "Expected only quads")?;
            if q.iter().any(|&v| v >= self.verts.len()) {
                return Err("Vertex index outside mesh".into());
            }
            quads.push(q);
        }
        let mut links = fans(&quads)?;
        if links.len() != self.verts.len() {
            return Err("Unused vertices in quad mesh".into());
        }
        let mut survivors = Vec::new();
        for _ in 0..iterations {
            let mut keep = HashMap::from([(anchor, true)]);
            let mut queue = VecDeque::from([anchor]);
            while let Some(v) = queue.pop_front() {
                let other = !keep[&v];
                for &w in links.get(&v).ok_or("Missing survivor")?.keys() {
                    if let Some(&known) = keep.get(&w) {
                        if known != other {
                            return Err("Cannot alternate around an odd cycle".into());
                        }
                    } else {
                        keep.insert(w, other);
                        queue.push_back(w);
                    }
                }
            }
            if keep.len() != links.len() {
                return Err("Expected a single connected quad shell".into());
            }
            quads.clear();
            let mut retained = Vec::new();
            for (v, ring) in links {
                if keep[&v] {
                    retained.push(v);
                } else {
                    if ring.len() != 4 {
                        return Err("Only four-way fans may dissolve".into());
                    }
                    let a = *ring.first_key_value().unwrap().0;
                    let b = ring[&a];
                    let c = ring[&b];
                    quads.push([a, b, c, ring[&c]]);
                }
            }
            links = fans(&quads)?;
            if !links.keys().copied().eq(retained.iter().copied()) {
                return Err("Lost a retained vertex".into());
            }
            survivors.push(retained);
        }
        Ok(QuadReduction { survivors, quads })
    }
}
