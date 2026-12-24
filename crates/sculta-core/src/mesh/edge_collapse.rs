//! Directed edge contraction on closed polygon meshes.
//!
//! The surviving corner on each incident polygon comes from the second
//! endpoint. Other faces retain their corner data even across seams.

use super::PolyMesh;
use crate::boolean::{check_self_intersections, OverlapCheck, SELF_INTERSECTION_BUDGET};
use crate::MeshInvariants;

/// Placement of the surviving vertex of a directed edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EdgePlacement {
    Target,
    Midpoint,
}

/// Correspondence for one successful contraction. Face indices are stable.
#[derive(Debug)]
pub struct EdgeCollapse {
    pub mesh: PolyMesh,
    /// Input vertex to output vertex. Both endpoints map to the survivor.
    pub vertices: Vec<usize>,
    /// Two (face index, original corner offset) pairs, in face order.
    pub removed_corners: [(usize, usize); 2],
}

impl PolyMesh {
    /// Contract a single `[source, target]` edge without deleting any faces.
    /// Both incident polygons must have at least four corners. Affected
    /// faces lose their analytic surface references. UVs and colors follow
    /// surviving corners without interpolation, including at the midpoint.
    /// Rejects loose vertices, inverted faces and inconclusive overlap checks.
    ///
    /// ```
    /// use sculta_core::{mesh::EdgePlacement, primitives::make_box};
    /// let input = make_box(2., 2., 2., 1);
    /// let out = input.collapse_polygon_edge([0, 1], EdgePlacement::Target).unwrap();
    /// assert_eq!(out.mesh.verts[out.vertices[0]], input.verts[1]);
    /// assert_eq!((out.mesh.verts.len(), out.mesh.faces.len()), (7, 6));
    /// ```
    pub fn collapse_polygon_edge(
        &self,
        [source, target]: [usize; 2],
        placement: EdgePlacement,
    ) -> Result<EdgeCollapse, String> {
        let n = self.verts.len();
        if source == target
            || source >= n
            || target >= n
            || self.verts.iter().any(|v| !v.is_finite())
            || !self.faces_have_distinct_verts(0)
        {
            return Err("collapse: invalid edge or mesh".into());
        }
        let mut used = vec![false; n];
        let mut removed = Vec::new();
        for (fi, f) in self.faces.iter().enumerate() {
            let size = f.verts.len();
            if (!f.uvs.is_empty() && f.uvs.len() != size)
                || (!f.colors.is_empty() && f.colors.len() != size)
                || f.uvs
                    .iter()
                    .flatten()
                    .chain(f.colors.iter().flatten())
                    .any(|x| !x.is_finite())
            {
                return Err("collapse: invalid corner data".into());
            }
            for &v in &f.verts {
                *used.get_mut(v).ok_or("collapse: invalid vertex index")? = true;
            }
            if let Some(i) = f.verts.iter().position(|&v| v == source) {
                if f.verts.contains(&target) {
                    if size < 4
                        || (f.verts[(i + 1) % size] != target
                            && f.verts[(i + size - 1) % size] != target)
                    {
                        return Err("collapse: would remove or pinch a polygon".into());
                    }
                    removed.push((fi, i));
                }
            }
        }
        let removed_corners: [(usize, usize); 2] = removed
            .try_into()
            .map_err(|_| "collapse: expected a two-sided edge")?;
        if used.contains(&false) {
            return Err("collapse: loose vertex".into());
        }
        let before = MeshInvariants::compute(self);
        if !before.is_valid_solid() || before.degenerate_faces != 0 {
            return Err("collapse: expected a closed solid".into());
        }
        let mut out = self.clone();
        if placement == EdgePlacement::Midpoint {
            out.verts[target] = self.verts[source] * 0.5 + self.verts[target] * 0.5;
        }
        for (fi, i) in removed_corners {
            let f = &mut out.faces[fi];
            f.verts.remove(i);
            if !f.uvs.is_empty() {
                f.uvs.remove(i);
            }
            if !f.colors.is_empty() {
                f.colors.remove(i);
            }
        }
        for fi in 0..out.faces.len() {
            let f = &mut out.faces[fi];
            if let Some(v) = f.verts.iter_mut().find(|v| **v == source) {
                *v = target;
            }
            if !f.verts.contains(&target) {
                continue;
            }
            if placement == EdgePlacement::Midpoint || self.faces[fi].verts.contains(&source) {
                f.surface = None;
            }
            let old = self.face_normal(fi);
            let triangles = out.triangulate_face_corners(fi);
            if triangles.len() + 2 != out.faces[fi].verts.len()
                || triangles.iter().any(|tri| {
                    let [a, b, c] = tri.map(|k| out.verts[out.faces[fi].verts[k]]);
                    let area = (b - a).cross(c - a).dot(old);
                    !area.is_finite() || area <= 0.
                })
            {
                return Err("collapse: folded or degenerate polygon".into());
            }
        }
        let mut vertices = out
            .compact_vertex_map()
            .ok_or("collapse: missing vertex removal")?;
        vertices[source] = vertices[target];
        let after = MeshInvariants::compute(&out);
        if !after.is_valid_solid()
            || after.degenerate_faces != 0
            || after.euler != before.euler
            || after.components != before.components
            || check_self_intersections(&out, SELF_INTERSECTION_BUDGET) != OverlapCheck::Clear
        {
            return Err("collapse: invalid topology or overlap".into());
        }
        Ok(EdgeCollapse {
            mesh: out,
            vertices,
            removed_corners,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::make_box;

    #[test]
    fn directed_collapse_preserves_surviving_corners() {
        let mut mesh = make_box(2., 2., 2., 1);
        for f in &mut mesh.faces {
            f.uvs = (0..4).map(|i| [i as f32, 0.]).collect();
            f.colors = (0..4).map(|i| [0., i as f32, 0., 1.]).collect();
        }
        let result = mesh
            .collapse_polygon_edge([0, 1], EdgePlacement::Target)
            .unwrap();
        assert_eq!(result.vertices[0], result.vertices[1]);
        assert_eq!(result.mesh.verts[result.vertices[1]], mesh.verts[1]);
        assert_eq!(result.mesh.verts.len(), 7);
        assert_eq!(result.mesh.faces.len(), 6);
        for (fi, i) in result.removed_corners {
            let mut f = mesh.faces[fi].clone();
            assert_eq!(f.verts[i], 0);
            f.colors.remove(i);
            f.uvs.remove(i);
            assert_eq!(result.mesh.faces[fi].colors, f.colors);
            assert_eq!(result.mesh.faces[fi].uvs, f.uvs);
            assert!(result.mesh.faces[fi].surface.is_none());
        }
        let mid = mesh
            .collapse_polygon_edge([1, 0], EdgePlacement::Midpoint)
            .unwrap();
        assert_eq!(mid.mesh.verts[mid.vertices[0]].to_array(), [0., -1., -1.]);
        assert!(mesh
            .collapse_polygon_edge([0, 2], EdgePlacement::Target)
            .is_err());
        let a = result.vertices[1];
        let b = result.vertices[2];
        assert!(result
            .mesh
            .collapse_polygon_edge([a, b], EdgePlacement::Target)
            .is_err());
        assert_eq!(mesh.verts.len(), 8);
    }
}
