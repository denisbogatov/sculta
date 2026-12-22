//! Linear refinement without smoothing. Simple subdivision semantics reference:
//! Blender Authors, node_geo_mesh_subdivide.cc, simple_subdivide_mesh
//! (fbe6228777e7, GPL-2.0-or-later).

use crate::mesh::{edge_key, PolyMesh};
use crate::quad_ring::interpolate;
use crate::MeshInvariants;
use std::collections::HashSet;

/// Four child charts in parent corner order. Interpolate each face separately
/// so a boundary between two UV islands never samples across the seam.
pub fn quad_charts<const N: usize>(values: [[f32; N]; 4]) -> [[[f32; N]; 4]; 4] {
    let center =
        std::array::from_fn(|k| (values.iter().map(|p| f64::from(p[k])).sum::<f64>() / 4.0) as f32);
    let mid: [[f32; N]; 4] = std::array::from_fn(|i| interpolate(&values, i, (i + 1) % 4, 0.5));
    std::array::from_fn(|i| [values[i], mid[i], center, mid[(i + 3) % 4]])
}

impl PolyMesh {
    /// Split each convex planar quad into four, including on oriented open sheets.
    /// Input vertices keep their indices. Shared edge midpoints follow first use,
    /// then face centers follow input face order. Child 4*f+i starts at corner i
    /// of face f and retains its lineage, tags, material and surface.
    /// Does not check input self-intersections.
    pub fn subdivide_quads(&self, op_id: u32) -> Result<Self, String> {
        let mut seen = HashSet::new();
        let mut edges = Vec::new();
        for f in &self.faces {
            if f.verts.len() != 4 {
                return Err("Expected quad faces".into());
            }
            for i in 0..4 {
                let (a, b) = edge_key(f.verts[i], f.verts[(i + 1) % 4]);
                if seen.insert((a, b)) {
                    edges.push([a, b]);
                }
            }
        }
        let mut out = self.bisect_edges(&edges)?;
        let rings = std::mem::take(&mut out.faces);
        for (fi, ring) in rings.iter().enumerate() {
            if !crate::quad_ring::planar_convex_quad(self, fi) {
                return Err("Expected planar convex quads".into());
            }
            let face = &self.faces[fi];
            let pivot = self.face_centroid(fi);
            let area = self.face_area(fi);
            let normal = self.face_normal(fi);
            if !pivot.is_finite() || !area.is_finite() || area <= 0.0 {
                return Err("Invalid face center or area".into());
            }
            if let Some(reference) = face.surface {
                let distance = self.surfaces[reference.id as usize].signed_distance(pivot);
                if !distance.is_finite() || distance.abs() > area.sqrt() * 1e-9 {
                    return Err("Face center off analytic surface".into());
                }
            }
            let center = out.add_vert(pivot);
            let uv =
                (!face.uvs.is_empty()).then(|| quad_charts(std::array::from_fn(|i| face.uvs[i])));
            let colors = (!face.colors.is_empty())
                .then(|| quad_charts(std::array::from_fn(|i| face.colors[i])));
            let mut total = 0.0;
            for i in 0..4 {
                let mut child = face.clone();
                let j = 2 * i;
                let v = &ring.verts;
                child
                    .verts
                    .copy_from_slice(&[v[j], v[j + 1], center, v[(j + 7) % 8]]);
                child.op_id = op_id;
                if let Some(layer) = &uv {
                    child.uvs.copy_from_slice(&layer[i]);
                }
                if let Some(layer) = &colors {
                    child.colors.copy_from_slice(&layer[i]);
                }
                let index = out.faces.len();
                out.faces.push(child);
                if out.face_normal(index).dot(normal) < 1.0 - 1e-9 {
                    return Err("Child changed orientation".into());
                }
                total += out.face_area(index);
            }
            if !total.is_finite() || (area - total).abs() > 1e-9 * area {
                return Err("Inconsistent child areas".into());
            }
        }
        let check = MeshInvariants::compute(&out);
        if !check.consistent_winding
            || check.non_manifold_verts != 0
            || check.non_manifold_edges != 0
            || check.degenerate_faces != 0
        {
            return Err("Invalid refined surface".into());
        }
        Ok(out)
    }
}
