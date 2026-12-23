//! In-place chart sampling API backed by the shared profile implementation.
use crate::ops::{ProfileUvCorner, VertexCapCharts};

/// One corner contribution to a welded output vertex for [`VertexCapCharts::merge_corner_uvs`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BevelUvCorner {
    /// Output vertex index shared across merged corners.
    pub out_vert: usize,
    /// Original mesh vertex index from which this corner originated.
    pub src_vert: usize,
    /// Original mesh face index from which `uv` was sampled.
    pub src_face: usize,
    /// Pre-merge UV value (updated in place by [`VertexCapCharts::merge_corner_uvs`]).
    pub uv: [f32; 2],
}

/// Seam flags and connected-component independent-sampling mask returned by
/// [`VertexCapCharts::strip_layer_mask`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StripLayerMask {
    /// True for each selected edge that directly crosses a UV seam.
    pub seams: Vec<bool>,
    /// True for each selected edge whose connected selection component touches at least one seam.
    pub independent_samples: Vec<bool>,
}

impl VertexCapCharts<'_> {
    /// Merge a shared corner in place only after all inputs have been checked.
    pub fn merge_corner_uvs(&self, corners: &mut [BevelUvCorner]) -> Result<(), String> {
        let samples: Vec<_> = corners
            .iter()
            .map(|c| ProfileUvCorner {
                vertex: c.out_vert,
                source_vertex: c.src_vert,
                source_face: c.src_face,
                uv: c.uv,
            })
            .collect();
        let merged = self.merged_corner_uvs(&samples)?;
        for (corner, uv) in corners.iter_mut().zip(merged) {
            corner.uv = uv;
        }
        Ok(())
    }
}
