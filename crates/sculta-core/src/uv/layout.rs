//! Analysis and storage of polygon-corner texture atlases.
//!
//! Uses Sculta's indexed connectivity, polygon areas and mesh measurements.
//! Coordinates are stored as f32, while placement and statistics use f64.

use crate::{PolyMesh, curves::poly_area_2d};
use std::ops::Range;

pub type Rect = ([f64; 2], [f64; 2]);

fn enclose(rect: &mut Rect, [x, y]: [f32; 2]) {
    for (axis, value) in [f64::from(x), f64::from(y)].into_iter().enumerate() {
        rect.0[axis] = value.min(rect.0[axis]);
        rect.1[axis] = value.max(rect.1[axis]);
    }
}

const EMPTY: Rect = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);

fn polygon_measure(ring: &[[f32; 2]], temp: &mut Vec<(f64, f64)>) -> f64 {
    let origin = ring[0].map(f64::from);
    temp.clear();
    temp.extend(
        ring.iter()
            .map(|&[x, y]| (f64::from(x) - origin[0], f64::from(y) - origin[1])),
    );
    poly_area_2d(temp)
}

/// Chart indices are local to this measurement. Face and corner indices
/// always follow the input mesh, including on either side of a cut.
pub struct Atlas {
    pub groups: Vec<Vec<usize>>,
    pub labels: Vec<usize>,
    pub boxes: Vec<Rect>,
    pub area: Vec<f64>,
    pub texels_per_unit: Vec<f64>,
    pub extent: Rect,
    pub average: f64,
    rings: Vec<Range<usize>>,
}

impl Atlas {
    pub fn analyze(
        mesh: &PolyMesh,
        data: &[[f32; 2]],
        seams: &[bool],
        resolution: u32,
    ) -> Result<Self, String> {
        let groups = super::indexed_islands(mesh, data, seams)?;
        if groups.is_empty() || resolution == 0 {
            return Err("atlas requires polygons and a positive resolution".into());
        }
        let mut labels = vec![0; mesh.faces.len()];
        for (index, group) in groups.iter().enumerate() {
            for &polygon in group {
                labels[polygon] = index;
            }
        }
        let mut boxes = vec![EMPTY; groups.len()];
        let mut area = vec![0.; groups.len()];
        let mut surface = area.clone();
        let mut rings = Vec::with_capacity(labels.len());
        let mut cursor = 0;
        let mut temp = Vec::new();
        let mut extent = EMPTY;
        for (polygon, &chart) in labels.iter().enumerate() {
            let begin = cursor;
            cursor += mesh.faces[polygon].verts.len();
            rings.push(begin..cursor);
            let ring = &data[begin..cursor];
            for &corner in ring {
                enclose(&mut boxes[chart], corner);
                enclose(&mut extent, corner);
            }
            area[chart] += polygon_measure(ring, &mut temp).abs();
            surface[chart] += mesh.face_area(polygon);
        }
        if surface.iter().any(|a| !a.is_finite()) {
            return Err("invalid surface measure".into());
        }
        let texels_per_unit: Vec<_> = labels
            .iter()
            .map(|&c| {
                if surface[c] > 0. {
                    (area[c] / surface[c]).sqrt() * f64::from(resolution)
                } else {
                    0.
                }
            })
            .collect();
        let average = texels_per_unit.iter().sum::<f64>() / labels.len() as f64;
        if !average.is_finite() {
            return Err("invalid atlas density".into());
        }
        Ok(Self {
            groups,
            labels,
            boxes,
            area,
            texels_per_unit,
            extent,
            average,
            rings,
        })
    }

    pub fn in_unit_square(&self) -> bool {
        self.extent.0.iter().all(|&x| x >= 0.) && self.extent.1.iter().all(|&x| x <= 1.)
    }

    pub fn corner_charts(&self) -> Vec<usize> {
        self.rings
            .iter()
            .enumerate()
            .flat_map(|(i, r)| r.clone().map(move |_| self.labels[i]))
            .collect()
    }

    /// Check the final stored rectangles, including the tile boundary.
    pub fn clear(&self, charts: &[usize], inset: f64, spacing: f64) -> bool {
        if !inset.is_finite() || !spacing.is_finite() || inset < 0. || spacing < 0. {
            return false;
        }
        let mut pending = charts;
        while let Some((&c, rest)) = pending.split_first() {
            let Some(&(min, max)) = self.boxes.get(c) else {
                return false;
            };
            for d in 0..2 {
                if min[d] < inset || max[d] > 1. - inset {
                    return false;
                }
            }
            for &other in rest {
                let Some(&(left, right)) = self.boxes.get(other) else {
                    return false;
                };
                let distance = (min[0] - right[0])
                    .max(left[0] - max[0])
                    .max(min[1] - right[1])
                    .max(left[1] - max[1]);
                if distance < spacing {
                    return false;
                }
            }
            pending = rest;
        }
        true
    }

    /// Apply MaxRects origins and optional quarter turns. Quantizing the two
    /// ends of a very short axis independently can cost a full ULP of width.
    /// If this fails the area contract, try a representable chart origin.
    /// This translates the entire chart without changing its scale.
    pub fn place(
        &self,
        source: &[[f32; 2]],
        poses: &[Option<(f64, f64, bool)>],
        inset: f64,
        factor: f64,
    ) -> Result<Vec<[f64; 2]>, String> {
        if self.rings.last().map(|r| r.end) != Some(source.len())
            || poses.len() != self.groups.len()
            || !factor.is_finite()
            || factor <= 0.
            || !inset.is_finite()
            || inset < 0.
        {
            return Err("invalid chart transform".into());
        }
        let mut result: Vec<_> = source.iter().map(|p| p.map(f64::from)).collect();
        let mut scratch = Vec::new();
        let mut rounded = Vec::new();
        for (c, pose) in poses.iter().enumerate() {
            let Some((x, y, turn)) = *pose else {
                continue;
            };
            let origin = [x + inset, y + inset];
            let (min, max) = self.boxes[c];
            let goal = self.area[c] * factor * factor;
            if !goal.is_finite() || goal <= 0. {
                return Err(format!("invalid area for chart {c}"));
            }
            let mut error = f64::INFINITY;
            for [s, t] in [origin, origin.map(|a| f64::from(a as f32))] {
                let mut stored = 0.;
                for &face in &self.groups[c] {
                    rounded.clear();
                    for k in self.rings[face].clone() {
                        let [u, v] = source[k].map(f64::from);
                        let delta = if turn {
                            [max[1] - v, u - min[0]]
                        } else {
                            [u - min[0], v - min[1]]
                        };
                        result[k] = [s + factor * delta[0], t + factor * delta[1]];
                        rounded.push(result[k].map(|a| a as f32));
                    }
                    stored += polygon_measure(&rounded, &mut scratch).abs();
                }
                error = (stored - goal).abs();
                if error <= goal * 1e-5 {
                    break;
                }
            }
            if !error.is_finite() || error > goal * 1e-5 {
                return Err(format!("chart {c} area error {error} at target {goal}"));
            }
        }
        Ok(result)
    }
}
