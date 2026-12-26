//! Non-destructive influence weights for proportional mesh editing.

use crate::mesh::PolyMesh;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// How influence spreads from selected vertices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Distance {
    /// Straight-line distance, including between disconnected components.
    Volume,
    /// Shortest path along polygon edges, without triangulation diagonals.
    Edges,
}

/// Shape of the transition from a seed to the radius limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Falloff {
    /// Cubic smoothstep with zero slope at both ends.
    Smoothstep,
    /// Half a cosine period with zero slope at both ends.
    Cosine,
}

impl PolyMesh {
    /// Return one smoothstep weight per vertex in original index order.
    /// Seeds have weight one. Vertices at or beyond the radius (in mesh units)
    /// and unreachable vertices have weight zero. Influence uses the nearest
    /// seed, never a sum. Volume mode scans all seeds for each vertex.
    ///
    /// ```
    /// use sculta_core::{math::Vec3, mesh::{Face, PolyMesh}, influence::Distance};
    /// let mut m = PolyMesh::new();
    /// m.verts = vec![Vec3::new(0.,0.,0.), Vec3::new(1.,0.,0.),
    ///                Vec3::new(1.,1.,0.), Vec3::new(0.,1.,0.), Vec3::new(0.,0.,1.)];
    /// m.faces.push(Face::new(vec![0,1,2,3], 0, 0));
    /// assert_eq!(m.soft_weights(&[0], 2., Distance::Edges).unwrap(), [1.,0.5,0.,0.5,0.]);
    /// let volume = m.soft_weights(&[0], 2., Distance::Volume).unwrap();
    /// assert!(volume[2] > 0.);
    /// assert_eq!(volume[4], 0.5);
    /// assert_eq!(m.soft_weights(&[0,2], 2., Distance::Edges).unwrap()[2], 1.);
    /// assert!(m.soft_weights(&[5], 2., Distance::Edges).is_err());
    /// ```
    pub fn soft_weights(
        &self,
        seeds: &[usize],
        radius: f64,
        metric: Distance,
    ) -> Result<Vec<f64>, String> {
        self.soft_weights_with_falloff(seeds, radius, metric, Falloff::Smoothstep)
    }

    /// As [`Self::soft_weights`], with an explicit interpolation curve.
    pub fn soft_weights_with_falloff(
        &self,
        seeds: &[usize],
        radius: f64,
        metric: Distance,
        falloff: Falloff,
    ) -> Result<Vec<f64>, String> {
        if seeds.is_empty() || !radius.is_finite() || radius <= 0. {
            return Err("expected seeds and a positive finite radius".into());
        }
        let n = self.verts.len();
        if self.verts.iter().any(|v| !v.is_finite()) {
            return Err("expected finite vertex positions".into());
        }
        let mut distances = vec![radius; n];
        for &i in seeds {
            if i >= n || distances[i] == 0. {
                return Err("expected distinct seed indices in range".into());
            }
            distances[i] = 0.;
        }
        let length = |i: usize, j: usize| {
            let d = self.verts[i] - self.verts[j];
            d.x.hypot(d.y).hypot(d.z)
        };
        match metric {
            Distance::Volume => {
                for (i, d) in distances.iter_mut().enumerate() {
                    for &j in seeds {
                        if *d == 0. {
                            break;
                        }
                        *d = d.min(length(i, j));
                    }
                }
            }
            Distance::Edges => {
                if self.faces.iter().any(|f| f.verts.iter().any(|&v| v >= n)) {
                    return Err("face vertex index out of range".into());
                }
                let mut neighbors = vec![Vec::new(); n];
                for (a, b) in self.build_adjacency().edge_faces.into_keys() {
                    let cost = length(a, b);
                    if cost < radius {
                        neighbors[a].push((b, cost));
                        neighbors[b].push((a, cost));
                    }
                }
                // Same nonnegative distance ordering as the UV seam search in uv.rs.
                let mut queue: BinaryHeap<_> = seeds.iter().map(|&i| Reverse((0u64, i))).collect();
                while let Some(Reverse((bits, i))) = queue.pop() {
                    let d = f64::from_bits(bits);
                    if d > distances[i] {
                        continue;
                    }
                    for &(j, cost) in &neighbors[i] {
                        let next = d + cost;
                        if next < distances[j] {
                            distances[j] = next;
                            queue.push(Reverse((next.to_bits(), j)));
                        }
                    }
                }
            }
        }
        for d in &mut distances {
            let t = 1. - *d / radius;
            *d = match falloff {
                Falloff::Smoothstep => t * t * (3. - 2. * t),
                Falloff::Cosine => 0.5 * (1. - (std::f64::consts::PI * t).cos()),
            };
        }
        Ok(distances)
    }
}
