// SPDX-License-Identifier: GPL-3.0-or-later
//! Reflect coordinates and recover polygon corner domains from indexed draws.
use crate::{instancing::Trs, math::Vec3};

pub trait ExchangePose {
    fn apply_point_direct(&self, point: Vec3) -> Vec3;
    fn mirrors(&self) -> bool;
}

impl ExchangePose for Trs {
    /// Apply the quaternion directly, preserving the operation order of
    /// importers that store points evaluated without a rotation matrix.
    fn apply_point_direct(&self, point: Vec3) -> Vec3 {
        let mut components = point.to_array();
        for (coordinate, gain) in components.iter_mut().zip(self.scale) {
            *coordinate *= gain;
        }
        let v = Vec3::from_array(components);
        let imaginary = Vec3::from_array(std::array::from_fn(|i| self.rotation[i]));
        let correction = imaginary.cross(v) * 2.;
        let rotated = v + correction * self.rotation[3] + imaginary.cross(correction);
        rotated + Vec3::from_array(self.translation)
    }

    fn mirrors(&self) -> bool {
        self.scale.into_iter().fold(false, |odd, k| odd != (k < 0.))
    }
}

/// Coordinate and corner conventions for left-handed Y-up interchange.
/// Both frame conversions are reflections and are their own inverse.
pub mod left_handed_y_up {
    use super::{ExchangePose, Trs, Vec3};

    pub fn native(point: Vec3) -> Vec3 {
        Vec3::new(point.x, point.z, point.y)
    }

    pub fn gltf<T: std::ops::Neg<Output = T>>([x, y, z]: [T; 3]) -> [T; 3] {
        [x, y, -z]
    }

    pub fn reverse_for_native(poses: &[Trs]) -> bool {
        poses
            .iter()
            .filter(|pose| pose.mirrors())
            .count()
            .is_multiple_of(2)
    }

    /// Check stored split normals at their original precision.
    pub fn unit_normal([x, y, z]: [f32; 3], tolerance: f32) -> bool {
        (x * x + y * y + z * z - 1.).abs() <= tolerance
    }

    pub fn valid_polygons(points: usize, faces: &[Vec<usize>]) -> bool {
        !faces.is_empty()
            && faces.iter().all(|face| {
                face.len() >= 3 && face.iter().all(|&id| id < points) && {
                    let mut seen = std::collections::HashSet::new();
                    face.iter().all(|i| seen.insert(i))
                }
            })
    }

    pub fn valid_draw_corners(faces: &[Vec<usize>], rows: &[Vec<usize>]) -> bool {
        rows.len() == faces.len()
            && rows.iter().zip(faces).all(|(order, f)| {
                f.len() >= 3
                    && order.len() == 3 * (f.len() - 2)
                    && order.iter().all(|&corner| corner < f.len())
            })
    }
}

/// Proof that the physical triangles reproduce the directed boundaries of
/// an authoring mesh. The source indices refer to decoded triangle corners.
pub struct PolygonRestore {
    first: Vec<usize>,
    order: Vec<usize>,
    sizes: Vec<usize>,
}

impl PolygonRestore {
    pub fn from_reflected_triangles(
        counts: &[usize],
        corners: &[usize],
        faces: &[Vec<usize>],
    ) -> Result<Self, String> {
        // A triangulated disk has n-2 triangles. Assign a contiguous
        // source interval to each disk before looking at any draw index.
        if corners.len() != faces.len() * 3 || counts.len() > faces.len() {
            return Err("inconsistent triangle count".into());
        }
        let mut owner = Vec::new();
        let mut successor = Vec::new();
        for &width in counts {
            let begin = owner.len();
            if !(3..=corners.len() - begin).contains(&width) {
                return Err("invalid boundary length".into());
            }
            owner.resize(begin + width, begin);
            successor.extend(begin + 1..begin + width);
            successor.push(begin);
        }
        if owner.len() != faces.len() + 2 * counts.len() {
            return Err("boundary and triangle counts disagree".into());
        }

        // Every directed half-edge must occur once. Boundary half-edges
        // follow the declared cycle, all others must have an opposite.
        let mut first = vec![usize::MAX; owner.len()];
        let mut order = Vec::with_capacity(corners.len());
        let mut directed = std::collections::HashSet::with_capacity(corners.len());
        let mut used = vec![0usize; owner.len()];
        for (f, raw) in faces.iter().zip(corners.as_chunks::<3>().0) {
            if f.len() != 3 || raw.iter().any(|&v| v >= owner.len()) {
                return Err("invalid triangle or source index".into());
            }
            let cycle = Winding::reversed(*raw);
            used[owner[cycle[0]]] += 1;
            for k in 0..3 {
                let from = cycle[k];
                let to = cycle[(k + 1) % 3];
                if owner[from] != owner[to] || from == to || !directed.insert((from, to)) {
                    return Err("duplicate or misplaced half-edge".into());
                }
                let index = first[from];
                if index == usize::MAX {
                    first[from] = order.len();
                } else if faces[index / 3][index % 3] != f[k] {
                    return Err("inconsistent vertex at a shared corner".into());
                }
                order.push(from);
            }
        }
        let mut start = 0;
        for &width in counts {
            if used[start] != width - 2 {
                return Err("incorrect triangle count for a boundary".into());
            }
            start += width;
        }
        if successor
            .iter()
            .enumerate()
            .any(|(i, &next)| !directed.contains(&(i, next)))
            || directed.iter().any(|&(i, j)| {
                let internal = successor[i] != j;
                directed.contains(&(j, i)) != internal
            })
        {
            return Err("triangle perimeter differs from the directed boundary".into());
        }
        Ok(Self {
            first,
            order,
            sizes: counts.to_vec(),
        })
    }

    pub fn corner_count(&self) -> usize {
        self.first.len()
    }

    /// Reject mismatched channels before collapsing shared occurrences.
    pub fn restore(
        &self,
        points: usize,
        faces: &[Vec<usize>],
        slots: &[usize],
        max_width: usize,
        same_channels: impl Fn(usize, usize) -> bool,
    ) -> Result<RestoredPolygons, String> {
        if self.sizes.iter().any(|&n| n > max_width) {
            return Err("polygon exceeds corner limit".into());
        }
        if faces.len() * 3 != self.order.len()
            || faces.iter().any(|f| f.len() != 3)
            || (!slots.is_empty() && slots.len() != faces.len())
        {
            return Err("incomplete source corners.".into());
        }
        let point = |i: usize| faces[i / 3][i % 3];
        let mut source = Vec::new();
        let mut remap = std::collections::HashMap::new();
        let mut loops = Vec::new();
        let mut materials = Vec::new();
        let mut start = 0;
        for &size in &self.sizes {
            let indices = &self.first[start..start + size];
            let mut ring = Vec::with_capacity(size);
            for &i in indices {
                let id = point(i);
                if id >= points {
                    return Err("invalid control point.".into());
                }
                ring.push(*remap.entry(id).or_insert_with(|| {
                    source.push(id);
                    source.len() - 1
                }));
            }
            if ring.iter().collect::<std::collections::HashSet<_>>().len() != size {
                return Err("a boundary contains a repeated control point.".into());
            }
            if !slots.is_empty() {
                let slot = slots[indices[0] / 3];
                if indices.iter().any(|&i| slots[i / 3] != slot) {
                    return Err("a polygon spans multiple materials.".into());
                }
                materials.push(slot);
            }
            loops.push(ring);
            start += size;
        }
        for (i, &corner) in self.order.iter().enumerate() {
            let j = self.first[corner];
            if point(i) != point(j) || (i != j && !same_channels(i, j)) {
                return Err("triangles disagree at a shared polygon corner.".into());
            }
            if !slots.is_empty() && slots[i / 3] != slots[j / 3] {
                return Err("a polygon spans multiple materials.".into());
            }
        }
        if source.len() != points {
            return Err("unused points cannot be discarded.".into());
        }
        Ok(RestoredPolygons {
            points: source,
            faces: loops,
            slots: materials,
            corners: self.first.clone(),
        })
    }
}

pub struct RestoredPolygons {
    pub points: Vec<usize>,
    pub faces: Vec<Vec<usize>>,
    pub slots: Vec<usize>,
    pub corners: Vec<usize>,
}

/// Winding operations for reflected exchange frames.
pub struct Winding;

impl Winding {
    /// Map one valid local corner without allocating a ring.
    pub fn source_corner(size: usize, corner: usize) -> usize {
        if corner == 0 {
            0
        } else {
            size - corner
        }
    }

    pub fn reversed<T: AsMut<[U]>, U>(mut row: T) -> T {
        super::RingReversal::reverse_corners(row.as_mut());
        row
    }
}
