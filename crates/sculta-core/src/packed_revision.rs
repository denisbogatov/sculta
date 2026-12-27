// SPDX-License-Identifier: GPL-3.0-or-later
//! Independent readback queries on two validated packed polygon streams.
//! Coordinates can coincide; a point correspondence must still be injective.

use crate::{packed_topology::Polygons, packed_transform as geom};
use std::collections::{HashMap, HashSet};

pub struct Surface<'a> {
    pub mesh: Polygons<'a>,
    pub xyz: &'a [[f32; 3]],
}

#[derive(Debug)]
pub enum CopyError {
    Domain,
    Source,
    Reflection,
    Unused,
    Offset,
    Order,
}

#[derive(Default)]
struct Correspondence {
    forward: HashMap<u32, u32>,
    used: HashSet<u32>,
}

impl Correspondence {
    fn bind(&mut self, a: u32, b: u32) -> bool {
        if let Some(&known) = self.forward.get(&a) {
            return known == b;
        }
        self.forward.insert(a, b);
        self.used.insert(b)
    }
}

impl Surface<'_> {
    fn row(&self, i: usize) -> &[u32] {
        &self.mesh.corners[self.mesh.spans[i].clone()]
    }

    /// Both directions of each requested segment must occur once.
    pub fn two_sided(&self, keys: &[u32]) -> bool {
        if keys.len() < 2 {
            return false;
        }
        let mut wanted = HashMap::new();
        for i in 0..keys.len() {
            let (u, v) = (keys[i], keys[(i + 1) % keys.len()]);
            wanted.insert((u, v), false);
            wanted.insert((v, u), false);
        }
        for f in 0..self.mesh.spans.len() {
            let cycle = self.row(f);
            for i in 0..cycle.len() {
                if let Some(hit) = wanted.get_mut(&(cycle[i], cycle[(i + 1) % cycle.len()])) {
                    if std::mem::replace(hit, true) {
                        return false;
                    }
                }
            }
        }
        wanted.values().all(|hit| *hit)
    }

    /// The reflected block may be renumbered, with the original first
    /// corner retained on each reversed polygon.
    pub fn check_reflection(&self, out: &Self, axis: usize, eps: f32) -> Result<(), CopyError> {
        use CopyError::*;
        let n = self.xyz.len();
        let m = self.mesh.spans.len();
        if axis >= 3
            || out.xyz.len() != 2 * n
            || out.mesh.spans.len() != 2 * m
            || self.xyz.iter().any(|p| p[axis] <= 0.)
        {
            return Err(Domain);
        }
        let mut pairs = Correspondence::default();
        for face in 0..m {
            let original = self.row(face);
            let reflected = out.row(face + m);
            if original != out.row(face) || reflected.len() != original.len() {
                return Err(Source);
            }
            for (i, &id) in original.iter().enumerate() {
                let j = reflected[(original.len() - i) % original.len()];
                if (j as usize) < n || !pairs.bind(id, j) {
                    return Err(Reflection);
                }
            }
        }
        if pairs.used.len() != n {
            return Err(Unused);
        }
        for (u, v) in pairs.forward {
            let p = self.xyz[u as usize];
            if !geom::within(p, out.xyz[u as usize], eps)
                || !geom::within(
                    geom::reflected(p, axis).ok_or(Domain)?,
                    out.xyz[v as usize],
                    eps,
                )
            {
                return Err(Reflection);
            }
        }
        Ok(())
    }

    /// Check ordered, disjoint index blocks against a source prefix.
    /// Use the original double precision step, independent of preview rounding.
    pub fn check_array(
        &self,
        out: &Self,
        blocks: usize,
        count: usize,
        step: f64,
        eps: f32,
    ) -> Result<(), CopyError> {
        use CopyError::*;
        let n = self.xyz.len().checked_div(blocks).ok_or(Domain)?;
        let m = self.mesh.spans.len() / blocks;
        if n == 0
            || m == 0
            || n * blocks != self.xyz.len()
            || m * blocks != self.mesh.spans.len()
            || n.checked_mul(count) != Some(out.xyz.len())
            || m.checked_mul(count) != Some(out.mesh.spans.len())
        {
            return Err(Domain);
        }
        for (copy, rows) in out.xyz.chunks_exact(n).enumerate() {
            let dx = copy as f64 * step;
            for (&[x, y, z], &point) in self.xyz.iter().zip(rows) {
                if !geom::within([(f64::from(x) + dx) as f32, y, z], point, eps) {
                    return Err(Offset);
                }
            }
            for i in 0..m {
                let src = self.row(i);
                let dst = out.row(copy * m + i);
                if src.len() != dst.len()
                    || src
                        .iter()
                        .zip(dst)
                        .any(|(&u, &v)| u as usize + copy * n != v as usize)
                {
                    return Err(Order);
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
pub enum PatchError {
    Layout,
    Split,
    Boundary,
    Wall,
    Outside,
}

impl Surface<'_> {
    fn same_face(&self, out: &Self, a: usize, b: usize, eps: f32) -> bool {
        let left = self.row(a);
        let right = out.row(b);
        left.len() == right.len()
            && left
                .iter()
                .zip(right)
                .all(|(&u, &v)| geom::within(self.xyz[u as usize], out.xyz[v as usize], eps))
    }

    /// Ignore the changed face and any newly inserted rows immediately after it.
    pub fn unchanged_except(&self, out: &Self, face: usize, inserted: usize, eps: f32) -> bool {
        let n = self.mesh.spans.len();
        face < n
            && n.checked_add(inserted)
                .is_some_and(|end| end <= out.mesh.spans.len())
            && (0..n).all(|i| {
                i == face || self.same_face(out, i, if i > face { i + inserted } else { i }, eps)
            })
    }

    fn wall_matches(&self, out: &Self, row: usize, outer: [u32; 2], inner: [u32; 2]) -> bool {
        let &[a, b, c, d] = out.row(row) else {
            return false;
        };
        [d, c] == inner
            && [a, b].map(|i| out.xyz[i as usize]) == outer.map(|i| self.xyz[i as usize])
    }

    /// A patch of quads stored with exterior walls first, caps in the supplied
    /// order, and all untouched faces in their original relative order.
    pub fn patch(&self, out: &Self, faces: &[usize], walls: usize) -> Result<(), PatchError> {
        use PatchError::*;
        let n = self.mesh.spans.len();
        let mask: HashSet<_> = faces.iter().copied().collect();
        if mask.len() != faces.len()
            || faces.iter().any(|&id| id >= n)
            || n.checked_add(walls) != Some(out.mesh.spans.len())
            || self.xyz.len().checked_add(walls) != Some(out.xyz.len())
            || self
                .mesh
                .spans
                .iter()
                .chain(out.mesh.spans)
                .any(|r| r.len() != 4)
        {
            return Err(Layout);
        }
        let mut map = Correspondence::default();
        let mut boundary = HashSet::new();
        for (index, &face) in faces.iter().enumerate() {
            let src = self.row(face);
            let dst = out.row(walls + index);
            for k in 0..4 {
                if !map.bind(src[k], dst[k]) {
                    return Err(Split);
                }
                let side = [src[k], src[(k + 1) % 4]];
                if !boundary.remove(&[side[1], side[0]]) && !boundary.insert(side) {
                    return Err(Boundary);
                }
            }
        }
        if boundary.len() != walls || map.used.len() != walls {
            return Err(Boundary);
        }
        let mut expected: HashMap<_, _> = boundary
            .into_iter()
            .map(|side| (side.map(|i| map.forward[&i]), side))
            .collect();
        for i in 0..walls {
            let row = out.row(i);
            let inner = [row[3], row[2]];
            let outer = expected.remove(&inner).ok_or(Wall)?;
            if !self.wall_matches(out, i, outer, inner) {
                return Err(Wall);
            }
        }
        let mut next = walls + faces.len();
        for id in (0..n).filter(|i| !mask.contains(i)) {
            if !self.same_face(out, id, next, 0.) {
                return Err(Outside);
            }
            next += 1;
        }
        Ok(())
    }

    /// Replace each requested quad independently with four walls and a cap.
    /// Return cap indices in the order of the input, even for reversed picks.
    pub fn individual(&self, out: &Self, faces: &[usize]) -> Result<Vec<usize>, PatchError> {
        use PatchError::*;
        let mut anchors = HashMap::new();
        for (i, &id) in faces.iter().enumerate() {
            if id >= self.mesh.spans.len() || anchors.insert(id, i).is_some() {
                return Err(Layout);
            }
        }
        let extra = 4 * faces.len();
        if out.mesh.spans.len() != self.mesh.spans.len() + extra
            || out.xyz.len() != self.xyz.len() + extra
        {
            return Err(Layout);
        }
        let mut caps = vec![0; faces.len()];
        let mut unique = HashSet::new();
        let mut next = 0;
        for i in 0..self.mesh.spans.len() {
            if let Some(&slot) = anchors.get(&i) {
                caps[slot] = next + 4;
                let top = out.row(next + 4);
                let base = self.row(i);
                if base.len() != 4 || top.len() != 4 || !top.iter().all(|&id| unique.insert(id)) {
                    return Err(Boundary);
                }
                for k in 0..4 {
                    let pair = [k, (k + 1) % 4];
                    if !self.wall_matches(
                        out,
                        next + k,
                        pair.map(|j| base[j]),
                        pair.map(|j| top[j]),
                    ) {
                        return Err(Wall);
                    }
                }
                next += 4;
            } else if !self.same_face(out, i, next, 0.) {
                return Err(Outside);
            }
            next += 1;
        }
        Ok(caps)
    }
}

#[derive(Debug)]
pub enum EdgeError {
    Size,
    Binding,
    Position,
    Target,
    Missing,
    Extra,
    Degree,
}

impl Surface<'_> {
    /// Retain the non-bridged polygons in order and append the connecting strip.
    pub fn bridged(&self, out: &Self, ends: [usize; 2], phase: usize) -> bool {
        let n = self.mesh.spans.len();
        if ends[0] == ends[1] || ends.iter().any(|&id| id >= n) {
            return false;
        }
        let [a, b] = ends.map(|id| self.row(id));
        let k = a.len();
        if k < 3 || b.len() != k || n - 2 + k != out.mesh.spans.len() || phase >= k {
            return false;
        }
        if !(0..n)
            .filter(|id| !ends.contains(id))
            .enumerate()
            .all(|(j, i)| self.same_face(out, i, j, 0.))
        {
            return false;
        }
        let point = |i: usize| [a[i % k], b[(phase + k - i) % k]];
        (0..k).all(|i| {
            let [u, v] = point(i);
            let [w, x] = point(i + 1);
            let wall = out.row(n - 2 + i);
            wall.len() == 4
                && [u, w, x, v]
                    .iter()
                    .zip(wall)
                    .all(|(&p, &q)| self.xyz[p as usize] == out.xyz[q as usize])
        })
    }

    pub fn reversed(&self, out: &Self, id: usize) -> bool {
        if out.mesh.spans.len() != self.mesh.spans.len() || !self.unchanged_except(out, id, 0, 0.) {
            return false;
        }
        let src = self.row(id);
        let dst = out.row(id);
        src.len() == dst.len()
            && src.iter().enumerate().all(|(i, &u)| {
                let j = (src.len() - i) % src.len();
                self.xyz[u as usize] == out.xyz[dst[j] as usize]
            })
    }

    /// Check the moved face against its displacement interval. Shared
    /// coordinates on all other faces must remain exactly stationary.
    pub fn seam(
        &self,
        out: &Self,
        face: usize,
        limit: f32,
        exact: bool,
        eps: f32,
    ) -> Result<(), EdgeError> {
        self.seam_at_origins(out, face, limit, exact, eps, [[0.; 3]; 2])
    }

    /// A change of local origin can change the last bit when a stored
    /// offset is added back. Require an exact replay of that round trip
    /// on each affected axis, bounded by the displacement tolerance.
    pub fn seam_at_origins(
        &self,
        out: &Self,
        face: usize,
        limit: f32,
        exact: bool,
        eps: f32,
        [old, new]: [[f32; 3]; 2],
    ) -> Result<(), EdgeError> {
        if self.mesh.spans.len() != out.mesh.spans.len() {
            return Err(EdgeError::Size);
        }
        for i in 0..self.mesh.spans.len() {
            let src = self.row(i);
            let dst = out.row(i);
            if src.len() != dst.len() {
                return Err(EdgeError::Size);
            }
            for (&u, &v) in src.iter().zip(dst) {
                let a = self.xyz[u as usize];
                let b = out.xyz[v as usize];
                let d = geom::distance(a, b);
                let ok = if i != face || limit == 0. {
                    a == b
                        || (limit > 0.
                            && d <= eps
                            && (0..3).all(|k| {
                                a[k] == b[k]
                                    || (old[k] != new[k] && (a[k] - new[k]) + new[k] == b[k])
                            }))
                } else {
                    d > 0. && d <= limit + eps && (!exact || (d - limit).abs() <= eps)
                };
                if !ok {
                    return Err(EdgeError::Position);
                }
            }
        }
        Ok(())
    }

    pub fn bisected(
        &self,
        out: &Self,
        pair: [u32; 2],
        middle: u32,
        eps: f32,
    ) -> Result<(), EdgeError> {
        self.divided(out, pair, &[middle], eps)
    }

    /// Check the selected stations in both directed polygon loops. Output point
    /// IDs follow packing order, which need not start at the smaller endpoint.
    pub fn divided(
        &self,
        out: &Self,
        mut pair: [u32; 2],
        stations: &[u32],
        eps: f32,
    ) -> Result<(), EdgeError> {
        use EdgeError::*;
        pair.sort_unstable();
        let count = stations.len();
        if !(1..=2).contains(&count)
            || pair[0] == pair[1]
            || pair[1] as usize >= self.xyz.len()
            || out.xyz.len() != self.xyz.len() + count
            || self.mesh.spans.len() != out.mesh.spans.len()
            || stations.iter().any(|&v| v as usize >= out.xyz.len())
            || count == 2 && stations[0] == stations[1]
        {
            return Err(Size);
        }
        let ends = pair.map(|i| self.xyz[i as usize]);
        let mut map = Correspondence::default();
        let mut ordered = [None; 2];
        let mut sides = [false; 2];
        for face in 0..self.mesh.spans.len() {
            let mut ids = out.row(face).iter().copied();
            for (&id, edge) in self.row(face).iter().zip(self.mesh.perimeter(face)) {
                let next = ids.next().ok_or(Binding)?;
                if stations.contains(&next) || !map.bind(id, next)
                    || self.xyz[id as usize] != out.xyz[next as usize]
                {
                    return Err(Binding);
                }
                if edge != pair {
                    continue;
                }
                let reverse = id == pair[1];
                if std::mem::replace(&mut sides[reverse as usize], true) {
                    return Err(Degree);
                }
                for step in 0..count {
                    let v = ids.next().filter(|v| stations.contains(v)).ok_or(Missing)?;
                    let k = if reverse { count - step - 1 } else { step };
                    if ordered[k].is_some_and(|prior| prior != v) || ordered[1 - k] == Some(v) {
                        return Err(Binding);
                    }
                    ordered[k] = Some(v);
                    let expected = if count == 1 {
                        geom::bounds_center(ends)
                    } else {
                        geom::edge_sample(ends[0], ends[1], (k + 1) as f32 / 3.)
                    };
                    if !geom::within(out.xyz[v as usize], expected, eps) {
                        return Err(Position);
                    }
                }
            }
            if ids.next().is_some() {
                return Err(Extra);
            }
        }
        if sides != [true; 2] {
            return Err(Degree);
        }
        Ok(())
    }

    /// Validate an oriented contraction by reconstructing the surviving
    /// point correspondence from the ordered output corners.
    pub fn contracted(
        &self,
        out: &Self,
        [drop, keep]: [u32; 2],
        active: u32,
        midpoint: bool,
        eps: f32,
    ) -> Result<(), EdgeError> {
        use EdgeError::*;
        let mut map = Correspondence::default();
        for face in 0..self.mesh.spans.len() {
            let src = self.row(face);
            let dst = out.row(face);
            let shared = src.contains(&keep) && src.contains(&drop);
            if src.len() != dst.len() + usize::from(shared) {
                return Err(Size);
            }
            let mut next = dst.iter().copied();
            for &id in src {
                if shared && id == drop {
                    continue;
                }
                let target = next.next().ok_or(Size)?;
                if !map.bind(if id == drop { keep } else { id }, target) {
                    return Err(Binding);
                }
            }
            if next.next().is_some() {
                return Err(Size);
            }
        }
        if map.used.len() != out.xyz.len() || map.forward.get(&keep) != Some(&active) {
            return Err(Target);
        }
        for (u, v) in map.forward {
            let p = self.xyz[u as usize];
            let q = out.xyz[v as usize];
            let valid = if midpoint && u == keep {
                geom::within(geom::bounds_center([p, self.xyz[drop as usize]]), q, eps)
            } else {
                p == q
            };
            if !valid {
                return Err(Position);
            }
        }
        Ok(())
    }

    pub fn removed_distance(&self, out: &Self, pair: &[u32], active: u32) -> Option<f32> {
        let target = *out.xyz.get(active as usize)?;
        if !pair.iter().any(|&id| self.xyz[id as usize] == target) {
            return None;
        }
        let mut keys: HashSet<_> = out.xyz.iter().map(|p| p.map(f32::to_bits)).collect();
        let mut missing = None;
        for (i, &p) in self.xyz.iter().enumerate() {
            if !keys.remove(&p.map(f32::to_bits)) {
                if missing.is_some() || !pair.contains(&(i as u32)) {
                    return None;
                }
                missing = Some(geom::distance(target, p));
            }
        }
        if keys.is_empty() { missing } else { None }
    }

    pub fn retains(&self, out: &Self, excluded: &[u32]) -> bool {
        let mut points: HashSet<_> = self
            .xyz
            .iter()
            .enumerate()
            .filter(|(i, _)| !excluded.contains(&(*i as u32)))
            .map(|(_, p)| p.map(f32::to_bits))
            .collect();
        points.len() == out.xyz.len() && out.xyz.iter().all(|p| points.remove(&p.map(f32::to_bits)))
    }

    /// Verify a four-corner strip with a triangular terminal. Contract both
    /// ends of the strip and require every original directed loop back.
    pub fn capped_strip(&self, out: &Self, ends: [u32; 2], strip: &[u32]) -> bool {
        let n = self.mesh.spans.len();
        if strip.len() != 4
            || ends[0] == ends[1]
            || out.xyz.len() != self.xyz.len() + 3
            || out.mesh.spans.len() != n + 2
            || out.row(n) != strip
            || out.row(n + 1).len() != 3
            || !self.two_sided(&ends)
            || !out.two_sided(strip)
            || !out.two_sided(out.row(n + 1))
        {
            return false;
        }
        let cap = out.row(n + 1);
        let mut roots = cap.iter().filter(|v| !strip.contains(v));
        let Some(&root) = roots.next() else { return false };
        if roots.next().is_some() || !strip.iter().enumerate().any(|(i, v)| {
            cap.contains(v) && cap.contains(&strip[(i + 1) % 4])
        }) {
            return false;
        }
        // A signed zero is still the same position. Reject ambiguous
        // donors even when the packet stores opposite signs for zero.
        let bits = |v: f32| if v == 0. { 0 } else { v.to_bits() };
        let mut source = HashMap::new();
        for (i, p) in self.xyz.iter().enumerate() {
            if !p.iter().all(|v| v.is_finite()) || source.insert(p.map(bits), i as u32).is_some() {
                return false;
            }
        }
        let Some(&kept) = source.get(&out.xyz[root as usize].map(bits)) else {
            return false;
        };
        if !ends.contains(&kept) || (0..n).filter(|&i| self.row(i).contains(&kept)).count() != 4 {
            return false;
        }
        let lost = if kept == ends[0] { ends[1] } else { ends[0] };
        let mut map = Vec::with_capacity(out.xyz.len());
        let mut seen = HashSet::new();
        for (i, p) in out.xyz.iter().enumerate() {
            let key = p.map(bits);
            if !p.iter().all(|v| v.is_finite()) || !seen.insert(key) {
                return false;
            }
            if strip.contains(&(i as u32)) {
                if source.contains_key(&key) {
                    return false;
                }
                map.push(if cap.contains(&(i as u32)) { kept } else { lost });
            } else if let Some(&v) = source.get(&key) {
                if v == lost {
                    return false;
                }
                map.push(v);
            } else {
                return false;
            }
        }
        let mut restored = Vec::new();
        (0..n).all(|i| {
            restored.clear();
            restored.extend(out.row(i).iter().map(|&v| map[v as usize]));
            restored.dedup();
            if restored.len() > 1 && restored.first() == restored.last() {
                restored.pop();
            }
            restored == self.row(i)
        })
    }

    pub fn has_cycle(&self, ids: &[u32]) -> bool {
        (0..self.mesh.spans.len()).any(|face| self.row(face) == ids)
    }
}

type Point = [f32; 3];

impl Surface<'_> {
    /// Exact retention in a reindexed position buffer.
    pub fn fixed_faces(&self, ids: &[usize], other: &[Point], mapping: &[u32]) -> bool {
        ids.iter().all(|&id| {
            self.row(id)
                .iter()
                .all(|&i| self.xyz[i as usize] == other[mapping[i as usize] as usize])
        })
    }

    pub fn change_set(
        &self,
        other: &[Point],
        mapping: &[u32],
        ids: &[u32],
        abs: f32,
        rel: f32,
    ) -> bool {
        let mut active = vec![false; self.xyz.len()];
        for &id in ids {
            active[id as usize] = true;
        }
        mapping.len() == active.len()
            && mapping.iter().enumerate().all(|(i, &j)| {
                geom::changed_sample(self.xyz[i], other[j as usize], abs, rel) == active[i]
            })
    }

    pub fn segment(&self, ends: [u32; 2]) -> Option<[Point; 2]> {
        let line = ends.map(|id| self.xyz[id as usize]);
        (line[0] != line[1]).then_some(line)
    }

    pub fn polyline(&self, ids: &[u32]) -> Option<Vec<[Point; 2]>> {
        ids.windows(2).map(|p| self.segment([p[0], p[1]])).collect()
    }

    /// The order of samples is meaningful for vertex and corner fields.
    pub fn anchored(
        &self,
        ids: impl IntoIterator<Item = u32>,
        lines: &[[Point; 2]],
        eps: f32,
    ) -> bool {
        let mut rows = lines.iter();
        for id in ids {
            let Some(&[origin, end]) = rows.next() else {
                return false;
            };
            if !end.into_iter().all(f32::is_finite)
                || !geom::within(origin, self.xyz[id as usize], eps)
            {
                return false;
            }
        }
        rows.next().is_none()
    }

    pub fn quad_field(&self, faces: &[u32], lines: &[[Point; 2]], eps: f32) -> bool {
        faces.iter().all(|&id| {
            self.mesh
                .spans
                .get(id as usize)
                .is_some_and(|r| r.len() == 4)
        }) && self.anchored(
            faces
                .iter()
                .flat_map(|&id| self.row(id as usize).iter().copied()),
            lines,
            eps,
        )
    }

    /// An unordered source set paired with an ordered translated path.
    pub fn translated_path(
        &self,
        ids: &[u32],
        lines: &[[Point; 2]],
        eps: f32,
    ) -> Option<Vec<Point>> {
        if ids.len() != lines.len() {
            return None;
        }
        let &[start, end] = lines.first()?;
        let shift = geom::displacement(start, end);
        let mut remaining = ids.to_vec();
        let mut path = Vec::with_capacity(ids.len());
        for &[a, b] in lines {
            if !geom::within(geom::displacement(a, b), shift, eps) {
                return None;
            }
            let key = remaining
                .iter()
                .position(|&id| geom::within(self.xyz[id as usize], a, eps))?;
            remaining.swap_remove(key);
            path.push(b);
        }
        Some(path)
    }
}
