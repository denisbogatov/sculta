// SPDX-License-Identifier: GPL-3.0-or-later
//! Neighborhood queries on dense indices. All ranges refer to the same
//! concatenated buffer of ordered polygon corners.
//!
//! Unless a query explicitly checks its inputs, pass validated dense
//! zero-based element IDs. Polygon spans partition the corner stream in
//! face order. Each corner names an existing vertex. Edge IDs follow first
//! use, with one outgoing side per corner. Owner lists are in face order,
//! with one entry per occurrence. Validate external data on ingestion.

use std::{
    collections::{HashSet, VecDeque},
    hash::Hash,
    ops::Range,
};

/// First shortest simple path in lexicographic order, including both ends.
/// Only sort rows actually reached from the source.
pub fn shortest(
    graph: impl AsRef<[Vec<u32>]>,
    start: u32,
    end: u32,
    capacity: usize,
) -> Option<Vec<u32>> {
    let graph = graph.as_ref();
    if start == end || capacity < 2 || end as usize >= graph.len() {
        return None;
    }
    let mut previous = vec![u32::MAX; graph.len()];
    *previous.get_mut(start as usize)? = start;
    let mut work = VecDeque::from([(start, 1)]);
    let mut scratch = Vec::new();
    while let Some((head, length)) = work.pop_front() {
        let row = &graph[head as usize];
        let links = if row.is_sorted() {
            row
        } else {
            scratch.clear();
            scratch.extend_from_slice(row);
            scratch.sort_unstable();
            &scratch
        };
        for &target in links.iter() {
            let slot = previous.get_mut(target as usize)?;
            if *slot != u32::MAX {
                continue;
            }
            *slot = head;
            if target == end {
                let mut out = vec![end; length + 1];
                for index in (0..length).rev() {
                    out[index] = previous[out[index + 1] as usize];
                }
                return Some(out);
            }
            if length + 1 < capacity {
                work.push_back((target, length + 1));
            }
        }
    }
    None
}

/// Return only the side of a shared incidence touching the requested domain.
/// Memory for link keys is proportional to the marked rows, not the mesh.
/// `keys` must accept every index below `count`. Out-of-domain selections
/// return None before the first callback.
pub fn incidence<K: Hash + Eq, I: Iterator<Item = K>>(
    count: usize,
    marked: &[u32],
    outside: bool,
    keys: impl Fn(usize) -> I,
) -> Option<Vec<bool>> {
    if marked.iter().any(|&v| v as usize >= count) {
        return None;
    }
    let lookup: HashSet<_> = marked.iter().map(|&id| id as usize).collect();
    let mut boundary = vec![false; count];
    let mut candidates: HashSet<K> = lookup.iter().flat_map(|&id| keys(id)).collect();
    for (id, hit) in boundary.iter_mut().enumerate() {
        if lookup.contains(&id) {
            continue;
        }
        if outside {
            *hit = keys(id).any(|k| candidates.contains(&k));
        } else {
            for k in keys(id) {
                candidates.remove(&k);
            }
        }
    }
    if !outside {
        for id in lookup {
            boundary[id] = keys(id).any(|k| !candidates.contains(&k));
        }
    }
    Some(boundary)
}

pub struct Polygons<'a> {
    pub points: usize,
    pub spans: &'a [Range<usize>],
    pub corners: &'a [u32],
}

impl Polygons<'_> {
    /// Validate dense corner indices and contiguous polygon ranges.
    pub fn valid(&self) -> bool {
        let mut start = 0;
        for span in self.spans {
            if span.start != start || span.len() < 3 || span.end > self.corners.len() {
                return false;
            }
            start = span.end;
        }
        start == self.corners.len() && self.corners.iter().all(|&id| (id as usize) < self.points)
    }

    /// Find vertices on a marked/unmarked transition along the perimeter.
    /// Returns None for an invalid vertex ID or malformed polygon buffer.
    pub fn frontier(&self, marked: &[u32], outside: bool) -> Option<Vec<bool>> {
        if !self.valid() || marked.iter().any(|&id| id as usize >= self.points) {
            return None;
        }
        let mut active = vec![false; self.points];
        for &id in marked {
            active[id as usize] = true;
        }
        let mut output = vec![false; self.points];
        for span in self.spans {
            let cycle = &self.corners[span.clone()];
            let Some(&last) = cycle.last() else { continue };
            let mut u = last as usize;
            for &key in cycle {
                let v = key as usize;
                if active[u] != active[v] {
                    let side = if active[v] != outside { v } else { u };
                    output[side] = true;
                }
                u = v;
            }
        }
        Some(output)
    }

    /// Expand across polygons touching the inside frontier, or remove
    /// marked elements incident on a polygon with any unmarked element.
    /// Optional edge data maps each side to its undirected edge id.
    /// The side buffer must use the same polygon order.
    /// Returns None on invalid ranges, side counts or IDs.
    pub fn polygon_frontier(
        &self,
        marked: &[u32],
        outside: bool,
        edges: Option<(&[[u32; 2]], &[usize])>,
    ) -> Option<Vec<bool>> {
        if let Some((ends, ids)) = edges {
            if ids.len() != self.corners.len()
                || ids.iter().any(|&i| i >= ends.len())
                || ends.iter().flatten().any(|&v| v as usize >= self.points)
            {
                return None;
            }
        }
        if (edges.is_some() || !outside) && !self.valid() {
            return None;
        }
        let domain = edges.map_or(self.points, |(ends, _)| ends.len());
        if marked.iter().any(|&id| id as usize >= domain) {
            return None;
        }
        let marked_set: HashSet<usize> = marked.iter().map(|&v| v as usize).collect();
        let element = |c: usize| match edges {
            Some((_, ids)) => ids[c],
            None => self.corners[c] as usize,
        };
        let mut output = vec![false; domain];
        let mut boundary = vec![false; self.points];
        if outside {
            if let Some((ends, _)) = edges {
                let mut kinds = vec![0u8; self.points];
                for (id, edge) in ends.iter().enumerate() {
                    let bit = if marked_set.contains(&id) { 1 } else { 2 };
                    for &key in edge {
                        kinds[key as usize] |= bit;
                    }
                }
                boundary = kinds.into_iter().map(|v| v == 3).collect();
            } else {
                boundary = self.frontier(marked, false)?;
            }
        }
        for span in self.spans {
            let vertices = &self.corners[span.clone()];
            if outside {
                if vertices.iter().any(|&v| boundary[v as usize]) {
                    for key in span.clone().map(element) {
                        output[key] = true;
                    }
                }
            } else if span
                .clone()
                .map(element)
                .any(|id| !marked_set.contains(&id))
            {
                for &v in vertices {
                    boundary[v as usize] = true;
                }
            }
        }
        for id in marked_set {
            output[id] = !outside
                && match edges {
                    Some((ends, _)) => ends[id].iter().any(|&v| boundary[v as usize]),
                    None => boundary[id],
                };
        }
        Some(output)
    }
}

use crate::packed_transform as vectors;
use std::collections::HashMap;

// A bounded breadth first walk. The caller supplies links on demand, so a
// high-valence junction never needs a complete pairwise adjacency table.
fn expand(
    domain: usize,
    roots: &[u32],
    budget: usize,
    mut links: impl FnMut(usize, &mut dyn FnMut(u32) -> Option<()>) -> Option<()>,
) -> Option<Vec<u32>> {
    if roots.len() > budget {
        return None;
    }
    let mut known = HashSet::new();
    let mut queue = VecDeque::new();
    for &id in roots {
        if id as usize >= domain {
            return None;
        }
        if known.insert(id) {
            queue.push_back(id);
        }
    }
    let mut discovered = Vec::new();
    while let Some(node) = queue.pop_front() {
        links(node as usize, &mut |key| {
            if key as usize >= domain {
                return None;
            }
            if known.insert(key) {
                if discovered.len() >= budget - roots.len() {
                    return None;
                }
                discovered.push(key);
                queue.push_back(key);
            }
            Some(())
        })?;
    }
    Some(discovered)
}

pub enum Network<'a> {
    Vertices(&'a [Vec<u32>]),
    Segments(&'a [[u32; 2]]),
}

impl<'a> Polygons<'a> {
    pub fn directed(&self, face: usize) -> impl Iterator<Item = [u32; 2]> + 'a {
        let ring = &self.corners[self.spans[face].clone()];
        (0..ring.len()).map(move |i| [ring[i], ring[(i + 1) % ring.len()]])
    }

    pub fn perimeter(&self, face: usize) -> impl Iterator<Item = [u32; 2]> + 'a {
        self.directed(face).map(|[a, b]| [a.min(b), a.max(b)])
    }

    fn owners(&self) -> HashMap<[u32; 2], Vec<u32>> {
        let mut table = HashMap::<_, Vec<_>>::new();
        for row in 0..self.spans.len() {
            for pair in self.perimeter(row).filter(|[a, b]| a != b) {
                table.entry(pair).or_default().push(row as u32);
            }
        }
        table
    }

    /// New polygons in discovery order. Evaluate geometric normals lazily.
    pub fn flood(
        &self,
        roots: &[u32],
        budget: usize,
        angle: Option<(&[impl vectors::Corner], f32)>,
    ) -> Option<Vec<u32>> {
        let table = self.owners();
        let mut cache = HashMap::new();
        let mut axis = |id: usize| {
            *cache.entry(id).or_insert_with(|| {
                vectors::polygon_frame(&angle?.0[self.spans[id].clone()]).map(|frame| frame.1)
            })
        };
        expand(self.spans.len(), roots, budget, |id, push| {
            let filter = if let Some((_, cos)) = angle {
                let Some(normal) = axis(id) else {
                    return Some(());
                };
                Some((normal, cos - 1e-6))
            } else {
                None
            };
            for pair in self.perimeter(id) {
                if pair[0] == pair[1] {
                    if filter.is_some() {
                        return None;
                    }
                    continue;
                }
                for &candidate in table.get(&pair)? {
                    if filter.is_none_or(|(a, min)| {
                        axis(candidate as usize).is_some_and(|b| vectors::projection(a, b) >= min)
                    }) {
                        push(candidate)?;
                    }
                }
            }
            Some(())
        })
    }

    /// Follow opposite sides across simple quads, stopping at junctions.
    pub fn opposite(
        &self,
        owners: &[Vec<usize>],
        sides: &[usize],
        roots: &[u32],
        budget: usize,
    ) -> Option<Vec<u32>> {
        expand(owners.len(), roots, budget, |id, push| {
            if owners[id].len() <= 2 {
                for &row in &owners[id] {
                    let cycle = sides.get(self.spans.get(row)?.clone())?;
                    if cycle.len() != 4 {
                        continue;
                    }
                    let mut keys = [0; 4];
                    keys.copy_from_slice(cycle);
                    keys.sort_unstable();
                    if keys.windows(2).all(|w| w[0] != w[1]) {
                        let index = cycle.iter().position(|&x| x == id)?;
                        push(cycle[index ^ 2] as u32)?;
                    }
                }
            }
            Some(())
        })
    }

    /// Return sorted additions to a vertex or line graph component.
    pub fn component(
        &self,
        graph: Network<'_>,
        roots: &[u32],
        budget: usize,
        angle: Option<(&[impl vectors::Corner], f32)>,
        sides: &[usize],
    ) -> Option<Vec<u32>> {
        let mut stars = Vec::new();
        let count = match graph {
            Network::Vertices(rows) => rows.len(),
            Network::Segments(pairs) => {
                stars.resize_with(self.points, Vec::new);
                for (id, pair) in pairs.iter().enumerate() {
                    for &key in pair {
                        stars.get_mut(key as usize)?.push(id as u32);
                    }
                }
                pairs.len()
            }
        };
        let mut directions = Vec::new();
        if let Some((data, _)) = angle {
            directions.resize(count, [0.; 3]);
            for span in self.spans {
                let ring = data.get(span.clone())?;
                let Some((_, normal)) = vectors::polygon_frame(ring) else {
                    continue;
                };
                let mut accumulate = |i: u32, v| {
                    let slot = &mut directions[i as usize];
                    *slot = vectors::combined(*slot, v);
                };
                match graph {
                    Network::Vertices(_) => vectors::corner_directions(ring, normal, accumulate),
                    Network::Segments(_) => {
                        for &edge in sides.get(span.clone())? {
                            accumulate(edge as u32, normal);
                        }
                    }
                }
            }
            for v in &mut directions {
                *v = vectors::direction_or_zero(*v, 1e-12);
            }
        }
        let mut additions = expand(count, roots, budget, |id, push| {
            let mut visit = |row: &[u32]| {
                for &next in row {
                    if let Some((_, cos)) = angle {
                        let a = directions[id];
                        let b = *directions.get(next as usize)?;
                        if a == [0.; 3] || b == [0.; 3] || vectors::projection(a, b) < cos - 1e-6 {
                            continue;
                        }
                    }
                    push(next)?;
                }
                Some(())
            };
            match graph {
                Network::Vertices(rows) => visit(&rows[id]),
                Network::Segments(pairs) => {
                    for &v in &pairs[id] {
                        visit(&stars[v as usize])?;
                    }
                    Some(())
                }
            }
        })?;
        additions.sort_unstable();
        Some(additions)
    }
}

/// A borrowed first-use edge table, as returned by polygon_edges.
pub struct Sides<'a> {
    pub spans: &'a [Range<usize>],
    pub indices: &'a [usize],
    pub owners: &'a [Vec<usize>],
}

pub enum Coverage {
    Any,
    All,
    Boundary,
}
pub enum StripError {
    Invalid,
    NotQuad,
    Branch,
    Capacity,
}

impl Sides<'_> {
    /// Follow the two ends of a side across regular four-quad fans, or
    /// along an unbranched boundary. Poles terminate a run. As in opposite,
    /// the result omits the seed, which still counts towards the budget.
    pub fn edge_continuation(
        &self,
        pairs: &[[u32; 2]],
        points: usize,
        seed: u32,
        budget: usize,
    ) -> Option<Vec<u32>> {
        if pairs.len() != self.owners.len() {
            return None;
        }
        let border = self.owners.get(seed as usize)?.len() == 1;
        let degree = if border { 2 } else { 4 };
        // One bounded row per vertex. Saturate at a branch instead of
        // allocating an unbounded list for high-valence vertices.
        let mut rows = vec![([0u32; 4], 0usize); points];
        for (i, (&pair, owners)) in pairs.iter().zip(self.owners).enumerate() {
            for v in pair {
                let (edges, n) = rows.get_mut(v as usize)?;
                if !matches!(owners.len(), 1 | 2) || pair[0] == pair[1] {
                    *n = degree + 1;
                } else if !border || owners.len() == 1 {
                    if *n < degree {
                        edges[*n] = u32::try_from(i).ok()?;
                    }
                    *n = (*n + 1).min(degree + 1);
                }
            }
        }
        expand(pairs.len(), &[seed], budget, |id, push| {
            for v in pairs[id] {
                let (edges, n) = &rows[v as usize];
                if *n != degree {
                    continue;
                }
                if border {
                    push(if edges[0] == id as u32 {
                        edges[1]
                    } else {
                        edges[0]
                    })?;
                    continue;
                }
                let faces = |edge: u32| &self.owners[edge as usize];
                if edges.iter().any(|&edge| {
                    let row = faces(edge);
                    row.len() != 2
                        || row[0] == row[1]
                        || row
                            .iter()
                            .any(|&f| self.spans.get(f).map(Range::len) != Some(4))
                }) {
                    continue;
                }
                let mut across = edges
                    .iter()
                    .filter(|&&edge| faces(edge).iter().all(|f| !self.owners[id].contains(f)));
                if let (Some(&other), None) = (across.next(), across.next()) {
                    push(other)?;
                }
            }
            Some(())
        })
    }

    fn row(&self, face: u32) -> &[usize] {
        &self.indices[self.spans[face as usize].clone()]
    }

    /// None means disjoint. Err means shared but not an unambiguous quad pair.
    pub fn bridge(&self, a: u32, b: u32) -> Result<Option<u32>, ()> {
        let left = self.row(a);
        let right = self.row(b);
        let mut overlap = left.iter().filter(|key| right.contains(key));
        match overlap.next() {
            None => Ok(None),
            Some(&side) if left.len() == 4 && right.len() == 4 && overlap.next().is_none() => {
                Ok(Some(side as u32))
            }
            _ => Err(()),
        }
    }

    pub fn dual_path(&self, start: u32, end: u32, limit: usize) -> Option<Vec<u32>> {
        let mut dual = vec![vec![]; self.spans.len()];
        for incidence in self.owners {
            if let &[a, b] = incidence.as_slice() {
                dual.get_mut(a)?.push(b as u32);
                dual.get_mut(b)?.push(a as u32);
            }
        }
        shortest(&dual, start, end, limit)
    }

    pub fn across(&self, a: u32, b: u32) -> bool {
        self.owners[a as usize].iter().any(|&id| {
            let row = self.row(id as u32);
            row.len() == 4
                && row
                    .iter()
                    .enumerate()
                    .any(|(i, &side)| side == a as usize && row[i ^ 2] == b as usize)
        })
    }

    /// Collect faces pierced twice by a strip, including its boundary quads.
    /// Use a validated side table. Edge and owner IDs are checked before
    /// invoking `add`. Stage additions until the whole strip succeeds.
    pub fn strip(&self, edges: &[u32], mut add: impl FnMut(u32) -> bool) -> Result<(), StripError> {
        let mut visits = HashMap::new();
        let mut branch = false;
        for &idx in edges {
            let owners = self.owners.get(idx as usize).ok_or(StripError::Invalid)?;
            branch |= owners.len() > 2;
            for &id in owners {
                if id >= self.spans.len() || id > u32::MAX as usize {
                    return Err(StripError::Invalid);
                }
                *visits.entry(id).or_insert(0usize) += 1;
            }
        }
        let mut rows: Vec<_> = visits.into_iter().collect();
        rows.sort_unstable();
        for (face, hits) in rows {
            if hits != 2 || self.spans[face].len() != 4 {
                return Err(StripError::NotQuad);
            }
            if !add(face as u32) {
                return Err(StripError::Capacity);
            }
        }
        if branch {
            return Err(StripError::Branch);
        }
        Ok(())
    }

    pub fn covered_edges(&self, selected: &[u32], rule: Coverage) -> Vec<bool> {
        let mut uses = vec![0usize; self.owners.len()];
        for &face in selected {
            for &side in self.row(face) {
                uses[side] += 1;
            }
        }
        uses.into_iter()
            .zip(self.owners)
            .map(|(n, all)| {
                n != 0
                    && match rule {
                        Coverage::Any => true,
                        Coverage::All => n == all.len(),
                        Coverage::Boundary => all.len() == 1 || n < all.len(),
                    }
            })
            .collect()
    }

    pub fn covered_faces<'a>(
        &'a self,
        mask: &'a [bool],
        all: bool,
    ) -> impl Iterator<Item = u32> + 'a {
        (0..self.spans.len() as u32).filter(move |&id| {
            let mut sides = self.row(id).iter();
            if all {
                sides.all(|&e| mask[e])
            } else {
                sides.any(|&e| mask[e])
            }
        })
    }
}

pub fn incident_edges(pairs: &[[u32; 2]], points: &[u32], all: bool) -> Vec<bool> {
    let set: HashSet<_> = points.iter().copied().collect();
    pairs
        .iter()
        .map(|[a, b]| {
            if all {
                set.contains(a) && set.contains(b)
            } else {
                set.contains(a) || set.contains(b)
            }
        })
        .collect()
}

pub fn endpoints(pairs: &[[u32; 2]], mask: &[bool], limit: usize) -> Option<Vec<u32>> {
    let mut order = Vec::new();
    let mut used = HashSet::new();
    for (&pair, &active) in pairs.iter().zip(mask) {
        if active {
            for id in pair {
                if used.insert(id) {
                    if order.len() >= limit {
                        return None;
                    }
                    order.push(id);
                }
            }
        }
    }
    Some(order)
}

pub fn simple_cycle(ids: &[u32], size: Range<usize>) -> bool {
    size.contains(&ids.len()) && ids.iter().copied().collect::<HashSet<_>>().len() == ids.len()
}

pub fn cycle_edges(pairs: &[[u32; 2]], vertices: &[u32]) -> Option<Vec<u32>> {
    let mut prev = *vertices.last()?;
    vertices
        .iter()
        .map(|&v| {
            let key = [prev.min(v), prev.max(v)];
            prev = v;
            pairs
                .iter()
                .position(|&pair| pair == key)
                .map(|id| id as u32)
        })
        .collect()
}

/// Trace copies of a disconnected source block in first-use side order.
/// Positive translations use the packed_x_array convention: pack to f32,
/// then store X with six decimal places and check both separations.
impl Polygons<'_> {
    pub fn copy_lines(
        &self,
        points: &[[f32; 3]],
        seed: u32,
        blocks: usize,
        count: usize,
        step: Option<f64>,
    ) -> Option<Vec<[[f32; 3]; 2]>> {
        let n = points.len().checked_div(blocks)?;
        let rows = self.spans.len() / blocks;
        if count < 2
            || count > 256
            || rows == 0
            || rows * blocks != self.spans.len()
            || n * blocks != points.len()
            || seed as usize >= n
        {
            return None;
        }
        let source = &points[..n];
        let mut copies = Vec::with_capacity(count - 1);
        match step {
            None => {
                if count != 2 || source.iter().any(|p| p[0] <= 0.) {
                    return None;
                }
                copies.push(
                    source
                        .iter()
                        .map(|&[x, y, z]| [-x, y, z])
                        .collect::<Vec<_>>(),
                );
            }
            Some(dx) => {
                if !dx.is_finite() || dx <= 0. {
                    return None;
                }
                let mut bound = source.iter().map(|p| p[0]).reduce(f32::max)?;
                for index in 1..count {
                    let mut block = Vec::with_capacity(n);
                    let mut high = f32::NEG_INFINITY;
                    let shift = index as f64 * dx;
                    for &[x, y, z] in source {
                        let raw = (f64::from(x) + shift) as f32;
                        // The product is exact: 24 significand bits plus at most 20.
                        let fixed = ((f64::from(raw) * 1e6).round_ties_even() / 1e6) as f32;
                        if !fixed.is_finite() || raw <= bound || fixed <= bound {
                            return None;
                        }
                        high = high.max(fixed);
                        block.push([fixed, y, z]);
                    }
                    bound = high;
                    copies.push(block);
                }
            }
        }
        let mut unique = HashSet::new();
        let mut output = Vec::new();
        for edge in (0..rows).flat_map(|row| self.perimeter(row)) {
            if edge[1] as usize >= n {
                return None;
            }
            if unique.insert(edge) {
                output.extend(
                    copies
                        .iter()
                        .map(|piece| edge.map(|key| piece[key as usize])),
                );
            }
        }
        Some(output)
    }
}

pub enum IsolationError {
    Missing,
    Shape,
    Neighbor,
    Detached,
    Duplicate,
    Overlap,
}
pub enum SideKind {
    Border,
    Split,
    Junction,
}
pub enum PolygonKind {
    Triangle,
    Quad,
    Large,
    NonQuad,
}

impl<'a> Polygons<'a> {
    /// Each neighbor must own one different boundary side and together
    /// they must cover the entire star of the polygon's vertices.
    pub fn isolated_ring(
        &self,
        center: usize,
        neighbors: &[usize],
    ) -> Result<&'a [u32], IsolationError> {
        use IsolationError::*;
        let cycle = &self.corners[self.spans.get(center).ok_or(Missing)?.clone()];
        let n = neighbors.len();
        if n < 3 || !simple_cycle(cycle, n..n + 1) {
            return Err(Shape);
        }
        let mut unused: HashSet<_> = self.perimeter(center).collect();
        for &face in neighbors {
            if face == center || face >= self.spans.len() {
                return Err(Neighbor);
            }
            let mut touching = self
                .perimeter(face)
                .filter(|edge| self.perimeter(center).any(|p| p == *edge));
            if !unused.remove(&touching.next().ok_or(Detached)?) || touching.next().is_some() {
                return Err(Duplicate);
            }
        }
        for (face, r) in self.spans.iter().enumerate() {
            if face != center
                && !neighbors.contains(&face)
                && self.corners[r.clone()].iter().any(|id| cycle.contains(id))
            {
                return Err(Overlap);
            }
        }
        Ok(cycle)
    }

    pub fn touching(&self, edge: [u32; 2]) -> impl Iterator<Item = (usize, usize)> + '_ {
        (0..self.spans.len()).filter_map(move |face| {
            self.perimeter(face)
                .position(|pair| pair == edge)
                .map(|local| (face, local))
        })
    }

    pub fn supporting_quads(&self, mut edge: [u32; 2]) -> Option<[[u32; 4]; 2]> {
        edge.sort_unstable();
        let mut faces = self.touching(edge);
        let mut rings = [[0; 4]; 2];
        for out in &mut rings {
            let (face, start) = faces.next()?;
            *out = self.corners[self.spans[face].clone()].try_into().ok()?;
            out.rotate_left(start);
        }
        faces.next().is_none().then_some(rings)
    }

    pub fn shape_ids(&self, kind: PolygonKind) -> impl Iterator<Item = u32> + '_ {
        self.spans.iter().enumerate().filter_map(move |(id, row)| {
            match kind {
                PolygonKind::Triangle => row.len() == 3,
                PolygonKind::Quad => row.len() == 4,
                PolygonKind::Large => row.len() > 4,
                PolygonKind::NonQuad => row.len() != 4,
            }
            .then_some(id as u32)
        })
    }

    /// Compare corner directions in canonical endpoint order. Only
    /// two-sided edges have a unique pair of direction samples.
    pub fn classify(
        &self,
        sides: &[usize],
        count: usize,
        normal: impl Fn(usize) -> [f32; 3],
        cosine: f32,
    ) -> impl Iterator<Item = (usize, SideKind)> {
        let mut records = vec![(0u8, [0; 2], false); count];
        for r in self.spans {
            for i in r.clone() {
                let j = if i + 1 < r.end { i + 1 } else { r.start };
                let ends = if self.corners[i] < self.corners[j] {
                    [i, j]
                } else {
                    [j, i]
                };
                let (degree, prior, split) = &mut records[sides[i]];
                match *degree {
                    0 => *prior = ends,
                    1 => {
                        *split = (0..2).any(|k| {
                            vectors::projection(normal(prior[k]), normal(ends[k])) < cosine
                        })
                    }
                    _ => {}
                }
                *degree = degree.saturating_add(1);
            }
        }
        records
            .into_iter()
            .enumerate()
            .filter_map(|(id, (degree, _, split))| {
                let kind = match degree {
                    1 => SideKind::Border,
                    2 if split => SideKind::Split,
                    3.. => SideKind::Junction,
                    _ => return None,
                };
                Some((id, kind))
            })
    }
}

pub struct Borders {
    pub vertices: Vec<bool>,
    pub edges: Vec<bool>,
    pub faces: Vec<bool>,
}

impl Sides<'_> {
    pub fn borders(&self, points: usize, pairs: &[[u32; 2]]) -> Borders {
        let edges: Vec<_> = self.owners.iter().map(|row| row.len() == 1).collect();
        let mut vertices = vec![false; points];
        let mut faces = vec![false; self.spans.len()];
        for (pair, row) in pairs.iter().zip(self.owners) {
            if let &[id] = row.as_slice() {
                faces[id] = true;
                for &v in pair {
                    vertices[v as usize] = true;
                }
            }
        }
        Borders {
            vertices,
            edges,
            faces,
        }
    }

    /// Reject degenerate polygons even when they are not adjacent to a
    /// classified edge. Only distinct pairs have a dihedral angle.
    pub fn sharp(
        &self,
        data: &[impl vectors::Corner],
        limit: f32,
        capacity: usize,
    ) -> Option<Vec<u32>> {
        let axes: Vec<_> = self
            .spans
            .iter()
            .map(|r| vectors::polygon_frame(&data[r.clone()]).map(|frame| frame.1))
            .collect::<Option<_>>()?;
        Some(
            self.owners
                .iter()
                .enumerate()
                .filter_map(|(id, row)| {
                    let &[a, b] = row.as_slice() else {
                        return None;
                    };
                    (a != b && vectors::projection(axes[a], axes[b]).clamp(-1., 1.) < limit)
                        .then_some(id as u32)
                })
                .take(capacity)
                .collect(),
        )
    }
}

impl Polygons<'_> {
    /// Check imported edge incidence once, before caching it. The polygon
    /// spans and labels must already have passed polygon stream validation.
    /// Each reference consumes exactly one matching owner entry.
    pub fn matches_index(&self, pairs: &[[u32; 2]], ids: &[usize], owners: &[Vec<usize>]) -> bool {
        if ids.len() != self.corners.len() || owners.len() != pairs.len() {
            return false;
        }
        let mut offsets = vec![0usize; pairs.len()];
        for (face, r) in self.spans.iter().enumerate() {
            for (corner, expected) in r.clone().zip(self.perimeter(face)) {
                let id = ids[corner];
                if pairs.get(id) != Some(&expected)
                    || expected[0] == expected[1]
                    || owners[id].get(offsets[id]) != Some(&face)
                {
                    return false;
                }
                offsets[id] += 1;
            }
        }
        offsets
            .into_iter()
            .zip(owners)
            .all(|(n, row)| n != 0 && n == row.len())
    }
}

/// Validate first-use adjacency against canonical pairs. Sort in place only
/// after all rows agree, so a failed read leaves the input unchanged.
pub fn order_neighbors(pairs: &[[u32; 2]], rows: &mut [Vec<u32>]) -> Option<()> {
    let mut cursor = vec![0usize; rows.len()];
    for &[a, b] in pairs {
        if a >= b {
            return None;
        }
        for (u, v) in [(a, b), (b, a)] {
            let k = u as usize;
            if *rows.get(k)?.get(cursor[k])? != v {
                return None;
            }
            cursor[k] += 1;
        }
    }
    if rows.iter().zip(cursor).any(|(row, len)| row.len() != len) {
        return None;
    }
    for row in rows {
        row.sort_unstable();
        row.dedup();
    }
    Some(())
}

pub enum ReductionError {
    Degree,
    Geometry,
    Ambiguous,
}

/// Find the unambiguous shorter side of a straight two-valent vertex.
pub fn reduction_target(
    xyz: &[[f32; 3]],
    rows: &[Vec<u32>],
    id: u32,
    cosine: f32,
    relative: f32,
) -> Result<u32, ReductionError> {
    use ReductionError::*;
    let &[a, b] = rows.get(id as usize).ok_or(Degree)?.as_slice() else {
        return Err(Degree);
    };
    let ends = [
        *xyz.get(a as usize).ok_or(Degree)?,
        *xyz.get(b as usize).ok_or(Degree)?,
    ];
    let choice = vectors::short_side(*xyz.get(id as usize).ok_or(Degree)?, ends, cosine, relative)
        .ok_or(Geometry)?;
    let target = [a, b][choice];
    if rows.get(target as usize).ok_or(Degree)?.len() <= 2 {
        return Err(Ambiguous);
    }
    Ok(target)
}

/// Compare an unordered edge selection to a closed ordered vertex path.
pub fn covers_cycle(pairs: &[[u32; 2]], selected: &[u32], path: &[u32]) -> bool {
    if path.len() != selected.len() || path.len() < 3 {
        return false;
    }
    let mut expected: HashSet<_> = (0..path.len())
        .map(|i| {
            let u = path[i];
            let v = path[(i + 1) % path.len()];
            [u.min(v), u.max(v)]
        })
        .collect();
    selected.iter().all(|&id| {
        pairs
            .get(id as usize)
            .is_some_and(|pair| expected.remove(pair))
    })
}

/// Locate a triangle in a polygon buffer with one expanded sample per
/// authored corner. The two streams must use the same corner indexing.
/// Compare samples in order to verify that contract, never to look up IDs.
/// Unlike triangulation validation, this is a single-hit query.
pub fn indexed_triangle_owner<T: PartialEq>(
    sizes: impl Iterator<Item = u32>,
    indexed: impl ExactSizeIterator<Item = Option<T>>,
    expanded: impl ExactSizeIterator<Item = T>,
    triangle: [u32; 3],
) -> Option<(usize, Range<usize>)> {
    let [a, b, c] = triangle;
    let count = expanded.len();
    if a == b || b == c || a == c || indexed.len() != count {
        return None;
    }
    let mut start = 0usize;
    let mut owner = None;
    for (face, size) in sizes.enumerate() {
        let end = start.checked_add(size as usize)?;
        if size < 3 || end > count {
            return None;
        }
        let span = start..end;
        if triangle.iter().all(|&id| span.contains(&(id as usize))) {
            owner = Some((face, span));
        }
        start = end;
    }
    let hit = owner?;
    (start == count && indexed.eq(expanded.map(Some))).then_some(hit)
}
