//! Single-precision affine geometry for indexed polygon buffers.
//! SPDX-License-Identifier: GPL-3.0-or-later
use std::{
    array::from_fn,
    collections::HashMap,
    ops::{Add, Mul, Range, Sub},
};
type Triple = [f32; 3];
type Basis = [Triple; 3];

#[derive(Default, Copy, Clone)]
struct V(Triple);
impl Add for V {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        V(from_fn(|j| self.0[j] + rhs.0[j]))
    }
}
impl Sub for V {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        V(from_fn(|j| self.0[j] - rhs.0[j]))
    }
}
impl Mul<f32> for V {
    type Output = Self;
    fn mul(self, k: f32) -> Self {
        V(self.0.map(|x| x * k))
    }
}
impl V {
    fn inner(self, rhs: Self) -> f32 {
        let [u, v, w] = self.0;
        let [i, j, k] = rhs.0;
        u * i + v * j + w * k
    }
    fn perpendicular(self, rhs: Self) -> Self {
        V(from_fn(|k| {
            let i = (k + 1) % 3;
            let j = (k + 2) % 3;
            self.0[i] * rhs.0[j] - self.0[j] * rhs.0[i]
        }))
    }
    fn squared(self) -> f32 {
        self.inner(self)
    }
    fn direction(self) -> Self {
        let divisor = self.squared().sqrt().max(1e-12);
        V(self.0.map(|c| c / divisor))
    }
    fn orthogonal(self) -> Self {
        let mut seed = V::default();
        seed.0[if self.0[1].abs() >= 0.99 { 2 } else { 1 }] = 1.;
        seed.perpendicular(self).direction()
    }
    fn with_roll(self, roll: V) -> Basis {
        [roll.0, self.perpendicular(roll).direction().0, self.0]
    }
}

pub fn move_channels(frame: Basis, vector: Triple) -> Triple {
    frame.map(|row| V(vector).inner(V(row)))
}

pub fn world_offset(frame: Basis, components: Triple) -> Triple {
    let [a, b, c] = frame.map(V);
    let [x, y, z] = components;
    (a * x + b * y + c * z).0
}

pub fn axis_offset(vector: Triple, magnitude: f32) -> Triple {
    (V(vector) * magnitude).0
}

pub enum TranslationInput {
    Channels(Triple),
    World(Triple),
    Target(Triple),
}
pub enum TranslationSnap {
    Grid(f32),
    Step { absolute: bool, spacing: f64 },
    Free,
}

fn quantized(value: f64, interval: f64) -> f64 {
    (value / interval).round() * interval
}
fn finite(p: Triple) -> Option<Triple> {
    p.iter().all(|n| n.is_finite()).then_some(p)
}

/// A set bit enables the corresponding local dimension. The lattice is
/// evaluated at the supplied origin unless a relative increment is requested.
pub fn packed_translation(
    frame: Basis,
    at: Triple,
    request: TranslationInput,
    bits: u32,
    lattice: TranslationSnap,
) -> Option<Triple> {
    if bits == 0 || bits > 7 {
        return None;
    }
    finite(at)?;
    for row in frame {
        finite(row)?;
    }
    let mut amount = finite(match request {
        TranslationInput::Channels(x) => x,
        TranslationInput::World(x) => move_channels(frame, x),
        TranslationInput::Target(x) => move_channels(frame, (V(x) - V(at)).0),
    })?;
    if amount == [0.; 3] {
        return Some(amount);
    }
    for j in 0..3 {
        if bits & (1 << j) == 0 {
            amount[j] = 0.;
            continue;
        }
        let local = V(at).inner(V(frame[j]));
        amount[j] = match lattice {
            TranslationSnap::Free => amount[j],
            TranslationSnap::Step { absolute, spacing } if spacing > 0. && spacing.is_finite() => {
                let base = if absolute { f64::from(local) } else { 0. };
                (quantized(f64::from(amount[j]) + base, spacing) - base) as f32
            }
            TranslationSnap::Grid(width) if width > 0. && width.is_finite() => {
                let cell = ((amount[j] + local) / width).round();
                width * cell - local
            }
            _ => return None,
        };
    }
    finite(world_offset(frame, amount))
}

pub fn scale_factor(change: f32, increment: Option<f64>) -> f32 {
    match increment {
        None => change + 1.,
        Some(pct) => (quantized(change.into(), pct / 100.) + 1.) as f32,
    }
}
pub fn scale_channels(bits: u32, ratio: f32) -> Triple {
    let mut result = [1.; 3];
    for (k, c) in result.iter_mut().enumerate() {
        if bits >> k & 1 == 1 {
            *c = ratio.clamp(0.05, 10.);
        }
    }
    result
}

pub fn ring_angle(start: [f32; 2], end: [f32; 2], reference: f32, increment: Option<f64>) -> f32 {
    let a = V([start[0], start[1], 0.]);
    let b = V([end[0], end[1], 0.]);
    let principal = a.perpendicular(b).0[2].atan2(a.inner(b)).to_degrees();
    let turns = ((reference - principal) / 360.).round();
    let theta = principal + turns * 360.;
    increment
        .map_or(theta, |h| quantized(theta.into(), h) as f32)
        .clamp(-360., 360.)
}

pub fn preview_point(
    initial: Triple,
    movement: Triple,
    influence: Triple,
    linear: Option<(Triple, Basis)>,
) -> Triple {
    let placed = V(initial) + V(from_fn(|j| movement[j] * influence[j]));
    match linear {
        None => placed.0,
        Some((anchor, matrix)) => {
            let relative = placed - V(anchor);
            (V(anchor) + V(move_channels(matrix, relative.0))).0
        }
    }
}

pub fn centroid(pool: &[Triple], subset: Option<&[u32]>) -> Option<Triple> {
    let count = subset.map_or(pool.len(), <[u32]>::len);
    if count == 0 {
        return None;
    }
    let mut total = V::default();
    for k in 0..count {
        let index = subset.map_or(k, |list| list[k] as usize);
        total = total + V(*pool.get(index)?);
    }
    Some(total.0.map(|c| c / (count as f32)))
}

pub fn selection_bounds(pool: &[Triple], subset: &[u32]) -> Option<[Triple; 2]> {
    let (&start, rest) = subset.split_first()?;
    let initial = *pool.get(start as usize)?;
    rest.iter().try_fold([initial; 2], |[lo, hi], &key| {
        let p = pool.get(key as usize)?;
        Some([from_fn(|j| lo[j].min(p[j])), from_fn(|j| hi[j].max(p[j]))])
    })
}

pub fn bounds_center(limits: [Triple; 2]) -> Triple {
    ((V(limits[0]) + V(limits[1])) * 0.5).0
}

pub fn nearest_source(pool: &[Triple], subset: &[u32], query: Triple) -> Option<Triple> {
    let mut winner = None;
    let mut limit = f32::INFINITY;
    for &key in subset {
        let candidate = *pool.get(key as usize)?;
        let metric = (V(query) - V(candidate)).squared();
        if metric <= limit {
            winner = Some(candidate);
            limit = metric;
        }
    }
    winner
}

pub fn project_axis(base: Triple, tangent: Triple, sample: Triple) -> Triple {
    let u = V(tangent).direction();
    (V(base) + u * u.inner(V(sample) - V(base))).0
}
pub fn aim_direction(base: Triple, sample: Triple) -> Option<Triple> {
    let line = V(sample) - V(base);
    if line.squared() < 1e-14 {
        None
    } else {
        Some(line.direction().0)
    }
}

#[derive(Debug)]
pub enum OrientationError {
    Normal,
    Frame,
}
pub fn orient_axis(
    initial: Basis,
    slot: usize,
    direction: Triple,
    up: Triple,
) -> Result<Basis, OrientationError> {
    let axis = V(direction);
    if slot >= 3 || axis.squared() < 1e-10 {
        return Err(OrientationError::Normal);
    }
    let u = axis.direction();
    let mut ordered = initial;
    ordered.rotate_left(slot);
    for hint in [ordered[1], up, ordered[2]] {
        let third = u.perpendicular(V(hint));
        if third.squared() > 1e-12 {
            let w = third.direction();
            let mut axes = [u.0, w.perpendicular(u).direction().0, w.0];
            axes.rotate_right(slot);
            return Ok(axes);
        }
    }
    Err(OrientationError::Frame)
}

pub fn edge_sample(start: Triple, finish: Triple, ratio: f32) -> Triple {
    (V(start) + (V(finish) - V(start)) * ratio).0
}
pub fn triangle_sample(nodes: Basis, raw: Triple) -> Option<Triple> {
    let total = raw[0] + raw[1] + raw[2];
    if !total.is_finite() || total == 0. {
        return None;
    }
    let bary = raw.map(|c| c / total);
    bary.iter()
        .all(|&x| (-0.0001..=1.0001).contains(&x))
        .then(|| world_offset(nodes, bary))
}
pub fn slide_delta(start: Triple, finish: Triple, sample: Triple) -> Option<Triple> {
    let travel = V(sample) - V(start);
    if travel.squared() <= 1e-14 || (V(finish) - V(sample)).squared() <= 1e-12 {
        None
    } else {
        Some(travel.0)
    }
}

pub trait Corner {
    fn point_id(&self) -> u32;
    fn position(&self) -> Triple;
}

/// The returned origin is the vertex mean, not an area-weighted centre.
pub fn polygon_frame(loop_data: &[impl Corner]) -> Option<(Triple, Triple)> {
    let anchor = V(loop_data.first()?.position());
    let mut centroid_delta = V::default();
    let mut area = V::default();
    let mut last = V::default();
    for corner in &loop_data[1..] {
        let current = V(corner.position()) - anchor;
        area = area + last.perpendicular(current);
        centroid_delta = centroid_delta + current;
        last = current;
    }
    let size = area.squared().sqrt();
    if size == 0. || !size.is_finite() {
        return None;
    }
    let displacement = centroid_delta.0.map(|x| x / (loop_data.len() as f32));
    Some(((anchor + V(displacement)).0, area.0.map(|x| x / size)))
}

pub fn corner_directions(ring: &[impl Corner], axis: Triple, mut push: impl FnMut(u32, Triple)) {
    let n = ring.len();
    if n < 3 {
        return;
    }
    for k in 0..n {
        let center = V(ring[k].position());
        let ray = |j: usize| V(ring[j % n].position()) - center;
        let left = ray(k + n - 1);
        let right = ray(k + 1);
        let sine = left.perpendicular(right).squared().sqrt();
        let radians = sine.atan2(left.inner(right));
        push(ring[k].point_id(), (V(axis) * radians).0);
    }
}

pub fn normal_sums(
    data: &[impl Corner],
    polygons: &[Range<usize>],
    keys: &[u32],
) -> HashMap<u32, Triple> {
    let mut totals: HashMap<_, _> = keys.iter().copied().map(|k| (k, [0.; 3])).collect();
    for range in polygons {
        let Some(ring) = data.get(range.clone()) else {
            continue;
        };
        if ring.iter().all(|c| !totals.contains_key(&c.point_id())) {
            continue;
        }
        if let Some((_, axis)) = polygon_frame(ring) {
            corner_directions(ring, axis, |id, piece| {
                totals
                    .entry(id)
                    .and_modify(|entry| *entry = (V(*entry) + V(piece)).0);
            });
        }
    }
    totals
}

pub fn quad_normal(patch: [Triple; 4]) -> Option<Triple> {
    let [p, q, r, s] = patch.map(V);
    let area = (r - p).perpendicular(s - q);
    if area.squared() <= 1e-20 {
        return None;
    }
    let axis = area.direction();
    [q, r, s]
        .iter()
        .all(|&corner| (corner - p).inner(axis).abs() <= 2e-6)
        .then_some(axis.0)
}

pub fn quad_extrusion(patch: [Triple; 4], distance_mm: f64) -> Option<[[Triple; 2]; 4]> {
    if !(1e-3..=1e4).contains(&distance_mm) {
        return None;
    }
    let shift = V(quad_normal(patch)?) * (distance_mm / 1e3) as f32;
    Some(patch.map(|p| [p, (V(p) + shift).0]))
}

pub fn pair_frame(ends: [Triple; 2], outward: [Triple; 2]) -> Option<Basis> {
    let along = (V(ends[1]) - V(ends[0])).direction();
    if along.squared() < 0.99 {
        return None;
    }
    let [n, m] = outward.map(|v| V(v).direction());
    let side = along.perpendicular(n + m);
    let first = if side.squared() <= 1e-10 {
        along.orthogonal()
    } else {
        side.direction()
    };
    Some([first.0, along.0, first.perpendicular(along).direction().0])
}

// Construct two tangent candidates from a cyclic vertex accessor. Opposite
// edges cooperate on quadrilaterals. For a triangle the best side is the
// one least aligned with the median through the opposite corner.
fn tangents(size: usize, read: impl Fn(usize) -> V) -> [V; 2] {
    let at = |offset: usize| read(offset % size);
    let side = |index: usize| at(index) - at(index + 1);
    if size == 4 {
        let mut pair = [side(0) - side(2), side(1) - side(3)];
        if pair[0].squared() < pair[1].squared() {
            pair.reverse();
        }
        return pair.map(V::direction);
    }
    let mut peak = f32::NEG_INFINITY;
    let mut chosen = 0;
    for k in 0..size {
        let edge = side(k);
        let merit = match size {
            3 => {
                let radial = (at(k) + at(k + 1)) * 0.5 - at(k + 2);
                let projection = radial.direction().inner(edge);
                -(projection * projection)
            }
            _ => edge.squared(),
        };
        if merit > peak {
            chosen = k;
            peak = merit;
        }
    }
    let primary = side(chosen).direction();
    let first = side(chosen + size - 1);
    let second = side(chosen + 1);
    let width = |v: V| primary.perpendicular(v).squared();
    let secondary = if width(second) > width(first) {
        second
    } else {
        first
    };
    [primary, secondary.direction()]
}

fn summed_frame(sum: V, count: usize) -> Option<V> {
    let min = 1e-10 * (count as f32).powi(2);
    (sum.squared() > min).then(|| sum.direction())
}

pub fn component_frame(
    buffer: &[impl Corner],
    polygons: &[Range<usize>],
    selected: &[usize],
    expected: &[u32],
) -> Option<Basis> {
    let mut consumed = 0;
    let mut aggregate = V::default();
    let mut rolls = [V::default(); 2];
    for &index in selected {
        let ring = buffer.get(polygons.get(index)?.clone())?;
        let (_, outward) = polygon_frame(ring)?;
        aggregate = aggregate + V(outward);
        let [u, v] = tangents(ring.len(), |i| V(ring[i].position()));
        rolls[0] = rolls[0] + u;
        rolls[1] = rolls[1] + v;
        for corner in ring {
            let key = corner.point_id();
            if expected[..consumed].contains(&key) {
                continue;
            }
            if expected.get(consumed) != Some(&key) {
                return None;
            }
            consumed += 1;
        }
    }
    if consumed != expected.len() {
        return None;
    }
    let z = summed_frame(aggregate, selected.len())?;
    let [u, v] = rolls.map(|r| z.perpendicular(r.direction()));
    let projected = if selected.len() > 1 && u.squared() <= v.squared() {
        v
    } else {
        u
    };
    let x = if projected.squared() <= 1e-10 {
        z.orthogonal()
    } else {
        projected.direction()
    };
    Some(z.with_roll(x))
}

struct Loops<'a> {
    xyz: &'a [Triple],
    indices: &'a [u32],
    spans: &'a [Range<usize>],
}
impl Loops<'_> {
    fn position(&self, key: u32) -> Option<V> {
        self.xyz.get(key as usize).copied().map(V)
    }
    fn rings(&self) -> impl Iterator<Item = &[u32]> {
        self.spans
            .iter()
            .filter_map(|r| self.indices.get(r.clone()))
    }
    fn connected(&self, a: u32, b: u32) -> bool {
        self.rings().any(|r| {
            r.iter().enumerate().any(|(i, &key)| {
                let next = r[(i + 1) % r.len()];
                (key == a && next == b) || (key == b && next == a)
            })
        })
    }
    fn bisector(&self, key: u32, normal: V) -> Option<V> {
        let mut incident = self.rings().filter_map(|r| {
            let i = r.iter().position(|&id| id == key)?;
            Some((r[(i + 1) % r.len()], r[(i + r.len() - 1) % r.len()]))
        });
        let (outgoing, incoming) = incident.next()?;
        let origin = self.position(key)?;
        let mut rays = [
            self.position(outgoing)? - origin,
            self.position(incoming)? - origin,
        ];
        if let Some(other) = incident.next() {
            if other != (incoming, outgoing) || incident.next().is_some() {
                return None;
            }
            if rays[1].squared() > rays[0].squared() {
                rays.reverse();
            }
        }
        let [a, b] = rays.map(V::direction);
        let candidate = normal.perpendicular(b - a);
        (candidate.squared() > 1e-10).then(|| candidate.direction())
    }
    fn triangle(&self, keys: [u32; 3], outward: V) -> Option<Basis> {
        let [a, b, c] = keys.map(|k| self.position(k));
        let base = a?;
        let pts = [base, b?, c?];
        let perpendicular = (pts[1] - base)
            .direction()
            .perpendicular((pts[2] - base).direction());
        if perpendicular.squared() < 1e-10 {
            return None;
        }
        let mut normal = perpendicular.direction();
        if normal.inner(outward) < 0. {
            normal = normal * -1.;
        }
        let mut best = None;
        let mut maximum = -1.;
        for (i, j) in [(0, 1), (1, 2), (2, 0)] {
            let edge = pts[i] - pts[j];
            let length = edge.squared();
            if length > maximum && self.connected(keys[i], keys[j]) {
                best = Some(edge);
                maximum = length;
            }
        }
        let roll = best.unwrap_or_else(|| tangents(3, |i| pts[i])[0]);
        Some(normal.with_roll(normal.perpendicular(roll).direction()))
    }
}

#[derive(Debug)]
pub enum PointFrameError {
    Normal,
    Cancellation,
    Collinear,
}

pub fn point_frame(
    xyz: &[Triple],
    indices: &[u32],
    spans: &[Range<usize>],
    keys: &[u32],
    contributions: &HashMap<u32, Triple>,
) -> Result<Basis, PointFrameError> {
    use PointFrameError::*;
    let loops = Loops {
        xyz,
        indices,
        spans,
    };
    let mut mean = V::default();
    for key in keys {
        let axis = V(*contributions.get(key).ok_or(Normal)?);
        if axis.squared() < 1e-10 {
            return Err(Normal);
        }
        mean = mean + axis.direction();
    }
    if let Ok(triple) = keys.try_into() {
        return loops.triangle(triple, mean).ok_or(Collinear);
    }
    if keys.is_empty() || mean.squared() < 1e-10 * (keys.len() as f32).powi(2) {
        return Err(Cancellation);
    }
    let z = mean.direction();
    let roll = match keys {
        [only] => loops.bisector(*only, z),
        _ => None,
    };
    Ok(z.with_roll(roll.unwrap_or_else(|| z.orthogonal())))
}

/// Evaluate sparse coordinate edits at display precision before narrowing
/// the result to the precision of a packed position.
pub fn channel_delta(reference: [f64; 3], inputs: [Option<f64>; 3]) -> Option<Triple> {
    let offsets = from_fn(|index| match inputs[index] {
        Some(value) => (value - reference[index]) as f32,
        None => 0.,
    });
    finite(offsets).filter(|components| components.iter().any(|&v| v != 0.))
}

pub fn interval_middle(extents: [[f64; 3]; 2]) -> [f64; 3] {
    let [minimum, maximum] = extents;
    from_fn(|j| 0.5 * (minimum[j] + maximum[j]))
}

pub fn base_anchor(vertices: &[Triple], mut center: Triple, vertical: usize) -> Option<Triple> {
    if vertical >= 3 {
        return None;
    }
    center[vertical] = vertices.iter().map(|xyz| xyz[vertical]).reduce(f32::min)?;
    finite(center)
}

/// Componentwise tolerance in the native coordinate unit.
pub fn within(a: Triple, b: Triple, epsilon: f32) -> bool {
    (V(a) - V(b)).0.into_iter().all(|d| d.abs() <= epsilon)
}

pub fn distance(a: Triple, b: Triple) -> f32 {
    (V(a) - V(b)).squared().sqrt()
}

pub fn parallel(a: Triple, b: Triple, cosine: f32) -> bool {
    V(a).inner(V(b)).abs() >= cosine
}

pub fn displacement(start: Triple, finish: Triple) -> Triple {
    (V(finish) - V(start)).0
}

pub fn reflected(mut sample: Triple, axis: usize) -> Option<Triple> {
    *sample.get_mut(axis)? *= -1.;
    Some(sample)
}

pub fn offset_sample(start: Triple, direction: Triple, amount: f32) -> Triple {
    (V(start) + V(direction) * amount).0
}

/// A straight chain has rays of opposite direction at its middle vertex.
/// Return an endpoint index only when one side is unambiguously shorter.
pub fn short_side(center: Triple, ends: [Triple; 2], cosine: f32, relative: f32) -> Option<usize> {
    let [a, b] = ends.map(|p| V(p) - V(center));
    let first = a.squared();
    let second = b.squared();
    let span = first.max(second);
    let aligned = -a.inner(b) >= cosine * (first * second).sqrt();
    (aligned && first > 0. && second > 0. && (first - second).abs() > relative * span)
        .then_some(usize::from(second < first))
}

#[derive(Debug)]
pub enum TranslationError {
    Locked,
    Inconsistent,
}

/// Points outside the moving set are pinned bit-for-bit apart from signed zeros.
pub fn uniform_translation(
    source: &[Triple],
    result: &[Triple],
    moving: &[u32],
    epsilon: f32,
) -> Result<(), TranslationError> {
    use TranslationError::*;
    let key = *moving.first().ok_or(Inconsistent)? as usize;
    if source.len() != result.len() || moving.iter().any(|&id| id as usize >= source.len()) {
        return Err(Inconsistent);
    }
    let reference = V(result[key]) - V(source[key]);
    for (i, &before) in source.iter().enumerate() {
        let after = result[i];
        match moving.contains(&(i as u32)) {
            true => {
                let offset = V(after) - V(before);
                if offset.inner(reference) <= 0. || !within(offset.0, reference.0, epsilon) {
                    return Err(Inconsistent);
                }
            }
            false if before != after => return Err(Locked),
            _ => {}
        }
    }
    Ok(())
}

/// Compare cyclic positions independently of the first vertex and winding.
pub fn cyclic_match(pool: &[Triple], keys: &[u32], samples: &[Triple], epsilon: f32) -> bool {
    let Some((&head, tail)) = samples.split_first() else {
        return false;
    };
    if keys.len() != samples.len() {
        return false;
    }
    let accepts = |k: usize, target: Triple| {
        pool.get(keys[k] as usize)
            .is_some_and(|&p| within(p, target, epsilon))
    };
    let size = keys.len();
    for origin in 0..size {
        if !accepts(origin, head) {
            continue;
        }
        let forward = tail
            .iter()
            .enumerate()
            .all(|(j, &p)| accepts((origin + j + 1) % size, p));
        if forward
            || tail
                .iter()
                .enumerate()
                .all(|(j, &p)| accepts((origin + size - 1 - j) % size, p))
        {
            return true;
        }
    }
    false
}
