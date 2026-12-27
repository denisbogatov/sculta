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

/// Convert a floating-point length at its original precision. Division
/// preserves the rounding of recorded values even when a reciprocal would not.
pub fn millimetres_to_metres<T>(distance: T) -> T
where
    T: From<u16> + std::ops::Div<Output = T>,
{
    distance / T::from(1000)
}

/// Pack signed nanometres as millimetres, narrowing before division.
pub fn nanometres_to_millimetres(distance: i64) -> f32 {
    distance as f32 / 1_000_000.
}

/// Express a floating-point length in millimetres, without decimal rounding.
pub fn metres_to_millimetres<T>(distance: T) -> T
where
    T: From<u16> + Mul<Output = T>,
{
    distance * T::from(1000)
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

/// Reference segment used to measure displacement along a face or rim.
pub const REFERENCE_SPAN_MM: f64 = 10.;

pub fn reference_span_metres() -> f32 {
    millimetres_to_metres(REFERENCE_SPAN_MM) as f32
}

/// Recover a length from a ratio of the reference segment. Round in
/// single-precision micrometres before converting back to millimetres.
pub fn reference_offset_mm(numerator: f32, denominator: f32) -> f64 {
    let ticks = REFERENCE_SPAN_MM as f32 * 1_000.;
    f64::from((ticks * numerator / denominator).round()) / 1_000.
}

/// Pack a polygon stroke angle after converting from radians in f64.
pub fn stroke_degrees(radians: f64) -> f32 {
    radians.to_degrees() as f32
}

/// Test the original angle before narrowing a nearly collinear reference.
pub fn reference_degrees(radians: f64) -> Option<f32> {
    (radians > 0.0005).then(|| stroke_degrees(radians))
}

/// The right-angle band is measured in packed degrees.
pub fn perpendicular_turn(degrees: f32) -> bool {
    (degrees - 90.).abs() <= 0.01
}

fn rounded_ticks(value: f64, ticks: f64) -> f64 {
    (value * ticks).round() / ticks
}

/// With no prior radius the signed offset measures from the centre.
/// Keep the preview in single precision until the length is committed.
pub fn influence_radius_mm(base: Option<f32>, offset: f32, mm_per_unit: f32) -> f32 {
    let delta = offset * mm_per_unit;
    base.map_or_else(|| delta.abs(), |r| r + delta)
        .clamp(0.01, 1_000_000.)
}

/// Round a packed length in millimetres to the nearest micrometre.
pub fn stored_length_mm(mm: f32) -> f64 {
    rounded_ticks(f64::from(mm), 1_000.)
}

/// Store a transform triple in millionths of its current unit. Multiply
/// before rounding: division by the reciprocal can change half-step ties.
pub fn transform_channels<T: Into<f64>>(values: [T; 3]) -> [f64; 3] {
    values.map(|value| rounded_ticks(value.into(), 1_000_000.))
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

const SCALE_FACTORS: std::ops::RangeInclusive<f64> = 0.05..=10.;
pub const TURN_DEGREES: f32 = 360.;

pub fn within_scale(factor: f64) -> bool {
    SCALE_FACTORS.contains(&factor)
}

pub fn within_turn(degrees: f64) -> bool {
    degrees.abs() <= f64::from(TURN_DEGREES)
}

/// A world-axis turn preserves its signed winding instead of choosing
/// the principal Euler decomposition of the equivalent matrix.
pub fn axis_channels(axis: usize, degrees: f32) -> Triple {
    from_fn(|i| if i == axis { degrees } else { 0. })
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
            *c = ratio.clamp(*SCALE_FACTORS.start() as f32, *SCALE_FACTORS.end() as f32);
        }
    }
    result
}

/// Lift a planar vector into the cyclic right-handed coordinates of a basis.
pub fn plane_vector(normal: usize, [u, v]: [f32; 2]) -> Option<Triple> {
    match normal {
        0 => Some([0., u, v]),
        1 => Some([v, 0., u]),
        2 => Some([u, v, 0.]),
        _ => None,
    }
}

/// Sample a circle in a local plane. The caller chooses its tessellation.
pub fn circle_vector(normal: usize, index: usize, segments: usize) -> Option<Triple> {
    if segments < 3 {
        return None;
    }
    let radians = std::f32::consts::TAU * index as f32 / segments as f32;
    let (sin, cos) = radians.sin_cos();
    plane_vector(normal, [cos, sin])
}

/// Keep the last angle where either radial sample is too close to the origin.
pub fn ring_motion(
    start: [f32; 2],
    end: [f32; 2],
    minimum_radius: f32,
    reference: f32,
    increment: Option<f64>,
) -> f32 {
    if [start, end].iter().any(|[x, y]| x.hypot(*y) < minimum_radius) {
        reference
    } else {
        ring_angle(start, end, reference, increment)
    }
}

pub fn ring_angle(start: [f32; 2], end: [f32; 2], reference: f32, increment: Option<f64>) -> f32 {
    let a = V([start[0], start[1], 0.]);
    let b = V([end[0], end[1], 0.]);
    let principal = a.perpendicular(b).0[2].atan2(a.inner(b)).to_degrees();
    let turns = ((reference - principal) / TURN_DEGREES).round();
    let theta = principal + turns * TURN_DEGREES;
    increment
        .map_or(theta, |h| quantized(theta.into(), h) as f32)
        .clamp(-TURN_DEGREES, TURN_DEGREES)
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
/// Sample a scalar channel using unnormalized homogeneous weights.
/// Divide once after accumulation to preserve precision at chart boundaries.
pub fn weighted_sample(values: [f64; 3], weights: [f64; 3]) -> Option<f64> {
    let denominator = weights.into_iter().sum::<f64>();
    if denominator == 0.0 || !denominator.is_finite() {
        return None;
    }
    let numerator = values
        .into_iter()
        .zip(weights)
        .fold(0.0, |sum, (value, weight)| sum + value * weight);
    let sample = numerator / denominator;
    sample.is_finite().then_some(sample)
}

/// A hit in submission order. Weights can be passed directly to `weighted_sample`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProjectedHit {
    pub triangle: usize,
    pub weights: [f64; 3],
    pub depth: f64,
}

/// Pick a continuous screen point from projected (x, y, depth) triples.
/// Homogeneous w is 1 + slope * depth. A zero slope gives parallel projection.
/// `accept` clips by depth and w. The strict depth bound keeps the first hit
/// across equal-depth triangles, including when a stream is split into batches.
pub fn nearest_projected(
    triangles: impl IntoIterator<Item = [[f64; 3]; 3]>,
    point: [f64; 2],
    slope: f64,
    min_double_area: f64,
    mut upper_depth: f64,
    accept: impl Fn(f64, f64) -> bool,
) -> Option<ProjectedHit> {
    if !min_double_area.is_finite() || min_double_area < 0.0 || upper_depth.is_nan() {
        return None;
    }
    let cross = |a: [f64; 2], b: [f64; 2]| a[0] * b[1] - a[1] * b[0];
    let mut hit = None;
    for (triangle, vertices) in triangles.into_iter().enumerate() {
        let [a, b, c] = vertices;
        let edge = |x, y| [x - a[0], y - a[1]];
        let ab = edge(b[0], b[1]);
        let ac = edge(c[0], c[1]);
        let area = cross(ab, ac);
        if area == 0.0 || area.abs() < min_double_area {
            continue;
        }
        let ap = edge(point[0], point[1]);
        let u = cross(ap, ac) / area;
        let v = cross(ab, ap) / area;
        if !(u >= 0.0 && v >= 0.0 && u + v <= 1.0) {
            continue;
        }
        let depths = vertices.map(|p| p[2]);
        let affine = [1.0 - u - v, u, v];
        let weights = from_fn(|i| affine[i] / (1.0 + slope * depths[i]));
        let Some(depth) = weighted_sample(depths, weights) else {
            continue;
        };
        let w = 1.0 + slope * depth;
        if depth < upper_depth && w.is_finite() && accept(depth, w) {
            upper_depth = depth;
            hit = Some(ProjectedHit {
                triangle,
                weights,
                depth,
            });
        }
    }
    hit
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
    let shift = V(quad_normal(patch)?) * millimetres_to_metres(distance_mm) as f32;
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

/// Euclidean separation without narrowing transformed coordinates to f32.
pub fn distance_f64(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1]).hypot(a[2] - b[2])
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

fn unit_length(v: V, tolerance: f32) -> bool {
    (v.squared() - 1.).abs() <= tolerance
}

pub fn scale_frame_valid(frame: Basis) -> bool {
    let [a, b, c] = frame.map(V);
    frame.map(V).into_iter().all(|v| unit_length(v, 2e-6))
        && a.inner(b).abs() <= 2e-6
        && within(a.perpendicular(b).0, c.0, 3e-6)
}

#[derive(Debug)]
pub enum EulerError {
    Invalid,
    Singular,
}

/// Check a right-handed orientation and its intermediate axis for XZY rotation.
pub fn validate_xzy(
    frame: Basis,
    intermediate: Triple,
    require_separation: bool,
) -> Result<(), EulerError> {
    let [i, j, k] = frame.map(V);
    let tangent = V(intermediate);
    let tolerance = 1e-5;
    let valid = [i, j, k, tangent]
        .into_iter()
        .all(|v| unit_length(v, tolerance))
        && [
            i.inner(j),
            j.inner(k),
            i.inner(k),
            i.inner(tangent),
            intermediate[1],
        ]
        .into_iter()
        .all(|x| x.abs() <= tolerance)
        && i.perpendicular(j).inner(k) >= 0.99999;
    if !valid {
        return Err(EulerError::Invalid);
    }
    if require_separation && i.0[0].hypot(i.0[2]) < tolerance {
        return Err(EulerError::Singular);
    }
    Ok(())
}

pub fn xzy_plane(original: Basis, intermediate: Triple, channel: usize) -> Basis {
    let up = V([0., 1., 0.]);
    let last = match channel {
        1 => [0., 0., 1.],
        2 => intermediate,
        _ => return original,
    };
    [up.perpendicular(V(last)).0, up.0, last]
}

/// Build the first axis from ordered endpoints. The earliest sufficiently
/// off-axis sample determines roll, with a principal-axis fallback.
pub fn chord_basis(pool: &[Triple], keys: &[u32]) -> Option<Basis> {
    let (&head, tail) = keys.split_first()?;
    let (&last, interior) = tail.split_last()?;
    let origin = V(*pool.get(head as usize)?);
    let chord = V(*pool.get(last as usize)?) - origin;
    if chord.squared() < 1e-12 {
        return None;
    }
    let u = chord.direction();
    let mut w = None;
    for &index in interior {
        let side = V(*pool.get(index as usize)?) - origin;
        let area = u.perpendicular(side);
        if area.squared() > 1e-12 && area.squared() > side.squared() * 1e-8 {
            w = Some(area.direction());
            break;
        }
    }
    let normal = w.unwrap_or_else(|| u.orthogonal() * -1.);
    Some(normal.with_roll(u))
}

pub fn direction_or_zero(value: Triple, min_squared: f32) -> Triple {
    let ray = V(value);
    if ray.squared() > min_squared {
        ray.direction().0
    } else {
        [0.; 3]
    }
}

pub fn projection(a: Triple, b: Triple) -> f32 {
    V(a).inner(V(b))
}

/// Oriented area vector in the same coordinate system as the inputs.
pub fn cross(a: Triple, b: Triple) -> Triple {
    V(a).perpendicular(V(b)).0
}

pub fn angle_threshold(degrees: f64) -> f32 {
    degrees.to_radians().cos() as f32
}

pub fn sharp_threshold(degrees: f32) -> f32 {
    degrees.to_radians().cos()
}

pub fn rotation_valid([i, j, k, w]: [f32; 4], tolerance: f32) -> bool {
    let norm = V([i, j, k]).squared() + w * w;
    (norm - 1.).abs() <= tolerance
}

pub fn normalized(vector: Triple) -> Triple {
    V(vector).direction().0
}

pub fn extents(cloud: &[Triple]) -> Option<[Triple; 2]> {
    streamed_extents(cloud.iter().copied())
}

/// Evaluate bounds without collecting selected or disjoint buffers.
pub fn streamed_extents(points: impl IntoIterator<Item = Triple>) -> Option<[Triple; 2]> {
    let mut rows = points.into_iter();
    let mut limits = [finite(rows.next()?)?; 2];
    for p in rows {
        finite(p)?;
        for (k, v) in p.into_iter().enumerate() {
            limits[0][k] = limits[0][k].min(v);
            limits[1][k] = limits[1][k].max(v);
        }
    }
    Some(limits)
}

/// Sphere through the corners of a box. Keep the midpoint relative to
/// the lower corner to preserve rounding for off-origin coordinates.
pub fn box_sphere([low, high]: [Triple; 2]) -> (Triple, f32) {
    let diagonal = V(high) - V(low);
    ((V(low) + diagonal * 0.5).0, diagonal.squared().sqrt() * 0.5)
}

pub fn extent_center(cloud: &[Triple]) -> Option<Triple> {
    let [bottom, top] = extents(cloud)?.map(V);
    Some((bottom * 0.5 + top * 0.5).0)
}

#[derive(Debug)]
pub enum AttachmentError {
    Envelope,
    Corners,
    Contact,
    Dimension,
    Support,
    Attachment,
}

struct BoxSpan {
    low: V,
    high: V,
    size: V,
}

impl BoxSpan {
    fn measure(points: &[Triple]) -> Result<Self, AttachmentError> {
        let [low, high] = extents(points).ok_or(AttachmentError::Envelope)?.map(V);
        let size = high - low;
        if !size.0.iter().all(|&d| d > 0. && d.is_finite()) {
            return Err(AttachmentError::Envelope);
        }
        Ok(Self { low, high, size })
    }

    fn complete(&self, points: &[Triple]) -> bool {
        if points.len() != 8 {
            return false;
        }
        let mut occupied = 0u8;
        for xyz in points {
            let mut slot = 0;
            for (dim, &component) in xyz.iter().enumerate() {
                if component == self.high.0[dim] {
                    slot |= 1 << dim;
                } else if component != self.low.0[dim] {
                    return false;
                }
            }
            occupied |= 1 << slot;
        }
        occupied == u8::MAX
    }

    fn contact(&self, fitting: &Self, fraction: Triple, eps: f32) -> Result<V, AttachmentError> {
        let root = self.low + V(from_fn(|i| self.size.0[i] * fraction[i]));
        let fits = (0..2).all(|i| {
            let interval = fitting.low.0[i]..fitting.high.0[i];
            interval.start >= self.low.0[i] - eps
                && interval.end <= self.high.0[i] + eps
                && interval.start < root.0[i]
                && root.0[i] < interval.end
        });
        if !fits || (self.high.0[2] - fitting.low.0[2]).abs() > eps {
            return Err(AttachmentError::Contact);
        }
        Ok(root)
    }
}

/// Check an X resize about the low face and rigid transport of a second
/// point cloud attached to the positive Z face at fractional coordinates.
/// The measured widths and signed travel use the position buffer's units.
pub fn attached_resize(
    supports: [&[Triple]; 2],
    fittings: [&[Triple]; 2],
    fraction: Triple,
    widths: [f32; 2],
    travel: f32,
    epsilon: f32,
) -> Result<[Triple; 2], AttachmentError> {
    use AttachmentError::*;
    if !epsilon.is_finite()
        || epsilon < 0.
        || !travel.is_finite()
        || fraction[2] != 1.
        || !fraction.iter().all(|f| (0.0..=1.).contains(f))
    {
        return Err(Contact);
    }
    let mut anchors = [[0.; 3]; 2];
    let mut sizes = [0.; 2];
    let mut fixed = [0.; 2];
    for state in 0..2 {
        let base = BoxSpan::measure(supports[state])?;
        if !base.complete(supports[state]) {
            return Err(Corners);
        }
        let accessory = BoxSpan::measure(fittings[state])?;
        anchors[state] = base.contact(&accessory, fraction, epsilon)?.0;
        sizes[state] = base.size.0[0];
        fixed[state] = base.low.0[0];
        if !widths[state].is_finite() || (widths[state] - sizes[state]).abs() > epsilon {
            return Err(Dimension);
        }
    }
    let change = sizes[1] - sizes[0];
    let shift = change * fraction[0];
    let observed = anchors[1][0] - anchors[0][0];
    if change.abs() <= epsilon
        || [fixed[1] - fixed[0], travel - shift, observed - shift]
            .iter()
            .any(|d| d.abs() > epsilon)
    {
        return Err(Dimension);
    }
    let follows = |cloud: [&[Triple]; 2], dx: f32, lock_side: bool| {
        cloud[0].len() == cloud[1].len()
            && cloud[0].iter().zip(cloud[1]).all(|(&p, &q)| {
                let step = if lock_side && p[0] == fixed[0] {
                    0.
                } else {
                    dx
                };
                within(displacement(p, q), [step, 0., 0.], epsilon)
            })
    };
    if !follows(supports, change, true) {
        return Err(Support);
    }
    if !follows(fittings, shift, false) {
        return Err(Attachment);
    }
    Ok(anchors)
}

/// Inward perpendicular from the first side of a planar quadrilateral.
/// The opposing corners must be strictly on the interior side.
pub fn inward_ray(patch: [Triple; 4], extent: f32, tolerance: f32) -> Option<[Triple; 2]> {
    let [p, q, r, s] = patch.map(V);
    let ortho = (r - p).perpendicular(s - q).direction();
    if ortho.squared() < 0.99
        || [q, r, s]
            .iter()
            .any(|&v| ortho.inner(v - p).abs() > tolerance)
    {
        return None;
    }
    let base = (p + q) * 0.5;
    let inward = ortho.perpendicular(q - p).direction();
    let inside = |point: V| inward.inner(point - base) > 0.;
    (inside(r) && inside(s)).then(|| [base.0, (base + inward * extent).0])
}

pub fn mean_segment(segments: &[[Triple; 2]]) -> Option<[Triple; 2]> {
    let n = segments.len();
    if n == 0 {
        return None;
    }
    Some(from_fn(|end| {
        let sum = segments.iter().fold(V::default(), |acc, p| acc + V(p[end]));
        sum.0.map(|x| x / (n as f32))
    }))
}

pub fn agrees_with(packed: Triple, precise: [f64; 3], tolerance: f64) -> bool {
    packed
        .into_iter()
        .zip(precise)
        .all(|(p, q)| (f64::from(p) - q).abs() <= tolerance)
}

pub fn changed_sample(current: Triple, previous: Triple, absolute: f32, relative: f32) -> bool {
    current
        .into_iter()
        .zip(previous)
        .any(|(x, y)| (x - y).abs() > absolute + relative * x.abs())
}

pub fn combined(first: Triple, second: Triple) -> Triple {
    (V(first) + V(second)).0
}
