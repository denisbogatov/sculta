//! Project a continuous mark onto independently owned UV islands.
//! A corner is identified by its polygon and outgoing vertex, never a draw index.
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

type Point = [f64; 2];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Face {
    pub id: String,
    pub vertices: Vec<u32>,
    pub uv: Vec<Point>,
    pub writable: bool,
    /// Optional per-directed-edge attributes, preserved exactly on transfer.
    #[serde(default)]
    pub flags: Vec<u32>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Span {
    pub face: String,
    pub vertices: Vec<u32>,
    /// Convex weights in directed polygon order, retained across atlas moves.
    pub weights: Vec<Vec<f64>>,
    /// Optional full UV width for this part of a cross-chart gesture.
    #[serde(
        default,
        deserialize_with = "supplied",
        skip_serializing_if = "Option::is_none"
    )]
    pub width: Option<f64>,
    /// Optional per-knot pressure and feed. Preserve seam samples under clipping.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub samples: Option<Vec<Sample>>,
}

#[derive(Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Sample {
    pub pressure: f64,
    pub flow: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub binding: String,
    pub expected: String,
    pub resolution: Option<u32>,
    /// Full brush width in normalized atlas units.
    pub width: f64,
    pub faces: Vec<Face>,
    pub spans: Vec<Span>,
}

#[derive(Serialize)]
pub struct Projection {
    pub face: String,
    /// Lower-left mask edges and top-left brush coordinates.
    pub edges: Vec<[f64; 4]>,
    pub path: Vec<Point>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub samples: Option<Vec<Sample>>,
    pub width: f64,
}

fn unit(x: f64) -> bool {
    (0.0..=1.0).contains(&x)
}

fn knot(face: &Face, weights: &[f64]) -> Result<Point, String> {
    if weights.len() != face.uv.len()
        || !weights.iter().copied().all(unit)
        || (weights.iter().sum::<f64>() - 1.).abs() > 1e-10
    {
        return Err("Invalid directed corner weights".into());
    }
    let mut p = [0.; 2];
    for (&w, &[u, v]) in weights.iter().zip(&face.uv) {
        p[0] += w * u;
        p[1] += w * (1. - v);
    }
    Ok(p)
}

// Only neighboring corners in the original polygon define a boundary.
// A diagonal introduced by triangulation does not qualify.
fn on_edge(weights: &[f64], i: usize, j: usize) -> bool {
    (weights[i] + weights[j] - 1.).abs() < 1e-10
}

fn connected(a: &Span, b: &Span) -> bool {
    let n = a.vertices.len();
    let m = b.vertices.len();
    let Some(end) = a.weights.last() else {
        return false;
    };
    let start = &b.weights[0];
    (0..n).any(|i| {
        let j = (i + 1) % n;
        let Some(k) = b.vertices.iter().position(|&v| v == a.vertices[j]) else {
            return false;
        };
        let l = (k + 1) % m;
        b.vertices[l] == a.vertices[i]
            && on_edge(end, i, j)
            && on_edge(start, k, l)
            && (end[i] - start[l]).abs() < 1e-10
            && (end[j] - start[k]).abs() < 1e-10
    })
}

fn outline(face: &Face) -> Result<Vec<[f64; 4]>, String> {
    convex_outline(&face.uv)
}

fn convex_outline(uv: &[Point]) -> Result<Vec<[f64; 4]>, String> {
    let mut edges = Vec::new();
    let mut winding = 0.;
    let n = uv.len();
    for i in 0..n {
        let [x, y] = uv[i];
        let j = (i + 1) % n;
        let [u, v] = uv[j];
        for (k, &[a, b]) in uv.iter().enumerate() {
            if k == i || k == j {
                continue;
            }
            let side = (u - x) * (b - y) - (v - y) * (a - x);
            if winding == 0. {
                winding = side.signum();
            }
            if side * winding <= 1e-12 {
                return Err("Expected a strictly convex UV face".into());
            }
        }
        edges.push([x, y, u, v]);
    }
    Ok(edges)
}

fn bounds(face: &Face) -> [Point; 2] {
    let mut lo = [1_f64; 2];
    let mut hi = [0_f64; 2];
    for p in &face.uv {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    [lo, hi]
}

/// The caller must supply all atlas recipients, including locked recipients.
/// Require separate pixel footprints, even if the two faces share a pigment.
pub fn project(input: Request) -> Result<Vec<Projection>, String> {
    if input.binding.is_empty() || input.binding != input.expected {
        return Err("Stale paint binding".into());
    }
    if !(1..=65536).contains(&input.faces.len()) || !(1..=128).contains(&input.spans.len()) {
        return Err("Expected 1..65536 faces and 1..128 spans".into());
    }
    if !unit(input.width)
        || input.width == 0.
        || input.spans.iter().any(|span| span.weights.is_empty())
    {
        return Err("Invalid brush width".into());
    }
    let faces = index_faces(&input.faces)?;
    project_spans(
        &faces,
        &input.spans,
        input.width,
        clearance(input.resolution)?,
    )
}

type Atlas<'a> = HashMap<&'a String, (&'a Face, [Point; 2])>;

fn index_faces(recipients: &[Face]) -> Result<Atlas<'_>, String> {
    let mut faces = HashMap::new();
    for f in recipients {
        if f.id.is_empty()
            || f.id.len() > 128
            || !(3..=64).contains(&f.vertices.len())
            || f.vertices.len() != f.uv.len()
            || !f.flags.is_empty() && f.flags.len() != f.vertices.len()
            || !f.uv.iter().flatten().copied().all(unit)
            || faces.insert(&f.id, (f, bounds(f))).is_some()
        {
            return Err("Invalid or ambiguous atlas recipient".into());
        }
    }
    Ok(faces)
}

fn triangles(face: &Face) -> impl Iterator<Item = [Point; 3]> + '_ {
    face.uv[1..].windows(2).map(|p| [face.uv[0], p[0], p[1]])
}

fn clearance(size: Option<u32>) -> Result<f64, String> {
    match size {
        Some(0) => Err("Invalid atlas resolution".into()),
        Some(n) => Ok(1. / f64::from(n)),
        None => Err("Supply the effective atlas size".into()),
    }
}

// The fill mask uses half-open polygon edges. Only an uncut, oppositely
// directed edge on this same writable surface can be shared. A coincident
// UV edge alone is never evidence of a shared polygon boundary.
fn fill_neighbors(a: &Face, b: &Face) -> bool {
    b.writable
        && (0..a.vertices.len()).any(|i| {
            let j = (i + 1) % a.vertices.len();
            !a.flags.get(i).is_some_and(|mask| mask & 2 != 0)
                && (0..b.vertices.len()).any(|k| {
                    let l = (k + 1) % b.vertices.len();
                    a.vertices[i] == b.vertices[l]
                        && a.vertices[j] == b.vertices[k]
                        && a.uv[i] == b.uv[l]
                        && a.uv[j] == b.uv[k]
                        && !b.flags.get(k).is_some_and(|mask| mask & 2 != 0)
                })
        })
}

fn project_spans(
    faces: &Atlas<'_>,
    spans: &[Span],
    width: f64,
    clearance: f64,
) -> Result<Vec<Projection>, String> {
    inspect_spans(faces, spans, width, clearance, None)
}

#[derive(Serialize)]
struct Conflict {
    face: String,
    other: String,
    kind: &'static str,
}

fn inspect_spans(
    faces: &Atlas<'_>,
    spans: &[Span],
    width: f64,
    clearance: f64,
    mut conflicts: Option<&mut Vec<Conflict>>,
) -> Result<Vec<Projection>, String> {
    let mut result = Vec::new();
    let mut comparisons = 0;
    let fill = width == 0. && spans.iter().all(|s| s.weights.is_empty());
    let mut checked = HashSet::new();
    let mut samples_used = 0;
    let mut previous_end = None;
    for (index, span) in spans.iter().enumerate() {
        let &(face, [lo, hi]) = faces.get(&span.face).ok_or("Missing paint face")?;
        if !face.writable
            || face.vertices != span.vertices
            || face.vertices.iter().collect::<HashSet<_>>().len() != face.vertices.len()
        {
            return Err("Locked face or stale corner order".into());
        }
        if !span.weights.is_empty() && !(2..=128).contains(&span.weights.len()) {
            return Err("Expected 2..128 knots".into());
        }
        let width = match span.width {
            Some(w) if !span.weights.is_empty() && (0.0001..=1.).contains(&w) => w,
            Some(_) => return Err("Use a span width of 0.0001..1 only on brush paths".into()),
            None => width,
        };
        let mut samples = span.samples.clone();
        let mut first = None;
        let mut final_sample = None;
        if let Some(values) = samples.as_ref() {
            samples_used += values.len();
            if samples_used > 4096
                || values.len() != span.weights.len()
                || values.iter().any(|v| !unit(v.pressure) || !unit(v.flow))
            {
                return Err("Supply one pressure and flow pair per knot (4096 maximum)".into());
            }
            first = values.first().copied();
            final_sample = values.last().copied();
        }
        if index > 0 && previous_end != first {
            return Err(format!(
                "Keep brush pressure and flow continuous across the seam between spans {index} and {} in traversal order.",
                index + 1
            ));
        }
        previous_end = final_sample;
        let edges = outline(face)?;
        if checked.insert(&face.id) {
            for &(other, [a, b]) in faces.values() {
                if face.id == other.id
                    || (0..2).any(|k| a[k] - hi[k] > clearance || lo[k] - b[k] > clearance)
                {
                    continue;
                }
                // Validate the fan before making any claim about ownership.
                outline(other)?;
                let adjacent = fill && fill_neighbors(face, other);
                let mut kind = None;
                'pair: for left in triangles(face) {
                    for right in triangles(other) {
                        comparisons += 1;
                        if comparisons > 1_000_000 {
                            return Err("Reduce crowded atlas regions before painting".into());
                        }
                        use crate::uv::layout::{triangle_contact, Contact};
                        match triangle_contact(left, right)? {
                            Contact::Touch if adjacent => (),
                            Contact::Gap(d) if d.is_finite() && d > clearance => (),
                            Contact::Overlap => {
                                kind = Some("overlap");
                                break 'pair;
                            }
                            _ => kind = Some("clearance"),
                        }
                    }
                }
                if let Some(kind) = kind {
                    if let Some(rows) = conflicts.as_deref_mut() {
                        if rows.len() >= 16384 {
                            return Err("Too many shared UV addresses to preview safely".into());
                        }
                        rows.push(Conflict {
                            face: face.id.clone(),
                            other: other.id.clone(),
                            kind,
                        });
                    } else if kind == "overlap" {
                        return Err(format!(
                            "FACE {} overlaps another UV face. Separate the UVs before painting.",
                            face.id.escape_debug()
                        ));
                    } else {
                        return Err(format!(
                            "Leave more than one texel between FACE {} and other UV faces.",
                            face.id.escape_debug()
                        ));
                    }
                }
            }
        }
        // A whole-face pass owns the same isolated outline as a mark.
        if span.weights.is_empty() {
            result.push(Projection {
                width,
                face: face.id.clone(),
                edges,
                samples: None,
                path: Vec::new(),
            });
            continue;
        }
        let mut path = span
            .weights
            .iter()
            .map(|w| knot(face, w))
            .collect::<Result<Vec<_>, _>>()?;
        if path
            .windows(2)
            .any(|p| (p[0][0] - p[1][0]).hypot(p[0][1] - p[1][1]) <= 1e-12)
        {
            return Err("Collapsed paint segment".into());
        }
        if index > 0 && !connected(&spans[index - 1], span) {
            return Err(format!(
                "Spans {index} and {} in traversal order must meet at the same directed seam crossing.",
                index + 1
            ));
        }
        // Keep the brush tip taper outside shared edges. Only the matching
        // face mask is composited, so the extension cannot paint another chart.
        let last = path.len() - 1;
        let start = path[0];
        let end = path[last];
        let extend = |p: Point, q: Point| {
            let dx = p[0] - q[0];
            let dy = p[1] - q[1];
            let scale = width / dx.hypot(dy);
            [p[0] + dx * scale, p[1] + dy * scale]
        };
        let before = extend(start, path[1]);
        let after = extend(end, path[last - 1]);
        if index > 0 {
            if let Some(values) = samples.as_mut() {
                values.insert(0, values[0]);
                path.insert(0, before);
            } else {
                path[0] = before;
            }
        }
        if index + 1 < spans.len() {
            if let Some(values) = samples.as_mut() {
                values.push(values[values.len() - 1]);
                path.push(after);
            } else {
                path[last] = after;
            }
        }
        if !path.iter().flatten().all(|v| (-1.0..=2.0).contains(v)) {
            return Err("Brush path exceeds the supported atlas range".into());
        }
        result.push(Projection {
            width,
            face: face.id.clone(),
            edges,
            samples,
            path,
        });
    }
    Ok(result)
}

/// A layer is one editable brush gesture, potentially crossing multiple charts.
// Omitting an optional control selects the default. An explicit null must
// never widen a local stroke to a face or turn an eraser into a paint brush.
fn supplied<'de, D, T>(value: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(value).map(Some)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    #[serde(default)]
    pub hidden: bool,
    /// Traverse the original gesture backwards without moving its pressure knots.
    #[serde(default)]
    pub reverse: bool,
    pub id: String,
    pub spans: Vec<Span>,
    #[serde(default)]
    pub width: f64,
    pub fill: Option<Fill>,
    /// Convex local mask in the same directed surface coordinates as a stroke.
    #[serde(default, deserialize_with = "supplied")]
    pub clip: Option<Vec<Vec<f64>>>,
    #[serde(default, deserialize_with = "supplied")]
    pub edge_band: Option<EdgeBand>,
    /// Target coverage for the entire filled region, independent of RGB opacity.
    pub alpha: Option<f64>,
    pub pigment: String,
    #[serde(default, deserialize_with = "supplied")]
    pub mirror: Option<Mirror>,
    #[serde(default = "full")]
    pub pressure: f64,
    #[serde(default = "full")]
    pub flow: f64,
    pub opacity: f64,
    #[serde(default)]
    pub seed: u16,
    #[serde(default, deserialize_with = "supplied")]
    pub brush: Option<Brush>,
}

/// A linked gesture emits both sides. A detached gesture emits only its
/// reflected side, with its own immutable input knots and brush settings.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Mirror {
    pub axis: usize,
    pub plane: f64,
    pub targets: Vec<String>,
    pub linked: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScopeRequest {
    binding: String,
    expected: String,
    resolution: u32,
    faces: Vec<Face>,
    spans: Vec<Span>,
    width: f64,
    scope: Option<Symmetry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Symmetry {
    axis: usize,
    plane: f64,
    points: Vec<[f64; 3]>,
}

#[derive(Serialize)]
pub struct PaintScope {
    source: Vec<Projection>,
    reflected: Vec<Projection>,
    mirror: Option<Mirror>,
    conflicts: Vec<Conflict>,
}

impl Symmetry {
    fn targets(&self, spans: &[Span], faces: &[Face]) -> Result<Mirror, String> {
        let position = |v: &u32| {
            self.points
                .get(*v as usize)
                .copied()
                .map(Vec3::from_array)
                .ok_or("Missing mirror point")
        };
        let mut targets = Vec::new();
        let mut budget = 1_000_000usize;
        for span in spans {
            let origin = span
                .vertices
                .iter()
                .map(position)
                .collect::<Result<Vec<_>, _>>()?;
            let reflected = crate::spatial::reflected_points(&origin, self.axis, self.plane)?;
            let mut found = None;
            for candidate in faces.iter().filter(|f| f.vertices.len() == origin.len()) {
                budget = budget
                    .checked_sub(origin.len())
                    .ok_or("Reduce mirror search complexity")?;
                if !reflected.contains(&position(&candidate.vertices[0])?) {
                    continue;
                }
                let dest = candidate
                    .vertices
                    .iter()
                    .map(position)
                    .collect::<Result<Vec<_>, _>>()?;
                if reflected_offset(&reflected, &dest)?.is_some()
                    && found.replace(candidate).is_some()
                {
                    return Err(format!("FACE {} has multiple reflected targets", span.face));
                }
            }
            let target =
                found.ok_or_else(|| format!("FACE {} has no exact reflected target", span.face))?;
            if !target.writable {
                return Err(format!("Reflected FACE {} is protected", target.id));
            }
            targets.push(target.id.clone());
        }
        Ok(Mirror {
            axis: self.axis,
            plane: self.plane,
            targets,
            linked: true,
        })
    }
}

/// Read-only projection. A conflict list is never a grant to compose a layer.
pub fn paint_scope(input: ScopeRequest) -> Result<PaintScope, String> {
    if input.binding.is_empty() || input.binding != input.expected {
        return Err("Stale paint binding".into());
    }
    let fill = input.spans.iter().all(|s| s.weights.is_empty());
    if !(1..=65536).contains(&input.faces.len())
        || !(1..=128).contains(&input.spans.len())
        || (fill && (input.scope.is_some() || input.width != 0.))
        || (!fill
            && (!unit(input.width)
                || input.width == 0.
                || input.spans.iter().any(|s| s.weights.is_empty())))
    {
        return Err("Invalid paint scope".into());
    }
    let faces = index_faces(&input.faces)?;
    let gap = clearance(Some(input.resolution))?;
    let mut conflicts = Vec::new();
    let source = inspect_spans(&faces, &input.spans, input.width, gap, Some(&mut conflicts))?;
    let mut reflected = Vec::new();
    let mut mirror = None;
    if let Some(symmetry) = input.scope {
        let pair = symmetry.targets(&input.spans, &input.faces)?;
        let copy = reflected_spans(&pair, &symmetry.points, &faces, &input.spans, None)?;
        reflected = inspect_spans(&faces, &copy, input.width, gap, Some(&mut conflicts))?;
        if !source
            .iter()
            .zip(&reflected)
            .all(|(a, b)| a.face == b.face && a.path == b.path)
        {
            mirror = Some(pair);
        }
    }
    conflicts.sort_by(|a, b| (&a.face, &a.other).cmp(&(&b.face, &b.other)));
    conflicts.dedup_by(|a, b| a.face == b.face && a.other == b.other);
    Ok(PaintScope {
        source,
        reflected,
        mirror,
        conflicts,
    })
}

/// A surface-relative strip bounded by the two edges adjoining a directed edge.
/// Fraction refers to each adjoining side, not a constant distance in metres.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EdgeBand {
    edge: [u32; 2],
    fraction: f64,
}

impl EdgeBand {
    fn contour(&self, face: &Face) -> Result<Vec<Vec<f64>>, String> {
        let n = face.vertices.len();
        let start = (0..n)
            .find(|&i| [face.vertices[i], face.vertices[(i + 1) % n]] == self.edge)
            .ok_or("Choose two consecutive vertices in the face's directed order")?;
        if !(self.fraction > 0. && self.fraction < 1.) {
            return Err("Choose an edge band fraction strictly between zero and one".into());
        }
        let end = (start + 1) % n;
        let mut ring = vec![vec![0.; n]; 4];
        ring[0][start] = 1.;
        ring[1][end] = 1.;
        ring[2][end] = 1. - self.fraction;
        ring[2][(end + 1) % n] = self.fraction;
        ring[3][start] = 1. - self.fraction;
        ring[3][(start + n - 1) % n] = self.fraction;
        Ok(ring)
    }
}

fn clip_projection(
    faces: &Atlas<'_>,
    spans: &mut [Projection],
    clip: &[Vec<f64>],
) -> Result<(), String> {
    if spans.len() != 1 || !(3..=64).contains(&clip.len()) {
        return Err("Clip one source face with 3..64 convex corners".into());
    }
    // Project only after the face and its directed corners passed ownership checks.
    let face = faces[&spans[0].face].0;
    let ring = clip
        .iter()
        .map(|weights| {
            let [u, y] = knot(face, weights)?;
            Ok::<_, String>([u, 1. - y])
        })
        .collect::<Result<Vec<_>, _>>()?;
    spans[0].edges =
        convex_outline(&ring).map_err(|_| "Use a strictly convex local mask in perimeter order")?;
    Ok(())
}

// Reflection reverses winding. Require exactly one directed match.
fn reflected_offset(reflected: &[Vec3], dest: &[Vec3]) -> Result<Option<usize>, String> {
    let n = reflected.len();
    let mut offsets = (0..n).filter(|&k| (0..n).all(|i| reflected[(k + n - i) % n] == dest[i]));
    let first = offsets.next();
    if offsets.next().is_some() {
        return Err("Ambiguous reflected corners".into());
    }
    Ok(first)
}

fn reflected_spans(
    mirror: &Mirror,
    points: &[[f64; 3]],
    faces: &Atlas<'_>,
    spans: &[Span],
    mut clip: Option<&mut [Vec<f64>]>,
) -> Result<Vec<Span>, String> {
    if mirror.targets.len() != spans.len() {
        return Err("Supply one reflected face per span".into());
    }
    let position = |v: &u32| {
        points
            .get(*v as usize)
            .copied()
            .map(Vec3::from_array)
            .ok_or("Missing mirror point")
    };
    let mut result = Vec::new();
    for (span, id) in spans.iter().zip(&mirror.targets) {
        let target = faces.get(id).ok_or("Missing reflected face")?.0;
        let n = span.vertices.len();
        if !target.writable || target.vertices.len() != n {
            return Err("Choose a writable reflected face with matching corners".into());
        }
        let source = span
            .vertices
            .iter()
            .map(position)
            .collect::<Result<Vec<_>, _>>()?;
        let reflected = crate::spatial::reflected_points(&source, mirror.axis, mirror.plane)?;
        let dest = target
            .vertices
            .iter()
            .map(position)
            .collect::<Result<Vec<_>, _>>()?;
        let k = reflected_offset(&reflected, &dest)?
            .ok_or("Face is not an exact directed reflection")?;
        let reflect = |w: &Vec<f64>| (0..n).map(|i| w[(k + n - i) % n]).collect();
        let weights = span.weights.iter().map(reflect).collect();
        // The source clip has already passed knot validation. Its perimeter
        // follows the same reversed corner correspondence as the brush path.
        if let Some(ring) = clip.as_deref_mut() {
            for w in ring {
                *w = reflect(w);
            }
        }
        result.push(Span {
            face: id.clone(),
            vertices: target.vertices.clone(),
            weights,
            width: span.width,
            samples: span.samples.clone(),
        });
    }
    Ok(result)
}

fn full() -> f64 {
    1.
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Fill {
    Solid,
    AtlasRamp { to: String, angle: f64 },
    FaceRamp { to: String, anchors: [Vec<f64>; 2] },
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Field {
    Solid,
    AtlasRamp {
        end: [f64; 3],
        angle: f64,
    },
    FaceRamp {
        end: [f64; 3],
        angle: f64,
        stops: [f64; 2],
    },
}

// The gradient node projects the unit tile onto its direction and normalizes
// by the projected tile width. Recompute the stops from the saved corners.
fn face_ramp(face: &Face, anchors: [Vec<f64>; 2], end: [f64; 3]) -> Result<Field, String> {
    let [x, y] = knot(face, &anchors[0])?;
    let [u, v] = knot(face, &anchors[1])?;
    let (dx, dy) = (u - x, y - v);
    let extent = dx.abs() + dy.abs();
    if extent < 1e-5 || !end.into_iter().all(unit) {
        return Err("Choose distinct face ramp anchors and a valid end color".into());
    }
    let position =
        |a: f64, b: f64| (0.5 + ((a - 0.5) * dx + (0.5 - b) * dy) / extent).clamp(0., 1.);
    Ok(Field::FaceRamp {
        end,
        angle: dy.atan2(dx).to_degrees(),
        stops: [position(x, y), position(u, v)],
    })
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Tip {
    Split,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Brush {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tip: Option<Tip>,
    /// Stamp spacing scale relative to the selected brush profile.
    pub spacing: f64,
    pub dry: f64,
    pub grain: u16,
    #[serde(default)]
    pub erase: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Finish {
    pub binding: String,
    pub expected: String,
    pub resolution: Option<u32>,
    pub faces: Vec<Face>,
    pub palette: HashMap<String, [f64; 3]>,
    pub layers: Vec<LayerEntry>,
    pub points: Option<Vec<[f64; 3]>>,
    pub transfer: Option<Transfer>,
}

/// A UV-only transfer never guesses a correspondence by proximity. Both
/// snapshots must share the same ordered vertex identities and regions.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Transfer {
    pub binding: String,
    pub expected: String,
    pub before: Vec<[f64; 3]>,
    pub after: Vec<[f64; 3]>,
    pub faces: Vec<Face>,
    pub old_regions: Vec<(String, u32)>,
    pub new_regions: Vec<(String, u32)>,
}

fn require_ancestry(old: &Transfer, current: &[Face], layers: &[Layer]) -> Result<(), String> {
    if old.binding.is_empty() || old.binding != old.expected {
        return Err("Stale source finish".into());
    }
    if old.before != old.after
        || old.before.iter().flatten().any(|x| !x.is_finite())
        || old.old_regions.len() != current.len()
        || old.old_regions != old.new_regions
        || old.faces.len() != current.len()
    {
        return Err("Geometry or region ownership changed. Use a layout with the original geometry, roles and slots".into());
    }
    index_faces(&old.faces)?;
    // A cut signature can survive a collapsed source island. Check only
    // the original footprints, including hidden marks and their reflections.
    let mut addressed = HashSet::<&String>::new();
    for layer in layers {
        addressed.extend(layer.spans.iter().map(|span| &span.face));
        if let Some(mirror) = &layer.mirror {
            // reflected_spans rejects mismatched counts. Bound this set by the span budget.
            addressed.extend(mirror.targets.iter().take(layer.spans.len()));
        }
    }
    for (a, b) in old.faces.iter().zip(current) {
        if a.id != b.id
            || a.vertices != b.vertices
            || a.writable != b.writable
            || a.flags != b.flags
            || a.vertices.iter().any(|&v| v as usize >= old.before.len())
        {
            return Err("Directed corner ancestry changed. Use a layout with the original face IDs, ordered vertex IDs, edge flags and writable faces".into());
        }
        if addressed.contains(&a.id) {
            outline(a).map_err(|_| format!("Invalid source UV outline on face {}", a.id))?;
        }
    }
    // Face IDs and ordered loops have already been matched above. Use
    // the same local bijection for both snapshots, never a draw index.
    let ids: Vec<_> = (0..current.len() as u64).collect();
    let rings: Vec<Vec<_>> = current
        .iter()
        .map(|f| f.vertices.iter().copied().map(u64::from).collect())
        .collect();
    let signature = |rows: &[Face]| {
        let mut uv = Vec::new();
        let mut seams = Vec::new();
        for f in rows {
            for (i, p) in f.uv.iter().enumerate() {
                uv.push(p.map(|x| x as f32));
                seams.push(f.flags.get(i).is_some_and(|mask| mask & 2 != 0));
            }
        }
        let effective = crate::uv::layout::cut_signature(&uv, &seams, &ids, &rings)?;
        // A stored seam can hide a new physical split or weld under the same mark.
        let physical = if seams.contains(&true) {
            seams.fill(false);
            Some(crate::uv::layout::cut_signature(&uv, &seams, &ids, &rings)?)
        } else {
            None
        };
        Ok::<_, String>((effective, physical))
    };
    if signature(&old.faces)? != signature(current)? {
        return Err("UV cuts changed. Use a layout with the original seams and UV connectivity".into());
    }
    Ok(())
}

#[derive(Serialize)]
pub struct Pass {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fill: Option<Field>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f64>,
    pub id: String,
    pub ink: [f64; 3],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub brush: Option<Brush>,
    pub seed: u16,
    /// Never randomize the position of a surface address with the brush seed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub jitter: Option<Point>,
    pub pressure: f64,
    pub flow: f64,
    pub opacity: f64,
    pub spans: Vec<Projection>,
}

#[derive(Deserialize)]
#[serde(untagged)]
pub enum LayerEntry {
    Layer(Box<Layer>),
    Group(LayerGroup),
}

/// One level of ordered strokes. The multiplier acts on individual marks
/// before compositing, leaving explicit face coverage independent.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayerGroup {
    pub group: String,
    #[serde(default)]
    pub hidden: bool,
    #[serde(default = "full")]
    pub strength: f64,
    pub members: Vec<Layer>,
}

fn claim_id(ids: &mut HashSet<String>, id: &str) -> Result<(), String> {
    if id.is_empty()
        || id.len() > 64
        || !id
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
        || !ids.insert(id.to_owned())
    {
        return Err("Expected unique lowercase layer and group identifiers".into());
    }
    Ok(())
}

fn ordered_layers(entries: Vec<LayerEntry>) -> Result<Vec<Layer>, String> {
    let mut ids = HashSet::new();
    let mut layers = Vec::new();
    for entry in entries {
        match entry {
            LayerEntry::Layer(layer) => layers.push(*layer),
            LayerEntry::Group(group) => {
                claim_id(&mut ids, &group.group)?;
                if group.members.is_empty() || !unit(group.strength) {
                    return Err("Supply group members and strength in 0..1".into());
                }
                for mut layer in group.members {
                    if !unit(layer.opacity) {
                        return Err("Invalid group member opacity".into());
                    }
                    layer.opacity *= group.strength;
                    layer.hidden |= group.hidden;
                    layers.push(layer);
                }
            }
        }
        if layers.len() > 128 {
            return Err("At most 128 layers including hidden group members".into());
        }
    }
    for layer in &layers {
        claim_id(&mut ids, &layer.id)?;
    }
    Ok(layers)
}

/// Resolve all dependencies before returning any passes. Layer order is paint order.
pub fn compose(finish: Finish) -> Result<Vec<Pass>, String> {
    if finish.binding.is_empty() || finish.binding != finish.expected {
        return Err("Stale paint binding".into());
    }
    let layers = ordered_layers(finish.layers)?;
    let mut total_spans = 0;
    let mut total_samples = 0;
    for layer in &layers {
        let copies = if layer.mirror.as_ref().is_some_and(|m| m.linked) {
            2
        } else {
            1
        };
        total_spans += copies * layer.spans.len();
        total_samples += copies
            * layer
                .spans
                .iter()
                .filter_map(|s| s.samples.as_ref())
                .map(Vec::len)
                .sum::<usize>();
    }
    if !(1..=65536).contains(&finish.faces.len())
        || !(1..=128).contains(&layers.len())
        || total_spans > 128
    {
        return Err("Expected 1..65536 faces and up to 128 total spans".into());
    }
    if total_samples > 4096 {
        return Err("At most 4096 pressure samples per finish".into());
    }
    if let Some(old) = &finish.transfer {
        require_ancestry(old, &finish.faces, &layers)?;
        // Reflections must use the same geometry that passed transfer validation.
        if layers.iter().any(|layer| layer.mirror.is_some())
            && finish
                .points
                .as_ref()
                .is_some_and(|points| points != &old.after)
        {
            return Err("Reflected paint points differ from the transfer geometry".into());
        }
    }
    let faces = index_faces(&finish.faces)?;
    let mut passes = Vec::new();
    for mut layer in layers {
        if layer.reverse {
            if let Some(fill) = &layer.fill {
                let hint = match fill {
                    Fill::FaceRamp { .. } => "Swap the two face ramp anchors instead.",
                    Fill::AtlasRamp { .. } => "Change the atlas ramp angle instead.",
                    Fill::Solid => "A solid fill has no direction.",
                };
                return Err(format!("Remove reverse from layer {}. {hint}", layer.id));
            }
            layer.spans.reverse();
            for span in &mut layer.spans {
                span.weights.reverse();
                if let Some(samples) = &mut span.samples {
                    samples.reverse();
                }
            }
            if let Some(mirror) = &mut layer.mirror {
                mirror.targets.reverse();
            }
        }
        let ink = *finish
            .palette
            .get(&layer.pigment)
            .ok_or("Unknown paint pigment")?;
        let fill = match layer.fill {
            Some(Fill::Solid) => Some(Field::Solid),
            Some(Fill::FaceRamp { to, anchors }) => {
                let [span] = layer.spans.as_slice() else {
                    return Err("Select one face for a local ramp".into());
                };
                let (face, _) = faces.get(&span.face).ok_or("Missing paint face")?;
                let end = *finish.palette.get(&to).ok_or("Unknown ramp pigment")?;
                Some(face_ramp(face, anchors, end)?)
            }
            Some(Fill::AtlasRamp { to, angle }) => {
                let end = *finish.palette.get(&to).ok_or("Unknown ramp pigment")?;
                if !end.into_iter().all(unit) || !(-180.0..=180.0).contains(&angle) {
                    return Err("Invalid atlas ramp".into());
                }
                Some(Field::AtlasRamp { end, angle })
            }
            None => None,
        };
        if layer.alpha.is_some_and(|a| fill.is_none() || !unit(a)) {
            return Err("Alpha requires a complete face fill and a value in 0..1".into());
        }
        if fill.is_some() {
            let mut selected = HashSet::new();
            if layer.brush.is_some()
                || layer.width != 0.
                || layer.pressure != 1.
                || layer.flow != 1.
                || layer.seed != 0
                || layer.spans.iter().any(|s| {
                    !selected.insert(&s.face) || !s.weights.is_empty() || s.samples.is_some()
                })
            {
                return Err(
                    "Select distinct complete faces without brush controls for a fill".into(),
                );
            }
        } else if !(0.0001..=1.).contains(&layer.width)
            || layer.spans.iter().any(|s| s.weights.is_empty())
        {
            return Err("A brush requires a positive width and directed samples".into());
        }
        if layer.spans.is_empty()
            || !ink
                .into_iter()
                .chain([layer.flow, layer.opacity, layer.pressure])
                .all(unit)
        {
            return Err("Invalid paint layer parameters".into());
        }
        if let Some(brush) = &layer.brush {
            if !(0.01..=8.).contains(&brush.spacing) || !unit(brush.dry) || brush.grain > 4095 {
                return Err("Invalid brush spacing, dryness or grain".into());
            }
        }
        // Erase uses the same tip coverage as painting. Its scalar coverage
        // selects the immutable canvas beneath every earlier pass.
        let erase = layer.brush.as_ref().is_some_and(|b| b.erase);
        let project = |spans: &[Span]| {
            project_spans(&faces, spans, layer.width, clearance(finish.resolution)?)
        };
        let mut spans = project(&layer.spans)?;
        let mut clip = layer.clip;
        if let Some(band) = layer.edge_band {
            if spans.len() != 1 || clip.is_some() {
                return Err("Use an edge band on one source face without another clip".into());
            }
            clip = Some(band.contour(faces[&spans[0].face].0)?);
        }
        if let Some(ring) = &clip {
            clip_projection(&faces, &mut spans, ring)?;
        }
        if let Some(mirror) = &layer.mirror {
            if fill.is_some() {
                return Err("Select whole faces directly for a fill".into());
            }
            let points = finish
                .points
                .as_deref()
                .ok_or("Supply model points for reflection")?;
            let copy = reflected_spans(mirror, points, &faces, &layer.spans, clip.as_deref_mut())?;
            let mut other = project(&copy)?;
            if let Some(ring) = &clip {
                clip_projection(&faces, &mut other, ring)?;
            }
            if mirror.linked {
                if spans
                    .iter()
                    .zip(&other)
                    .all(|(a, b)| a.face == b.face && a.path == b.path)
                {
                    if clip.is_some() {
                        return Err("The mirrored path coincides with the source. For the reflected mask only, \
                            set mirror.linked to false. For both masks, remove mirror from the original \
                            and set mirror.linked to false on a copy with a new layer ID.".into());
                    }
                    return Err("A mark on the mirror plane needs only one pass".into());
                }
                spans.extend(other);
            } else {
                spans = other;
            }
        }
        // Visibility must never bypass surface permissions or stale-address checks.
        if layer.hidden {
            continue;
        }
        // Match the native brush's minimum arc length for straight knots.
        // Only emitted paths reach the brush, after seam extension and reflection.
        for span in &spans {
            for pair in span.path.windows(2) {
                let [[x, y], [u, v]] = [pair[0], pair[1]];
                if (u - x).hypot(v - y) < 1e-6 {
                    return Err(format!(
                        "Layer {} on face {} has adjacent knots closer than 0.000001 UV. Move them apart or remove one",
                        layer.id, span.face
                    ));
                }
            }
        }
        passes.push(Pass {
            fill,
            alpha: layer.alpha,
            spans,
            id: layer.id,
            ink: if erase { [1.; 3] } else { ink },
            brush: layer.brush,
            seed: layer.seed,
            jitter: (layer.seed != 17).then_some([0.; 2]),
            pressure: layer.pressure,
            flow: layer.flow,
            opacity: layer.opacity,
        });
    }
    Ok(passes)
}

use crate::math::Vec3;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ray {
    pub origin: [f64; 3],
    pub direction: [f64; 3],
    pub far: f64,
    /// Face in the bound operand. Never narrow the visibility query to this face.
    #[serde(default, deserialize_with = "supplied")]
    pub expected_face: Option<String>,
    /// Ordered operand points of the transient display triangle, never a saved diagonal.
    #[serde(default, deserialize_with = "supplied")]
    pub expected_triangle: Option<[u32; 3]>,
    #[serde(default, deserialize_with = "supplied")]
    pub sample: Option<Sample>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Trace {
    pub binding: String,
    pub expected: String,
    pub points: Vec<[f64; 3]>,
    pub faces: Vec<Face>,
    pub rays: Vec<Ray>,
}

struct Pick {
    polygon: usize,
    point: Vec3,
    weights: Vec<f64>,
}

struct Crossing {
    exit: Vec<f64>,
    entry: Vec<f64>,
    point: Vec3,
    fraction: f64,
}

// Unfold two planar panels around their common directed edge. A crossing
// outside the segment needs more surface picks, never an extrapolated mark.
fn crossing(mesh: &crate::PolyMesh, a: &Pick, b: &Pick) -> Result<Crossing, String> {
    let left = &mesh.faces[a.polygon].verts;
    let right = &mesh.faces[b.polygon].verts;
    let mut shared = None;
    for i in 0..left.len() {
        let j = (i + 1) % left.len();
        if let Some(k) = right.iter().position(|&id| id == left[j]) {
            let l = (k + 1) % right.len();
            if right[l] == left[i] && shared.replace((i, j, k, l)).is_some() {
                return Err("Ambiguous shared boundary".into());
            }
        }
    }
    let (i, j, k, l) = shared.ok_or("Sample every connected panel along the stroke")?;
    let origin = mesh.verts[left[i]];
    let edge = mesh.verts[left[j]] - origin;
    let length = edge.len();
    let axis = edge / length;
    let local = |v: Vec3| ((v - origin).dot(axis), (v - origin).cross(axis).len());
    let (x, h) = local(a.point);
    let (y, d) = local(b.point);
    if h <= 1e-12 || d <= 1e-12 {
        return Err("Pick inside each panel beside the seam".into());
    }
    let t = (x * d + y * h) / ((h + d) * length);
    if !(0. < t && t < 1.) {
        return Err("Stroke misses the shared edge interior".into());
    }
    let mut u = vec![0.; left.len()];
    let mut v = vec![0.; right.len()];
    u[i] = 1. - t;
    u[j] = t;
    v[k] = t;
    v[l] = 1. - t;
    Ok(Crossing {
        exit: u,
        entry: v,
        point: origin + edge * t,
        // Across the unfolded panels both subsegments make the same
        // angle to the edge, so their lengths are proportional to h and d.
        fraction: h / (h + d),
    })
}

/// Cast against all panels before checking authorization. Back-facing and
/// protected first hits block the entire gesture, including panels behind them.
/// Return only directed polygon data so replay never needs the camera.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AtlasTrace {
    pub binding: String,
    pub expected: String,
    pub points: Vec<[f64; 3]>,
    pub faces: Vec<Face>,
    pub face: String,
    pub atlas: Vec<Point>,
}

/// Convert bottom-left UV samples to durable directed corners. Use the actual
/// panel triangulation so an atlas correction agrees with a 3D surface pick.
pub fn atlas_picks(input: AtlasTrace) -> Result<Vec<Span>, String> {
    if !(1..=128).contains(&input.atlas.len()) || !input.atlas.iter().flatten().copied().all(unit) {
        return Err("Supply 1..128 normalized UV samples".into());
    }
    let rays = input
        .atlas
        .into_iter()
        .map(|[u, v]| Ray {
            origin: [u, v, 1.],
            direction: [0., 0., -1.],
            far: 2.,
            expected_face: None,
            expected_triangle: None,
            sample: None,
        })
        .collect();
    trace_surface(
        Trace {
            binding: input.binding,
            expected: input.expected,
            points: input.points,
            faces: input.faces,
            rays,
        },
        Some(&input.face),
    )
}

pub fn atlas_trace(input: AtlasTrace) -> Result<Vec<Span>, String> {
    if input.atlas.len() < 2 {
        return Err("Supply at least two UV samples for a mark".into());
    }
    atlas_picks(input)
}

// Coordinates in the frozen orthographic paint view, before camera navigation.
// The caller passes these knots through the same visibility trace as a brush.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stencil {
    motif: String,
    version: u32,
    anchor: Point,
    x: f64,
    y: f64,
    rotation: f64,
    scale: f64,
}

pub fn stencil_path(mark: Stencil) -> Result<Vec<Point>, String> {
    if mark.motif != "stripe" || mark.version != 1 {
        return Err("Unsupported procedural paint motif".into());
    }
    if !mark.anchor.iter().all(|v| (-1.0..=1.0).contains(v))
        || !(-100.0..=100.0).contains(&mark.x)
        || !(-100.0..=100.0).contains(&mark.y)
        || !(-360.0..=360.0).contains(&mark.rotation)
        || !(1.0..=1000.0).contains(&mark.scale)
    {
        return Err("Invalid stencil placement".into());
    }
    // At 100% a stripe spans one quarter of the model diagonal. Keep an
    // even interval count so the center is a visibility sample as well.
    let (sin, cos) = mark.rotation.to_radians().sin_cos();
    let x = mark.anchor[0] + mark.x / 100.0;
    let y = mark.anchor[1] + mark.y / 100.0;
    let half = mark.scale / 800.0;
    let mut path = Vec::with_capacity(65);
    for i in 0..=64 {
        let t = (f64::from(i) / 32.0 - 1.0) * half;
        let point = [x + t * cos, y + t * sin];
        if !point.iter().all(|v| (-1.0..=1.0).contains(v)) {
            return Err("Move the stripe inside the projection frame".into());
        }
        path.push(point);
    }
    Ok(path)
}

pub fn trace(input: Trace) -> Result<Vec<Span>, String> {
    trace_surface(input, None)
}

// A foreground panel can hide part of a stroke even when both endpoint
// rays are clear. A strict separating direction must be positive on every
// difference of a sight hull vertex and a triangle vertex. corner_separator
// negates the second set, so supply those differences in reverse order.
fn visible_past(sweep: [Vec3; 5], tri: [Vec3; 3], eps: f64) -> bool {
    let relative = tri.map(|v| sweep[0] - v);
    let mut reversed = [Vec3::ZERO; 12];
    for (row, point) in reversed.chunks_exact_mut(3).zip(&sweep[1..]) {
        row.copy_from_slice(&tri.map(|v| v - *point));
    }
    crate::spatial::corner_separator(&relative, &reversed, eps).is_some()
}

fn trace_surface(input: Trace, atlas_face: Option<&str>) -> Result<Vec<Span>, String> {
    use crate::features::{RayRange, SurfaceRays};
    use crate::spatial::closest_barycentric_on_tri;
    if input.binding.is_empty() || input.binding != input.expected {
        return Err("Stale paint binding".into());
    }
    let qualified = input
        .rays
        .first()
        .is_some_and(|r| r.expected_face.is_some());
    let minimum = if atlas_face.is_some() || qualified {
        1
    } else {
        2
    };
    if !(minimum..=128).contains(&input.rays.len()) || !(1..=65536).contains(&input.faces.len()) {
        return Err(format!(
            "Expected {minimum}..128 ray samples on a bounded surface"
        ));
    }
    let sampled = input.rays[0].sample.is_some();
    let displayed = input.rays[0].expected_triangle.is_some();
    for ray in &input.rays {
        if ray.expected_triangle.is_some() != displayed || displayed && !qualified {
            return Err("Supply a face and display triangle on every verified view ray".into());
        }
        if ray.expected_face.is_some() != qualified {
            return Err("Supply the expected face on every ray or omit it on all rays".into());
        }
        if ray.sample.is_some() != sampled
            || ray
                .sample
                .is_some_and(|s| !unit(s.pressure) || !unit(s.flow))
        {
            return Err("Supply pressure and flow in 0..1 on every ray or omit all samples".into());
        }
    }
    index_faces(&input.faces)?;
    if let Some(id) = atlas_face {
        let target = input
            .faces
            .iter()
            .find(|f| f.id == id && f.writable)
            .ok_or("Select one writable atlas face")?;
        outline(target)?;
    }
    let mut mesh = crate::PolyMesh::new();
    mesh.verts = input.points.into_iter().map(Vec3::from_array).collect();
    let mut corners = Vec::new();
    let mut triangles = Vec::new();
    for (fi, f) in input.faces.iter().enumerate() {
        if f.vertices.iter().any(|&v| v as usize >= mesh.verts.len())
            || f.vertices.iter().collect::<HashSet<_>>().len() != f.vertices.len()
        {
            return Err("Invalid panel vertices".into());
        }
        let verts: Vec<_> = f.vertices.iter().map(|&v| v as usize).collect();
        mesh.faces.push(crate::Face::new(verts, fi as u64, 0));
    }
    // SurfaceRays breaks exact distance ties by triangle order. A locked
    // surface must win a shared edge even when its polygon ID comes later.
    // Keep mesh and corner addresses in their original order.
    let panels = input.faces.iter().enumerate();
    let protected = panels.clone().filter(|(_, f)| !f.writable);
    for (fi, f) in protected.chain(panels.filter(|(_, f)| f.writable)) {
        if atlas_face.is_some_and(|id| id != f.id) {
            continue;
        }
        let cuts = mesh.triangulate_face_corners(fi);
        if cuts.len() + 2 != f.vertices.len() {
            return Err("Incomplete panel triangulation".into());
        }
        for indices in cuts {
            triangles.push(indices.map(|c| {
                if atlas_face.is_some() {
                    let [u, v] = f.uv[c];
                    Vec3::from_array([u, v, 0.])
                } else {
                    mesh.verts[mesh.faces[fi].verts[c]]
                }
            }));
            corners.push((fi, indices));
        }
    }
    let rays = SurfaceRays::new(triangles.iter().copied())?;
    let mut picks = Vec::new();
    let mut checked_panels = HashSet::new();
    let adjacency = std::cell::OnceCell::new();
    for ray in &input.rays {
        let dir = Vec3::from_array(ray.direction);
        let hit = rays
            .first(
                Vec3::from_array(ray.origin),
                dir,
                RayRange::Inclusive { far: ray.far },
            )?
            .ok_or(if atlas_face.is_some() {
                "Keep the stroke inside the selected UV face"
            } else {
                "Ray missed the model"
            })?;
        let (polygon, indices) = corners[hit.triangle];
        let tri = triangles[hit.triangle];
        if !input.faces[polygon].writable
            || atlas_face.is_none() && (tri[1] - tri[0]).cross(tri[2] - tri[0]).dot(dir) >= 0.
        {
            return Err("First surface is protected or back-facing".into());
        }
        if ray
            .expected_face
            .as_ref()
            .is_some_and(|id| id != &input.faces[polygon].id)
        {
            return Err("Nearest surface differs from the selected face. Pick again".into());
        }
        let (_, bary) =
            closest_barycentric_on_tri(hit.point, &tri).ok_or("Unstable surface pick")?;
        let face = &input.faces[polygon];
        let mut weights = vec![0.; face.vertices.len()];
        for (c, w) in indices.into_iter().zip(bary) {
            weights[c] = w;
        }
        let native = knot(face, &weights)?;
        if let Some(ids) = ray.expected_triangle {
            let mut draw_corners = [0; 3];
            for (corner, id) in draw_corners.iter_mut().zip(ids) {
                *corner = face
                    .vertices
                    .iter()
                    .position(|&v| v == id)
                    .ok_or("Display triangle does not belong to the selected face")?;
            }
            let display = ids.map(|id| mesh.verts[id as usize]);
            let (gap_sq, displayed) = closest_barycentric_on_tri(hit.point, &display)
                .ok_or("Degenerate display triangle")?;
            let scale = hit
                .distance
                .max((display[1] - display[0]).len())
                .max((display[2] - display[0]).len());
            let tolerance = 64. * f64::EPSILON * scale;
            if !gap_sq.is_finite()
                || gap_sq > tolerance * tolerance
                || !displayed.iter().all(|&w| w > 1e-10)
            {
                return Err("Pick strictly inside the visible display triangle".into());
            }
            // Opposite diagonals can agree in 3D but disagree in UV. Keep
            // the paint weights only when both address the same atlas point.
            let mut draw = vec![0.; face.vertices.len()];
            for (corner, w) in draw_corners.into_iter().zip(displayed) {
                draw[corner] = w;
            }
            let visible = knot(face, &draw)?;
            if native
                .into_iter()
                .zip(visible)
                .any(|(a, b)| (a - b).abs() > 1e-10)
            {
                return Err(
                    "Display and paint UVs differ. Match the triangulation before picking".into(),
                );
            }
        }
        // An internal triangulation diagonal still has one polygon owner.
        // On a shared polygon edge, require a face-qualified atlas pick or
        // samples inside both panels so crossing() can resolve the seam.
        if atlas_face.is_none() {
            let ring = &mesh.faces[polygon].verts;
            // The visibility sweep skips the hit panels. Segments between
            // hits must stay inside one plane even across a triangulation cut.
            if ring.len() > 3 && checked_panels.insert(polygon) {
                let points: Vec<_> = ring.iter().map(|&v| mesh.verts[v]).collect();
                let normal = mesh.face_normal(polygon);
                if !crate::boundary::PackingError::convex_domain(&points, normal, 0.) {
                    return Err("Trace on convex planar panels or split the face first".into());
                }
            }
            for i in 0..ring.len() {
                let j = (i + 1) % ring.len();
                if on_edge(&weights, i, j) {
                    let edge = crate::mesh::edge_key(ring[i], ring[j]);
                    let sides = adjacency.get_or_init(|| mesh.build_adjacency());
                    if sides
                        .edge_faces
                        .get(&edge)
                        .is_some_and(|faces| faces.len() > 1)
                    {
                        return Err(
                            "Shared edge hit. Pick inside the panel or name the atlas face".into(),
                        );
                    }
                }
            }
        }
        picks.push(Pick {
            polygon,
            point: hit.point,
            weights,
        });
    }
    let start = |pick: &Pick| {
        let face = &input.faces[pick.polygon];
        Span {
            face: face.id.clone(),
            vertices: face.vertices.clone(),
            weights: Vec::new(),
            width: None,
            samples: sampled.then(Vec::new),
        }
    };
    let mut candidates = Vec::new();
    let mut current = start(&picks[0]);
    let mut spans = Vec::new();
    for (i, pick) in picks.iter().enumerate() {
        let mut seam = pick.point;
        if i > 0 && picks[i - 1].polygon != pick.polygon {
            let edge = crossing(&mesh, &picks[i - 1], pick)?;
            seam = edge.point;
            // The BVH sweep excludes both incident panels. A moving eye can
            // pass behind either one even with two front-facing endpoint hits.
            // Signed distance to a planar face is linear along the eye path,
            // so check their common endpoint at the unfolded stroke fraction.
            let a = Vec3::from_array(input.rays[i - 1].origin) - seam;
            let b = Vec3::from_array(input.rays[i].origin) - seam;
            let eye = a * (1. - edge.fraction) + b * edge.fraction;
            let tolerance = a.len().max(b.len()) * 64. * f64::EPSILON;
            if [picks[i - 1].polygon, pick.polygon]
                .iter()
                .any(|&face| mesh.face_normal(face).dot(eye) <= tolerance)
            {
                return Err("Keep both panels in view at the seam or add closer samples".into());
            }
            knot(&input.faces[picks[i - 1].polygon], &edge.exit)?;
            knot(&input.faces[pick.polygon], &edge.entry)?;
            current.weights.push(edge.exit);
            let mut next = start(pick);
            next.weights.push(edge.entry);
            if let (Some(a), Some(b)) = (input.rays[i - 1].sample, input.rays[i].sample) {
                let at = |x: f64, y: f64| x + edge.fraction * (y - x);
                let sample = Sample {
                    pressure: at(a.pressure, b.pressure),
                    flow: at(a.flow, b.flow),
                };
                current.samples.as_mut().unwrap().push(sample);
                next.samples.as_mut().unwrap().push(sample);
            }
            spans.push(current);
            current = next;
        }
        if i > 0 && atlas_face.is_none() {
            let previous = &picks[i - 1];
            // Include the unfolded stroke's seam point. The endpoints alone
            // would cut through the fold and miss a blocker near the edge.
            let sweep = [
                Vec3::from_array(input.rays[i - 1].origin),
                previous.point,
                seam,
                pick.point,
                Vec3::from_array(input.rays[i].origin),
            ];
            let bounds = crate::spatial::point_bounds(sweep)?;
            let eps = bounds.size().len() * 64. * f64::EPSILON;
            rays.overlapping_triangles(&bounds, eps, &mut candidates);
            for &id in &candidates {
                let owner = corners[id as usize].0;
                if owner != previous.polygon
                    && owner != pick.polygon
                    && !visible_past(sweep, triangles[id as usize], eps)
                {
                    return Err(
                        "Possible occlusion between samples. Split the stroke at the obstruction"
                            .into(),
                    );
                }
            }
        }
        current.weights.push(pick.weights.clone());
        if let Some(sample) = input.rays[i].sample {
            current.samples.as_mut().unwrap().push(sample);
        }
    }
    spans.push(current);
    Ok(spans)
}

/// Texels from a verified GPU preview. Coordinates are top-left,
/// while directed surface addresses use bottom-left UVs.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Readback<P = [u32; 2]> {
    pub binding: String,
    pub expected: String,
    pub points: Vec<[f64; 3]>,
    pub faces: Vec<Face>,
    pub face: String,
    #[serde(alias = "pixels")]
    pub pixel: P,
    pub size: u32,
    /// Row-major RGBA8 bytes encoded as hex. The alpha preview is grayscale.
    pub color: String,
    pub coverage: Option<String>,
}

#[derive(Serialize)]
pub struct Swatch {
    pub rgba8: [u8; 4],
    pub linear: [f32; 4],
    pub address: Span,
    /// Geometric boundary only. The swatch always reports the actual GPU texel.
    #[serde(rename = "onFaceBoundary")]
    pub on_face_boundary: bool,
}

pub fn sample(input: Readback) -> Result<Swatch, String> {
    sample_set(input, |pixel| vec![pixel])?
        .pop()
        .ok_or("Missing texel address".into())
}

pub fn samples(input: Readback<Vec<[u32; 2]>>) -> Result<Vec<Swatch>, String> {
    sample_set(input, std::convert::identity)
}

// Resolve every address against one triangulation before reading a single color.
fn sample_set<P>(
    input: Readback<P>,
    pixels: impl FnOnce(P) -> Vec<[u32; 2]>,
) -> Result<Vec<Swatch>, String> {
    let pixels = pixels(input.pixel);
    let size = input.size;
    if !(1..=128).contains(&pixels.len()) {
        return Err("Supply 1..128 texels on one face".into());
    }
    if size > 16384 || pixels.iter().any(|&[x, y]| x >= size || y >= size) {
        return Err("Select a texel inside the baked atlas".into());
    }
    let center = |i| (f64::from(i) + 0.5) / f64::from(size);
    let mut hits = atlas_picks(AtlasTrace {
        binding: input.binding,
        expected: input.expected,
        points: input.points,
        faces: input.faces,
        face: input.face,
        atlas: pixels
            .iter()
            .map(|&[x, y]| [center(x), center(size - 1 - y)])
            .collect(),
    })?;
    let Some(address) = hits.pop() else {
        return Err("Missing texel address".into());
    };
    if !hits.is_empty() || address.weights.len() != pixels.len() {
        return Err("Select texels from a single face".into());
    }
    let mut out = Vec::with_capacity(pixels.len());
    for ([x, y], weights) in pixels.into_iter().zip(address.weights) {
        let on_face_boundary =
            (0..weights.len()).any(|i| on_edge(&weights, i, (i + 1) % weights.len()));
        let rgba8 = read_texel(
            size as usize,
            (y * size + x) as usize,
            &input.color,
            input.coverage.as_deref(),
        )?;
        let linear = crate::export::srgb_rgba_to_linear(rgba8.map(|v| f32::from(v) / 255.));
        out.push(Swatch {
            rgba8,
            linear,
            address: Span {
                face: address.face.clone(),
                vertices: address.vertices.clone(),
                weights: vec![weights],
                width: None,
                samples: None,
            },
            on_face_boundary,
        });
    }
    Ok(out)
}

fn read_texel(
    size: usize,
    index: usize,
    color: &str,
    coverage: Option<&str>,
) -> Result<[u8; 4], String> {
    let byte = |image: &str, at: usize| {
        let pair = image.get(at..at + 2).ok_or("Malformed pixel buffer")?;
        u8::from_str_radix(pair, 16).map_err(|_| "Invalid pixel byte")
    };
    let read = |image: &str| -> Result<[u8; 4], String> {
        if image.len() != size * size * 8 {
            return Err("Unexpected atlas readback size".into());
        }
        let offset = index * 8;
        let mut rgba = [0; 4];
        for (i, c) in rgba.iter_mut().enumerate() {
            *c = byte(image, offset + i * 2)?;
        }
        Ok(rgba)
    };
    let mut rgba8 = read(color)?;
    if let Some(alpha) = coverage {
        // A scalar coverage readback may arrive packed as R8 instead of RGBA8.
        rgba8[3] = if alpha.len() == size * size * 2 {
            byte(alpha, index * 2)?
        } else {
            let [r, g, b, _] = read(alpha)?;
            if r != g || g != b {
                return Err("Expected grayscale coverage".into());
            }
            r
        };
    }
    Ok(rgba8)
}

/// Assemble two already rendered GPU channels without resampling or tinting.
pub fn atlas_png(size: usize, color: &str, coverage: Option<&str>) -> Result<Vec<u8>, String> {
    if !(1..=16384).contains(&size) || color.len() != size * size * 8 {
        return Err("Unexpected color atlas dimensions".into());
    }
    let mut rgb = Vec::with_capacity(size * size * 3);
    let mut alpha = Vec::with_capacity(size * size);
    for i in 0..size * size {
        let rgba = read_texel(size, i, color, coverage)?;
        rgb.extend_from_slice(&rgba[..3]);
        alpha.push(rgba[3]);
    }
    crate::render::encode_texture_png(size, rgb, alpha)
}

/// Keep the brush engine's input coverage grid intact. The scalar GPU
/// readback is already linear and must not be gamma converted or rescaled.
pub fn tip_alpha8(size: usize, image: &str) -> Result<Vec<u8>, String> {
    if !(1..=4096).contains(&size) || image.len() != size * size * 8 {
        return Err("Invalid brush coverage grid".into());
    }
    let mut mask = Vec::with_capacity(size * size);
    for i in 0..size * size {
        let [r, g, b, a] = read_texel(size, i, image, None)?;
        if r != g || g != b || a != 255 {
            return Err("Expected a grayscale brush tip".into());
        }
        mask.push(r);
    }
    if mask.iter().all(|v| *v == 0) {
        return Err("Brush tip has no coverage".into());
    }
    Ok(mask)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Region {
    pub role: String,
    pub slot: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegionReview {
    pub binding: String,
    pub expected: String,
    pub faces: Vec<Face>,
    pub regions: Vec<(String, u32)>,
    pub region: Region,
    pub resolution: u32,
}

/// A review must cover the entire region. Do not silently drop locked faces
/// from the comparison, or use a stroke's local clip as the region outline.
pub fn region_mask(input: RegionReview) -> Result<Vec<Projection>, String> {
    if input.binding.is_empty() || input.binding != input.expected {
        return Err("Reinspect the current paint layout".into());
    }
    if input.region.role.is_empty()
        || input.resolution == 0
        || !(1..=65536).contains(&input.faces.len())
        || input.regions.len() != input.faces.len()
    {
        return Err("Supply the saved atlas and one complete role and slot".into());
    }
    let faces = index_faces(&input.faces)?;
    let mut spans = Vec::new();
    for (face, (role, slot)) in input.faces.iter().zip(input.regions) {
        if role != input.region.role || slot != input.region.slot {
            continue;
        }
        if !face.writable {
            return Err("Choose a role and slot entirely inside the saved paint grant".into());
        }
        if spans.len() >= 128 {
            return Err("Choose a role and slot with at most 128 faces".into());
        }
        spans.push(Span {
            face: face.id.clone(),
            vertices: face.vertices.clone(),
            weights: Vec::new(),
            width: None,
            samples: None,
        });
    }
    if spans.is_empty() {
        return Err("No face belongs to that role and slot".into());
    }
    project_spans(&faces, &spans, 0., clearance(Some(input.resolution))?)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recolor {
    pub role: String,
    pub slot: u32,
    pub pigment: String,
    pub rgb: [f64; 3],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PaletteEdit {
    pub binding: String,
    pub expected: String,
    pub faces: Vec<Face>,
    pub regions: Vec<(String, u32)>,
    pub palette: HashMap<String, [f64; 3]>,
    pub marks: Vec<LayerEntry>,
    pub recolor: Recolor,
}

/// Permit a palette change only when every use stays inside the named region.
/// Even hidden references must remain protected when later unmuted.
pub fn recolor(input: PaletteEdit) -> Result<HashMap<String, [f64; 3]>, String> {
    if input.binding.is_empty() || input.binding != input.expected {
        return Err("Stale paint binding".into());
    }
    let edit = input.recolor;
    if edit.role.is_empty()
        || edit.pigment.is_empty()
        || !edit.rgb.into_iter().all(unit)
        || !(1..=65536).contains(&input.faces.len())
        || input.faces.len() != input.regions.len()
    {
        return Err("Select a material region and valid replacement color".into());
    }
    let old = input
        .palette
        .get(&edit.pigment)
        .ok_or("Unknown paint pigment")?;
    if *old == edit.rgb {
        return Err("Choose a different pigment color".into());
    }
    index_faces(&input.faces)?;
    let allowed: HashSet<_> = input
        .faces
        .iter()
        .zip(&input.regions)
        .filter(|(face, (role, slot))| face.writable && *role == edit.role && *slot == edit.slot)
        .map(|(face, _)| &face.id)
        .collect();
    let mut used = false;
    let mut inactive = None;
    for layer in ordered_layers(input.marks)? {
        let endpoint = matches!(
            &layer.fill,
            Some(Fill::AtlasRamp { to, .. } | Fill::FaceRamp { to, .. }) if *to == edit.pigment
        );
        if layer.pigment != edit.pigment && !endpoint {
            continue;
        }
        let original = layer.mirror.as_ref().is_none_or(|m| m.linked);
        let location = if original && layer.spans.iter().any(|span| !allowed.contains(&span.face)) {
            Some("source face")
        } else if layer
            .mirror
            .as_ref()
            .is_some_and(|m| m.targets.iter().any(|id| !allowed.contains(id)))
        {
            Some("mirror target")
        } else {
            None
        };
        if let Some(location) = location {
            let kind = if layer.hidden {
                "Hidden layer"
            } else {
                "Layer"
            };
            return Err(format!(
                "{kind} {} uses this pigment on a {location} outside the writable role and slot. \
                 Choose a pigment used only within the selection",
                layer.id
            ));
        }
        // Keep checking every reference, even after finding an active RGB use.
        let erase = layer.brush.as_ref().is_some_and(|b| b.erase);
        if !layer.hidden && !erase && layer.opacity > 0. {
            used = true;
        } else if !used && inactive.is_none() {
            let targets = match layer.mirror {
                Some(m) if m.linked => "source and mirror",
                Some(_) => "mirror only",
                None => "source only",
            };
            inactive = Some((layer.id, targets, layer.hidden, erase, layer.alpha));
        }
    }
    if !used {
        let Some((id, targets, hidden, erase, alpha)) = inactive else {
            return Err("Choose a pigment used by a paint layer".into());
        };
        let reason = if hidden {
            "is hidden".to_owned()
        } else if erase {
            "is an eraser".to_owned()
        } else if let Some(alpha) = alpha {
            format!("has zero RGB opacity and separate coverage {alpha}")
        } else {
            "has zero effective RGB opacity".to_owned()
        };
        return Err(format!(
            "No active RGB use of this pigment. Layer {id} ({targets}) {reason}"
        ));
    }
    Ok(HashMap::from([(edit.pigment, edit.rgb)]))
}
