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
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Span {
    pub face: String,
    pub vertices: Vec<u32>,
    /// Convex weights in directed polygon order, retained across atlas moves.
    pub weights: Vec<Vec<f64>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub binding: String,
    pub expected: String,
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
            && (end[i] + end[j] - 1.).abs() < 1e-10
            && (end[i] - start[l]).abs() < 1e-10
            && (end[j] - start[k]).abs() < 1e-10
    })
}

fn outline(face: &Face) -> Result<Vec<[f64; 4]>, String> {
    let mut edges = Vec::new();
    let mut winding = 0.;
    let n = face.uv.len();
    for i in 0..n {
        let [x, y] = face.uv[i];
        let j = (i + 1) % n;
        let [u, v] = face.uv[j];
        for (k, &[a, b]) in face.uv.iter().enumerate() {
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
/// Conservatively refuse touching bounds until chart-level ownership is proven.
pub fn project(input: Request) -> Result<Vec<Projection>, String> {
    if input.binding.is_empty() || input.binding != input.expected {
        return Err("Stale paint binding".into());
    }
    if !(1..=65536).contains(&input.faces.len()) || !(1..=128).contains(&input.spans.len()) {
        return Err("Expected 1..65536 faces and 1..128 spans".into());
    }
    if !unit(input.width) || input.width == 0. {
        return Err("Invalid brush width".into());
    }
    let faces = index_faces(&input.faces)?;
    project_spans(&faces, &input.spans, input.width)
}

type Atlas<'a> = HashMap<&'a String, (&'a Face, [Point; 2])>;

fn index_faces(recipients: &[Face]) -> Result<Atlas<'_>, String> {
    let mut faces = HashMap::new();
    for f in recipients {
        if f.id.is_empty()
            || f.id.len() > 128
            || !(3..=64).contains(&f.vertices.len())
            || f.vertices.len() != f.uv.len()
            || !f.uv.iter().flatten().copied().all(unit)
            || faces.insert(&f.id, (f, bounds(f))).is_some()
        {
            return Err("Invalid or ambiguous atlas recipient".into());
        }
    }
    Ok(faces)
}

fn project_spans(faces: &Atlas<'_>, spans: &[Span], width: f64) -> Result<Vec<Projection>, String> {
    let mut result = Vec::new();
    for (index, span) in spans.iter().enumerate() {
        let &(face, [lo, hi]) = faces.get(&span.face).ok_or("Missing paint face")?;
        if !face.writable
            || face.vertices != span.vertices
            || face.vertices.iter().collect::<HashSet<_>>().len() != face.vertices.len()
        {
            return Err("Locked face or stale corner order".into());
        }
        if !(2..=128).contains(&span.weights.len()) {
            return Err("Expected 2..128 knots".into());
        }
        if faces.values().any(|(other, [a, b])| {
            face.id != other.id && (0..2).all(|k| lo[k] <= b[k] && hi[k] >= a[k])
        }) {
            return Err("Split shared or touching atlas regions before painting".into());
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
            return Err("Missing matching directed seam crossing".into());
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
            path[0] = before;
        }
        if index + 1 < spans.len() {
            path[last] = after;
        }
        if !path.iter().flatten().all(|v| (-1.0..=2.0).contains(v)) {
            return Err("Brush path exceeds the supported atlas range".into());
        }
        result.push(Projection {
            width,
            face: face.id.clone(),
            edges: outline(face)?,
            path,
        });
    }
    Ok(result)
}

/// A layer is one editable brush gesture, potentially crossing multiple charts.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    pub id: String,
    pub spans: Vec<Span>,
    pub width: f64,
    pub pigment: String,
    pub pressure: f64,
    pub flow: f64,
    pub opacity: f64,
    pub seed: u16,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Finish {
    pub binding: String,
    pub expected: String,
    pub faces: Vec<Face>,
    pub palette: HashMap<String, [f64; 3]>,
    pub layers: Vec<Layer>,
}

#[derive(Serialize)]
pub struct Pass {
    pub id: String,
    pub ink: [f64; 3],
    pub seed: u16,
    pub pressure: f64,
    pub flow: f64,
    pub opacity: f64,
    pub spans: Vec<Projection>,
}

/// Resolve all dependencies before returning any passes. Layer order is paint order.
pub fn compose(finish: Finish) -> Result<Vec<Pass>, String> {
    if finish.binding.is_empty() || finish.binding != finish.expected {
        return Err("Stale paint binding".into());
    }
    if !(1..=65536).contains(&finish.faces.len())
        || !(1..=128).contains(&finish.layers.len())
        || finish
            .layers
            .iter()
            .map(|layer| layer.spans.len())
            .sum::<usize>()
            > 128
    {
        return Err("Expected 1..65536 faces and up to 128 total spans".into());
    }
    let faces = index_faces(&finish.faces)?;
    let mut ids = HashSet::new();
    let mut passes = Vec::new();
    for layer in finish.layers {
        if layer.id.is_empty()
            || layer.id.len() > 64
            || !layer
                .id
                .bytes()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
            || !ids.insert(layer.id.clone())
        {
            return Err("Expected unique lowercase layer identifiers".into());
        }
        let ink = *finish
            .palette
            .get(&layer.pigment)
            .ok_or("Unknown paint pigment")?;
        if layer.spans.is_empty()
            || !(0.0001..=1.).contains(&layer.width)
            || !ink
                .into_iter()
                .chain([layer.flow, layer.opacity, layer.pressure])
                .all(unit)
        {
            return Err("Invalid paint layer parameters".into());
        }
        passes.push(Pass {
            spans: project_spans(&faces, &layer.spans, layer.width)?,
            id: layer.id,
            ink,
            seed: layer.seed,
            pressure: layer.pressure,
            flow: layer.flow,
            opacity: layer.opacity,
        });
    }
    Ok(passes)
}
