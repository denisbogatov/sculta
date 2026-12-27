//! Axis placement for ordered object hierarchies. Distances use caller units.
//! SPDX-License-Identifier: GPL-3.0-or-later

#[derive(Clone, Copy, Debug)]
pub struct Placement {
    pub center: f64,
    pub measured: f64,
    pub span: f64,
    pub parent: Option<usize>,
}

impl Placement {
    pub fn edge(self, side: i32) -> f64 {
        if side == 0 {
            self.center
        } else {
            self.measured + f64::from(side) * self.span / 2.
        }
    }
}

#[derive(Debug, PartialEq)]
pub enum LayoutError {
    Invalid,
    NoSpan,
    Overlap,
}

/// Per-row translations. Interleaved sibling rows and parents after children are valid.
pub fn distribute(
    rows: &[Placement],
    bounds: bool,
    tolerance: f64,
) -> Result<Vec<f64>, LayoutError> {
    if !tolerance.is_finite() || tolerance < 0. {
        return Err(LayoutError::Invalid);
    }
    let mut roots = Vec::new();
    let mut owner = Vec::with_capacity(rows.len());
    let mut limits = vec![[f64::INFINITY, f64::NEG_INFINITY]; rows.len()];
    for (i, row) in rows.iter().enumerate() {
        if !row.center.is_finite()
            || bounds && (!row.measured.is_finite() || !row.span.is_finite() || row.span < 0.)
        {
            return Err(LayoutError::Invalid);
        }
        let mut root = i;
        let mut remaining = rows.len();
        while let Some(parent) = rows[root].parent {
            if parent >= rows.len() || remaining == 0 {
                return Err(LayoutError::Invalid);
            }
            remaining -= 1;
            root = parent;
        }
        owner.push(root);
        if root == i {
            roots.push(i);
        }
        if bounds {
            limits[root][0] = limits[root][0].min(row.edge(-1));
            limits[root][1] = limits[root][1].max(row.edge(1));
        }
    }
    let count = roots.len();
    if count < 3 {
        return Err(LayoutError::Invalid);
    }
    roots.sort_by(|&a, &b| {
        rows[a]
            .center
            .partial_cmp(&rows[b].center)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let start = rows[roots[0]].center;
    let end = rows[roots[count - 1]].center;
    if start == end {
        return Err(LayoutError::NoSpan);
    }
    let mut shifts = vec![0.; rows.len()];
    if bounds {
        roots.sort_by(|&a, &b| {
            limits[a][0]
                .partial_cmp(&limits[b][0])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let high = limits[roots[count - 1]][1];
        let occupied = roots
            .iter()
            .fold(0., |sum, &i| sum + limits[i][1] - limits[i][0]);
        let free = high - limits[roots[0]][0] - occupied;
        if free < -tolerance || roots.iter().any(|&i| limits[i][1] > high) {
            return Err(LayoutError::Overlap);
        }
        let gap = free.max(0.) / (count - 1) as f64;
        let mut at = limits[roots[0]][1] + gap;
        for &i in &roots[1..count - 1] {
            shifts[i] = at - limits[i][0];
            at += limits[i][1] - limits[i][0] + gap;
        }
    } else {
        for (k, &i) in roots.iter().enumerate().take(count - 1).skip(1) {
            shifts[i] = start + (end - start) * k as f64 / (count - 1) as f64 - rows[i].center;
        }
    }
    Ok(owner.into_iter().map(|root| shifts[root]).collect())
}

/// Solve a single channel of a constrained translation. Keep half ties
/// symmetric for snapping and towards positive infinity for packet precision.
pub fn drag_channel(
    origin: f64,
    delta: f64,
    spacing: Option<f64>,
    absolute: bool,
    precision: f64,
) -> Option<f64> {
    if !origin.is_finite() || !delta.is_finite() || !precision.is_finite() || precision <= 0. {
        return None;
    }
    let offset = if let Some(step) = spacing {
        if !step.is_finite() || step <= 0. {
            return None;
        }
        let anchor = if absolute { origin } else { 0. };
        ((anchor + delta) / step).round() * step - anchor
    } else {
        delta
    };
    let scaled = offset * precision;
    let value = if scaled.fract() == -0.5 {
        scaled.trunc()
    } else {
        scaled.round()
    };
    value.is_finite().then_some(value / precision)
}

pub fn adjacent_center(high: f64, width: f64, minimum_gap: f64) -> f64 {
    high + width / 2. + minimum_gap.max(width / 10.)
}

/// Position a copy beyond every positive-side measured bound.
pub fn copy_center(rows: &[Placement], source: usize, minimum_gap: f64) -> Option<f64> {
    let original = rows.get(source)?;
    if !original.center.is_finite() || !minimum_gap.is_finite() || minimum_gap < 0. {
        return None;
    }
    let mut high = original.center;
    for row in rows {
        let edge = row.edge(1);
        if !edge.is_finite() || !row.span.is_finite() || row.span < 0. {
            return None;
        }
        high = high.max(edge);
    }
    let center = adjacent_center(high, original.span, minimum_gap);
    center.is_finite().then_some(center)
}

pub fn shifted(value: f64, source: f64, target: f64) -> f64 {
    value + (target - source)
}

pub fn radial_span(major: f64, tube: f64) -> f64 {
    2. * (major + tube)
}

/// Signed distance to a fractional mark on an axis in a different unit system.
pub fn axis_mark(length: f64, fraction: f64, units_per_axis_unit: f64) -> Option<f64> {
    let distance = length * fraction / units_per_axis_unit;
    (units_per_axis_unit.is_finite() && units_per_axis_unit > 0. && distance.is_finite())
        .then_some(distance)
}

/// Quantize a relative change of length after scaling the initial span.
pub fn scaled_length(length: f64, relative_change: f64, precision: f64) -> Option<f64> {
    drag_channel(0., length * (1. + relative_change), None, false, precision)
}

/// Invert projected travel along one axis without crossing the eye plane.
/// Return unrounded caller units so snapping sees the original displacement.
pub fn axis_drag(travel: f64, rate: f64, depth: f64) -> Option<f64> {
    let divisor = rate - travel * depth;
    if !divisor.is_finite() || divisor <= 0. {
        return None;
    }
    let distance = travel / divisor;
    distance.is_finite().then_some(distance)
}

/// Convert a screen displacement into motion at the original anchor.
/// The rows give the screen derivatives and relative homogeneous depth per unit.
/// Constrain one coordinate, or stay at eye depth for an orthogonal view basis.
pub fn plane_drag(
    [px, py]: [f64; 2],
    dx: [f64; 3],
    dy: [f64; 3],
    depth: [f64; 3],
    normal: Option<usize>,
) -> Option<[f64; 3]> {
    let motion = if let Some(axis) = normal {
        if axis >= 3 {
            return None;
        }
        let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
        let u = std::array::from_fn::<_, 3, _>(|i| dx[i] - px * depth[i]);
        let v = std::array::from_fn::<_, 3, _>(|i| dy[i] - py * depth[i]);
        let det = u[a] * v[b] - u[b] * v[a];
        if det.abs() < 1e-12 {
            return None;
        }
        let mut out = [0.; 3];
        out[a] = (px * v[b] - py * u[b]) / det;
        out[b] = (py * u[a] - px * v[a]) / det;
        let w = 1. + out[a] * depth[a] + out[b] * depth[b];
        if !w.is_finite() || w <= 0. {
            return None;
        }
        out
    } else {
        let dot = |a: [f64; 3], b: [f64; 3]| a.into_iter().zip(b).fold(0., |s, (x, y)| s + x * y);
        let dd = dot(depth, depth);
        let tangent = |row: [f64; 3]| {
            if dd == 0. {
                return row;
            }
            let along = dot(row, depth);
            std::array::from_fn(|i| row[i] - depth[i] * along / dd)
        };
        let (a, b) = (tangent(dx), tangent(dy));
        let (aa, bb) = (dot(a, a), dot(b, b));
        if aa == 0. || bb == 0. {
            return None;
        }
        std::array::from_fn(|i| a[i] * px / aa + b[i] * py / bb)
    };
    motion.iter().all(|n| n.is_finite()).then_some(motion)
}
