// SPDX-License-Identifier: GPL-2.0-or-later
//! Project outline lattice. Keep the profile's f32 clipping and ordering,
//! with f64 predicates and slab coordinates where the original uses double.

use std::collections::HashMap;

type Point = [f32; 2];
type Outline = Vec<Point>;
type Outlines = Vec<Outline>;

const SNAP: f32 = 1e-4;
const MAX_AXIS: usize = 512;
const MAX_CELLS: usize = 4096;
const MAX_CORNERS: usize = MAX_CELLS * 64;
const BUDGET: &str = "GRID_BUDGET: expected at most 4096 cells and 512 intervals per axis";
const CORNER_BUDGET: &str = "GRID_BUDGET: too many intermediate outline corners";

fn edges(ring: &[Point]) -> impl Iterator<Item = (Point, Point)> + '_ {
    ring.iter()
        .copied()
        .zip(ring.iter().copied().cycle().skip(1))
}

fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}

fn dot(a: Point, b: Point) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}

fn cross(a: Point, b: Point) -> f32 {
    a[0] * b[1] - a[1] * b[0]
}

fn cross64(a: Point, b: Point) -> f64 {
    a[0] as f64 * b[1] as f64 - a[1] as f64 * b[0] as f64
}

fn length(v: Point) -> f32 {
    dot(v, v).sqrt()
}

fn distance(a: Point, b: Point) -> f32 {
    length(sub(a, b))
}

// Translate first and sum in f64. World-space f32 cross products lose entire
// cells when a small profile is authored far from the origin.
pub(crate) use crate::boundary::chart_area as signed_area;

fn intersects(a: Point, b: Point, c: Point, d: Point) -> bool {
    let on = |p: Point, x: Point, y: Point, turn: f64| {
        turn.abs() <= 1e-12 && (0..2).all(|k| p[k] >= x[k].min(y[k]) && p[k] <= x[k].max(y[k]))
    };
    let opposite = |s: f64, t: f64| (s > 0.0 && t < 0.0) || (s < 0.0 && t > 0.0);
    let s = cross64(sub(b, a), sub(c, a));
    let t = cross64(sub(b, a), sub(d, a));
    let u = cross64(sub(d, c), sub(a, c));
    let v = cross64(sub(d, c), sub(b, c));
    (opposite(s, t) && opposite(u, v))
        || on(c, a, b, s)
        || on(d, a, b, t)
        || on(a, c, d, u)
        || on(b, c, d, v)
}

fn validated_outline(mut corners: Outline) -> Result<Outline, String> {
    let n = corners.len();
    let mut area = 0.0;
    for i in 0..n {
        let a = corners[i];
        let b = corners[(i + 1) % n];
        let c = corners[(i + 2) % n];
        let ab = sub(b, a);
        if dot(ab, ab) <= 1e-12 || cross64(ab, sub(c, b)).abs() <= 1e-12 {
            return Err("SWEEP_PROFILE: collapsed edge or collinear corner".into());
        }
        for j in i + 2..n {
            let k = (j + 1) % n;
            if k != i && intersects(a, b, corners[j], corners[k]) {
                return Err("SWEEP_PROFILE: touching or crossing outline edges".into());
            }
        }
        area += cross64(a, b);
    }
    if area.abs() <= 1e-12 {
        return Err("SWEEP_PROFILE: zero area".into());
    }
    if area < 0.0 {
        corners.reverse();
    }
    Ok(corners)
}

fn on_segment(p: Point, a: Point, b: Point) -> bool {
    let pa = distance(p, a);
    let pb = distance(p, b);
    pa > 1e-5 && pb > 1e-5 && (pa + pb - distance(a, b)).abs() < 1e-5
}

// Keep first-use order at equal distances. The X index only culls points
// farther from an endpoint than the entire segment plus rounding allowance.
struct SidePoints {
    points: Outline,
    order: Vec<usize>,
}

impl SidePoints {
    fn new(points: Outline) -> Self {
        let mut order: Vec<_> = (0..points.len()).collect();
        order.sort_unstable_by(|&i, &j| points[i][0].total_cmp(&points[j][0]));
        Self { points, order }
    }

    fn shared(parts: &[Outline], snap: bool) -> Self {
        let mut buckets: HashMap<[i32; 2], Outline> = HashMap::new();
        let mut points = Vec::new();
        for &p in parts.iter().flatten() {
            let [x, y] = p.map(|v| (v as f64 * 5000.0).floor() as i32);
            let seen = (x.saturating_sub(1)..=x.saturating_add(1)).any(|i| {
                (y.saturating_sub(1)..=y.saturating_add(1)).any(|j| {
                    buckets.get(&[i, j]).is_some_and(|bucket| {
                        bucket
                            .iter()
                            .any(|&q| if snap { distance(p, q) <= SNAP } else { p == q })
                    })
                })
            });
            if !seen {
                points.push(p);
                buckets.entry([x, y]).or_default().push(p);
            }
        }
        Self::new(points)
    }

    fn insert(&self, face: &[Point], eps: f32, budget: &mut usize) -> Result<Outline, String> {
        let mut result = Vec::new();
        let mut inside = Vec::new();
        for (a, b) in edges(face) {
            let limit = distance(a, b) * 1.00001 + SNAP;
            let lo = self
                .order
                .partition_point(|&i| a[0].max(b[0]) - self.points[i][0] > limit);
            let hi = self
                .order
                .partition_point(|&i| self.points[i][0] - a[0].min(b[0]) <= limit);
            inside.clear();
            for &i in &self.order[lo..hi] {
                let p = self.points[i];
                if on_segment(p, a, b) && distance(p, a) > eps && distance(p, b) > eps {
                    inside.push((distance(p, a), i));
                }
            }
            inside.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            *budget = budget.checked_sub(1 + inside.len()).ok_or(CORNER_BUDGET)?;
            result.push(a);
            result.extend(inside.iter().map(|&(_, i)| self.points[i]));
        }
        Ok(result)
    }
}

fn check_grid(columns: usize, rows: usize) -> Result<(), String> {
    if !(2..=MAX_AXIS + 1).contains(&columns)
        || !(2..=MAX_AXIS + 1).contains(&rows)
        || (columns - 1) * (rows - 1) > MAX_CELLS
    {
        return Err(BUDGET.into());
    }
    Ok(())
}

fn even_lines(mut required: Vec<f64>, cell: f64) -> Result<Vec<f64>, String> {
    required.sort_by(f64::total_cmp);
    required.dedup_by(|b, a| *b - *a <= 1e-6);
    let mut lines = vec![required[0]];
    for pair in required.windows(2) {
        let span = pair[1] - pair[0];
        let parts = (span / cell - 1e-9).ceil().max(1.0) as usize;
        if lines.len() + parts > MAX_AXIS + 1 {
            return Err(BUDGET.into());
        }
        for k in 1..parts {
            lines.push(pair[0] + span * k as f64 / parts as f64);
        }
        lines.push(pair[1]);
    }
    Ok(lines)
}

fn clip_y(input: &[Point], y: f64, above: bool) -> Outline {
    let mut result = Vec::new();
    let inside = |v: f32| if above { v as f64 >= y } else { v as f64 <= y };
    for (a, b) in edges(input) {
        if inside(a[1]) {
            result.push(a);
        }
        if inside(a[1]) != inside(b[1]) {
            let x = a[0] as f64
                + (y - a[1] as f64) * (b[0] as f64 - a[0] as f64) / (b[1] as f64 - a[1] as f64);
            result.push([x as f32, y as f32]);
        }
    }
    result
}

fn decomposed_lattice(
    outline: &[Point],
    side_points: Outline,
    mut row_cuts: Vec<f64>,
    mut column_cuts: Vec<f64>,
    cell: f64,
) -> Result<Outlines, String> {
    let [mut x0, mut y0] = outline[0].map(f64::from);
    let (mut x1, mut y1) = (x0, y0);
    for p in outline {
        let [x, y] = p.map(f64::from);
        x0 = x0.min(x);
        x1 = x1.max(x);
        y0 = y0.min(y);
        y1 = y1.max(y);
        column_cuts.push(x);
    }
    if (x1 - x0) / cell > MAX_AXIS as f64
        || (y1 - y0) / cell > MAX_AXIS as f64
        || (x1 - x0) * (y1 - y0) / (cell * cell) > MAX_CELLS as f64
    {
        return Err(BUDGET.into());
    }
    row_cuts.extend([y0, y1]);
    let columns = even_lines(column_cuts, cell)?;
    let mut rows = even_lines(row_cuts.clone(), cell)?;
    for y in &mut rows {
        if row_cuts.contains(y) {
            continue;
        }
        let (mut closest, mut nearest) = (0.3 * cell, *y);
        for p in outline {
            let d = (p[1] as f64 - *y).abs();
            if d < closest {
                closest = d;
                nearest = p[1] as f64;
            }
        }
        *y = nearest;
    }
    rows.sort_by(f64::total_cmp);
    rows.dedup();
    check_grid(columns.len(), rows.len())?;
    let at = |a: Point, b: Point, x: f64| {
        a[1] as f64 + (x - a[0] as f64) * (b[1] as f64 - a[1] as f64) / (b[0] as f64 - a[0] as f64)
    };
    let mut faces = Vec::new();
    for column in columns.windows(2) {
        let (left, right) = (column[0], column[1]);
        let mid = (left + right) / 2.0;
        let mut crossings = Vec::new();
        for (a, b) in edges(outline) {
            if mid > a[0].min(b[0]) as f64 && mid < a[0].max(b[0]) as f64 {
                crossings.push((at(a, b, mid), a, b));
            }
        }
        crossings.sort_by(|a, b| a.0.total_cmp(&b.0));
        if crossings.len() % 2 != 0 {
            return Err("GRID_PROFILE: unpaired outline crossing".into());
        }
        for pair in crossings.chunks_exact(2) {
            let (_, a, b) = pair[0];
            let (_, c, d) = pair[1];
            let slab = [
                [left as f32, at(a, b, left) as f32],
                [right as f32, at(a, b, right) as f32],
                [right as f32, at(c, d, right) as f32],
                [left as f32, at(c, d, left) as f32],
            ];
            for row in rows.windows(2) {
                let mut face = clip_y(&clip_y(&slab, row[0], true), row[1], false);
                for k in (0..face.len()).rev() {
                    if face.len() <= 1 {
                        break;
                    }
                    let delta = sub(face[k], face[(k + 1) % face.len()]);
                    if dot(delta, delta) < 1e-12 {
                        face.remove(k);
                    }
                }
                if face.len() >= 3 && signed_area(&face).abs() > 1e-9 {
                    if faces.len() >= 12_000 {
                        return Err("GRID_BUDGET: grid fill exceeds 12000 faces".into());
                    }
                    faces.push(face);
                }
            }
        }
    }

    // First split at shared cell points, then at the remaining authored
    // landmarks on each new segment. Both passes preserve traversal order.
    let shared = SidePoints::shared(&faces, false);
    let sides = SidePoints::new(side_points);
    let mut shared_budget = MAX_CORNERS;
    let mut side_budget = MAX_CORNERS;
    for face in &mut faces {
        let mut vertices = shared.insert(face, 1e-5, &mut shared_budget)?;
        if !sides.points.is_empty() {
            vertices = sides.insert(&vertices, 1e-5, &mut side_budget)?;
        }
        for i in (0..vertices.len()).rev() {
            if vertices.len() <= 3 {
                break;
            }
            if distance(vertices[i], vertices[(i + 1) % vertices.len()]) < SNAP {
                vertices.remove(i);
            }
        }
        *face = vertices;
    }
    Ok(faces)
}

/// One implicit closed XY profile in metres. Only whole grids accept explicit cuts.
pub(crate) fn outline_lattice(
    profile: &[[f32; 2]],
    cell: f32,
    whole: bool,
    given: Option<&[Vec<f32>; 2]>,
) -> Result<Vec<Vec<[f32; 2]>>, String> {
    if !(0.05..=100.0).contains(&cell) {
        return Err("GRID_SIZE: edge length must be within 0.05..100 metres".into());
    }
    if !(3..=64).contains(&profile.len())
        || profile.first() == profile.last()
        || profile
            .iter()
            .flatten()
            .any(|v| !v.is_finite() || v.abs() > 10000.0)
    {
        return Err("SWEEP_PROFILE: expected 3..64 finite XY points with implicit closure".into());
    }
    if let Some(cuts) = given {
        if !whole
            || cuts
                .iter()
                .any(|axis| axis.len() > 256 || axis.iter().any(|v| !v.is_finite()))
        {
            return Err("GRID_CUTS: whole grids accept up to 256 finite cuts per axis".into());
        }
    }
    if whole {
        return grid(profile, cell, given);
    }
    let mut corners = profile.to_vec();
    let mut sides = Vec::new();
    let mut rows = Vec::new();
    let mut columns = Vec::new();
    loop {
        let mut removed = false;
        let mut i = 0;
        while corners.len() > 3 && i < corners.len() {
            let n = corners.len();
            let a = corners[(i + n - 1) % n];
            let b = corners[i];
            let c = corners[(i + 1) % n];
            let span = distance(a, c);
            if span > 1e-5
                && cross(sub(b, a), sub(c, a)).abs() / span < 1e-6
                && dot(sub(b, a), sub(c, b)) > 0.0
            {
                sides.push(b);
                corners.remove(i);
                removed = true;
                if (a[0] - c[0]).abs() < 1e-6 {
                    rows.push(b[1] as f64);
                } else {
                    columns.push(b[0] as f64);
                }
            } else {
                i += 1;
            }
        }
        if !removed {
            break;
        }
    }
    let outline = validated_outline(corners)?;
    decomposed_lattice(&outline, sides, rows, columns, cell as f64)
}

use crate::boundary::{ChartBudget, ChartGridError, ChartLayout};

fn grid(profile: &[Point], cell: f32, given: Option<&[Vec<f32>; 2]>) -> Result<Outlines, String> {
    let layout = ChartLayout {
        budget: ChartBudget { intervals: 512, cells: 4096 },
        max_corners: 4096 * 64,
        snap: 1e-4,
    };
    layout.partition(profile, f64::from(cell), given).map_err(|error| {
        let message = match error {
            ChartGridError::Limit => "GRID_BUDGET: expected at most 4096 cells and 512 intervals per axis",
            ChartGridError::Corners => "GRID_BUDGET: too many intermediate outline corners",
            ChartGridError::TooClose => "GRID_CUTS: a cut interval collapses at grid precision",
            ChartGridError::Collapsed => "GRID_PROFILE: contour collapsed at grid precision",
            ChartGridError::Invalid => "GRID_PROFILE: invalid grid parameters",
            ChartGridError::Straight => "SWEEP_PROFILE: collapsed edge or collinear corner",
            ChartGridError::Contact => "SWEEP_PROFILE: touching or crossing outline edges",
            ChartGridError::ZeroArea => "SWEEP_PROFILE: zero area",
        };
        message.to_string()
    })
}
