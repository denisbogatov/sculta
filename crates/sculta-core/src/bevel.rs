//! Unit bevel cross sections. Reference: Blender Authors (GPL-2.0-or-later),
//! fbe6228777e7d9afefcd61a413844e790ae75db7, bmesh/tools/bmesh_bevel.cc,
//! BM_mesh_bevel and find_even_superellipse_chords. Independent Rust implementation.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2};

type Point = (f64, f64);

/// Return the normalized superellipse exponent for a bevel shape in [0, 1].
/// Zero and infinity denote the inward and outward square limits.
pub fn exponent(shape: f32) -> Option<f64> {
    if !(0.0..=1.0).contains(&shape) {
        return None;
    }
    if shape >= 0.95 {
        return Some(f64::INFINITY);
    }
    let power = f64::from(-2.0_f32.ln() / shape.sqrt().ln());
    for exact in [0., 1., 2.] {
        if (power - exact).abs() < 1e-4 {
            return Some(exact);
        }
    }
    Some(power)
}

/// Sample a bevel from (0, 1) to (1, 0), including both ends.
/// Shape 0.25 gives a line and 0.5 gives a circular arc. Reject zero
/// segments and non-finite or out-of-range shapes before allocating.
pub fn profile(segments: u16, shape: f32) -> Option<Vec<Point>> {
    let power = exponent(shape)?;
    let n = usize::from(segments);
    let last = n.checked_sub(1)? / 2;
    let mut points = vec![(0., 1.); n + 1];
    let left = &mut points[..=n / 2];
    if power == 0. || power.is_infinite() {
        // An odd final chord crosses the diagonal at 45 degrees.
        let span = (n / 2) as f64 + (n % 2) as f64 * FRAC_1_SQRT_2;
        for (i, point) in left.iter_mut().enumerate() {
            let t = i as f64 / span;
            *point = if power == 0. { (0., 1. - t) } else { (t, 1.) };
        }
    } else if power == 1. || power == 2. {
        for (i, point) in left.iter_mut().enumerate() {
            let t = i as f64 / n as f64;
            *point = if power == 1. {
                (t, 1. - t)
            } else {
                (t * FRAC_PI_2).sin_cos()
            };
        }
    } else {
        space_chords(left, n, power);
    }
    for i in 0..=last {
        points[n - i] = (points[i].1, points[i].0);
    }
    Some(points)
}

fn chord(a: Point, b: Point) -> f64 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

// Solve only the shallow half of the curve. Reflect concave profiles
// before solving to avoid the vertical tangent at their first point.
fn space_chords(left: &mut [Point], n: usize, power: f64) {
    let reflect = |u: f64| if power < 1. { 1. - u } else { u };
    let mid = reflect(0.5_f64.powf(1. / power));
    let at = |x: f64| {
        (
            x,
            reflect((1. - reflect(x).powf(power)).max(0.).powf(1. / power)),
        )
    };
    let last = (n - 1) / 2;
    let span = &mut left[..=last];
    for (i, p) in span.iter_mut().enumerate().skip(1) {
        *p = at(2. * mid * i as f64 / n as f64);
    }
    for _ in 0..10 {
        let end = span[last];
        let tail = if n % 2 == 0 {
            chord(end, (mid, mid))
        } else {
            0.5 * chord(end, (end.1, end.0))
        };
        let length = span.windows(2).map(|p| chord(p[0], p[1])).sum::<f64>();
        let step = (length + tail) * 2. / n as f64;
        let mut start = span[0];
        for p in &mut span[1..] {
            let (mut a, mut b) = (start.0, mid);
            for _ in 0..48 {
                let x = (a + b) * 0.5;
                if chord(start, at(x)) < step {
                    a = x;
                } else {
                    b = x;
                }
            }
            *p = at(b);
            start = *p;
        }
    }
    if n % 2 == 0 {
        left[n / 2] = (mid, mid);
    }
    if power < 1. {
        for p in left {
            *p = (1. - p.1, 1. - p.0);
        }
    }
}

// Reference: Blender Authors (GPL-2.0-or-later), bmesh_bevel.cc at the
// revision above, make_cube_corner_adj_vmesh, cubic_subdiv, interp_vmesh
// and bevel_build_rings. Reuse the kernel's Catmull-Clark implementation
// for regular points. Only the boundary and extraordinary point differ.
use crate::{math::Vec3, mesh::PolyMesh, ops::subsurf_catmull_clark};

/// Unit three-way ADJ corner for equal offsets, including the outward square limit.
/// The first 3*n points trace the X-Y, Y-Z and Z-X rails (end excluded).
/// Reuse those indices when stitching to the strips. Odd counts produce a
/// central triangle, even counts a shared point. No mesh attributes are inferred.
pub fn tri_corner(segments: u16, shape: f32) -> Option<PolyMesh> {
    let power = exponent(shape)?;
    if !(2..=1000).contains(&segments) || power == 0. {
        return None;
    }
    let n = usize::from(segments);
    let boundary = Boundary::new(n, shape, None)?;
    if power.is_infinite() {
        // Blender Authors, make_cube_corner_square. The unit cube uses
        // uniform sector spacing even on odd grids, where the final chord
        // differs from that of a standalone square profile.
        let axes = [Vec3::X, Vec3::Y, Vec3::Z];
        let mids = [Vec3::X + Vec3::Y, Vec3::Y + Vec3::Z, Vec3::Z + Vec3::X];
        return square_grid(n, &boundary, axes, mids, Vec3::new(1., 1., 1.));
    }
    let mut grid = Corner::new(2, &boundary)?;
    // Blender Authors, make_cube_corner_adj_vmesh (revision above).
    // For concave sections pull the seed toward the origin before subdivision.
    let scale = if n > 2 && power > 1.5 {
        1.4
    } else if n > 2 && power < 0.75 {
        0.6
    } else {
        1.
    };
    grid.mesh.verts[6] = Vec3::new(1., 1., 1.) * (scale / 3_f64.sqrt());
    while grid.n < n {
        grid = grid.refine(&boundary)?;
    }
    if grid.n != n {
        grid = grid.resample(n, &boundary)?;
    }
    for p in &mut grid.mesh.verts {
        let q = Vec3::new(p.x.max(0.), p.y.max(0.), p.z.max(0.));
        let norm = (q.x.powf(power) + q.y.powf(power) + q.z.powf(power)).powf(1. / power);
        if !norm.is_finite() || norm <= 0. {
            return None;
        }
        *p = q / norm;
    }
    Some(grid.mesh)
}

// Blender Authors, GPL-2.0-or-later, bmesh_bevel.cc (revision above),
// set_profile_spacing, project_to_edge, make_unit_square_map and adj_vmesh.
// Intermediate grids subsample the same power-of-two profiles. This matters
// for noncircular profiles, whose chord samples need not nest.
struct Boundary {
    samples: Vec<Point>,
    target: usize,
    shape: f32,
    controls: Option<Vec<(Vec3, Vec3)>>,
}

impl Boundary {
    fn new(target: usize, shape: f32, controls: Option<Vec<(Vec3, Vec3)>>) -> Option<Self> {
        let count = target.next_power_of_two().max(4);
        Some(Self {
            samples: profile(count.try_into().ok()?, shape)?,
            target,
            shape,
            controls,
        })
    }

    fn sides(&self) -> usize {
        self.controls.as_ref().map_or(3, Vec::len)
    }

    fn points(&self, n: usize) -> Option<Vec<Vec3>> {
        let m = self.samples.len() - 1;
        let direct;
        let (samples, stride) = if n == self.target && n != m {
            direct = profile(n.try_into().ok()?, self.shape)?;
            (&direct, 1)
        } else {
            (&self.samples, m / n)
        };
        let mut points = Vec::with_capacity(self.sides() * n);
        let axes = [Vec3::X, Vec3::Y, Vec3::Z];
        for i in 0..self.sides() {
            let next = (i + 1) % self.sides();
            for k in 0..n {
                let (x, y) = samples[k * stride];
                points.push(if let Some(controls) = &self.controls {
                    let (a, mid) = controls[i];
                    let b = controls[next].0;
                    if k == 0 {
                        a
                    } else {
                        mid + (a - mid) * (1. - x) + (b - mid) * (1. - y)
                    }
                } else {
                    axes[i] * y + axes[next] * x
                });
            }
        }
        Some(points)
    }
}

// Blender's fitted control-cage coefficients from find_profile_fullness.
fn fullness(n: usize, shape: f32) -> Option<f64> {
    const CIRCLE: [f64; 11] = [
        0., 0.559, 0.642, 0.551, 0.646, 0.624, 0.646, 0.619, 0.647, 0.639, 0.647,
    ];
    let power = exponent(shape)?;
    if !power.is_finite() {
        // Outward square vertex profiles retrace the same cut edges.
        return None;
    }
    // A vertex-only inward square has distinct boundary controls.
    // Keep the signed regression at shape zero (adj_vmesh), unlike
    // the shared rail indices of a regular three-edge inward weld.
    Some(if power == 1. {
        0.
    } else if power == 2. && n <= CIRCLE.len() {
        CIRCLE[n - 1]
    } else if n % 2 == 0 {
        2.4506 * f64::from(shape) - 0.000003 * n as f64 - 0.6266
    } else {
        2.3635 * f64::from(shape) + 0.000152 * n as f64 - 0.6060
    })
}

// Blender Authors, square_out_adj_vmesh. On planar sectors the
// intersections of the two sets of interpolated lines are bilinear.
fn square_grid(
    n: usize,
    boundary: &Boundary,
    starts: [Vec3; 3],
    mids: [Vec3; 3],
    center: Vec3,
) -> Option<PolyMesh> {
    let mut grid = Corner::new(n, boundary)?;
    for (i, &start) in starts.iter().enumerate() {
        let prev = mids[(i + 2) % 3];
        for row in 0..=n / 2 {
            let v = (2 * row) as f64 / n as f64;
            let a = start.lerp(prev, v);
            let b = mids[i].lerp(center, v);
            for col in 0..=n / 2 {
                let id = grid.index(i, row, col);
                grid.mesh.verts[id] = a.lerp(b, (2 * col) as f64 / n as f64);
            }
        }
    }
    Some(grid.mesh)
}

fn on_axis(vertex: Vec3, axis: Vec3, a: Vec3, chord: Vec3) -> Option<Vec3> {
    let normal = axis.cross(chord);
    if !normal.is_finite() || normal.len_sq() <= 1e-20 * axis.len_sq() * chord.len_sq() {
        return None;
    }
    let t = (a - vertex).cross(chord).dot(normal) / normal.len_sq();
    let mid = vertex + axis * t;
    mid.is_finite().then_some(mid)
}

/// Build a three-sided ADJ patch in mesh space for a non-orthogonal junction.
/// Each pair contains the start of a rail and the direction of the original
/// edge it rounds. The next rail's start supplies its endpoint. Use cyclic
/// order and the original corner as the common origin of the edge lines.
/// Outward square joins require even counts and planar support sectors.
pub fn adj_corner(
    vertex: Vec3,
    rails: [(Vec3, Vec3); 3],
    segments: u16,
    shape: f32,
) -> Option<PolyMesh> {
    if !(2..=1000).contains(&segments) || !vertex.is_finite() {
        return None;
    }
    let n = usize::from(segments);
    let power = exponent(shape)?;
    if power == 0. {
        // Coincident arms require the indexed inward stitch.
        return None;
    }
    if power.is_infinite() {
        let [x, y, z] = rails.map(|r| r.1);
        let volume = x.dot(y.cross(z));
        if n % 2 != 0 || !volume.is_finite() || volume.abs() <= 1e-12 * x.len() * y.len() * z.len()
        {
            return None;
        }
        let mut mids = [Vec3::ZERO; 3];
        for (i, &(a, axis)) in rails.iter().enumerate() {
            let prev = rails[(i + 2) % 3].1;
            let (b, next) = rails[(i + 1) % 3];
            let u = on_axis(vertex, axis, a, prev)? - vertex;
            let v = on_axis(vertex, axis, b, next)? - vertex;
            // Each support lies in the face between two incident axes.
            // Both projections must point down the same half-edge.
            if u.dot(v) <= 0.
                || (a - vertex).dot(axis.cross(prev)).abs()
                    > 1e-8 * (a - vertex).len() * axis.cross(prev).len()
            {
                return None;
            }
            mids[i] = vertex + if u.len_sq() <= v.len_sq() { u } else { v };
        }
        let boundary = Boundary::new(n, shape, None)?;
        return square_grid(n, &boundary, rails.map(|r| r.0), mids, vertex);
    }
    let factor = fullness(n, shape)?;
    edge_grid(vertex, &rails, n, shape, factor)
}

// Blender adj_vmesh uses one profile control per sector, including at
// extraordinary vertices. Keep the centroid in source mesh coordinates.
fn edge_grid(
    vertex: Vec3,
    rails: &[(Vec3, Vec3)],
    n: usize,
    shape: f32,
    factor: f64,
) -> Option<PolyMesh> {
    let mut controls = rails.to_vec();
    let mut center = Vec3::ZERO;
    for (i, &(a, axis)) in rails.iter().enumerate() {
        let chord = rails[(i + 1) % rails.len()].0 - a;
        controls[i].1 = on_axis(vertex, axis, a, chord)?;
        center = center + a / rails.len() as f64;
    }
    adj_grid(vertex, controls, center, factor, n, shape)
}

/// ADJ control cage for a vertex-only bevel. Each profile passes between two
/// consecutive cuts and uses the original vertex as its middle control.
/// The first cuts.len() * segments vertices are the cyclic boundary.
pub fn vertex_corner(vertex: Vec3, cuts: &[Vec3], segments: u16, shape: f32) -> Option<PolyMesh> {
    if cuts.len() < 3
        || !(2..=1000).contains(&segments)
        || !vertex.is_finite()
        || cuts
            .iter()
            .any(|p| !p.is_finite() || (*p - vertex).len_sq() == 0.)
    {
        return None;
    }
    let n = usize::from(segments);
    let factor = fullness(n, shape)?;
    let center = cuts.iter().fold(Vec3::ZERO, |a, &p| a + p) / cuts.len() as f64;
    let controls = cuts.iter().map(|&p| (p, vertex)).collect();
    adj_grid(vertex, controls, center, factor, n, shape)
}

// Sabin's extraordinary vertex correction. Solve the cubic in sabin_gamma
// on its positive branch rather than evaluating a difference of radicals.
fn center_weight(sides: usize) -> f64 {
    match sides {
        3 => 0.065247584,
        4 => 0.25,
        5 => 0.401983447,
        6 => 0.523423277,
        _ => {
            let k = (std::f64::consts::PI / sides as f64).cos();
            let c = 4. * k * k - 3.;
            let mut x = 1.;
            for _ in 0..8 {
                x -= (x * x * x + c * x - 2. * k) / (3. * x * x + c);
            }
            (k * x + 2. * k * k - 1.) / (x * x * (k * x + 1.))
        }
    }
}

fn adj_grid(
    vertex: Vec3,
    controls: Vec<(Vec3, Vec3)>,
    center: Vec3,
    factor: f64,
    n: usize,
    shape: f32,
) -> Option<PolyMesh> {
    let boundary = Boundary::new(n, shape, Some(controls))?;
    let mut grid = Corner::new(2, &boundary)?;
    grid.mesh.verts[boundary.sides() * 2] = center.lerp(vertex, factor);
    // Even the two-segment case takes one subdivision before resampling.
    while grid.n < n.max(4) {
        grid = grid.refine(&boundary)?;
    }
    if grid.n != n {
        grid = grid.resample(n, &boundary)?;
    }
    Some(grid.mesh)
}

struct Corner {
    sides: usize,
    n: usize,
    mesh: PolyMesh,
}

impl Corner {
    fn new(n: usize, boundary: &Boundary) -> Option<Self> {
        let sides = boundary.sides();
        let mut mesh = PolyMesh::new();
        mesh.verts = boundary.points(n)?;
        let h = n / 2;
        let odd = n % 2;
        mesh.verts
            .resize(sides * n + sides * h * (h + odd - 1) + 1 - odd, Vec3::ZERO);
        let mut grid = Self { n, mesh, sides };
        for i in 0..sides {
            for j in 0..h {
                for k in 0..h + odd {
                    let quad = [(j, k), (j, k + 1), (j + 1, k + 1), (j + 1, k)]
                        .map(|(r, c)| grid.index(i, r, c));
                    grid.mesh.add_face(quad, 0, None);
                }
            }
        }
        if odd == 1 {
            let ids: smallvec::SmallVec<[usize; 4]> =
                (0..sides).map(|i| grid.index(i, h, h)).collect();
            grid.mesh.add_face(ids, 0, None);
        }
        Some(grid)
    }

    // A radial seam belongs to the preceding sector. Avoid duplicate
    // positions at the seams, including the last column of an odd grid.
    fn index(&self, i: usize, j: usize, k: usize) -> usize {
        let n = self.n;
        let h = n / 2;
        if k > h {
            return self.index((i + 1) % self.sides, n - k, j);
        }
        if j == 0 {
            return i * n + k;
        }
        if k == 0 {
            return (i + self.sides - 1) % self.sides * n + n - j;
        }
        if j >= h && n % 2 == 0 {
            if j == h && k == h {
                return self.mesh.verts.len() - 1;
            }
            return self.index((i + self.sides - 1) % self.sides, k, n - j);
        }
        self.sides * n + (i * (h + n % 2 - 1) + j - 1) * h + k - 1
    }

    fn refine(mut self, boundary: &Boundary) -> Option<Self> {
        let n = self.n;
        let mut next = Self::new(n * 2, boundary)?;
        let border = self.mesh.verts[..self.sides * n].to_vec();
        for k in 0..self.sides * n {
            if k % n != 0 {
                self.mesh.verts[k] = border[k]
                    - (border[k - 1] + border[(k + 1) % (self.sides * n)] - border[k] * 2.) / 6.;
            }
        }
        let smooth = subsurf_catmull_clark(&self.mesh, 1, 0);
        // Each old quad yields four children in face-corner order.
        // Read old point, next midpoint, centroid, previous midpoint.
        let h = n / 2;
        for i in 0..self.sides {
            for j in 0..h {
                for k in 0..h {
                    let face = (i * h + j) * h + k;
                    for (c, (r, t)) in [(0, 0), (0, 1), (1, 1), (1, 0)].into_iter().enumerate() {
                        let ids = &smooth.faces[face * 4 + c].verts;
                        let row = j * 2 + r * 2;
                        let col = k * 2 + t * 2;
                        let points = [
                            (row, col),
                            if r == t {
                                (row, k * 2 + 1)
                            } else {
                                (j * 2 + 1, col)
                            },
                            (j * 2 + 1, k * 2 + 1),
                        ];
                        for (v, (a, b)) in points.into_iter().enumerate() {
                            let idx = next.index(i, a, b);
                            if idx >= 2 * self.sides * n {
                                next.mesh.verts[idx] = smooth.verts[ids[v]];
                            }
                        }
                    }
                }
            }
        }
        let mut mid = Vec3::ZERO;
        let mut face = Vec3::ZERO;
        for i in 0..self.sides {
            mid = mid + next.mesh.verts[next.index(i, n, n - 1)];
            face = face + next.mesh.verts[next.index(i, n - 1, n - 1)];
        }
        let center = next.index(0, n, n);
        next.mesh.verts[center] = mid / self.sides as f64
            + (self.mesh.verts[self.index(0, h, h)] - face / self.sides as f64)
                * center_weight(self.sides);
        Some(next)
    }

    fn fractions(&self, side: usize, reverse: bool) -> Option<Vec<f64>> {
        let point = |k: usize| {
            self.mesh.verts
                [(side * self.n + if reverse { self.n - k } else { k }) % (self.sides * self.n)]
        };
        let mut lengths = vec![0.];
        for k in 1..=self.n {
            let d = (point(k) - point(k - 1)).len();
            if !d.is_finite() || d <= 0. {
                return None;
            }
            lengths.push(lengths[k - 1] + d);
        }
        let total = lengths[self.n];
        Some(lengths.iter().map(|x| x / total).collect())
    }

    fn resample(self, n: usize, boundary: &Boundary) -> Option<Self> {
        let mut out = Self::new(n, boundary)?;
        let h = n / 2;
        // Interpolate independently along the incoming and outgoing rails.
        // Equal chord lengths on the unit profile do not imply equal 3D lengths.
        let spans = |side, reverse| -> Option<Vec<(usize, f64)>> {
            let source = self.fractions(side, reverse)?;
            let target = out.fractions(side, reverse)?;
            let mut steps = Vec::with_capacity(h + 1);
            for &t in target.iter().take(h + 1) {
                let hi = source.partition_point(|&x| x < t).clamp(1, self.n);
                let u = ((t - source[hi - 1]) / (source[hi] - source[hi - 1])).clamp(0., 1.);
                steps.push((hi - 1, u));
            }
            Some(steps)
        };
        let mut values = Vec::new();
        for i in 0..self.sides {
            let rows = spans((i + self.sides - 1) % self.sides, true)?;
            let cols = spans(i, false)?;
            for (j, &(r, v)) in rows.iter().enumerate().take(h + n % 2) {
                for (k, &(c, u)) in cols.iter().enumerate() {
                    if j == 0 && k == 0 {
                        continue;
                    }
                    // Never address the unrepresented quadrant beyond both seams.
                    if r >= self.n / 2 && c >= self.n / 2 {
                        return None;
                    }
                    let row = |a| {
                        self.mesh.verts[self.index(i, a, c)]
                            .lerp(self.mesh.verts[self.index(i, a, c + 1)], u)
                    };
                    let idx = out.index(i, j, k);
                    values.push((idx, row(r).lerp(row(r + 1), v)));
                }
            }
        }
        for (i, p) in values {
            out.mesh.verts[i] = p;
        }
        if n % 2 == 0 {
            let idx = out.index(0, h, h);
            out.mesh.verts[idx] = self.mesh.verts[self.index(0, self.n / 2, self.n / 2)];
        }
        Some(out)
    }
}

fn corner_cycle<'a>(
    mesh: &PolyMesh,
    vertex: Vec3,
    rails: &'a [Vec<usize>],
) -> Result<([&'a Vec<usize>; 3], Vec3), String> {
    let [first, second, third] = rails else {
        return Err("bevel: expected three rails".into());
    };
    let n = first.len().saturating_sub(1);
    if !(2..=1000).contains(&n)
        || rails
            .iter()
            .any(|r| r.len() != n + 1 || r.iter().any(|&v| v >= mesh.verts.len()))
    {
        return Err("bevel: invalid rail length or index".into());
    }
    let cycle = if first[n] == second[0] {
        [first, second, third]
    } else {
        [first, third, second]
    };
    let mut ids = Vec::with_capacity(3 * n);
    for (i, rail) in cycle.iter().enumerate() {
        if rail[n] != cycle[(i + 1) % 3][0] {
            return Err("bevel: disconnected rails".into());
        }
        ids.extend_from_slice(&rail[..n]);
    }
    if ids.iter().collect::<std::collections::HashSet<_>>().len() != ids.len() {
        return Err("bevel: coincident rail indices".into());
    }
    let [a, b, c] = cycle.map(|r| mesh.verts[r[0]]);
    let pivot = (a + b + c - vertex) * 0.5;
    let [x, y, z] = [a, b, c].map(|p| p - pivot);
    let volume = x.dot(y.cross(z));
    if !volume.is_finite() || volume.abs() <= 1e-12 * x.len() * y.len() * z.len() {
        return Err("bevel: singular corner basis".into());
    }
    Ok((cycle, pivot))
}

/// Three equal-offset strip ends in patch winding, including both endpoints.
/// The caller has already removed any temporary corner faces.
pub struct InwardCorner<'a> {
    pub vertex: Vec3,
    pub rails: &'a [Vec<usize>],
    pub op_id: u32,
    pub material: u16,
}

/// Join inward square corners together without rescanning the mesh per corner.
/// Only corresponding rail samples share indices. Existing corner layers
/// stay on their own faces. Transfer attributes to new center triangles
/// and compact unused vertices after all other index-based edits.
///
/// Reference: Blender Authors, make_cube_corner_square_in and
/// build_square_in_vmesh in bmesh_bevel.cc (revision above).
pub fn stitch_inward_corners(
    mesh: &mut PolyMesh,
    corners: &[InwardCorner<'_>],
) -> Result<(), String> {
    use std::collections::{HashMap, HashSet};
    if corners.is_empty() {
        return Ok(());
    }
    let mut border = HashMap::new();
    let mut aliases = HashMap::new();
    let mut points = Vec::new();
    let mut triangles = Vec::new();
    for corner in corners {
        let (cycle, pivot) = corner_cycle(mesh, corner.vertex, corner.rails)?;
        let n = cycle[0].len() - 1;
        let half = n / 2;
        let samples = profile(n as u16, 0.).ok_or("bevel: invalid square profile")?;
        for (i, rail) in cycle.iter().enumerate() {
            for pair in rail.windows(2) {
                if border.insert(pair[1], (pair[0], false)).is_some() {
                    return Err("bevel: overlapping corner rails".into());
                }
            }
            let previous = cycle[(i + 2) % 3];
            let start = mesh.verts[rail[0]];
            for k in 1..=half {
                if k * 2 == n {
                    let center = cycle[0][half];
                    if i == 0 {
                        points.push((center, pivot));
                    } else {
                        aliases.insert(rail[k], center);
                    }
                } else {
                    points.push((rail[k], pivot.lerp(start, samples[k].1)));
                    aliases.insert(previous[n - k], rail[k]);
                }
            }
        }
        if n % 2 == 1 {
            triangles.push((cycle.map(|r| r[half]), corner.op_id, corner.material));
        }
    }
    let map = |v: usize| aliases.get(&v).copied().unwrap_or(v);
    let mut seen = HashSet::new();
    for face in &mesh.faces {
        seen.clear();
        for (k, &v) in face.verts.iter().enumerate() {
            if !border.contains_key(&v) {
                continue;
            }
            if !seen.insert(map(v)) {
                return Err("bevel: collapsed strip face".into());
            }
            let w = face.verts[(k + 1) % face.verts.len()];
            if border.get(&w).is_some_and(|&(next, _)| next == v) {
                return Err("bevel: boundary already filled or reversed".into());
            }
            if let Some((next, covered)) = border.get_mut(&v) {
                if w == *next && std::mem::replace(covered, true) {
                    return Err("bevel: duplicate boundary edge".into());
                }
            }
        }
    }
    if border.values().any(|&(_, covered)| !covered) {
        return Err("bevel: missing inward strip boundary".into());
    }
    for (id, p) in points {
        mesh.verts[id] = p;
    }
    for face in &mut mesh.faces {
        for v in &mut face.verts {
            *v = map(*v);
        }
    }
    for ([a, b, c], op, mat) in triangles {
        let id = mesh.add_face(smallvec::smallvec![a, b, c], op, Some("bevel_corner"));
        mesh.faces[id].mat_id = mat;
    }
    Ok(())
}

/// Stitch an equal-offset unit grid to three oriented strip ends. Each rail
/// includes both endpoints and follows the *patch* winding. The caller owns
/// the temporary mesh, removes the old patch, and transfers corner attributes
/// after stitching. The face order follows the input rails for stable binding.
/// Shape zero welds the strips. Compact unused vertices after all joins.
pub fn stitch_tri_corner(
    mesh: &mut PolyMesh,
    vertex: Vec3,
    rails: &[Vec<usize>],
    shape: f32,
    op_id: u32,
    material: u16,
) -> Result<(), String> {
    stitch_corner(mesh, vertex, rails, None, shape, op_id, material)
}

/// Pass one source edge direction per rail to use mesh-space ADJ for a
/// general angle, or None for the regular superellipsoid corner.
pub fn stitch_corner(
    mesh: &mut PolyMesh,
    vertex: Vec3,
    rails: &[Vec<usize>],
    directions: Option<[Vec3; 3]>,
    shape: f32,
    op_id: u32,
    material: u16,
) -> Result<(), String> {
    if shape == 0. && directions.is_none() {
        return stitch_inward_corners(
            mesh,
            &[InwardCorner {
                vertex,
                rails,
                op_id,
                material,
            }],
        );
    }
    let (cycle, pivot) = corner_cycle(mesh, vertex, rails)?;
    let n = cycle[0].len() - 1;
    let [a, b, c] = cycle.map(|r| mesh.verts[r[0]]);
    let [x, y, z] = [a, b, c].map(|p| p - pivot);
    let mut patch = if let Some(mut axes) = directions {
        if cycle[1][0] != rails[1][0] {
            axes.swap(1, 2);
        }
        adj_corner(
            vertex,
            [(a, axes[0]), (b, axes[1]), (c, axes[2])],
            n as u16,
            shape,
        )
    } else {
        tri_corner(n as u16, shape)
    }
    .ok_or("bevel: unsupported corner geometry or profile")?;
    if directions.is_none() {
        for p in &mut patch.verts {
            *p = pivot + x * p.x + y * p.y + z * p.z;
        }
    }
    append_grid(mesh, &cycle, rails, patch, op_id, material);
    Ok(())
}

// The caller supplies complete, internally generated rails in edge order.
// Traverse in boundary order for subdivision, but emit faces in edge order.
pub(crate) fn stitch_fan(
    mesh: &mut PolyMesh,
    vertex: Vec3,
    rails: &[Vec<usize>],
    axes: &[Vec3],
    shape: f32,
    op_id: u32,
    material: u16,
) -> Result<(), String> {
    let n = rails[0].len() - 1;
    let mut starts: std::collections::HashMap<_, _> =
        rails.iter().enumerate().map(|(i, r)| (r[0], i)).collect();
    let mut cycle = Vec::with_capacity(rails.len());
    let mut controls = Vec::with_capacity(rails.len());
    let mut v = rails[0][0];
    for _ in rails {
        let i = starts.remove(&v).ok_or("bevel: disconnected fan")?;
        controls.push((mesh.verts[v], axes[i]));
        cycle.push(&rails[i]);
        v = rails[i][n];
    }
    if v != rails[0][0] {
        return Err("bevel: open fan".into());
    }
    let patch = fullness(n, shape)
        .and_then(|factor| edge_grid(vertex, &controls, n, shape, factor))
        .ok_or("bevel: singular fan")?;
    append_grid(mesh, &cycle, rails, patch, op_id, material);
    Ok(())
}

fn append_grid(
    mesh: &mut PolyMesh,
    cycle: &[&Vec<usize>],
    rails: &[Vec<usize>],
    patch: PolyMesh,
    op_id: u32,
    material: u16,
) {
    let n = cycle[0].len() - 1;
    let mut ids: Vec<_> = cycle.iter().flat_map(|r| r[..n].iter().copied()).collect();
    for (k, &q) in patch.verts.iter().enumerate() {
        if k >= cycle.len() * n {
            ids.push(mesh.add_vert(q));
        } else if k % n != 0 {
            mesh.verts[ids[k]] = q;
        }
    }
    let side = (n / 2) * n.div_ceil(2);
    let mut append = |face: &crate::mesh::Face| {
        let verts: smallvec::SmallVec<[usize; 4]> = face.verts.iter().map(|&v| ids[v]).collect();
        let id = mesh.add_face(verts, op_id, Some("bevel_corner"));
        mesh.faces[id].mat_id = material;
    };
    for rail in rails {
        let i = cycle.iter().position(|r| r[0] == rail[0]).unwrap();
        for face in &patch.faces[i * side..(i + 1) * side] {
            append(face);
        }
    }
    if n % 2 == 1 {
        append(&patch.faces[cycle.len() * side]);
    }
}

/// The regular three-rail grid assumes three similarly oriented turns near
/// a right angle. Reference: tri_corner_test in bmesh_bevel.cc (above).
/// Callers must also verify all three edges are selected at equal offset.
pub fn regular_tri_corner(mesh: &PolyMesh, vertex: usize) -> bool {
    regular_tri_corner_profile(mesh, vertex, 0.5)
}

/// As in tri_corner_test, square profiles use a tighter angular tolerance.
/// For even square grids use mesh-space ADJ directly, regardless of the turn.
pub fn regular_tri_corner_profile(mesh: &PolyMesh, vertex: usize, shape: f32) -> bool {
    if vertex >= mesh.verts.len() {
        return false;
    }
    let mut turns = Vec::with_capacity(3);
    for (i, f) in mesh.faces.iter().enumerate() {
        if let Some(k) = f.verts.iter().position(|&id| id == vertex) {
            let neighbor = f.verts[(k + 1) % f.verts.len()];
            let axis = (mesh.verts[neighbor] - mesh.verts[vertex]).normalized();
            let prev = f.verts[(k + f.verts.len() - 1) % f.verts.len()];
            turns.push((axis, mesh.face_normal(i), neighbor, prev));
        }
    }
    regular_turns(&turns, shape)
}

pub(crate) fn regular_turns(turns: &[(Vec3, Vec3, usize, usize)], shape: f32) -> bool {
    use std::f64::consts::FRAC_PI_4;
    let tolerance = match exponent(shape) {
        None => return false,
        Some(p) if p.is_infinite() => FRAC_PI_4 / 4.,
        _ => FRAC_PI_4,
    };
    if turns.len() != 3 {
        return false;
    }
    let mut sum = 0.;
    for &(axis, normal, next, _) in turns {
        let Some((_, other, _, _)) = turns.iter().find(|(_, _, _, prev)| *prev == next) else {
            return false;
        };
        let angle = normal.cross(*other).dot(axis).atan2(normal.dot(*other));
        if !(angle.abs() > FRAC_PI_4 && angle.abs() < 3. * FRAC_PI_4) {
            return false;
        }
        sum += angle;
    }
    (sum.abs() - 6. * FRAC_PI_4).abs() <= tolerance
}
