//! Non-mutating polygon fits and orientation queries.
//! Callers must validate the affected surface before committing any positions.
//!
//! Based on Blender Authors' Flatten (best fit) and Circularize (fixed center,
//! preserve angles) semantics, bmo_flatten.cc and bmo_circularize.cc,
//! fbe6228777e7, GPL-2.0-or-later. Independent Rust implementation.

use crate::{math::Vec3, mesh::PolyMesh};

fn centered(mesh: &PolyMesh, face: usize, factor: f64) -> Result<Vec<Vec3>, String> {
    let ids = &mesh.faces.get(face).ok_or("missing face")?.verts;
    let mut seen = std::collections::HashSet::new();
    if !(0.0..=1.0).contains(&factor)
        || ids.len() < 4
        || ids
            .iter()
            .any(|&v| !seen.insert(v) || v >= mesh.verts.len() || !mesh.verts[v].is_finite())
    {
        return Err("expected distinct valid vertices and factor in [0, 1]".into());
    }
    let origin = mesh.verts[ids[0]];
    let mut sum = Vec3::ZERO;
    for &v in ids {
        sum += mesh.verts[v] - origin;
    }
    let center = origin + sum / ids.len() as f64;
    let offsets: Vec<_> = ids.iter().map(|&v| mesh.verts[v] - center).collect();
    if offsets.iter().any(|p| !p.len_sq().is_finite()) {
        return Err("non-finite centered coordinates".into());
    }
    Ok(offsets)
}

// One-sided Jacobi SVD. Rotate the basis until the projections are orthogonal.
fn principal_axes(offsets: &[Vec3]) -> Result<[(f64, Vec3); 3], String> {
    let mut axes = [Vec3::X, Vec3::Y, Vec3::Z];
    for _ in 0..16 {
        let mut changed = false;
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            let (u, v) = (axes[i], axes[j]);
            let (mut a, mut b, mut d) = (0., 0., 0.);
            for &p in offsets {
                let (x, y) = (p.dot(u), p.dot(v));
                a += x * x;
                b += x * y;
                d += y * y;
            }
            if b.abs() <= 8. * f64::EPSILON * a.max(d) {
                continue;
            }
            let angle = 0.5 * (2. * b).atan2(d - a);
            let (s, c) = angle.sin_cos();
            axes[i] = u * c - v * s;
            axes[j] = u * s + v * c;
            changed = true;
        }
        if !changed {
            let mut spread = axes.map(|axis| {
                let sum: f64 = offsets.iter().map(|p| p.dot(axis).powi(2)).sum();
                (sum.sqrt(), axis)
            });
            spread.sort_by(|a, b| a.0.total_cmp(&b.0));
            return Ok(spread);
        }
    }
    Err("plane fit did not converge".into())
}

fn least_axis(offsets: &[Vec3]) -> Result<Vec3, String> {
    let spread = principal_axes(offsets)?;
    if !spread[2].0.is_finite() || spread[1].0 - spread[0].0 <= 1e-8_f64.max(spread[2].0 * 1e-6) {
        return Err("no unique best-fit plane".into());
    }
    Ok(spread[0].1.normalized())
}

/// Smooth separable influence over a rectangular footprint in a local plane.
/// The two in-plane directions describe projected coordinates. The second
/// direction and normal face away from the reference independently.
pub struct ProjectedFalloff {
    pub center: Vec3,
    pub normal: Vec3,
    pub along: Vec3,
    pub across: Vec3,
    pub size: [f64; 2],
    pub weights: Vec<f64>,
}

impl ProjectedFalloff {
    /// The active fraction of either axis is centered on its projected bounds.
    /// Input order is retained, including zero weights outside the active area.
    pub fn measure(
        points: &[Vec3],
        reference: Vec3,
        direction: Vec3,
        guide: Vec3,
        fraction: f64,
    ) -> Result<Self, String> {
        if !reference.is_finite()
            || !direction.is_finite()
            || !guide.is_finite()
            || !(fraction > 0. && fraction <= 1.)
        {
            return Err("invalid projected influence".into());
        }
        let center = crate::spatial::Envelope::measure(points.iter().copied())?.center;
        let delta = center - reference;
        let orient = |axis: Vec3| if axis.dot(delta) < 0. { -axis } else { axis };
        let normal = orient(direction.normalized());
        let along = (guide - normal * normal.dot(guide)).normalized();
        let across = orient(normal.cross(along));
        if !delta.is_finite() || !across.is_finite() || across.len_sq() < 0.99 {
            return Err("degenerate projection frame".into());
        }
        let project = |p: Vec3| Vec3::new(p.dot(along), p.dot(across), 0.);
        let bounds = crate::spatial::point_bounds(points.iter().copied().map(project))?;
        let size = [bounds.size().x, bounds.size().y];
        if size.iter().any(|d| !d.is_finite() || *d <= 0.) {
            return Err("empty projected footprint".into());
        }
        let smooth = |offset: f64, width: f64| {
            let unit = 2. * offset / width - 1.;
            let t = (1. - unit.abs() / fraction).clamp(0., 1.);
            t * t * (3. - 2. * t)
        };
        let weights = points
            .iter()
            .map(|&p| {
                let v = project(p) - bounds.min;
                smooth(v.x, size[0]) * smooth(v.y, size[1])
            })
            .collect();
        Ok(Self {
            center,
            normal,
            along,
            across,
            size,
            weights,
        })
    }
}

/// A principal plane viewed along its closest coordinate axis.
/// Sample the longer remaining axis, resolving equal spans in XYZ order.
pub struct AxisSection {
    pub normal: Vec3,
    pub depth: usize,
    pub along: usize,
    pub outward: [bool; 3],
    pub span: f64,
    pub relief: Option<(Vec<f64>, f64)>,
}

pub struct SectionLimits {
    pub min_width: f64,
    pub max_thickness_ratio: f64,
    pub min_aspect: f64,
    pub coverage: f64,
    pub max_step_ratio: f64,
}

impl SectionLimits {
    /// An unsuitable aspect yields no section. An interrupted or steep
    /// profile preserves the frame but supplies no chord measurements.
    pub fn axis_section(
        &self,
        points: &[[f64; 3]],
        facets: impl IntoIterator<Item = [Vec3; 3]>,
        origin: Vec3,
        count: usize,
    ) -> Result<Option<AxisSection>, String> {
        if !origin.is_finite()
            || !self.min_width.is_finite()
            || self.min_width < 0.
            || [self.max_thickness_ratio, self.min_aspect, self.coverage, self.max_step_ratio]
                .iter().any(|&v| !(0.0..=1.0).contains(&v))
        {
            return Err("Invalid section limits".into());
        }
        let axes = principal_extents(points)?;
        let (width, normal) = (axes[1].0, axes[0].1);
        if width <= self.min_width
            || axes[0].0 > width * self.max_thickness_ratio
            || axes[2].0 * self.min_aspect > width
        {
            return Ok(None);
        }
        let frame = crate::spatial::Envelope::measure(points.iter().copied().map(Vec3::from_array))?;
        let outward = (frame.center - origin).to_array().map(|x| x >= 0.);
        let strengths = normal.to_array().map(f64::abs);
        let width = frame.size.to_array();
        let depth = (0..3).rev().max_by(|&a, &b| strengths[a].total_cmp(&strengths[b])).unwrap();
        let along = (0..3).rev().filter(|&k| k != depth)
            .max_by(|&a, &b| width[a].total_cmp(&width[b])).unwrap();
        let span = width[along] * self.coverage;
        let rays = crate::features::SurfaceRays::sections(facets)?;
        let direction = [Vec3::X, Vec3::Y, Vec3::Z][along];
        let trace = rays.section_profile(depth, outward[depth], frame.center, direction, span, count)?;
        let relief = trace.and_then(|samples| {
            if samples.max_step? >= self.max_step_ratio * width[along] {
                return None;
            }
            let values: Vec<_> = samples.offsets.into_iter().collect::<Option<_>>()?;
            let peak = values.iter().fold(0_f64, |best, v| best.max(v.abs()));
            Some((values, peak))
        });
        Ok(Some(AxisSection { normal, depth, along, outward, span, relief }))
    }
}

/// Relief along the major principal direction, measured from the chord
/// between the outer samples. Incomplete cross sections are omitted.
pub struct PrincipalSection {
    pub direction: Vec3,
    pub span: f64,
    pub heights: Vec<f64>,
}

impl PrincipalSection {
    pub fn measure(
        points: &[[f64; 3]],
        facets: impl IntoIterator<Item = [Vec3; 3]>,
        reference: Vec3,
        coverage: f64,
        minimum: f64,
        count: usize,
    ) -> Result<Option<Self>, String> {
        if !reference.is_finite() || !(0.0..=1.0).contains(&coverage)
            || !minimum.is_finite() || minimum <= 0.
        {
            return Err("Invalid principal section".into());
        }
        let [(_, mut normal), _, (length, direction)] = principal_extents(points)?;
        if length < minimum {
            return Ok(None);
        }
        let origin = crate::spatial::Envelope::measure(points.iter().copied().map(Vec3::from_array))?.center;
        if normal.dot(origin - reference) < 0. {
            normal = -normal;
        }
        let side = direction.cross(normal).normalized();
        let local = |v: Vec3| {
            let d = v - origin;
            Vec3::new(d.dot(normal), d.dot(side), d.dot(direction))
        };
        let bounds = crate::spatial::Envelope::measure(
            points.iter().copied().map(Vec3::from_array).map(local),
        )?;
        let span = coverage * length;
        let rays = crate::features::SurfaceRays::sections(facets.into_iter().map(|t| t.map(local)))?;
        let trace = rays.section_profile(0, true, bounds.center, Vec3::Z, span, count)?;
        Ok(trace.and_then(|sample| Some(Self {
            direction,
            span,
            heights: sample.offsets.into_iter().collect::<Option<_>>()?,
        })))
    }
}

/// Principal directions of equally weighted positions, ordered by increasing
/// variance. Each row gives the extent along that direction, not its variance.
/// Repeated values use the projected world axes as a convention only.
/// The largest coordinate of each axis is nonnegative, breaking ties X/Y/Z.
pub fn principal_extents(points: &[[f64; 3]]) -> Result<[(f64, Vec3); 3], String> {
    let center = crate::spatial::landmark_center(points)?;
    let mut tensor = [Vec3::ZERO; 3];
    for &p in points {
        let d = Vec3::from_array(p) - center;
        for (row, factor) in tensor.iter_mut().zip(d.to_array()) {
            *row += d * factor;
        }
    }
    let mut directions = principal_axes(&tensor)?;
    // A repeated eigenvalue fixes a subspace, not a basis. For a tied
    // pair, project the least parallel coordinate axis into that plane.
    let tol = 64. * f64::EPSILON * directions[2].0;
    let low = directions[1].0 - directions[0].0 <= tol;
    let high = directions[2].0 - directions[1].0 <= tol;
    let world = [Vec3::X, Vec3::Y, Vec3::Z];
    if low && high {
        for (row, axis) in directions.iter_mut().zip(world) {
            row.1 = axis;
        }
    } else if low || high {
        let start = usize::from(high);
        let unique = directions[if low { 2 } else { 0 }].1;
        let mut reference = world[0];
        for candidate in &world[1..] {
            if unique.dot(*candidate).abs() + 64. * f64::EPSILON < unique.dot(reference).abs() {
                reference = *candidate;
            }
        }
        let first = (reference - unique * unique.dot(reference)).normalized();
        directions[start].1 = first;
        directions[start + 1].1 = unique.cross(first).normalized();
    }
    for (value, axis) in &mut directions {
        // Resolve sign by the largest component, with X/Y/Z tie order.
        let mut dominant = axis.x;
        for component in [axis.y, axis.z] {
            if component.abs() > dominant.abs() + 64. * f64::EPSILON {
                dominant = component;
            }
        }
        if dominant < 0. {
            *axis = -*axis;
        }
        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        for &p in points {
            let at = (Vec3::from_array(p) - center).dot(*axis);
            low = low.min(at);
            high = high.max(at);
        }
        if !value.is_finite() || !(high - low).is_finite() {
            return Err("unrepresentable principal extent".into());
        }
        *value = high - low;
    }
    Ok(directions)
}

/// Dominant unoriented axis of a collection of polygon area vectors.
/// Each nonzero vector contributes its length times the outer product
/// of its unit direction. Opposite windings reinforce the same axis.
/// Project the hint into the leading subspace (relative cutoff in (0, 1]),
/// then try the largest polygon's direction, breaking equal areas by order.
pub fn principal_normal(areas: &[Vec3], hint: Vec3, cutoff: f64) -> Result<Vec3, String> {
    if !hint.is_finite() || !(cutoff > 0. && cutoff <= 1.) {
        return Err("invalid axis hint or cutoff".into());
    }
    let mut tensor = [Vec3::ZERO; 3];
    let mut largest = 0.;
    let mut direction = Vec3::ZERO;
    for &area in areas {
        let weight = area.len();
        if !weight.is_finite() {
            return Err("invalid polygon area".into());
        }
        if weight == 0. {
            continue;
        }
        let unit = area / weight;
        if weight > largest {
            largest = weight;
            direction = unit;
        }
        for (row, factor) in tensor.iter_mut().zip(unit.to_array()) {
            *row += area * factor;
        }
    }
    if largest == 0. {
        return Err("no nonzero polygon areas".into());
    }
    // A positive semidefinite tensor has singular values equal to its
    // eigenvalues. Only three rows enter the iterative solve.
    let spread = principal_axes(&tensor)?;
    let (peak, axis) = spread[2];
    if !peak.is_finite() || peak <= 0. {
        return Err("invalid normal tensor".into());
    }
    for cue in [hint, direction, axis] {
        let mut projection = Vec3::ZERO;
        for (value, basis) in spread {
            if value >= cutoff * peak {
                projection += basis * basis.dot(cue);
            }
        }
        let length = projection.len();
        if length.is_finite() && length > 1e-8 {
            return Ok(projection / length);
        }
    }
    Err("no finite normal axis".into())
}

impl PolyMesh {
    /// Move a polygon toward the least-squares plane of its vertices with equal
    /// vertex weights. Reject ambiguous plane normals. Factor 1 projects fully.
    pub fn flatten_face_positions(&self, face: usize, factor: f64) -> Result<Vec<Vec3>, String> {
        let offsets = centered(self, face, factor)?;
        let normal = least_axis(&offsets)?;
        Ok(self.faces[face]
            .verts
            .iter()
            .zip(offsets)
            .map(|(&id, p)| self.verts[id] - normal * (factor * p.dot(normal)))
            .collect())
    }

    /// Equalize radii about the centroid, retaining polar angles. Requires a
    /// convex planar even polygon with opposite radii paired within 1e-7 mesh units.
    /// Factor 1 uses the mean radius. No regular spacing or topology change.
    pub fn circularize_face_positions(
        &self,
        face: usize,
        factor: f64,
    ) -> Result<Vec<Vec3>, String> {
        let offsets = centered(self, face, factor)?;
        let n = offsets.len();
        if n % 2 != 0 {
            return Err("expected an even polygon".into());
        }
        let mut area = Vec3::ZERO;
        let mut radius = 0.;
        for (i, &p) in offsets.iter().enumerate() {
            if p.len() <= 1e-7 || (p + offsets[(i + n / 2) % n]).len() > 1e-7 {
                return Err("expected nonzero opposite radius pairs".into());
            }
            area += p.cross(offsets[(i + 1) % n]);
            radius += p.len();
        }
        let normal = area.normalized();
        let mut turn = 0.;
        for (i, &p) in offsets.iter().enumerate() {
            let a = p - offsets[(i + n - 1) % n];
            let b = offsets[(i + 1) % n] - p;
            let cross = a.cross(b).dot(normal);
            if p.dot(normal).abs() > 1e-7 || cross <= 0. {
                return Err("expected a planar convex polygon".into());
            }
            turn += cross.atan2(a.dot(b));
        }
        if (turn - std::f64::consts::TAU).abs() > 1e-6 || !turn.is_finite() {
            return Err("expected a simple loop".into());
        }
        radius /= n as f64;
        Ok(self.faces[face]
            .verts
            .iter()
            .zip(offsets)
            .map(|(&id, p)| self.verts[id] + p * ((radius / p.len() - 1.) * factor))
            .collect())
    }
}
