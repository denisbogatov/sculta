//! Spatial constraint & geometric inspection queries for LLM agents:
//! - `clearance(a, b)`: exact 3D minimum surface distance + collision/overlap detection
//! - `section_z(mesh, z)`: exact 2D horizontal cross-section area, perimeter, loop count, and bounds
//! - `align_mesh` & `place_on_mesh`: relational placement eliminating manual offset arithmetic.

#[path = "pixel_ray.rs"]
pub mod pixel_ray;

use crate::analytic::{ortho_ref_dir, AnalyticSurface};
use crate::bvh4::Bvh4;
use crate::math::{Aabb, Vec3};
use crate::mesh::PolyMesh;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

#[path = "fbx_frame.rs"]
pub mod fbx_frame;
#[path = "interchange.rs"]
pub mod interchange;

/// Whether a clearance evaluation used exact analytic cylinder surfaces or fell back to mesh triangles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClearanceSource {
    Analytic,
    Mesh,
}

impl ClearanceSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Analytic => "analytic",
            Self::Mesh => "mesh",
        }
    }
}

/// Opt-in coaxial analytic clearance report that marks whether exact analytic cylinders
/// or mesh triangle distance produced the result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalyticClearanceReport {
    pub source: ClearanceSource,
    pub min_distance: f64,
    pub intersecting: bool,
    #[serde(default)]
    pub flush_contact: bool,
    /// `|R_bore - R_shaft|` when `source == ClearanceSource::Analytic`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub radius_diff: Option<f64>,
    /// Perpendicular distance between bore and shaft axes when `source == ClearanceSource::Analytic`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub axis_offset: Option<f64>,
    /// Exact analytic bore radius when `source == ClearanceSource::Analytic`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bore_radius: Option<f64>,
    /// Exact analytic shaft radius when `source == ClearanceSource::Analytic`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shaft_radius: Option<f64>,
    pub closest_a: [f64; 3],
    pub closest_b: [f64; 3],
    pub aabb_gap: [f64; 3],
}

impl AnalyticClearanceReport {
    pub fn summary(&self, a_name: &str, b_name: &str) -> String {
        let tag = self.source.as_str();
        let analytic_detail = match (self.radius_diff, self.axis_offset) {
            (Some(rd), Some(ao)) => format!(" radius_diff={rd:.4} axis_offset={ao:.4}"),
            _ => String::new(),
        };
        if self.intersecting {
            format!(
                "clearance({a_name}, {b_name}) [{tag}]: INTERSECTING (min_dist=0.0000{analytic_detail}, aabb_gap=[{:.3},{:.3},{:.3}])",
                self.aabb_gap[0], self.aabb_gap[1], self.aabb_gap[2]
            )
        } else if self.flush_contact {
            format!(
                "clearance({a_name}, {b_name}) [{tag}]: CONTACT (min_dist=0.0000{analytic_detail}, aabb_gap=[{:.3},{:.3},{:.3}])",
                self.aabb_gap[0], self.aabb_gap[1], self.aabb_gap[2]
            )
        } else {
            format!(
                "clearance({a_name}, {b_name}) [{tag}]: CLEAR min_dist={:.4}{analytic_detail} closest_a=[{:.3},{:.3},{:.3}] closest_b=[{:.3},{:.3},{:.3}]",
                self.min_distance,
                self.closest_a[0], self.closest_a[1], self.closest_a[2],
                self.closest_b[0], self.closest_b[1], self.closest_b[2],
            )
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClearanceReport {
    pub min_distance: f64,
    pub intersecting: bool,
    #[serde(default)]
    pub flush_contact: bool,
    pub closest_a: [f64; 3],
    pub closest_b: [f64; 3],
    pub aabb_gap: [f64; 3],
}

impl ClearanceReport {
    pub fn summary(&self, a_name: &str, b_name: &str) -> String {
        if self.intersecting {
            format!(
                "clearance({a_name}, {b_name}): INTERSECTING (min_dist=0.0000, aabb_gap=[{:.3},{:.3},{:.3}])",
                self.aabb_gap[0], self.aabb_gap[1], self.aabb_gap[2]
            )
        } else if self.flush_contact {
            format!(
                "clearance({a_name}, {b_name}): CONTACT (min_dist=0.0000, aabb_gap=[{:.3},{:.3},{:.3}])",
                self.aabb_gap[0], self.aabb_gap[1], self.aabb_gap[2]
            )
        } else {
            format!(
                "clearance({a_name}, {b_name}): CLEAR min_dist={:.4} closest_a=[{:.3},{:.3},{:.3}] closest_b=[{:.3},{:.3},{:.3}]",
                self.min_distance,
                self.closest_a[0], self.closest_a[1], self.closest_a[2],
                self.closest_b[0], self.closest_b[1], self.closest_b[2],
            )
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SectionReport {
    pub z: f64,
    pub area: f64,
    pub perimeter: f64,
    pub loops: usize,
    pub bbox_min: [f64; 2],
    pub bbox_max: [f64; 2],
    pub size: [f64; 2],
}

impl SectionReport {
    pub fn summary(&self, name: &str) -> String {
        format!(
            "section({name}, z={:.3}): loops={} area={:.4} perim={:.4} xy=[{:.3},{:.3}]..[{:.3},{:.3}] size=[{:.3},{:.3}]",
            self.z,
            self.loops,
            self.area,
            self.perimeter,
            self.bbox_min[0], self.bbox_min[1],
            self.bbox_max[0], self.bbox_max[1],
            self.size[0], self.size[1],
        )
    }
}

struct FastTri {
    v: [Vec3; 3],
    aabb: Aabb,
}

fn mesh_tris(m: &PolyMesh) -> Vec<FastTri> {
    let mut out = Vec::with_capacity(m.faces.len() * 2);
    for fi in 0..m.faces.len() {
        for [a, b, c] in m.triangulate_face(fi) {
            let va = m.verts[a];
            let vb = m.verts[b];
            let vc = m.verts[c];
            out.push(FastTri {
                v: [va, vb, vc],
                aabb: Aabb {
                    min: va.min(vb).min(vc),
                    max: va.max(vb).max(vc),
                },
            });
        }
    }
    out
}

#[inline]
fn aabb_dist_sq(a: &Aabb, b: &Aabb) -> f64 {
    let dx = (a.min.x - b.max.x).max(b.min.x - a.max.x).max(0.0);
    let dy = (a.min.y - b.max.y).max(b.min.y - a.max.y).max(0.0);
    let dz = (a.min.z - b.max.z).max(b.min.z - a.max.z).max(0.0);
    dx * dx + dy * dy + dz * dz
}

/// Find a unit normal through a shared corner, positive on all rays of
/// `first` and negative on all rays of `second`. Supply vectors relative to
/// the corner (exclude the corner itself). The clearance is in model units.
/// A witness separates the two convex hulls except at the corner. None is
/// inconclusive, including for invalid input or exhausted search.
pub fn corner_separator(first: &[Vec3], second: &[Vec3], clearance: f64) -> Option<Vec3> {
    if first.is_empty() || second.is_empty() || !clearance.is_finite() || clearance < 0.0 {
        return None;
    }
    let rays: Vec<_> = first
        .iter()
        .copied()
        .chain(second.iter().map(|&v| -v))
        .collect();
    if rays
        .iter()
        .any(|v| !v.is_finite() || !v.len_sq().is_finite() || v.len() <= clearance)
    {
        return None;
    }

    // A strict separator exists when the origin lies outside the convex hull
    // of the signed rays. Move its closest feature toward the worst support
    // point. An exterior closest point in 3D needs at most three vertices.
    let mut feature = vec![rays[0]];
    let mut p = rays[0];
    for _ in 0..64 {
        if p.len_sq() < f64::MIN_POSITIVE {
            return None;
        }
        let n = p / p.len();
        if !n.is_finite() {
            return None;
        }
        let &v = rays.iter().min_by(|a, b| a.dot(n).total_cmp(&b.dot(n)))?;
        if v.dot(n) > clearance {
            return Some(n);
        }
        let mut next = Vec::with_capacity(3);
        let mut best = p.len_sq();
        let mut consider = |q: Vec3, points: &[Vec3]| {
            let d = q.len_sq();
            if d < best {
                best = d;
                p = q;
                next.clear();
                next.extend_from_slice(points);
            }
        };
        consider(v, &[v]);
        for (i, &a) in feature.iter().enumerate() {
            let edge = a - v;
            let t = -v.dot(edge) / edge.len_sq();
            if (0.0..1.0).contains(&t) {
                consider(v + edge * t, &[v, a]);
            }
            for &b in &feature[..i] {
                if edge.cross(b - v).len_sq() > 0.0 {
                    consider(closest_pt_on_tri(Vec3::ZERO, v, a, b), &[v, a, b]);
                }
            }
        }
        if next.is_empty() || best == 0.0 {
            return None;
        }
        feature = next;
    }
    None
}

/// Closest point on triangle `(a, b, c)` to point `p` (Ericson, Real-Time Collision Detection).
#[inline]
pub(crate) fn closest_pt_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

/// Squared distance from `p` to triangle `t` and the barycentric weights of its nearest point,
/// or `None` for a degenerate triangle.
///
/// ```
/// use sculta_core::{math::Vec3, spatial::closest_barycentric_on_tri};
/// let tri = [Vec3::new(0.,0.,0.), Vec3::new(1.,1.,0.), Vec3::new(0.2f32 as f64,0.,0.)];
/// let middle = (tri[1] + tri[2]) * 0.5;
/// assert_eq!(closest_barycentric_on_tri(middle,&tri),Some((0.,[0.,0.5,0.5])));
/// ```
pub fn closest_barycentric_on_tri(p: Vec3, t: &[Vec3; 3]) -> Option<(f64, [f64; 3])> {
    let q = closest_pt_on_tri(p, t[0], t[1], t[2]);
    let (e0, e1, e2) = (t[1] - t[0], t[2] - t[0], q - t[0]);
    let (d00, d01, d11) = (e0.dot(e0), e0.dot(e1), e1.dot(e1));
    let den = d00 * d11 - d01 * d01;
    if !den.is_finite() || den.abs() <= 1e-300 {
        return None;
    }
    // A round trip through the Gram matrix can perturb an exact half by
    // one ulp, enough to flip a tie when narrowing corner data to f32.
    for (i, j) in [(0, 1), (1, 2), (2, 0)] {
        if p == (t[i] + t[j]) * 0.5 && p - t[i] == t[j] - p && !t.contains(&p) {
            let mut weights = [0.; 3];
            weights[i] = 0.5;
            weights[j] = 0.5;
            return Some((0., weights));
        }
    }
    let (d20, d21) = (e2.dot(e0), e2.dot(e1));
    let w1 = ((d11 * d20 - d01 * d21) / den).clamp(0.0, 1.0);
    let w2 = ((d00 * d21 - d01 * d20) / den).clamp(0.0, 1.0 - w1);
    Some(((q - p).len_sq(), [1.0 - w1 - w2, w1, w2]))
}

/// The display sRGB + alpha colors at a triangle's three corners.
pub(crate) type CornerColors = [[f32; 4]; 3];

/// Mix a triangle's corner values in double precision before narrowing or normalizing.
pub(crate) fn mix_corner_values<const N: usize>(w: [f64; 3], c: &[[f32; N]; 3]) -> [f64; N] {
    std::array::from_fn(|k| w[0] * c[0][k] as f64 + w[1] * c[1][k] as f64 + w[2] * c[2][k] as f64)
}

fn mix_corner_colors(w: [f64; 3], c: &CornerColors) -> [f32; 4] {
    mix_corner_values(w, c).map(|v| v as f32)
}

/// The color at `p` of the triangle of `tris` nearest to it, interpolated from its corner colors.
pub(crate) fn nearest_corner_color<'a>(
    p: Vec3,
    tris: impl IntoIterator<Item = (&'a [Vec3; 3], &'a CornerColors)>,
) -> Option<[f32; 4]> {
    let mut best: Option<(f64, [f32; 4])> = None;
    for (t, c) in tris {
        let Some((d, w)) = closest_barycentric_on_tri(p, t) else { continue };
        if best.is_none_or(|(bd, _)| d < bd) {
            best = Some((d, mix_corner_colors(w, c)));
        }
    }
    best.map(|(_, c)| c)
}

/// The corner colors of a mesh, to read the color of its surface nearest to a point: how an
/// operation that rebuilds the faces, such as `decimate()`, carries the colors over.
pub(crate) struct CornerColorField {
    /// Each face triangle.
    tris: Vec<FastTri>,
    /// The corner colors of each triangle in `tris`, when its face has a color per corner.
    colors: Vec<Option<CornerColors>>,
    bvh: SpatialBvh,
}

impl CornerColorField {
    /// `None` when no face of `mesh` has a color per corner.
    pub(crate) fn of(mesh: &PolyMesh) -> Option<Self> {
        let colored = |f: &crate::mesh::Face| !f.colors.is_empty() && f.colors.len() == f.verts.len();
        if !mesh.faces.iter().any(colored) {
            return None;
        }
        let mut tris = Vec::with_capacity(mesh.faces.len() * 2);
        let mut colors = Vec::with_capacity(mesh.faces.len() * 2);
        for (fi, f) in mesh.faces.iter().enumerate() {
            for t in mesh.triangulate_face_corners(fi) {
                let [a, b, c] = t.map(|ci| mesh.verts[f.verts[ci]]);
                tris.push(FastTri { v: [a, b, c], aabb: Aabb { min: a.min(b).min(c), max: a.max(b).max(c) } });
                colors.push(colored(f).then(|| t.map(|ci| f.colors[ci])));
            }
        }
        let bvh = SpatialBvh::build(&tris);
        Some(Self { tris, colors, bvh })
    }

    /// The color at `p`, read on the triangle nearest to `inside` (a point just inside the face
    /// `p` belongs to), or `None` when that triangle has no colors.
    fn color_near(&self, p: Vec3, inside: Vec3) -> Option<[f32; 4]> {
        let ti = self.bvh.nearest_tri(&self.tris, inside)?;
        let (_, w) = closest_barycentric_on_tri(p, &self.tris[ti].v)?;
        Some(mix_corner_colors(w, self.colors[ti].as_ref()?))
    }

    /// Colors every face of `out` from this surface. Each corner takes the color of its nearest
    /// point on the triangle nearest to a point just inside the face, so a corner on a color seam
    /// takes the side its face lies on; a face nearest to faces without colors gets none.
    pub(crate) fn paint(&self, out: &mut PolyMesh) {
        for f in &mut out.faces {
            let inv_n = 1.0 / f.verts.len().max(1) as f64;
            let centroid = f.verts.iter().fold(Vec3::ZERO, |s, &vi| s + out.verts[vi]) * inv_n;
            f.colors.clear();
            for &vi in &f.verts {
                let p = out.verts[vi];
                let Some(c) = self.color_near(p, p + (centroid - p) * 0.01) else {
                    f.colors.clear();
                    break;
                };
                f.colors.push(c);
            }
        }
    }
}

/// Closest pair of points between segments `(p1, q1)` and `(p2, q2)`.
#[inline]
pub(crate) fn closest_pts_seg_seg(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.len_sq();
    let e = d2.len_sq();
    let f = d2.dot(r);
    let (s, t) = if a <= 1e-14 && e <= 1e-14 {
        (0.0, 0.0)
    } else if a <= 1e-14 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= 1e-14 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s = if denom.abs() > 1e-14 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };
    (p1 + d1 * s, p2 + d2 * t)
}

/// A transverse segment can pierce the interior of a face with every vertex
/// and edge pair still a positive distance apart. Coplanar contact is already
/// covered by the vertex/face and edge/edge distance tests below.
fn piercing_point(edges: &[Vec3; 3], face: &[Vec3; 3]) -> Option<Vec3> {
    edge_hits(edges, face, None).next().map(|(_, p, _)| p)
}

/// Parameters for proper surface crossings. Plane depth is in model units,
/// barycentric clearance is dimensionless, and the determinant is cubic.
#[derive(Clone, Copy)]
pub struct CrossingFilter {
    pub depth: f64,
    pub barycentric: f64,
    pub determinant: f64,
}

fn edge_hits<'a>(
    edges: &'a [Vec3; 3],
    face: &'a [Vec3; 3],
    strict: Option<CrossingFilter>,
) -> impl Iterator<Item = (usize, Vec3, f64)> + 'a {
    let normal = (face[1] - face[0]).cross(face[2] - face[0]);
    let heights = edges.map(|p| (p - face[0]).dot(normal));
    (0..3).filter_map(move |i| {
        let j = (i + 1) % 3;
        let (a, b) = (heights[i], heights[j]);
        if a == b || a.min(b) > 0. || a.max(b) < 0. {
            return None;
        }
        let depth = if let Some(filter) = strict {
            let depth = a.abs().min(b.abs()) / normal.len().max(1e-14);
            if (a - b).abs() <= filter.determinant || depth <= filter.depth {
                return None;
            }
            depth
        } else {
            0.
        };
        let p = edges[i].lerp(edges[j], a / (a - b));
        let inside = (0..3).all(|k| {
            let edge = face[(k + 1) % 3] - face[k];
            let side = edge.cross(p - face[k]).dot(normal);
            match strict {
                Some(filter) => side > filter.barycentric * normal.len_sq(),
                None => side >= 0.,
            }
        });
        inside.then_some((i, p, depth))
    })
}

/// A directed edge passing through the interior of a triangle.
/// The input triangle pair stays in left/right order even when the
/// piercing edge belongs to the right triangle.
#[derive(Clone, Copy, Debug)]
pub struct SurfaceCrossing {
    pub pair: [usize; 2],
    pub from_right: bool,
    pub edge: usize,
    pub point: Vec3,
    pub depth: f64,
}

fn overlap_clearance(a: &[Vec3; 3], b: &[Vec3; 3], tolerance: f64) -> bool {
    let edges = |t: &[Vec3; 3]| [t[1] - t[0], t[2] - t[1], t[0] - t[2]];
    let (u, v) = (edges(a), edges(b));
    let separated = |axis: Vec3| {
        let size = axis.len();
        if size < 1e-14 {
            return false;
        }
        let project = |tri: &[Vec3; 3]| {
            let [x, y, z] = tri.map(|p| (p - a[0]).dot(axis));
            (x.min(y).min(z), x.max(y).max(z))
        };
        let ((l0, h0), (l1, h1)) = (project(a), project(b));
        (h0 - l1).min(h1 - l0) <= tolerance * size
    };
    !separated(u[0].cross(u[1]))
        && !separated(v[0].cross(v[1]))
        && !u.iter().any(|e| v.iter().any(|f| separated(e.cross(*f))))
}

impl CrossingFilter {
    /// Contact classifier gap or an explicit minimum penetration, in metres.
    pub fn metres(scale: ContactScale, depth: Option<f64>) -> Self {
        Self {
            depth: depth.unwrap_or(scale.gap),
            barycentric: 1e-6,
            determinant: 1e-13,
        }
    }

    /// Visit proper edge crossings in both directions. Coplanar contact and
    /// grazes within the requested clearance do not qualify. Within each
    /// bounded group of candidate rows, results follow side, edge and input
    /// pair order. Returning false stops the query after the current witness.
    ///
    /// ```
    /// use sculta_core::{spatial::CrossingFilter,math::Vec3};
    /// let a = [[Vec3::ZERO,Vec3::X,Vec3::Y]];
    /// let p = Vec3::new(0.25,0.25,0.);
    /// let b = [[p-Vec3::Z,p+Vec3::Z,Vec3::new(2.,2.,0.)]];
    /// let filter = CrossingFilter {depth:1e-6,barycentric:1e-6,determinant:1e-13};
    /// let mut hits = vec![];
    /// filter.visit(&a,&b,64,1024,|hit| { hits.push(hit); true }).unwrap();
    /// assert!(hits.iter().any(|h| h.from_right && h.point==p && h.depth==1.));
    /// filter.visit(&a,&a,64,1024,|_| panic!("coplanar")).unwrap();
    /// ```
    pub fn visit(
        self,
        left: &[[Vec3; 3]],
        right: &[[Vec3; 3]],
        rows: usize,
        pairs: usize,
        mut emit: impl FnMut(SurfaceCrossing) -> bool,
    ) -> Result<(), String> {
        if rows == 0
            || pairs == 0
            || [self.depth, self.barycentric, self.determinant]
                .iter()
                .any(|&v| !v.is_finite() || v < 0.)
        {
            return Err("invalid crossing query".into());
        }
        let prepare = |input: &[[Vec3; 3]]| -> Result<_, String> {
            if input.len() > u32::MAX as usize {
                return Err("too many triangle rows".into());
            }
            let mut bounds = Aabb::empty();
            let mut tris = Vec::with_capacity(input.len());
            for &v in input {
                let mut aabb = Aabb::empty();
                for p in v {
                    if !p.is_finite() {
                        return Err("nonfinite triangle".into());
                    }
                    aabb.include(p);
                    bounds.include(p);
                }
                tris.push(FastTri { v, aabb });
            }
            Ok((tris, bounds))
        };
        let (a, ab) = prepare(left)?;
        let (b, bb) = prepare(right)?;
        if a.is_empty() || b.is_empty() || !ab.overlaps(&bb, 0.) {
            return Ok(());
        }
        let active: Vec<_> = a
            .iter()
            .enumerate()
            .filter(|(_, t)| t.aabb.overlaps(&bb, 0.))
            .collect();
        let columns = b.iter().filter(|t| t.aabb.overlaps(&ab, 0.)).count();
        let stride = rows.min((pairs / columns.max(1)).max(1));
        let index = SpatialBvh::build(&b);
        let mut ids = Vec::new();
        let mut hits = Vec::new();
        for group in active.chunks(stride) {
            for &(i, first) in group {
                ids.clear();
                index.query_overlap(&first.aabb, &mut ids);
                for &id in &ids {
                    let j = id as usize;
                    let second = &b[j];
                    if !first.aabb.overlaps(&second.aabb, 0.) {
                        continue;
                    }
                    let mut accepted = false;
                    'pair: for from_right in [false, true] {
                        let (u, v) = if from_right {
                            (&second.v, &first.v)
                        } else {
                            (&first.v, &second.v)
                        };
                        for (edge, point, depth) in edge_hits(u, v, Some(self)) {
                            if !accepted && !overlap_clearance(u, v, self.depth) {
                                break 'pair;
                            }
                            accepted = true;
                            hits.push(SurfaceCrossing {
                                pair: [i, j],
                                from_right,
                                edge,
                                point,
                                depth,
                            });
                        }
                    }
                }
            }
            hits.sort_unstable_by_key(|h| (h.from_right, h.edge, h.pair));
            for h in hits.drain(..) {
                if !emit(h) {
                    return Ok(());
                }
            }
        }
        Ok(())
    }
}

/// Accumulate a finite point set without rounding. Empty input yields
/// the empty box used for an absent side of a contact query.
pub fn point_bounds(points: impl IntoIterator<Item = Vec3>) -> Result<Aabb, String> {
    let mut bb = Aabb::empty();
    for p in points {
        if !p.is_finite() {
            return Err("nonfinite bounds input".into());
        }
        bb.include(p);
    }
    Ok(bb)
}

impl crate::mesh::PolyMesh {
    /// Slide from the first endpoint toward its neighbor. Negative values
    /// extrapolate away from the neighbor. The directed order is significant.
    /// Reference: Blender Authors, GPL-2.0-or-later, fbe6228777e7,
    /// transform_mode_vert_slide.cc, applyVertSlide (single edge).
    pub fn directed_slide(&self, [a, b]: [usize; 2], factor: f64) -> Result<Vec3, String> {
        if a == b || a >= self.verts.len() || b >= self.verts.len()
            || !(-0.95..=0.95).contains(&factor)
            || !self.build_adjacency().edge_faces.contains_key(&crate::mesh::edge_key(a, b))
        {
            return Err("Select a directed edge and a slide factor in [-0.95, 0.95]".into());
        }
        let p = self.verts[a].lerp(self.verts[b], factor);
        if !p.is_finite() {
            return Err("Invalid slide position".into());
        }
        Ok(p)
    }

    /// Convert a fraction of the narrowest bounding span to an absolute
    /// symmetry tolerance. Preserve a zero span for exact planar matches.
    pub fn pair_threshold(&self, selection: &[usize], fraction: f64) -> Result<f64, String> {
        if let &[a, b] = selection {
            if (1e-6..=0.05).contains(&fraction)
                && a < self.verts.len() && b < self.verts.len()
                && self.verts[a].x * self.verts[b].x < 0.
            {
                let d = point_bounds(self.verts.iter().copied())?.size();
                let threshold = fraction * d.x.min(d.y).min(d.z);
                if threshold.is_finite() {
                    return Ok(threshold);
                }
            }
        }
        Err("Select one opposite X pair and a minimum-span threshold".into())
    }
}

/// A common spatial subset of multiple point sets, with original sample order.
pub struct CloudRegion {
    pub indices: Vec<usize>,
    pub regions: usize,
}

impl CloudRegion {
    /// Bisect at the widest qualifying gap once per requested axis. Prefer
    /// coverage of the least represented source, then total support. Ties
    /// preserve the first low-to-high partition.
    pub fn select(
        points: &[Vec3],
        sizes: &[usize],
        axes: &[usize],
        minimum: f64,
        fraction: f64,
    ) -> Result<Self, String> {
        if points.is_empty()
            || points.iter().any(|p| !p.is_finite())
            || sizes.iter().try_fold(0usize, |n, m| n.checked_add(*m)) != Some(points.len())
            || axes.len() > 3
            || axes.iter().any(|&a| a > 2)
            || !minimum.is_finite()
            || minimum < 0.
            || !(0.0..=1.0).contains(&fraction)
        {
            return Err("invalid cloud partition".into());
        }
        let source: Vec<_> = sizes
            .iter()
            .enumerate()
            .flat_map(|(i, &n)| std::iter::repeat_n(i, n))
            .collect();
        let mut groups = vec![(0..points.len()).collect::<Vec<_>>()];
        for &axis in axes {
            let at = |i: usize| points[i].to_array()[axis];
            let mut next = Vec::new();
            for group in groups {
                if group.len() >= 4 {
                    let mut line: Vec<_> = group.iter().copied().map(at).collect();
                    line.sort_unstable_by(f64::total_cmp);
                    let mut widest = 0.;
                    let mut cut = 0.;
                    for pair in line.windows(2) {
                        let gap = pair[1] - pair[0];
                        if gap > widest {
                            widest = gap;
                            cut = (pair[0] + pair[1]) * 0.5;
                        }
                    }
                    let extent = line[line.len() - 1] - line[0];
                    if !extent.is_finite() || !cut.is_finite() {
                        return Err("unrepresentable interval".into());
                    }
                    if widest > 0. && widest >= minimum.max(extent * fraction) {
                        let (lo, hi): (Vec<_>, Vec<_>) =
                            group.into_iter().partition(|&i| at(i) <= cut);
                        next.push(lo);
                        if !hi.is_empty() {
                            next.push(hi);
                        }
                        continue;
                    }
                }
                next.push(group);
            }
            groups = next;
        }
        let regions = groups.len();
        let indices = groups
            .into_iter()
            .rev()
            .max_by_key(|ids| {
                let mut counts = vec![0usize; sizes.len()];
                for &i in ids {
                    counts[source[i]] += 1;
                }
                (counts.into_iter().min(), ids.len())
            })
            .unwrap();
        Ok(Self { indices, regions })
    }

    /// Coordinate medians followed by the median Euclidean radius.
    pub fn robust_radius(points: &[Vec3]) -> Result<(Vec3, f64), String> {
        if points.is_empty() || points.iter().any(|p| !p.is_finite()) {
            return Err("expected finite samples".into());
        }
        fn middle(mut v: Vec<f64>) -> f64 {
            v.sort_unstable_by(f64::total_cmp);
            (v[(v.len() - 1) / 2] + v[v.len() / 2]) * 0.5
        }
        let center = Vec3::from_array(std::array::from_fn(|i| {
            middle(points.iter().map(|p| p.to_array()[i]).collect())
        }));
        let radius = middle(points.iter().map(|&p| (p - center).len()).collect());
        if !radius.is_finite() {
            return Err("unrepresentable radius".into());
        }
        Ok((center, radius))
    }
}

/// Summary of the envelope of a nonempty point set in model units.
pub struct Envelope {
    pub bounds: Aabb,
    pub center: Vec3,
    pub size: Vec3,
    pub longest: f64,
    pub shortest: f64,
    pub volume: f64,
    pub is_point: bool,
}

impl Envelope {
    /// A face, edge or point contact has no common interior.
    pub fn shares_interior(&self, other: &Self) -> bool {
        ContactBounds::minimum_overlap(self.bounds, other.bounds) > 0.
    }

    /// A zero-volume box can still contain an extended line or plane.
    ///
    /// ```
    /// use sculta_core::{spatial::Envelope, math::Vec3};
    /// let e = Envelope::measure([Vec3::ZERO, Vec3::X]).unwrap();
    /// assert_eq!((e.longest, e.volume, e.is_point), (1., 0., false));
    /// ```
    pub fn measure(points: impl IntoIterator<Item = Vec3>) -> Result<Self, String> {
        let bounds = point_bounds(points)?;
        let center = bounds.center();
        let size = bounds.size();
        let volume = size.x * size.y * size.z;
        if !bounds.is_valid() || !center.is_finite() || !volume.is_finite() {
            return Err("empty or unrepresentable envelope".into());
        }
        Ok(Self {
            bounds,
            center,
            size,
            longest: size.x.max(size.y).max(size.z),
            shortest: size.x.min(size.y).min(size.z),
            volume,
            is_point: bounds.min == bounds.max,
        })
    }

    /// Keep whole faces inside the padded anchor bounds, in panel order.
    /// For an arch, prefer the side above the axle over the floor and wheel well.
    pub fn nearby_faces(
        &self,
        points: &[Vec3],
        faces: &[Vec<usize>],
        arch: bool,
    ) -> Result<Vec<usize>, String> {
        use crate::boundary::polygon_vector;

        let size = self.size.to_array();
        let axle = size.iter().position(|&s| s == self.shortest).ok_or("invalid anchor")?;
        let pad = self.longest * 0.45;
        let low = self.bounds.min.to_array();
        let high = self.bounds.max.to_array();
        let mut selected = Vec::new();
        for (index, face) in faces.iter().enumerate() {
            if face.len() < 3 {
                return Err("incomplete panel polygon".into());
            }
            let mut inside = true;
            let mut sum = Vec3::ZERO;
            for &id in face {
                let &p = points.get(id).ok_or("missing panel point")?;
                if !p.is_finite() {
                    return Err("nonfinite panel point".into());
                }
                let row = p.to_array();
                inside &= (0..3).all(|i| row[i] >= low[i] - pad && row[i] <= high[i] + pad);
                sum += p;
            }
            if !inside {
                continue;
            }
            if arch {
                let middle = sum / face.len() as f64;
                let offset = (middle - self.center).to_array()[axle];
                if middle.y < self.center.y || offset.abs() > self.longest * 0.3 {
                    continue;
                }
                let ring = face.iter().map(|&id| (points[id] - middle).to_array());
                let normal = Vec3::from_array(polygon_vector(ring, false));
                if !normal.is_finite() || normal.to_array()[axle].abs() <= 0.5 * normal.len() {
                    continue;
                }
            }
            selected.push(index);
        }
        Ok(selected)
    }
}

/// Distance thresholds used by the contact classifier for an AABB pair.
/// A missing set contributes no span to the scale.
#[derive(Clone, Copy, Debug)]
pub struct ContactScale {
    pub gap: f64,
    pub flush: f64,
}

impl ContactScale {
    pub fn from_points(
        a: impl IntoIterator<Item = Vec3>,
        b: impl IntoIterator<Item = Vec3>,
    ) -> Result<Self, String> {
        let scale = Self::from_bounds(point_bounds(a)?, point_bounds(b)?);
        if !scale.flush.is_finite() {
            return Err("contact scale overflow".into());
        }
        Ok(scale)
    }

    pub fn from_bounds(a: Aabb, b: Aabb) -> Self {
        let span = |bb: Aabb| if bb.is_valid() { bb.size().len() } else { 0. };
        let mut union = a;
        if b.is_valid() {
            union.include(b.min);
            union.include(b.max);
        }
        Self {
            gap: 1e-5 * span(a).max(span(b)).clamp(1e-12, 1.),
            flush: 1e-4 * span(union).max(1e-9),
        }
    }
}

/// A measured crossing associated with its two ordered source triangles.
/// The rows identify corresponding features during common rigid movement.
#[derive(Clone, Copy, Debug)]
pub struct CrossingSample {
    pub rows: [usize; 2],
    pub triangles: [[Vec3; 3]; 2],
    pub point: Vec3,
    pub depth: f64,
}

impl CrossingSample {
    fn valid(&self) -> bool {
        self.depth.is_finite()
            && self.depth >= 0.
            && self.point.is_finite()
            && self.triangles.iter().flatten().all(|p| p.is_finite())
    }

    fn same_surfaces(&self, other: &Self, eps: f64) -> bool {
        self.triangles
            .iter()
            .zip(&other.triangles)
            .all(|(a, b)| (0..3).any(|k| (0..3).all(|i| (a[i] - b[(i + k) % 3]).len() <= eps)))
    }

    fn radii(&self) -> [f64; 6] {
        std::array::from_fn(|i| (self.triangles[i / 3][i % 3] - self.point).len())
    }

    /// Bound the correspondence tolerance by both the pair scale and
    /// the allowed position error during replay.
    pub fn within_gap(
        old: &[Self],
        new: &[Self],
        gap: f64,
        position_error: f64,
    ) -> Result<Vec<Option<usize>>, String> {
        if !gap.is_finite() || !position_error.is_finite() {
            return Err("invalid crossing limits".into());
        }
        Self::correspond(old, new, gap.min(position_error))
    }

    /// Return indices into the earlier sample set, consuming each at most once.
    /// Reserve unchanged rows and witnesses first, so a duplicate cannot
    /// steal a later hit. Then prefer the same directed surfaces, then
    /// nearest non-deepening witness, then invariant distances for matching rows.
    /// The caller must provide stable row correspondence for the last rule.
    ///
    /// ```
    /// use sculta_core::{spatial::CrossingSample,math::Vec3};
    /// let p = Vec3::new(0.25,0.25,0.);
    /// let a = CrossingSample { rows:[0,0], point:p, depth:1.,
    ///     triangles:[[Vec3::ZERO,Vec3::X,Vec3::Y],[p-Vec3::Z,p+Vec3::Z,Vec3::new(2.,2.,0.)]] };
    /// let mut copy = a;
    /// copy.rows[0] = 1;
    /// assert_eq!(CrossingSample::correspond(&[a], &[copy,a], 1e-8).unwrap(), [None,Some(0)]);
    /// let mut b = a;
    /// b.point += Vec3::X;
    /// for p in b.triangles.iter_mut().flatten() { *p += Vec3::X; }
    /// assert_eq!(CrossingSample::correspond(&[a], &[b,b], 1e-8).unwrap(), [Some(0),None]);
    /// ```
    pub fn correspond(old: &[Self], new: &[Self], eps: f64) -> Result<Vec<Option<usize>>, String> {
        if !eps.is_finite() || eps < 0. || !old.iter().chain(new).all(Self::valid) {
            return Err("invalid crossing samples".into());
        }
        let max_abs = |p: Vec3| p.x.abs().max(p.y.abs()).max(p.z.abs());
        let center = |s: &Self| {
            let [a, b, c] = s.triangles[0];
            (a + b + c) / 3.
        };
        let centers: Vec<_> = old.iter().map(center).collect();
        let mut used = vec![false; old.len()];
        let mut by_row = std::collections::HashMap::<_, Vec<usize>>::new();
        for (i, sample) in old.iter().enumerate() {
            by_row.entry(sample.rows).or_default().push(i);
        }
        let mut result = vec![None; new.len()];
        for (slot, sample) in result.iter_mut().zip(new) {
            let Some(indices) = by_row.get(&sample.rows) else {
                continue;
            };
            for &i in indices {
                let prior = &old[i];
                if !used[i]
                    && max_abs(prior.point - sample.point) <= eps
                    && (prior.depth - sample.depth).abs() <= eps
                    && sample.same_surfaces(prior, eps)
                {
                    *slot = Some(i);
                    used[i] = true;
                    break;
                }
            }
        }
        for (slot, sample) in result.iter_mut().zip(new) {
            if slot.is_some() {
                continue;
            }
            let origin = center(sample);
            let mut found = None;
            let mut nearest = None;
            let mut distance = f64::INFINITY;
            let mut moving = None;
            let radii = sample.radii();
            for (i, prior) in old.iter().enumerate() {
                if used[i] {
                    continue;
                }
                if max_abs(centers[i] - origin) <= eps && sample.same_surfaces(prior, eps) {
                    found = Some(i);
                    break;
                }
                if prior.depth + eps < sample.depth {
                    continue;
                }
                let d = max_abs(prior.point - sample.point);
                if d <= eps && d < distance {
                    nearest = Some(i);
                    distance = d;
                }
                if moving.is_none()
                    && prior.rows == sample.rows
                    && prior
                        .radii()
                        .iter()
                        .zip(radii)
                        .all(|(x, y)| (x - y).abs() <= eps)
                {
                    moving = Some(i);
                }
            }
            let matched = found.or(nearest).or(moving);
            if let Some(i) = matched {
                used[i] = true;
            }
            *slot = matched;
        }
        Ok(result)
    }
}

/// Broad-phase evidence for two bounds. Negative overlap is separation
/// along at least one world axis. Neither flag proves solid penetration.
#[derive(Clone, Copy, Debug)]
pub struct ContactBounds {
    pub overlap: f64,
    pub separated: bool,
    pub shallow: bool,
}

impl ContactBounds {
    fn minimum_overlap(a: Aabb, b: Aabb) -> f64 {
        let d = a.max.min(b.max) - a.min.max(b.min);
        d.x.min(d.y).min(d.z)
    }

    pub fn between(a: Aabb, b: Aabb) -> Result<Self, String> {
        for bb in [a, b] {
            if !bb.min.is_finite() || !bb.max.is_finite() || !bb.is_valid() {
                return Err("invalid contact bounds".into());
            }
        }
        let flush = ContactScale::from_bounds(a, b).flush;
        let overlap = Self::minimum_overlap(a, b);
        if !overlap.is_finite() || !flush.is_finite() {
            return Err("contact bounds overflow".into());
        }
        Ok(Self {
            overlap,
            separated: overlap < -flush,
            shallow: overlap <= flush,
        })
    }

    /// Check only changed surface rows against each candidate box.
    /// A size change invalidates all row correspondences.
    pub fn reached(
        old: &[[Vec3; 3]],
        current: &[[Vec3; 3]],
        candidates: &[Aabb],
    ) -> Result<Vec<bool>, String> {
        let mut delta = Vec::new();
        for (i, &tri) in current.iter().enumerate() {
            if tri.iter().any(|p| !p.is_finite()) {
                return Err("nonfinite surface".into());
            }
            if old.len() == current.len() && old[i] == tri {
                continue;
            }
            let mut bounds = Aabb::empty();
            for p in tri {
                bounds.include(p);
            }
            delta.push(bounds);
        }
        candidates
            .iter()
            .map(|bb| {
                if !bb.is_valid() || !bb.min.is_finite() || !bb.max.is_finite() {
                    return Err("invalid candidate bounds".into());
                }
                Ok(delta.iter().any(|d| d.overlaps(bb, 0.)))
            })
            .collect()
    }
}

/// Coordinate agreement for a pair of vertices with established identity.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PointAgreement {
    Exact,
    WithinTolerance,
    Different,
}

impl ContactScale {
    /// Compare known correspondences without searching for nearby vertices.
    /// The caller sets an absolute error ceiling in the input length unit.
    ///
    /// ```
    /// use sculta_core::{math::Vec3, spatial::{ContactScale,PointAgreement::*}};
    /// let original=[Vec3::ZERO, Vec3::X, Vec3::Y];
    /// let observed=[Vec3::Y, Vec3::X*1.000001, Vec3::Z];
    /// let ids=[[2,0],[1,1],[0,2]];
    /// assert_eq!(ContactScale::point_agreement(&original,&observed,&ids,5e-6).unwrap(),
    ///     [Exact,WithinTolerance,Different]);
    /// ```
    pub fn point_agreement(
        a: &[Vec3],
        b: &[Vec3],
        pairs: &[[usize; 2]],
        ceiling: f64,
    ) -> Result<Vec<PointAgreement>, String> {
        if !ceiling.is_finite() || ceiling < 0. {
            return Err("invalid distance ceiling".into());
        }
        let scale = Self::from_points(a.iter().copied(), b.iter().copied())?;
        let limit = scale.gap.min(ceiling);
        pairs
            .iter()
            .map(|&[i, j]| {
                let (Some(p), Some(q)) = (a.get(i), b.get(j)) else {
                    return Err("correspondence outside point arrays".into());
                };
                Ok(if p == q {
                    PointAgreement::Exact
                } else if (*p - *q).len() <= limit {
                    PointAgreement::WithinTolerance
                } else {
                    PointAgreement::Different
                })
            })
            .collect()
    }
}

/// Result of a bracketed search, assuming a transition from clear to
/// crossing within the bounded stroke.
#[derive(Clone, Debug)]
pub struct Approach {
    /// Gap-preserving placement. None if there is not enough travel.
    pub travel: Option<f64>,
    pub first_blocked: f64,
    pub witnesses: Vec<SurfaceCrossing>,
}

impl CrossingFilter {
    /// Refine one bracket along a unit approach vector. The maximum-travel
    /// pose must be blocked. This is not a continuous sweep: a thin obstacle
    /// crossed and exited before that pose is not detected.
    ///
    /// ```
    /// use sculta_core::{spatial::CrossingFilter,math::Vec3};
    /// let target = [[Vec3::ZERO,Vec3::X,Vec3::Y]];
    /// let p = Vec3::new(0.25,0.25,0.);
    /// let part = [[p+Vec3::Z,p+Vec3::Z*3.,Vec3::new(2.,2.,3.)]];
    /// let query = CrossingFilter {depth:1e-8,barycentric:1e-6,determinant:1e-13};
    /// let hit = query.approach(&target,&part,-Vec3::Z,2.,1e-4,32,|| false).unwrap().unwrap();
    /// assert!(hit.travel.unwrap()<1. && hit.first_blocked>1.);
    /// ```
    pub fn approach(
        self,
        fixed: &[[Vec3; 3]],
        moving: &[[Vec3; 3]],
        direction: Vec3,
        travel: f64,
        tolerance: f64,
        max_hits: usize,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Option<Approach>, String> {
        if !direction.is_finite()
            || (direction.len_sq() - 1.).abs() > 1e-6
            || !travel.is_finite()
            || travel <= 0.
            || !tolerance.is_finite()
            || tolerance <= 0.
            || max_hits == 0
        {
            return Err("invalid approach limits or direction".into());
        }
        let mut posed = Vec::with_capacity(moving.len());
        let mut probe = |distance: f64| -> Result<Vec<SurfaceCrossing>, String> {
            if cancelled() {
                return Err("cancelled".into());
            }
            let delta = direction * distance;
            posed.clear();
            posed.extend(moving.iter().map(|t| t.map(|p| p + delta)));
            let mut rows = Vec::new();
            self.visit(fixed, &posed, 128, 32768, |h| {
                rows.push(h);
                rows.len() <= max_hits
            })?;
            if rows.len() > max_hits {
                return Err("too many crossings".into());
            }
            Ok(rows)
        };
        let (mut lo, mut hi) = (0., travel);
        let mut witnesses = probe(hi)?;
        if witnesses.is_empty() {
            return Ok(None);
        }
        if !probe(lo)?.is_empty() {
            return Err("approach starts in contact".into());
        }
        while hi - lo > tolerance * 0.05 {
            let mid = lo + (hi - lo) * 0.5;
            if mid == lo || mid == hi {
                return Err("approach precision exhausted".into());
            }
            let hits = probe(mid)?;
            if hits.is_empty() {
                lo = mid;
            } else {
                hi = mid;
                witnesses = hits;
            }
        }
        let offset = lo - tolerance * 0.2;
        let safe = if offset > 0. && probe(offset)?.is_empty() {
            Some(offset)
        } else {
            None
        };
        Ok(Some(Approach {
            travel: safe,
            first_blocked: hi,
            witnesses,
        }))
    }
}

/// Small correction of a face patch on an established mount. Parameters are
/// in metres. Callers must certify the actual tessellation of each trial.
pub struct PatchFit {
    pub vertices: Vec<usize>,
    pub offset: Vec3,
    pub distance: f64,
}

pub enum FitResult {
    Unavailable,
    Blocked(f64),
    Ready(PatchFit),
}

impl PatchFit {
    /// Fit a touched patch along the mount normal. A supplied approach
    /// distance moves inward. Otherwise bracket a clear outward offset.
    pub fn solve(
        points: &[Vec3],
        sizes: &[u32],
        corners: &[u32],
        touched: &[u32],
        normal: Vec3,
        inward: Option<f64>,
        max_travel: f64,
        tolerance: f64,
        replay: f64,
        max_vertices: usize,
        mut blocked: impl FnMut(&[Vec3]) -> Result<bool, String>,
    ) -> Result<FitResult, String> {
        if !normal.is_finite()
            || (normal.len_sq() - 1.).abs() > 1e-6
            || [max_travel, tolerance, replay]
                .iter()
                .any(|&v| !v.is_finite() || v <= 0.)
            || points.iter().any(|p| !p.is_finite())
            || corners.iter().any(|&i| i as usize >= points.len())
        {
            return Err("invalid patch geometry or limits".into());
        }
        let mut start = 0;
        let mut faces = Vec::new();
        for &n in sizes {
            if n < 3 || n as usize > corners.len() - start {
                return Err("invalid patch face".into());
            }
            let end = start + n as usize;
            faces.push(&corners[start..end]);
            start = end;
        }
        if start != corners.len() {
            return Err("unexpected patch corners".into());
        }
        let mut selected = vec![false; points.len()];
        for &index in touched {
            let face = faces.get(index as usize).ok_or("unknown patch face")?;
            for &id in *face {
                selected[id as usize] = true;
            }
        }
        let vertices: Vec<_> = selected
            .iter()
            .enumerate()
            .filter_map(|(i, &on)| on.then_some(i))
            .collect();
        if vertices.is_empty() || vertices.len() > max_vertices || vertices.len() == points.len() {
            return Ok(FitResult::Unavailable);
        }
        let mut shortest = f64::INFINITY;
        for face in faces {
            for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
                let (i, j) = (a as usize, b as usize);
                if selected[i] != selected[j] {
                    shortest = shortest.min((points[i] - points[j]).len());
                }
            }
        }
        let limit = max_travel.min(0.2 * shortest);
        if !shortest.is_finite() || limit < 0.00005 {
            return Ok(FitResult::Unavailable);
        }
        let axis = if inward.is_some() { -normal } else { normal };
        let mut trial = points.to_vec();
        let mut check = |d: f64| -> Result<bool, String> {
            for &id in &vertices {
                trial[id] = points[id] + axis * d;
            }
            blocked(&trial)
        };
        let distance = if let Some(d) = inward {
            if !d.is_finite() {
                return Err("nonfinite approach".into());
            }
            d
        } else {
            let (mut lo, mut hi) = (0., 0.00005);
            while check(hi)? {
                if hi >= limit {
                    return Ok(FitResult::Blocked(limit));
                }
                lo = hi;
                hi = (hi * 3.).min(limit);
            }
            while hi - lo > tolerance * 0.05 {
                let mid = (lo + hi) * 0.5;
                if mid == lo || mid == hi {
                    return Err("patch precision exhausted".into());
                }
                if check(mid)? {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let margin = (tolerance * 0.6).min((tolerance * 0.2).max(6e-6 - hi));
            (hi + margin).min(limit)
        };
        if distance <= replay || distance > limit || check(distance)? {
            return Ok(FitResult::Unavailable);
        }
        Ok(FitResult::Ready(Self {
            vertices,
            offset: axis * distance,
            distance,
        }))
    }
}

/// Index and squared Euclidean distance of the first nearest target.
/// An exact tie retains input order. The horizontal XZ contribution is
/// accumulated before height so a batch and its individual rows agree.
///
/// ```
/// use sculta_core::{spatial::nearest_points,math::Vec3};
/// assert_eq!(nearest_points(&[Vec3::ZERO], &[Vec3::X,-Vec3::X]).unwrap(), [(0,1.)]);
/// ```
pub fn nearest_points(source: &[Vec3], targets: &[Vec3]) -> Result<Vec<(usize, f64)>, String> {
    if targets.is_empty() || !source.iter().chain(targets).all(|p| p.is_finite()) {
        return Err("invalid nearest point input".into());
    }
    source
        .iter()
        .map(|&p| {
            let mut nearest = (0, f64::INFINITY);
            for (i, &other) in targets.iter().enumerate() {
                let d = p - other;
                let squared = d.x * d.x + d.z * d.z + d.y * d.y;
                if squared < nearest.1 {
                    nearest = (i, squared);
                }
            }
            if !nearest.1.is_finite() {
                return Err("point distance overflow".into());
            }
            Ok(nearest)
        })
        .collect()
}

/// Separation between two ordered surface witnesses, independent of solid
/// containment. Direction is always from the first to the second point.
#[derive(Clone, Copy, Debug)]
pub struct WitnessGap {
    pub delta: Vec3,
    pub distance: f64,
    pub within: bool,
}
impl WitnessGap {
    /// Compare metre samples to landmarks stored in micrometres. Count each
    /// sample at most once and keep the unrounded minimum for ordering.
    pub fn landmark_matches(
        samples: &[[f64; 3]],
        landmarks: &[[f64; 3]],
        tolerance: f64,
        radius: f64,
        places: usize,
    ) -> Result<Option<(usize, f64, f64)>, String> {
        if samples.is_empty() || !radius.is_finite() || radius < tolerance {
            return Err("invalid landmark search".into());
        }
        let targets: Vec<_> = landmarks
            .iter()
            .map(|p| Vec3::from_array(p.map(|v| v / 1_000_000.)))
            .collect();
        let mut count = 0;
        let mut minimum = f64::INFINITY;
        for batch in samples.chunks(32) {
            let points: Vec<_> = batch.iter().copied().map(Vec3::from_array).collect();
            for (&point, (id, _)) in points.iter().zip(nearest_points(&points, &targets)?) {
                let gap = Self::measure(point, targets[id], tolerance)?;
                count += usize::from(gap.within);
                minimum = minimum.min(gap.distance);
            }
        }
        if minimum > radius {
            return Ok(None);
        }
        let mut mm = [0.];
        MetricConversion::MetresToMillimetres.convert(&[minimum], &mut mm)?;
        let rounded = crate::packed_decimal::decimal_value(
            mm[0], places, crate::packed_decimal::DecimalTie::Even,
        ).ok_or("invalid landmark precision")?;
        Ok(Some((count, minimum, rounded)))
    }

    /// Classify ordered edge lengths against a fraction of a reference span.
    pub fn above_fraction(
        reference: f64,
        lengths: &[f64],
        fraction: f64,
    ) -> Result<Vec<bool>, String> {
        if [reference, fraction].iter().chain(lengths).any(|&v| !v.is_finite() || v < 0.) {
            return Err("invalid length or fraction".into());
        }
        let threshold = reference * fraction;
        Ok(lengths.iter().map(|&v| v > threshold).collect())
    }

    pub fn measure(a: Vec3, b: Vec3, tolerance: f64) -> Result<Self, String> {
        let delta = b - a;
        let distance = delta.len();
        if !distance.is_finite() || !tolerance.is_finite() || tolerance < 0. {
            return Err("invalid witness distance".into());
        }
        Ok(Self {
            delta,
            distance,
            within: distance <= tolerance,
        })
    }

    /// Compare a pair of finite sample centres using the smaller footprint.
    pub fn within_footprint(
        a: Vec3,
        b: Vec3,
        spans: [f64; 2],
        fraction: f64,
    ) -> Result<bool, String> {
        if spans.iter().any(|v| !v.is_finite() || *v < 0.)
            || !fraction.is_finite()
            || fraction < 0.
        {
            return Err("invalid sample footprint".into());
        }
        let radius = fraction * spans[0].min(spans[1]);
        if !radius.is_finite() {
            return Err("invalid sample separation".into());
        }
        Ok(Self::sample_distance(a, b)? <= radius)
    }

    /// Distance between sample centres, in their original units.
    /// Keep a residual for the squared lengths and refine the square root
    /// once so a rounded distance on the inclusive boundary stays inside.
    pub fn sample_distance(a: Vec3, b: Vec3) -> Result<f64, String> {
        let mut terms = (b - a).to_array().map(f64::abs);
        if terms.iter().any(|v| !v.is_finite()) {
            return Err("invalid sample separation".into());
        }
        terms.sort_by(|x, y| y.total_cmp(x));
        if terms[0] == 0. {
            return Ok(0.);
        }
        // A power-of-two scale preserves all significant bits before squaring.
        let exponent = ((terms[0].to_bits() >> 52) as i32 - 1023).max(-1022);
        let scale = 2f64.powi(-exponent);
        let [first, second, third] = terms.map(|x| x * scale);
        let mut sum = first * first;
        let mut residual = first.mul_add(first, -sum);
        for x in [second, third] {
            let square = x * x;
            let next = sum + square;
            residual += x.mul_add(x, -square) + ((sum - next) + square);
            sum = next;
        }
        let root = sum.sqrt();
        let correction = (-root).mul_add(root, sum) + residual;
        Ok((root + correction / (2. * root)) / scale)
    }

    /// Signed displacement in fixed-point units. Round halfway values to even.
    /// This representation is for interchange, not distance comparisons.
    pub fn ticks(&self, units_per_length: f64) -> Result<[i64; 3], String> {
        if !units_per_length.is_finite() || units_per_length <= 0. {
            return Err("invalid displacement scale".into());
        }
        let scaled = self.delta.to_array().map(|x| (x * units_per_length).round_ties_even());
        let bounds = i64::MIN as f64..-(i64::MIN as f64);
        if !scaled.iter().all(|v| bounds.contains(v)) {
            return Err("displacement outside signed range".into());
        }
        Ok(scaled.map(|v| v as i64))
    }

    /// Reduce ordered candidates, preserving the earlier pair at equal distance.
    pub fn closest(pairs: &[[Vec3; 2]], tolerance: f64) -> Result<(usize, Self), String> {
        Self::select(pairs, tolerance, |a, b| a < b)
    }

    /// Maximum separation, resolving equal distances by first occurrence.
    pub fn farthest(pairs: &[[Vec3; 2]], tolerance: f64) -> Result<(usize, Self), String> {
        Self::select(pairs, tolerance, |a, b| a > b)
    }

    fn select(
        pairs: &[[Vec3; 2]],
        tolerance: f64,
        better: impl Fn(f64, f64) -> bool,
    ) -> Result<(usize, Self), String> {
        let mut best: Option<(usize, Self)> = None;
        for (i, &[a, b]) in pairs.iter().enumerate() {
            let gap = Self::measure(a, b, tolerance)?;
            if best.is_none_or(|(_, prior)| better(gap.distance, prior.distance)) {
                best = Some((i, gap));
            }
        }
        best.ok_or_else(|| "missing witness pair".into())
    }
}

/// Lower bound on Euclidean surface distance, squared and in model units.
/// A zero value alone does not establish contact.
pub fn box_gap(a: Aabb, b: Aabb) -> Result<[f64; 2], String> {
    for bb in [a, b] {
        if !bb.min.is_finite() || !bb.max.is_finite() || !bb.is_valid() {
            return Err("invalid distance bounds".into());
        }
    }
    let gap = aabb_dist_sq(&a, &b);
    if gap.is_finite() {
        Ok([gap, gap.sqrt()])
    } else {
        Err("box distance overflow".into())
    }
}

/// Ordered part descriptors based on local proportions. Bounds are center XYZ then size XYZ
/// in one common unit. Metadata holds polygon count and a named-pane flag.
/// The output is [role, longitudinal direction, lateral direction] per input row.
pub struct PartRoles;

impl PartRoles {
    pub fn classify(
        bounds: &[[f64; 6]],
        metadata: &[[usize; 2]],
        out: &mut [[u8; 3]],
    ) -> Result<(), String> {
        const PANE: u8 = 0;
        const BAR: u8 = 1;
        const PANEL: u8 = 2;
        const SOLID: u8 = 3;
        const BODY: u8 = 4;
        const WHEEL: u8 = 5;
        const MIRROR: u8 = 6;
        const WIPER: u8 = 7;

        if bounds.is_empty() || bounds.len() != metadata.len() || bounds.len() != out.len() {
            return Err("Invalid part descriptor lengths".into());
        }
        let mut body = 0;
        let mut largest = -1.;
        for (i, row) in bounds.iter().enumerate() {
            let volume = row[3] * row[4] * row[5];
            if !volume.is_finite()
                || row.iter().any(|v| !v.is_finite())
                || row[3..].iter().any(|&v| v < 0.)
                || metadata[i][1] > 1
            {
                return Err("Invalid part descriptor".into());
            }
            // Strict comparison retains the first largest part on ties.
            if volume > largest {
                body = i;
                largest = volume;
            }
        }
        let base = bounds[body];
        let width = usize::from(base[3] >= base[4]);
        let length = 1 - width;
        let (w, l, h) = (base[3 + width], base[3 + length], base[5]);
        let mut candidates = Vec::new();
        let mut quadrants = 0u8;
        let mut fittings = 0;
        let mut evidence = 0u8;
        for (i, row) in bounds.iter().enumerate() {
            let [faces, pane] = metadata[i];
            if pane == 1 {
                out[i] = [PANE, 0, 0];
                continue;
            }
            let (dx, dy, dz) = (row[3 + width], row[3 + length], row[5]);
            let mut size = [dx, dy, dz];
            size.sort_by(f64::total_cmp);
            let [s, m, b] = size;
            let shape = if m < 0.28 * b {
                BAR
            } else if s < 0.2 * m {
                PANEL
            } else {
                SOLID
            };
            out[i] = [shape, 0, 0];
            if i == body || w == 0. || l == 0. || h == 0. || l < 1.25 * w {
                continue;
            }
            let side = (row[width] - base[width]) / w;
            let along = (row[length] - base[length]) / l;
            let height = (row[2] - base[2]) / h;
            let lateral = side.abs();
            let kind = if 0.23 < lateral
                && lateral < 0.78
                && height < -0.13
                && 0.08 * l < dy
                && dy < 0.38 * l
                && 0.86 * dy < dz
                && dz < 1.16 * dy
                && dx < 0.78 * dy
                && faces >= 8
            {
                let quadrant = 2 * u8::from(side > 0.) + u8::from(along > 0.);
                quadrants |= 1 << quadrant;
                WHEEL
            } else if 0.02 < height && height < 0.41 && along.abs() < 0.36 {
                let fitting = if lateral > 0.39 && b < 0.23 * w && dx > 0.035 * w {
                    MIRROR
                } else if lateral < 0.33 && 0.15 * w < dx && dx < 0.66 * w && dx > 3. * dy.max(dz) {
                    WIPER
                } else {
                    continue;
                };
                fittings += 1;
                if along.abs() > 0.05 {
                    evidence |= if along > 0. { 1 } else { 2 };
                }
                fitting
            } else {
                continue;
            };
            candidates.push((i, kind, side, along));
        }
        if quadrants != 0b1111 {
            return Ok(());
        }
        out[body] = [BODY, 0, 0];
        let front = match (fittings >= 2, evidence) {
            (true, 1) => 1.,
            (true, 2) => -1.,
            _ => 0.,
        };
        // 1..4 = X-, X+, Y-, Y+. 5/6 = rear/front or left/right.
        let axis = |index: usize, value: f64| 1 + 2 * index as u8 + u8::from(value > 0.);
        for (i, kind, side, along) in candidates {
            let end = if kind != WHEEL {
                0
            } else if front == 0. {
                axis(length, along)
            } else {
                5 + u8::from(along * front > 0.)
            };
            let lateral = if front == 0. {
                axis(width, side)
            } else {
                5 + u8::from(side * front * if width == 0 { 1. } else { -1. } > 0.)
            };
            out[i] = [kind, end, lateral];
        }
        Ok(())
    }
}

/// Symmetry inferred from at least two labelled pairs. The geometry is a
/// hint for inspection, never a constraint on unpaired objects.
pub struct PairedCenters {
    pub axis: usize,
    pub plane: f64,
    pub same_side: Vec<bool>,
    pub missing: Vec<Option<[f64; 3]>>,
}

fn strongest_component(values: [f64; 3]) -> usize {
    (1..3).fold(0, |best, k| if values[k].abs() > values[best].abs() { k } else { best })
}

impl PairedCenters {
    pub fn inspect(
        pairs: &[[[f64; 3]; 2]],
        singles: &[[f64; 3]],
    ) -> Result<Option<Self>, String> {
        if pairs.len() < 2 || pairs.iter().flatten().chain(singles).flatten().any(|x| !x.is_finite()) {
            return Err("expected finite centers and at least two pairs".into());
        }
        let median = pair_median;
        let axis = strongest_component(std::array::from_fn(|k| {
            median(pairs.iter().map(|[a, b]| a[k] - b[k]).collect())
        }));
        let plane = Self::axis_plane(pairs, axis);
        let spacing = median(pairs.iter().map(|[a, b]| (a[axis] - b[axis]).abs()).collect());
        if !plane.is_finite() || !spacing.is_finite() { return Err("pair spacing overflow".into()); }
        if spacing < 1e-3 { return Ok(None); }
        let same_side = pairs.iter().map(|[a, b]| {
            (a[axis] - plane) * (b[axis] - plane) >= 0.
                && (a[axis] - b[axis]).abs() < spacing * 0.25
        }).collect();
        let missing = singles.iter().map(|&p| {
            if (p[axis] - plane).abs() <= 0.2 * spacing { return None; }
            let mut other = p;
            other[axis] = 2. * plane - p[axis];
            Some(other)
        }).collect();
        Ok(Some(Self { axis, plane, same_side, missing }))
    }
}

/// A view direction, crop and stable location bucket in assembly units.
pub struct InspectionFrame {
    pub center: [f64; 3],
    pub direction: (usize, bool),
    pub span: f64,
    pub bucket: [f64; 3],
}

impl Envelope {
    pub fn inspection_frame(&self, points: &[[f64; 3]]) -> Result<InspectionFrame, String> {
        let local = Envelope::measure(points.iter().copied().map(Vec3::from_array))?;
        let span = self.longest.max(1e-5);
        let delta = (local.center - self.center).to_array();
        let direction = std::array::from_fn(|k| delta[k] / self.size.to_array()[k].max(1.));
        let axis = strongest_component(direction);
        let center = local.center.to_array();
        Ok(InspectionFrame {
            center,
            direction: (axis, direction[axis] > 0.),
            span: (local.longest * 1.45).max(span * 0.08).max(0.1),
            bucket: center.map(|x| (x / (0.03 * span)).round_ties_even()),
        })
    }

    pub fn mount_gap(&self, child: [[f64; 3]; 2], parent: [[f64; 3]; 2]) -> Result<Option<f64>, String> {
        let a = Envelope::measure(child.map(Vec3::from_array))?;
        let b = Envelope::measure(parent.map(Vec3::from_array))?;
        let gap = box_gap(a.bounds, b.bounds)?[1];
        Ok((gap > (0.01 * self.longest.max(1e-5)).max(0.2 * a.size.len())).then_some(gap))
    }
}

/// Stored positions in millimetres and exact one-micron cells used to
/// compare part boundaries independently of mesh-local vertex numbers.
pub struct SurfaceCells {
    pub mm: Vec<[f64; 3]>,
    pub cells: Vec<[i64; 3]>,
    pub starts: Vec<usize>,
    pub bounds: [[f64; 3]; 2],
}

/// Choose the first minimum per polygon, keeping input order on ties.
fn directed_starts<T: PartialOrd>(keys: &[T], faces: &[Vec<usize>]) -> Result<Vec<usize>, String> {
    let mut starts = Vec::with_capacity(faces.len());
    for ring in faces {
        if ring.len() < 3 || ring.iter().any(|&v| v >= keys.len()) {
            return Err("invalid surface ring".into());
        }
        let mut first = 0;
        for i in 1..ring.len() {
            let order = keys[ring[i]].partial_cmp(&keys[ring[first]]).ok_or("unordered corner")?;
            if order.is_lt() {
                first = i;
            }
        }
        starts.push(first);
    }
    Ok(starts)
}

/// Rotate each directed loop by its vertex keys without rounding, sorting
/// faces, or reversing their winding. Return the original vertex addresses.
pub fn directed_rings<T: PartialOrd>(
    keys: &[T],
    mut faces: Vec<Vec<usize>>,
) -> Result<Vec<Vec<usize>>, String> {
    let starts = directed_starts(keys, &faces)?;
    for (ring, start) in faces.iter_mut().zip(starts) {
        ring.rotate_left(start);
    }
    Ok(faces)
}

impl SurfaceCells {
    pub fn measure(points: &[Vec3], faces: &[Vec<usize>]) -> Result<Self, String> {
        let mut mm = Vec::with_capacity(points.len());
        let mut cells = Vec::with_capacity(points.len());
        for &p in points {
            let at = p * 1000.;
            let cell = grid_cell(at, 1000.)?.to_array();
            if cell.iter().any(|&v| v < i64::MIN as f64 || v >= -(i64::MIN as f64)) {
                return Err("surface coordinate exceeds micron grid".into());
            }
            mm.push(at.to_array());
            cells.push(cell.map(|v| v as i64));
        }
        let bounds = point_bounds(mm.iter().copied().map(Vec3::from_array))?;
        let starts = directed_starts(&cells, faces)?;
        Ok(Self { mm, cells, starts, bounds: [bounds.min.to_array(), bounds.max.to_array()] })
    }

    /// Keep repeated face corners in the fit. Unlike opposite contact faces,
    /// a shared patch must have three independent centered directions.
    pub fn shared_bounds(cells: &[[i64; 3]]) -> Result<Option<[[f64; 3]; 2]>, String> {
        if cells.len() < 4 { return Ok(None); }
        let mut rows: Vec<_> = cells.iter().map(|p| p.map(|x| x as f64 / 1000.)).collect();
        let bounds = point_bounds(rows.iter().copied().map(Vec3::from_array))?;
        let center = centroid(&rows);
        for p in &mut rows { *p = (Vec3::from_array(*p) - center).to_array(); }
        let (_, lengths) = orthogonal_columns(&mut rows)?;
        Ok(lengths.iter().all(|&x| x > 0.01).then_some([bounds.min.to_array(), bounds.max.to_array()]))
    }
}

pub struct Terminal {
    pub center: Vec3,
    pub normal: Vec3,
    pub radius: f64,
    pub sectors: usize,
    pub size: Vec3,
}

impl Envelope {
    /// Distinguish parallel mouths at one end of the assembly from a pair
    /// on similarly sized supports. Part names and system policy stay outside.
    pub fn terminal_alignment(&self, pair: &[Terminal; 2]) -> Result<Option<(usize, bool, bool)>, String> {
        let [a, b] = pair;
        if pair.iter().any(|t| !t.center.is_finite() || !t.normal.is_finite() || !t.size.is_finite()
            || !t.radius.is_finite() || t.radius <= 0. || t.sectors < 6)
        {
            return Err("invalid terminal measurements".into());
        }
        let big = a.radius.max(b.radius);
        let small = a.radius.min(b.radius);
        if a.normal.dot(b.normal) < 0.94 || big > 2. * small { return Ok(None); }
        let span = self.longest.max(1e-5);
        let axis = strongest_component(a.normal.to_array());
        let positive = a.normal.to_array()[axis] > 0.;
        let end = if positive { self.bounds.max } else { self.bounds.min }.to_array()[axis];
        let host = |t: &Terminal| t.size.to_array().iter().any(|&v| v > 0.55 * span);
        if pair.iter().any(|t| (t.center.to_array()[axis] - end).abs() > 0.12 * span)
            || (a.center - b.center).dot(a.normal).abs() > (3. * big).max(0.04 * span)
            || host(a) == host(b)
        {
            return Ok(None);
        }
        Ok(Some((axis, positive, big / small > 1.16 || a.sectors != b.sectors)))
    }
}

/// Side-elevation landmarks at both ends of each extreme Y band.
pub struct Elevation {
    pub tips: [[f64; 2]; 4],
    pub anchors: [[f64; 3]; 4],
    pub slope: [f64; 2],
    pub height: f64,
}

pub struct ElevationOffset {
    pub tip: usize,
    pub difference: [f64; 2],
    pub delta: [f64; 3],
    pub radius: f64,
    pub span: f64,
    pub pin: f64,
}

impl Elevation {
    pub fn measure(points: &[Vec3]) -> Result<Option<Self>, String> {
        if points.is_empty() { return Ok(None); }
        let mm: Vec<_> = points.iter().map(|&p| p * 1000.).collect();
        let bounds = point_bounds(mm.iter().copied())?;
        let height = bounds.size().y;
        if height < 0.01 || bounds.size().z < 0.01 { return Ok(None); }
        let mut tips = [[0.; 2]; 4];
        for (i, y) in [bounds.max.y, bounds.min.y].into_iter().enumerate() {
            let mut band = mm.iter().filter(|p| (p.y - y).abs() <= 0.04 * height);
            let mut first = band.next().ok_or("missing elevation band")?;
            let mut last = first;
            for p in band {
                if p.z < first.z { first = p; }
                if p.z > last.z { last = p; }
            }
            tips[2*i] = [first.y, first.z];
            tips[2*i+1] = [last.y, last.z];
        }
        let anchors = tips.map(|[y, z]| {
            let distance = |p: &Vec3| (p.y - y).hypot(p.z - z);
            let nearest = mm.iter().map(distance).fold(f64::INFINITY, f64::min);
            let mut sum = Vec3::ZERO;
            let mut count = 0;
            for p in &mm {
                if distance(p) <= nearest + 0.5 {
                    sum += *p;
                    count += 1;
                }
            }
            (sum / count as f64).to_array()
        });
        let center = mm.iter().fold(Vec3::ZERO, |s, &p| s + p) / mm.len() as f64;
        let mut yz: Vec<_> = mm.iter().map(|p| [p.y - center.y, p.z - center.z, 0.]).collect();
        let x: Vec<_> = mm.iter().map(|p| [p.x - center.x, 0., 0.]).collect();
        let (axes, lengths) = orthogonal_columns(&mut yz)?;
        let cutoff = lengths.into_iter().fold(0., f64::max) * mm.len().max(2) as f64 * f64::EPSILON;
        let fit = column_fit(axes, lengths, cutoff, &yz, &x);
        Ok(Some(Self { tips, anchors, slope: [fit[0][0], fit[1][0]], height }))
    }

    /// Compare facing panels corner for corner, or the two ends of a seam.
    /// The proposed move stays in the receiving panel's fitted plane.
    pub fn difference(&self, first: [[f64; 2]; 4], seam: bool) -> Result<Option<ElevationOffset>, String> {
        if first.iter().chain(&self.tips).flatten().chain(&self.slope).any(|x| !x.is_finite())
            || !self.height.is_finite() || self.height < 0.01
        {
            return Err("invalid elevation comparison".into());
        }
        let (tip, difference, shift) = if seam {
            let gap = [self.tips[0][0] - first[1][0], self.tips[2][0] - first[3][0]];
            let i = usize::from(gap[1].abs() > gap[0].abs());
            if gap[i].abs() <= 0.5 { return Ok(None); }
            (2 * i, gap, [-gap[i], 0.])
        } else {
            let mut peak = 0.5;
            let mut best = None;
            for (i, (a, b)) in first.iter().zip(&self.tips).enumerate() {
                let [y, z] = [b[0] - a[0], b[1] - a[1]];
                let d = y.hypot(z);
                if d > peak {
                    peak = d;
                    best = Some((i, [y, z], [-y, -z]));
                }
            }
            let Some(found) = best else { return Ok(None); };
            found
        };
        let dx = self.slope[0] * shift[0] + self.slope[1] * shift[1];
        let delta = Vec3::new(dx, shift[0], shift[1]);
        let radius = (self.height * 0.3).max(delta.len() * 4.).max(0.5);
        Ok(Some(ElevationOffset {
            tip, difference, delta: delta.to_array(), radius, span: radius * 4.5, pin: radius * 0.2,
        }))
    }
}

/// Describe points, undirected segments and oriented polygons in one bounding box.
/// Coordinates use per-axis fractions. Feature lengths use the box diagonal.
pub struct RelativeBasis {
    origin: [f64; 3],
    scale: [f64; 3],
    diagonal: f64,
}

impl RelativeBasis {
    pub fn from_points(points: &[[f64; 3]]) -> Result<Self, String> {
        let bounds = point_bounds(points.iter().copied().map(Vec3::from_array))?;
        let size = bounds.size();
        let diagonal = size.len();
        if !diagonal.is_finite() {
            return Err("relative basis: unrepresentable diagonal".into());
        }
        Ok(Self {
            origin: bounds.min.to_array(),
            scale: size.to_array().map(|x| x.max(1e-12)),
            diagonal: diagonal.max(1e-12),
        })
    }

    /// Return the mean relative position, unit direction and relative length
    /// (square root of area for polygons). A zero direction remains zero.
    pub fn describe(
        &self,
        row: &[[f64; 3]],
        window: Option<([f64; 3], f64)>,
    ) -> Result<Option<[f64; 7]>, String> {
        if row.is_empty() || row.iter().flatten().any(|x| !x.is_finite()) {
            return Err("relative basis: expected finite points".into());
        }
        let mut center = [0.; 3];
        for point in row {
            for axis in 0..3 {
                center[axis] += (point[axis] - self.origin[axis]) / self.scale[axis];
            }
        }
        let center = center.map(|v| v / row.len() as f64);
        if let Some((at, radius)) = window {
            if !radius.is_finite() || radius < 0. || at.iter().any(|x| !x.is_finite()) {
                return Err("relative basis: invalid search window".into());
            }
            if (0..3).any(|axis| (center[axis] - at[axis]).abs() > radius + 1e-10) {
                return Ok(None);
            }
        }
        let vector = match row {
            [_] => Vec3::ZERO,
            [a, b] => Vec3::from_array(std::array::from_fn(|i| (a[i] - b[i]).abs())),
            _ => Vec3::from_array(crate::boundary::polygon_vector(row.iter().copied(), true)),
        };
        let norm = vector.len();
        let length = if row.len() > 2 { (norm * 0.5).sqrt() } else { norm };
        let dir = vector / norm.max(1e-15);
        let [x, y, z] = center;
        let values = [x, y, z, dir.x, dir.y, dir.z, length / self.diagonal];
        if values.iter().any(|x| !x.is_finite()) {
            return Err("relative basis: invalid measurement".into());
        }
        Ok(Some(values))
    }
}

/// Relative distance limits evaluated in the units of a measured envelope.
/// Each limit takes an absolute floor, a fraction and a shortest-axis flag.
pub struct ExtentBands {
    pub frame: Envelope,
    pub limits: Vec<f64>,
}

impl ExtentBands {
    pub fn measure(
        corners: [[f64; 3]; 2], scale: f64, bands: &[(f64, f64, bool)],
    ) -> Result<Self, String> {
        if !(scale > 0. && scale.is_finite()) || corners[0].iter().zip(corners[1]).any(|(a, b)| *a > b) {
            return Err("invalid scale or reversed extents".into());
        }
        let frame = Envelope::measure(corners.map(|p| Vec3::from_array(p) * scale))?;
        let mut limits = Vec::with_capacity(bands.len());
        for &(floor, factor, shortest) in bands {
            let dimension = if shortest { frame.shortest } else { frame.longest };
            let relative = factor * dimension;
            if !floor.is_finite() || floor < 0. || factor < 0. || !relative.is_finite() {
                return Err("invalid extent band".into());
            }
            limits.push(floor.max(relative));
        }
        Ok(Self { frame, limits })
    }

    /// Find a robust reflection plane on an explicit axis. With insufficient
    /// midpoints use the largest reference if unpaired, or zero if paired.
    pub fn reflection_mm(
        frames: &[Self], pairs: &[[usize; 2]], axis: usize,
    ) -> Result<(usize, f64, Vec<f64>), String> {
        if frames.is_empty() || axis >= 3 {
            return Err("invalid reflection set".into());
        }
        let mut largest = 0;
        for (i, row) in frames.iter().enumerate() {
            if row.frame.volume > frames[largest].frame.volume { largest = i; }
        }
        let center = |i: usize| frames[i].frame.center.to_array();
        let mut centers = Vec::with_capacity(pairs.len());
        let mut limits = Vec::with_capacity(pairs.len());
        let mut paired = false;
        for &[a, b] in pairs {
            if a == b || a >= frames.len() || b >= frames.len() {
                return Err("invalid reflection pair".into());
            }
            paired |= a == largest || b == largest;
            centers.push([center(a), center(b)]);
            limits.push(frames[a].pair_tolerance_mm(&frames[b]));
        }
        let plane = if centers.len() < 3 {
            if paired { 0. } else { center(largest)[axis] }
        } else {
            PairedCenters::axis_plane(&centers, axis)
        };
        if !plane.is_finite() { return Err("invalid reflection plane".into()); }
        Ok((largest, plane, limits))
    }

    /// Five percent of the larger span, with a five millimetre floor.
    fn pair_tolerance_mm(&self, other: &Self) -> f64 {
        (0.05 * self.frame.longest.max(other.frame.longest)).max(5.)
    }

    /// A strictly separating plane excludes both touching and crossing bounds.
    pub fn separated_mm(
        frames: &[Self; 2], axis: usize, plane: f64,
    ) -> Result<Option<(usize, f64)>, String> {
        if axis >= 3 || !plane.is_finite() { return Err("invalid separation plane".into()); }
        Ok((0..2).find(|&i| {
            frames[i].frame.bounds.max.to_array()[axis] < plane
                && frames[1-i].frame.bounds.min.to_array()[axis] > plane
        }).map(|i| (i, frames[0].pair_tolerance_mm(&frames[1]))))
    }
}

impl PairedCenters {
    fn axis_plane(pairs: &[[[f64; 3]; 2]], axis: usize) -> f64 {
        pair_median(pairs.iter().map(|[a, b]| (a[axis] + b[axis]) * 0.5).collect())
    }
}

fn pair_median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    (values[(n - 1) / 2] + values[n / 2]) * 0.5
}

/// Compare two banks of supports in an X-lateral, Y-up coordinate system.
/// Stations correspond by increasing Z within each bank. Orientation is
/// unsigned: reversing a fitted principal axis does not change alignment.
pub struct SupportSpread {
    pub height: f64,
    pub lateral: f64,
    pub longitudinal: f64,
    pub angle_degrees: f64,
    pub deviation: f64,
    pub witness: [f64; 3],
}

impl SupportSpread {
    pub fn clearance_mm(spans: Vec<f64>) -> Result<f64, String> {
        if spans.is_empty() || spans.iter().any(|&v| !v.is_finite() || v < 0.) {
            return Err("invalid support spans".into());
        }
        Ok((0.03 * pair_median(spans)).max(3.))
    }

    pub fn measure(
        clouds: &[Vec<[f64; 3]>], scale: f64, plane: f64,
    ) -> Result<Self, String> {
        if clouds.is_empty() || clouds.len() % 2 != 0 || !plane.is_finite()
            || !scale.is_finite() || scale <= 0.
        {
            return Err("expected two equally populated support banks".into());
        }
        let mut contacts = Vec::new();
        let mut centers = Vec::new();
        let mut heights = Vec::new();
        let mut axes: Vec<Vec3> = Vec::new();
        let mut skew = 0_f64;
        for cloud in clouds {
            if cloud.len() < 3 { return Err("insufficient support samples".into()); }
            let mut rows: Vec<_> = cloud.iter()
                .map(|&p| (Vec3::from_array(p) * scale).to_array()).collect();
            let frame = Envelope::measure(rows.iter().copied().map(Vec3::from_array))?;
            let lowest = rows.iter().find(|p| p[1] == frame.bounds.min.y)
                .ok_or("missing support contact")?;
            contacts.push(*lowest);
            centers.push(frame.center);
            heights.push(frame.size.y);

            let mean = landmark_center(&rows)?;
            for p in &mut rows { *p = (Vec3::from_array(*p) - mean).to_array(); }
            let (basis, lengths) = orthogonal_columns(&mut rows)?;
            let shortest = (0..3).min_by(|&i, &j| lengths[i].total_cmp(&lengths[j])).unwrap();
            let direction = Vec3::from_array(basis.map(|row| row[shortest]));
            for other in &axes {
                skew = skew.max(other.cross(direction).len());
            }
            axes.push(direction);
        }

        let floor = pair_median(contacts.iter().map(|p| p[1]).collect());
        let mut witness = contacts[0];
        for &at in &contacts {
            if (at[1] - floor).abs() > (witness[1] - floor).abs() { witness = at; }
        }
        let ground = point_bounds(contacts.into_iter().map(Vec3::from_array))?;
        let height = ground.size().y;
        centers.sort_by(|a, b| a.x.total_cmp(&b.x));
        let (a, b) = centers.split_at_mut(clouds.len() / 2);
        for bank in [&mut *a, &mut *b] {
            bank.sort_by(|p, q| p.z.total_cmp(&q.z));
        }
        let depth = |bank: &[Vec3]| bank[bank.len() - 1].z - bank[0].z;
        let mut longitudinal = (depth(a) - depth(b)).abs();
        let mut lateral = 0_f64;
        for (u, v) in a.iter().zip(b) {
            longitudinal = longitudinal.max((u.z - v.z).abs());
            lateral = lateral.max((u.x + v.x - 2. * plane).abs());
        }
        let deviation = height.max(lateral).max(longitudinal).max(pair_median(heights) * 0.5 * skew);
        if !deviation.is_finite() { return Err("support spread overflow".into()); }
        Ok(Self {
            height, lateral, longitudinal, deviation, witness,
            angle_degrees: skew.min(1.).asin().to_degrees(),
        })
    }
}

/// Number every face in its owner's original stream before filtering by coverage.
pub fn local_ordinals(owners: &[u32], count: usize) -> Result<Vec<u32>, String> {
    if count > owners.len() || owners.len() > u32::MAX as usize {
        return Err("invalid ordinal dimensions".into());
    }
    let mut next = vec![0u32; count];
    let mut out = Vec::with_capacity(owners.len());
    for &id in owners {
        let slot = next.get_mut(id as usize).ok_or("missing ordinal owner")?;
        out.push(*slot);
        *slot += 1;
    }
    Ok(out)
}

/// Fully covered faces and their original point IDs. Each edit cloud must
/// touch the required face independently before their coverage is combined.
pub fn covered_region(
    positions: &[Vec3],
    point_count: usize,
    clouds: &[u32],
    sizes: &[u32],
    corners: &[u32],
    required: Option<usize>,
    scale: f64,
) -> Result<Option<(Vec<u8>, Vec<u8>)>, String> {
    if point_count > positions.len() || required.is_some_and(|i| i >= sizes.len())
        || corners.iter().any(|&v| v as usize >= point_count)
    {
        return Err("invalid region index".into());
    }
    let mut faces = Vec::with_capacity(sizes.len());
    let mut rest = corners;
    for &size in sizes {
        if size < 3 || size as usize > rest.len() {
            return Err("incomplete region face".into());
        }
        let (row, tail) = rest.split_at(size as usize);
        rest = tail;
        faces.push(row);
    }
    if !rest.is_empty() {
        return Err("unexpected region corners".into());
    }
    let labels = grid_labels(positions, scale)?;
    let (vertices, mut samples) = labels.split_at(point_count);
    let mut seen = vec![0; labels.len()];
    let mut accepted = true;
    for (i, &size) in clouds.iter().enumerate() {
        let n = size as usize;
        if n > samples.len() || n + point_count > 1_000_000 {
            return Err("invalid region cloud".into());
        }
        let (row, tail) = samples.split_at(n);
        samples = tail;
        for &label in row {
            seen[label] = i + 1;
        }
        if let Some(face) = required {
            accepted &= faces[face].iter().any(|&v| seen[vertices[v as usize]] == i + 1);
        }
    }
    if !samples.is_empty() {
        return Err("unexpected region samples".into());
    }
    if !accepted {
        return Ok(None);
    }
    let mut region = vec![0; sizes.len()];
    let mut support = vec![0; point_count];
    for (i, row) in faces.into_iter().enumerate() {
        if required == Some(i) || row.iter().all(|&v| seen[vertices[v as usize]] != 0) {
            region[i] = 1;
            for &v in row {
                support[v as usize] = 1;
            }
        }
    }
    Ok(Some((region, support)))
}

/// Evidence on one side of a directed correspondence. Only changed points
/// localize motion; unmatched polygon corners localize topology-only edits.
pub struct ChangeFootprint {
    pub moved: Vec<u8>,
    pub unmatched: Vec<u8>,
    pub changed_faces: Vec<u8>,
}

impl ChangeFootprint {
    pub fn from_matches(
        point_count: usize,
        sizes: &[u32],
        corners: &[u32],
        points: &[u32],
        agreement: &[u8],
        faces: &[u32],
    ) -> Result<Self, String> {
        if points.len() != agreement.len() {
            return Err("missing point agreement".into());
        }
        let mut moved = vec![1; point_count];
        for (&point, &state) in points.iter().zip(agreement) {
            let item = moved.get_mut(point as usize).ok_or("unknown matched point")?;
            match state {
                0 | 1 => *item = 0,
                2 => (),
                _ => return Err("invalid point agreement".into()),
            }
        }
        let mut changed_faces = vec![1; sizes.len()];
        for &face in faces {
            *changed_faces.get_mut(face as usize).ok_or("unknown matched face")? = 0;
        }
        let mut unmatched = vec![0; point_count];
        let mut rest = corners;
        for (&size, changed) in sizes.iter().zip(&mut changed_faces) {
            if size < 3 || size as usize > rest.len() {
                return Err("incomplete polygon".into());
            }
            let (row, tail) = rest.split_at(size as usize);
            rest = tail;
            let lost = *changed != 0;
            for &id in row {
                let i = id as usize;
                *changed |= moved.get(i).ok_or("invalid corner point")?;
                if lost {
                    unmatched[i] = 1;
                }
            }
        }
        if !rest.is_empty() {
            return Err("unexpected polygon corners".into());
        }
        Ok(Self { moved, unmatched, changed_faces })
    }
}

/// Half-open word ranges by owner and paired visibility/detail words.
/// Hidden faces still occupy their original positions within each owner.
pub fn coverage_words(samples: &[[u32; 2]]) -> Result<Vec<[u32; 4]>, String> {
    let labels: Vec<_> = samples.iter().map(|row| row[0]).collect();
    let local = local_ordinals(&labels, samples.len())?;
    let mut rows = vec![[0u32; 4]; samples.len()];
    for (&owner, &face) in labels.iter().zip(&local) {
        rows[owner as usize][1] = face / 32 + 1;
    }
    let mut start = 0;
    for row in &mut rows {
        row[0] = start;
        row[1] += start;
        start = row[1];
    }
    for (&[owner, class], face) in samples.iter().zip(local) {
        if class > 2 {
            return Err("invalid coverage class".into());
        }
        let word = rows[owner as usize][0] + face / 32;
        for layer in 0..class as usize {
            rows[word as usize][2 + layer] |= 1 << (face % 32);
        }
    }
    Ok(rows)
}

/// Screening parameters for projected geometry. These do not determine acceptance.
pub struct FaceScreen {
    pub samples_per_pixel: u32,
    pub detail_samples: u32,
    pub screen_fold: f64,
    pub min_fold: f64,
    pub min_sine: f64,
    pub narrow_weight: f64,
}

impl FaceScreen {
    /// Class and complete pixel count for each face, including hidden ones.
    pub fn coverage(&self, hits: u32) -> Result<[u32; 2], String> {
        if self.samples_per_pixel == 0 || self.detail_samples < self.samples_per_pixel {
            return Err("invalid coverage thresholds".into());
        }
        let class = u32::from(hits >= self.samples_per_pixel) + u32::from(hits >= self.detail_samples);
        Ok([class, hits / self.samples_per_pixel])
    }

    /// Rank from the same decimal measurements used by the single-face report.
    /// The square root uses the full sample count, including partial pixels.
    pub fn finding(
        &self, hits: u32, [plane, sine, fold]: [f64; 3], units: f64,
    ) -> Result<Option<[f64; 4]>, String> {
        if self.coverage(hits)?[0] != 2 || (sine > self.min_sine && fold < self.screen_fold) {
            return Ok(None);
        }
        let sine = MotionProfile::rounded(sine, 4)?;
        let fold = MotionProfile::rounded(fold, 2)?;
        let narrow = sine < self.min_sine;
        if !narrow && fold < self.min_fold {
            return Ok(None);
        }
        let severity = if narrow { fold.max(self.narrow_weight) } else { fold };
        let weight = (hits as f64 / self.samples_per_pixel as f64).sqrt();
        let score = MotionProfile::rounded(severity * weight, 1)?;
        Ok(Some([MotionProfile::rounded(plane * units, 3)?, sine, fold, score]))
    }
}

/// Thresholds for following projected silhouette and contrast changes.
pub struct TraceLimits {
    pub min_rows: usize,
    pub min_gain: u8,
    pub min_signal: u8,
    pub score_cap: u8,
    pub cover_bonus: u8,
    pub probe_steps: usize,
}

/// One representative pixel and its opposite sample in the same crop.
pub struct OwnerTrace {
    pub pixel: [usize; 2],
    pub opposite: [usize; 2],
    pub face: usize,
    pub neighbor: Option<(usize, usize)>,
    pub length: usize,
    pub covered: usize,
    pub luma: [u8; 2],
    pub contrast: [u8; 2],
    pub probe: Option<[usize; 2]>,
}

struct TraceRun {
    pair: [u32; 2],
    order: usize,
    step: isize,
    hits: Vec<(usize, u8, bool)>,
}

impl TraceRun {
    fn choose(&self, limits: &TraceLimits) -> Option<(u64, usize, usize)> {
        if self.hits.len() < limits.min_rows {
            return None;
        }
        let covered = self.hits.iter().filter(|hit| hit.2).count();
        let score = self.hits.iter().map(|hit| hit.1.min(limits.score_cap) as u64).sum::<u64>()
            + covered as u64 * limits.cover_bonus as u64;
        if score == 0 {
            return None;
        }
        if covered == 0 {
            let mut signal: Vec<_> = self.hits.iter().map(|hit| hit.1).collect();
            signal.sort_unstable();
            let mid = signal.len() / 2;
            let central = signal[mid] as u16 + signal[(signal.len() - 1) / 2] as u16;
            if central < 2 * limits.min_signal as u16 {
                return None;
            }
        }
        let eligible = self.hits.iter().filter(|hit| {
            if covered > 0 { hit.2 } else { hit.1 >= limits.min_signal }
        });
        let index = eligible.clone().count() / 2;
        Some((score, eligible.into_iter().nth(index)?.0, covered))
    }
}

impl OwnerTrace {
    /// A signed view-axis difference, never a surface clearance.
    pub fn projected_lead(
        &self, target: f64, front: f64, scale: f64, places: usize,
    ) -> Result<Option<f64>, String> {
        if self.covered == 0 || !target.is_finite() || !front.is_finite() {
            return Ok(None);
        }
        measured_step(target - front, scale, 0., places, None)
    }
}

/// Visibility percentages are reported over the same non-background samples.
pub struct OwnerExposure {
    pub samples: usize,
    pub visible: f64,
    pub blocked: Vec<(usize, f64)>,
}

/// Camera-space positions in millimetres and directed polygon boundaries.
pub struct ContrastMesh<'a> {
    pub points: &'a [[f64; 3]],
    pub sizes: &'a [u32],
    pub corners: &'a [u32],
}

impl ContrastMesh<'_> {
    fn vertical_limits(&self) -> Result<(f64, f64), String> {
        if self.sizes.is_empty()
            || self.sizes.iter().any(|&n| n < 3)
            || self
                .sizes
                .iter()
                .try_fold(0usize, |k, &n| k.checked_add(n as usize))
                != Some(self.corners.len())
        {
            return Err("invalid contrast polygons".into());
        }
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        for &id in self.corners {
            let p = self
                .points
                .get(id as usize)
                .ok_or("invalid contrast corner")?;
            if !p.iter().all(|v| v.is_finite()) {
                return Err("invalid projected point".into());
            }
            low = low.min(p[1]);
            high = high.max(p[1]);
        }
        Ok((low, high))
    }

    fn interval(&self, y: f64) -> Result<Option<(f64, f64)>, String> {
        let (mut left, mut right) = (f64::INFINITY, f64::NEG_INFINITY);
        let mut rest = self.corners;
        for &n in self.sizes {
            let (face, tail) = rest.split_at(n as usize);
            rest = tail;
            let mut a = self.points[face[face.len() - 1] as usize];
            for &id in face {
                let b = self.points[id as usize];
                // Include upper endpoints, exclude lower endpoints and horizontal edges.
                if (a[1] < y) != (b[1] < y) {
                    let x = a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]);
                    if !x.is_finite() {
                        return Err("invalid contrast crossing".into());
                    }
                    left = left.min(x);
                    right = right.max(x);
                }
                a = b;
            }
        }
        Ok((left <= right).then_some((left, right)))
    }

    /// Rows from the top of the selected part. Both meshes use the same height.
    /// A zero first field means no paired crossing, including a gap between components.
    pub fn sections(&self, part: &Self) -> Result<[[f64; 4]; 3], String> {
        self.vertical_limits()?;
        let (low, high) = part.vertical_limits()?;
        let mut rows = [[0.; 4]; 3];
        for (row, fraction) in rows.iter_mut().zip([0.15, 0.5, 0.85]) {
            let y = high - fraction * (high - low);
            if !y.is_finite() {
                return Err("invalid contrast height".into());
            }
            if let (Some((a, b)), Some((c, d))) = (self.interval(y)?, part.interval(y)?) {
                *row = [1., d - c, c - a, b - d];
                if !row.iter().all(|x| x.is_finite()) {
                    return Err("invalid contrast span".into());
                }
            }
        }
        Ok(rows)
    }
}

/// Face labels sampled on a regular grid, with negative labels for background.
pub struct FaceSamples<'a> {
    pub width: usize,
    pub height: usize,
    pub samples_per_pixel: usize,
    pub labels: &'a [i32],
}

impl FaceSamples<'_> {
    /// Return the common foreground label of [top left, top right,
    /// bottom left, bottom right]. A single background sample excludes it.
    #[inline]
    pub fn unanimous_block(labels: [i32; 4]) -> Option<i32> {
        let first = labels[0];
        (first >= 0 && labels == [first; 4]).then_some(first)
    }

    /// Resolve a two-by-two sample grid without assigning mixed footprints.
    pub fn unanimous(&self) -> Result<Vec<i32>, String> {
        if self.samples_per_pixel != 2
            || self.width == 0
            || self.height == 0
            || self.width % 2 != 0
            || self.height % 2 != 0
            || self.width.checked_mul(self.height) != Some(self.labels.len())
        {
            return Err("invalid multisample grid".into());
        }
        let mut pixels = Vec::with_capacity(self.labels.len() / 4);
        for rows in self.labels.chunks_exact(2 * self.width) {
            let (top, bottom) = rows.split_at(self.width);
            for (a, b) in top.chunks_exact(2).zip(bottom.chunks_exact(2)) {
                pixels.push(Self::unanimous_block([a[0], a[1], b[0], b[1]]).unwrap_or(-1));
            }
        }
        Ok(pixels)
    }

    fn owner_label(owners: &[u32], face: i32) -> Result<Option<usize>, String> {
        if face < 0 {
            return Ok(None);
        }
        let id = owners.get(face as usize).ok_or("missing face owner")?;
        Ok(Some(*id as usize))
    }

    /// Follow adjacent ordered owner pairs across consecutive scanlines.
    /// Two adjacent rows suffice for continuation; completed traces compete
    /// by score and then by their creation order across both orientations.
    pub fn owner_trace(
        &self,
        target: &[i32],
        owners: &[u32],
        subject: u32,
        luma: [&[u8]; 2],
        limits: &TraceLimits,
    ) -> Result<Option<OwnerTrace>, String> {
        let w = self.width / 2;
        let h = self.height / 2;
        if w == 0 || h == 0 || w * 2 != self.width || h * 2 != self.height
            || self.samples_per_pixel != 2 || target.len() != self.labels.len()
            || self.width.checked_mul(self.height) != Some(target.len())
            || luma.iter().any(|plane| plane.len() != w * h)
            || owners.iter().any(|&id| id as usize >= owners.len())
            || subject as usize >= owners.len() || limits.min_rows == 0
        {
            return Err("invalid contrast samples".into());
        }
        let first = |p: usize| (p / w * self.width + p % w) * 2;
        let face = |p| self.labels[first(p)];
        let mut pixels = Vec::with_capacity(w * h);
        for p in 0..w * h {
            let f = face(p);
            pixels.push(Self::owner_label(owners, f)?.map(|id| id as u32));
        }
        let mut best = None;
        let mut rank = (0, std::cmp::Reverse(usize::MAX));
        let mut order = 0;
        for (columns, rows, jump, stride) in [(w, h, 1usize, w), (h, w, w, 1)] {
            let mut last: Vec<Option<TraceRun>> = (0..columns).map(|_| None).collect();
            let mut next: Vec<Option<TraceRun>> = (0..columns).map(|_| None).collect();
            for y in 0..=rows {
                if y < rows {
                    for x in 0..columns - 1 {
                        let p = y * stride + x * jump;
                        let q = p + jump;
                        let (Some(a), Some(b)) = (pixels[p], pixels[q]) else { continue };
                        if a != subject && b != subject {
                            continue;
                        }
                        let (u, v) = if a == subject { (p, q) } else { (q, p) };
                        let signal = if a != b {
                            luma[1][u].abs_diff(luma[0][u])
                        } else {
                            let [solo, full] = luma.map(|plane| plane[p].abs_diff(plane[q]));
                            let Some(gain) = full.checked_sub(solo) else { continue };
                            if gain < limits.min_gain {
                                continue;
                            }
                            gain
                        };
                        let pair = [a, b];
                        let prior = [Some(x), x.checked_sub(1), Some(x + 1)].into_iter().flatten()
                            .find(|&col| last[col].as_ref().is_some_and(|run| run.pair == pair));
                        let mut run = prior.and_then(|col| last[col].take()).unwrap_or_else(|| {
                            order += 1;
                            TraceRun {
                                pair, order, step: v as isize - u as isize, hits: Vec::new(),
                            }
                        });
                        run.hits.push((u, signal, a != b && target[first(v)] >= 0));
                        next[x] = Some(run);
                    }
                }
                for run in last.iter_mut().filter_map(Option::take) {
                    if let Some((score, pixel, covered)) = run.choose(limits) {
                        let key = (score, std::cmp::Reverse(run.order));
                        if key > rank {
                            rank = key;
                            best = Some((pixel, run.step, run.hits.len(), covered));
                        }
                    }
                }
                std::mem::swap(&mut last, &mut next);
            }
        }
        let Some((p, step, length, covered)) = best else { return Ok(None) };
        let q = p.checked_add_signed(step).ok_or("invalid trace direction")?;
        let xy = |i: usize| [i % w, i / w];
        let ordinals = local_ordinals(owners, owners.len())?;
        let local = |i| ordinals[face(i) as usize] as usize;
        let id = local(p);
        let mut probe = None;
        let mut cursor = p;
        for _ in 0..limits.probe_steps {
            let i = first(cursor);
            let block = [i, i + 1, i + self.width, i + self.width + 1];
            if Self::unanimous_block(block.map(|j| self.labels[j])) == Some(face(p))
                && Self::unanimous_block(block.map(|j| target[j])) == Some(id as i32)
            {
                probe = Some(xy(cursor));
                break;
            }
            let Some(inner) = cursor.checked_add_signed(-step) else { break };
            if inner >= w * h || (step.unsigned_abs() != w && inner / w != cursor / w) {
                break;
            }
            cursor = inner;
        }
        Ok(Some(OwnerTrace {
            pixel: xy(p), opposite: xy(q), face: id, length, covered, probe,
            neighbor: (pixels[p] != pixels[q]).then(|| (face(q) as usize, local(q))),
            luma: luma.map(|plane| plane[p]),
            contrast: luma.map(|plane| plane[p].abs_diff(plane[q])),
        }))
    }

    /// Measure the frontmost owners inside a separately projected footprint.
    /// Equal counts follow the first visible face index, not the first pixel.
    pub fn owner_exposure(
        &self,
        target: &[i32],
        owners: &[u32],
        active: &[u8],
        mut hidden: Option<&mut [u8]>,
        limit: usize,
        places: usize,
    ) -> Result<OwnerExposure, String> {
        if self.width == 0 || self.height == 0 || self.samples_per_pixel != 1
            || self.width.checked_mul(self.height) != Some(self.labels.len())
            || self.labels.len() != target.len() || hidden.as_ref().is_some_and(|m| m.len() != target.len())
            || owners.iter().any(|&id| id as usize >= active.len())
        {
            return Err("invalid exposure grid".into());
        }
        let mut samples = 0usize;
        let mut visible = 0usize;
        let mut counts = vec![(0usize, usize::MAX); active.len()];
        for (i, (&hit, &face)) in target.iter().zip(self.labels).enumerate() {
            let owner = Self::owner_label(owners, face)?;
            if let Some(mask) = hidden.as_mut() {
                mask[i] = u8::from(owner.is_some_and(|id| active[id] == 0));
            }
            if hit >= 0 {
                if let Some(id) = owner {
                    samples += 1;
                    if active[id] != 0 {
                        visible += 1;
                    } else {
                        counts[id].0 += 1;
                        counts[id].1 = counts[id].1.min(face as usize);
                    }
                }
            }
        }
        if samples == 0 {
            return Ok(OwnerExposure { samples, visible: 0., blocked: Vec::new() });
        }
        let percent = |n: usize| MotionProfile::rounded(100. * n as f64 / samples as f64, places);
        let mut ranked: Vec<_> = (0..counts.len()).filter(|&id| counts[id].0 != 0).collect();
        ranked.sort_unstable_by_key(|&id| (std::cmp::Reverse(counts[id].0), counts[id].1));
        let mut blocked = Vec::new();
        for id in ranked.into_iter().take(limit) {
            blocked.push((id, percent(counts[id].0)?));
        }
        Ok(OwnerExposure { samples, visible: percent(visible)?, blocked })
    }

    /// Rank visible owners around a subject in a square neighbourhood.
    /// Each hit contributes once, even when several subject samples surround it.
    /// Output masks are planar in rank order, with the subject first.
    pub fn focus_owners(
        &self,
        owners: &[u32],
        priority: &[u32],
        subject: usize,
        support: Option<usize>,
        radius: usize,
        minimum: usize,
        opacity: &[u8],
        masks: &mut [u8],
    ) -> Result<Vec<usize>, String> {
        let n = self.labels.len();
        let k = priority.len();
        if self.width == 0 || self.height == 0 || self.samples_per_pixel != 1
            || self.width.checked_mul(self.height) != Some(n)
            || n.checked_mul(opacity.len()) != Some(masks.len())
            || subject >= k || support.is_some_and(|id| id >= k)
            || minimum == 0 || opacity.is_empty() || owners.iter().any(|&id| id as usize >= k)
        {
            return Err("invalid owner grid".into());
        }
        let mut visible = vec![0usize; k];
        let mut horizontal = vec![false; n];
        for (i, &face) in self.labels.iter().enumerate() {
            let Some(id) = Self::owner_label(owners, face)? else { continue };
            visible[id] += 1;
            if id == subject {
                let x = i % self.width;
                let start = i - x.min(radius);
                let end = i + radius.min(self.width - 1 - x);
                horizontal[start..=end].fill(true);
            }
        }
        if visible[subject] == 0 {
            return Ok(Vec::new());
        }
        let mut border = vec![0usize; k];
        let mut columns = vec![0usize; self.width];
        let mut next = 0;
        for y in 0..self.height {
            let last = y.saturating_add(radius).min(self.height - 1);
            while next <= last {
                let start = next * self.width;
                for (col, &hit) in columns.iter_mut().zip(&horizontal[start..start + self.width]) {
                    *col += usize::from(hit);
                }
                next += 1;
            }
            for (x, count) in columns.iter_mut().enumerate() {
                if y > radius {
                    *count -= usize::from(horizontal[(y - radius - 1) * self.width + x]);
                }
                let face = self.labels[y * self.width + x];
                if *count > 0 && face >= 0 {
                    let id = owners[face as usize] as usize;
                    if id != subject {
                        border[id] += 1;
                    }
                }
            }
        }
        let mut selected: Vec<_> = (0..k).filter(|&id| {
            id != subject && visible[id] >= minimum && (border[id] > 0 || priority[id] != u32::MAX)
        }).collect();
        selected.sort_by_key(|&id| (Some(id) != support, std::cmp::Reverse(border[id]), priority[id]));
        selected.truncate(opacity.len() - 1);
        selected.insert(0, subject);
        let mut slots = vec![None; k];
        for (rank, &id) in selected.iter().enumerate() {
            slots[id] = Some(rank);
        }
        masks[..selected.len() * n].fill(0);
        for (i, &face) in self.labels.iter().enumerate() {
            if face >= 0 {
                if let Some(rank) = slots[owners[face as usize] as usize] {
                    masks[rank * n + i] = opacity[rank];
                }
            }
        }
        Ok(selected)
    }

    /// Prefer four-direction neighbour hits, measuring distance to the centre
    /// of all visible samples of this face. Break exact ties in raster order.
    pub fn target_sample(
        &self,
        face: i32,
        adjacent: &[i32],
        offset: usize,
        require_neighbor: bool,
    ) -> Result<Option<[usize; 2]>, String> {
        if self.samples_per_pixel != 1
            || self.labels.is_empty()
            || self.width.checked_mul(self.height) != Some(self.labels.len())
            || face < 0
        {
            return Err("invalid target grid".into());
        }
        let hits = || self.labels.iter().enumerate().filter(|(_, id)| **id == face);
        let mut sum = [0.; 2];
        let mut count = 0usize;
        for (i, _) in hits() {
            sum[0] += (i % self.width) as f64;
            sum[1] += (i / self.width) as f64;
            count += 1;
        }
        if count == 0 {
            return Ok(None);
        }
        let [cx, cy] = sum.map(|v| v / count as f64);
        let neighbors: std::collections::HashSet<_> = adjacent.iter().copied().collect();
        let mut best = None;
        let mut minimum = f64::INFINITY;
        let mut preferred = require_neighbor;
        for (i, _) in hits() {
            let x = i % self.width;
            let y = i / self.width;
            let near = !neighbors.is_empty()
                && [
                    (x.saturating_sub(offset), y),
                    (x.saturating_add(offset).min(self.width - 1), y),
                    (x, y.saturating_sub(offset)),
                    (x, y.saturating_add(offset).min(self.height - 1)),
                ]
                .iter()
                .any(|&(u, v)| neighbors.contains(&self.labels[v * self.width + u]));
            if preferred && !near {
                continue;
            }
            let dx = x as f64 - cx;
            let dy = y as f64 - cy;
            let distance = dx * dx + dy * dy;
            if (near && !preferred) || distance < minimum {
                preferred = near;
                minimum = distance;
                best = Some([x, y]);
            }
        }
        Ok(best)
    }

    /// Return each owner and vertex once if that vertex has an incident face
    /// winning within one pixel of its projection. Keep shared vertices for
    /// every visible owner. Positions are millimetres rounded to nanometres.
    pub fn incident_vertices(
        &self,
        metres: &[[f64; 3]],
        projected: &[[f64; 3]],
        sizes: &[u32],
        indices: &[u32],
        owners: &[u32],
    ) -> Result<Vec<([u32; 2], [f64; 3])>, String> {
        if self.width.checked_mul(self.height) != Some(self.labels.len())
            || self.labels.is_empty() || self.samples_per_pixel == 0
            || metres.len() != projected.len() || sizes.len() != owners.len()
            || sizes.len() > i32::MAX as usize
        {
            return Err("Invalid face sample grid or vertex binding".into());
        }
        let radius = self.samples_per_pixel as f64;
        let mut pairs = Vec::new();
        let mut rest = indices;
        for (face, (&count, &owner)) in sizes.iter().zip(owners).enumerate() {
            if count < 3 || count as usize > rest.len() {
                return Err("Incomplete polygon indices".into());
            }
            let (ring, tail) = rest.split_at(count as usize);
            rest = tail;
            for &id in ring {
                let &[x, y, _] = projected.get(id as usize).ok_or("Unknown vertex")?;
                if !x.is_finite() || !y.is_finite() {
                    return Err("Nonfinite projection".into());
                }
                let span = |position: f64, limit: usize| {
                    let center = (position * radius).floor();
                    ((center - radius) as usize).min(limit)..((center + radius) as usize).min(limit)
                };
                let columns = span(x, self.width);
                if span(y, self.height).any(|row| {
                    let start = row * self.width;
                    self.labels[start + columns.start..start + columns.end].contains(&(face as i32))
                }) {
                    pairs.push([owner, id]);
                }
            }
        }
        if !rest.is_empty() {
            return Err("Unclaimed polygon indices".into());
        }
        pairs.sort_unstable();
        pairs.dedup();
        pairs.into_iter().map(|pair| {
            let at = Vec3::from_array(metres[pair[1] as usize]) * 1000.;
            let mm = grid_cell(at, 1e6)?.to_array().map(|v| v / 1e6);
            Ok((pair, mm))
        }).collect()
    }
}

/// A finite decimal coordinate as sign, most-significant digit first, and
/// a base-ten exponent. Keeping the original digits avoids cancellation
/// errors when combining independently recorded placements.
pub struct DecimalCoordinate(pub bool, pub Vec<u8>, pub i32);

impl DecimalCoordinate {
    /// Add in decimal, round ties to even at the requested precision and
    /// convert to binary64 only once. The limit is an inclusive power of ten.
    pub fn translated(&self, delta: &Self, precision: usize, limit_power: i32) -> Result<f64, String> {
        if !(1..=34).contains(&precision) || !(-308..=308).contains(&limit_power) {
            return Err("Invalid coordinate precision or range".into());
        }
        for Self(_, digits, power) in [self, delta] {
            if digits.is_empty() || digits.len() > 512 || digits.iter().any(|&v| v > 9)
                || !(-1024..=1024).contains(power)
            {
                return Err("Invalid decimal coordinate".into());
            }
        }
        // Both exponents must be bounded before sizing the first digit column.
        let exponent = self.2.min(delta.2);
        let mut sum = Vec::<i16>::new();
        for Self(negative, digits, power) in [self, delta] {
            let start = (*power - exponent) as usize;
            sum.resize(sum.len().max(start + digits.len()), 0);
            for (out, &digit) in sum[start..].iter_mut().zip(digits.iter().rev()) {
                *out += if *negative { -(digit as i16) } else { digit as i16 };
            }
        }
        // Opposite signs leave each column in -9..=9. The highest nonzero
        // column therefore determines the sign before carrying or borrowing.
        let Some(&high) = sum.iter().rev().find(|&&d| d != 0) else {
            return Ok(if self.0 && delta.0 { -0. } else { 0. });
        };
        let mut carry = 0;
        for column in &mut sum {
            let digit = *column * high.signum() + carry;
            *column = digit.rem_euclid(10);
            carry = digit.div_euclid(10);
        }
        if carry > 0 {
            sum.push(carry);
        }
        while sum.last() == Some(&0) {
            sum.pop();
        }
        let skipped = sum.len().saturating_sub(precision);
        let mut coefficient = sum[skipped..].iter().rev().fold(0u128, |n, &d| n * 10 + d as u128);
        if skipped > 0 {
            let next = sum[skipped - 1];
            if next > 5 || (next == 5 && (coefficient % 2 == 1 || sum[..skipped - 1].iter().any(|&d| d != 0))) {
                coefficient += 1;
            }
        }
        let power = exponent + skipped as i32;
        let gap = limit_power - power;
        if gap < 0 || (gap <= 34 && coefficient > 10u128.pow(gap as u32)) {
            return Err("Translation exceeds the coordinate range".into());
        }
        let sign = if high < 0 { "-" } else { "" };
        format!("{sign}{coefficient}e{power}").parse().map_err(|_| "Invalid translated coordinate".into())
    }
}

/// Expand directed polygon matches to (destination, source) corner pairs.
/// Each match names the destination and source polygons, the final source
/// label of the leading corner and a suggested rotation (MAX if unknown).
/// A shared vertex may have been reassigned since the match was made.
pub fn corner_sources(
    source: &[u32], labels: &[u32], target: &[u32], capacity: usize, matches: &[[u32; 4]],
) -> Result<Vec<[u32; 2]>, String> {
    let valid = |offsets: &[u32], n: usize| {
        offsets.first() == Some(&0)
            && offsets.last().is_some_and(|&v| v as usize == n)
            && offsets.windows(2).all(|p| p[1].saturating_sub(p[0]) >= 3)
    };
    if !valid(source, labels.len()) || !valid(target, capacity) {
        return Err("Invalid polygon boundaries".into());
    }
    let mut used = vec![false; target.len() - 1];
    let mut pairs = Vec::new();
    for &[dst, src, first, hint] in matches {
        let (d, s) = (dst as usize, src as usize);
        if d >= used.len() || s >= source.len() - 1 || used[d] {
            return Err("Invalid polygon match".into());
        }
        used[d] = true;
        let ring = &labels[source[s] as usize..source[s + 1] as usize];
        if ring.len() != (target[d + 1] - target[d]) as usize {
            return Err("Mismatched polygon corner counts".into());
        }
        let start = if ring.get(hint as usize) == Some(&first) {
            hint as usize
        } else {
            ring.iter().position(|&label| label == first).ok_or("Missing leading corner")?
        };
        let order = (start..ring.len()).chain(0..start);
        for (to, local) in (target[d]..target[d + 1]).zip(order) {
            pairs.push([to, source[s] + local as u32]);
        }
    }
    Ok(pairs)
}

/// Stable draw order by polygon slot. Ranges contain the slot, first index
/// and index count; triangle order is retained inside each nonempty slot.
pub struct DrawRanges {
    pub order: Vec<u32>,
    pub ranges: Vec<[u32; 3]>,
}

impl DrawRanges {
    pub fn from_polygons(
        sizes: &[u32],
        corners: usize,
        triangles: &[[u32; 3]],
        slots: &[u32],
    ) -> Result<Self, String> {
        if slots.len() != sizes.len() || triangles.len() > u32::MAX as usize / 3 {
            return Err("Invalid triangle slot binding".into());
        }
        let owners = crate::boundary::triangle_owners(sizes, corners, triangles)?;
        let slot = |i: u32| slots[owners[i as usize]];
        let mut order: Vec<_> = (0..triangles.len() as u32).collect();
        order.sort_by_key(|&i| slot(i));
        let mut ranges = Vec::new();
        let mut start = 0;
        for group in order.chunk_by(|&a, &b| slot(a) == slot(b)) {
            let count = group.len() as u32 * 3;
            ranges.push([slot(group[0]), start, count]);
            start += count;
        }
        Ok(Self { order, ranges })
    }
}

/// Round signed lengths after converting the complete row to millimetres.
fn metric_lengths<const N: usize>(raw: [f64; N], places: usize) -> Result<[f64; N], String> {
    let mut mm = [0.; N];
    MetricConversion::MetresToMillimetres.convert(&raw, &mut mm)?;
    for v in &mut mm {
        *v = crate::packed_decimal::decimal_value(*v, places, crate::packed_decimal::DecimalTie::Even)
            .ok_or("invalid metric precision")?;
    }
    Ok(mm)
}

/// Z-up section to a Y-up XZ profile: height, area, perimeter, two
/// bounding corners and two widths. Native minimum Y maps to maximum Z.
pub fn metric_section(row: [f64; 9], places: usize) -> Result<[f64; 9], String> {
    let [height, area, perimeter, x0, y0, x1, y1, width, depth] = row;
    let mut out = metric_lengths([height, 0., perimeter, x0, -y1, x1, -y0, width, depth], places)?;
    out[1] = crate::packed_decimal::decimal_value(
        area * 1_000_000., places, crate::packed_decimal::DecimalTie::Even,
    ).ok_or("invalid section area")?;
    Ok(out)
}

/// Compare the raw solid distance, never its rounded presentation value.
pub fn meets_gap(distance: f64, minimum_mm: f64) -> Result<bool, String> {
    if !minimum_mm.is_finite() || minimum_mm < 0. {
        return Err("invalid minimum gap".into());
    }
    let mut mm = [0.];
    MetricConversion::MetresToMillimetres.convert(&[distance], &mut mm)?;
    Ok(mm[0] >= minimum_mm)
}

/// A solid gap, signed axis separations and two ordered Z-up witnesses.
/// Report both witnesses and their difference in Y-up axes. Subtract
/// before rounding and retain solid gaps below the report resolution.
pub fn metric_clearance(row: [f64; 10], places: usize) -> Result<[f64; 13], String> {
    let [distance, gx, gy, gz, ax, ay, az, bx, by, bz] = row;
    let points = signed_axes(&[Vec3::new(ax, ay, az), Vec3::new(bx, by, bz)], [1, 3, -2])?;
    let (a, b) = (points[0], points[1]);
    let d = b - a;
    let mut out = metric_lengths([
        distance, gx, gz, gy, a.x, a.y, a.z, b.x, b.y, b.z, d.x, d.y, d.z,
    ], places)?;
    if out[0] == 0. {
        MetricConversion::MetresToMillimetres.convert(&[distance], &mut out[..1])?;
    }
    Ok(out)
}

/// Convert contiguous metric measurements without changing their order.
/// Squared metres are for comparisons against squared spatial query distances.
#[derive(Clone, Copy)]
pub enum MetricConversion {
    MetresToMillimetres,
    MillimetresToMetres,
    MillimetresToSquaredMetres,
    /// Preserve coordinates recorded by dividing by the unit scale.
    /// Multiplication by its rounded reciprocal can differ by one ULP.
    MillimetresByDivision,
    SquareMetresToSquareMillimetres,
    /// Use division for exact replay of signed slide and strength percentages.
    PercentToFraction,
}

impl MetricConversion {
    pub fn convert(self, input: &[f64], output: &mut [f64]) -> Result<(), String> {
        if input.len() != output.len() {
            return Err("metric conversion buffer length mismatch".into());
        }
        for (&value, result) in input.iter().zip(output) {
            let converted = match self {
                Self::MetresToMillimetres => value * 1000.,
                Self::MillimetresToMetres => value * 0.001,
                Self::MillimetresByDivision => value / 1000.,
                Self::SquareMetresToSquareMillimetres => value * 1_000_000.,
                Self::PercentToFraction => value / 100.,
                Self::MillimetresToSquaredMetres => {
                    let metres = value * 0.001;
                    metres * metres
                }
            };
            if !converted.is_finite() {
                return Err("nonfinite metric measurement".into());
            }
            *result = converted;
        }
        Ok(())
    }
}

/// Compare circular boundaries using centre and diameter in millimetres.
pub struct CircularWitness {
    pub center: Vec3,
    pub diameter: f64,
}

impl CircularWitness {
    pub fn from_radius(center: Vec3, radius: f64) -> Result<Self, String> {
        Self::new(center, radius * 2.)
    }

    pub fn new(center: Vec3, diameter: f64) -> Result<Self, String> {
        if !center.is_finite() || !diameter.is_finite() || diameter < 0. {
            return Err("invalid circular measurement".into());
        }
        Ok(Self { center, diameter })
    }

    /// The reference controls both tolerances. Touching a tolerance boundary
    /// does not establish a match.
    pub fn matches_mm(&self, candidate: &Self) -> Result<bool, String> {
        let limit = (self.diameter * 0.05).max(0.5);
        let gap = WitnessGap::measure(self.center, candidate.center, limit)?;
        Ok((candidate.diameter - self.diameter).abs() < limit && gap.distance < limit)
    }

    /// Local inspection includes a full diameter of context around the crop.
    pub fn in_range(&self, target: Vec3, span: f64) -> Result<bool, String> {
        if !span.is_finite() || span < 0. { return Err("invalid inspection span".into()); }
        Ok(WitnessGap::measure(target, self.center, self.diameter + 0.6 * span)?.within)
    }
}

/// Shared comparison framing for world-space points and marked regions.
/// Region centres and full widths are supplied in mm. The returned diagonal
/// endpoints also serve as view-selection witnesses, in metres.
pub struct ComparisonFrame {
    pub diagonals: Vec<[[f64; 3]; 2]>,
    pub center: Vec3,
    pub span: f64,
}

impl ComparisonFrame {
    pub fn measure(
        bounds_m: Option<[[f64; 3]; 2]>,
        regions_mm: &[([f64; 3], f64)],
    ) -> Result<Self, String> {
        let mut diagonals = Vec::with_capacity(regions_mm.len());
        for &(center, width) in regions_mm {
            if !width.is_finite() || width <= 0. {
                return Err("invalid region width".into());
            }
            let mid = Vec3::from_array(center.map(|x| x / 1000.));
            let half = Vec3::from_array([width / 1000. / 2.; 3]);
            diagonals.push([(mid - half).to_array(), (mid + half).to_array()]);
        }
        let limits = bounds_m.iter().chain(&diagonals).flatten().copied();
        let envelope = Envelope::measure(limits.map(Vec3::from_array))?;
        let span = (envelope.longest * 1.5).max(1e-4);
        if !span.is_finite() || !envelope.center.is_finite() {
            return Err("invalid comparison bounds".into());
        }
        Ok(Self { diagonals, center: envelope.center, span })
    }
}

/// Bounds and most deeply embedded sample of an ordered contact set.
/// Use unrounded depths for ranking and retain the first index at a tie.
pub struct ContactSummary {
    pub index: usize,
    pub witness_mm: [f64; 4],
    pub bounds_mm: Aabb,
}

impl ContactSummary {
    pub fn from_metres(samples: &[[f64; 4]]) -> Result<Self, String> {
        let mut index = 0;
        for (i, row) in samples.iter().enumerate() {
            if !row[3].is_finite() || row[3] < 0. {
                return Err("invalid contact depth".into());
            }
            if row[3] > samples[index][3] {
                index = i;
            }
        }
        let bounds = Envelope::measure(
            samples.iter().map(|p| Vec3::new(p[0], p[1], p[2]) * 1000.),
        )?;
        let mut witness_mm = [0.; 4];
        MetricConversion::MetresToMillimetres.convert(&samples[index], &mut witness_mm)?;
        Ok(Self { index, witness_mm, bounds_mm: bounds.bounds })
    }
}

/// Ordered views of one polygon stream. Directed rings preserve input winding.
/// Connected solids additionally retain the first source face as their witness.
pub struct SurfaceOrder {
    pub grid: SurfaceCells,
    pub rings: Vec<Vec<usize>>,
    pub order: Vec<usize>,
    pub solids: Vec<(usize, Vec<Vec<usize>>)>,
}

impl SurfaceOrder {
    /// Preserve signed zero and the first minimum in directed rings when
    /// comparing coordinates rounded to six decimal places in metres.
    pub fn rounded_rings(
        points: &[Vec3],
        faces: &[Vec<usize>],
    ) -> Result<(Vec<[f64; 3]>, Vec<Vec<usize>>), String> {
        let rounded = points.iter().map(|&point| {
            let cell = grid_cell(point, 1e6)?;
            Ok(cell.to_array().map(|x| x / 1e6))
        }).collect::<Result<Vec<_>, String>>()?;
        let positions: Vec<_> = rounded.iter().copied().map(Vec3::from_array).collect();
        let mut rows = Self::measure(&positions, faces, false)?;
        let rings = rows.order.into_iter().map(|i| std::mem::take(&mut rows.rings[i])).collect();
        Ok((rounded, rings))
    }

    pub fn measure(points: &[Vec3], faces: &[Vec<usize>], solids: bool) -> Result<Self, String> {
        let grid = SurfaceCells::measure(points, faces)?;
        let mut rings = faces.to_vec();
        for (ring, &start) in rings.iter_mut().zip(&grid.starts) {
            ring.rotate_left(start);
        }
        let compare = |a: &[usize], b: &[usize]| {
            a.iter().map(|&v| grid.cells[v]).cmp(b.iter().map(|&v| grid.cells[v]))
        };
        let mut order = Vec::new();
        let mut groups = Vec::new();
        if solids {
            for group in crate::boundary::vertex_face_groups(points.len(), faces.iter().map(Vec::as_slice))? {
                let first = *group.first().ok_or("empty surface group")?;
                let mut rows = Vec::with_capacity(group.len());
                for i in group {
                    let mut row = faces[i].clone();
                    row.sort_by_key(|&v| grid.cells[v]);
                    rows.push(row);
                }
                rows.sort_by(|a, b| compare(a, b));
                groups.push((first, rows));
            }
        } else {
            order.extend(0..faces.len());
            order.sort_by(|&a, &b| compare(&rings[a], &rings[b]));
        }
        Ok(Self { grid, rings, order, solids: groups })
    }
}

/// Rank candidate boxes by a lower bound, retaining source order on ties.
/// The radius is linear and inclusive. A candidate still requires a surface query.
pub fn rank_box_gaps(
    source: Aabb,
    candidates: impl IntoIterator<Item = Aabb>,
    radius: f64,
) -> Result<Vec<(usize, f64, bool)>, String> {
    if !radius.is_finite() || radius < 0. {
        return Err("invalid search radius".into());
    }
    let mut ranked = Vec::new();
    for (index, other) in candidates.into_iter().enumerate() {
        let [squared, distance] = box_gap(source, other)?;
        ranked.push((index, squared, distance <= radius));
    }
    ranked.sort_by(|a, b| a.1.total_cmp(&b.1));
    Ok(ranked)
}

/// Evaluate a saved affine or homogeneous image map without reconstructing
/// a camera. Optional depth clipping uses the map's target-plane distance.
pub fn project_witnesses(
    rows: &[[f64; 4]],
    points: &[[f64; 3]],
    clip: Option<([f64; 3], [f64; 3], f64)>,
    subpixels: bool,
) -> Result<Vec<Option<[f64; 2]>>, String> {
    if !(2..=3).contains(&rows.len()) || rows.iter().flatten().any(|x| !x.is_finite()) {
        return Err("invalid image map".into());
    }
    let depth = match clip {
        Some((target, eye, near)) => {
            if rows.len() != 3 || !near.is_finite() {
                return Err("invalid projection clip".into());
            }
            let gap = WitnessGap::measure(Vec3::from_array(target), Vec3::from_array(eye), 0.)?;
            Some((gap.distance, near))
        }
        None => None,
    };
    let scale = if subpixels { 10. } else { 1. };
    points.iter().map(|&point| {
        let p = Vec3::from_array(point);
        let evaluate = |row: &[f64; 4]| p.dot(Vec3::new(row[0], row[1], row[2])) + row[3];
        let w = rows.get(2).map(evaluate).unwrap_or(1.);
        if !p.is_finite() || !w.is_finite() {
            return Err("invalid projection point".into());
        }
        if w <= 0. || depth.is_some_and(|(distance, near)| w * distance < near) {
            return Ok(None);
        }
        let xy = [0, 1].map(|i| (evaluate(&rows[i]) / w * scale).round_ties_even() / scale);
        if xy.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite projected coordinate".into());
        }
        Ok(Some(xy))
    }).collect()
}

/// Homogeneous image map for a cropped view, with world inputs in millimetres.
pub struct WitnessMap {
    pub rows: [[f64; 4]; 3],
    pub target_mm: [f64; 3],
    pub span_mm: f64,
    pub eye_mm: Option<[f64; 3]>,
    pub fov_degrees: Option<f64>,
    pub near_mm: Option<f64>,
}

impl WitnessMap {
    pub fn from_view(
        axes: [[f64; 3]; 3],
        center: [f64; 3],
        lens: [f64; 4],
        size: f64,
        crop: [f64; 2],
        near: Option<f64>,
    ) -> Result<Self, String> {
        let [inverse, scale, x, y] = lens;
        if axes.iter().flatten().chain(&center).chain(&lens).chain(&crop)
            .chain(&near).any(|x| !x.is_finite())
            || !size.is_finite() || size <= 0. || scale <= 0. || inverse < 0.
        {
            return Err("invalid image view".into());
        }
        let target = Vec3::from_array(center);
        let mut rows = axes.map(|axis| {
            let [a, b, c] = axis.map(|v| v / 1000.);
            [a, b, c, -Vec3::from_array(axis).dot(target)]
        });
        rows[2] = rows[2].map(|v| v * inverse);
        rows[2][3] += 1.;
        for j in 0..4 {
            rows[0][j] = scale * rows[0][j] + (x - crop[0]) * rows[2][j];
            rows[1][j] = -scale * rows[1][j] + (y - crop[1]) * rows[2][j];
        }
        let distance = (inverse > 0.).then(|| inverse.recip());
        let eye_mm = distance.map(|d| {
            ((target - Vec3::from_array(axes[2]) * d) * 1000.).to_array()
        });
        let fov_degrees = distance.map(|d| (2. * (size / (2. * d * scale)).atan()).to_degrees());
        let (target_mm, span_mm) = Self::dimensions_mm(target, size, scale);
        let near_mm = near.map(|v| v * 1000.);
        if rows.iter().flatten().chain(&target_mm).chain(eye_mm.iter().flatten())
            .chain(&near_mm).chain(&fov_degrees).any(|x| !x.is_finite()) || !span_mm.is_finite()
        {
            return Err("image view overflow".into());
        }
        Ok(Self { rows, target_mm, span_mm, eye_mm, fov_degrees, near_mm })
    }
}

/// Fit the subject in a square tile. Other objects affect eye clearance
/// but never the target or the orthographic span. World lengths are metres.
pub struct WitnessFit {
    pub center: Vec3,
    pub inverse_distance: f64,
    pub scale: f64,
    pub near: Option<f64>,
}

impl WitnessFit {
    pub const NEAR_ERROR: &'static str = "nearMm must be shorter than the eye-to-target distance";

    #[allow(clippy::too_many_arguments)]
    pub fn measure(
        points: &[[f64; 3]],
        bounds: &[[f64; 3]],
        axes: [[f64; 3]; 3],
        target: Option<Vec3>,
        span: Option<f64>,
        tangent: Option<f64>,
        near: Option<f64>,
        size: f64,
        fill: f64,
    ) -> Result<Self, String> {
        if axes.iter().flatten().any(|v| !v.is_finite())
            || target.is_some_and(|p| !p.is_finite())
            || [span, tangent, near, Some(size), Some(fill)].into_iter().flatten()
                .any(|v| !v.is_finite() || v <= 0.)
        {
            return Err("invalid camera parameters".into());
        }
        let [right, up, forward] = axes.map(Vec3::from_array);
        let local = |p: Vec3| Vec3::new(right.dot(p), up.dot(p), forward.dot(p));
        let center = match target {
            Some(p) => p,
            None => Self::view_bounds(points, [right, up, forward])?.0,
        };
        let mut width = span.unwrap_or(0.);
        let mut required = 1e-6_f64;
        if span.is_none() {
            if points.is_empty() {
                return Err("missing view points".into());
            }
            let offset = local(center);
            for &p in points {
                let q = local(Vec3::from_array(p)) - offset;
                if !q.is_finite() {
                    return Err("invalid view point".into());
                }
                let radius = q.x.abs().max(q.y.abs());
                width = width.max(radius);
                if let Some(t) = tangent {
                    required = required.max(radius / (fill * t) - q.z);
                }
            }
            width = (width * 2. / fill).max(1e-6);
        }
        let mut fit = Self { center, inverse_distance: 0., scale: size / width, near: None };
        if let Some(t) = tangent {
            let outer = if bounds.is_empty() { points } else { bounds };
            let mut closest = f64::INFINITY;
            for &p in outer {
                let p = Vec3::from_array(p);
                let z = if bounds.is_empty() {
                    forward.dot(p) - forward.dot(center)
                } else {
                    forward.dot(p - center)
                };
                if !z.is_finite() {
                    return Err("invalid view bound".into());
                }
                closest = closest.min(z);
            }
            let minimum = -closest / 0.87;
            let distance = if span.is_some() { width / (2. * t) } else { required.max(minimum) };
            if !minimum.is_finite() || !distance.is_finite() || distance <= 0. {
                return Err("invalid camera distance".into());
            }
            if distance < minimum || near.is_some() {
                fit.near = Some(Self::clip_depth(distance, near)?);
            }
            fit.inverse_distance = distance.recip();
            fit.scale = size / (2. * t * distance);
        }
        if !center.is_finite() || !fit.scale.is_finite() || fit.scale <= 0. || !fit.inverse_distance.is_finite() {
            return Err("invalid camera fit".into());
        }
        Ok(fit)
    }
}

impl WitnessFit {
    /// Depth measured from the eye. A clipped view must still reach the target.
    pub fn clip_depth(distance: f64, near: Option<f64>) -> Result<f64, String> {
        let depth = near.unwrap_or_else(|| 0.01_f64.min(distance * 0.05));
        if !distance.is_finite() || !depth.is_finite() || depth <= 0. || depth >= distance {
            return Err(Self::NEAR_ERROR.into());
        }
        Ok(depth)
    }

    /// Aim at an explicit target or look opposite a supplied view axis.
    pub fn from_eye(
        eye: Vec3,
        aim: Vec3,
        axis: bool,
        size: f64,
        fov: f64,
        near: Option<f64>,
    ) -> Result<(Self, [[f64; 3]; 3]), String> {
        let center = if axis { eye - aim } else { aim };
        let direction = center - eye;
        let distance = direction.len();
        if !distance.is_finite() || distance < 1e-5 {
            return Err("Move the target away from the eye".into());
        }
        let forward = direction / distance;
        let up = if forward.y.abs() < 0.999999 { Vec3::Y } else { Vec3::Z };
        let right = forward.cross(up).normalized();
        let axes = [right, right.cross(forward), forward].map(Vec3::to_array);
        let scale = size / (2. * distance * Self::perspective_slope(fov)?);
        if !scale.is_finite() || scale <= 0. {
            return Err("invalid camera parameters".into());
        }
        Ok((Self {
            center, inverse_distance: distance.recip(), scale,
            near: Some(Self::clip_depth(distance, near)?),
        }, axes))
    }
}

/// Visibility of input points in a square view, before any rasterization.
pub struct WitnessVisibility {
    pub horizontal: Vec3,
    pub near: Option<f64>,
    pub cropped: bool,
    pub clipped: usize,
}

impl WitnessFit {
    pub const SECTION_ERROR: &'static str = "Section plane behind the eye";

    pub fn visibility(
        &self,
        points: &[[f64; 3]],
        axes: [[f64; 3]; 3],
        origin: [f64; 2],
        tile: f64,
        section_mm: Option<f64>,
        flip: bool,
    ) -> Result<WitnessVisibility, String> {
        self.scan(points, axes, origin, tile, section_mm, flip, None).map(|row| row.0)
    }

    /// Fraction of the original subject inside the displayed half-open rows.
    /// Clipped points still contribute to the denominator.
    pub fn covered_fraction(
        &self,
        points: &[[f64; 3]],
        axes: [[f64; 3]; 3],
        origin: [f64; 2],
        tile: f64,
        top: f64,
        height: f64,
    ) -> Result<f64, String> {
        let bottom = top + height;
        if points.is_empty() || !top.is_finite() || !bottom.is_finite()
            || top < 0. || height <= 0. || bottom > tile
        {
            return Err("invalid camera crop".into());
        }
        let (_, hits) = self.scan(points, axes, origin, tile, None, false, Some([top, bottom]))?;
        Ok(hits as f64 / points.len() as f64)
    }

    #[allow(clippy::too_many_arguments)]
    fn scan(
        &self,
        points: &[[f64; 3]],
        axes: [[f64; 3]; 3],
        origin: [f64; 2],
        tile: f64,
        section_mm: Option<f64>,
        flip: bool,
        rows: Option<[f64; 2]>,
    ) -> Result<(WitnessVisibility, usize), String> {
        let inverse = self.inverse_distance;
        if !self.center.is_finite() || !inverse.is_finite() || inverse < 0.
            || !self.scale.is_finite() || self.scale <= 0. || !tile.is_finite() || tile <= 0.
            || axes.iter().flatten().chain(&origin).any(|x| !x.is_finite())
        {
            return Err("invalid camera parameters".into());
        }
        let [right, up, forward] = axes.map(Vec3::from_array);
        let horizontal = if flip { right * -1. } else { right };
        let near = match section_mm {
            Some(offset) => Some(inverse.recip() + offset / 1000.),
            None => self.near,
        };
        if near.is_some_and(|v| !v.is_finite() || v <= 0. || inverse == 0.) {
            return Err(Self::SECTION_ERROR.into());
        }
        let min_w = near.map_or(0.12, |depth| PhotoWindow::preview_w(depth, inverse));
        let mut cropped = false;
        let mut clipped = 0;
        let mut hits = 0;
        for &point in points {
            let p = Vec3::from_array(point) - self.center;
            let z = p.dot(forward);
            if !p.is_finite() || !z.is_finite() {
                return Err("invalid view point".into());
            }
            if near.is_some_and(|depth| z + inverse.recip() < depth) {
                clipped += 1;
                continue;
            }
            let w = 1. + inverse * z;
            let x = p.dot(horizontal) / w * self.scale + origin[0];
            let y = p.dot(up) / w * -self.scale + origin[1];
            if w < min_w || w <= 0. || !w.is_finite() || !x.is_finite() || !y.is_finite() {
                return Err("Geometry too close to the camera".into());
            }
            if let Some([top, bottom]) = rows {
                hits += usize::from(x >= 0. && x < tile && y >= top && y < bottom);
            }
            cropped |= x < 0. || x > tile || y < 0. || y > tile;
        }
        Ok((WitnessVisibility { horizontal, near, cropped: cropped || clipped > 0, clipped }, hits))
    }
}

/// Back-project sparse winning samples of a two-times supersampled view.
/// Rows are raster x, y and interpolated depth. Output is XYZ millimetres
/// followed by the corresponding integer pixel in the displayed crop.
pub struct WitnessSampling {
    pub axes: [[f64; 3]; 3],
    pub center: Vec3,
    pub size: f64,
    pub span: f64,
    pub crop: [f64; 2],
    /// Inverse distance, scale, principal point, raster origin and window width.
    pub camera: Option<[f64; 7]>,
}

impl WitnessSampling {
    fn overview_scale(size: f64, span: f64) -> f64 {
        0.92 * size / span
    }

    pub fn unproject(&self, samples: &[[f64; 3]], out: &mut [[f64; 5]]) -> Result<(), String> {
        if samples.len() != out.len() || !self.center.is_finite()
            || self.axes.iter().flatten().chain(&self.crop).any(|x| !x.is_finite())
            || !self.size.is_finite() || self.size <= 0. || !self.span.is_finite() || self.span <= 0.
            || self.camera.is_some_and(|p| p.iter().any(|v| !v.is_finite())
                || p[0] < 0. || p[1] <= 0. || p[6] <= 0.)
        {
            return Err("invalid sample view".into());
        }
        let [right, up, forward] = self.axes.map(Vec3::from_array);
        let n = 2. * self.size;
        let scale = Self::overview_scale(self.size, self.span);
        for (&[x, y, depth], result) in samples.iter().zip(out) {
            if x < 0. || x >= n || y < 0. || y >= n || x.fract() != 0. || y.fract() != 0.
                || !depth.is_finite()
            {
                return Err("invalid raster sample".into());
            }
            let (u, v, z) = if let Some([inverse, zoom, cx, cy, ox, oy, side]) = self.camera {
                let (d, w) = Self::raster_depth(depth, zoom * n / side, inverse);
                if w <= 0. {
                    return Err("sample beyond projection".into());
                }
                let z = d / w;
                let step = (1. + inverse * z) / zoom;
                (((x + 0.5) * side / n + ox - cx) * step,
                 -((y + 0.5) * side / n + oy - cy) * step, z)
            } else {
                ((x + 0.5 - self.size) / (2. * scale), -(y + 0.5 - self.size) / (2. * scale),
                 depth * (self.span / (0.92 * n)))
            };
            let world = (self.center + (right * u + up * v + forward * z)) * 1000.;
            if !world.is_finite() {
                return Err("invalid sample position".into());
            }
            *result = [world.x, world.y, world.z,
                       (x / 2.).floor() - self.crop[0], (y / 2.).floor() - self.crop[1]];
        }
        Ok(())
    }
}

impl WitnessMap {
    /// Display crop of a two-times supersampled view, including the existing
    /// four-percent margin. Bounds are raster edges, not sample centres.
    pub fn overview_crop(
        low: [f64; 2],
        high: [f64; 2],
        size: u32,
    ) -> Result<[u32; 4], String> {
        if size == 0 || low.iter().chain(&high).any(|x| !x.is_finite())
            || low[0] > high[0] || low[1] > high[1]
        {
            return Err("invalid overview bounds".into());
        }
        let pad = (size as f64 * 0.04).ceil();
        let [left, top] = low.map(|x| ((x / 2.).floor() - pad).max(0.) as u32);
        let [right, bottom] = high.map(|x| ((x / 2.).ceil() + pad).min(size as f64) as u32);
        if left >= right || top >= bottom {
            return Err("empty overview crop".into());
        }
        Ok([left, top, right, bottom])
    }

    pub fn overview(
        axes: [[f64; 3]; 3],
        center: [f64; 3],
        span: f64,
        size: u32,
        crop: [u32; 4],
    ) -> Result<(Self, f64), String> {
        let side = size as f64;
        let scale = WitnessSampling::overview_scale(side, span);
        let lens = [0., scale, side / 2., side / 2.];
        let offset = [crop[0] as f64, crop[1] as f64];
        let map = Self::from_view(axes, center, lens, side, offset, None)?;
        Ok((map, 1000. / scale))
    }
}

impl CircularWitness {
    /// Width of the inspection section around an already measured opening.
    pub fn section_span_mm(&self) -> Result<f64, String> {
        let span = self.diameter * 1.7;
        if !span.is_finite() {
            return Err("invalid section span".into());
        }
        Ok(span)
    }
}

/// Bounds of one mounted child and a measured child/support witness pair.
/// Points on the support do not contribute if they are not witnesses.
pub struct MountSample {
    pub bounds_m: [[f64; 3]; 2],
    pub witnesses_mm: [[f64; 3]; 2],
    pub separated: bool,
}

impl MountSample {
    /// One frame across revisions. Prefer the longest real separation. A seated
    /// part uses the offset from its centre to the contact midpoint instead.
    pub fn comparison(
        samples: &[Self],
        axes: [[f64; 3]; 3],
    ) -> Result<(usize, Vec3, f64), String> {
        if samples.is_empty() || axes.iter().flatten().any(|x| !x.is_finite()) {
            return Err("invalid mount comparison".into());
        }
        let mut points = Vec::with_capacity(samples.len() * 4);
        let mut best = Vec3::ZERO;
        let mut longest = -1.;
        let separated = samples.iter().any(|s| s.separated);
        for sample in samples {
            let bounds = sample.bounds_m.map(Vec3::from_array);
            let child = Envelope::measure(bounds)?;
            let [a, b] = sample.witnesses_mm.map(|p| Vec3::from_array(p) / 1000.);
            points.extend(bounds);
            points.extend([a, b]);
            if sample.separated != separated {
                continue;
            }
            let direction = if separated { b - a } else { (a + b) / 2. - child.center };
            let length = direction.len();
            if length > longest {
                longest = length;
                best = direction;
            }
        }
        let union = Envelope::measure(points)?;
        let mut index = 0;
        let mut depth = f64::INFINITY;
        for (i, axis) in axes.into_iter().enumerate() {
            let z = Vec3::from_array(axis).dot(best).abs();
            if z < depth {
                index = i;
                depth = z;
            }
        }
        let span = (union.longest * 1.38).max(1e-4);
        if !depth.is_finite() || !span.is_finite() {
            return Err("unrepresentable mount comparison".into());
        }
        Ok((index, union.center, span))
    }
}

impl WitnessMap {
    fn dimensions_mm(target: Vec3, size: f64, scale: f64) -> ([f64; 3], f64) {
        ((target * 1000.).to_array(), 1000. * size / scale)
    }

    /// Unrounded camera parameters for replay. Preserve division by the
    /// stored inverse distance rather than multiplying by its reciprocal.
    pub fn redraw(
        center: Vec3,
        forward: Vec3,
        inverse: f64,
        scale: f64,
        size: f64,
    ) -> Result<([f64; 3], f64, Option<[f64; 3]>), String> {
        if !forward.is_finite() || !inverse.is_finite() || inverse < 0.
            || !scale.is_finite() || scale <= 0. || !size.is_finite() || size <= 0.
        {
            return Err("invalid stored view".into());
        }
        let (target, span) = Self::dimensions_mm(center, size, scale);
        let eye = (inverse > 0.).then(|| ((center - forward / inverse) * 1000.).to_array());
        if !span.is_finite() || target.iter().chain(eye.iter().flatten()).any(|x| !x.is_finite()) {
            return Err("stored view overflow".into());
        }
        Ok((target, span, eye))
    }
}


/// Four signed silhouette boundaries sampled on the two image axes.
/// The outer stations of each 56-bin run are excluded.
#[repr(C)]
pub struct SilhouetteProfile {
    pub span: f64,
    low: [f64; 2],
    high: [f64; 2],
    values: [f64; 216],
}

impl SilhouetteProfile {
    pub const NARROW: &'static str = "Insufficient silhouette extent";
    pub const FRAGMENTED: &'static str = "Fragmented subject";

    fn scan(&self, points: &[[f64; 2]]) -> [f64; 216] {
        let mut result = [f64::NEG_INFINITY; 216];
        for axis in 0..2 {
            let step = 56. / (self.high[axis] - self.low[axis]);
            for p in points {
                let bin = ((p[axis] - self.low[axis]) * step).floor() as usize;
                if (1..55).contains(&bin) {
                    let i = axis * 108 + bin - 1;
                    result[i] = result[i].max(-p[1 - axis]);
                    result[i + 54] = result[i + 54].max(p[1 - axis]);
                }
            }
        }
        result
    }

    /// Fit robust bounds to the 0.05 and 99.95 percentiles in source pixels.
    pub fn measure(points: &[[f64; 2]]) -> Result<Self, String> {
        if points.is_empty() || points.iter().flatten().any(|v| !v.is_finite()) {
            return Err("Invalid silhouette samples".into());
        }
        let mut low = [0.; 2];
        let mut high = [0.; 2];
        for axis in 0..2 {
            let mut values: Vec<_> = points.iter().map(|p| p[axis]).collect();
            values.sort_unstable_by(f64::total_cmp);
            let percentile = |q: f64| {
                let rank = (values.len() - 1) as f64 * q;
                let a = values[rank.floor() as usize];
                let b = values[rank.ceil() as usize];
                let f = rank.fract();
                if f < 0.5 { a + (b - a) * f } else { b - (b - a) * (1. - f) }
            };
            low[axis] = percentile(0.05 / 100.);
            high[axis] = percentile(99.95 / 100.);
        }
        let (w, h) = (high[0] - low[0], high[1] - low[1]);
        let span = w.max(h);
        if !span.is_finite() || span <= 0. || w.min(h) < 0.08 * span {
            return Err(Self::NARROW.into());
        }
        let mut profile = Self { span, low, high, values: [0.; 216] };
        profile.values = profile.scan(points);
        if profile.values.iter().filter(|v| v.is_finite()).count() * 100 < 95 * 216 {
            return Err(Self::FRAGMENTED.into());
        }
        Ok(profile)
    }

    /// Return profile loss and the scale and translation used for the candidate.
    /// A zero input scale requests the initial least-squares extent match.
    pub fn compare(
        &self, cloud: &[[f64; 3]], [yaw, pitch, roll, k, scale, x, y]: [f64; 7],
    ) -> Result<[f64; 4], String> {
        if cloud.is_empty() || !self.span.is_finite() || self.span <= 0.
            || [k, scale, x, y].iter().any(|v| !v.is_finite())
        {
            return Err("Invalid silhouette pose".into());
        }
        let [right, up, forward] = WitnessMap::camera_axes([yaw, pitch, roll])?;
        let mut lo = [f64::INFINITY; 2];
        let mut hi = [f64::NEG_INFINITY; 2];
        let mut points = Vec::with_capacity(cloud.len());
        for &point in cloud {
            let q = Vec3::from_array(point);
            let w = 1. + q.dot(forward) * k;
            let xy = [q.dot(right) / w, -q.dot(up) / w];
            if w <= 0. || !w.is_finite() || !xy.iter().all(|v| v.is_finite()) {
                return Err("Invalid silhouette projection".into());
            }
            for i in 0..2 {
                lo[i] = lo[i].min(xy[i]);
                hi[i] = hi[i].max(xy[i]);
            }
            points.push(xy);
        }
        let extent = [hi[0] - lo[0], hi[1] - lo[1]];
        let target = [self.high[0] - self.low[0], self.high[1] - self.low[1]];
        let (scale, offset) = if scale == 0. {
            let [u, v] = extent;
            let fit = (u * target[0] + v * target[1]) / (u * u + v * v);
            let mid = |i: usize| (self.high[i] + self.low[i]) / 2. - fit * (hi[i] + lo[i]) / 2.;
            (fit, [mid(0), mid(1)])
        } else {
            (scale, [x, y])
        };
        for xy in &mut points {
            for i in 0..2 {
                xy[i] = xy[i] * scale + offset[i];
            }
        }
        let mut sum = 0.;
        let mut total = 0.;
        for (i, value) in self.scan(&points).into_iter().enumerate() {
            let expected = self.values[i];
            if expected.is_finite() {
                let weight = match i {
                    54..=107 => 0.22,
                    144..=161 | 198..=215 => 0.12,
                    _ => 1.,
                };
                sum += weight * ((value - expected).abs() / self.span).min(0.16);
                total += weight;
            }
        }
        let gap = (extent[0] * scale - target[0]).hypot(extent[1] * scale - target[1]);
        let loss = sum / total + 0.18 * gap / self.span;
        let result = [loss, scale, offset[0], offset[1]];
        if !result.iter().all(|v| v.is_finite()) {
            return Err("Invalid silhouette score".into());
        }
        Ok(result)
    }
}

impl WitnessMap {
    fn unrolled_axes(yaw: f64, pitch: f64) -> [Vec3; 3] {
        Self::unrolled_radians(yaw.to_radians(), pitch.to_radians())
    }

    fn unrolled_radians(yaw: f64, pitch: f64) -> [Vec3; 3] {
        let (s, d) = yaw.sin_cos();
        let (t, e) = pitch.sin_cos();
        [
            Vec3::new(d, 0., -s),
            Vec3::new(-s * t, e, -d * t),
            Vec3::new(s * e, t, d * e),
        ]
    }

    /// Named study views use exact radians to keep projection cache keys stable.
    pub fn study_axes(view: u32) -> Option<[Vec3; 3]> {
        use std::f64::consts::{FRAC_PI_2, PI};
        let (yaw, pitch) = match view {
            0 => (0.48, -0.28),
            1 => (0., 0.),
            2 => (PI, 0.),
            3 => (PI + 0.48, -0.28),
            4 => (PI - 0.48, -0.28),
            5 => (-0.48, -0.28),
            6 => (1.08, -0.28),
            7 => (-1.08, -0.28),
            8 => (FRAC_PI_2, 0.),
            9 => (-FRAC_PI_2, 0.),
            10 => (0., -FRAC_PI_2),
            11 => (0., FRAC_PI_2),
            _ => return None,
        };
        Some(Self::unrolled_radians(yaw, pitch))
    }

    fn surface_axes([yaw, elevation]: [f64; 2]) -> [Vec3; 2] {
        let [right, up, _] = Self::unrolled_axes(yaw, -elevation);
        [right, up]
    }

    /// Score projected front-facing creases against eight unsigned gradient
    /// bins. Each crease contributes nine interior samples weighted by length.
    pub fn crease_support(
        lines: &[[[[f64; 3]; 2]; 2]], field: &[f64], width: usize, height: usize,
        factor: f64, [yaw, pitch, roll, inverse, scale, x, y]: [f64; 7],
    ) -> Result<f64, String> {
        if width == 0 || height == 0 || !factor.is_finite() || factor <= 0.
            || width.checked_mul(height).and_then(|v| v.checked_mul(8)) != Some(field.len())
            || [inverse, scale, x, y].iter().any(|v| !v.is_finite())
        {
            return Err("Invalid crease field".into());
        }
        let [right, up, forward] = Self::camera_axes([yaw, pitch, roll])?;
        let project = |point: Vec3| -> Result<[f64; 2], String> {
            let w = 1. + inverse * point.dot(forward);
            let u = (point.dot(right) * scale / w + x) * factor;
            let v = (point.dot(up) * -scale / w + y) * factor;
            if w <= 0. || !w.is_finite() || !u.is_finite() || !v.is_finite() {
                return Err("Invalid crease projection".into());
            }
            Ok([u, v])
        };
        let (mut sum, mut total) = (0., 0.);
        for &[ends, normals] in lines {
            let [a, b] = ends.map(Vec3::from_array);
            let view = forward + a * inverse;
            let sides = normals.map(Vec3::from_array);
            if !a.is_finite() || !b.is_finite() || !sides.iter().all(|v| v.is_finite()) {
                return Err("Invalid crease samples".into());
            }
            if !sides.iter().any(|v| v.dot(view) < 0.) {
                continue;
            }
            let [u, v] = project(a)?;
            let [s, t] = project(b)?;
            let (dx, dy) = (s - u, t - v);
            let bin = Self::unsigned_bin(-dy, dx);
            let mut hits = 0.;
            for i in 0..9 {
                let fraction = if i == 8 { 0.92 } else { 0.08 + i as f64 * ((0.92 - 0.08) / 8.) };
                let col = ((u + dx * fraction) as usize).min(width - 1);
                let row = ((v + dy * fraction) as usize).min(height - 1);
                hits += field[(bin * height + row) * width + col];
            }
            let weight = dx.hypot(dy).max(0.001);
            sum += hits / 9. * weight;
            total += weight;
        }
        if !sum.is_finite() || !total.is_finite() {
            return Err("Invalid crease score".into());
        }
        Ok(if total == 0. { 0. } else { sum / total })
    }

    /// One bounded Gauss-Newton update for yaw, pitch and scaled inverse
    /// distance. A deficient Jacobian leaves the caller's current pose intact.
    pub fn landmark_step(
        world: &[[f64; 3]], pixels: &[[f64; 2]], center: Vec3, size: f64, radius: f64,
        pose: [f64; 7],
    ) -> Result<Option<[f64; 8]>, String> {
        if world.len() != pixels.len() || world.is_empty() || !radius.is_finite() || radius <= 0.
            || !size.is_finite() || size <= 0. || pose.iter().any(|v| !v.is_finite())
        {
            return Err("Invalid landmark step".into());
        }
        let current = [pose[0], pose[1], pose[3] * radius];
        let at = |[yaw, pitch, scaled]: [f64; 3]| -> Result<[f64; 8], String> {
            let k = scaled.clamp(0., 0.67) / radius;
            let [loss, roll, scale, x, y] =
                Self::landmark_fit(world, pixels, center, size, [yaw, pitch, k])?;
            Ok([loss, yaw, pitch, roll, k, scale, x, y])
        };
        let residual = |p: &[f64]| -> Result<Vec<f64>, String> {
            let camera = PhotoWindow {
                axes: Self::camera_axes([p[0], p[1], p[2]])?.map(|v| v.to_array()),
                center, inverse: p[3], scale: p[4], principal: [p[5], p[6]],
            };
            let mut r = Vec::with_capacity(world.len() * 2);
            for (&point, &[u, v]) in world.iter().zip(pixels) {
                let [x, y, _] = camera.screen(point, 0.12)?;
                r.extend([x - u, y - v]);
            }
            Ok(r)
        };
        let r = residual(&pose)?;
        let mut jac = vec![[0.; 3]; r.len()];
        for (i, dt) in [0.01, 0.01, 0.0001].into_iter().enumerate() {
            let mut x = current;
            x[i] += dt;
            let shifted = residual(&at(x)?[1..])?;
            for ((row, base), value) in jac.iter_mut().zip(&r).zip(shifted) {
                row[i] = (value - base) / dt;
            }
        }
        // Orthogonalized columns are U times singular value. Project the
        // residual into that basis, then rotate back to camera parameters.
        let (axes, scales) = orthogonal_columns(&mut jac)?;
        let cutoff = scales.into_iter().fold(0., f64::max) * 1e-7;
        if scales.iter().any(|&v| v <= cutoff) {
            return Ok(None);
        }
        let coeff = Vec3::from_array(std::array::from_fn(|i| {
            let dot = jac.iter().zip(&r).map(|(row, v)| row[i] * v).sum::<f64>();
            -dot / (scales[i] * scales[i])
        }));
        let limits = [8., 8., 0.12];
        let step: [f64; 3] = std::array::from_fn(|i| {
            Vec3::from_array(axes[i]).dot(coeff).clamp(-limits[i], limits[i])
        });
        let mut best = None;
        for t in [1., 0.5, 0.25] {
            let candidate = at(std::array::from_fn(|i| current[i] + step[i] * t))?;
            if best.is_none_or(|old| candidate < old) {
                best = Some(candidate);
            }
        }
        Ok(best)
    }

    /// Fit a planar similarity from camera coordinates to observed pixels.
    /// Image Y points down, so camera roll negates the fitted planar angle.
    /// Return normalized error with roll penalty, roll in degrees, scale and XY.
    pub fn landmark_fit(
        world: &[[f64; 3]], pixels: &[[f64; 2]], center: Vec3, size: f64,
        [yaw, pitch, inverse]: [f64; 3],
    ) -> Result<[f64; 5], String> {
        if world.is_empty() || world.len() != pixels.len() || !size.is_finite() || size <= 0.
            || !center.is_finite() || !inverse.is_finite() || inverse < 0.
        {
            return Err("Invalid landmark camera".into());
        }
        let [right, up, forward] = Self::unrolled_axes(yaw, pitch);
        let mut projected = Vec::with_capacity(world.len());
        let mut mean = [0.; 2];
        let mut target = [0.; 2];
        for (&point, &pixel) in world.iter().zip(pixels) {
            let q = Vec3::from_array(point) - center;
            let w = 1. + q.dot(forward) * inverse;
            if !w.is_finite() || w <= 0. {
                return Err("Invalid landmark depth".into());
            }
            let xy = [q.dot(right) / w, -q.dot(up) / w];
            projected.push(xy);
            for axis in 0..2 {
                mean[axis] += xy[axis];
                target[axis] += pixel[axis];
            }
        }
        let n = world.len() as f64;
        let [mx, my] = mean.map(|v| v / n);
        let [tx, ty] = target.map(|v| v / n);
        let (mut dot, mut cross, mut sum) = (0., 0., 0.);
        for (&[x, y], &[u, v]) in projected.iter().zip(pixels) {
            let (dx, dy) = (x - mx, y - my);
            dot += dx * (u - tx) + dy * (v - ty);
            cross += dx * (v - ty) - dy * (u - tx);
            sum += dx * dx + dy * dy;
        }
        let norm = sum.max(1e-10);
        let (a, b) = (dot / norm, cross / norm);
        let origin = [tx - (a * mx - b * my), ty - (a * my + b * mx)];
        let roll = -b.atan2(a).to_degrees();
        let squared = projected.iter().zip(pixels).map(|(&[x, y], &[u, v])| {
            let dx = a * x - b * y + origin[0] - u;
            let dy = b * x + a * y + origin[1] - v;
            dx * dx + dy * dy
        }).sum::<f64>();
        let loss = (squared / n).sqrt() / size + (roll.abs() - 25.).max(0.) / 90.;
        let result = [loss, roll, a.hypot(b), origin[0], origin[1]];
        if result.iter().any(|v| !v.is_finite()) {
            return Err("Invalid landmark fit".into());
        }
        Ok(result)
    }

    /// Compare optical directions, ignoring roll. Equality is distinct
    /// from both strict rejection and strict separation in view searches.
    pub fn camera_alignment(
        reference: [f64; 2], views: &[[f64; 2]], output: &mut [i8],
    ) -> Result<(), String> {
        if output.len() != views.len() || reference.iter().any(|v| !v.is_finite())
            || views.iter().flatten().any(|v| !v.is_finite())
        {
            return Err("Invalid camera direction".into());
        }
        let forward = Self::unrolled_axes(reference[0], reference[1])[2];
        for (&[yaw, pitch], result) in views.iter().zip(output) {
            let dot = forward.dot(Self::unrolled_axes(yaw, pitch)[2]);
            *result = if dot < 0.8 { -1 } else if dot > 0.8 { 1 } else { 0 };
        }
        Ok(())
    }

    /// A reflected world-to-camera basis reverses the visible winding.
    pub fn camera_reversed([x, y, z]: [Vec3; 3]) -> Result<bool, String> {
        let volume = x.dot(y.cross(z));
        if !volume.is_finite() || volume == 0. {
            return Err("Invalid camera basis".into());
        }
        Ok(volume < 0.)
    }

    /// World-to-camera rows for yaw, pitch and in-plane roll in degrees.
    /// Positive pitch is negative elevation in the surface view convention.
    pub fn camera_axes([yaw, pitch, roll]: [f64; 3]) -> Result<[Vec3; 3], String> {
        if !yaw.is_finite() || !pitch.is_finite() || !roll.is_finite() {
            return Err("Invalid camera angles".into());
        }
        let [right, up, forward] = Self::unrolled_axes(yaw, pitch);
        let (s, c) = roll.to_radians().sin_cos();
        Ok([right * c - up * s, right * s + up * c, forward])
    }

    /// Read a direction directly, or look back along a camera axis with
    /// a lateral offset. Avoid adding zero to an axial signed direction.
    pub fn direction_angles(
        axis: Vec3,
        lateral: Option<(Vec3, f64)>,
    ) -> Result<[f64; 2], String> {
        let eye = match lateral {
            Some((right, offset)) => -axis + right * offset,
            None => axis,
        };
        Self::surface_angles(eye)
    }

    fn surface_angles(eye: Vec3) -> Result<[f64; 2], String> {
        let length = eye.len();
        if !length.is_finite() || length <= 0. {
            return Err("Invalid surface direction".into());
        }
        let v = eye / length;
        let degrees = [(-v.x).atan2(-v.z).to_degrees(), v.y.clamp(-1., 1.).asin().to_degrees()];
        // Round the binary value directly, including half-even decimal ties.
        Ok(degrees.map(|x| format!("{x:.2}").parse::<f64>().unwrap()))
    }

    /// Oblique assembly and grazing profile views of the same panel.
    pub fn panel_views(normal: Vec3, along: Vec3, across: Vec3) -> Result<[[f64; 2]; 2], String> {
        Ok([
            Self::surface_angles(normal + across * 0.8 + along * 0.65)?,
            Self::surface_angles(normal * 0.35 + across)?,
        ])
    }

    /// Keep the original camera order: axial and four obliques per side.
    /// The intermediate rounded view defines the tangent frame at the poles.
    pub fn surface_views(normal: Vec3) -> Result<[[f64; 2]; 10], String> {
        let [right, up] = Self::surface_axes(Self::surface_angles(normal)?);
        let offset = 38_f64.to_radians().tan();
        let mut views = [[0.; 2]; 10];
        for (row, axis) in views.chunks_exact_mut(5).zip([normal, -normal]) {
            for (view, tangent) in row.iter_mut().zip([Vec3::ZERO, right, -right, up, -up]) {
                *view = Self::surface_angles(axis + tangent * offset)?;
            }
        }
        Ok(views)
    }
}


impl WitnessMap {
    /// Recenter a private corner buffer and bound all probe directions in metres.
    pub fn surface_probe(points: &mut [[f64; 3]], center: Vec3) -> Result<f64, String> {
        if points.is_empty() {
            return Err("Missing surface corners".into());
        }
        let mut radius = 0_f64;
        for row in points {
            let gap = WitnessGap::measure(center, Vec3::from_array(*row), 0.)?;
            *row = gap.delta.to_array();
            radius = radius.max(gap.distance);
        }
        Ok((2. * radius / 0.76).max(0.0001))
    }

    /// Common crop in millimetres for two visible views of the same centered patch.
    pub fn surface_crop(points: &[[f64; 3]], views: [[f64; 2]; 2]) -> Result<f64, String> {
        if points.is_empty() || views.iter().any(|[yaw, elevation]| {
            !(yaw.abs() <= 360. && elevation.abs() <= 90.)
        }) {
            return Err("Invalid surface crop".into());
        }
        let [[a, b], [c, d]] = views.map(Self::surface_axes);
        let mut extent = 0_f64;
        for row in points {
            let point = Vec3::from_array(*row);
            if !point.is_finite() {
                return Err("Invalid surface corner".into());
            }
            for axis in [a, b, c, d] {
                extent = extent.max(point.dot(axis).abs());
            }
        }
        let span = 2000. * extent / 0.74;
        if !span.is_finite() {
            return Err("Invalid surface span".into());
        }
        Ok(span.max(0.1))
    }
}


impl WitnessFit {
    /// Perspective half-angle tangent shared by fixed and fitted lenses.
    pub fn perspective_slope(fov: f64) -> Result<f64, String> {
        let slope = (fov.to_radians() / 2.).tan();
        if !(0. < fov && fov < 180.) || !slope.is_finite() || slope <= 0. {
            return Err("invalid camera parameters".into());
        }
        Ok(slope)
    }
}


impl WitnessSampling {
    /// Winning depth and run length are in sample units. The first sample
    /// occupies a quarter pixel in a decimated 2x raster, half in a full one.
    pub fn line_witness(
        axes: [[f64; 3]; 3],
        center: Vec3,
        size: f64,
        phase: f64,
        mm: f64,
        [col, row, depth, length]: [f64; 4],
    ) -> Result<[f64; 4], String> {
        if !(phase == 0.25 || phase == 0.5)
            || !(size.is_finite() && col >= 0. && col < size && row >= 0. && row < size)
            || !(mm > 0. && length >= 0.)
        {
            return Err("Invalid line sample".into());
        }
        let [right, up, forward] = axes.map(Vec3::from_array);
        let u = col + phase - size / 2.;
        let v = size / 2. - row - phase;
        let target = center * 1000. + (right * u + up * v + forward * depth) * mm;
        let span = length * mm * 1.5;
        if !target.is_finite() || !span.is_finite() {
            return Err("Invalid line witness".into());
        }
        Ok([target.x, target.y, target.z, span.max(10.)])
    }
}


impl WitnessFit {
    fn view_bounds(points: &[[f64; 3]], [right, up, forward]: [Vec3; 3]) -> Result<(Vec3, Envelope), String> {
        let bounds = Envelope::measure(points.iter().map(|&row| {
            let p = Vec3::from_array(row);
            Vec3::new(right.dot(p), up.dot(p), forward.dot(p))
        }))?;
        let origin = bounds.center;
        let center = right * origin.x + up * origin.y + forward * origin.z;
        Ok((center, bounds))
    }

    /// The raw study span precedes raster padding and the fitted-lens width floor.
    pub fn study_frame(points: &[[f64; 3]], axes: [[f64; 3]; 3]) -> Result<[f64; 4], String> {
        let (center, bounds) = Self::view_bounds(points, axes.map(Vec3::from_array))?;
        let span = bounds.size.x.max(bounds.size.y).max(1e-8);
        if !center.is_finite() || !span.is_finite() {
            return Err("Invalid study frame".into());
        }
        Ok([center.x, center.y, center.z, span])
    }
}


impl WitnessSampling {
    /// Survey depth is already in metres. Only the even raster samples
    /// survived decimation, so their phase on this grid is a quarter pixel.
    pub fn survey_winners(
        &self,
        samples: &[[f64; 4]],
        output: &mut [[f64; 4]],
    ) -> Result<[f64; 7], String> {
        if samples.len() != output.len() || !self.center.is_finite()
            || self.axes.iter().flatten().any(|v| !v.is_finite())
            || self.camera.is_some() || self.crop != [0., 0.]
            || !(self.size.is_finite() && self.size > 0. && self.span.is_finite() && self.span > 0.)
        {
            return Err("Invalid survey view".into());
        }
        let [right, up, forward] = self.axes.map(Vec3::from_array);
        let scale = self.span / (0.92 * self.size);
        let mm = 1000. * scale;
        let x_axis = right / mm;
        let y_axis = up / mm;
        if !x_axis.is_finite() || !y_axis.is_finite() || !mm.is_finite() {
            return Err("Invalid survey projection".into());
        }
        for (&[x, y, depth, reference], row) in samples.iter().zip(output) {
            if !(x >= 0. && x < self.size && y >= 0. && y < self.size) {
                return Err("Invalid survey pixel".into());
            }
            let u = (x + 0.25 - self.size / 2.) * scale;
            let v = (self.size / 2. - y - 0.25) * scale;
            let point = self.center + (right * u + up * v + forward * depth);
            if !point.is_finite() {
                return Err("Invalid survey point".into());
            }
            // Positive infinity is the background of an absent reference fragment.
            if !reference.is_finite() && reference != f64::INFINITY {
                return Err("Invalid survey reference depth".into());
            }
            let gap = (reference - depth).abs() > self.span * 0.015;
            *row = [point.x, point.y, point.z, if gap { 1. } else { 0. }];
        }
        Ok([scale, x_axis.x, x_axis.y, x_axis.z, y_axis.x, y_axis.y, y_axis.z])
    }
}


impl WitnessSampling {
    /// Largest image displacement among observed part/view pairs. Rows hold
    /// two pixels/mm projection vectors followed by an edit vector in mm.
    pub fn max_step_px(rows: &[[f64; 9]]) -> Result<f64, String> {
        if rows.is_empty() {
            return Err("Missing survey projections".into());
        }
        let mut largest = 0_f64;
        for &[a, b, c, d, e, f, x, y, z] in rows {
            let step = Vec3::new(x, y, z);
            let u = Vec3::new(a, b, c).dot(step);
            let v = Vec3::new(d, e, f).dot(step);
            let length = Vec3::new(u, v, 0.).len();
            if !length.is_finite() {
                return Err("Invalid survey displacement".into());
            }
            largest = largest.max(length);
        }
        Ok(largest)
    }
}


impl WitnessSampling {
    fn raster_depth(value: f64, zoom: f64, inverse: f64) -> (f64, f64) {
        let d = value / zoom;
        (d, 1. - inverse * d)
    }

    /// Convert a complete depth plane, or only its even winners. Dense
    /// inspection retains background and signed depths beyond the pole.
    pub fn metric_depth(
        input: &[f64],
        output: &mut [f64],
        n: usize,
        stride: usize,
        span: f64,
        camera: Option<[f64; 3]>,
    ) -> Result<(), String> {
        if n == 0 || !matches!(stride, 1 | 2) || n % stride != 0
            || n.checked_mul(n) != Some(input.len()) || (n / stride).pow(2) != output.len()
        {
            return Err("Invalid witness raster".into());
        }
        let count = n / stride;
        let rows = input.chunks_exact(n).step_by(stride).zip(output.chunks_exact_mut(count));
        if let Some([inverse, scale, side]) = camera {
            let zoom = scale * n as f64 / side;
            if !inverse.is_finite() || inverse < 0. || !zoom.is_finite() || zoom <= 0. || side <= 0. {
                return Err("Invalid witness lens".into());
            }
            for (row, result) in rows {
                for (target, &value) in result.iter_mut().zip(row.iter().step_by(stride)) {
                    let (d, w) = Self::raster_depth(value, zoom, inverse);
                    *target = if d.is_finite() { d / w } else { f64::INFINITY };
                }
            }
        } else {
            let step = span / (0.92 * n as f64);
            if !step.is_finite() || step <= 0. {
                return Err("Invalid witness span".into());
            }
            for (row, result) in rows {
                for (target, &value) in result.iter_mut().zip(row.iter().step_by(stride)) {
                    let scaled = value * step;
                    if value != f64::INFINITY && !scaled.is_finite() {
                        return Err("Invalid orthographic depth".into());
                    }
                    *target = scaled;
                }
            }
        }
        Ok(())
    }
}


impl WitnessSampling {
    /// Normalize metric depths for ridge and joint tracing. Decimated
    /// winners carry the actual lens step, full scans the raw study span.
    pub fn line_depth(
        input: &[f64],
        output: &mut [f64],
        size: usize,
        measure: f64,
        full_scan: bool,
    ) -> Result<f64, String> {
        if size == 0 || size.checked_mul(size) != Some(input.len()) || output.len() != input.len() {
            return Err("Invalid line depth plane".into());
        }
        let step = if full_scan { measure * 1000. / (0.92 * size as f64) } else { measure * 1000. };
        if !step.is_finite() || step <= 0. {
            return Err("Invalid line depth scale".into());
        }
        if full_scan {
            for (dst, z) in output.iter_mut().zip(input) {
                *dst = z * 1000. / step;
            }
        } else {
            for (dst, z) in output.iter_mut().zip(input) {
                *dst = z / measure;
            }
        }
        Ok(step)
    }
}


impl WitnessFit {
    /// Common review frame, optionally with a local patch on a taller sheet.
    /// Use the original projected midpoint, avoiding a round-trip via world space.
    pub fn review_frame(
        points: &[[f64; 3]],
        axes: [[f64; 3]; 3],
        inset: Option<[f64; 6]>,
    ) -> Result<[f64; 7], String> {
        let basis = axes.map(Vec3::from_array);
        let (center, bounds) = Self::view_bounds(points, basis)?;
        let extent = bounds.size.x.max(bounds.size.y).max(1e-6);
        let mut result = [center.x, center.y, center.z, extent, 0., 0., 0.];
        if let Some([x, y, z, span, width, height]) = inset {
            if !(span > 0. && width > 0. && height > 0.) {
                return Err("Invalid review inset".into());
            }
            let at = Vec3::new(x, y, z);
            let u = at.dot(basis[0]) - bounds.center.x;
            let v = at.dot(basis[1]) - bounds.center.y;
            result[4] = u * 0.92 * width / extent + width / 2.;
            result[5] = -v * 0.92 * width / extent + height / 2.;
            result[6] = span * width / extent / 2.;
        }
        if result.iter().any(|v| !v.is_finite()) {
            return Err("Invalid review frame".into());
        }
        Ok(result)
    }
}


impl WitnessSampling {
    /// Continuous 2x raster coordinates for visibility probes. Callers index
    /// winners only after projection, without display rounding or clipping.
    pub fn review_points(
        relative: &[[f64; 3]],
        axes: [[f64; 3]; 2],
        size: f64,
        span: f64,
        output: &mut [[f64; 2]],
    ) -> Result<(), String> {
        if output.len() != relative.len() || !size.is_finite() || size <= 0.
            || !span.is_finite() || span <= 0.
        {
            return Err("Invalid review probe frame".into());
        }
        let [right, up] = axes.map(Vec3::from_array);
        let scale = 2. * Self::overview_scale(size, span);
        for (&row, result) in relative.iter().zip(output) {
            let point = Vec3::from_array(row);
            let x = point.dot(right) * scale + size;
            let y = -point.dot(up) * scale + size;
            if !x.is_finite() || !y.is_finite() {
                return Err("Invalid review probe".into());
            }
            *result = [x, y];
        }
        Ok(())
    }
}


/// Facing cues for the existing orthographic inspection views.
pub struct ReviewOrientation {
    pub axes: [(usize, bool); 3],
    pub back: bool,
    pub left: bool,
    pub left_quarter: bool,
}

impl ReviewOrientation {
    pub fn from_offset(delta: Vec3) -> Result<Self, String> {
        if !delta.is_finite() {
            return Err("Invalid review direction".into());
        }
        let v = delta.to_array();
        let mut order = [0_usize, 1, 2];
        order.sort_by(|&a, &b| v[b].abs().total_cmp(&v[a].abs()));
        let back = delta.z > 0.;
        let left = delta.x < 0.;
        Ok(Self {
            axes: order.map(|axis| (axis, v[axis] > 0.)),
            back,
            left,
            // On the centerline prefer the default front and rear views.
            left_quarter: if back { left } else { delta.x <= 0. },
        })
    }
}


impl WitnessFit {
    /// Local inspection uses the longest scene axis. A before/after edit
    /// instead uses the whole scene diagonal and a shared inclusion margin.
    pub fn detail_extent(
        diagonal: f64,
        scene: f64,
        edit: bool,
        single: bool,
    ) -> Result<[f64; 2], String> {
        if !diagonal.is_finite() || !scene.is_finite() || diagonal < 0. || scene < 0. {
            return Err("Invalid detail measurement".into());
        }
        let span = if edit {
            (diagonal * 1.3).max(scene * 0.045)
        } else {
            (diagonal * 1.24).max(scene * if single { 0.045 } else { 0.014 })
        }.max(1e-6);
        if !span.is_finite() {
            return Err("Invalid detail extent".into());
        }
        Ok([span, span * 0.55])
    }

    /// Dolly from one fitted perspective without fitting each distance again.
    /// Each row holds the target-plane span and the eye distance in metres.
    pub fn dolly(size: f64, scale: f64, inverse: f64) -> Result<[[f64; 2]; 3], String> {
        if [size, scale, inverse].iter().any(|v| !v.is_finite() || *v <= 0.) {
            return Err("Invalid dolly lens".into());
        }
        let rows = [1., 2., 4.].map(|factor| [factor * size / scale, factor / inverse]);
        if rows.iter().flatten().any(|v| !v.is_finite() || *v <= 0.) {
            return Err("Invalid dolly extent".into());
        }
        Ok(rows)
    }
}

/// A straight fit to a projected track. Distances are in raster samples.
pub struct LineTrack {
    pub slope: f64,
    pub residual: f64,
}

pub struct JointSection {
    pub length: f64,
    pub score: f64,
    pub run: f64,
    pub residual: f64,
    pub margin: f64,
    pub step: f64,
    /// Coverage and flat fraction in percent, then median dip and half-depth width.
    pub profile: Option<[f64; 4]>,
}

impl LineTrack {
    /// Each row holds scanline, boundary column, first and last visible columns.
    /// The last two columns are unused for a ridge fit.
    pub fn fit(rows: &[[u32; 4]]) -> Result<Self, String> {
        if rows.len() < 2 || rows.windows(2).any(|p| p[0][0].checked_add(1) != Some(p[1][0])) {
            return Err("Expected consecutive scanlines".into());
        }
        let count = rows.len() as f64;
        let mid = (count - 1.) * 0.5;
        let mean = rows.iter().map(|r| r[1] as f64).sum::<f64>() / count;
        let mut cov = 0.;
        let mut var = 0.;
        for (i, row) in rows.iter().enumerate() {
            let y = i as f64 - mid;
            cov += y * (row[1] as f64 - mean);
            var += y * y;
        }
        let slope = cov / var;
        let mut errors: Vec<_> = rows.iter().enumerate()
            .map(|(i, r)| (r[1] as f64 - (mean + slope * (i as f64 - mid))).abs())
            .collect();
        errors.sort_by(f64::total_cmp);
        let rank = (count - 1.) * 0.95;
        let lo = errors[rank.floor() as usize];
        let hi = errors[rank.ceil() as usize];
        Ok(Self { slope, residual: lo + (hi - lo) * rank.fract() })
    }

    /// Reject a projected step above eight samples. A missing profile does not
    /// invalidate the joint itself, e.g. near an outer silhouette.
    pub fn joint(
        rows: &[[u32; 4]],
        depth: &[f64],
        size: usize,
        transpose: bool,
        scale: f64,
    ) -> Result<Option<JointSection>, String> {
        if size.checked_mul(size) != Some(depth.len()) || scale <= 0. || !scale.is_finite() {
            return Err("Invalid joint plane".into());
        }
        let mut steps = Vec::with_capacity(rows.len());
        let mut margins = Vec::with_capacity(rows.len());
        let mut peaks = Vec::new();
        let mut widths = Vec::new();
        for &[y, x, left, right] in rows {
            if y as usize >= size || right as usize >= size || x < left || x >= right {
                return Err("Invalid joint bounds".into());
            }
            let (y, x) = (y as usize, x as usize);
            let at = |i| depth[if transpose { i * size + y } else { y * size + i }];
            let step = (at(x) - at(x + 1)).abs();
            if !step.is_finite() {
                return Err("Missing joint depth".into());
            }
            steps.push(step);
            margins.push((x as f64 - left as f64 + 0.5).min(right as f64 - x as f64 - 0.5));
            if x < 8 || x + 8 >= size {
                continue;
            }
            let values: [f64; 16] = std::array::from_fn(|i| at(x - 7 + i));
            if let Some((peak, width)) = Self::relief(values) {
                peaks.push(peak);
                widths.push(width);
            }
        }
        let fit = Self::fit(rows)?;
        let step = pair_median(steps);
        if step > 8. {
            return Ok(None);
        }
        let length = rows.len() as f64 * 1_f64.hypot(fit.slope);
        let profile = (!peaks.is_empty()).then(|| {
            let flat = peaks.iter().filter(|&&v| v < 0.25).count();
            [
                100. * peaks.len() as f64 / rows.len() as f64,
                100. * (flat as f64 / peaks.len() as f64),
                pair_median(peaks) * scale,
                pair_median(widths) * scale,
            ]
        });
        Ok(Some(JointSection {
            length,
            score: length * (1. + fit.residual.min(6.) * 0.1),
            run: length * scale,
            residual: fit.residual * scale,
            margin: pair_median(margins) * scale,
            step: step * scale,
            profile,
        }))
    }

    fn relief(mut values: [f64; 16]) -> Option<(f64, f64)> {
        if values.iter().any(|z| !z.is_finite())
            || values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                - values.iter().copied().fold(f64::INFINITY, f64::min) >= 16.
        {
            return None;
        }
        let start = values[0];
        let delta = values[15] - start;
        for (i, v) in values.iter_mut().enumerate() {
            *v -= start + delta * (i as f64 * (1. / 15.));
        }
        // Keep the first maximum nearest the ownership transition. Only
        // count the contiguous half-depth run, ignoring other engravings.
        let mut mid = 6;
        for i in 7..10 {
            if values[i] > values[mid] {
                mid = i;
            }
        }
        let peak = values[mid].max(0.);
        if peak < 0.25 {
            return Some((peak, 0.));
        }
        let mut lo = mid;
        let mut hi = mid;
        while lo > 0 && values[lo - 1] > peak * 0.5 {
            lo -= 1;
        }
        while hi < 15 && values[hi + 1] > peak * 0.5 {
            hi += 1;
        }
        Some((peak, (hi - lo + 1) as f64))
    }
}

/// Endpoints are actual peak winners, in the scan orientation.
pub struct RidgeBreak {
    pub from: [usize; 2],
    pub to: [usize; 2],
    pub gap: f64,
    pub score: f64,
    pub interruption: f64,
    pub flank_runs: [f64; 2],
    pub offset: f64,
}

struct Ridge {
    start: [usize; 2],
    end: [usize; 2],
    length: usize,
    slope: f64,
}

impl Ridge {
    fn retain(rows: &[[u32; 4]], best: &mut Vec<Self>) -> Result<(), String> {
        if rows.len() < 28 {
            return Ok(());
        }
        let track = LineTrack::fit(rows)?;
        if track.residual >= 2. {
            return Ok(());
        }
        let point = |r: [u32; 4]| [r[0] as usize, r[1] as usize];
        let ridge = Self {
            start: point(rows[0]),
            end: point(rows[rows.len() - 1]),
            length: rows.len(),
            slope: track.slope,
        };
        // Same order as a stable sort of tracks by descending length,
        // even though open tracks finish in a different order.
        let index = best.partition_point(|r| {
            r.length > ridge.length || (r.length == ridge.length && r.start < ridge.start)
        });
        if index < 96 {
            best.insert(index, ridge);
            best.truncate(96);
        }
        Ok(())
    }
}

impl RidgeBreak {
    /// Detect aligned interruptions in a square depth plane measured in samples.
    /// Input owners are negative outside the visible surface.
    pub fn measure(
        depth: &[f64],
        owners: &[i32],
        size: usize,
        scale: f64,
    ) -> Result<Vec<Self>, String> {
        if size < 8 || size.checked_mul(size) != Some(depth.len())
            || depth.len() != owners.len() || !scale.is_finite() || scale <= 0.
        {
            return Err("Invalid ridge plane".into());
        }
        let mut peaks = vec![false; depth.len()];
        let mut best = Vec::new();
        let mut previous = vec![Vec::<[u32; 4]>::new(); size];
        let mut current = previous.clone();
        let mut ridge = vec![0.; size];
        for (y, row) in depth.chunks_exact(size).enumerate() {
            for x in 3..size - 3 {
                let left = row[x - 3] - row[x];
                let right = row[x + 3] - row[x];
                ridge[x] = left + right;
                peaks[y * size + x] = left.abs() < 6. && right.abs() < 6. && ridge[x] > 0.8;
            }
            peaks[y * size + 3] = false;
            peaks[y * size + size - 4] = false;
            for x in 4..size - 4 {
                let peak = &mut peaks[y * size + x];
                *peak &= ridge[x] > ridge[x - 1] && ridge[x] >= ridge[x + 1];
                if *peak {
                    for prev in [x, x - 1, x + 1] {
                        if !previous[prev].is_empty() {
                            std::mem::swap(&mut current[x], &mut previous[prev]);
                            break;
                        }
                    }
                    current[x].push([y as u32, x as u32, 0, 0]);
                }
            }
            for rows in &mut previous {
                Ridge::retain(rows, &mut best)?;
                rows.clear();
            }
            std::mem::swap(&mut current, &mut previous);
        }
        for rows in previous {
            Ridge::retain(&rows, &mut best)?;
        }

        let mut result = Vec::new();
        for first in &best {
            let [y, x] = first.end;
            for second in &best {
                let [u, v] = second.start;
                let gap = u.saturating_sub(y);
                if !(10..=600.min(6 * (first.length + second.length))).contains(&gap)
                    || (first.slope - second.slope).abs() > 0.09
                {
                    continue;
                }
                let span = gap as f64;
                let dx = v as f64 - x as f64;
                let drift = (dx - 0.5 * (first.slope + second.slope) * span).abs();
                let start = depth[y * size + x];
                let dz = depth[u * size + v] - start;
                if drift > 4. + span * 0.04 || dz.abs() > span * 0.26 + 3. {
                    continue;
                }
                let mut hits = 0;
                let mut raised = 0;
                let mut errors = Vec::with_capacity(gap - 1);
                for i in 1..gap {
                    let col = (x as f64 + i as f64 * (dx / span)).round_ties_even() as usize;
                    let k = (y + i) * size + col;
                    hits += usize::from(owners[k] >= 0);
                    raised += usize::from(peaks[k - 1] || peaks[k] || peaks[k + 1]);
                    errors.push((depth[k] - (start + i as f64 * (dz / span))).abs());
                }
                let inside = (gap - 1) as f64;
                if hits as f64 / inside < 0.85 || raised as f64 / inside > 0.35
                    || pair_median(errors) > 12_f64.max(span * 0.20)
                {
                    continue;
                }
                result.push(Self {
                    from: first.end,
                    to: second.start,
                    gap: span,
                    score: first.length.min(second.length) as f64 * span.sqrt(),
                    interruption: span.hypot(dx) * scale,
                    flank_runs: [first.length as f64 * scale, second.length as f64 * scale],
                    offset: drift * scale,
                });
            }
        }
        Ok(result)
    }
}

impl WitnessFit {
    /// Fixed targets for assembly and grazing views of a panel, in millimetres.
    /// Subtract the assembly target before rotating to preserve small extents
    /// far from the origin. The detail width is independent of its view angle.
    pub fn profile_frames(
        points: &[[f64; 3]],
        axes: [[f64; 3]; 2],
        assembly: Vec3,
        detail: Vec3,
        span: f64,
    ) -> Result<[[f64; 4]; 2], String> {
        if points.is_empty() || !(span > 0.) {
            return Err("Invalid panel frame".into());
        }
        let axes = axes.map(Vec3::from_array);
        let mut extent = 0_f64;
        for &p in points {
            let offset = Vec3::from_array(p) - assembly;
            for axis in axes {
                let distance = offset.dot(axis).abs();
                if !distance.is_finite() {
                    return Err("Invalid panel projection".into());
                }
                extent = extent.max(distance);
            }
        }
        let frames = [(assembly, 2.2 * extent), (detail, 1.22 * span)].map(|(target, width)| {
            let ([x, y, z], mm) = WitnessMap::dimensions_mm(target, width, 1.);
            [x, y, z, mm]
        });
        if frames.iter().flatten().any(|v| !v.is_finite()) {
            return Err("Invalid panel frame".into());
        }
        Ok(frames)
    }
}

/// A fixed photo pose. Reuse it for both the crop and its callouts;
/// no near clipping or per-candidate fitting is permitted.
pub struct PhotoWindow {
    pub axes: [[f64; 3]; 3],
    pub center: Vec3,
    pub inverse: f64,
    pub scale: f64,
    pub principal: [f64; 2],
}

impl PhotoWindow {
    pub const CLOSE: &'static str = "Geometry too close to the camera";

    fn preview_w(near: f64, inverse: f64) -> f64 {
        near * inverse * (1. - 1e-8)
    }

    /// Keep the geometric plane exact. Only division by perspective W uses slack.
    pub fn near_limits(near: f64, inverse: f64) -> Result<[f64; 2], String> {
        let plane = near - 1. / inverse;
        let min_w = Self::preview_w(near, inverse);
        if near <= 0. || inverse <= 0. || !plane.is_finite() || !min_w.is_finite() {
            return Err("Invalid near plane".into());
        }
        Ok([plane, min_w])
    }

    /// Classify camera-local rows before any screen conversion.
    pub fn near_mask(points: &[[f64; 3]], plane: f64, output: &mut [u8]) -> Result<(), String> {
        if points.len() != output.len() || !plane.is_finite() {
            return Err("Invalid near mask".into());
        }
        for (&[_, _, z], flag) in points.iter().zip(output) {
            if !z.is_finite() {
                return Err("Invalid local depth".into());
            }
            *flag = u8::from(z >= plane);
        }
        Ok(())
    }

    /// Map projected screen pixels to a supersampled crop without shifting depth.
    pub fn draw_crop(
        points: &[[f64; 3]],
        origin: [f64; 2],
        side: f64,
        resolution: f64,
        output: &mut [[f64; 3]],
    ) -> Result<(), String> {
        let scale = resolution / side;
        if points.len() != output.len() || origin.iter().any(|v| !v.is_finite())
            || side <= 0. || !scale.is_finite() || scale <= 0.
        {
            return Err("Invalid projected crop".into());
        }
        for (&[x, y, z], row) in points.iter().zip(output) {
            *row = [(x - origin[0]) * scale, (y - origin[1]) * scale, z * scale];
            if row.iter().any(|v| !v.is_finite()) {
                return Err("Invalid projected crop row".into());
            }
        }
        Ok(())
    }

    /// Fit contrast around the supplied world center. Depth does not affect the span.
    pub fn contrast_span_mm(&self, points: &[[f64; 3]]) -> Result<f64, String> {
        if points.is_empty() {
            return Err("missing contrast points".into());
        }
        let mut extent = 0.0_f64;
        for &point in points {
            let [x, y, z] = self.camera_local(point);
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err("invalid contrast coordinates".into());
            }
            extent = extent.max(x.abs()).max(y.abs());
        }
        let span = extent * 2.5;
        if !span.is_finite() {
            return Err("invalid contrast span".into());
        }
        Ok(span.max(10.))
    }

    /// Signed camera coordinates before perspective, near clipping or pixel scaling.
    pub fn camera_local(&self, point: [f64; 3]) -> [f64; 3] {
        let q = Vec3::from_array(point) - self.center;
        self.axes.map(|axis| q.dot(Vec3::from_array(axis)))
    }

    fn screen(&self, point: [f64; 3], min_w: f64) -> Result<[f64; 3], String> {
        let [x, y, z] = self.camera_local(point);
        let w = 1. + self.inverse * z;
        if w < min_w {
            return Err(Self::CLOSE.into());
        }
        let xyz = [
            x / w * self.scale + self.principal[0],
            y / w * -self.scale + self.principal[1],
            z / w * self.scale,
        ];
        if !w.is_finite() || xyz.iter().any(|v| !v.is_finite()) {
            return Err("Invalid camera projection".into());
        }
        Ok(xyz)
    }

    fn project(&self, point: [f64; 3]) -> Result<[f64; 2], String> {
        let [x, y, _] = self.screen(point, 0.12)?;
        Ok([x, y])
    }

    /// Continuous preview pixels and screen-linear depth. An explicit
    /// inspection near plane is independent of the fixed photo crop.
    pub fn preview(
        &self, points: &[[f64; 3]], near: Option<f64>, output: &mut [[f64; 3]],
    ) -> Result<(), String> {
        if points.len() != output.len()
            || near.is_some_and(|v| !v.is_finite() || v <= 0. || self.inverse <= 0.)
        {
            return Err("Invalid preview parameters".into());
        }
        let min_w = near.map_or(0.12, |v| Self::preview_w(v, self.inverse));
        for (&point, out) in points.iter().zip(output) {
            *out = self.screen(point, min_w)?;
        }
        Ok(())
    }

    /// Reframe the projected assembly without changing perspective or roll.
    /// The resulting scale and pixel principal point also apply to its parent.
    pub fn fitted_review(&self, projected: &[[f64; 3]], side: f64) -> Result<[f64; 3], String> {
        if !side.is_finite() || side <= 0. || !self.scale.is_finite() || self.scale <= 0. {
            return Err("Invalid review lens".into());
        }
        let bounds = Envelope::measure(projected.iter().map(|p| Vec3::new(p[0], p[1], 0.)))?;
        let factor = 0.87 * side / bounds.size.x.max(bounds.size.y);
        let lens = [
            self.scale * factor,
            side * 0.5 + (self.principal[0] - bounds.center.x) * factor,
            side * 0.5 + (self.principal[1] - bounds.center.y) * factor,
        ];
        if lens[0] <= 0. || lens.iter().any(|v| !v.is_finite()) {
            return Err("Empty or unrepresentable review projection".into());
        }
        Ok(lens)
    }

    /// Orthographic raster coordinates, with signed depth in the same units.
    /// A shared frame is centered in world space before rotation. A standalone
    /// draw is centered on its projected bounds, including the depth midpoint.
    pub fn study_projection(
        &self, points: &[[f64; 3]], side: f64, span: Option<f64>, out: &mut [[f64; 3]],
    ) -> Result<(), String> {
        if points.is_empty() || points.len() != out.len() || !side.is_finite() || side <= 0.
            || span.is_some_and(|s| !s.is_finite() || s <= 0.)
        {
            return Err("Invalid study projection".into());
        }
        let half = side * 0.5;
        if let Some(width) = span {
            let camera = Self {
                axes: self.axes, center: self.center, inverse: 0.,
                scale: WitnessSampling::overview_scale(side, width), principal: [half; 2],
            };
            return camera.preview(points, None, out);
        }
        for (&point, row) in points.iter().zip(out.iter_mut()) {
            *row = self.camera_local(point);
        }
        let bounds = Envelope::measure(out.iter().copied().map(Vec3::from_array))?;
        let scale = 0.87 * side / bounds.size.x.max(bounds.size.y);
        if !scale.is_finite() {
            return Err("Empty study projection".into());
        }
        for row in out {
            let q = (Vec3::from_array(*row) - bounds.center) * scale;
            *row = [q.x + half, half - q.y, q.z];
            if row.iter().any(|v| !v.is_finite()) {
                return Err("Invalid study coordinates".into());
            }
        }
        Ok(())
    }

    /// The square window may extend beyond the shorter photo dimension.
    /// Return its origin, side, reliability and feature bounds in tile space.
    pub fn detail(
        &self, points: &[[f64; 3]], image: [f64; 2], size: f64,
    ) -> Result<[f64; 8], String> {
        if points.is_empty() || image.iter().any(|&v| v <= 0. || !v.is_finite())
            || size <= 0. || !size.is_finite()
        {
            return Err("Invalid detail window".into());
        }
        let mut lo = [f64::INFINITY; 2];
        let mut hi = [f64::NEG_INFINITY; 2];
        for &p in points {
            let xy = self.project(p)?;
            for i in 0..2 {
                lo[i] = lo[i].min(xy[i]);
                hi[i] = hi[i].max(xy[i]);
            }
        }
        let longest = image[0].max(image[1]);
        let extent = (hi[0] - lo[0]).max(hi[1] - lo[1]);
        let side = (extent * 1.38).max(longest * 0.19).ceil();
        let mut reliable = side <= longest;
        let mut result = [0.; 8];
        for i in 0..2 {
            let mid = (lo[i] + hi[i]) * 0.5;
            let spare = image[i] - side;
            let start = (mid - side * 0.5).round_ties_even().clamp(spare.min(0.), spare.max(0.));
            reliable &= mid >= 0. && mid < image[i];
            result[i] = start;
            result[4 + i] = (lo[i] - start) * size / side;
            result[6 + i] = (hi[i] - start) * size / side;
        }
        result[2] = side;
        result[3] = f64::from(u8::from(reliable));
        if result.iter().any(|v| !v.is_finite()) {
            return Err("Invalid detail extent".into());
        }
        Ok(result)
    }

    /// Rounded source pixels and floored buffer indices use different grids.
    pub fn mark(
        &self, point: [f64; 3], origin: [f64; 2], side: f64, size: f64,
    ) -> Result<[f64; 4], String> {
        let [x, y] = self.project(point)?;
        let col = ((x - origin[0]) * size / side).floor();
        let row = ((y - origin[1]) * size / side).floor();
        if !(side > 0. && size > 0. && col.is_finite() && row.is_finite()) {
            return Err("Invalid mark window".into());
        }
        Ok([x.round_ties_even(), y.round_ties_even(), col, row])
    }
}

/// Bounds of the selected winners in the original full tile (detail)
/// and in the displayed strip (comparison), both in single-resolution pixels.
pub struct PickWindow {
    pub detail: [usize; 3],
    pub comparison: [usize; 4],
}

impl WitnessSampling {
    pub fn pick_window(
        mask: &[u8], tile: usize, height: usize, top: usize,
    ) -> Result<Option<PickWindow>, String> {
        if tile == 0 || height == 0 || top > tile || height > tile - top
            || tile.checked_mul(height).and_then(|n| n.checked_mul(4)) != Some(mask.len())
        {
            return Err("Invalid pick window".into());
        }
        let mut left = 2 * tile;
        let mut right = 0;
        let mut first = 2 * height;
        let mut last = 0;
        for (y, row) in mask.chunks_exact(2 * tile).enumerate() {
            if let Some(x) = row.iter().position(|&v| v != 0) {
                first = first.min(y);
                last = y;
                left = left.min(x);
                right = right.max(row.iter().rposition(|&v| v != 0).unwrap_or(x));
            }
        }
        if first == 2 * height {
            return Ok(None);
        }
        let side = tile.min(48 + (right - left).max(last - first) / 2);
        // Keep the original supersample-index convention, without adding
        // a pixel-centre offset. Only the detail camera uses the full tile.
        let start = |lo: usize, hi: usize, offset: usize| {
            let mid = (lo + hi) as f64 / 4. + offset as f64;
            (mid - side as f64 / 2.).clamp(0., (tile - side) as f64).round_ties_even() as usize
        };
        Ok(Some(PickWindow {
            detail: [start(left, right, 0), start(first, last, top), side],
            comparison: [
                (left / 2).saturating_sub(36),
                (first / 2).saturating_sub(36),
                tile.min(right / 2 + 37),
                height.min(last / 2 + 37),
            ],
        }))
    }
}

impl PhotoWindow {
    /// Half-open rectangles for the five-pixel feature surround and the
    /// reliable interior of the source photo. Keep source pixel indices
    /// separate from destination tile coordinates.
    pub fn detail_limits(
        &self, points: &[[f64; 3]], image: [f64; 2], size: f64,
    ) -> Result<[f64; 12], String> {
        let frame = self.detail(points, image, size)?;
        if size.fract() != 0. || size > u32::MAX as f64 {
            return Err("Invalid detail resolution".into());
        }
        let mut result = [0.; 12];
        result[..4].copy_from_slice(&frame[..4]);
        for i in 0..2 {
            result[4 + i] = (frame[4 + i] - 5.).ceil().clamp(0., size);
            result[6 + i] = ((frame[6 + i] + 5.).floor() + 1.).clamp(0., size);
            // Find the first included tile index in the same arithmetic
            // order as the camera mapping, even at an exact edge.
            let first = |limit: f64| {
                let (mut lo, mut hi) = (0, size as u32);
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    if mid as f64 * frame[2] / size + frame[i] < limit {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                lo as f64
            };
            result[8 + i] = first(3.);
            result[10 + i] = first(image[i] - 3.);
        }
        Ok(result)
    }
}

/// Stable partition of an ordered polygon stream. Face and corner labels
/// always refer to the unpartitioned source, including interleaved owners.
pub struct AssemblyOrder;

impl AssemblyOrder {
    /// Write cumulative face/corner ends for each dense owner. Each face
    /// entry pairs its source index with the corner end local to its owner.
    pub fn write(
        sizes: &[u32],
        owners: &[u32],
        ends: &mut [[u32; 2]],
        faces: &mut [[u32; 2]],
        corners: &mut [u32],
    ) -> Result<(), String> {
        if ends.is_empty() || ends.len() > sizes.len() || sizes.len() != owners.len()
            || faces.len() != sizes.len() || corners.len() > u32::MAX as usize
        {
            return Err("Invalid assembly dimensions".into());
        }
        let mut counts = vec![[0u32; 2]; ends.len()];
        let mut total = 0usize;
        for (&size, &owner) in sizes.iter().zip(owners) {
            if size < 3 || size as usize > corners.len() - total {
                return Err("Invalid assembly corner count".into());
            }
            total += size as usize;
            let count = counts.get_mut(owner as usize).ok_or("Unknown face owner")?;
            count[0] += 1;
            count[1] += size;
        }
        if total != corners.len() {
            return Err("Unclaimed assembly corners".into());
        }
        let mut offset = [0, 0];
        for (start, count) in ends.iter_mut().zip(&mut counts) {
            if count[0] == 0 {
                return Err("Missing assembly owner".into());
            }
            *start = offset;
            offset[0] += count[0];
            offset[1] += count[1];
            count[1] = start[1];
        }
        let mut first = 0u32;
        for (face, (&size, &owner)) in sizes.iter().zip(owners).enumerate() {
            let [f, c] = &mut ends[owner as usize];
            let end = first + size;
            for (dst, src) in corners[*c as usize..(*c + size) as usize].iter_mut().zip(first..end) {
                *dst = src;
            }
            *c += size;
            faces[*f as usize] = [face as u32, *c - counts[owner as usize][1]];
            *f += 1;
            first = end;
        }
        Ok(())
    }
}

impl WitnessSampling {
    /// Nearest fully owned 2x2 pixel, in top-left strip coordinates. When
    /// checking exposure, prefer occluded samples only once sixteen survive.
    pub fn pick_anchor(
        ids: &[i32], width: usize, height: usize, at: [usize; 2], hidden: Option<&[u8]>,
    ) -> Result<Option<([usize; 2], bool)>, String> {
        if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0
            || width.checked_mul(height) != Some(ids.len())
            || hidden.is_some_and(|mask| mask.len() != ids.len())
            || (hidden.is_none() && (at[0] >= width / 2 || at[1] >= height / 2))
        {
            return Err("Invalid anchor samples".into());
        }
        let [cx, cy] = if hidden.is_some() {
            [width as f64 / 4., height as f64 / 4.]
        } else {
            at.map(|v| v as f64)
        };
        let mut nearest = [None; 2];
        let mut distances = [f64::INFINITY; 2];
        let mut count = 0;
        for y in 0..height / 2 {
            for x in 0..width / 2 {
                let i = 2 * (y * width + x);
                let block = [ids[i], ids[i + 1], ids[i + width], ids[i + width + 1]];
                if FaceSamples::unanimous_block(block).is_none() {
                    continue;
                }
                let dx = x as f64 - cx;
                let dy = y as f64 - cy;
                let distance = dx * dx + dy * dy;
                let covered = hidden.is_some_and(|mask| mask[i] != 0);
                count += usize::from(covered);
                // Strict improvement preserves row-major order on ties.
                for k in 0..=usize::from(covered) {
                    if distance < distances[k] {
                        distances[k] = distance;
                        nearest[k] = Some([x, y]);
                    }
                }
            }
        }
        let occluded = count >= 16;
        Ok(nearest[usize::from(occluded)].map(|point| (point, occluded)))
    }
}

impl WitnessSampling {
    /// Gather faces incident to any vertex sharing a grid cell with the edit.
    /// Subsample witnesses only after identifying the full incident patch.
    pub fn review_patch(
        labels: &[u32], point_count: usize, sizes: &[u32], corners: &[u32],
        adjacent: &mut [u8], witnesses: &mut [u32; 128],
    ) -> Result<usize, String> {
        if labels.len() > 1_000_000 || point_count > labels.len()
            || sizes.len() != adjacent.len()
            || labels.iter().any(|&v| v as usize >= labels.len())
            || corners.iter().any(|&v| v as usize >= point_count)
        {
            return Err("Invalid review patch".into());
        }
        let (vertices, edits) = labels.split_at(point_count);
        let mut selected = vec![false; labels.len()];
        for &label in edits {
            selected[label as usize] = true;
        }
        let mut start = 0usize;
        for (&size, flag) in sizes.iter().zip(adjacent) {
            if size < 3 || size as usize > corners.len() - start {
                return Err("Invalid review polygon".into());
            }
            let end = start + size as usize;
            *flag = u8::from(corners[start..end].iter()
                .any(|&v| selected[vertices[v as usize] as usize]));
            start = end;
        }
        if start != corners.len() {
            return Err("Trailing review corners".into());
        }
        let hits: Vec<_> = vertices.iter().enumerate()
            .filter_map(|(i, &v)| selected[v as usize].then_some(i as u32))
            .collect();
        let count = hits.len().min(witnesses.len());
        if count == hits.len() {
            witnesses[..count].copy_from_slice(&hits);
        } else {
            for (i, dst) in witnesses.iter_mut().enumerate() {
                let index = i * (hits.len() - 1) / (count - 1);
                *dst = hits[index];
            }
        }
        Ok(count)
    }
}

impl FaceSamples<'_> {
    /// Count raw winners per requested face. When requested, mark either each
    /// winning sample or any selected sample in a resolved 2x2 photo pixel.
    pub fn review_coverage(
        &self, faces: &[i32], counts: &mut [u32], mask: &mut [u8],
    ) -> Result<usize, String> {
        let step = self.samples_per_pixel;
        if !matches!(step, 1 | 2) || self.width == 0 || self.height == 0
            || self.width % step != 0 || self.height % step != 0
            || self.width.checked_mul(self.height) != Some(self.labels.len())
            || self.labels.len() > u32::MAX as usize
            || counts.len() != faces.len() || faces.iter().any(|&id| id < 0)
            || (!mask.is_empty() && mask.len() != self.labels.len() / (step * step))
        {
            return Err("Invalid review coverage".into());
        }
        let mut selected: std::collections::HashMap<_, _> =
            faces.iter().map(|&id| (id, 0u32)).collect();
        mask.fill(0);
        let mut hits = 0;
        for (i, &id) in self.labels.iter().enumerate() {
            if id < 0 {
                continue;
            }
            if let Some(count) = selected.get_mut(&id) {
                *count += 1;
                hits += 1;
                if !mask.is_empty() {
                    let pixel = if step == 1 { i } else {
                        (i / self.width / 2) * (self.width / 2) + (i % self.width / 2)
                    };
                    mask[pixel] = 1;
                }
            }
        }
        for (&id, count) in faces.iter().zip(counts) {
            *count = selected[&id];
        }
        Ok(hits)
    }
}

/// Visibility semantics for a projected selection on a two-sample grid.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ReviewProbe {
    Locator,
    Edit,
    Photo,
}

impl WitnessSampling {
    /// Resolve projected witnesses against their own incident faces.
    /// Edit cameras share one support set and count five-sample cells.
    /// Locator probes rank distinct rounded rays relative to the frame centre.
    /// Photo callouts require an in-frame centre and a two-sample radius.
    pub fn review_hits(
        width: usize,
        ids: &[i32],
        xy: &[[f64; 2]],
        counts: &[u32],
        support: &[i32],
        probe: ReviewProbe,
        output: &mut [[i32; 3]],
    ) -> Result<usize, String> {
        let edit = probe == ReviewProbe::Edit;
        let radius = if probe == ReviewProbe::Photo { 2 } else { 3 };
        if width == 0 || width % 2 != 0 || width.checked_mul(width) != Some(ids.len())
            || output.len() != xy.len() || counts.len() != if edit { 1 } else { xy.len() }
            || counts.iter().try_fold(0usize, |n, &v| n.checked_add(v as usize)) != Some(support.len())
            || support.iter().any(|&v| v < 0)
        {
            return Err("Invalid review support".into());
        }
        let mut bins = std::collections::HashSet::new();
        let mut start = 0;
        let half = width as f64 / 2.;
        let shared_sorted = edit && support.is_sorted();
        for (k, (&[u, v], hit)) in xy.iter().zip(output).enumerate() {
            if !u.is_finite() || !v.is_finite() {
                return Err("Invalid review projection".into());
            }
            let faces = if edit {
                support
            } else {
                let end = start + counts[k] as usize;
                let faces = &support[start..end];
                start = end;
                faces
            };
            *hit = [0; 3];
            let [x, y] = [u as isize, v as isize];
            if probe != ReviewProbe::Locator && (x < 0 || y < 0 || x >= width as isize || y >= width as isize) {
                continue;
            }
            let range = |c: isize| {
                c.saturating_sub(radius).max(0) as usize..(c.saturating_add(radius + 1).max(0) as usize).min(width)
            };
            let visible = range(y).any(|row| range(x).any(|col| {
                let id = ids[row * width + col];
                id >= 0 && if shared_sorted { faces.binary_search(&id).is_ok() } else { faces.contains(&id) }
            }));
            if !visible {
                continue;
            }
            *hit = [1, (u / 2.).floor() as i32, (v / 2.).floor() as i32];
            if probe == ReviewProbe::Photo {
                bins.insert((x, y));
            } else if edit {
                bins.insert((x / 5, y / 5));
            } else {
                let cell = |p: f64| ((p - half) / 6.).round_ties_even() as isize;
                bins.insert((cell(u), cell(v)));
            }
        }
        Ok(bins.len())
    }
}

impl WitnessMap {
    /// Distinct source pixels must span at least 13% of each image axis.
    pub fn landmark_spread(pixels: &[[f64; 2]], size: [f64; 2]) -> Result<bool, String> {
        if !size.iter().all(|v| v.is_finite() && *v > 0.)
            || pixels.iter().any(|p| (0..2).any(|k| !(0.0..size[k]).contains(&p[k])))
        {
            return Err("Invalid landmark image coordinates".into());
        }
        if pixels.iter().enumerate().any(|(i, p)| pixels[..i].contains(p)) {
            return Ok(false);
        }
        Ok((0..2).all(|k| {
            let lo = pixels.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min);
            let hi = pixels.iter().map(|p| p[k]).fold(f64::NEG_INFINITY, f64::max);
            (hi - lo) / size[k] >= 0.13
        }))
    }
}

impl WitnessMap {
    /// Four inverse-depth proposals per direction, in traversal order.
    pub fn camera_seeds(anchors: bool, radius: f64) -> Result<Vec<[f64; 7]>, String> {
        if !radius.is_finite() || radius <= 0. || (!anchors && radius < 1e-6) {
            return Err("Degenerate object".into());
        }
        let (stride, pitches, depths): (_, &[i32], _) = if anchors {
            (15, &[-75, -60, -45, -30, -15, 0, 15, 30, 45, 60, 75], [0., 0.18, 0.36, 0.54])
        } else {
            (10, &[-40, -20, -10, 5, 30], [0., 0.18, 0.32, 0.48])
        };
        let inverse = depths.map(|d| d / radius);
        if !inverse.iter().all(|v| v.is_finite()) {
            return Err("Invalid inverse depth".into());
        }
        let mut rows = Vec::with_capacity(360 / stride * pitches.len() * 4);
        for yaw in (-180..180).step_by(stride) {
            for &pitch in pitches {
                for k in inverse {
                    rows.push([yaw as f64, pitch as f64, 0., k, 0., 0., 0.]);
                }
            }
        }
        Ok(rows)
    }

    /// Landmark neighbors share one pose. A silhouette step updates one axis
    /// at a time and the next axis starts at the winning pose.
    pub fn camera_neighbors(
        pose: [f64; 7], radius: f64, span: f64, step: f64, axis: Option<usize>,
    ) -> Result<Vec<[f64; 7]>, String> {
        if !pose.iter().all(|v| v.is_finite()) || !radius.is_finite() || radius <= 0.
            || !step.is_finite() || step <= 0.
        {
            return Err("Invalid camera step".into());
        }
        let mut rows = Vec::with_capacity(if axis.is_some() { 2 } else { 6 });
        if let Some(i) = axis {
            if i >= 7 || !span.is_finite() || span <= 0. || radius < 1e-6 {
                return Err("Invalid silhouette step".into());
            }
            let delta = [8., 8., 3., 0.105 / radius, 0.035 * pose[4], span * 0.012, span * 0.012];
            for sign in [-1., 1.] {
                let mut p = pose;
                p[i] += delta[i] * step * sign;
                if (0.0..0.67).contains(&(p[3] * radius)) && p[2].abs() < 14. {
                    rows.push(p);
                }
            }
        } else {
            for i in [3, 1, 0] {
                for sign in [-1., 1.] {
                    let mut p = pose;
                    p[i] += if i == 3 { sign * step * 0.012 / radius } else { sign * step };
                    if (0.0..0.68).contains(&(p[3] * radius)) {
                        rows.push(p);
                    }
                }
            }
        }
        if !rows.iter().flatten().all(|v| v.is_finite()) {
            return Err("Invalid camera proposal".into());
        }
        Ok(rows)
    }
}

impl SilhouetteProfile {
    /// Recover original image coordinates from occupied thumbnail pixel centers.
    pub fn source_samples(
        mask: &[u8], [width, height]: [usize; 2], source: [usize; 2],
    ) -> Result<Vec<[f64; 2]>, String> {
        if width == 0 || height == 0 || width.checked_mul(height) != Some(mask.len())
            || source[0] < width || source[1] < height
        {
            return Err("Invalid silhouette dimensions".into());
        }
        let mut points = Vec::new();
        for (y, row) in mask.chunks_exact(width).enumerate() {
            for (x, &value) in row.iter().enumerate() {
                if value == 0 {
                    continue;
                }
                if x == 0 || y == 0 || x + 1 == width || y + 1 == height {
                    return Err("Unreliable silhouette".into());
                }
                points.push([
                    (x as f64 + 0.5) * source[0] as f64 / width as f64,
                    (y as f64 + 0.5) * source[1] as f64 / height as f64,
                ]);
            }
        }
        let coverage = points.len() as f64 / mask.len() as f64;
        if coverage <= 0.05 || coverage >= 0.88 {
            return Err("Unreliable silhouette".into());
        }
        Ok(points)
    }
}

impl WitnessMap {
    fn unsigned_bin(dx: f64, dy: f64) -> usize {
        (dy.atan2(dx) * (8. / std::f64::consts::PI)).round_ties_even().rem_euclid(8.) as usize
    }

    /// One-sided border differences and symmetric interior differences.
    fn gradients(grey: &[u8], width: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let diff = move |a: usize, b: usize, step: usize| {
            (grey[b] as f64 - grey[a] as f64) / ((b - a) / step) as f64
        };
        (0..grey.len()).map(move |i| {
            let x = i % width;
            let dx = diff(if x > 0 { i - 1 } else { i }, if x + 1 < width { i + 1 } else { i }, 1);
            let dy = diff(if i >= width { i - width } else { i },
                          if i + width < grey.len() { i + width } else { i }, width);
            (Self::unsigned_bin(dx, dy), dx.hypot(dy))
        })
    }

    /// Eight plane-major weights before the image library's spatial filters.
    pub fn directional_planes(grey: &[u8], width: usize, out: &mut [u8]) -> Result<(), String> {
        if width < 2 || grey.len() / width < 2 || grey.len() % width != 0
            || grey.len().checked_mul(8) != Some(out.len())
        {
            return Err("Invalid directional planes".into());
        }
        for (i, (bin, amplitude)) in Self::gradients(grey, width).enumerate() {
            for plane in 0..8usize {
                let d = bin.abs_diff(plane);
                let support = (1. - 0.48 * d.min(8 - d) as f64).max(0.);
                out[plane * grey.len() + i] = ((amplitude / 24.).min(1.) * support * 255.) as u8;
            }
        }
        Ok(())
    }

    /// Keep shaded samples in raster order for the existing report reduction.
    pub fn directional_samples(
        grey: &[u8], width: usize, mask: &[u8], field: &[f64],
    ) -> Result<Vec<f64>, String> {
        if width < 2 || grey.len() / width < 2 || grey.len() % width != 0
            || mask.len() != grey.len() || grey.len().checked_mul(8) != Some(field.len())
        {
            return Err("Invalid directional samples".into());
        }
        let mut hits = Vec::new();
        for (i, (bin, amplitude)) in Self::gradients(grey, width).enumerate() {
            if mask[i] != 0 && amplitude > 8. {
                let value = field[bin * grey.len() + i];
                if !value.is_finite() {
                    return Err("Invalid directional support".into());
                }
                hits.push(value);
            }
        }
        Ok(hits)
    }
}

impl FaceSamples<'_> {
    /// Count right and down winner transitions at 2x resolution. The upper
    /// or left sample owns the comparison, including across a mask boundary.
    pub fn fold_lengths(
        &self, mask: &[u8], owners: &[u32], hinges: &[[i32; 3]],
    ) -> Result<[f64; 4], String> {
        if self.samples_per_pixel != 2 || self.width == 0 || self.height == 0
            || self.width % 2 != 0 || self.height % 2 != 0
            || self.width.checked_mul(self.height) != Some(self.labels.len())
            || mask.len() != self.labels.len() / 4
            || self.labels.iter().any(|&i| i >= 0 && i as usize >= owners.len())
        {
            return Err("Invalid fold grid".into());
        }
        let mut turns = std::collections::HashMap::new();
        for &[a, b, inward] in hinges {
            if a < 0 || a >= b || b as usize >= owners.len() || !matches!(inward, 0 | 1) {
                return Err("Invalid fold labels".into());
            }
            turns.insert((a, b), if inward == 1 { 0 } else { 1 });
        }
        let mut lengths = [0.; 4];
        let mut count = |a: i32, b: i32| {
            if a == b {
                return;
            }
            let pair = (a.min(b), a.max(b));
            let kind = if pair.0 < 0 {
                2
            } else if owners[a as usize] != owners[b as usize] {
                3
            } else if let Some(&kind) = turns.get(&pair) {
                kind
            } else {
                return;
            };
            lengths[kind] += 0.5;
        };
        for (i, &a) in self.labels.iter().enumerate() {
            let (x, y) = (i % self.width, i / self.width);
            if mask[(y / 2) * (self.width / 2) + x / 2] == 0 {
                continue;
            }
            if x + 1 < self.width {
                count(a, self.labels[i + 1]);
            }
            if y + 1 < self.height {
                count(a, self.labels[i + self.width]);
            }
        }
        Ok(lengths)
    }
}

fn review_pixel_changed(a: &[u8], b: &[u8]) -> bool {
    a.iter().zip(b).any(|(&x, &y)| x.abs_diff(y) > 8)
}

/// Count changed samples and the subset sharing a side with another change.
/// The raster is a single view. Horizontal runs stop at row boundaries.
pub fn review_coherence(
    left: &[u8],
    right: &[u8],
    width: usize,
    channels: usize,
) -> Result<[u32; 2], String> {
    if !matches!(channels, 3 | 4) || left.len() != right.len() || left.len() % channels != 0 {
        return Err("Invalid review raster".into());
    }
    let count = left.len() / channels;
    if width == 0 || count == 0 || count > u32::MAX as usize || count % width != 0 {
        return Err("Invalid review grid".into());
    }
    let mask: Vec<_> = left.chunks_exact(channels)
        .zip(right.chunks_exact(channels))
        .map(|(a, b)| review_pixel_changed(a, b))
        .collect();
    let mut changed = 0;
    let mut coherent = 0;
    for (i, &hit) in mask.iter().enumerate() {
        if hit {
            changed += 1;
            let col = i % width;
            let adjacent = (col > 0 && mask[i - 1])
                || (col + 1 < width && mask[i + 1])
                || (i >= width && mask[i - width])
                || (i < count - width && mask[i + width]);
            coherent += u32::from(adjacent);
        }
    }
    Ok([changed, coherent])
}

/// Compare corresponding raster pixels. A localized comparison measures
/// changes within either footprint. A full comparison includes changes in
/// shading outside the silhouette and reports silhouette motion separately.
pub fn review_delta(
    left: &[u8], right: &[u8], channels: usize, masks: Option<(&[u8], &[u8])>, scoped: bool,
) -> Result<[u32; 3], String> {
    if !matches!(channels, 3 | 4) || left.len() != right.len() || left.len() % channels != 0 {
        return Err("Invalid review raster".into());
    }
    let n = left.len() / channels;
    if n == 0 || n > u32::MAX as usize || (scoped && masks.is_none())
        || masks.is_some_and(|(a, b)| a.len() != n || b.len() != n)
    {
        return Err("Invalid review masks".into());
    }
    let mut changed = 0;
    let mut footprint = 0;
    let mut silhouette = 0;
    for (i, (a, b)) in left.chunks_exact(channels).zip(right.chunks_exact(channels)).enumerate() {
        if let Some((ma, mb)) = masks {
            let (before, after) = (ma[i] != 0, mb[i] != 0);
            silhouette += u32::from(before != after);
            if scoped && !(before || after) {
                continue;
            }
        }
        footprint += 1;
        changed += u32::from(review_pixel_changed(a, b));
    }
    Ok([changed, footprint, silhouette])
}

impl WitnessMap {
    /// One shared transfer for all columns of an assembled metric depth row.
    /// Clipped samples and projection poles have no finite metric position.
    pub fn review_depth(input: &[f64], output: &mut [u8]) -> Result<Option<[f64; 2]>, String> {
        if input.len() != output.len() {
            return Err("Invalid review depth buffers".into());
        }
        let mut near = f64::INFINITY;
        let mut far = f64::NEG_INFINITY;
        for &depth in input {
            if depth.is_finite() {
                near = near.min(depth);
                far = far.max(depth);
            }
        }
        if !near.is_finite() {
            return Ok(None);
        }
        let mut mm = [0.; 2];
        MetricConversion::MetresToMillimetres.convert(&[near, far], &mut mm)?;
        let span = (far - near).max(1e-10);
        for (&depth, value) in input.iter().zip(output) {
            *value = if depth.is_finite() {
                (255. - 220. * (depth - near) / span) as u8
            } else {
                0
            };
        }
        Ok(Some(mm))
    }
}

impl FaceSamples<'_> {
    /// Count and inclusive crop-relative XYXY for each owner. Input labels are
    /// already sampled at the displayed pixel, with only -1 denoting background.
    pub fn owner_boxes(&self, rows: &mut [[u32; 5]]) -> Result<(), String> {
        if self.width == 0 || self.height == 0 || self.samples_per_pixel != 1
            || self.width.checked_mul(self.height) != Some(self.labels.len())
            || self.labels.len() > u32::MAX as usize
        {
            return Err("invalid owner grid".into());
        }
        rows.fill([0; 5]);
        for (i, &id) in self.labels.iter().enumerate() {
            if id == -1 {
                continue;
            }
            let row = rows.get_mut(id as usize).ok_or("invalid part owner")?;
            let x = (i % self.width) as u32;
            let y = (i / self.width) as u32;
            if row[0] == 0 {
                *row = [1, x, y, x, y];
            } else {
                row[0] += 1;
                row[1] = row[1].min(x);
                row[3] = row[3].max(x);
                row[4] = y;
            }
        }
        Ok(())
    }

    /// Dense, unreduced face coverage. Keep the total even for a frame with
    /// missing owner labels, but never attribute unknown labels to a face.
    pub fn review_counts(&self, counts: &mut [u32]) -> Result<usize, String> {
        if self.width == 0 || self.height == 0 || self.samples_per_pixel != 1
            || self.width.checked_mul(self.height) != Some(self.labels.len())
            || self.labels.len() > u32::MAX as usize
        {
            return Err("Invalid face count grid".into());
        }
        counts.fill(0);
        let mut hits = 0;
        for &face in self.labels {
            if face >= 0 {
                hits += 1;
                if let Some(count) = counts.get_mut(face as usize) {
                    *count += 1;
                }
            }
        }
        Ok(hits)
    }
}

impl FaceSamples<'_> {
    /// Resolve a displayed probe using the most frequent of its four signed
    /// winners. Equal counts prefer the smaller ID, including background.
    /// The local evidence window extends nine pixels past the picked cell.
    pub fn probe_face(&self, x: usize, y: usize) -> Result<[i32; 5], String> {
        if self.samples_per_pixel != 2 || self.width % 2 != 0 || self.height % 2 != 0
            || self.width > i32::MAX as usize || self.height > i32::MAX as usize
            || self.width.checked_mul(self.height) != Some(self.labels.len())
            || x >= self.width / 2 || y >= self.height / 2
        {
            return Err("Invalid face probe".into());
        }
        let (u, v) = (2 * x, 2 * y);
        let i = v * self.width + u;
        let j = i + self.width;
        let ids = [self.labels[i], self.labels[i + 1], self.labels[j], self.labels[j + 1]];
        let mut winner = ids[0];
        let mut best = 0;
        for id in ids {
            let count = ids.iter().filter(|&&other| other == id).count();
            if count > best || (count == best && id < winner) {
                winner = id;
                best = count;
            }
        }
        Ok([winner, u.saturating_sub(18) as i32, v.saturating_sub(18) as i32,
            (u + 20).min(self.width) as i32, (v + 20).min(self.height) as i32])
    }
}

/// Mark occupied survey pixels touching an empty axial neighbor. Both axes
/// wrap at the frame boundary. Internal changes of face or owner are ignored.
pub fn occupied_rim(
    width: usize,
    height: usize,
    occupied: &[u8],
    out: &mut [u8],
) -> Result<(), String> {
    if width == 0
        || height == 0
        || width.checked_mul(height) != Some(occupied.len())
        || out.len() != occupied.len()
        || occupied.iter().any(|&v| v > 1)
    {
        return Err("Invalid survey occupancy grid".into());
    }
    let row = |y: usize| &occupied[y * width..(y + 1) * width];
    for (y, result) in out.chunks_exact_mut(width).enumerate() {
        let above = row(if y == 0 { height - 1 } else { y - 1 });
        let here = row(y);
        let below = row(if y + 1 == height { 0 } else { y + 1 });
        for (x, pixel) in result.iter_mut().enumerate() {
            let left = if x == 0 { width - 1 } else { x - 1 };
            let right = if x + 1 == width { 0 } else { x + 1 };
            *pixel = u8::from(
                here[x] != 0
                    && (above[x] == 0 || below[x] == 0 || here[left] == 0 || here[right] == 0),
            );
        }
    }
    Ok(())
}

impl FaceSamples<'_> {
    /// Compare each sample to its upper and left neighbors. Wire marks only
    /// the later endpoint. Contours mark both and prioritize part boundaries.
    pub fn review_contours(
        &self, surfaces: Option<(&[[f64; 3]], &[i32], f64)>, out: &mut [u8],
    ) -> Result<(), String> {
        if self.width == 0 || self.height == 0 || self.labels.len() != out.len()
            || self.width.checked_mul(self.height) != Some(out.len())
        {
            return Err("Invalid contour grid".into());
        }
        if let Some((normals, owners, cosine)) = surfaces {
            if normals.len() != owners.len() || !(-1.0..=1.0).contains(&cosine)
                || self.labels.iter().any(|&v| v < -1 || (v >= 0 && v as usize >= owners.len()))
            {
                return Err("Invalid contour labels".into());
            }
        }
        out.fill(0);
        let mut mark = |i: usize, j: usize| {
            let (a, b) = (self.labels[i], self.labels[j]);
            if a == b {
                return;
            }
            if let Some((normals, owners, cosine)) = surfaces {
                let code = if a < 0 || b < 0 || owners[a as usize] != owners[b as usize] {
                    2
                } else {
                    let p = Vec3::from_array(normals[a as usize]);
                    let q = Vec3::from_array(normals[b as usize]);
                    u8::from(p.dot(q) <= cosine)
                };
                out[i] = out[i].max(code);
                out[j] = out[j].max(code);
            } else {
                out[i] = 255;
            }
        };
        for i in 0..self.labels.len() {
            if i >= self.width {
                mark(i, i - self.width);
            }
            if i % self.width != 0 {
                mark(i, i - 1);
            }
        }
        Ok(())
    }
}

impl FaceSamples<'_> {
    /// Use the signed bend of the source edge, independent of screen order.
    /// For equal quantized strengths retain the first incident transition.
    pub fn review_curvature(
        &self, owners: &[i32], keys: &[i64], angles: &[f64], out: &mut [[u8; 2]],
    ) -> Result<(), String> {
        if self.width == 0 || self.height == 0 || self.labels.len() != out.len()
            || self.width.checked_mul(self.height) != Some(out.len())
            || self.labels.iter().any(|&v| v < -1 || (v >= 0 && v as usize >= owners.len()))
            || owners.len() > i32::MAX as usize || keys.len() != angles.len()
            || !keys.is_sorted() || !angles.iter().all(|v| v.is_finite())
        {
            return Err("Invalid curvature grid".into());
        }
        out.fill([0, 0]);
        if keys.is_empty() {
            return Ok(());
        }
        for (i, dst) in out.iter_mut().enumerate() {
            let a = self.labels[i];
            if a < 0 {
                continue;
            }
            let mut visit = |j: usize| {
                let b = self.labels[j];
                if b < 0 || b == a || owners[a as usize] != owners[b as usize] {
                    return;
                }
                let pair = i64::from(a.min(b)) * owners.len() as i64 + i64::from(a.max(b));
                let k = keys.partition_point(|&key| key < pair);
                if keys.get(k) != Some(&pair) {
                    return;
                }
                let angle = angles[k];
                if angle.abs() >= 1. {
                    let strength = (90. + 5. * angle.abs()).min(255.) as u8;
                    if strength > dst[1] {
                        *dst = [if angle > 0. { 1 } else { 2 }, strength];
                    }
                }
            };
            // Row transitions before column transitions, first endpoint first.
            if i + self.width < self.labels.len() {
                visit(i + self.width);
            }
            if i >= self.width {
                visit(i - self.width);
            }
            if i % self.width + 1 < self.width {
                visit(i + 1);
            }
            if i % self.width != 0 {
                visit(i - 1);
            }
        }
        Ok(())
    }
}

/// Compare square 2x visibility masks before downsampling. An empty union has
/// no crop. Optional classes are background, shared, first only, second only.
pub fn review_overlap(
    side: usize, first: &[u8], second: &[u8], mut classes: Option<&mut [u8]>,
) -> Result<Option<(f64, [usize; 4])>, String> {
    if side == 0 || side > 8192 || side % 2 != 0 || first.len() != side * side
        || second.len() != first.len()
        || classes.as_ref().is_some_and(|codes| codes.len() != first.len())
    {
        return Err("Invalid review silhouettes".into());
    }
    let mut shared = 0usize;
    let mut union = 0usize;
    let (mut x0, mut y0, mut x1, mut y1) = (side, side, 0usize, 0usize);
    for (y, (left, right)) in first.chunks_exact(side).zip(second.chunks_exact(side)).enumerate() {
        for (x, (&a, &b)) in left.iter().zip(right).enumerate() {
            let code = match (a != 0, b != 0) {
                (false, false) => 0,
                (true, true) => { shared += 1; 1 }
                (true, false) => 2,
                (false, true) => 3,
            };
            if let Some(out) = classes.as_deref_mut() {
                out[y * side + x] = code;
            }
            if code != 0 {
                union += 1;
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
    }
    if union == 0 {
        return Ok(None);
    }
    let size = side / 2;
    let crop = [
        (x0 / 2).saturating_sub(20), (y0 / 2).saturating_sub(20),
        size.min(x1 / 2 + 21), size.min(y1 / 2 + 21),
    ];
    Ok(Some((shared as f64 / union as f64, crop)))
}

/// Camera-space intersections retain incoming polygon-edge membership. A
/// clipping-plane segment and an internal draw diagonal are never wire edges.
pub struct ClippedDraw {
    pub points: [[f64; 3]; 4],
    pub corners: usize,
    /// Three indices and a bit mask in (0,2), (0,1), (1,2) order.
    pub triangles: [[u8; 4]; 2],
}

impl ClippedDraw {
    /// Keep expanded draw order. Bounds use pixel half-open intervals and inclusive 16px tiles.
    pub fn tile_rows(
        triangles: &[[[f64; 3]; 3]],
        side: u32,
        sign: i32,
        edges: &mut [[f64; 7]],
        tiles: &mut [[i32; 4]],
    ) -> Result<(), String> {
        Self::projected_rows::<true>(triangles, side, sign, edges, tiles)
    }

    /// One half-open pixel box per fragment, or [-1; 4] when culled.
    pub fn pixel_rows(
        triangles: &[[[f64; 3]; 3]],
        side: u32,
        sign: i32,
        edges: &mut [[f64; 7]],
        boxes: &mut [[i32; 4]],
    ) -> Result<(), String> {
        Self::projected_rows::<false>(triangles, side, sign, edges, boxes)
    }

    fn projected_rows<const TILED: bool>(
        triangles: &[[[f64; 3]; 3]],
        side: u32,
        sign: i32,
        edges: &mut [[f64; 7]],
        boxes: &mut [[i32; 4]],
    ) -> Result<(), String> {
        if side == 0 || (!TILED && side > i32::MAX as u32) || !matches!(sign, -1 | 1)
            || edges.len() != triangles.len() || boxes.len() != triangles.len()
        {
            return Err("Invalid projected triangle buffers".into());
        }
        for (&[p, q, r], (edge, row)) in triangles.iter().zip(edges.iter_mut().zip(boxes)) {
            let a = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
            let b = [r[0] - p[0], r[1] - p[1], r[2] - p[2]];
            let det = a[0] * b[1] - b[0] * a[1];
            *edge = [a[0], a[1], a[2], b[0], b[1], b[2], det];
            if edge.iter().any(|v| !v.is_finite()) {
                return Err("Invalid projected triangle".into());
            }
            *row = [-1; 4];
            if f64::from(sign) * det < 1e-6 {
                continue;
            }
            let mut bounds = [0; 4];
            for i in 0..2 {
                let lo = p[i].min(q[i]).min(r[i]).floor().clamp(0., f64::from(side)) as u32;
                let hi = p[i].max(q[i]).max(r[i]).ceil().clamp(0., f64::from(side)) as u32;
                if hi <= lo {
                    bounds = [-1; 4];
                    break;
                }
                bounds[i] = if TILED { lo / 16 } else { lo } as i32;
                bounds[i + 2] = if TILED { (hi - 1) / 16 } else { hi } as i32;
            }
            *row = bounds;
        }
        Ok(())
    }

    /// Screen-space coverage for a contiguous batch of already visible samples.
    /// Each row stores three source corner IDs, polygon size, clip mask (255
    /// for ordinary adjacency) and sample count. Keep the CPU arithmetic order.
    pub fn wire_coverage(
        rows: &[[usize; 6]],
        edges: &[[f64; 7]],
        samples: &[[f64; 2]],
        output: &mut [f64],
    ) -> Result<(), String> {
        if rows.len() != edges.len() || samples.len() != output.len() {
            return Err("Invalid wire batch".into());
        }
        let mut start = 0usize;
        for (&[i, j, k, size, mask, count], &[ax, ay, az, bx, by, bz, det]) in rows.iter().zip(edges) {
            if count == 0 || count > samples.len() - start || !det.is_finite() || det.abs() < 1e-6 {
                return Err("Invalid projected wire row".into());
            }
            let mask = u8::try_from(mask).map_err(|_| "Invalid wire mask")?;
            let lengths = Self::wire_lengths(
                [i, j, k], size, [ax, ay, az], [bx, by, bz], (mask != 255).then_some(mask),
            )?;
            let end = start + count;
            for (&[u, v], dst) in samples[start..end].iter().zip(&mut output[start..end]) {
                if !u.is_finite() || !v.is_finite() {
                    return Err("Invalid wire sample".into());
                }
                let mut distance = f64::INFINITY;
                for (weight, length) in [u, v, 1. - u - v].into_iter().zip(lengths) {
                    if length > 0. {
                        distance = distance.min(weight * det.abs() / length);
                    }
                }
                *dst = (1.7 - distance).clamp(0., 1.);
            }
            start = end;
        }
        if start != samples.len() {
            return Err("Unassigned wire samples".into());
        }
        Ok(())
    }

    /// Projected boundary lengths in supersampled pixels, in 02, 01, 12 order.
    /// Clipped fans carry their own boundary bits, including the empty mask.
    pub fn wire_lengths(
        ids: [usize; 3],
        size: usize,
        a: [f64; 3],
        b: [f64; 3],
        mask: Option<u8>,
    ) -> Result<[f64; 3], String> {
        if size < 3 || mask.is_some_and(|bits| bits > 7) {
            return Err("Invalid panel wire description".into());
        }
        let edges = [b, a, [a[0] - b[0], a[1] - b[1], 0.]];
        let mut lengths = [0.; 3];
        for (bit, (i, j)) in [(0, 2), (0, 1), (1, 2)].into_iter().enumerate() {
            let gap = ids[i].abs_diff(ids[j]);
            if gap == 0 || gap >= size {
                return Err("Invalid expanded corner range".into());
            }
            if mask.map_or(gap == 1 || gap == size - 1, |bits| bits & (1 << bit) != 0) {
                let [x, y, _] = edges[bit];
                lengths[bit] = (x * x + y * y).sqrt();
                if !lengths[bit].is_finite() {
                    return Err("Invalid projected edge length".into());
                }
            }
        }
        Ok(lengths)
    }


    /// Called only on a mixed triangle. Equality belongs to the visible side.
    pub fn crossing(
        xyz: [[f64; 3]; 3], ids: [usize; 3], size: usize, plane: f64,
    ) -> Result<Self, String> {
        if size < 3 || !plane.is_finite() || xyz.iter().flatten().any(|v| !v.is_finite()) {
            return Err("Invalid near-plane triangle".into());
        }
        let visible = xyz.map(|p| p[2] >= plane);
        if visible == [true; 3] || visible == [false; 3] {
            return Err("Expected a near-plane crossing".into());
        }
        let mut result = Self { points: [[0.; 3]; 4], corners: 0, triangles: [[0; 4]; 2] };
        let mut edges = [0u8; 4];
        let mut boundary = 0u8;
        for i in 0..3 {
            let prev = (i + 2) % 3;
            let gap = ids[prev].abs_diff(ids[i]);
            if gap == 0 || gap >= size {
                return Err("Invalid expanded corner range".into());
            }
            if gap == 1 || gap == size - 1 {
                boundary |= 1 << i;
            }
            if visible[prev] != visible[i] {
                let (a, b) = (Vec3::from_array(xyz[prev]), Vec3::from_array(xyz[i]));
                let q = a + (b - a) * ((plane - a.z) / (b.z - a.z));
                if !q.is_finite() {
                    return Err("Invalid near-plane intersection".into());
                }
                result.points[result.corners] = [q.x, q.y, plane];
                edges[result.corners] = 1 << i;
                result.corners += 1;
            }
            if visible[i] {
                result.points[result.corners] = xyz[i];
                edges[result.corners] = (1 << i) | (1 << ((i + 1) % 3));
                result.corners += 1;
            }
        }
        for end in 2..result.corners {
            let fan = [0, end - 1, end];
            let mut wire = 0;
            for (bit, (a, b)) in [(0, 2), (0, 1), (1, 2)].into_iter().enumerate() {
                if edges[fan[a]] & edges[fan[b]] & boundary != 0 {
                    wire |= 1 << bit;
                }
            }
            result.triangles[end - 2] = [0, (end - 1) as u8, end as u8, wire];
        }
        Ok(result)
    }
}

/// Mark whole expanded polygons outside a square study raster. A polygon
/// touching only the outer edge cannot cover a sample center. No depth test.
pub fn study_outside(
    points: &[[f64; 3]], sizes: &[u32], side: usize, outside: &mut [u8],
) -> Result<(), String> {
    if side == 0 || sizes.len() != outside.len() {
        return Err("Invalid study raster".into());
    }
    let limit = side as f64;
    let mut remaining = points;
    for (&size, flag) in sizes.iter().zip(outside) {
        let n = size as usize;
        if n < 3 || n > remaining.len() {
            return Err("Invalid study polygon".into());
        }
        let (row, next) = remaining.split_at(n);
        remaining = next;
        let bounds = point_bounds(row.iter().copied().map(Vec3::from_array))?;
        *flag = u8::from(bounds.max.x <= 0. || bounds.max.y <= 0.
            || bounds.min.x >= limit || bounds.min.y >= limit);
    }
    if !remaining.is_empty() {
        return Err("Unclaimed study corners".into());
    }
    Ok(())
}

/// Dominant run axes (0..3) or thinnest closed-ring axes (3..6).
/// Tied spans choose the first coordinate in XYZ order in both cases.
pub fn flow_axes(
    points: &[[f64; 3]], sizes: &[u32], ids: &[u32], codes: &mut [u8],
) -> Result<(), String> {
    if sizes.len() != codes.len() || ids.iter().any(|&id| id as usize >= points.len()) {
        return Err("Invalid flow vertices".into());
    }
    let mut remaining = ids;
    for (&size, code) in sizes.iter().zip(codes) {
        let n = size as usize;
        if n < 3 || n > remaining.len() {
            return Err("Invalid flow path".into());
        }
        let (row, next) = remaining.split_at(n);
        remaining = next;
        let closed = row[0] == row[n - 1];
        let bounds = Envelope::measure(row.iter().map(|&id| Vec3::from_array(points[id as usize])))?;
        let span = if closed { bounds.shortest } else { bounds.longest };
        let axis = if bounds.size.x == span { 0 } else if bounds.size.y == span { 1 } else { 2 };
        *code = if closed { 3 + axis } else { axis };
    }
    if !remaining.is_empty() {
        return Err("Unclaimed flow vertices".into());
    }
    Ok(())
}

/// Trace through valence-four vertices only when exactly one incident edge
/// is neither the incoming edge nor adjacent to it in any polygon corner.
/// Paths follow first-use edge order. Ends encode irregular, closed, boundary,
/// invalid, nonquad, then 5 + valence for poles.
pub fn flow_paths(
    faces: &[&[usize]], owners: Option<&[[u32; 4]]>, ids: &mut [u32], rows: &mut [[u32; 3]],
) -> Result<usize, String> {
    #[derive(Default)]
    struct Junction {
        degree: usize,
        edges: [usize; 4],
        adjacent: [u8; 4],
        stop: u32,
    }

    let (edges, corners) = crate::boundary::directed_edges(faces)?;
    if rows.len() < edges.len() || ids.len() / 2 < edges.len() || corners.len() > 4_000_000 {
        return Err("Invalid flow capacity".into());
    }
    let mut vertices = std::collections::HashMap::<usize, Junction>::new();
    let mut uses = owners.map(|data| data.iter());
    for (id, edge) in edges.iter().enumerate() {
        let [a, b] = edge.ends;
        if b > u32::MAX as usize {
            return Err("Invalid flow vertex".into());
        }
        if let Some(input) = &mut uses {
            for &(face, forward) in &edge.uses {
                if input.next() != Some(&[a as u32, b as u32, face as u32, u32::from(forward)]) {
                    return Err("Changed flow incidence".into());
                }
            }
        }
        for v in edge.ends {
            let at = vertices.entry(v).or_default();
            if at.degree < 4 {
                at.edges[at.degree] = id;
            }
            at.degree += 1;
            if edge.uses.len() != 2 || edge.uses[0].1 == edge.uses[1].1 {
                at.stop = if edge.uses.len() == 1 { 2 } else { 3 };
            }
        }
    }
    if uses.is_some_and(|input| input.len() != 0) {
        return Err("Extra flow incidence".into());
    }
    let ends: Vec<_> = edges.into_iter().map(|edge| edge.ends).collect();
    let mut start = 0;
    for face in faces {
        let row = &corners[start..start + face.len()];
        start += face.len();
        for (i, &v) in face.iter().enumerate() {
            let at = vertices.get_mut(&v).ok_or("Missing flow vertex")?;
            if at.stop != 0 {
                continue;
            }
            if row.len() != 4 {
                at.stop = 4;
            } else if at.degree == 4 {
                let slot = |edge| at.edges.iter().position(|&id| id == edge).ok_or("Missing flow edge");
                let a = slot(row[(i + 3) % 4])?;
                let b = slot(row[i])?;
                at.adjacent[a] |= 1 << b;
                at.adjacent[b] |= 1 << a;
            }
        }
    }
    drop(corners);
    let stop = |v| {
        let at = &vertices[&v];
        if at.stop == 0 && at.degree != 4 { 5 + at.degree as u32 } else { at.stop }
    };
    trace_edges(&ends, ids, rows, stop, |v, incoming| {
        let at = &vertices[&v];
        let i = at.edges.iter().position(|&id| id == incoming).ok_or("Invalid flow step")?;
        let choices = 15 & !(at.adjacent[i] | (1 << i));
        Ok((choices.count_ones() == 1).then(|| at.edges[choices.trailing_zeros() as usize]))
    })
}

/// Trace sorted crease edges through mutually straightest junctions.
/// When two directions tie, keep the first neighbor in the input order.
pub fn feature_chains(
    points: &[[f64; 3]], edges: &[[u32; 2]], ids: &mut [u32], rows: &mut [[u32; 3]],
) -> Result<usize, String> {
    if rows.len() < edges.len() || ids.len() / 2 < edges.len()
        || edges.windows(2).any(|p| p[0] >= p[1])
    {
        return Err("Invalid ordered crease edges".into());
    }
    let mut at = std::collections::HashMap::<usize, Vec<usize>>::new();
    let mut ends = Vec::with_capacity(edges.len());
    for (i, &pair) in edges.iter().enumerate() {
        let [a, b] = pair.map(|v| v as usize);
        if a >= b || b >= points.len() || !Vec3::from_array(points[a]).is_finite()
            || !Vec3::from_array(points[b]).is_finite()
        {
            return Err("Invalid crease endpoint".into());
        }
        at.entry(a).or_default().push(i);
        at.entry(b).or_default().push(i);
        ends.push([a, b]);
    }
    let mut links = vec![[None; 2]; edges.len()];
    for (v, incident) in at {
        let n = incident.len();
        if !(2..=24).contains(&n) {
            continue;
        }
        let mut unit = [Vec3::ZERO; 24];
        let mut best = [0; 24];
        for (i, &edge) in incident.iter().enumerate() {
            let [a, b] = ends[edge];
            let other = if a == v { b } else { a };
            let gap = WitnessGap::measure(Vec3::from_array(points[v]), Vec3::from_array(points[other]), 0.)?;
            unit[i] = gap.delta / gap.distance.max(1e-12);
        }
        for i in 0..n {
            let mut least = f64::INFINITY;
            for j in 0..n {
                let dot = unit[i].dot(unit[j]);
                if dot < least {
                    least = dot;
                    best[i] = j;
                }
            }
        }
        for i in 0..n {
            let j = best[i];
            if best[j] == i && unit[i].dot(unit[j]) < -0.68 {
                let edge = incident[i];
                let side = usize::from(ends[edge][1] == v);
                links[edge][side] = Some(incident[j]);
            }
        }
    }
    trace_edges(&ends, ids, rows, |_| 0, |v, edge| {
        Ok(links[edge][usize::from(ends[edge][1] == v)])
    })
}

fn trace_edges(
    ends: &[[usize; 2]], ids: &mut [u32], rows: &mut [[u32; 3]],
    stop: impl Fn(usize) -> u32,
    next: impl Fn(usize, usize) -> Result<Option<usize>, String>,
) -> Result<usize, String> {
    let mut seen = vec![false; ends.len()];
    let (mut count, mut end) = (0, 0);
    for (seed, edge) in ends.iter().enumerate() {
        if seen[seed] {
            continue;
        }
        seen[seed] = true;
        let begin = end;
        ids[end..end + 2].copy_from_slice(&edge.map(|v| v as u32));
        end += 2;
        for _ in 0..2 {
            let mut incoming = seed;
            loop {
                let v = ids[end - 1] as usize;
                if stop(v) != 0 {
                    break;
                }
                let Some(edge) = next(v, incoming)? else { break };
                incoming = edge;
                if seen[incoming] {
                    break;
                }
                seen[incoming] = true;
                let [a, b] = ends[incoming];
                ids[end] = if a == v { b } else { a } as u32;
                end += 1;
            }
            ids[begin..end].reverse();
        }
        let (a, b) = (ids[begin], ids[end - 1]);
        rows[count] = if a == b {
            [end as u32, 1, 1]
        } else {
            [end as u32, stop(a as usize), stop(b as usize)]
        };
        count += 1;
    }
    Ok(count)
}

/// Identify paired rails in face-edge order. Lengths and part extent share
/// model units. Supporting wide panels must not join an otherwise narrow strip.
pub fn flow_rails(
    points: &[[f64; 3]], edges: &[[[u32; 2]; 4]], lengths: &[[f64; 4]],
    extent: f64, masks: &mut [u8],
) -> Result<(), String> {
    if !extent.is_finite() || extent <= 0. || edges.len() != lengths.len() || edges.len() != masks.len() {
        return Err("Invalid flow rail extent".into());
    }
    for ((row, span), mask) in edges.iter().zip(lengths).zip(masks) {
        if row.iter().any(|&[a, b]| a >= b || b as usize >= points.len())
            || span.iter().any(|&v| !v.is_finite() || v < 0.)
        {
            return Err("Invalid flow rail edge".into());
        }
        let vector = |[a, b]: [u32; 2]| {
            Vec3::from_array(points[b as usize]) - Vec3::from_array(points[a as usize])
        };
        *mask = 0;
        for i in 0..2 {
            let (a, b) = (span[i], span[i + 2]);
            let longest = a.max(b);
            if longest <= 0.012 * extent || longest >= 0.32 * extent
                || a.min(b) < 0.74 * longest || span[1 - i].max(span[3 - i]) > 0.34 * longest
            {
                continue;
            }
            let dot = vector(row[i]).dot(vector(row[i + 2])).abs();
            if !dot.is_finite() {
                return Err("Invalid flow rail direction".into());
            }
            if dot >= 0.97 * a * b {
                *mask |= 1 << i;
            }
        }
    }
    Ok(())
}

/// Connected sets of opposing rails in first appearance order. The first
/// output column is a one-based accepted run, the second marks its core,
/// and the third records a signed reversal across the whole run.
pub fn flow_runs(
    links: &[[u32; 2]], folds: &[f64], out: &mut [[u32; 3]],
) -> Result<(), String> {
    let n = folds.len();
    if out.len() != n || folds.iter().any(|v| !v.is_finite()) {
        return Err("Invalid flow bends".into());
    }
    let mut neighbors = vec![Vec::new(); n];
    for &[a, b] in links {
        let (a, b) = (a as usize, b as usize);
        if a >= n || b >= n {
            return Err("Unknown flow rail".into());
        }
        neighbors[a].push(b);
        neighbors[b].push(a);
    }
    for row in &mut neighbors {
        row.sort_unstable();
        row.dedup();
    }
    out.fill([0; 3]);
    let rails: Vec<_> = (0..n).collect();
    let mut group = 0;
    for run in crate::uv::split_connected_components(&rails, &neighbors) {
        if run.len() < 3 {
            continue;
        }
        let strong = |i: usize| folds[i].abs() > 30.;
        let inner = |i: usize| strong(i) && neighbors[i].len() > 1;
        if run.iter().filter(|&&i| strong(i)).count() < 2 {
            continue;
        }
        group += 1;
        let use_inner = run.iter().filter(|&&i| inner(i)).count() >= 3;
        let reversal = run.iter().any(|&i| folds[i] < -20.) && run.iter().any(|&i| folds[i] > 20.);
        for i in run {
            let core = if use_inner { inner(i) } else { strong(i) };
            out[i] = [group, u32::from(core), u32::from(reversal)];
        }
    }
    Ok(())
}

/// Median pitch of internal edges in millimetres and, when defined, the
/// ratio of supporting to internal pitch. Zero outside pitch is a real ratio.
pub fn flow_spacing(
    selected: &[u32], edges: &[[u32; 2]], lengths: &[f64],
) -> Result<(f64, Option<f64>), String> {
    if selected.is_empty() || edges.len() != lengths.len() {
        return Err("Invalid flow selection".into());
    }
    let chosen: std::collections::HashSet<_> = selected.iter().copied().collect();
    let (mut inside, mut outside) = (Vec::new(), Vec::new());
    for (&[a, b], &length) in edges.iter().zip(lengths) {
        if a >= b || !length.is_finite() || length < 0. {
            return Err("Invalid incident edge".into());
        }
        match (chosen.contains(&a), chosen.contains(&b)) {
            (true, true) => inside.push(length),
            (false, false) => return Err("Unrelated flow edge".into()),
            _ => outside.push(length),
        }
    }
    let pitch = if inside.is_empty() { 0. } else { pair_median(inside) };
    let ratio = (pitch > 0. && !outside.is_empty()).then(|| pair_median(outside) / pitch);
    let mm = pitch * 1000.;
    if !mm.is_finite() || ratio.is_some_and(|v| !v.is_finite()) {
        return Err("Invalid flow spacing".into());
    }
    Ok((mm, ratio))
}

/// Measure a supplied principal frame without changing its reported signs.
/// Only the station traversal chooses a canonical forward direction.
pub fn flow_sections(
    points: &[[f64; 3]], axes: [[f64; 3]; 3], counts: &mut [u32],
) -> Result<(f64, bool, Option<(usize, f64)>), String> {
    if points.len() != counts.len() || points.len() > 4_000_000 {
        return Err("Invalid flow sections".into());
    }
    let (_, bounds) = WitnessFit::view_bounds(points, axes.map(Vec3::from_array))?;
    let span = bounds.size.x;
    if span <= 4. * bounds.size.y.max(bounds.size.z) {
        return Ok((span, false, None));
    }
    let mut forward = Vec3::from_array(axes[0]);
    if axes[0][strongest_component(axes[0])] < 0. {
        forward = -forward;
    }
    let mut stations: Vec<_> = points.iter().map(|&p| forward.dot(Vec3::from_array(p))).collect();
    stations.sort_unstable_by(f64::total_cmp);
    let mut previous = None;
    let mut gaps = Vec::new();
    let mut n = 0;
    for band in stations.chunk_by(|a, b| b - a <= 0.03 * span) {
        if band.len() < 2 {
            return Ok((span, true, None));
        }
        let center = band.iter().sum::<f64>() / band.len() as f64;
        if let Some(start) = previous {
            gaps.push(center - start);
        }
        previous = Some(center);
        counts[n] = band.len() as u32;
        n += 1;
    }
    if n < 3 {
        return Ok((span, true, None));
    }
    let pitch = pair_median(gaps) * 1000.;
    if !pitch.is_finite() {
        return Err("Invalid flow station pitch".into());
    }
    Ok((span, true, Some((n, pitch))))
}

/// Reduce consecutive directed length blocks without changing the order
/// used to rank equal or nearly equal paths in the study report.
pub fn edge_totals(sizes: &[u32], lengths: &[f64], totals: &mut [f64]) -> Result<(), String> {
    if sizes.is_empty() || sizes.len() != totals.len() || lengths.len() > 4_000_000
        || lengths.iter().any(|&v| !v.is_finite() || v < 0.)
    {
        return Err("Invalid edge lengths".into());
    }
    let mut rest = lengths;
    for (&size, total) in sizes.iter().zip(totals) {
        let n = size as usize;
        if n == 0 || n > rest.len() {
            return Err("Incomplete edge block".into());
        }
        let (values, tail) = rest.split_at(n);
        *total = edge_mass(values);
        if !total.is_finite() {
            return Err("Unrepresentable edge total".into());
        }
        rest = tail;
    }
    if !rest.is_empty() {
        return Err("Unassigned edge lengths".into());
    }
    Ok(())
}

/// Ordered path measurements. Directed-edge lengths include the closing
/// segment of each ring. Its zero chord is not an oriented ring normal.
pub fn flow_measures(
    ends: &[[[f64; 3]; 2]], sizes: &[u32], lengths: &[f64], out: &mut [[f64; 4]],
) -> Result<(), String> {
    if ends.len() != sizes.len() || sizes.len() != out.len()
        || lengths.iter().any(|&v| !v.is_finite() || v < 0.)
    {
        return Err("Invalid flow measurements".into());
    }
    let mut remaining = lengths;
    for ((pair, &n), row) in ends.iter().zip(sizes).zip(out) {
        let n = n as usize;
        if n < 2 || n > remaining.len() {
            return Err("Invalid segment range".into());
        }
        let [a, b] = pair.map(Vec3::from_array);
        let gap = WitnessGap::measure(a, b, 0.)?;
        let axis = gap.delta / gap.distance.max(1e-12);
        let (segments, next) = remaining.split_at(n);
        remaining = next;
        let pitch = pair_median(segments.to_vec()) * 1000.;
        if !pitch.is_finite() {
            return Err("Invalid flow pitch".into());
        }
        *row = [axis.x, axis.y, axis.z, pitch];
    }
    if !remaining.is_empty() {
        return Err("Unclaimed flow lengths".into());
    }
    Ok(())
}

/// Measure a connected rail group from its distinct incident polygons.
/// Each supporting edge contributes once per rail use of its polygon,
/// without expanding the repeated polygon rows.
pub fn flow_support(
    run: &[[u32; 2]], sizes: &[u32], edges: &[[u32; 2]], lengths: &[f64],
) -> Result<Option<[f64; 2]>, String> {
    if run.len() < 3 || run.len() > edges.len() || edges.len() != lengths.len()
        || edges.len() > 4_000_000 || lengths.iter().any(|&v| !v.is_finite() || v < 0.)
    {
        return Err("Invalid flow support".into());
    }
    let mut rails = std::collections::HashMap::new();
    let mut vertices = std::collections::HashSet::new();
    for &[a, b] in run {
        if a >= b || rails.insert([a, b], None).is_some() {
            return Err("Invalid flow rail".into());
        }
        vertices.extend([a, b]);
    }
    let mut offset = 0;
    let mut cross = Vec::new();
    let mut total = 0u64;
    for &size in sizes {
        let n = size as usize;
        if n < 3 || n > edges.len() - offset {
            return Err("Invalid support polygon".into());
        }
        let row = &edges[offset..offset + n];
        let begin = cross.len();
        let mut weight = 0u64;
        for (edge, &span) in row.iter().zip(&lengths[offset..offset + n]) {
            if edge[0] >= edge[1] {
                return Err("Invalid support edge".into());
            }
            if let Some(length) = rails.get_mut(edge) {
                if length.replace(span).is_some_and(|prior| prior != span) {
                    return Err("Inconsistent rail length".into());
                }
                weight += 1;
            } else if edge.iter().all(|i| vertices.contains(i)) {
                cross.push((span, 0u64));
            }
        }
        if weight == 0 {
            return Err("Unrelated support polygon".into());
        }
        for item in &mut cross[begin..] {
            item.1 = weight;
            total += weight;
        }
        offset += n;
    }
    if offset != edges.len() || rails.values().any(Option::is_none) {
        return Err("Incomplete flow support".into());
    }
    if total == 0 {
        return Ok(None);
    }
    cross.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut rank = 0;
    let mut lower = None;
    for (length, weight) in cross {
        rank += weight;
        if rank > (total - 1) / 2 {
            lower.get_or_insert(length);
        }
        if rank > total / 2 {
            let pitch = (lower.unwrap_or(length) + length) * 0.5;
            let rail = pair_median(rails.into_values().flatten().collect());
            if !rail.is_finite() || !pitch.is_finite() {
                return Err("Unrepresentable flow medians".into());
            }
            return Ok(Some([rail, pitch]));
        }
    }
    Err("Missing flow median".into())
}

/// Compare the ordered saved and native corner streams before mesh exchange.
/// A zero UV layer can be authored, so even sub-tolerance native UVs conflict.
pub fn channel_agreement(saved: &[f64], native: &[f64], width: usize) -> bool {
    if !matches!(width, 2 | 4) || saved.len() != native.len() || saved.len() % width != 0 {
        return false;
    }
    let mut saved_nonzero = false;
    let mut native_nonzero = false;
    for (&a, &b) in saved.iter().zip(native) {
        if !a.is_finite() || !b.is_finite() || (a - b).abs() > 1e-6 {
            return false;
        }
        saved_nonzero |= a != 0.;
        native_nonzero |= b != 0.;
    }
    width != 2 || saved_nonzero || !native_nonzero
}

/// Slice against the same rounded millimetre bounds shown in the feature report.
/// Axis 3 selects the full report. The last column marks membership before ranking.
pub fn feature_bounds(
    points: &[[f64; 3]], ends: &[u32], axis: usize, metres: f64, out: &mut [[f64; 7]],
) -> Result<(), String> {
    let pos = metres * 1000.;
    if axis > 3 || !pos.is_finite() || ends.len() != out.len() {
        return Err("Invalid feature section".into());
    }
    let mut start = 0;
    for (&end, row) in ends.iter().zip(out) {
        let end = end as usize;
        if end <= start || end > points.len() {
            return Err("Invalid feature point range".into());
        }
        let bounds = point_bounds(points[start..end].iter().copied().map(Vec3::from_array))?;
        for (dst, x) in row[..6].iter_mut().zip(bounds.min.to_array().into_iter().chain(bounds.max.to_array())) {
            *dst = (x * 1000. * 100.).round_ties_even() / 100.;
            if !dst.is_finite() {
                return Err("Feature bounds overflow".into());
            }
        }
        let inside = axis == 3 || (row[axis] - 0.005 <= pos && pos <= row[axis + 3] + 0.005);
        row[6] = u8::from(inside) as f64;
        start = end;
    }
    if start != points.len() {
        return Err("Unused feature points".into());
    }
    Ok(())
}

/// Match only referenced points, keeping sorted source IDs as the tie
/// breaker. Non-bijective matches can still report shared edges and faces.
pub fn feature_correspondence(
    left: &[[f64; 3]], sizes: &[u32], corners: &[u32],
    right: &[[f64; 3]], counts: &[u32], indices: &[u32],
) -> Result<[f64; 7], String> {
    use std::collections::{HashMap, HashSet};
    fn component(xyz: &[[f64; 3]], ids: &[u32]) -> Result<(Vec<u32>, Vec<Vec3>), String> {
        let mut keys = ids.to_vec();
        keys.sort_unstable();
        keys.dedup();
        let mut points = Vec::with_capacity(keys.len());
        for &id in &keys {
            let &[x, y, z] = xyz.get(id as usize).ok_or("Unknown study vertex")?;
            // nearest_points accumulates horizontal XZ before height.
            // Exchange Y/Z to preserve the original XYZ sum order.
            points.push(Vec3::new(x, z, y));
        }
        Ok((keys, points))
    }
    fn signatures(
        sizes: &[u32], ids: &[u32], keys: &[u32], targets: &[u32], mapping: Option<&[(usize, f64)]>,
    ) -> Result<(HashSet<[usize; 2]>, HashMap<Vec<usize>, usize>), String> {
        let mut rings = Vec::with_capacity(sizes.len());
        let mut rest = ids;
        for &size in sizes {
            if size < 3 || size as usize > rest.len() {
                return Err("Invalid study polygon".into());
            }
            let (face, tail) = rest.split_at(size as usize);
            rest = tail;
            let mut row = Vec::with_capacity(face.len());
            for id in face {
                let i = keys.binary_search(id).map_err(|_| "Missing study point")?;
                row.push(mapping.map_or(i, |pairs| pairs[i].0));
            }
            rings.push(row);
        }
        if !rest.is_empty() {
            return Err("Unclaimed study corners".into());
        }
        let mut edges = HashSet::new();
        let mut faces = HashMap::new();
        for row in directed_rings(targets, rings)? {
            for (&a, &b) in row.iter().zip(row.iter().cycle().skip(1)) {
                edges.insert([a.min(b), a.max(b)]);
            }
            *faces.entry(row).or_default() += 1;
        }
        Ok((edges, faces))
    }
    if corners.is_empty() || indices.is_empty() {
        return Err("Empty study component".into());
    }
    let (a, x) = component(left, corners)?;
    let (b, y) = component(right, indices)?;
    let pairs = nearest_points(&x, &y)?;
    let bijective = a.len() == b.len()
        && pairs.iter().map(|p| p.0).collect::<HashSet<_>>().len() == a.len();
    let distances: Vec<_> = pairs.iter().map(|p| p.1.sqrt()).collect();
    let mean = edge_mass(&distances) / distances.len() as f64;
    let maximum = distances.into_iter().fold(0., f64::max);
    if !mean.is_finite() {
        return Err("Study mean distance overflow".into());
    }
    let (e1, f1) = signatures(sizes, corners, &a, &b, Some(&pairs))?;
    let (e2, f2) = signatures(counts, indices, &b, &b, None)?;
    let edges = e1.intersection(&e2).count();
    let faces: usize = f1.iter().map(|(row, &n)| n.min(*f2.get(row).unwrap_or(&0))).sum();
    let same = bijective && f1 == f2;
    let flag = |v| if v { 1. } else { 0. };
    Ok([flag(bijective), mean * 1000., maximum * 1000., edges as f64, faces as f64,
        flag(same), flag(same && maximum == 0.)])
}

/// Pair components in source order. Each candidate can be consumed once.
/// Break exact distance ties by the original target index, even after removal.
pub fn feature_centers(
    left: &[[f64; 3]], source: &[u32], right: &[[f64; 3]], target: &[u32], out: &mut [[f64; 2]],
) -> Result<(), String> {
    use std::collections::HashMap;
    if left.len() != source.len() || right.len() != target.len() || out.len() != left.len()
        || !left.iter().chain(right).flatten().all(|v| v.is_finite())
    {
        return Err("Invalid component centers".into());
    }
    let mut groups = HashMap::<u32, Vec<usize>>::new();
    for (i, &label) in target.iter().enumerate() {
        groups.entry(label).or_default().push(i);
    }
    for ((&center, label), row) in left.iter().zip(source).zip(out) {
        *row = [-1., 0.];
        let Some(pool) = groups.get_mut(label) else { continue };
        let mut best = (f64::INFINITY, usize::MAX, 0);
        let point = Vec3::from_array(center);
        for (slot, &id) in pool.iter().enumerate() {
            let d = WitnessGap::sample_distance(point, Vec3::from_array(right[id]))?;
            if !d.is_finite() {
                return Err("Component separation overflow".into());
            }
            if (d, id) < (best.0, best.1) {
                best = (d, id, slot);
            }
        }
        if !pool.is_empty() {
            pool.swap_remove(best.2);
            *row = [best.1 as f64, best.0];
        }
    }
    Ok(())
}

/// Prepare each authored edge once for all study boxes. The unsigned
/// threshold applies to any two uses, regardless of traversal direction.
pub fn study_edges(
    points: &[[f64; 3]], faces: &[&[usize]], degrees: f64, rows: &mut [[f64; 8]],
) -> Result<usize, String> {
    use crate::boundary::{directed_edges, polygon_vector};
    let threshold = degrees.to_radians().cos();
    if !threshold.is_finite() || faces.is_empty() || faces.iter().any(|f| f.iter().any(|&i| i >= points.len())) {
        return Err("Invalid study edge input".into());
    }
    let mut normals = Vec::with_capacity(faces.len());
    for face in faces {
        let v = Vec3::from_array(polygon_vector(face.iter().map(|&i| points[i]), false));
        let size = v.len();
        if !size.is_finite() {
            return Err("Invalid study face".into());
        }
        normals.push(v / size.max(1e-14));
    }
    let (edges, _) = directed_edges(faces)?;
    if rows.len() < edges.len() {
        return Err("Incomplete study edge output".into());
    }
    for (edge, row) in edges.iter().zip(rows) {
        let [a, b] = edge.ends.map(|i| Vec3::from_array(points[i]));
        let d = b - a;
        let length = d.len();
        if !length.is_finite() {
            return Err("Invalid study edge".into());
        }
        let class = match edge.uses.as_slice() {
            [_] => 1.,
            [(i, _), (j, _)] if normals[*i].dot(normals[*j]) < threshold => 2.,
            _ => 0.,
        };
        *row = [a.x, a.y, a.z, d.x, d.y, d.z, length, class];
    }
    Ok(edges.len())
}

/// Return clipped sharp segments and totals in first-use order. The
/// reporting cutoff excludes tiny segments from the count, not the sums.
pub fn study_clip(
    edges: &[[f64; 8]], [lo, hi]: [[f64; 3]; 2], segments: &mut [[f64; 6]],
) -> Result<(usize, [f64; 4]), String> {
    if segments.len() < edges.len() || (0..3).any(|i| !lo[i].is_finite() || !hi[i].is_finite() || lo[i] > hi[i]) {
        return Err("Invalid study bounds".into());
    }
    let mut total = Vec::with_capacity(edges.len());
    let mut sharp = Vec::new();
    let mut open = Vec::new();
    let (mut n, mut count) = (0, 0usize);
    for edge in edges {
        let length = edge[6];
        if !edge.iter().all(|x| x.is_finite()) || length < 0. || ![0., 1., 2.].contains(&edge[7]) {
            return Err("Invalid study segment".into());
        }
        let (mut enter, mut exit) = (0f64, 1f64);
        for i in 0..3 {
            let (start, delta) = (edge[i], edge[i + 3]);
            if delta.abs() < 1e-12 {
                if start < lo[i] || start > hi[i] {
                    exit = 0.;
                    break;
                }
            } else {
                let a = (lo[i] - start) / delta;
                let b = (hi[i] - start) / delta;
                enter = enter.max(a.min(b));
                exit = exit.min(a.max(b));
            }
        }
        let fraction = (exit - enter).max(0.);
        let inside = length * fraction;
        total.push(inside);
        count += usize::from(inside > 1e-7);
        if edge[7] == 1. {
            open.push(inside);
        } else if edge[7] == 2. {
            sharp.push(inside);
            if inside > 1e-7 {
                let row = &mut segments[n];
                for i in 0..3 {
                    row[i] = edge[i] + edge[i + 3] * enter;
                    row[i + 3] = edge[i + 3] * fraction;
                }
                if !row.iter().all(|v| v.is_finite()) {
                    return Err("Invalid clipped segment".into());
                }
                n += 1;
            }
        }
    }
    let summary = [count as f64, edge_mass(&total), edge_mass(&sharp), edge_mass(&open)];
    if !summary.iter().all(|v| v.is_finite()) {
        return Err("Study length overflow".into());
    }
    Ok((n, summary))
}

/// Measure directed crease coverage in metres. Sample midpoints, allowing
/// the target to be split across multiple segments or traversed in reverse.
pub fn study_coverage(
    source: &[[[f64; 3]; 2]], target: &[[[f64; 3]; 2]], tolerance: f64,
) -> Result<[f64; 6], String> {
    fn segment([p, d]: [[f64; 3]; 2]) -> Result<(Vec3, Vec3, f64), String> {
        let start = Vec3::from_array(p);
        let delta = Vec3::from_array(d);
        let size = delta.len();
        if !start.is_finite() || !size.is_finite() || size <= 0. {
            return Err("Invalid study crease".into());
        }
        Ok((start, delta, size))
    }
    let tolerance2 = tolerance * tolerance;
    if tolerance <= 0. || !tolerance2.is_finite() {
        return Err("Invalid study tolerance".into());
    }
    let mut axes = Vec::with_capacity(target.len());
    for &row in target {
        let (p, d, n) = segment(row)?;
        axes.push((p, d / n, n));
    }
    let threshold = 20f64.to_radians().cos();
    let mut total = 0.;
    let mut missed = 0.;
    let mut largest = 0.;
    let mut worst = Vec3::ZERO;
    let mut missing = Vec::new();
    let mut aligned = Vec::new();
    for &row in source {
        let (point, delta, span) = segment(row)?;
        total += span;
        let count = (2. * span / tolerance).ceil().max(1.);
        if count > 4_000_000. || !total.is_finite() {
            return Err("Excessive crease sampling".into());
        }
        let axis = delta / span;
        aligned.clear();
        aligned.extend(axes.iter().filter(|(_, dir, _)| dir.dot(axis).abs() >= threshold));
        let sample = |i: u32| point + delta * (f64::from(i) + 0.5) / count;
        missing.clear();
        for i in 0..count as u32 {
            let at = sample(i);
            let hit = aligned.iter().any(|&&(p, d, n)| {
                let v = at - p;
                (v - d * v.dot(d).clamp(0., n)).len_sq() <= tolerance2
            });
            if !hit {
                missing.push(i);
            }
        }
        let gap = span * (1. - (count - missing.len() as f64) / count);
        missed += gap;
        if gap > largest {
            largest = gap;
            worst = sample(missing[missing.len() / 2]);
        }
    }
    let coverage = if total > 0. { 1. - missed / total } else { -1. };
    if !worst.is_finite() {
        return Err("Invalid inspection point".into());
    }
    Ok([coverage, missed, if largest > 0. { 1. } else { 0. }, worst.x, worst.y, worst.z])
}

/// Normalize the original projected double areas at the stored precision.
pub fn study_probabilities(vectors: &[[f32; 3]], probabilities: &mut [f32]) -> Result<(), String> {
    if vectors.len() != probabilities.len() {
        return Err("Invalid study area count".into());
    }
    for (&[x, y, z], area) in vectors.iter().zip(probabilities.iter_mut()) {
        *area = (x*x + y*y + z*z).sqrt();
    }
    let mass = edge_mass(probabilities);
    if !mass.is_finite() || mass <= 0. {
        return Err("Invalid study area".into());
    }
    for area in probabilities {
        *area /= mass;
    }
    Ok(())
}

fn surface_p95(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let rank = (sorted.len() - 1) as f64 * 0.95;
    let lo = sorted[rank.floor() as usize];
    let hi = sorted[rank.ceil() as usize];
    let t = rank.fract();
    if t < 0.5 { lo + (hi - lo) * t } else { hi - (hi - lo) * (1. - t) }
}

/// Ordered Pipe witnesses in metres. Preserve the lexicographic sample order
/// and the endpoint-inclusive, floored spacing of the original report.
pub fn pipe_samples(
    triangles: &[[[f64; 3]; 3]], target: usize, common: usize, out: &mut [[f64; 3]],
) -> Result<usize, String> {
    if !(1..=100_000).contains(&triangles.len()) || !(1..=100_000).contains(&target)
        || !(1..=9216).contains(&common)
    {
        return Err("Invalid Pipe comparison size".into());
    }
    let limit = 3072.min(9216 / common).min(4_000_000 / target);
    let mut points = Vec::with_capacity(triangles.len() * 7);
    for &[a, b, c] in triangles {
        points.extend([a, b, c]);
        points.push(std::array::from_fn(|i| (a[i] + b[i] + c[i]) / 3.));
        for (u, v) in [(a, c), (b, a), (c, b)] {
            points.push(std::array::from_fn(|i| (u[i] + v[i]) * 0.5));
        }
    }
    if points.iter().flatten().any(|v| !v.is_finite()) {
        return Err("Invalid Pipe comparison coordinates".into());
    }
    // Finite coordinates only. Numeric ordering keeps signed zeros equivalent.
    points.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
    points.dedup();
    let n = limit.min(points.len());
    if out.len() < n {
        return Err("Insufficient Pipe sample space".into());
    }
    if n == points.len() || n == 1 {
        out[..n].copy_from_slice(&points[..n]);
    } else {
        let step = (points.len() - 1) as f64 / (n - 1) as f64;
        for (i, dst) in out[..n - 1].iter_mut().enumerate() {
            *dst = points[(i as f64 * step) as usize];
        }
        out[n - 1] = points[points.len() - 1];
    }
    Ok(n)
}

/// Convert both directions to millimetres before the shared percentile.
pub fn pipe_metrics(distances: &[f64]) -> Result<[f64; 2], String> {
    if !(2..=6144).contains(&distances.len()) {
        return Err("Invalid Pipe distance count".into());
    }
    let mm: Vec<_> = distances.iter().map(|d| d * 1000.).collect();
    if mm.iter().any(|d| !d.is_finite() || *d < 0.) {
        return Err("Invalid Pipe surface distance".into());
    }
    Ok([surface_p95(&mm), mm.iter().copied().fold(0., f64::max)])
}

/// Apply already normalized random weights in picked triangle order.
pub fn study_samples(
    triangles: &[[[f32; 3]; 3]], indices: &[u32], weights: &[[f64; 3]], out: &mut [[f64; 3]],
) -> Result<(), String> {
    if indices.len() != weights.len() || indices.len() != out.len() {
        return Err("Invalid study sample count".into());
    }
    for ((&i, &w), row) in indices.iter().zip(weights).zip(out) {
        let tri = triangles.get(i as usize).ok_or("Unknown study triangle")?;
        if !w.iter().all(|v| (0.0..=1.0).contains(v)) || (w[0] + w[1] + w[2] - 1.).abs() > 1e-12 {
            return Err("Invalid study weights".into());
        }
        let [a, b, c] = tri.map(|p| Vec3::from_array(p.map(f64::from)));
        let point = a * w[0] + b * w[1] + c * w[2];
        if !point.is_finite() {
            return Err("Invalid study position".into());
        }
        *row = point.to_array();
    }
    Ok(())
}

/// Keep the report's existing order within equal-distance groups. Validate
/// the complete permutation before applying the separation in stored metres.
pub fn study_landmarks(
    points: &[[f32; 3]], distances: &[f64], order: &[u32], samples: &[f64], ids: &mut [u32; 8],
) -> Result<(usize, [f64; 5]), String> {
    fn span(a: [f32; 3], b: [f32; 3]) -> f32 {
        let [x, y, z] = std::array::from_fn(|i| a[i] - b[i]);
        (x*x + y*y + z*z).sqrt()
    }
    let n = points.len();
    if n == 0 || n != distances.len() || n != order.len() || samples.is_empty()
        || distances.iter().chain(samples).any(|&v| !v.is_finite() || v < 0.)
    {
        return Err("Invalid surface measurements".into());
    }
    let bounds = point_bounds(points.iter().map(|p| Vec3::from_array(p.map(f64::from))))?;
    let separation = span(bounds.max.to_array().map(|v| v as f32), bounds.min.to_array().map(|v| v as f32)) * 0.04;
    if !separation.is_finite() {
        return Err("Invalid landmark separation".into());
    }
    let mut seen = vec![false; n];
    let mut previous = f64::INFINITY;
    let mut count = 0;
    for &id in order {
        let i = id as usize;
        if i >= n || seen[i] || distances[i] > previous {
            return Err("Invalid surface ranking".into());
        }
        seen[i] = true;
        previous = distances[i];
        if previous >= 0.01 && count < 8
            && ids[..count].iter().all(|&j| span(points[i], points[j as usize]) >= separation)
        {
            ids[count] = id;
            count += 1;
        }
    }
    let mut worst = 0;
    for i in 1..samples.len() {
        if samples[i] > samples[worst] {
            worst = i;
        }
    }
    let mean = edge_mass(samples) / samples.len() as f64;
    if !mean.is_finite() {
        return Err("Invalid surface mean".into());
    }
    Ok((count, [surface_p95(distances), mean, surface_p95(samples), samples[worst], worst as f64]))
}

/// SPI1 exchange uses f64 sRGB and linear alpha, while authored corner
/// samples are stored as linear f32. Defer quantization to the stream writer.
pub fn exchange_colors(rows: &mut [[f64; 4]], to_linear: bool) -> Result<(), String> {
    for row in rows {
        if row.iter().any(|v| !v.is_finite()) {
            return Err("Invalid exchange color".into());
        }
        for c in &mut row[..3] {
            *c = if to_linear {
                if *c <= 0.04045 { *c / 12.92 } else { ((*c + 0.055) / 1.055).powf(2.4) }
            } else if *c <= 0.0031308 {
                *c * 12.92
            } else {
                1.055 * c.powf(1. / 2.4) - 0.055
            };
            if !c.is_finite() {
                return Err("Exchange color overflow".into());
            }
        }
    }
    Ok(())
}

/// Match ranked features within one report category. Rows hold low/high mm,
/// axis, optional normal and presence flag, turns, and a shared mode/closure label.
/// Policy: plain, detail or unoriented axis.
pub fn feature_matches(
    rows: &[[f64; 16]], split: usize, policy: usize, out: &mut [[f64; 3]],
) -> Result<usize, String> {
    if split == 0 || split > 256 || rows.len() <= split || rows.len() - split > 256
        || policy > 2 || out.len() < split || rows.iter().flatten().any(|x| !x.is_finite())
    {
        return Err("Invalid feature comparison".into());
    }
    let (source, target) = rows.split_at(split);
    let limit = if policy == 1 { 0.4 } else { 0.26 };
    let mut pairs = Vec::new();
    for (i, a) in source.iter().enumerate() {
        let scale = (0..3).map(|k| (a[k + 3] - a[k]).powi(2)).sum::<f64>().sqrt();
        if scale <= 0. {
            continue;
        }
        for (j, b) in target.iter().enumerate() {
            if a[15] != b[15] || a[13] * b[13] < 0. || a[14] * b[14] < 0. {
                continue;
            }
            let dot = a[6] * b[6] + a[7] * b[7] + a[8] * b[8];
            let normal = a[9] * b[9] + a[10] * b[10] + a[11] * b[11];
            if (policy == 2 && dot.abs() < 0.9) || (a[12] != 0. && normal < 0.8) {
                continue;
            }
            let cost = (0..6).map(|k| (b[k] - a[k]).powi(2)).sum::<f64>().sqrt() / scale;
            if cost < limit {
                pairs.push((cost, i, j));
            }
        }
    }
    // Preserve source then target order for identical costs.
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut found = [false; 256];
    let mut used = [false; 256];
    let mut count = 0;
    for (cost, i, j) in pairs {
        if !found[i] && !used[j] {
            out[count] = [cost, i as f64, j as f64];
            found[i] = true;
            used[j] = true;
            count += 1;
        }
    }
    Ok(count)
}

/// Classify opposite sides (0,2) then (1,3) of each study quad. Measurements
/// are outgoing lengths in metres, signed folds in degrees, then twice area.
/// A nonzero score is the unrounded span. Report width and length are in mm.
pub fn feature_bevels(
    points: &[[f64; 3]], quads: &[[u32; 4]], measured: &[[f64; 9]], out: &mut [[[f64; 3]; 2]],
) -> Result<(), String> {
    if quads.len() != measured.len() || quads.len() != out.len() {
        return Err("Invalid bevel measurements".into());
    }
    for ((face, m), result) in quads.iter().zip(measured).zip(out) {
        if face.iter().any(|&v| v as usize >= points.len())
            || m.iter().any(|x| !x.is_finite()) || m[8] < 0. || m[..4].iter().any(|&x| x < 0.)
        {
            return Err("Invalid bevel face".into());
        }
        let p = face.map(|v| Vec3::from_array(points[v as usize]));
        if p.iter().any(|v| !v.is_finite()) {
            return Err("Invalid bevel coordinates".into());
        }
        for (i, row) in result.iter_mut().enumerate() {
            *row = [0.; 3];
            let (u, v) = (m[4 + i], m[6 + i]);
            if u * v <= 0. || u.abs().min(v.abs()) < 12. || u.abs().max(v.abs()) > 78. {
                continue;
            }
            let (a, b) = (m[i], m[i + 2]);
            let span = (a + b) / 2.;
            if span == 0. {
                continue;
            }
            let width = m[8] / (2. * span);
            if width < 1e-9 || a.min(b) < 2. * width {
                continue;
            }
            let dot = (p[i] - p[i + 1]).dot(p[i + 2] - p[(i + 3) % 4]);
            if dot.abs() >= 0.94 * a * b {
                let mm = |x: f64| (x * 1000. * 100.).round_ties_even() / 100.;
                *row = [span, mm(width), mm(span)];
            }
        }
    }
    Ok(())
}

/// First matching hub in part order. Use the rounded report values in mm,
/// including each hub's largest station radius and full axial size.
pub fn feature_hub(
    arc: &[f64; 7], hubs: &[[f64; 7]], ends: &[u32], radii: &[f64],
) -> Result<Option<usize>, String> {
    if arc.iter().any(|x| !x.is_finite()) || hubs.len() != ends.len()
        || radii.iter().any(|&r| !r.is_finite() || r < 0.)
    {
        return Err("Invalid arch or hub stations".into());
    }
    let mut start = 0;
    let mut first = None;
    for (i, (hub, &end)) in hubs.iter().zip(ends).enumerate() {
        let end = end as usize;
        let k = match hub[6] {
            0. => 0, 1. => 1, 2. => 2,
            _ => return Err("Invalid hub axis".into()),
        };
        if end <= start || end > radii.len() || hub.iter().any(|x| !x.is_finite())
            || hub[3..6].iter().any(|&x| x < 0.)
        {
            return Err("Invalid hub dimensions".into());
        }
        let radius = radii[start..end].iter().copied().fold(0., f64::max);
        start = end;
        if first.is_some() || arc[k + 3].abs() < 0.90 || arc[6] <= radius || arc[6] >= radius * 1.6 {
            continue;
        }
        let offset = (0..3).filter(|&j| j != k).map(|j| (arc[j] - hub[j]).powi(2)).sum::<f64>().sqrt();
        if (arc[k] - hub[k]).abs() < hub[k + 3] && offset < radius * 0.32 {
            first = Some(i);
        }
    }
    if start != radii.len() {
        return Err("Unused hub stations".into());
    }
    Ok(first)
}

/// Fit the ordered samples in their supplied signed plane without forming
/// normal equations. Discard singular values at or below n * eps * sigma_max.
fn arc_coefficients(local: &[[f64; 3]]) -> Result<[f64; 3], String> {
    let mut design: Vec<_> = local.iter().map(|&[u, v, _]| [2. * u, 2. * v, 1.]).collect();
    let (axes, lengths) = orthogonal_columns(&mut design)?;
    let cutoff = lengths.into_iter().fold(0., f64::max) * (f64::EPSILON * local.len() as f64);
    let response: Vec<_> = local.iter().map(|&[u, v, _]| [u * u + v * v, 0., 0.]).collect();
    let fit = column_fit(axes, lengths, cutoff, &design, &response).map(|row| row[0]);
    if fit.iter().any(|v| !v.is_finite()) {
        return Err("Invalid arch fit".into());
    }
    Ok(fit)
}

/// Evaluate an ordered open circular arc in the signed study frame.
/// Frame rows: world origin, then two in-plane directions.
/// Return radius and RMS in mm, sweep in degrees, and centre in mm.
pub fn feature_arc(
    local: &[[f64; 3]], frame: &[[f64; 3]; 3],
) -> Result<Option<[f64; 6]>, String> {
    if local.len() < 6 || frame.iter().flatten().chain(local.iter().flatten()).any(|x| !x.is_finite()) {
        return Err("Invalid projected arch".into());
    }
    let [a, b, c] = arc_coefficients(local)?;
    let radius = (c + a * a + b * b).max(0.).sqrt();
    if radius < 1e-9 {
        return Ok(None);
    }
    let mut previous = None;
    let mut first = 0.;
    let mut turn = 0.;
    let mut last = 0.;
    let mut travel = 0_f64;
    let mut steps = Vec::with_capacity(local.len() - 1);
    let mut squares = 0.;
    let mut worst = 0_f64;
    for &[u, v, w] in local {
        let (x, y) = (u - a, v - b);
        let err = (x.hypot(y) - radius).hypot(w);
        squares += err * err;
        worst = worst.max(err);
        let angle = y.atan2(x);
        if let Some(start) = previous {
            let raw: f64 = angle - start;
            if raw.abs() > std::f64::consts::PI {
                turn -= std::f64::consts::TAU.copysign(raw);
            }
            let step = (angle + turn - last).abs();
            if step > 47_f64.to_radians() {
                return Ok(None);
            }
            travel += step;
            steps.push(step);
        } else {
            first = angle;
        }
        last = angle + turn;
        previous = Some(angle);
    }
    let span = (last - first).abs().to_degrees();
    let rms = (squares / local.len() as f64).sqrt();
    let gap = steps.iter().copied().fold(0., f64::max);
    if gap > 2.7 * pair_median(steps) || rms > 0.06 * radius || worst > 0.105 * radius
        || !(85.0..=245.0).contains(&span) || travel > (span + 3.).to_radians()
    {
        return Ok(None);
    }
    let mm = |x: f64| (x * 1000. * 100.).round_ties_even() / 100.;
    let center = |i: usize| mm(frame[0][i] + a * frame[1][i] + b * frame[2][i]);
    let row = [mm(radius), mm(rms), span, center(0), center(1), center(2)];
    if row.iter().any(|v| !v.is_finite()) {
        return Err("Arch measurement overflow".into());
    }
    Ok(Some(row))
}

/// Classify directed measurements once for region and feature traversal:
/// 0 unavailable, 1 smooth, 2 ordinary fold, 3 crease eligible for chains.
pub fn feature_folds(
    edges: &[[u32; 4]], measured: &[[f64; 2]], areas: &[f64], classes: &mut [u8],
) -> Result<(), String> {
    if edges.len() != measured.len() || edges.len() != classes.len()
        || areas.iter().any(|&a| !a.is_finite() || a < 0.)
    {
        return Err("Invalid fold measurements".into());
    }
    for ((&[_, _, left, right], &[length, turn]), class) in edges.iter().zip(measured).zip(classes) {
        if !length.is_finite() || length < 0. {
            return Err("Invalid fold length".into());
        }
        *class = 0;
        if left == u32::MAX && right == u32::MAX && turn.is_nan() {
            continue;
        }
        let (i, j) = (left as usize, right as usize);
        if i == j || i >= areas.len() || j >= areas.len() || !turn.is_finite() {
            return Err("Invalid fold owners".into());
        }
        if length > 1e-10 && areas[i].min(areas[j]) >= 1e-15 {
            *class = if turn.abs() < 12. { 1 } else if turn.abs() >= 22. { 3 } else { 2 };
        }
    }
    Ok(())
}

/// Ordered chain measurements: unrounded length, reported mm, median
/// signed fold in degrees, and whether the chain is a same-sign transition.
pub fn chain_summary(
    samples: &[[f64; 2]], ends: &[u32], out: &mut [[f64; 4]],
) -> Result<(), String> {
    if ends.len() != out.len() {
        return Err("Invalid chain count".into());
    }
    let mut start = 0;
    for (&end, row) in ends.iter().zip(out) {
        let end = end as usize;
        if end <= start || end > samples.len() {
            return Err("Invalid chain range".into());
        }
        let mut length = 0.;
        let mut turns = Vec::with_capacity(end - start);
        let mut transition = end - start >= 2;
        for &[span, turn] in &samples[start..end] {
            if !span.is_finite() || span < 0. || !turn.is_finite() {
                return Err("Invalid chain measurements".into());
            }
            length += span;
            transition &= samples[start][1] * turn > 0.;
            turns.push(turn);
        }
        let mm = (length * 1000. * 100.).round_ties_even() / 100.;
        if !mm.is_finite() {
            return Err("Unrepresentable chain length".into());
        }
        *row = [length, mm, pair_median(turns), u8::from(transition) as f64];
        start = end;
    }
    if start != samples.len() {
        return Err("Unused chain segments".into());
    }
    Ok(())
}

/// Section the authored edges in metres, without adding tessellation diagonals.
/// Count each on-plane point once and only strict crossings of each edge.
pub fn feature_section(
    points: &[[f64; 3]], edges: &[[u32; 2]], axis: usize, offset: f64,
    bounds: &mut [[f64; 3]; 2],
) -> Result<usize, String> {
    if axis >= 3 || !offset.is_finite() || points.iter().flatten().any(|v| !v.is_finite())
        || edges.iter().flatten().any(|&i| i as usize >= points.len())
    {
        return Err("Invalid section input".into());
    }
    let on_plane = points.iter().filter(|p| p[axis] == offset).copied();
    let crossings = edges.iter().filter_map(|&[i, j]| {
        let (a, b) = (points[i as usize], points[j as usize]);
        let (x, y) = (a[axis] - offset, b[axis] - offset);
        if (x < 0. && y > 0.) || (x > 0. && y < 0.) {
            let t = x / (x - y);
            Some(std::array::from_fn(|k| a[k] + t * (b[k] - a[k])))
        } else {
            None
        }
    });
    let mut count = 0;
    let hits = on_plane.chain(crossings).inspect(|_| count += 1);
    let bb = point_bounds(hits.map(Vec3::from_array))?;
    if count > 0 {
        *bounds = [bb.min.to_array(), bb.max.to_array()];
    }
    Ok(count)
}

/// Edge lengths in input order and linearly interpolated component percentiles.
/// Index one component in ascending source point order. Edges remain in
/// discovery order and each local degree counts distinct edges, not uses.
pub fn feature_incidence(
    vertices: usize, selected: usize, sizes: &[u32], edges: &[[u32; 4]], uses: &[[u32; 2]],
    local: &mut [[u32; 2]], points: &mut [[u32; 2]], neighbors: &mut [[u32; 2]],
    incident: &mut [u32],
) -> Result<[u32; 4], String> {
    let ne = edges.len();
    let nc = uses.len();
    if !(1..=4_000_000).contains(&nc) || ne == 0 || ne > nc || local.len() != ne
        || selected > vertices || sizes.is_empty() || sizes.len() > nc / 3
        || points.len() != vertices.min(nc) || neighbors.len() != if selected == vertices { 0 } else { ne } || incident.len() != sizes.len()
    {
        return Err("Invalid component incidence tables".into());
    }
    let mut at = 0;
    let mut nf = 0;
    local.fill([0; 2]);
    for &size in sizes {
        if size < 3 || size as usize > nc - at {
            return Err("Incomplete component polygon".into());
        }
        let end = at + size as usize;
        let mut hit = false;
        for &[id, forward] in &uses[at..end] {
            if id as usize >= ne || forward > 1 {
                return Err("Invalid component edge use".into());
            }
            local[id as usize][0] += 1;
            hit |= edges[id as usize][1 - forward as usize] as usize == selected;
        }
        if hit {
            incident[nf] = size;
            nf += 1;
        }
        at = end;
    }
    if at != nc || local.iter().any(|row| row[0] == 0) {
        return Err("Incomplete component edge uses".into());
    }
    let opened = local.iter().filter(|row| row[0] == 1).count();
    let mut endpoints = Vec::with_capacity(2 * ne);
    let mut nn = 0;
    for (i, &[a, b, _, _]) in edges.iter().enumerate() {
        if a >= b || b as usize >= vertices {
            return Err("Invalid component edge endpoints".into());
        }
        endpoints.push([a, (2 * i) as u32]);
        endpoints.push([b, (2 * i + 1) as u32]);
        if a as usize == selected || b as usize == selected {
            neighbors[nn] = [if a as usize == selected { b } else { a }, i as u32];
            nn += 1;
        }
    }
    neighbors[..nn].sort_unstable();
    endpoints.sort_unstable_by_key(|row| row[0]);
    let mut np = 0usize;
    for [id, slot] in endpoints {
        if np == 0 || points[np - 1][0] != id {
            *points.get_mut(np).ok_or("Excess component endpoints")? = [id, 0];
            np += 1;
        }
        points[np - 1][1] += 1;
        local[slot as usize / 2][slot as usize % 2] = (np - 1) as u32;
    }
    Ok([np as u32, opened as u32, nn as u32, nf as u32])
}

/// Report the center, full extents and three lengths in model units.
pub fn feature_lengths(
    points: &[[f64; 3]], edges: &[[u32; 2]], lengths: &mut [f64],
    summary: &mut [[f64; 3]; 3],
) -> Result<(), String> {
    if points.is_empty() || edges.is_empty() || edges.len() != lengths.len() {
        return Err("Invalid component tables".into());
    }
    let bb = point_bounds(points.iter().copied().map(Vec3::from_array))?;
    for (&[a, b], length) in edges.iter().zip(lengths.iter_mut()) {
        if a as usize >= points.len() || b as usize >= points.len() {
            return Err("Invalid component edge".into());
        }
        let d = Vec3::from_array(points[a as usize]) - Vec3::from_array(points[b as usize]);
        *length = d.len();
        if !length.is_finite() {
            return Err("Invalid component length".into());
        }
    }
    let mut ranked = lengths.to_vec();
    ranked.sort_unstable_by(f64::total_cmp);
    let percentiles = [0.1, 0.5, 0.9].map(|q| {
        let rank = (ranked.len() - 1) as f64 * q;
        let lo = ranked[rank.floor() as usize];
        let hi = ranked[rank.ceil() as usize];
        let t = rank.fract();
        if t < 0.5 { lo + (hi - lo) * t } else { hi - (hi - lo) * (1. - t) }
    });
    *summary = [bb.center().to_array(), bb.size().to_array(), percentiles];
    if summary.iter().flatten().any(|v| !v.is_finite()) {
        return Err("Invalid component bounds".into());
    }
    Ok(())
}

/// Regular coaxial rings in station and radius order. Pairs of rings retain
/// the first occurrence of their connecting edge in the supplied edge table.
pub struct FeatureRings {
    pub axis: usize,
    pub center: [f64; 2],
    pub stations: Vec<[f64; 3]>,
    pub bands: Vec<[u32; 2]>,
}

pub fn feature_rings(
    points: &[[f64; 3]], edges: &[[u32; 2]],
) -> Result<Option<FeatureRings>, String> {
    use std::collections::{HashMap, HashSet};
    use std::f64::consts::TAU;

    let n = points.len();
    if n > 4_000_000 || edges.len() > 4_000_000
        || edges.iter().flatten().any(|&i| i as usize >= n)
    {
        return Err("Invalid ring indices".into());
    }
    let bb = point_bounds(points.iter().copied().map(Vec3::from_array))?;
    if n < 12 {
        return Ok(None);
    }
    let span = bb.size().to_array().into_iter().fold(0., f64::max);
    let eps = (span * 1e-4).max(1e-7);
    let mid = bb.center().to_array();
    let pair = |i: u32, j: u32| [i.min(j), i.max(j)];
    for (axis, [u, v]) in [[1, 2], [0, 2], [0, 1]].into_iter().enumerate() {
        let axial = |i: u32| points[i as usize][axis];
        let flat: HashSet<_> = edges.iter().filter_map(|&[a, b]| {
            ((axial(a) - axial(b)).abs() <= eps).then_some(pair(a, b))
        }).collect();
        if flat.len() < 12 {
            continue;
        }
        let center = [mid[u], mid[v]];
        let mut polar = Vec::with_capacity(n);
        for p in points {
            let (x, y) = (p[u] - center[0], p[v] - center[1]);
            let r = (x * x + y * y).sqrt();
            if !r.is_finite() {
                return Err("Invalid ring radius".into());
            }
            polar.push((r, y.atan2(x)));
        }
        let radius = |i: u32| polar[i as usize].0;
        let angle = |i: u32| polar[i as usize].1;
        let mut order: Vec<_> = (0..n as u32).collect();
        order.sort_unstable_by(|&a, &b| axial(a).total_cmp(&axial(b)));
        let mut stations = Vec::new();
        let mut membership = vec![u32::MAX; n];
        let mut covered = 0;
        for plane in order.chunk_by_mut(|&a, &b| axial(b) - axial(a) <= eps) {
            if plane.len() < 6 {
                continue;
            }
            plane.sort_unstable_by(|&a, &b| radius(a).total_cmp(&radius(b)));
            let gap = radius(plane[plane.len() - 1]) * 0.04;
            for ring in plane.chunk_by_mut(|&a, &b| radius(b) - radius(a) <= gap) {
                let count = ring.len();
                if count < 6 {
                    continue;
                }
                let mean = ring.iter().map(|&i| radius(i)).sum::<f64>() / count as f64;
                if radius(ring[count - 1]) - radius(ring[0]) > mean * 0.09 {
                    continue;
                }
                let station = ring.iter().map(|&i| axial(i)).sum::<f64>() / count as f64;
                ring.sort_unstable_by(|&a, &b| angle(a).total_cmp(&angle(b)));
                let step = TAU / count as f64;
                if (0..count).any(|k| {
                    let (a, b) = (ring[k], ring[(k + 1) % count]);
                    let next = if k + 1 == count { angle(b) + TAU } else { angle(b) };
                    (next - angle(a) - step).abs() > step * 0.25 || !flat.contains(&pair(a, b))
                }) {
                    continue;
                }
                for &i in ring.iter() {
                    membership[i as usize] = stations.len() as u32;
                }
                covered += count;
                stations.push([station, mean, count as f64]);
            }
        }
        if stations.len() < 2 || covered * 5 < n * 4 {
            continue;
        }
        let mut counts = HashMap::new();
        let mut bands = Vec::new();
        for &[a, b] in edges {
            let key = pair(membership[a as usize], membership[b as usize]);
            if key[0] == key[1] || key[1] == u32::MAX {
                continue;
            }
            let count = counts.entry(key).or_insert(0_u32);
            if *count == 0 {
                bands.push(key);
            }
            *count += 1;
        }
        bands.retain(|&[a, b]| {
            let required = stations[a as usize][2].min(stations[b as usize][2]);
            f64::from(counts[&[a, b]]) >= required
        });
        if !bands.is_empty() {
            return Ok(Some(FeatureRings { axis, center, stations, bands }));
        }
    }
    Ok(None)
}

struct SoftLinks {
    head: Vec<u32>,
    rows: Vec<(u32, u32)>,
}

fn soft_links(nf: usize, edges: &[[u32; 4]], classes: &[u8]) -> Result<SoftLinks, String> {
    if edges.len() != classes.len() || edges.len() > 4_000_000 || nf > 4_000_000 {
        return Err("Invalid patch tables".into());
    }
    let mut head = vec![u32::MAX; nf];
    let mut links = Vec::new();
    for (&[_, _, a, b], &class) in edges.iter().zip(classes).rev() {
        if class > 3 {
            return Err("Invalid edge class".into());
        }
        if class != 1 {
            continue;
        }
        if a == b || a as usize >= nf || b as usize >= nf {
            return Err("Invalid smooth adjacency".into());
        }
        for (face, other) in [(a, b), (b, a)] {
            let first = &mut head[face as usize];
            links.push((other, *first));
            *first = (links.len() - 1) as u32;
        }
    }
    Ok(SoftLinks { head, rows: links })
}

/// Measure a support in the directed frame of its first longest projected rim.
pub fn feature_panel(
    points: &[[f64; 3]], frames: &[[f64; 4]], rim: &[[[f64; 3]; 2]], area: f64, total: f64,
) -> Result<Option<[[f64; 3]; 8]>, String> {
    if [points.len(), frames.len(), rim.len()].iter().any(|n| !(1..=4_000_000).contains(n))
        || !area.is_finite() || !total.is_finite() || area < 0. || total < area
    {
        return Err("Invalid panel inputs".into());
    }
    if area <= (0.0004 * total).max(1e-12) {
        return Ok(None);
    }
    let mut weighted = Vec3::ZERO;
    for &[x, y, z, weight] in frames {
        if weight < 0. {
            return Err("Invalid panel face area".into());
        }
        weighted = weighted + Vec3::new(x, y, z) * weight;
    }
    let length = weighted.len();
    if !length.is_finite() || length == 0. {
        return Err("Invalid panel normal".into());
    }
    let normal = weighted / length;
    let (mut axis, mut longest) = (Vec3::ZERO, 0.);
    for &[a, b] in rim {
        let v = Vec3::from_array(b) - Vec3::from_array(a);
        let projected = v - normal * v.dot(normal);
        let distance = projected.len();
        if !distance.is_finite() {
            return Err("Invalid panel rim".into());
        }
        if distance > longest {
            axis = projected;
            longest = distance;
        }
    }
    if longest < 1e-9 {
        return Ok(None);
    }
    axis = axis / longest;
    let across = normal.cross(axis);
    let world = point_bounds(points.iter().copied().map(Vec3::from_array))?;
    let (center, local) = WitnessFit::view_bounds(points, [axis, across, normal])?;
    let dims = local.size;
    if dims.x.min(dims.y) < 1e-6 {
        return Ok(None);
    }
    // Start the reported world position at positive zero, as in the study reduction.
    let center = Vec3::ZERO + center;
    let result = [
        axis.to_array(), across.to_array(), normal.to_array(), center.to_array(),
        dims.to_array(), world.min.to_array(), world.max.to_array(),
        [area / total, area / (dims.x * dims.y), longest],
    ];
    if result.iter().flatten().any(|x| !x.is_finite()) {
        return Err("Invalid panel result".into());
    }
    Ok(Some(result))
}

/// Prepare the signed-axis solver input and classify a component in metres.
pub fn flow_detail(
    points: &[[f64; 3]], faces: usize, scene: f64, centered: &mut [[f64; 3]],
) -> Result<Option<(bool, [f64; 3])>, String> {
    if !scene.is_finite() || scene < 0. || centered.len() != points.len() {
        return Err("Invalid component measurement".into());
    }
    let extent = Envelope::measure(points.iter().copied().map(Vec3::from_array))?.size.len();
    if !extent.is_finite() {
        return Err("Invalid component diagonal".into());
    }
    if faces < 4 || extent < 1e-8 {
        return Ok(None);
    }
    feature_center(points, centered)?;
    Ok(Some((extent < 0.16 * scene, [extent, 100. + extent, 70. + extent])))
}

/// Longest ten neighbor and bend groups in first rim occurrence order on ties.
pub fn feature_rim(
    neighbors: &[u32], measurements: &[[f64; 2]], out: &mut [[f64; 3]; 10],
) -> Result<usize, String> {
    use std::collections::HashMap;

    if neighbors.len() != measurements.len() || neighbors.len() > 4_000_000 {
        return Err("Invalid panel rim rows".into());
    }
    let mut groups = HashMap::new();
    let mut rows = Vec::new();
    for (&id, &[length, turn]) in neighbors.iter().zip(measurements) {
        if !length.is_finite() || length < 0. || !turn.is_finite() {
            return Err("Invalid panel rim measurement".into());
        }
        let bend = if id == 0 { 0 } else if turn < -12. { 1 } else if turn > 12. { 2 } else { 3 };
        let index = *groups.entry((id, bend)).or_insert_with(|| {
            rows.push((id, bend, 0.));
            rows.len() - 1
        });
        rows[index].2 += length;
    }
    rows.sort_by(|a, b| b.2.total_cmp(&a.2));
    let count = rows.len().min(out.len());
    for (row, (id, bend, length)) in out.iter_mut().zip(rows) {
        *row = [f64::from(id), f64::from(bend), length * 1000.];
        if !row[2].is_finite() {
            return Err("Unrepresentable rim length".into());
        }
    }
    Ok(count)
}

/// Measure directed face blocks in discovery order and rank ties by their seed order.
pub fn feature_region_areas(
    frames: &[[f64; 4]], members: &[u32], ends: &[u32], areas: &mut [f64],
    order: &mut [u32], assigned: &mut [u32],
) -> Result<f64, String> {
    let n = frames.len();
    if !(1..=4_000_000).contains(&n) || members.len() != n || assigned.len() != n
        || ends.len() > n || ends.last() != Some(&(n as u32))
        || areas.len() != ends.len() || order.len() != ends.len()
    {
        return Err("Invalid region area tables".into());
    }
    assigned.fill(u32::MAX);
    let mut start = 0;
    let mut total = 0.;
    let mut values = Vec::new();
    for (id, &end) in ends.iter().enumerate() {
        let end = end as usize;
        if end <= start || end > n {
            return Err("Invalid region area interval".into());
        }
        values.clear();
        for &face in &members[start..end] {
            let i = face as usize;
            if i >= n || assigned[i] != u32::MAX {
                return Err("Invalid region face assignment".into());
            }
            assigned[i] = id as u32;
            let measure = frames[i][3];
            if !measure.is_finite() || measure < 0. {
                return Err("Invalid face area".into());
            }
            values.push(measure);
        }
        areas[id] = edge_mass(&values) * 0.5;
        total += areas[id];
        order[id] = id as u32;
        start = end;
    }
    if !total.is_finite() {
        return Err("Unrepresentable surface area".into());
    }
    order.sort_unstable_by(|&a, &b| {
        areas[b as usize].total_cmp(&areas[a as usize]).then(a.cmp(&b))
    });
    Ok(total)
}

/// Directed edge IDs follow first encounter. Keep each incident region once
/// on an open or branched edge, and omit only paired internal incidences.
pub fn feature_borders(
    sizes: &[u32], regions: &[u32], uses: &[[u32; 2]], edges: usize,
    triangles: &mut [u32], rows: &mut [[u32; 3]],
) -> Result<usize, String> {
    let nc = uses.len();
    if !(1..=4_000_000).contains(&nc) || rows.len() != nc || sizes.len() != regions.len()
        || sizes.len() > nc / 3 || !(1..=sizes.len()).contains(&triangles.len())
        || !(1..=nc).contains(&edges)
    {
        return Err("Invalid panel incidence tables".into());
    }
    triangles.fill(0);
    let mut start = 0;
    for (&size, &region) in sizes.iter().zip(regions) {
        if size < 3 || size as usize > nc - start {
            return Err("Incomplete panel face".into());
        }
        let end = start + size as usize;
        *triangles.get_mut(region as usize).ok_or("Unknown panel")? += size - 2;
        for (row, &[edge, sign]) in rows[start..end].iter_mut().zip(&uses[start..end]) {
            if edge as usize >= edges || sign > 1 {
                return Err("Invalid panel edge".into());
            }
            *row = [edge, region, 0];
        }
        start = end;
    }
    if start != nc || triangles.contains(&0) {
        return Err("Incomplete panel assignment".into());
    }
    rows.sort_unstable();
    let mut count = 0;
    let mut start = 0;
    for edge in 0..edges as u32 {
        let mut end = start;
        while end < nc && rows[end][0] == edge {
            end += 1;
        }
        if end == start {
            return Err("Missing panel edge".into());
        }
        if end - start == 2 {
            let a = rows[start][1];
            let b = rows[start + 1][1];
            if a != b {
                rows[count] = [edge, a, b + 1];
                rows[count + 1] = [edge, b, a + 1];
                count += 2;
            }
        } else {
            let mut last = None;
            for i in start..end {
                let region = rows[i][1];
                if last != Some(region) {
                    rows[count] = [edge, region, 0];
                    count += 1;
                    last = Some(region);
                }
            }
        }
        start = end;
    }
    Ok(count)
}

/// Traverse soft neighbors breadth-first against each seed's original normal.
pub fn feature_regions(
    edges: &[[u32; 4]], classes: &[u8], parts: &[u32], frames: &[[f64; 4]],
    members: &mut [u32], ends: &mut [u32],
) -> Result<usize, String> {
    let nf = parts.len();
    if !(1..=4_000_000).contains(&nf) || frames.len() != nf || members.len() != nf
        || ends.len() != nf || parts.iter().any(|&p| p == 0 || p as usize > nf)
        || frames.iter().any(|f| f[3] < 0. || !f.iter().all(|v| v.is_finite()))
    {
        return Err("Invalid surface region tables".into());
    }
    let links = soft_links(nf, edges, classes)?;
    let mut seeds: Vec<_> = (0..nf).collect();
    seeds.sort_unstable_by(|&a, &b| {
        parts[a].cmp(&parts[b])
            .then_with(|| frames[b][3].partial_cmp(&frames[a][3]).unwrap())
            .then(a.cmp(&b))
    });
    let normal = |i: usize| {
        let [x, y, z, _] = frames[i];
        Vec3::from_array([x, y, z])
    };
    let mut seen = vec![false; nf];
    let (mut count, mut end) = (0, 0);
    for seed in seeds {
        if seen[seed] {
            continue;
        }
        let reference = normal(seed);
        let mut cursor = end;
        members[end] = seed as u32;
        end += 1;
        seen[seed] = true;
        while cursor < end {
            let mut link = links.head[members[cursor] as usize];
            cursor += 1;
            while link != u32::MAX {
                let (other, next) = links.rows[link as usize];
                let j = other as usize;
                if parts[j] != parts[seed] {
                    return Err("Soft adjacency crosses surface parts".into());
                }
                if !seen[j] && reference.dot(normal(j)) >= 0.97 {
                    seen[j] = true;
                    members[end] = other;
                    end += 1;
                }
                link = next;
            }
        }
        ends[count] = end as u32;
        count += 1;
    }
    Ok(count)
}

/// Collect soft-edge components in seed order. Member order records the
/// first discovery of each face, before the next LIFO expansion.
pub fn feature_patches(
    edges: &[[u32; 4]], classes: &[u8], seeds: &[[u32; 2]],
    members: &mut [u32], ends: &mut [u32],
) -> Result<usize, String> {
    let nf = members.len();
    if seeds.len() > nf || ends.len() < seeds.len() {
        return Err("Invalid patch tables".into());
    }
    let SoftLinks { head, rows: links } = soft_links(nf, edges, classes)?;
    let mut visited = vec![false; nf];
    let mut stack = Vec::new();
    let (mut count, mut end) = (0, 0);
    for &[seed, bevel] in seeds {
        if seed as usize >= nf || bevel > 1 {
            return Err("Invalid patch seed".into());
        }
        if visited[seed as usize] {
            continue;
        }
        visited[seed as usize] = true;
        if bevel == 1 && head[seed as usize] == u32::MAX {
            continue;
        }
        members[end] = seed;
        end += 1;
        stack.push(seed);
        while let Some(face) = stack.pop() {
            let mut link = head[face as usize];
            while link != u32::MAX {
                let (other, next) = links[link as usize];
                if !visited[other as usize] {
                    visited[other as usize] = true;
                    members[end] = other;
                    end += 1;
                    stack.push(other);
                }
                link = next;
            }
        }
        ends[count] = end as u32;
        count += 1;
    }
    Ok(count)
}

/// Directed study data shared across all smooth patches. A rim wall is
/// measured relative to the canonical first endpoint of its incident edge.
pub struct FeatureSteps<'a> {
    pub points: &'a [[f64; 3]],
    pub frames: &'a [[f64; 4]],
    pub sizes: &'a [u32],
    pub uses: &'a [[u32; 2]],
    pub edges: &'a [[u32; 4]],
    pub measured: &'a [[f64; 2]],
    pub classes: &'a [u8],
}

impl FeatureSteps<'_> {
    /// Each patch has a seed face and exclusive member end. Results are
    /// direction, score in metres, median rise in mm and support fraction.
    pub fn classify(
        &self, members: &[u32], patches: &[[u32; 2]], out: &mut [[f64; 4]],
    ) -> Result<(), String> {
        let nf = self.frames.len();
        if self.sizes.len() != nf || self.measured.len() != self.edges.len()
            || self.classes.len() != self.edges.len() || patches.len() != out.len()
            || self.frames.iter().any(|v| v[3] < 0. || v.iter().any(|x| !x.is_finite()))
            || self.points.iter().flatten().any(|x| !x.is_finite())
        {
            return Err("Invalid step measurements".into());
        }
        let mut offsets = vec![0];
        let mut head = vec![u32::MAX; self.edges.len()];
        let mut links = Vec::with_capacity(self.uses.len());
        for (face, &size) in self.sizes.iter().enumerate() {
            if size < 3 || size as usize > self.uses.len() - links.len() {
                return Err("Invalid step face".into());
            }
            for &[id, forward] in &self.uses[links.len()..links.len() + size as usize] {
                let key = id as usize;
                if key >= self.edges.len() || forward > 1 {
                    return Err("Invalid step incidence".into());
                }
                let [a, b, left, right] = self.edges[key];
                let [length, angle] = self.measured[key];
                if a > b || b as usize >= self.points.len() || !length.is_finite() || length < 0.
                    || self.classes[key] > 3
                    || (self.classes[key] != 0 && (a == b || left == right || !angle.is_finite()
                        || left as usize >= nf || right as usize >= nf
                        || (left as usize != face && right as usize != face)))
                {
                    return Err("Invalid step edge".into());
                }
                links.push((face as u32, head[key]));
                head[key] = (links.len() - 1) as u32;
            }
            offsets.push(links.len());
        }
        if links.len() != self.uses.len() {
            return Err("Unused step corners".into());
        }
        let corners = |face: usize| &self.uses[offsets[face]..offsets[face + 1]];
        let normal = |face: usize| {
            let [x, y, z, _] = self.frames[face];
            Vec3::new(x, y, z)
        };
        let mut membership = vec![usize::MAX; nf];
        let mut start = 0;
        for (id, &[seed, end]) in patches.iter().enumerate() {
            let end = end as usize;
            if end <= start || end > members.len() || seed as usize >= nf {
                return Err("Invalid step patch".into());
            }
            for &f in &members[start..end] {
                if f as usize >= nf || membership[f as usize] != usize::MAX {
                    return Err("Invalid step membership".into());
                }
                membership[f as usize] = id;
            }
            if membership[seed as usize] != id {
                return Err("Missing step seed".into());
            }
            start = end;
        }
        if start != members.len() {
            return Err("Unused step members".into());
        }
        let mut walls = std::collections::HashSet::new();
        let mut rim = Vec::new();
        start = 0;
        for (id, (&[seed, end], result)) in patches.iter().zip(out).enumerate() {
            *result = [0.; 4];
            let patch = &members[start..end as usize];
            start = end as usize;
            let axis = normal(seed as usize);
            if patch.iter().any(|&f| normal(f as usize).dot(axis) < 0.94) {
                continue;
            }
            rim.clear();
            walls.clear();
            for &face in patch {
                for &[edge, _] in corners(face as usize) {
                    let k = edge as usize;
                    let [weight, turn] = self.measured[k];
                    if self.classes[k] == 0 {
                        rim.push((0., 0., weight));
                        continue;
                    }
                    let [a, _, left, right] = self.edges[k];
                    let other = if left == face { right } else { left } as usize;
                    if membership[other] == id {
                        continue;
                    }
                    walls.insert(other);
                    let origin = Vec3::from_array(self.points[a as usize]);
                    let mut height = 0_f64;
                    for &[side, forward] in corners(other) {
                        let vertex = self.edges[side as usize][1 - forward as usize];
                        let h = (Vec3::from_array(self.points[vertex as usize]) - origin).dot(axis);
                        if h.abs() > height.abs() {
                            height = h;
                        }
                    }
                    rim.push((height, turn, weight));
                }
            }
            if rim.len() < 3 {
                continue;
            }
            let median = pair_median(rim.iter().map(|r| r.0).collect());
            if median == 0. {
                continue;
            }
            let sign = median.signum();
            let (mut total, mut good) = (0., 0.);
            let mut steps = Vec::new();
            for &(height, turn, weight) in &rim {
                total += weight;
                if sign * height > 1e-8 && sign * turn < -18. {
                    good += weight;
                    steps.push(height.abs());
                }
            }
            let fraction = steps.len() as f64 / rim.len() as f64;
            if fraction < 0.8 || good < 0.8 * total {
                continue;
            }
            // A thin solid's end cap has no similarly facing skin beyond the walls.
            if !walls.iter().any(|&wall| corners(wall).iter().any(|&[edge, _]| {
                let mut next = head[edge as usize];
                while next != u32::MAX {
                    let (face, tail) = links[next as usize];
                    let face = face as usize;
                    if membership[face] != id && !walls.contains(&face) && normal(face).dot(axis) > 0.6 {
                        return true;
                    }
                    next = tail;
                }
                false
            })) {
                continue;
            }
            let run = (patch.iter().map(|&f| self.frames[f as usize][3]).sum::<f64>() / 2.).sqrt();
            let step = pair_median(steps);
            if 0.008 * run < step && step < 0.85 * run {
                *result = [sign, run, (step * 1000. * 100.).round_ties_even() / 100., fraction];
            }
        }
        Ok(())
    }
}

/// Center ordered samples before extracting a signed principal frame.
/// Use the same coordinate sum order for feature arches and flow studies.
pub fn feature_center(points: &[[f64; 3]], centered: &mut [[f64; 3]]) -> Result<[f64; 3], String> {
    if points.is_empty() || points.len() != centered.len() {
        return Err("Invalid frame sample count".into());
    }
    let origin = centroid(points);
    for (&point, out) in points.iter().zip(centered) {
        let local = Vec3::from_array(point) - origin;
        if !local.is_finite() {
            return Err("Invalid frame sample".into());
        }
        *out = local.to_array();
    }
    Ok(origin.to_array())
}

/// Compare approximate bounds supplied as centres and full extents.
/// Rounding uncertainty applies to the gap only, not the centre plane.
pub struct BoxAlignment {
    pub gap: f64,
    pub relative_gap: f64,
    pub relative_distance: f64,
    pub axis: usize,
    pub midpoint: f64,
    pub relative_size_difference: f64,
    pub relative_lateral: f64,
    pub relative_axial: f64,
    pub proportions: [[f64; 3]; 2],
}
impl BoxAlignment {
    /// Compare extents, transverse alignment and axial separation in units
    /// of the smaller diagonal. This is only a candidate for symmetry.
    pub fn aligned(&self, size: f64, lateral: f64, axial: f64) -> bool {
        self.relative_size_difference < size
            && self.relative_lateral < lateral
            && self.relative_axial > axial
    }

    /// Compare the original relative gap and absolute separation before
    /// rounding the displayed gap and axial midpoint in the input units.
    pub fn proximity_report(
        &self, limit: f64, places: usize,
    ) -> Result<(bool, bool, f64, f64), String> {
        if !self.relative_gap.is_finite() || !limit.is_finite() || limit < 0. {
            return Err("invalid proximity threshold or gap".into());
        }
        Ok((
            self.relative_gap <= limit,
            self.gap == 0.,
            MotionProfile::rounded(self.gap, places)?,
            MotionProfile::rounded(self.midpoint, places)?,
        ))
    }

    /// Check for a slender member near a broad panel, in either order.
    pub fn slender_pair(&self, span: f64, thickness: f64, width: f64) -> [bool; 2] {
        let [a, b] = self.proportions;
        [(a, b), (b, a)].map(|(x, y)| {
            y[1] > span * x[2] && y[0] < thickness * y[1] && x[1] < width * x[2]
        })
    }


    /// Equal axial offsets prefer X, then Y, then Z.
    ///
    /// ```
    /// use sculta_core::{spatial::BoxAlignment,math::Vec3};
    /// let size=Vec3::new(1.,2.,3.);
    /// let r=BoxAlignment::measure([Vec3::ZERO,Vec3::X*2.],[size,size],0.25,0.01).unwrap();
    /// assert_eq!((r.axis,r.midpoint,r.gap),(0,1.,0.75));
    /// ```
    pub fn measure(
        centres: [Vec3; 2],
        sizes: [Vec3; 2],
        uncertainty: f64,
        floor: f64,
    ) -> Result<Self, String> {
        if !floor.is_finite()
            || floor <= 0.
            || !uncertainty.is_finite()
            || uncertainty < 0.
            || sizes
                .iter()
                .flat_map(|v| v.to_array())
                .any(|x| !x.is_finite() || x < 0.)
            || centres.iter().any(|c| !c.is_finite())
        {
            return Err("invalid box descriptors".into());
        }
        let offset = centres[1] - centres[0];
        let mut components = offset.to_array().map(f64::abs);
        let mut axis = 0;
        for i in 1..3 {
            if components[i] > components[axis] {
                axis = i;
            }
        }
        let extent = (sizes[0] + sizes[1]) * 0.5;
        let gap = (Vec3::from_array(components)
            - extent
            - Vec3::new(uncertainty, uncertainty, uncertainty))
        .max(Vec3::ZERO)
        .len();
        let scale = sizes[0].len().min(sizes[1].len()).max(floor);
        let axial = components[axis];
        components[axis] = 0.;
        let midpoint = centres[0].to_array()[axis] * 0.5 + centres[1].to_array()[axis] * 0.5;
        if !gap.is_finite()
            || !offset.len().is_finite()
            || !scale.is_finite()
            || !(sizes[0] - sizes[1]).len().is_finite()
        {
            return Err("box descriptor overflow".into());
        }
        let proportions = sizes.map(|v| {
            let mut p = v.to_array();
            p.sort_by(f64::total_cmp);
            p
        });
        Ok(Self {
            gap,
            relative_gap: gap / scale,
            relative_distance: offset.len() / scale,
            axis,
            midpoint,
            relative_size_difference: (sizes[0] - sizes[1]).len() / scale,
            relative_lateral: Vec3::from_array(components).len() / scale,
            relative_axial: axial / scale,
            proportions,
        })
    }
}

/// Prepared surface for repeated closest-point and surface distance queries.
/// Updates retain the ordering of a fresh build, including ties.
pub struct TriangleQuery {
    tris: Vec<FastTri>,
    tree: SpatialBvh,
    closed: std::sync::OnceLock<bool>,
    partitions: std::sync::Arc<[u32]>,
}

/// Count of rows reused during an incremental build.
#[derive(Debug, PartialEq)]
pub enum IndexChange {
    Rebuilt,
    Refit,
    Partial(usize),
}

impl TriangleQuery {
    fn prepare(rows: impl ExactSizeIterator<Item = [Vec3; 3]>) -> Option<Vec<FastTri>> {
        if rows.len() == 0 || rows.len() > u32::MAX as usize {
            return None;
        }
        let mut result = Vec::with_capacity(rows.len());
        for v in rows {
            let [a, b, c] = v;
            let area = (b - a).cross(c - a).len_sq();
            let aabb = Aabb {
                min: a.min(b).min(c),
                max: a.max(b).max(c),
            };
            if !area.is_finite() || area <= 1e-28 || !(aabb.min + aabb.max).is_finite() {
                return None;
            }
            result.push(FastTri { v, aabb });
        }
        Some(result)
    }

    fn key(t: &FastTri) -> Vec3 {
        t.aabb.min + t.aabb.max
    }

    fn compatible(&self, next: &[Vec3]) -> bool {
        if next.len() <= 4 {
            return true;
        }
        let delta = next[0] - Self::key(&self.tris[0]);
        // Prove the key shift is exact using the residual of each sum.
        // Signed zero needs special treatment because partitioning uses total_cmp.
        self.tris.iter().zip(next).rev().all(|(t, key)| {
            let prev = Self::key(t).to_array();
            let after = key.to_array();
            delta.to_array().into_iter().enumerate().all(|(i, d)| {
                let x = prev[i];
                let y = after[i];
                if d == 0. {
                    return x.to_bits() == y.to_bits();
                }
                let u = y - x;
                x + d == y
                    && (x - (y - u)) + (d - u) == 0.
                    && [x, y].iter().all(|v| v.to_bits() != (-0.0f64).to_bits())
            })
        })
    }

    /// Prepare a nonempty surface, optionally using earlier versions. Distances
    /// use model units. Reject squared cross product lengths <= 1e-28.
    ///
    /// ```
    /// use sculta_core::{spatial::{TriangleQuery,IndexChange},math::Vec3};
    /// let tri=[Vec3::ZERO,Vec3::X,Vec3::Y];
    /// let (a,_)=TriangleQuery::build([tri;80].into_iter(),&[]).unwrap();
    /// let (b,status)=TriangleQuery::build([tri.map(|p|p+Vec3::Z);80].into_iter(),&[&a]).unwrap();
    /// assert_eq!(status,IndexChange::Refit);
    /// assert_eq!(b.project(Vec3::ZERO),Some((0,Vec3::Z)));
    /// ```
    pub fn build(
        rows: impl ExactSizeIterator<Item = [Vec3; 3]>,
        previous: &[&Self],
    ) -> Option<(Self, IndexChange)> {
        let tris = Self::prepare(rows)?;
        let n = tris.len();
        let keys: Vec<_> = tris.iter().map(Self::key).collect();
        let mut best = None;
        let mut score = 0;
        for &prior in previous.iter().filter(|q| q.tris.len() == n) {
            if prior.compatible(&keys) {
                let mut index = prior.tree.0.clone();
                index.update_bounds(|i| tris[i].aabb);
                return Some((
                    Self {
                        tris,
                        tree: SpatialBvh(index),
                        closed: std::sync::OnceLock::new(),
                        partitions: prior.partitions.clone(),
                    },
                    IndexChange::Refit,
                ));
            }
            if n < 64 {
                continue;
            }
            // Sampling only selects a candidate. Every reused row is checked below.
            let similarity = (0..16)
                .filter(|k| {
                    let i = k * (n - 1) / 15;
                    prior.tris[i].aabb.min == tris[i].aabb.min
                        && prior.tris[i].aabb.max == tris[i].aabb.max
                })
                .count();
            if similarity > score {
                score = similarity;
                best = Some(prior);
            }
        }

        let mut partitions = Vec::new();
        let mut reused = 0;
        let index = if n < 64 {
            Bvh4::build(n, |i| tris[i].aabb, |i| keys[i])
        } else {
            // Median splits fix the node offsets. Record the incoming permutation
            // before any further unstable partition can reorder equally near rows.
            let branches = if n < 1024 { 4 } else { 16 };
            partitions.resize(n, 0);
            Bvh4::build_cached(
                n,
                |i| tris[i].aabb,
                |i| keys[i],
                |nodes, ids, start, end| {
                    if !(n / branches..=n.div_ceil(branches)).contains(&(end - start)) {
                        return None;
                    }
                    let span = start..end;
                    partitions[span.clone()].copy_from_slice(&ids[span.clone()]);
                    let prev = best?;
                    let bb_bits = |t: &FastTri| {
                        [t.aabb.min, t.aabb.max].map(|p| p.to_array().map(f64::to_bits))
                    };
                    if ids[span.clone()] != prev.partitions[span.clone()]
                        || ids[span.clone()]
                            .iter()
                            .any(|&i| bb_bits(&tris[i as usize]) != bb_bits(&prev.tris[i as usize]))
                    {
                        return None;
                    }
                    let prior = &prev.tree.0;
                    let root = nodes.len();
                    nodes.extend_from_slice(&prior.nodes[root..prior.subtree_end(root)]);
                    ids[span.clone()].copy_from_slice(&prior.indices[span]);
                    reused += end - start;
                    let mut bb = Aabb::empty();
                    for &i in &ids[start..end] {
                        bb.include(tris[i as usize].aabb.min);
                        bb.include(tris[i as usize].aabb.max);
                    }
                    Some(bb)
                },
            )
        };
        let change = if reused > 0 {
            IndexChange::Partial(reused)
        } else {
            IndexChange::Rebuilt
        };
        Some((
            Self {
                tris,
                tree: SpatialBvh(index),
                closed: std::sync::OnceLock::new(),
                partitions: partitions.into(),
            },
            change,
        ))
    }

    /// Strict broad phase for a connected component that has already passed
    /// a crossing check. Require a positive surface distance separately.
    /// Directed edges must have exactly one reverse, welding positions exactly.
    /// This does not certify a solid or test self-intersection.
    pub fn containment_candidate(
        &self,
        inner: impl Iterator<Item = [Vec3; 3]>,
        margin: f64,
    ) -> Option<bool> {
        if !margin.is_finite() || margin < 0. {
            return None;
        }
        let bb = self.tree.0.root_aabb;
        let mut sample = None;
        for tri in inner {
            sample.get_or_insert(tri[0]);
            for p in tri {
                if !p.is_finite() {
                    return None;
                }
                if p.x <= bb.min.x
                    || p.x >= bb.max.x
                    || p.y <= bb.min.y
                    || p.y >= bb.max.y
                    || p.z <= bb.min.z
                    || p.z >= bb.max.z
                {
                    return Some(false);
                }
            }
        }
        let p = sample?;
        if !*self.closed.get_or_init(|| {
            let mut directed = std::collections::HashSet::with_capacity(self.tris.len() * 3);
            for t in &self.tris {
                let [a, b, c] = t.v.map(crate::import::exact_position_key);
                for edge in [(a, b), (b, c), (c, a)] {
                    if !directed.insert(edge) {
                        return false;
                    }
                }
            }
            directed.iter().all(|&(a, b)| directed.contains(&(b, a)))
        }) || self
            .tris
            .iter()
            .flat_map(|t| t.v)
            .any(|q| (p - q).len_sq() <= margin * margin)
        {
            return Some(false);
        }
        Some(point_inside_tris(&self.tris, p))
    }

    /// Return the source row and nearest surface point. Exact ties prefer the first input row.
    pub fn project(&self, p: Vec3) -> Option<(usize, Vec3)> {
        if !p.is_finite() {
            return None;
        }
        let i = self.tree.nearest_row(&self.tris, p, true)?;
        let [a, b, c] = self.tris[i].v;
        let hit = closest_pt_on_tri(p, a, b, c);
        hit.is_finite().then_some((i, hit))
    }

    /// Closest pair in input surface, indexed surface order.
    pub fn witnesses(&self, rows: impl ExactSizeIterator<Item = [Vec3; 3]>) -> Option<[Vec3; 2]> {
        let source = Self::prepare(rows)?;
        let (d, p, q) = closest_surfaces_with_bvh(
            &source,
            &self.tris,
            Some(&self.tree),
            &self.tree.0.root_aabb,
        );
        d.is_finite().then_some([p, q])
    }
}

/// Distance samples in generation order. Keep target row IDs for attribution.
pub struct BoundarySample {
    pub point: Vec3,
    pub target: usize,
    pub distance: f64,
}

pub struct BoundaryMeasure {
    pub samples: Vec<BoundarySample>,
    pub min: f64,
    pub max: f64,
    pub spread: f64,
}

impl TriangleQuery {
    fn boundary_measure(&self, points: Vec<Vec3>) -> Result<BoundaryMeasure, String> {
        if points.is_empty() {
            return Err("no boundary samples".into());
        }
        let mut min = f64::INFINITY;
        let mut max = 0_f64;
        let mut samples = Vec::with_capacity(points.len());
        for point in points {
            let (target, hit) = self.project(point).ok_or("boundary projection failed")?;
            let distance = (hit - point).len();
            if !distance.is_finite() {
                return Err("invalid boundary distance".into());
            }
            min = min.min(distance);
            max = max.max(distance);
            samples.push(BoundarySample {
                point,
                target,
                distance,
            });
        }
        Ok(BoundaryMeasure {
            samples,
            min,
            max,
            spread: max - min,
        })
    }

    /// Sample every corner of an ordered closed boundary and at least one
    /// interior point per edge. A sample limit rejects the entire query.
    ///
    /// ```
    /// use sculta_core::{spatial::TriangleQuery,math::Vec3};
    /// let tri=[Vec3::ZERO,Vec3::X,Vec3::Y];
    /// let (q,_)=TriangleQuery::build([tri].into_iter(),&[]).unwrap();
    /// let ring=tri.map(|p|p+Vec3::Z);
    /// let report=q.ring_clearance(&ring,1.,6).unwrap();
    /// assert_eq!((report.samples.len(),report.min,report.spread),(6,1.,0.));
    /// assert!(q.ring_clearance(&ring,1.,5).is_err());
    /// ```
    pub fn ring_clearance(
        &self,
        ring: &[Vec3],
        spacing: f64,
        limit: usize,
    ) -> Result<BoundaryMeasure, String> {
        if ring.len() < 3 || !spacing.is_finite() || spacing <= 0. {
            return Err("invalid boundary".into());
        }
        let mut points = Vec::new();
        for (&a, &b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
            let length = (b - a).len();
            if !length.is_finite() || length == 0. {
                return Err("invalid boundary edge".into());
            }
            let steps = ((length / spacing).ceil() as usize).max(2);
            if steps > limit - points.len() {
                return Err("boundary sample limit exceeded".into());
            }
            points.extend((0..steps).map(|i| a.lerp(b, i as f64 / steps as f64)));
        }
        self.boundary_measure(points)
    }

    /// Estimate the projected outline by cutting across each broad axis and
    /// retaining both extremes. Interior seams need a separate boundary query.
    pub fn outline_clearance(
        &self,
        surface: &[[Vec3; 3]],
        count: usize,
        epsilon: f64,
    ) -> Result<Option<BoundaryMeasure>, String> {
        if count == 0 || !epsilon.is_finite() || epsilon <= 0. {
            return Err("invalid outline query".into());
        }
        let e = Envelope::measure(surface.iter().flatten().copied())?;
        let [_, u, v] = axes_by_span(e.bounds);
        let mut result = Vec::new();
        for (axis, along) in [(u, v), (v, u)] {
            for j in 0..count {
                let t = (j as f64 + 1.) / (count as f64 + 1.);
                let cut = e.bounds.min.to_array()[along] + t * e.size.to_array()[along];
                let mut low = f64::INFINITY;
                let mut high = f64::NEG_INFINITY;
                let mut pair = [Vec3::ZERO; 2];
                for &[a, b, c] in surface {
                    for (start, end) in [(a, b), (b, c), (c, a)] {
                        let span = (end - start).to_array()[along];
                        if span.abs() <= epsilon {
                            continue;
                        }
                        let k = (cut - start.to_array()[along]) / span;
                        if !(0.0..=1.0).contains(&k) {
                            continue;
                        }
                        let p = start.lerp(end, k);
                        let key = p.to_array()[axis];
                        if key < low {
                            pair[0] = p;
                            low = key;
                        }
                        if key > high {
                            pair[1] = p;
                            high = key;
                        }
                    }
                }
                if low <= high {
                    result.extend(pair);
                }
            }
        }
        if result.is_empty() {
            return Ok(None);
        }
        self.boundary_measure(result).map(Some)
    }
}

pub(crate) fn axes_by_span(bounds: Aabb) -> [usize; 3] {
    let size = bounds.size().to_array();
    let mut order = [0, 1, 2];
    order.sort_by(|&i, &j| size[i].total_cmp(&size[j]));
    order
}

/// Two directed nearest-vertex queries across an axis-aligned mirror.
/// Target indices refer to the unmodified input rows. The score is a
/// vertex-set Hausdorff distance, not a topology or surface certificate.
pub struct MirrorDistance {
    pub left: Vec<(usize, f64)>,
    pub right: Vec<(usize, f64)>,
    pub maximum: f64,
}

impl MirrorDistance {
    /// Distances in each direction and the maximum use caller units.
    /// The callback may interrupt between bounded batches.
    ///
    /// ```
    /// use sculta_core::{spatial::MirrorDistance,math::Vec3};
    /// let a=[Vec3::ZERO];
    /// let b=[Vec3::X*2.,Vec3::X*3.];
    /// let result=MirrorDistance::measure(&a,&b,0,1.,||false).unwrap();
    /// assert_eq!(result.left,[(0,0.)]);
    /// assert_eq!(result.right,[(0,0.),(0,1.)]);
    /// assert_eq!(result.maximum,1.);
    /// ```
    pub fn measure(
        left: &[Vec3],
        right: &[Vec3],
        axis: usize,
        plane: f64,
        mut stop: impl FnMut() -> bool,
    ) -> Result<Self, String> {
        if axis >= 3 || !plane.is_finite() || left.is_empty() || right.is_empty() {
            return Err("invalid mirror query".into());
        }
        let reflected = reflected_points(left, axis, plane)?;
        let mut maximum = 0_f64;
        let mut directed = |source: &[Vec3], target: &[Vec3]| -> Result<_, String> {
            let mut out = Vec::with_capacity(source.len());
            for (_, id, distance) in displacement_rows(source, target, None, &mut stop)? {
                maximum = maximum.max(distance);
                out.push((id, distance));
            }
            Ok(out)
        };
        Ok(Self {
            left: directed(&reflected, right)?,
            right: directed(right, &reflected)?,
            maximum,
        })
    }
}

/// Minimum distance tolerance about a common plane for the lower
/// limits of these envelopes along one axis.
pub fn support_plane(boxes: &[Aabb], axis: usize) -> Result<(Vec<f64>, f64), String> {
    if axis >= 3 || boxes.is_empty() {
        return Err("invalid support plane".into());
    }
    let mut low = f64::INFINITY;
    let mut high = f64::NEG_INFINITY;
    let mut heights = Vec::with_capacity(boxes.len());
    for bb in boxes {
        if !bb.is_valid() || !bb.min.is_finite() || !bb.max.is_finite() {
            return Err("invalid bounds".into());
        }
        let value = bb.min.to_array()[axis];
        low = low.min(value);
        high = high.max(value);
        heights.push(value);
    }
    Ok((heights, high * 0.5 - low * 0.5))
}

/// Dense first-occurrence labels for a regular grid, without mutating positions.
/// Scale is cells per model unit. Each axis rounds independently, ties to even.
/// This is cell equivalence, not a weld by Euclidean distance.
///
/// ```
/// use sculta_core::{spatial::grid_labels, math::Vec3};
/// let points = [-0.5, 0.5, 1.5, 2.5, 1.].map(|x| Vec3::X*x);
/// assert_eq!(grid_labels(&points,1.).unwrap(),[0,0,1,1,2]);
/// ```
pub fn grid_labels(points: &[Vec3], scale: f64) -> Result<Vec<usize>, String> {
    if !scale.is_finite() || scale <= 0. {
        return Err("Expected positive finite grid scale".into());
    }
    first_labels(
        points
            .iter()
            .map(|&point| grid_cell(point, scale).map(crate::import::exact_position_key)),
    )
}

/// Dense first-use labels without quantization. Signed zero has one
/// identity, and distinct positions remain distinct even within one cell.
pub fn exact_labels(points: &[[f64; 3]]) -> Result<Vec<usize>, String> {
    first_labels(points.iter().map(|&xyz| {
        let v = Vec3::from_array(xyz);
        if !v.is_finite() {
            return Err("Invalid coordinate".into());
        }
        Ok(crate::import::exact_position_key(v))
    }))
}

/// Assign dense indices to source identifiers in order of first use. Callers
/// can include a node identifier to keep equal local labels distinct.
pub fn first_labels<K: std::hash::Hash + Eq>(
    keys: impl IntoIterator<Item = Result<K, String>>,
) -> Result<Vec<usize>, String> {
    let mut labels = std::collections::HashMap::new();
    keys.into_iter()
        .map(|key| {
            let next = labels.len();
            Ok(*labels.entry(key?).or_insert(next))
        })
        .collect()
}

/// Recover a missing translation from independently rounded box endpoints.
/// Match only exact positions within this one node. Reject scale changes
/// outside absolute + relative * measured span, per axis.
///
/// ```
/// use sculta_core::{spatial::placed_corners,math::Vec3};
/// let (points,ids)=placed_corners(&[Vec3::X,Vec3::ZERO,Vec3::X],Vec3::Y,Vec3::X+Vec3::Y,0.,0.).unwrap();
/// assert_eq!(ids,[0,1,0]);
/// assert_eq!(points[1],Vec3::Y);
/// ```
pub fn placed_corners(
    points: &[Vec3],
    low: Vec3,
    high: Vec3,
    absolute: f64,
    relative: f64,
) -> Result<(Vec<Vec3>, Vec<usize>), String> {
    if !low.is_finite()
        || !high.is_finite()
        || ![absolute, relative]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.)
    {
        return Err("invalid placement bounds or tolerance".into());
    }
    let source = Envelope::measure(points.iter().copied())?;
    for (want, have) in (high - low)
        .to_array()
        .into_iter()
        .zip(source.size.to_array())
    {
        let tolerance = absolute + relative * have;
        if !want.is_finite()
            || want < 0.
            || !tolerance.is_finite()
            || (want - have).abs() > tolerance
        {
            return Err("incompatible coordinate spans".into());
        }
    }
    let shift = (low + high - source.bounds.min - source.bounds.max) * 0.5;
    let placed: Vec<_> = points.iter().map(|&p| p + shift).collect();
    let ids = first_labels(placed.iter().map(|&p| {
        if p.is_finite() {
            Ok(crate::import::exact_position_key(p))
        } else {
            Err("invalid translated position".into())
        }
    }))?;
    Ok((placed, ids))
}

fn canonical_start<T: Ord>(row: &mut [T]) {
    // Discard the larger rotation through its first unequal offset.
    let n = row.len();
    let (mut l, mut r, mut k) = (0, 1, 0);
    while l < n && r < n && k < n {
        match row[(l + k) % n].cmp(&row[(r + k) % n]) {
            std::cmp::Ordering::Equal => {
                k += 1;
                continue;
            }
            std::cmp::Ordering::Greater => {
                l += k + 1;
                if l == r {
                    l += 1;
                }
            }
            std::cmp::Ordering::Less => {
                r += k + 1;
                if r == l {
                    r += 1;
                }
            }
        }
        k = 0;
    }
    row.rotate_left(l.min(r));
}

/// Ordered mirror selection on a fixed axis plane. Validate the full
/// surface or only the incident patch on both sides. Return primary
/// indices first and partners second. Seam vertices occur only once.
///
/// ```
/// use sculta_core::{spatial::mirror_selection, math::Vec3, PolyMesh};
/// let mut m=PolyMesh::new();
/// m.verts=vec![-Vec3::X,Vec3::X,Vec3::Y];
/// m.add_face(vec![0,1,2],0,None);
/// let rows=mirror_selection(&m,&[1,2],0,0.,1e-6,Some(0.),false).unwrap();
/// assert_eq!(rows,[(1,false),(2,true),(0,false)]);
/// ```
pub fn mirror_selection(
    mesh: &PolyMesh,
    seeds: &[usize],
    axis: usize,
    plane: f64,
    pair_tolerance: f64,
    seam_tolerance: Option<f64>,
    partial: bool,
) -> Result<Vec<(usize, bool)>, String> {
    use crate::mesh::{DirectedFaceIndex, PointTolerance, unique_point_matches};
    if seeds.is_empty() || seam_tolerance.is_some_and(|t| !t.is_finite() || t < 0.) {
        return Err("invalid mirror selection or seam tolerance".into());
    }
    let reflected = reflected_points(&mesh.verts, axis, plane)?;
    let rows = |vs: &[Vec3]| vs.iter().map(|p| p.to_array()).collect::<Vec<_>>();
    let pairs = unique_point_matches(
        &rows(&mesh.verts),
        &rows(&reflected),
        PointTolerance::PerAxis(pair_tolerance),
    )?;
    let partner = |v: usize| -> Result<usize, String> {
        pairs
            .get(v)
            .copied()
            .flatten()
            .filter(|&j| pairs[j] == Some(v))
            .ok_or_else(|| "No unique reflected vertex correspondence".into())
    };
    let mut moved = vec![false; pairs.len()];
    let mut result = Vec::with_capacity(seeds.len());
    let mut other = Vec::new();
    for &v in seeds {
        let j = partner(v)?;
        if moved[v] {
            return Err("Select only one member of each mirrored pair. Reduce the radius if falloff overlaps.".into());
        }
        moved[v] = true;
        moved[j] = true;
        if v == j {
            let t = seam_tolerance
                .ok_or("Reduce falloff away from the seam or use Preserve seam without falloff.")?;
            if (mesh.verts[v].to_array()[axis] - plane).abs() > t {
                return Err("Selected seam point exceeds the seam tolerance.".into());
            }
        } else {
            other.push((j, false));
        }
        result.push((v, v == j));
    }
    if !partial {
        for i in 0..pairs.len() {
            partner(i)?;
        }
    }
    let mut incident = vec![false; pairs.len()];
    let mut faces = Vec::new();
    for f in &mesh.faces {
        if f.verts.iter().any(|&v| v >= pairs.len()) {
            return Err("invalid mirror face".into());
        }
        if partial && !f.verts.iter().any(|&v| moved[v]) {
            continue;
        }
        for &v in &f.verts {
            incident[v] = true;
        }
        faces.push(f.verts.as_slice());
    }
    if faces.is_empty()
        || moved
            .iter()
            .zip(incident)
            .any(|(&use_point, found)| use_point && !found)
    {
        return Err("Every selected vertex needs a mirrored partner with incident faces.".into());
    }
    let mut index = DirectedFaceIndex::new(faces.iter().copied());
    for row in faces {
        let target = row
            .iter()
            .rev()
            .map(|&v| partner(v))
            .collect::<Result<Vec<_>, _>>()?;
        index
            .take(&target)
            .ok_or("No unique reflected face with opposite winding")?;
    }
    result.extend(other);
    Ok(result)
}

/// Smooth spherical influence around a free position. The inner fraction
/// has full strength. Samples outside the radius have zero strength.
/// Return distance in model units and weight in input order.
pub fn radial_samples(
    points: &[Vec3],
    center: Vec3,
    radius: f64,
    inner: f64,
) -> Result<Vec<(f64, f64)>, String> {
    if !center.is_finite() || !(0.0..1.0).contains(&inner) || !radius.is_finite() || radius <= 0. {
        return Err("invalid radial influence".into());
    }
    points
        .iter()
        .map(|&point| {
            let distance = (point - center).len();
            if !distance.is_finite() {
                return Err("invalid radial sample".into());
            }
            let t = ((1. - distance / radius) / (1. - inner)).clamp(0., 1.);
            Ok((distance, t * t * (3. - 2. * t)))
        })
        .collect()
}

/// Dimensionless evidence from two corresponding point sets.
/// Preserve orientation and repeated samples, but ignore enumeration order.
pub struct MotionProfile {
    pub region: Vec<[f64; 3]>,
    pub translation: Option<(usize, f64)>,
    pub scale: [f64; 3],
}

impl MotionProfile {
    fn rounded(value: f64, places: usize) -> Result<f64, String> {
        crate::packed_decimal::decimal_value(value, places, crate::packed_decimal::DecimalTie::Even)
            .ok_or_else(|| "Invalid component precision or value".into())
    }

    /// Normalize extents by the longest side without permuting the axes.
    pub fn proportions(size: Vec3, places: usize) -> Option<[f64; 3]> {
        let mut sides = size.to_array();
        if sides.iter().any(|&v| !v.is_finite() || v <= 0.) {
            return None;
        }
        let largest = sides.into_iter().fold(0., f64::max);
        for side in &mut sides {
            *side = Self::rounded(*side / largest, places).ok()?;
        }
        Some(sides)
    }

    /// Accept growth or shrinkage only along the chosen axis. The threshold
    /// itself counts as stationary on all three axes.
    pub fn axis_change(scale: [f64; 3], axis: usize, sign: i8, threshold: f64) -> bool {
        axis < 3
            && matches!(sign, -1 | 1)
            && threshold.is_finite()
            && threshold >= 0.
            && scale.into_iter().enumerate().all(|(i, v)| {
                v.is_finite()
                    && v > 0.
                    && if i == axis {
                        f64::from(sign) * (v - 1.) > threshold
                    } else {
                        (v - 1.).abs() <= threshold
                    }
            })
    }

    /// Compare normalized displacements at reporting precision. A zero,
    /// multi-axis or nonuniform displacement has no single directed result.
    pub fn measure(
        size: Vec3,
        center: Vec3,
        points: &[Vec3],
        offsets: &[Vec3],
        mut scale: [f64; 3],
        places: usize,
    ) -> Result<Self, String> {
        let sides = size.to_array();
        if points.len() != offsets.len()
            || !center.is_finite()
            || sides.iter().any(|&v| !v.is_finite() || v <= 0.)
        {
            return Err("Invalid component extents or correspondence".into());
        }
        let normalize = |v: Vec3| -> Result<[f64; 3], String> {
            let mut row = v.to_array();
            for (x, span) in row.iter_mut().zip(sides) {
                *x = Self::rounded(*x / span, places)?;
            }
            Ok(row)
        };
        let mut region = Vec::with_capacity(points.len());
        let mut first = None;
        let mut uniform = true;
        for (&point, &offset) in points.iter().zip(offsets) {
            region.push(normalize(point - center)?);
            let d = normalize(offset)?;
            uniform &= *first.get_or_insert(d) == d;
        }
        region.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let translation = first.filter(|_| uniform).and_then(|d| {
            let mut axes = d.into_iter().enumerate().filter(|(_, v)| *v != 0.);
            let one = axes.next()?;
            axes.next().is_none().then_some(one)
        });
        for v in &mut scale {
            *v = Self::rounded(*v, places)?;
        }
        Ok(Self {
            region,
            translation,
            scale,
        })
    }
}

/// Compare a recorded set of unit weights with the current measurements.
/// Relative tolerance alone keeps zero strictly pinned.
pub fn weight_witness(pairs: &[[f64; 2]], relative: f64) -> Result<Vec<f64>, String> {
    if !relative.is_finite() || !(0.0..1.0).contains(&relative) {
        return Err("Invalid relative tolerance".into());
    }
    pairs
        .iter()
        .map(|&[current, saved]| {
            if !(0.0..=1.0).contains(&current)
                || !saved.is_finite()
                || (current - saved).abs() > relative * current.max(saved.abs())
            {
                return Err("Inconsistent weight sample".into());
            }
            Ok(current)
        })
        .collect()
}

/// Quantize influence values once, before choosing the positive support.
/// The output retains the original vertex order and exact seed weights.
pub fn positive_weights(
    weights: &[f64],
    seeds: &[usize],
    digits: usize,
) -> Result<Vec<(usize, f64)>, String> {
    if digits > 16 || seeds.iter().any(|&i| weights.get(i) != Some(&1.)) {
        return Err("Invalid influence precision or seed".into());
    }
    let mut support = Vec::new();
    for (i, &weight) in weights.iter().enumerate() {
        if !(0.0..=1.0).contains(&weight) {
            return Err("Invalid influence weight".into());
        }
        if weight == 0. {
            continue;
        }
        let value: f64 = format!("{weight:.digits$}")
            .parse()
            .map_err(|_| "Invalid weight")?;
        if value > 0. {
            support.push((i, value));
        }
    }
    Ok(support)
}

/// Resolve a weighted translation, optionally mirrored across one axis.
/// With a hard mirror, only the perpendicular component uses the weight.
/// With falloff, both halves carry a full weight per vertex.
pub fn weighted_motion(
    delta: Vec3,
    weights: &[f64],
    mirror: Option<(usize, usize)>,
    falloff: bool,
) -> Result<Vec<Vec3>, String> {
    if !delta.is_finite()
        || weights.is_empty()
        || weights.iter().any(|&w| !(0.0..=1.0).contains(&w))
    {
        return Err("invalid influence samples".into());
    }
    if let Some((axis, count)) = mirror {
        if axis >= 3
            || count == 0
            || count > weights.len()
            || weights.len() - count > count
            || (falloff && weights.len() != 2 * count)
        {
            return Err("invalid mirror weight order".into());
        }
    }
    weights
        .iter()
        .enumerate()
        .map(|(i, &weight)| {
            let mut v = if falloff { delta * weight } else { delta }.to_array();
            if let Some((axis, count)) = mirror {
                if !falloff {
                    v[axis] *= weight;
                }
                if i >= count {
                    v[axis] = -v[axis];
                }
            }
            Ok(Vec3::from_array(v))
        })
        .collect()
}

/// Validate the ordered witnesses of a reflected move against a second,
/// independently placed point buffer. Zero weights are seam pins.
pub fn verify_mirror_samples(
    samples: &[Vec3],
    weights: &[f64],
    axis: usize,
    primary: usize,
    plane: f64,
    pair_tolerance: f64,
    seam_tolerance: Option<f64>,
) -> Result<(), String> {
    if samples.len() != weights.len()
        || primary == 0
        || primary > samples.len()
        || !pair_tolerance.is_finite()
        || pair_tolerance <= 0.
        || seam_tolerance.is_some_and(|v| !v.is_finite() || v < 0.)
        || samples.iter().any(|v| !v.is_finite())
        || weights.iter().any(|w| !(0.0..=1.0).contains(w))
    {
        return Err("invalid mirror samples".into());
    }
    let reflected = reflected_points(&samples[..primary], axis, plane)?;
    let mut next = primary;
    for (i, p) in reflected.iter().enumerate() {
        if weights[i] == 0. {
            if (samples[i].to_array()[axis] - plane).abs()
                > seam_tolerance.ok_or("unexpected seam point")?
            {
                return Err("seam point off plane".into());
            }
            continue;
        }
        let target = samples.get(next).ok_or("missing mirror partner")?;
        if weights[i] != weights[next]
            || (*p - *target)
                .to_array()
                .iter()
                .any(|v| v.abs() > pair_tolerance)
        {
            return Err("mirror partner changed".into());
        }
        next += 1;
    }
    if next != samples.len() {
        return Err("unexpected mirror partner".into());
    }
    Ok(())
}

/// Comparison of two ordered point arrays and their directed polygon loops.
/// This is a geometric summary, not proof of persistent vertex identity.
pub struct SurfaceDelta {
    pub same_layout: bool,
    pub unchanged: bool,
    pub translated: bool,
    pub shift: Vec3,
    pub resize: Vec3,
}

/// Compare directed boundaries at grid precision when a source reorders
/// faces, vertex labels or starting corners. Keep duplicate faces distinct.
///
/// ```
/// use sculta_core::{PolyMesh, spatial::surface_delta, math::Vec3};
/// let mut m=PolyMesh::new();
/// m.verts=vec![Vec3::ZERO,Vec3::X,Vec3::Y];
/// m.add_face(vec![0,1,2],0,None);
/// let mut n=m.clone();
/// n.faces[0].verts.rotate_left(1);
/// assert!(surface_delta(&m,&n,1e6,1.1e-6,1e-6).unwrap().unchanged);
/// n.faces[0].verts.reverse();
/// assert!(!surface_delta(&m,&n,1e6,1.1e-6,1e-6).unwrap().unchanged);
/// ```
pub fn surface_delta(
    a: &PolyMesh,
    b: &PolyMesh,
    scale: f64,
    stored: f64,
    tolerance: f64,
) -> Result<SurfaceDelta, String> {
    if ![scale, tolerance].iter().all(|v| v.is_finite() && *v > 0.)
        || !stored.is_finite()
        || stored < 0.
    {
        return Err("invalid comparison thresholds".into());
    }
    let measure = |mesh: &PolyMesh| -> Result<Envelope, String> {
        if mesh.faces.is_empty() {
            return Err("expected polygon boundaries".into());
        }
        if mesh
            .faces
            .iter()
            .any(|f| f.verts.len() < 3 || f.verts.iter().any(|&v| v >= mesh.verts.len()))
        {
            return Err("invalid polygon reference".into());
        }
        Envelope::measure(mesh.verts.iter().copied())
    };
    let p = measure(a)?;
    let q = measure(b)?;
    let shift = q.center - p.center;
    let resize = q.size - p.size;
    if !shift.is_finite() || !resize.is_finite() {
        return Err("delta overflow".into());
    }
    let same_layout = a.verts.len() == b.verts.len()
        && a.faces
            .iter()
            .map(|f| &f.verts)
            .eq(b.faces.iter().map(|f| &f.verts));
    let residual = |offset: Vec3| {
        a.verts
            .iter()
            .zip(&b.verts)
            .flat_map(|(&p, &q)| (q - p - offset).to_array())
            .map(f64::abs)
            .fold(0., f64::max)
    };
    let boundaries = |mesh: &PolyMesh| -> Result<Vec<Vec<_>>, String> {
        let keys = mesh
            .verts
            .iter()
            .map(|&v| grid_cell(v, scale).map(crate::import::exact_position_key))
            .collect::<Result<Vec<_>, _>>()?;
        let mut rows = Vec::with_capacity(mesh.faces.len());
        for f in &mesh.faces {
            let mut row = f.verts.iter().map(|&i| keys[i]).collect::<Vec<_>>();
            // Several corners can fall in the same grid cell.
            canonical_start(&mut row);
            rows.push(row);
        }
        rows.sort_unstable();
        Ok(rows)
    };
    let unchanged = (same_layout && residual(Vec3::ZERO) <= stored)
        || (a.faces.len() == b.faces.len() && boundaries(a)? == boundaries(b)?);
    let translated = !unchanged
        && same_layout
        && shift.to_array().iter().any(|x| x.abs() > tolerance)
        && residual(shift) < tolerance;
    Ok(SurfaceDelta {
        same_layout,
        unchanged,
        translated,
        shift,
        resize,
    })
}

/// Reflect an ordered set without changing its indexing.
pub fn reflected_points(points: &[Vec3], axis: usize, plane: f64) -> Result<Vec<Vec3>, String> {
    if axis >= 3 || !plane.is_finite() {
        return Err("invalid mirror plane".into());
    }
    points
        .iter()
        .map(|p| {
            let mut xyz = p.to_array();
            xyz[axis] = 2. * plane - xyz[axis];
            let q = Vec3::from_array(xyz);
            if !q.is_finite() {
                return Err("non-finite reflection".into());
            }
            Ok(q)
        })
        .collect()
}

/// Count unmatched directed polygons after reflection using temporary grid labels.
/// Each side supplies local point indices. Cyclic rotations match. Duplicates
/// consume one partner each, including rings with coincident samples.
///
/// ```
/// use sculta_core::{spatial::mirror_ring_difference,math::Vec3};
/// let a=[Vec3::ZERO,Vec3::X,Vec3::Y];
/// let b=[Vec3::Y,Vec3::ZERO,-Vec3::X];
/// let f=&[0,1,2][..];
/// assert_eq!(mirror_ring_difference((&a,[f,f]),(&b,[&[1,0,2][..]]),0,0.,1.,||false).unwrap(),[1,0]);
/// ```
pub fn mirror_ring_difference<'a, 'b>(
    left: (&[Vec3], impl IntoIterator<Item = &'a [usize]>),
    right: (&[Vec3], impl IntoIterator<Item = &'b [usize]>),
    axis: usize,
    plane: f64,
    scale: f64,
    mut stop: impl FnMut() -> bool,
) -> Result<[usize; 2], String> {
    let mut points = reflected_points(left.0, axis, plane)?;
    points.extend_from_slice(right.0);
    let labels = grid_labels(&points, scale)?;
    let (a, b) = labels.split_at(left.0.len());
    let mut counts = std::collections::HashMap::<Vec<usize>, isize>::new();
    let mut visit = |i: usize, face: &[usize], ids: &[usize], flip: bool| -> Result<(), String> {
        if i % 1024 == 0 && stop() {
            return Err("cancelled".into());
        }
        if face.len() < 3 {
            return Err("short ring".into());
        }
        let mut row = Vec::with_capacity(face.len());
        for &v in face {
            row.push(*ids.get(v).ok_or("invalid ring vertex")?);
        }
        if flip {
            row.reverse();
        }
        canonical_start(&mut row);
        *counts.entry(row).or_default() += if flip { 1 } else { -1 };
        Ok(())
    };
    for (i, f) in left.1.into_iter().enumerate() {
        visit(i, f, a, true)?;
    }
    for (i, f) in right.1.into_iter().enumerate() {
        visit(i, f, b, false)?;
    }
    let mut diff = [0, 0];
    for count in counts.into_values() {
        diff[usize::from(count < 0)] += count.unsigned_abs();
    }
    Ok(diff)
}

/// Measure whether multiple point sets have undergone a common translation.
/// The first pair sets the centroid displacement. Compare each set in Z/Y/X
/// order so vertex renumbering alone has no effect. Returns None on count
/// changes. This is a conservative test when nearly equal rows cross in sort order.
///
/// ```
/// use sculta_core::{spatial::translation_residual,math::Vec3};
/// let a=[Vec3::ZERO,Vec3::Y];
/// let b=[Vec3::Y+Vec3::X,Vec3::X];
/// let result=translation_residual(&[(&a,&b)]).unwrap();
/// assert_eq!(result,Some((Vec3::X,0.)));
/// ```
pub fn translation_residual(pairs: &[(&[Vec3], &[Vec3])]) -> Result<Option<(Vec3, f64)>, String> {
    let &(a, b) = pairs.first().ok_or("missing point pairs")?;
    for &(source, target) in pairs {
        if source.is_empty()
            || target.is_empty()
            || source.iter().chain(target).any(|p| !p.is_finite())
        {
            return Err("invalid point sets".into());
        }
    }
    if pairs.iter().any(|(s, t)| s.len() != t.len()) {
        return Ok(None);
    }
    let centroid = |s: &[Vec3]| s.iter().copied().fold(Vec3::ZERO, |a, b| a + b) / (s.len() as f64);
    let delta = centroid(b) - centroid(a);
    if !delta.is_finite() {
        return Err("translation overflow".into());
    }

    let mut max_error = 0f64;
    for &(source, target) in pairs {
        for (p, q) in sorted_zyx(source).into_iter().zip(sorted_zyx(target)) {
            let residual = p + delta - q;
            if !residual.is_finite() {
                return Err("residual overflow".into());
            }
            for d in residual.to_array() {
                max_error = max_error.max(d.abs());
            }
        }
    }
    Ok(Some((delta, max_error)))
}

fn sorted_zyx(points: &[Vec3]) -> Vec<Vec3> {
    let mut v = points.to_vec();
    v.sort_unstable_by(|a, b| [a.z, a.y, a.x].partial_cmp(&[b.z, b.y, b.x]).unwrap());
    v
}

/// Estimate an axis-aligned reflection plane from off-plane samples.
/// Start halfway between box centers, then take the median midpoint of
/// nearest pairs within four tolerances. Require support from at least
/// half the sampled points. Tolerance is [fraction of longest span, minimum, maximum]. This is directional and assumes aligned axes.
///
/// ```
/// use sculta_core::{spatial::mirror_plane, math::Vec3};
/// let a=[Vec3::ZERO,Vec3::Y];
/// let b=[Vec3::X*4.,Vec3::X*4.+Vec3::Y];
/// let (plane,_) = mirror_plane(&a,&b,0,[0.001,0.01,0.1],64,||false).unwrap().unwrap();
/// assert_eq!(plane,2.);
/// ```
pub fn mirror_plane(
    left: &[Vec3],
    right: &[Vec3],
    axis: usize,
    tolerance: [f64; 3],
    budget: usize,
    mut stop: impl FnMut() -> bool,
) -> Result<Option<(f64, f64)>, String> {
    let [fraction, min, max] = tolerance;
    if left.is_empty()
        || right.is_empty()
        || axis >= 3
        || budget == 0
        || tolerance.iter().any(|&v| !v.is_finite() || v < 0.)
        || min > max
    {
        return Err("invalid mirror sampling".into());
    }
    let a = Envelope::measure(left.iter().copied())?;
    let b = Envelope::measure(right.iter().copied())?;
    let coord = |p: Vec3| p.to_array()[axis];
    let center = coord(a.center) * 0.5 + coord(b.center) * 0.5;
    let tol = (fraction * a.longest.max(b.longest)).clamp(min, max);
    let sample: Vec<_> = sorted_zyx(left)
        .into_iter()
        .step_by(left.len().div_ceil(budget))
        .filter(|&p| (coord(p) - center).abs() > tol)
        .collect();
    if sample.is_empty() {
        return Ok(None);
    }
    let reflected = reflected_points(&sample, axis, center)?;
    let mut planes = Vec::new();
    for (src, query) in sample.chunks(32).zip(reflected.chunks(32)) {
        if stop() {
            return Err("cancelled".into());
        }
        for (&p, (j, d2)) in src.iter().zip(nearest_points(query, right)?) {
            if d2.sqrt() <= 4. * tol {
                planes.push(coord(p) * 0.5 + coord(right[j]) * 0.5);
            }
        }
    }
    if planes.len() * 2 < sample.len() {
        return Ok(None);
    }
    planes.sort_unstable_by(f64::total_cmp);
    let plane = planes[(planes.len() - 1) / 2] * 0.5 + planes[planes.len() / 2] * 0.5;
    Ok(Some((plane, tol)))
}

impl Envelope {
    /// Convert measurements to this box's local fractions. A positive floor
    /// keeps thin axes usable. With clamping disabled points may lie outside.
    ///
    /// ```
    /// use sculta_core::{spatial::Envelope,math::Vec3};
    /// let e=Envelope::measure([Vec3::ZERO,Vec3::X*2.]).unwrap();
    /// let p=e.unit_points(&[Vec3::X,Vec3::X*4.],1e-9,true).unwrap();
    /// assert_eq!(p,[Vec3::X*0.5,Vec3::X]);
    /// ```
    pub fn unit_points(
        &self,
        points: &[Vec3],
        floor: f64,
        clamp: bool,
    ) -> Result<Vec<Vec3>, String> {
        if !floor.is_finite() || floor <= 0. {
            return Err("invalid axis floor".into());
        }
        let widths = self.size.to_array().map(|d| d.max(floor));
        points
            .iter()
            .map(|&p| {
                let delta = (p - self.bounds.min).to_array();
                let mut row = std::array::from_fn(|i| delta[i] / widths[i]);
                if !row.iter().all(|v| v.is_finite()) {
                    return Err("nonfinite local coordinate".into());
                }
                if clamp {
                    row = row.map(|v| v.clamp(0., 1.));
                }
                Ok(Vec3::from_array(row))
            })
            .collect()
    }

    /// Strict volume coordinates require all three extents to reach the given minimum.
    pub fn volume_points(&self, points: &[Vec3], minimum: f64) -> Result<Vec<Vec3>, String> {
        if self.shortest < minimum {
            return Err("insufficient volume extent".into());
        }
        self.unit_points(points, minimum, false)
    }

    /// Local box for the sample bounds, padded in model units before conversion.
    pub fn unit_region(&self, points: &[Vec3], floor: f64, padding: f64) -> Result<Aabb, String> {
        if !padding.is_finite() || padding < 0. {
            return Err("invalid region padding".into());
        }
        let bounds = Self::measure(points.iter().copied())?.bounds;
        let pad = Vec3::new(padding, padding, padding);
        let ends = self.unit_points(&[bounds.min - pad, bounds.max + pad], floor, false)?;
        Ok(Aabb {
            min: ends[0],
            max: ends[1],
        })
    }
}

/// Inclusive union mask for points and boxes in a common frame.
/// Margin is expressed in the same units as the points.
pub fn region_mask(points: &[Vec3], boxes: &[Aabb], margin: f64) -> Result<Vec<bool>, String> {
    if !margin.is_finite()
        || margin < 0.
        || boxes
            .iter()
            .any(|b| !b.is_valid() || !b.min.is_finite() || !b.max.is_finite())
    {
        return Err("invalid region".into());
    }
    points
        .iter()
        .map(|&p| {
            if !p.is_finite() {
                return Err("nonfinite sample".into());
            }
            let sample = Aabb { min: p, max: p };
            Ok(boxes.iter().any(|b| sample.overlaps(b, margin)))
        })
        .collect()
}

fn grid_cell(point: Vec3, scale: f64) -> Result<Vec3, String> {
    let scaled = point * scale;
    if !scaled.is_finite() {
        return Err("Non-finite grid coordinate".into());
    }
    Ok(Vec3::new(
        scaled.x.round_ties_even(),
        scaled.y.round_ties_even(),
        scaled.z.round_ties_even(),
    ))
}

/// Bounds of snapped corners on polygons present in only one of two sets.
/// Compare unordered corner multisets, ignoring vertex numbering, winding
/// and repeated copies of the same polygon. This is a geometric change
/// region, not a certificate of topology or matching attributes.
pub fn changed_face_bounds(
    before: (&[Vec3], &[Vec<usize>]),
    after: (&[Vec3], &[Vec<usize>]),
    scale: f64,
) -> Result<Option<Aabb>, String> {
    if !scale.is_finite() || scale <= 0. {
        return Err("invalid face grid".into());
    }
    let mut groups = std::collections::HashMap::new();
    for (side, (points, faces)) in [(1u8, before), (2, after)] {
        let cells = points
            .iter()
            .map(|&p| grid_cell(p, scale))
            .collect::<Result<Vec<_>, _>>()?;
        for row in faces {
            if row.len() < 3 {
                return Err("incomplete polygon".into());
            }
            let mut key = Vec::with_capacity(row.len());
            let mut bounds = Aabb::empty();
            for &id in row {
                let &cell = cells.get(id).ok_or("missing polygon corner")?;
                let p = cell / scale;
                if !p.is_finite() {
                    return Err("cell position overflow".into());
                }
                key.push(crate::import::exact_position_key(cell));
                bounds.include(p);
            }
            key.sort_unstable();
            groups.entry(key).or_insert((0u8, bounds)).0 |= side;
        }
    }
    let mut result = Aabb::empty();
    for (mask, bounds) in groups.into_values() {
        if mask != 3 {
            result.include(bounds.min);
            result.include(bounds.max);
        }
    }
    Ok(result.is_valid().then_some(result))
}

/// Sample occupied cells unique to each set, sorted by XYZ in caller units.
/// Returns [added, removed]. Reordering or duplicating a vertex is immaterial.
/// Sampling uses a fixed stride per direction to bound downstream queries.
///
/// ```
/// use sculta_core::{spatial::grid_changes,math::Vec3};
/// let a=[Vec3::X,Vec3::ZERO,Vec3::X];
/// let b=[Vec3::Y,Vec3::X];
/// let [added,removed]=grid_changes(&a,&b,1000.,8).unwrap();
/// assert_eq!(added,[Vec3::Y]);
/// assert_eq!(removed,[Vec3::ZERO]);
/// ```
pub fn grid_changes(
    before: &[Vec3],
    after: &[Vec3],
    scale: f64,
    budget: usize,
) -> Result<[Vec<Vec3>; 2], String> {
    if !scale.is_finite() || scale <= 0. || budget == 0 {
        return Err("invalid sample grid".into());
    }
    let occupied = |rows: &[Vec3]| -> Result<_, String> {
        let mut out = std::collections::HashMap::new();
        for &p in rows {
            let c = grid_cell(p, scale)?;
            let value = c / scale;
            if !value.is_finite() {
                return Err("cell position overflow".into());
            }
            out.insert(crate::import::exact_position_key(c), value);
        }
        Ok(out)
    };
    let a = occupied(before)?;
    let b = occupied(after)?;
    let mut result = [Vec::new(), Vec::new()];
    for (out, (current, other)) in result.iter_mut().zip([(&b, &a), (&a, &b)]) {
        for (id, &p) in current {
            if !other.contains_key(id) {
                out.push(p);
            }
        }
        out.sort_unstable_by(|a, b| a.to_array().partial_cmp(&b.to_array()).unwrap());
        let stride = out.len().div_ceil(budget).max(1);
        if stride > 1 {
            *out = out.iter().copied().step_by(stride).collect();
        }
    }
    Ok(result)
}

/// Nearest points beyond a minimum distance in descending order of displacement.
/// A finite limit breaks equal-distance ties by original sample index.
/// Pass None to retain all samples in input order.
pub fn displacement_rows(
    source: &[Vec3],
    target: &[Vec3],
    limit: Option<(usize, f64)>,
    mut stop: impl FnMut() -> bool,
) -> Result<Vec<(usize, usize, f64)>, String> {
    let mut rows = Vec::new();
    for (i, batch) in source.chunks(32).enumerate() {
        if stop() {
            return Err("cancelled".into());
        }
        for (j, (nearest, d2)) in nearest_points(batch, target)?.into_iter().enumerate() {
            rows.push((i * 32 + j, nearest, d2.sqrt()));
        }
    }
    if let Some((count, min)) = limit {
        if !min.is_finite() || min < 0. {
            return Err("invalid distance floor".into());
        }
        rows.retain(|row| row.2 > min);
        rows.sort_by(|a, b| b.2.total_cmp(&a.2));
        rows.truncate(count);
    }
    Ok(rows)
}

/// Candidate for directional comparison in one fixed axis frame.
/// The first two values are the sampled and original axis coordinates.
/// Distances use the same units. Set partner travel to zero for a
/// forward query. Reverse queries only track stationary partners.
#[derive(Clone, Copy, Debug)]
pub struct MirrorWitness {
    pub sample: f64,
    pub origin: f64,
    pub travel: f64,
    pub partner_travel: f64,
    pub before: f64,
    pub after: f64,
}

impl MirrorWitness {
    /// Return the strongest new off-plane mismatch, preferring the first tie.
    /// Require an initially matched partner within four tolerances. The
    /// increase must exceed both the original distance and the tolerance.
    /// The final two fields report positive side and at least triple increase.
    ///
    /// ```
    /// use sculta_core::spatial::MirrorWitness;
    /// let a=MirrorWitness{sample:2.,origin:1.,travel:1.,partner_travel:0.,before:0.,after:1.};
    /// let b=MirrorWitness{partner_travel:2.,..a};
    /// assert_eq!(MirrorWitness::strongest([(0,b),(1,a)],0.,0.25).unwrap(),Some((1,1.,true,true)));
    /// ```
    pub fn strongest(
        rows: impl IntoIterator<Item = (usize, Self)>,
        plane: f64,
        tolerance: f64,
    ) -> Result<Option<(usize, f64, bool, bool)>, String> {
        if !plane.is_finite() || !tolerance.is_finite() || tolerance < 0. {
            return Err("invalid mirror tolerance".into());
        }
        let mut best = None;
        let mut maximum = 0.;
        for (i, row) in rows {
            if !row.sample.is_finite()
                || !row.origin.is_finite()
                || [row.travel, row.partner_travel, row.before, row.after]
                    .iter()
                    .any(|&v| !v.is_finite() || v < 0.)
            {
                return Err("invalid witness measurement".into());
            }
            let increase = row.after - row.before;
            let threshold = tolerance.max(row.before);
            if row.travel > tolerance
                && row.partner_travel <= tolerance
                && row.before <= 4. * tolerance
                && increase > threshold
                && (row.origin - plane).abs() > tolerance
                && increase > maximum
            {
                maximum = increase;
                best = Some((i, increase, row.sample > plane, increase >= 3. * threshold));
            }
        }
        Ok(best)
    }
}

/// Reorder and sign-flip point components without arithmetic on other axes.
/// One-based source axes, e.g. [1,3,-2] maps (x,y,z) to (x,z,-y).
/// Unlike a rotation matrix this preserves signed zero for bitwise replay.
/// Reflections are allowed. The caller owns polygon winding.
///
/// ```
/// use sculta_core::{spatial::signed_axes, math::Vec3};
/// let a = signed_axes(&[Vec3::X], [1,3,-2]).unwrap();
/// assert_eq!(a[0].z.to_bits(),(-0.0_f64).to_bits());
/// let b = signed_axes(&a, [1,-3,2]).unwrap();
/// assert_eq!(b[0].y.to_bits(),0.0_f64.to_bits());
/// ```
pub fn signed_axes(points: &[Vec3], axes: [i8; 3]) -> Result<Vec<Vec3>, String> {
    let map = axis_permutation(axes)?;
    if points.iter().any(|p| !p.is_finite()) {
        return Err("invalid axis input".into());
    }
    Ok(points.iter().map(|p| Vec3::from_array(map(p.to_array()))).collect())
}

fn axis_permutation(axes: [i8; 3]) -> Result<impl Fn([f64; 3]) -> [f64; 3], String> {
    let mut ids = axes.map(i8::unsigned_abs);
    ids.sort_unstable();
    if ids != [1, 2, 3] {
        return Err("expected signed permutation of XYZ".into());
    }
    Ok(move |source: [f64; 3]| {
        axes.map(|axis| {
            let v = source[usize::from(axis.unsigned_abs()) - 1];
            if axis < 0 { -v } else { v }
        })
    })
}

/// Fill an existing buffer after validating every input row.
pub fn signed_axes_into(
    points: &[[f64; 3]],
    axes: [i8; 3],
    output: &mut [[f64; 3]],
) -> Result<(), String> {
    let map = axis_permutation(axes)?;
    if points.len() != output.len() || points.iter().flatten().any(|v| !v.is_finite()) {
        return Err("invalid axis input".into());
    }
    for (row, &point) in output.iter_mut().zip(points) {
        *row = map(point);
    }
    Ok(())
}

/// Translate an import seed before the worker welds equal positions.
/// Signed zero must compare equal, just as in the native importer.
pub fn exchange_seed(points: &[[f64; 3]], pivot: Vec3) -> Result<Vec<Vec3>, String> {
    let mut keys = std::collections::HashSet::with_capacity(points.len());
    points.iter().map(|&p| {
        let placed = Vec3::from_array(p) + pivot;
        if !placed.is_finite() || !keys.insert(crate::import::exact_position_key(placed)) {
            return Err("unrepresentable or coincident control points".into());
        }
        Ok(placed)
    }).collect()
}

impl Envelope {
    /// Recover fractions from actual placed samples. On a collapsed axis
    /// inspect the original local offsets: rounding the placed positions can
    /// hide a nonzero offset. With no offsets, validate saved fractions.
    pub fn exchange_pivot(&self, value: Vec3, local: Option<&[[f64; 3]]>) -> Result<Vec3, String> {
        let mut result = value.to_array();
        let delta = (value - self.bounds.min).to_array();
        for (i, span) in self.size.to_array().into_iter().enumerate() {
            if span == 0. {
                if local.map_or(result[i] != 0., |rows| rows.iter().any(|p| p[i] != 0.)) {
                    return Err("ambiguous planar pivot".into());
                }
                if local.is_some() {
                    result[i] = 0.;
                }
            } else if local.is_some() {
                result[i] = delta[i] / span;
            }
        }
        let pivot = Vec3::from_array(result);
        if !value.is_finite() || !pivot.is_finite() {
            return Err("invalid pivot".into());
        }
        Ok(pivot)
    }
}

fn oriented_fraction(local: Vec3, axes: [i8; 3]) -> Result<Vec3, String> {
    let mut fractions = signed_axes(&[local], axes)?[0].to_array();
    for (f, axis) in fractions.iter_mut().zip(axes) {
        if axis < 0 {
            *f += 1.;
        }
    }
    Ok(Vec3::from_array(fractions))
}

impl Envelope {
    /// Recover the local coordinates accepted by oriented_anchor. A fixed
    /// axis can retain its one representable position. Other axes permit
    /// extrapolation. Check the actual round trip before returning a result.
    ///
    /// ```
    /// use sculta_core::{spatial::Envelope, math::Vec3};
    /// let e=Envelope::measure([Vec3::ZERO,Vec3::X*2.]).unwrap();
    /// let f=e.local_anchor(Vec3::X*3.,[-1,2,3],0.).unwrap();
    /// assert_eq!(f,Vec3::X * -0.5);
    /// assert_eq!(e.oriented_anchor(f,[-1,2,3],None).unwrap(),Vec3::X*3.);
    /// assert!(e.local_anchor(Vec3::Y,[1,2,3],0.).is_err());
    /// ```
    pub fn local_anchor(&self, point: Vec3, axes: [i8; 3], epsilon: f64) -> Result<Vec3, String> {
        if !epsilon.is_finite() || epsilon < 0. || !point.is_finite() {
            return Err("invalid anchor tolerance or point".into());
        }
        let mut floor = 1.0_f64;
        for (i, d) in self.size.to_array().into_iter().enumerate() {
            if d == 0. {
                if point.to_array()[i] != self.bounds.min.to_array()[i] {
                    return Err("anchor off the fixed plane".into());
                }
            } else {
                floor = floor.min(d);
            }
        }
        let normalized = self.unit_points(&[point], floor, false)?[0];
        let mut inverse = [0; 3];
        signed_axes(&[], axes)?;
        for (i, axis) in axes.into_iter().enumerate() {
            inverse[usize::from(axis.unsigned_abs()) - 1] = (i as i8 + 1) * axis.signum();
        }
        let local = oriented_fraction(normalized, inverse)?;
        self.verify_anchor(local, axes, point, epsilon)?;
        Ok(local)
    }

    /// A separate f32 origin and local buffer must retain distinct world
    /// positions. Coincident input corners may still share a coordinate.
    pub fn check_relative_storage(
        points: &[Vec3],
        origin: Vec3,
        tolerance: f32,
    ) -> Result<(), String> {
        use crate::quad_ring::{PackedMotion, verify_packed_motion};
        let base = origin.to_array().map(|x| x as f32);
        let mut donors = std::collections::HashMap::new();
        let mut source = Vec::with_capacity(points.len());
        let mut stored = Vec::with_capacity(points.len());
        for &p in points {
            let local = (p - origin).to_array().map(|x| x as f32);
            let world: [f32; 3] = std::array::from_fn(|i| base[i] + local[i]);
            let key = world.map(|x| if x == 0. { 0 } else { x.to_bits() });
            if *donors.entry(key).or_insert(p) != p {
                return Err("positions merge under relative storage".into());
            }
            source.push(p.to_array().map(|x| x as f32));
            stored.push(world);
        }
        let count = u32::try_from(points.len()).map_err(|_| "too many positions")?;
        let ids = (0..count).collect::<Vec<_>>();
        verify_packed_motion(&source, &stored, &ids, PackedMotion::Fixed, tolerance)
    }

    /// Persist a new pivot only for a volume and a measurable change.
    pub fn changed_anchor(
        &self,
        point: Vec3,
        previous: Option<Vec3>,
        minimum: f64,
        epsilon: f64,
    ) -> Result<Vec3, String> {
        if self.shortest <= minimum || minimum < 0. || !minimum.is_finite() {
            return Err("expected a three-dimensional part".into());
        }
        let local = self.local_anchor(point, [1, 2, 3], epsilon)?;
        if let Some(old) = previous {
            let change = (local - old).to_array();
            if !old.is_finite() {
                return Err("invalid previous anchor".into());
            }
            if change
                .iter()
                .zip(self.size.to_array())
                .all(|(&c, d)| (c * d).abs() <= minimum)
            {
                return Err("the part already uses this pivot".into());
            }
        }
        Ok(local)
    }

    pub fn verify_anchor(
        &self,
        local: Vec3,
        axes: [i8; 3],
        point: Vec3,
        epsilon: f64,
    ) -> Result<(), String> {
        let delta = self.oriented_anchor(local, axes, None)? - point;
        if !epsilon.is_finite()
            || epsilon < 0.
            || !delta.is_finite()
            || delta.to_array().iter().any(|v| v.abs() > epsilon)
        {
            return Err("anchor does not resolve to requested position".into());
        }
        Ok(())
    }
    /// Re-express a unit-box coordinate in a signed axis frame.
    /// A negative axis maps t to 1-t, retaining the zero-to-one domain.
    pub fn oriented_anchor(
        &self,
        local: Vec3,
        axes: [i8; 3],
        flat: Option<Vec3>,
    ) -> Result<Vec3, String> {
        self.point_at(oriented_fraction(local, axes)?, flat)
    }
    /// Resolve a fractional anchor, optionally retaining an existing coordinate
    /// on each zero-width axis. Fractions outside [0,1] extrapolate.
    pub fn point_at(&self, fractions: Vec3, flat: Option<Vec3>) -> Result<Vec3, String> {
        if !fractions.is_finite() || flat.is_some_and(|p| !p.is_finite()) {
            return Err("invalid anchor".into());
        }
        let p = Vec3::from_array(std::array::from_fn(|i| {
            let extent = self.size.to_array()[i];
            if extent == 0. {
                if let Some(previous) = flat {
                    return previous.to_array()[i];
                }
            }
            self.bounds.min.to_array()[i] + extent * fractions.to_array()[i]
        }));
        if !p.is_finite() {
            return Err("anchor overflow".into());
        }
        Ok(p)
    }
}

/// Ordered polygon frame, with Z along the area vector and X along the
/// first edge projected into the face plane. Origin is the vertex mean.
pub struct FaceAnchor {
    pub origin: Vec3,
    pub basis: [[f64; 3]; 3],
}

impl FaceAnchor {
    /// ```
    /// use sculta_core::{spatial::FaceAnchor,math::Vec3,mesh::PolyMesh};
    /// let mut mesh=PolyMesh::new();
    /// mesh.verts=vec![Vec3::ZERO,Vec3::X,Vec3::X+Vec3::Y,Vec3::Y];
    /// mesh.add_face([0,1,2,3],0,None);
    /// let face=FaceAnchor::measure(&mesh,0,1e-10).unwrap();
    /// assert_eq!(face.position(Vec3::Z).unwrap(), Vec3::new(0.5,0.5,1.));
    /// ```
    pub fn measure(
        mesh: &crate::mesh::PolyMesh,
        index: usize,
        minimum: f64,
    ) -> Result<Self, String> {
        let row = &mesh.faces.get(index).ok_or("missing polygon")?.verts;
        if !minimum.is_finite()
            || minimum <= 0.
            || row.len() < 3
            || row.iter().any(|&v| v >= mesh.verts.len())
        {
            return Err("invalid polygon frame".into());
        }
        let unit = |v: Vec3| -> Result<Vec3, String> {
            let length = v.len();
            if !length.is_finite() || length < minimum {
                return Err("degenerate polygon frame".into());
            }
            Ok(v / length)
        };
        let area =
            crate::boundary::polygon_vector(row.iter().map(|&v| mesh.verts[v].to_array()), true);
        let z = unit(Vec3::from_array(area))?;
        let y = unit(z.cross(mesh.verts[row[1]] - mesh.verts[row[0]]))?;
        let x = y.cross(z);
        let basis = std::array::from_fn(|i| [x.to_array()[i], y.to_array()[i], z.to_array()[i]]);
        let origin = mesh.face_centroid(index);
        if !origin.is_finite() {
            return Err("invalid face center".into());
        }
        Ok(Self { origin, basis })
    }
    pub fn position(&self, local: Vec3) -> Result<Vec3, String> {
        let point = crate::quad_ring::PointFrame::new(self.origin, self.basis)?.placed_point(local);
        if !point.is_finite() {
            return Err("nonfinite anchor".into());
        }
        Ok(point)
    }
    /// Clamp to the host bounds then pick the nearest vertex-mean face center.
    /// Ties prefer the first input face. This is not a surface projection.
    pub fn nearest(mesh: &crate::mesh::PolyMesh, point: Vec3, floor: f64) -> Result<usize, String> {
        let bounds = Envelope::measure(mesh.verts.iter().copied())?;
        let local = bounds.unit_points(&[point], floor, true)?[0];
        let target = bounds.point_at(local, None)?;
        let mut centers = Vec::with_capacity(mesh.faces.len());
        for (i, f) in mesh.faces.iter().enumerate() {
            if f.verts.len() < 3 || f.verts.iter().any(|&v| v >= mesh.verts.len()) {
                return Err("invalid polygon".into());
            }
            centers.push(mesh.face_centroid(i));
        }
        Ok(nearest_points(&[target], &centers)?[0].0)
    }
}

/// Evidence for an ordered face after an edit on another part of the mesh.
#[derive(Debug, PartialEq)]
pub enum FaceSupport {
    Missing,
    Retained(usize),
    Expanded { face: usize, local: Vec3 },
}

// Count independent directions above a length tolerance. Orthogonalize
// coordinate columns directly so thin features survive without squaring
// the condition number in a covariance matrix.
fn spans_plane(points: &[Vec3], tolerance: f64) -> Result<bool, String> {
    if points.len() < 3 {
        return Ok(false);
    }
    let mut rows: Vec<_> = points.iter().map(|&p| (p - points[0]).to_array()).collect();
    let (_, lengths) = orthogonal_columns(&mut rows)?;
    Ok(lengths.into_iter().filter(|&v| v > tolerance).count() >= 2)
}

fn orthogonal_columns(rows: &mut [[f64; 3]]) -> Result<([[f64; 3]; 3], [f64; 3]), String> {
    let mut axes = AnchorMotion::IDENTITY;
    for _ in 0..24 {
        let mut converged = true;
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            let (mut a, mut b, mut c) = (0., 0., 0.);
            for row in rows.iter() {
                a += row[i] * row[i];
                b += row[j] * row[j];
                c += row[i] * row[j];
            }
            if !(a + b).is_finite() {
                return Err("invalid support extent".into());
            }
            if c.abs() <= f64::EPSILON * 8. * a.sqrt() * b.sqrt() {
                continue;
            }
            let diff = (b - a) * 0.5;
            let t = c / (diff + diff.hypot(c).copysign(diff));
            let cos = 1. / t.hypot(1.);
            let sin = t * cos;
            for row in rows.iter_mut().chain(&mut axes) {
                let (u, v) = (row[i], row[j]);
                row[i] = u * cos - v * sin;
                row[j] = u * sin + v * cos;
            }
            converged = false;
        }
        if converged {
            let lengths = std::array::from_fn(|i| rows.iter().map(|r| r[i] * r[i]).sum::<f64>().sqrt());
            return Ok((axes, lengths));
        }
    }
    Err("unstable support rank".into())
}

impl FaceAnchor {
    /// Preserve an exact directed loop even if the first corner has changed.
    /// For an expanded support require three surviving noncollinear corners,
    /// compatible normals and containment of the projected anchor. Ambiguous
    /// matches are errors. No nearest-face fallback is performed.
    ///
    /// ```
    /// use sculta_core::{spatial::{FaceAnchor,FaceSupport},math::Vec3,mesh::PolyMesh};
    /// let mut m=PolyMesh::new();
    /// m.verts=vec![Vec3::ZERO,Vec3::X,Vec3::X+Vec3::Y,Vec3::Y];
    /// m.add_face([1,2,3,0],0,None);
    /// let p=Vec3::new(0.75,0.25,0.);
    /// let found=FaceAnchor::support(&m,&m.verts[..3],p,1e-6,0.99,1e-10).unwrap();
    /// assert!(matches!(found,FaceSupport::Expanded{face:0,..}));
    /// ```
    pub fn support(
        mesh: &crate::mesh::PolyMesh,
        original: &[Vec3],
        pivot: Vec3,
        tolerance: f64,
        alignment: f64,
        minimum: f64,
    ) -> Result<FaceSupport, String> {
        use crate::quad_ring::PointFrame;
        if original.len() < 3
            || !pivot.is_finite()
            || !(0. ..=1.).contains(&alignment)
            || !minimum.is_finite()
            || minimum <= 0.
            || !tolerance.is_finite()
            || tolerance < 0.
            || !mesh.verts.iter().chain(original).all(|p| p.is_finite())
            || mesh
                .faces
                .iter()
                .any(|f| f.verts.len() < 3 || f.verts.iter().any(|&v| v >= mesh.verts.len()))
        {
            return Err("invalid support query".into());
        }
        let mut starts = mesh
            .verts
            .iter()
            .enumerate()
            .filter(|(_, p)| **p == original[0]);
        if let Some((first, _)) = starts.next() {
            if starts.next().is_none() {
                let mut retained = None;
                for (i, f) in mesh.faces.iter().enumerate() {
                    if f.verts.len() != original.len() {
                        continue;
                    }
                    let Some(k) = f.verts.iter().position(|&id| id == first) else {
                        continue;
                    };
                    if f.verts
                        .iter()
                        .cycle()
                        .skip(k)
                        .zip(original)
                        .all(|(&id, &p)| mesh.verts[id] == p)
                        && retained.replace(i).is_some()
                    {
                        return Err("ambiguous retained support".into());
                    }
                }
                if let Some(i) = retained {
                    return Ok(FaceSupport::Retained(i));
                }
            }
        }
        let old = Self::from_loop(original, minimum)?;
        let normal = |frame: &Self| Vec3::from_array(frame.basis.map(|row| row[2]));
        let mut result = FaceSupport::Missing;
        for (i, f) in mesh.faces.iter().enumerate() {
            if f.verts.len() <= original.len() {
                continue;
            }
            let points: Vec<_> = f.verts.iter().map(|&v| mesh.verts[v]).collect();
            let shared: Vec<_> = original
                .iter()
                .copied()
                .zip(nearest_points(original, &points)?)
                .filter_map(|(p, (_, d))| (d.sqrt() <= tolerance).then_some(p))
                .collect();
            if !spans_plane(&shared, tolerance)? {
                continue;
            }
            let frame = Self::measure(mesh, i, minimum)?;
            if normal(&old).dot(normal(&frame)) < alignment {
                continue;
            }
            let plane = PointFrame::new(pivot, frame.basis)?;
            let ring: Vec<_> = points
                .iter()
                .map(|&p| {
                    let v = plane.local_point(p);
                    (v.x, v.y)
                })
                .collect();
            if !crate::sketch2d::point_in_loop_2d((0., 0.), &ring) {
                continue;
            }
            if result != FaceSupport::Missing {
                return Err("ambiguous expanded support".into());
            }
            let local = PointFrame::new(frame.origin, frame.basis)?.local_point(pivot);
            if (frame.position(local)? - pivot).len() > tolerance {
                return Err("support moved the anchor".into());
            }
            result = FaceSupport::Expanded { face: i, local };
        }
        Ok(result)
    }
}

impl FaceAnchor {
    fn from_loop(points: &[Vec3], minimum: f64) -> Result<Self, String> {
        if points.len() < 3 {
            return Err("missing support polygon".into());
        }
        let mut mesh = crate::mesh::PolyMesh::new();
        mesh.verts = points.to_vec();
        mesh.add_face(
            (0..points.len()).collect::<smallvec::SmallVec<[usize; 4]>>(),
            0,
            None,
        );
        Self::measure(&mesh, 0, minimum)
    }
}
/// Rigid displacement between two anchor locations. The stored offset
/// is expressed in the new polygon's authored first-edge frame.
pub struct AnchorMotion {
    pub position: Vec3,
    pub offset: Option<Vec3>,
    rotation: [[f64; 3]; 3],
    translation: Vec3,
    distance: f64,
}

impl AnchorMotion {
    const IDENTITY: [[f64; 3]; 3] = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    fn between(
        start: Vec3,
        position: Vec3,
        rotation: [[f64; 3]; 3],
        offset: Option<Vec3>,
    ) -> Result<Self, String> {
        let translation = position - start.mul_mat3(&rotation);
        let distance = (position - start).len();
        if !distance.is_finite() || offset.is_some_and(|p| !p.is_finite()) {
            return Err("invalid anchor displacement".into());
        }
        crate::quad_ring::PointFrame::new(translation, rotation)?;
        Ok(Self {
            position,
            rotation,
            translation,
            distance,
            offset,
        })
    }
    pub fn translation(start: Vec3, end: Vec3) -> Result<Self, String> {
        Self::between(start, end, Self::IDENTITY, None)
    }
    /// Follow the two directed face loops. Supply parent envelopes only
    /// when topology changed and the starting corner needs resolving.
    /// The second tolerance bounds ties in normalized coordinate space.
    ///
    /// ```
    /// use sculta_core::{spatial::AnchorMotion,math::Vec3};
    /// let start=[Vec3::ZERO,Vec3::X,Vec3::Y];
    /// let end=[Vec3::ZERO,Vec3::Y,-Vec3::X];
    /// let motion=AnchorMotion::follow(&start,&end,None,Vec3::ZERO,true,1e-10).unwrap();
    /// let (points,moved)=motion.apply(&[Vec3::X],1e-6).unwrap();
    /// assert!(moved);
    /// assert_eq!(points,[Vec3::Y]);
    /// ```
    pub fn follow(
        before: &[Vec3],
        after: &[Vec3],
        rebind: Option<(&Envelope, &Envelope, f64, f64, f64)>,
        start: Vec3,
        offset: bool,
        minimum: f64,
    ) -> Result<Self, String> {
        use crate::quad_ring::PointFrame;
        let measure = |points: &[Vec3]| FaceAnchor::from_loop(points, minimum);
        let old = measure(before)?;
        let stored = measure(after)?;
        let mut aligned = after.to_vec();
        if let Some((source, target, eps, tie, floor)) = rebind {
            if !eps.is_finite()
                || eps < 0.
                || !tie.is_finite()
                || tie <= 0.
                || !floor.is_finite()
                || floor <= 0.
            {
                return Err("invalid tangent tolerance".into());
            }
            let first = match crate::boundary::CornerField::translated_start(after, before, eps) {
                Some(index) => index,
                None => {
                    let a = source.volume_points(&before[..1], floor)?[0];
                    let points = target.volume_points(after, floor)?;
                    let (i, d) = nearest_points(&[a], &points)?[0];
                    if points
                        .iter()
                        .enumerate()
                        .any(|(j, &p)| i != j && (p - a).len() - d.sqrt() < tie)
                    {
                        return Err("ambiguous mounting tangent".into());
                    }
                    i
                }
            };
            aligned.rotate_left(first);
        }
        let rotated;
        let current = if aligned == after {
            &stored
        } else {
            rotated = measure(&aligned)?;
            &rotated
        };
        let rotation = if before == aligned {
            Self::IDENTITY
        } else {
            let inverse = std::array::from_fn(|i| old.basis.map(|row| row[i]));
            crate::instancing::mat3_mul(&current.basis, &inverse)
        };
        let mut position = current.origin;
        let local = if offset {
            position += (start - old.origin).mul_mat3(&rotation);
            Some(PointFrame::new(stored.origin, stored.basis)?.local_point(position))
        } else {
            None
        };
        Self::between(start, position, rotation, local)
    }

    /// Check every displaced child vertex as well as the anchor. A rotation
    /// about a stationary anchor can still move a distant point.
    pub fn apply(&self, points: &[Vec3], tolerance: f64) -> Result<(Vec<Vec3>, bool), String> {
        if points.is_empty() || !tolerance.is_finite() || tolerance < 0. {
            return Err("invalid displacement samples".into());
        }
        let mut moved = self.distance > tolerance;
        let mut output = Vec::with_capacity(points.len());
        for &p in points {
            let q = p.mul_mat3(&self.rotation) + self.translation;
            if !q.is_finite() {
                return Err("invalid displaced point".into());
            }
            moved |= (q - p).len() > tolerance;
            output.push(q);
        }
        Ok((output, moved))
    }

    pub fn placement(
        &self,
        shift: Vec3,
        axes: Option<[[f64; 3]; 3]>,
    ) -> Result<(Vec3, [[f64; 3]; 3]), String> {
        let origin = shift.mul_mat3(&self.rotation) + self.translation;
        let basis = crate::instancing::mat3_mul(&self.rotation, &axes.unwrap_or(Self::IDENTITY));
        crate::quad_ring::PointFrame::new(origin, basis)?;
        Ok((origin, basis))
    }
}

/// Match corners in authored order. Use this only when both the face
/// sequence and each starting corner are meaningful. A cyclic shift is
/// significant here, unlike a directed face lookup.
pub fn ordered_sources(
    source: &crate::mesh::PolyMesh,
    target: &crate::mesh::PolyMesh,
) -> Option<Vec<usize>> {
    let count = source.verts.len();
    if count == 0 || target.verts.len() != count || source.faces.len() != target.faces.len() {
        return None;
    }
    let mut origin = vec![None; count];
    let mut destination = vec![None; count];
    for (a, b) in source.faces.iter().zip(&target.faces) {
        if a.verts.len() < 3 || a.verts.len() != b.verts.len() {
            return None;
        }
        for (&i, &j) in a.verts.iter().zip(&b.verts) {
            if *origin.get_mut(j)?.get_or_insert(i) != i
                || *destination.get_mut(i)?.get_or_insert(j) != j
            {
                return None;
            }
        }
    }
    origin.into_iter().collect()
}

/// Fit a positive, axis-aligned resize to a complete target-to-source
/// vertex permutation. The absolute allowance is in source units before
/// scaling. The relative allowance covers rounding at both placements.
/// The fit describes the transform only. Keep the actual target points.
///
/// ```
/// use sculta_core::{primitives::make_box,spatial::{ordered_sources,resize_fit},math::Vec3};
/// let a=make_box(2.,4.,6.,1);
/// let mut b=a.clone();
/// b.translate(Vec3::X*2.);
/// let ids=ordered_sources(&a,&b).unwrap();
/// let (_,shift)=resize_fit(&a,&b,&ids,1e-6,2.*f32::EPSILON as f64).unwrap();
/// assert_eq!(shift,Vec3::X*2.);
/// ```
pub fn resize_fit(
    source: &crate::mesh::PolyMesh,
    target: &crate::mesh::PolyMesh,
    ids: &[usize],
    absolute: f64,
    relative: f64,
) -> Option<(Vec3, Vec3)> {
    if ids.len() != source.verts.len()
        || ids.len() != target.verts.len()
        || !absolute.is_finite()
        || absolute < 0.
        || !relative.is_finite()
        || relative < 0.
    {
        return None;
    }
    let mut seen = vec![false; ids.len()];
    for &id in ids {
        if std::mem::replace(seen.get_mut(id)?, true) {
            return None;
        }
    }
    let a = Envelope::measure(source.verts.iter().copied()).ok()?;
    let b = Envelope::measure(target.verts.iter().copied()).ok()?;
    let mut factors = [1.; 3];
    let mut shift = [0.; 3];
    let mut limits = [0.; 3];
    for axis in 0..3 {
        let span = a.size.to_array()[axis];
        let width = b.size.to_array()[axis];
        if span > 0. {
            let ratio = width / span;
            if !ratio.is_finite() || ratio <= 0. {
                return None;
            }
            if (ratio - 1.).abs() > relative {
                factors[axis] = ratio;
            }
        }
        let x = a.center.to_array()[axis] * factors[axis];
        let y = b.center.to_array()[axis];
        shift[axis] = y - x;
        limits[axis] = absolute * factors[axis] + relative * (width + y.abs() + x.abs());
        if !shift[axis].is_finite() || !limits[axis].is_finite() {
            return None;
        }
    }
    for (&i, &p) in ids.iter().zip(&target.verts) {
        let q = source.verts[i].to_array();
        for k in 0..3 {
            let error = q[k] * factors[k] + shift[k] - p.to_array()[k];
            if !error.is_finite() || error.abs() > limits[k] {
                return None;
            }
        }
    }
    Some((Vec3::from_array(factors), Vec3::from_array(shift)))
}

/// A candidate scale and offset in the source bounds frame. Verification
/// must compare the replay against the destination vertex and face mapping.
pub struct BoundsEdit {
    pub scale: [f64; 3],
    pub offset: [f64; 3],
    pub anchor: [f64; 3],
}

impl BoundsEdit {
    /// Infer a positive scale and prefer an in-bounds anchor when possible.
    /// Returned positions are evaluated with the rounded parameters.
    ///
    /// ```
    /// use sculta_core::{primitives::make_box,spatial::BoundsEdit,math::Vec3};
    /// let a=make_box(2.,3.,4.,1);
    /// let mut b=a.clone();
    /// b.verts=a.bounds_positions(Vec3::X*0.5,Vec3::new(1.5,1.,1.),Vec3::Y).unwrap();
    /// let (edit,points)=BoundsEdit::candidate(&a,&b).unwrap();
    /// assert_eq!(edit.anchor,[0.5,0.,0.]);
    /// assert_eq!(points,b.verts);
    /// ```
    pub fn candidate(
        source: &crate::mesh::PolyMesh,
        target: &crate::mesh::PolyMesh,
    ) -> Option<(Self, Vec<Vec3>)> {
        if source.verts.len() != target.verts.len() || source.faces.len() != target.faces.len() {
            return None;
        }
        let a = Envelope::measure(source.verts.iter().copied()).ok()?;
        let b = Envelope::measure(target.verts.iter().copied()).ok()?;
        if a.shortest < 1e-6 {
            return None;
        }
        let mut scale = [1.; 3];
        let mut offset = [0.; 3];
        let mut anchor = [0.; 3];
        for i in 0..3 {
            let size = a.size.to_array()[i];
            let factor = b.size.to_array()[i] / size;
            if !(0.01..=100.).contains(&factor) {
                return None;
            }
            let mut delta = (b.center - a.center).to_array()[i] / size;
            if (factor - 1.).abs() > 1e-5 {
                let pivot = delta / (1. - factor);
                if pivot.abs() <= 0.51 {
                    anchor[i] = (pivot * 1e6).round_ties_even() / 1e6;
                    delta = 0.;
                }
                scale[i] = (factor * 1e8).round_ties_even() / 1e8;
            }
            if delta.abs() > 1e-6 {
                offset[i] = (delta * 1e8).round_ties_even() / 1e8;
            }
        }
        if scale == [1.; 3] && offset == [0.; 3] {
            return None;
        }
        let points = source
            .bounds_positions(
                Vec3::from_array(anchor),
                Vec3::from_array(scale),
                Vec3::from_array(offset),
            )
            .ok()?;
        Some((
            Self {
                scale,
                offset,
                anchor,
            },
            points,
        ))
    }
}

/// A rotation about the vertex mean, then displacement as fractions of
/// the original bounds. Channel values are degrees in reflected XZY order.
pub struct CentroidTurn {
    pub degrees: [f64; 3],
    pub offset: [f64; 3],
}

impl CentroidTurn {
    pub fn apply(&self, points: &[Vec3]) -> Result<Vec<Vec3>, String> {
        let bounds = Envelope::measure(points.iter().copied())?;
        let center = points.iter().fold(Vec3::ZERO, |a, &p| a + p) / points.len() as f64;
        let delta = Vec3::from_array(std::array::from_fn(|i| {
            self.offset[i] * bounds.size.to_array()[i]
        }));
        let basis = crate::quad_ring::PointFrame::reflected_xzy(self.degrees)?;
        points
            .iter()
            .map(|&p| {
                let v = (p - center).mul_mat3(&basis) + center + delta;
                if !v.is_finite() {
                    return Err("nonfinite rotated point".into());
                }
                Ok(v)
            })
            .collect()
    }

    /// Recover a nontrivial proper rotation from indexed, noncollinear samples.
    /// Reject a reflection, unstable fit or a change outside the replay tolerance.
    ///
    /// ```
    /// use sculta_core::{primitives::make_box,spatial::CentroidTurn};
    /// let a=make_box(2.,3.,4.,1);
    /// let mut b=a.clone();
    /// let t=CentroidTurn{degrees:[19.,-23.,11.],offset:[0.1,0.,-0.2]};
    /// b.verts=t.apply(&a.verts).unwrap();
    /// assert_eq!(CentroidTurn::fit(&a,&b,2e-6).unwrap().degrees,t.degrees);
    /// b.verts[0].x+=0.001;
    /// assert!(CentroidTurn::fit(&a,&b,2e-6).is_none());
    /// ```
    pub fn fit(
        source: &crate::mesh::PolyMesh,
        target: &crate::mesh::PolyMesh,
        epsilon: f64,
    ) -> Option<Self> {
        let p = &source.verts;
        let q = &target.verts;
        if p.len() != q.len() || p.len() < 4 || !epsilon.is_finite() || epsilon < 0. {
            return None;
        }
        let original = source
            .faces
            .iter()
            .map(|f| f.verts.as_slice())
            .collect::<Vec<_>>();
        let result = target
            .faces
            .iter()
            .map(|f| f.verts.as_slice())
            .collect::<Vec<_>>();
        if original.is_empty() {
            return None;
        }
        verify_sources(&original, &result, (0..p.len()).map(Some).collect())?;
        let bounds = Envelope::measure(p.iter().copied()).ok()?;
        let mean = |rows: &[Vec3]| rows.iter().fold(Vec3::ZERO, |a, &p| a + p) / rows.len() as f64;
        let a = mean(p);
        let b = mean(q);
        let mut h = [[0.; 3]; 3];
        for (&v, &w) in p.iter().zip(q) {
            for (row, x) in h.iter_mut().zip((v - a).to_array()) {
                for (entry, y) in row.iter_mut().zip((w - b).to_array()) {
                    *entry += x * y;
                }
            }
        }
        // One-sided Jacobi gives H V = U S. Recover R = V U^T.
        let (v, s) = orthogonal_columns(&mut h).ok()?;
        let cutoff = s.into_iter().fold(0., f64::max) * 1e-12;
        let mut missing = None;
        for (k, &length) in s.iter().enumerate() {
            if length <= cutoff {
                if missing.replace(k).is_some() {
                    return None;
                }
            } else {
                for row in &mut h {
                    row[k] /= length;
                }
            }
        }
        // V is a product of proper Jacobi rotations. Complete the singular
        // basis of a planar sample in that same orientation.
        if let Some(k) = missing {
            let col = |j| Vec3::from_array(h.map(|row| row[j]));
            let last = col((k + 1) % 3).cross(col((k + 2) % 3));
            for (row, v) in h.iter_mut().zip(last.to_array()) {
                row[k] = v;
            }
        }
        let rotation: [[f64; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| (0..3).map(|k| v[i][k] * h[j][k]).sum())
        });
        let [x, y, z] = rotation.map(Vec3::from_array);
        if x.dot(y.cross(z)) <= 0. {
            return None;
        }
        let frame = crate::quad_ring::PointFrame::new(a, rotation).ok()?;
        let (degrees, _) = frame.turn_controls(p).ok()?;
        let offset = std::array::from_fn(|i| {
            let size = bounds.size.to_array()[i];
            if size == 0. {
                return 0.;
            }
            let v = (b - a).to_array()[i] / size;
            if v.abs() <= 1e-6 {
                0.
            } else {
                (v * 1e8).round_ties_even() / 1e8
            }
        });
        let value = Self { degrees, offset };
        let replay = value.apply(p).ok()?;
        if replay.iter().zip(q).any(|(&u, &v)| {
            (u - v)
                .to_array()
                .iter()
                .any(|d| !d.is_finite() || d.abs() > epsilon)
        }) {
            return None;
        }
        Some(value)
    }
}

/// Normalized replacement region with a fixed seam and adjustable depth.
/// Lengths are in metres. Polygon order is cyclic, with directed winding.
pub struct ReliefPatch {
    pub anchors: Vec<[f64; 3]>,
    pub remove: Vec<Vec<usize>>,
    pub pins: Vec<[usize; 2]>,
    pub base: Vec<[f64; 3]>,
    pub relief: Vec<[f64; 3]>,
    pub faces: Vec<Vec<usize>>,
}

pub struct PatchReplay {
    pub points: Vec<[f64; 3]>,
    pub faces: Vec<Vec<usize>>,
    /// Source face for each retained polygon, in output order.
    pub retained: Vec<usize>,
}

fn patch_key<T: Copy + Ord>(row: &[usize], values: &[T]) -> Result<Vec<T>, String> {
    let mut key = row
        .iter()
        .map(|&v| values.get(v).copied().ok_or("invalid patch vertex"))
        .collect::<Result<Vec<_>, _>>()?;
    if key.len() < 3 || key.iter().collect::<std::collections::BTreeSet<_>>().len() != key.len() {
        return Err("ambiguous patch polygon".into());
    }
    let first = key.iter().enumerate().min_by_key(|(_, p)| **p).unwrap().0;
    key.rotate_left(first);
    Ok(key)
}

fn patch_cell(q: [f64; 3]) -> Result<[i64; 3], String> {
    if q.iter().any(|x| !x.is_finite() || x.abs() > 9e13) {
        return Err("invalid patch coordinate".into());
    }
    Ok(q.map(|x| (x * 1e5).round_ties_even() as i64))
}

impl ReliefPatch {
    /// Infer changed polygons. No shared support is distinct from invalid geometry.
    /// Returned indices refer to the changed output faces in their original order.
    ///
    /// ```
    /// use sculta_core::{spatial::ReliefPatch,mesh::PolyMesh,math::Vec3};
    /// let mut a=PolyMesh::new();
    /// a.verts=vec![Vec3::ZERO,Vec3::X,Vec3::Y,Vec3::Z];
    /// for f in [[0,2,1],[0,1,3],[1,2,3],[2,0,3]] { a.add_face(f.to_vec(),0,None); }
    /// let mut b=a.clone();
    /// b.faces.remove(0);
    /// b.verts.push(Vec3::new(0.25,0.25,-0.5));
    /// for f in [[0,2,4],[2,1,4],[1,0,4]] { b.add_face(f.to_vec(),0,None); }
    /// let (patch,added)=ReliefPatch::fit(&a,&b,false).unwrap().unwrap();
    /// assert_eq!(added,vec![3,4,5]);
    /// let out=patch.replay(&a,0.5).unwrap();
    /// assert_eq!(out.points[4][2],-0.25);
    /// assert!(out.points[4][..2].iter().all(|x|(x-0.25).abs()<=5e-10)); // nine decimals
    /// assert_eq!(out.retained,vec![1,2,3]);
    /// a.verts.push(Vec3::ZERO);
    /// assert!(patch.replay(&a,1.).is_err()); // ambiguous seam
    /// ```
    pub fn fit(
        a: &crate::mesh::PolyMesh,
        b: &crate::mesh::PolyMesh,
        reroute: bool,
    ) -> Result<Option<(Self, Vec<usize>)>, String> {
        use std::collections::{BTreeMap, BTreeSet};
        let keys = |m: &crate::mesh::PolyMesh| -> Result<_, String> {
            let cells = m
                .verts
                .iter()
                .map(|v| patch_cell(v.to_array()))
                .collect::<Result<Vec<_>, _>>()?;
            let faces = m
                .faces
                .iter()
                .map(|q| patch_key(&q.verts, &cells))
                .collect::<Result<Vec<_>, _>>()?;
            let set = faces.iter().cloned().collect::<BTreeSet<_>>();
            if set.len() != faces.len() {
                return Err("ambiguous coincident patch faces".into());
            }
            Ok((cells, faces, set))
        };
        let (va, fa, old) = keys(a)?;
        let (vb, fb, new) = keys(b)?;
        let removed = fa
            .iter()
            .enumerate()
            .filter(|(_, key)| !new.contains(*key))
            .map(|(i, _)| i)
            .collect::<Vec<_>>();
        let added = fb
            .iter()
            .enumerate()
            .filter(|(_, key)| !old.contains(*key))
            .map(|(i, _)| i)
            .collect::<Vec<_>>();
        if removed.is_empty() || added.is_empty() || added.iter().any(|&i| fb[i].len() > 4) {
            return Err("Expected replaced triangles or quads".into());
        }
        let keep = old
            .intersection(&new)
            .flatten()
            .copied()
            .collect::<BTreeSet<_>>();
        if keep.is_empty() {
            return Ok(None);
        }
        let region = |m: &crate::mesh::PolyMesh, ids: &[usize]| {
            let vertices = ids
                .iter()
                .flat_map(|&i| m.faces[i].verts.iter().copied())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect::<Vec<_>>();
            let loops = ids
                .iter()
                .map(|&i| {
                    m.faces[i]
                        .verts
                        .iter()
                        .map(|v| vertices.binary_search(v).unwrap())
                        .collect()
                })
                .collect::<Vec<_>>();
            (vertices, loops)
        };
        let (src, remove) = region(a, &removed);
        let (dst, faces) = region(b, &added);
        let lookup = src
            .iter()
            .enumerate()
            .map(|(j, &i)| (va[i], j))
            .collect::<BTreeMap<_, _>>();
        if lookup.len() != src.len() {
            return Err("ambiguous patch anchors".into());
        }
        let pins = dst
            .iter()
            .enumerate()
            .filter_map(|(j, &i)| {
                let key = vb[i];
                keep.contains(&key).then_some(())?;
                Some([j, *lookup.get(&key)?])
            })
            .collect::<Vec<_>>();
        if pins.len() < 3 || (!reroute && pins.len() == dst.len()) {
            return Ok(None);
        }
        let support = pins
            .iter()
            .map(|&[i, _]| b.verts[dst[i]].to_array())
            .collect::<Vec<_>>();
        let center = centroid(&support);
        let mut rows = support
            .iter()
            .map(|&v| (Vec3::from_array(v) - center).to_array())
            .collect::<Vec<_>>();
        let (axes, s) = orthogonal_columns(&mut rows)?;
        let mut order = [0, 1, 2];
        order.sort_by(|&i, &j| s[i].total_cmp(&s[j]));
        if s[order[1]] <= s[order[2]] * 1e-12 {
            return Err("collinear patch support".into());
        }
        let axis = Vec3::from_array(axes.map(|r| r[order[0]]));
        let env = Envelope::measure(a.verts.iter().copied())?;
        let unit = env.volume_points(&a.verts, 1e-6)?;
        let anchors = src
            .iter()
            .map(|&i| {
                unit[i]
                    .to_array()
                    .map(|x| (x * 1e8).round_ties_even() / 1e8)
            })
            .collect();
        let delta = dst.iter().map(|&i| b.verts[i] - center).collect::<Vec<_>>();
        let mut offsets = delta
            .iter()
            .map(|&p| axis * p.dot(axis))
            .collect::<Vec<_>>();
        for &[i, _] in &pins {
            offsets[i] = Vec3::ZERO
        }
        if offsets
            .iter()
            .all(|v| v.to_array().iter().all(|x| x.abs() < 1e-6))
        {
            offsets.clone_from(&delta);
            for &[i, _] in &pins {
                offsets[i] = Vec3::ZERO
            }
        }
        let norm = |p: Vec3| {
            std::array::from_fn(|i| {
                (p.to_array()[i] / env.size.to_array()[i] * 1e9).round_ties_even() / 1e9
            })
        };
        let base = delta
            .iter()
            .zip(&offsets)
            .map(|(&p, &v)| norm(p - v))
            .collect();
        let relief = offsets.into_iter().map(norm).collect();
        Ok(Some((
            Self {
                anchors,
                remove,
                pins,
                base,
                relief,
                faces,
            },
            added,
        )))
    }

    /// Resolve unique anchors in the target frame and stitch only declared pins.
    /// The caller still needs to validate the resulting surface and transfer channels.
    pub fn replay(&self, m: &crate::mesh::PolyMesh, factor: f64) -> Result<PatchReplay, String> {
        use std::collections::{BTreeMap, BTreeSet};
        if !factor.is_finite()
            || self.base.len() != self.relief.len()
            || self.pins.len() < 3
            || self.remove.is_empty()
            || self.faces.is_empty()
        {
            return Err("invalid patch controls".into());
        }
        let env = Envelope::measure(m.verts.iter().copied())?;
        let unit = env.volume_points(&m.verts, 1e-6)?;
        let mut cells = BTreeMap::new();
        for (i, u) in unit.iter().enumerate() {
            cells
                .entry(patch_cell(u.to_array())?)
                .or_insert_with(Vec::new)
                .push(i)
        }
        let mut anchors = Vec::new();
        for &p in &self.anchors {
            let matches = match cells.get(&patch_cell(p)?) {
                Some(v) => v.clone(),
                None => unit
                    .iter()
                    .enumerate()
                    .filter(|(_, q)| {
                        q.to_array()
                            .iter()
                            .zip(p)
                            .all(|(&x, y)| (x - y).abs() < 2e-5)
                    })
                    .map(|(i, _)| i)
                    .take(2)
                    .collect(),
            };
            let [id] = matches.as_slice() else {
                return Err("Target lacks matching patch anchors".into());
            };
            anchors.push(*id)
        }
        if anchors.iter().collect::<BTreeSet<_>>().len() != anchors.len() {
            return Err("duplicate patch anchor".into());
        }
        let mut remove = self
            .remove
            .iter()
            .map(|q| patch_key(q, &anchors))
            .collect::<Result<BTreeSet<_>, _>>()?;
        if remove.len() != self.remove.len() {
            return Err("duplicate removal".into());
        }
        let ids = (0..m.verts.len()).collect::<Vec<_>>();
        let mut retained = Vec::new();
        let mut seen = BTreeSet::new();
        for (i, q) in m.faces.iter().enumerate() {
            let key = patch_key(&q.verts, &ids)?;
            if !remove.remove(&key) {
                retained.push(i)
            }
            if !seen.insert(key) {
                return Err("duplicate target polygon".into());
            }
        }
        if !remove.is_empty() || retained.is_empty() {
            return Err("Target patch has different edge flow".into());
        }
        let used = retained
            .iter()
            .flat_map(|&i| m.faces[i].verts.iter().copied())
            .collect::<BTreeSet<_>>();
        let mut points = Vec::new();
        let mut remap = BTreeMap::new();
        for v in used {
            remap.insert(v, points.len());
            points.push(m.verts[v].to_array())
        }
        let mut faces = retained
            .iter()
            .map(|&i| m.faces[i].verts.iter().map(|v| remap[v]).collect())
            .collect::<Vec<Vec<usize>>>();
        let mut local = vec![None; self.base.len()];
        let mut support = Vec::new();
        let mut pinned = BTreeSet::new();
        for &[i, j] in &self.pins {
            let v = anchors.get(j).ok_or("invalid pin anchor")?;
            let k = *remap.get(v).ok_or("detached pin")?;
            if !pinned.insert(k)
                || local
                    .get_mut(i)
                    .ok_or("invalid patch index")?
                    .replace(k)
                    .is_some()
            {
                return Err("duplicate patch pin".into());
            }
            support.push(points[k])
        }
        let center = centroid(&support).to_array();
        let span = env.size.to_array();
        let mut map = Vec::new();
        for (i, id) in local.into_iter().enumerate() {
            if let Some(k) = id {
                map.push(k);
                continue;
            }
            let point: [f64; 3] = std::array::from_fn(|j| {
                center[j] + span[j] * self.base[i][j] + factor * (span[j] * self.relief[i][j])
            });
            if !point.iter().all(|x| x.is_finite()) {
                return Err("invalid patch position".into());
            }
            map.push(points.len());
            points.push(point)
        }
        for q in &self.faces {
            patch_key(q, &map)?;
            faces.push(q.iter().map(|&i| map[i]).collect())
        }
        Ok(PatchReplay {
            points,
            faces,
            retained,
        })
    }
}

/// Extend the nearest opposed quad toward a support plane in metres.
/// Uses ordinary cap and wall extrusion, then adapts each cap corner to its
/// own signed distance. Returns positions and directed loops only.
/// Callers still check collisions and carry attributes by directed corners.
pub fn reach_plane(
    source: &crate::mesh::PolyMesh,
    origin: Vec3,
    normal: Vec3,
    fraction: f64,
    gap: [f64; 2],
    cosine: f64,
) -> Result<(usize, Vec<[f64; 3]>, Vec<Vec<usize>>), String> {
    use crate::{
        boundary::{check_solid, polygon_vector},
        ops::extrude_faces,
        selector::FaceSelector,
    };
    if !origin.is_finite()
        || !normal.is_finite()
        || (normal.len_sq() - 1.).abs() > 1e-6
        || !(fraction > 0. && fraction <= 1.)
        || !(gap[0] > 0. && gap[0] <= gap[1] && gap[1].is_finite())
        || !(cosine > 0. && cosine <= 1.)
    {
        return Err("invalid support plane or reach".into());
    }
    check_solid(source, 1e-12)?;
    let limit = gap[1].min(0.25 * Envelope::measure(source.verts.iter().copied())?.longest);
    let distance = |v: Vec3| (v - origin).dot(normal);
    let mut best = None;
    for (i, f) in source.faces.iter().enumerate() {
        if f.verts.len() != 4
            || f.verts
                .iter()
                .any(|&v| !(gap[0]..=limit).contains(&distance(source.verts[v])))
        {
            continue;
        }
        let n = Vec3::from_array(polygon_vector(
            f.verts.iter().map(|&v| source.verts[v].to_array()),
            true,
        ));
        if n.dot(normal) > -cosine * n.len() {
            continue;
        }
        let score = (source.face_centroid(i) - origin).len_sq();
        if best.is_none_or(|(d, _)| score < d) {
            best = Some((score, i))
        }
    }
    let (_, face) = best.ok_or("No compatible rear face near the recorded mounting plane")?;
    let mut marked = source.clone();
    for (i, f) in marked.faces.iter_mut().enumerate() {
        f.op_id = u32::from(i == face);
        f.surface = None;
    }
    let mut out = extrude_faces(
        &marked,
        &FaceSelector::Op(1),
        fraction * distance(source.face_centroid(face)),
        Some(-normal),
        2,
    )?;
    let n = source.verts.len();
    let m = source.faces.len();
    if out.verts.len() != n + 4 || out.faces.len() != m + 4 || out.faces[face].verts.len() != 4 {
        return Err("unexpected extrusion layout".into());
    }
    let rim = &source.faces[face].verts;
    for (j, &v) in rim.iter().enumerate() {
        let cap = out.faces[face].verts[j];
        if cap < n {
            return Err("missing duplicated corner".into());
        }
        let p = source.verts[v];
        out.verts[cap] = p - normal * (fraction * distance(p));
        let prev = rim[(j + 3) % 4];
        let k = (m + j..m + 4)
            .find(|&k| out.faces[k].verts.starts_with(&[prev, v]))
            .ok_or("missing directed wall")?;
        out.faces.swap(m + j, k);
    }
    check_solid(&out, 1e-12)?;
    Ok((
        face,
        out.verts.into_iter().map(Vec3::to_array).collect(),
        out.faces.into_iter().map(|q| q.verts.to_vec()).collect(),
    ))
}

/// Recheck a stored mount using a metric position tolerance independent
/// of the dimensionless per-component basis tolerance.
///
/// ```
/// use sculta_core::{spatial::check_mount,math::Vec3};
/// let axes=Vec3::euler_xyz_deg_matrix(0.,0.,0.);
/// let turned=Vec3::euler_xyz_deg_matrix(19.,-23.,11.);
/// let p=Vec3::Y;
/// assert!(check_mount(p,p,Some([turned,turned]),5e-6,2e-6).is_ok());
/// assert!(check_mount(p,p,Some([turned,axes]),5e-6,2e-6).is_err());
/// assert!(check_mount(p,p+Vec3::new(4e-6,4e-6,0.),None,5e-6,2e-6).is_err());
/// ```
pub fn check_mount(
    point: Vec3,
    expected: Vec3,
    frames: Option<[[[f64; 3]; 3]; 2]>,
    tolerance: f64,
    basis_tolerance: f64,
) -> Result<(), String> {
    if !point.is_finite()
        || !expected.is_finite()
        || !tolerance.is_finite()
        || tolerance < 0.
        || !basis_tolerance.is_finite()
        || basis_tolerance < 0.
        || (point - expected).len() > tolerance
    {
        return Err("mount position changed".into());
    }
    if let Some([a, b]) = frames {
        crate::quad_ring::PointFrame::new(Vec3::ZERO, a)?;
        crate::quad_ring::PointFrame::new(Vec3::ZERO, b)?;
        if a.iter()
            .flatten()
            .zip(b.iter().flatten())
            .any(|(x, y)| (x - y).abs() > basis_tolerance)
        {
            return Err("mount frame changed".into());
        }
    }
    Ok(())
}

/// Scale about the current bounds center or translate a metric selection.
/// Coordinates use metres and the same closed box test as region_mask.
/// Returns source point IDs in their original order together with all positions.
///
/// ```
/// use sculta_core::{spatial::metric_edit,math::Vec3};
/// let v=[Vec3::ZERO,Vec3::X,Vec3::Y];
/// let (ids,moved)=metric_edit(&v,Vec3::new(1.,1.,1.),Vec3::Z,
///     Some([Vec3::ZERO,Vec3::X]),1e-7,1e4).unwrap();
/// assert_eq!(ids,[0,1]);
/// assert_eq!(moved,[Vec3::Z,Vec3::X+Vec3::Z,Vec3::Y]);
/// ```
pub fn metric_edit(
    points: &[Vec3],
    scale: Vec3,
    shift: Vec3,
    region: Option<[Vec3; 2]>,
    margin: f64,
    limit: f64,
) -> Result<(Vec<usize>, Vec<Vec3>), String> {
    if points.is_empty() || !shift.is_finite() || !(limit.is_finite() && limit > 0.) {
        return Err("invalid metric edit".into());
    }
    let mut ids = Vec::new();
    let mut moved = if let Some([min, max]) = region {
        if scale != Vec3::new(1., 1., 1.) {
            return Err("selection expects a translation".into());
        }
        let mask = region_mask(points, &[Aabb { min, max }], margin)?;
        ids.extend(
            mask.iter()
                .enumerate()
                .filter_map(|(i, &hit)| hit.then_some(i)),
        );
        if ids.is_empty() {
            return Err("no vertices in the requested region".into());
        }
        points.to_vec()
    } else {
        ids.extend(0..points.len());
        let mut mesh = crate::mesh::PolyMesh::new();
        mesh.verts = points.to_vec();
        mesh.bounds_positions(Vec3::ZERO, scale, Vec3::ZERO)?
    };
    for &id in &ids {
        moved[id] += shift
    }
    if moved
        .iter()
        .any(|p| !p.is_finite() || p.to_array().iter().any(|x| x.abs() > limit))
    {
        return Err("edit exceeds coordinate range".into());
    }
    Ok((ids, moved))
}

/// A replacement expressed about its own bounds center, with size and
/// center displacement relative to the original axis extents.
pub struct RelativeCage {
    pub scale: [f64; 3],
    pub offset: [f64; 3],
    pub sections: Vec<[f64; 3]>,
}

impl RelativeCage {
    /// Recover a replacement frame without requiring a topology match.
    ///
    /// ```
    /// use sculta_core::{spatial::RelativeCage,math::Vec3};
    /// let a=[Vec3::ZERO,Vec3::new(1.,1.,1.)];
    /// let b=[Vec3::Y,Vec3::new(2.,2.,1.),Vec3::new(1.,1.,0.5)];
    /// let frame=RelativeCage::fit(&a,&b).unwrap();
    /// assert_eq!(frame.replay(&a).unwrap(),b);
    /// ```
    pub fn fit(before: &[Vec3], after: &[Vec3]) -> Result<Self, String> {
        let a = Envelope::measure(before.iter().copied())?;
        let b = Envelope::measure(after.iter().copied())?;
        if a.shortest.min(b.shortest) < 1e-6 {
            return Err("Replacement requires two solid parts".into());
        }
        let relative =
            |v: Vec3, size: Vec3| std::array::from_fn(|i| v.to_array()[i] / size.to_array()[i]);
        Ok(Self {
            scale: relative(b.size, a.size),
            offset: relative(b.center - a.center, a.size),
            sections: after
                .iter()
                .map(|&v| relative(v - b.center, b.size).map(|x| (x * 1e9).round_ties_even() / 1e9))
                .collect(),
        })
    }
    pub fn replay(&self, target: &[Vec3]) -> Result<Vec<Vec3>, String> {
        let a = Envelope::measure(target.iter().copied())?;
        if a.shortest < 1e-6 {
            return Err("Select a solid part to replace".into());
        }
        let relative =
            |v: [f64; 3]| Vec3::from_array(std::array::from_fn(|i| v[i] * a.size.to_array()[i]));
        Self::place(
            &self.sections,
            relative(self.scale),
            a.center + relative(self.offset),
        )
    }
    pub fn place(sections: &[[f64; 3]], size: Vec3, center: Vec3) -> Result<Vec<Vec3>, String> {
        if sections.is_empty() || !size.is_finite() || size.to_array().iter().any(|&v| v <= 0.) {
            return Err("invalid section dimensions".into());
        }
        sections
            .iter()
            .map(|s| {
                let p =
                    center + Vec3::from_array(std::array::from_fn(|i| size.to_array()[i] * s[i]));
                if !p.is_finite() {
                    return Err("invalid section point".into());
                }
                Ok(p)
            })
            .collect()
    }
}

/// Build a strip from corresponding arbitrary 3D sections. Closed rows
/// omit the repeated endpoint. No sorting, resampling or cyclic shifting.
///
/// ```
/// use sculta_core::spatial::{section_grid, section_solid};
/// let sheet = section_grid(&[vec![[-0.06,0.,0.03],[0.,0.,0.03],[0.06,0.02,0.03]],
///     vec![[-0.06,0.,-0.03],[0.,0.,-0.03],[0.06,0.02,-0.03]]],false).unwrap();
/// let part = section_solid(&sheet,Some(0.002)).unwrap();
/// assert_eq!((part.verts.len(),part.faces.len()),(12,10));
/// assert!(part.verts.iter().any(|v|(v.x-0.00032455532).abs()<1e-10 && (v.y+0.002).abs()<1e-10));
/// ```
pub fn section_grid(rows: &[Vec<[f64; 3]>], closed: bool) -> Result<crate::mesh::PolyMesh, String> {
    let grid = rows
        .iter()
        .map(|r| r.iter().copied().map(Vec3::from_array).collect())
        .collect::<Vec<_>>();
    let mut mesh = crate::primitives::make_sheet_open(&grid, closed, 0)?;
    let n = grid[0].len();
    if closed && grid.iter().any(|r| (r[0] - r[n - 1]).len() < 1e-8) {
        return Err("Omit the repeated closure point".into());
    }
    let columns = if closed { n } else { n - 1 };
    if mesh.faces.len() != (rows.len() - 1) * columns
        || mesh.faces.iter().any(|q| q.verts.len() != 4)
    {
        return Err("Collapsed section corner".into());
    }
    if closed {
        mesh.add_face((0..n).rev().collect::<Vec<_>>(), 0, None);
        mesh.add_face(
            (mesh.verts.len() - n..mesh.verts.len()).collect::<Vec<_>>(),
            0,
            None,
        );
    }
    Ok(mesh)
}

/// Construct an axis aligned pair of rectangular sections in metres.
pub fn box_grid(size: Vec3, center: Vec3) -> Result<crate::mesh::PolyMesh, String> {
    let source = crate::primitives::make_box(size.x, size.y, size.z, 0);
    if source.verts.len() != 8 {
        return Err("invalid box dimensions".into());
    }
    let rows = source
        .verts
        .chunks_exact(4)
        .map(|row| row.iter().map(|&p| (p + center).to_array()).collect())
        .collect::<Vec<_>>();
    section_grid(&rows, true)
}

/// Close a section mesh for editing. A positive thickness requests a one-sided
/// solid from a sheet. Preserve outer faces first, followed by cavity and rim.
pub fn section_solid(
    input: &crate::mesh::PolyMesh,
    thickness: Option<f64>,
) -> Result<crate::mesh::PolyMesh, String> {
    if input.faces.is_empty()
        || input.verts.iter().any(|p| !p.is_finite())
        || input
            .faces
            .iter()
            .any(|q| q.verts.len() < 3 || q.verts.iter().any(|&v| v >= input.verts.len()))
    {
        return Err("invalid section topology".into());
    }
    let result = if let Some(depth) = thickness {
        if !depth.is_finite() || depth <= 0. || input.faces.iter().any(|f| f.verts.len() != 4) {
            return Err("expected quad sheet and positive thickness".into());
        }
        let mut out = crate::deform::solidify_mesh(input, depth, -1., false, 0)?;
        let n = input.faces.len();
        if out.faces.len() < 2 * n || out.verts.len() != 2 * input.verts.len() {
            return Err("collapsed sheet".into());
        }
        let mut faces = Vec::with_capacity(out.faces.len());
        for side in 0..2 {
            faces.extend(out.faces[..2 * n].iter().skip(side).step_by(2).cloned());
        }
        faces.extend_from_slice(&out.faces[2 * n..]);
        out.faces = faces;
        out
    } else {
        let mut out = crate::mesh::PolyMesh::new();
        out.verts.clone_from(&input.verts);
        for f in &input.faces {
            let mut ids = f.verts.to_vec();
            if ids.len() <= 4 {
                out.add_face(ids, 0, None);
                continue;
            }
            let n = ids.len();
            let at = |i: usize| input.verts[ids[i % n]];
            let turns = (0..n)
                .map(|i| (at(i + 1) - at(i)).cross(at(i + 2) - at(i + 1)))
                .collect::<Vec<_>>();
            let axis = turns.iter().fold(Vec3::ZERO, |a, &v| a + v);
            if turns.iter().any(|v| v.dot(axis) <= 0.) {
                return Err("expected convex section without collinear corners".into());
            }
            let k = ids.iter().enumerate().min_by_key(|(_, id)| **id).unwrap().0;
            ids.rotate_left(k);
            let reverse = ids[1] > ids[n - 1];
            if reverse {
                ids[1..].reverse()
            }
            for i in (1..n - 1).step_by(2) {
                let mut cap = vec![ids[0]];
                cap.extend_from_slice(&ids[i..n.min(i + 3)]);
                if reverse {
                    cap.reverse()
                }
                out.add_face(cap, 0, None);
            }
        }
        out.ensure_outward_winding();
        out
    };
    crate::boundary::check_solid(&result, 1e-12)?;
    Ok(result)
}

/// Parameters for bridging aligned sections. All distances in metres.
#[derive(Clone, Copy)]
pub struct CrossBands {
    pub width: f64,
    pub middle: Option<[f64; 2]>,
}

fn major_extent(env: Envelope) -> usize {
    let span = env.size.to_array();
    if span[0] >= span[1].max(span[2]) {
        0
    } else if span[1] >= span[2] {
        1
    } else {
        2
    }
}

impl CrossBands {
    /// Recognize rectangular supports overlapping every profile at both ends.
    /// Input supports are [center,size]. Returned indices are in station order.
    pub fn detect(
        profiles: &[Vec<[f64; 3]>],
        supports: &[[[f64; 3]; 2]],
    ) -> Result<Option<(Self, Vec<usize>)>, String> {
        if profiles.len() < 2 || !matches!(supports.len(), 0 | 2 | 3) {
            return Ok(None);
        }
        let env = Envelope::measure(profiles.iter().flatten().copied().map(Vec3::from_array))?;
        let axis = major_extent(env);
        let mut order = (0..supports.len()).collect::<Vec<_>>();
        order.sort_by(|&a, &b| supports[a][0][axis].total_cmp(&supports[b][0][axis]));
        let mut bands = Self {
            width: 0.01,
            middle: None,
        };
        for (i, &id) in order.iter().enumerate() {
            let [center, size] = supports[id];
            let at = center[axis];
            let width = size[axis];
            if !(0.0005..=0.1).contains(&width)
                || size.iter().any(|d| !d.is_finite() || *d <= 0.)
                || center.iter().any(|d| !d.is_finite())
            {
                return Ok(None);
            }
            let c = Vec3::from_array(center);
            let d = Vec3::from_array(size) * 0.5;
            let block = Aabb {
                min: c - d,
                max: c + d,
            };
            let last = i + 1 == order.len();
            for row in profiles {
                let b = Envelope::measure(row.iter().copied().map(Vec3::from_array))?.bounds;
                let near = if i == 0 {
                    (b.min.to_array()[axis] - at).abs() <= width
                } else if last {
                    (b.max.to_array()[axis] - at).abs() <= width
                } else {
                    row.iter().any(|p| (p[axis] - at).abs() <= 1e-6)
                };
                if !near || !block.overlaps(&b, 0.) {
                    return Ok(None);
                }
            }
            if i == 0 {
                bands.width = width
            } else if last {
                if width != bands.width {
                    return Ok(None);
                }
            } else {
                bands.middle = Some([at, width])
            }
        }
        Ok(Some((bands, order)))
    }

    fn validate(&self) -> Result<(), String> {
        if !self.width.is_finite()
            || self.width <= 0.
            || self
                .middle
                .is_some_and(|[at, w]| !at.is_finite() || !w.is_finite() || w <= 0.)
        {
            return Err("invalid support dimensions".into());
        }
        Ok(())
    }

    /// Interpolate new rings without moving existing stations.
    pub fn stations(&self, mut rows: Vec<Vec<[f64; 3]>>) -> Result<Vec<Vec<[f64; 3]>>, String> {
        self.validate()?;
        if rows.len() < 2
            || rows[0].len() < 3
            || rows
                .iter()
                .any(|r| r.len() != rows[0].len() || r.iter().flatten().any(|x| !x.is_finite()))
        {
            return Err("expected matching finite profiles".into());
        }
        let axis = major_extent(Envelope::measure(rows.iter().map(|r| centroid(r)))?);
        let last = rows.len() - 1;
        if centroid(&rows[last]).to_array()[axis] < centroid(&rows[0]).to_array()[axis] {
            rows.reverse()
        }
        for (i, r) in rows.iter().enumerate() {
            let span = Envelope::measure(r.iter().copied().map(Vec3::from_array))?
                .size
                .to_array()[axis];
            let room = self.width * f64::from(u8::from(i == 1) + u8::from(i == last));
            if span > 1e-6 || (i > 0 && r[0][axis] - rows[i - 1][0][axis] <= room) {
                return Err(
                    "End bridges need parallel, planar sections with room for a split".into(),
                );
            }
        }
        let split = |a: usize, b: usize, d: f64, rows: &[Vec<[f64; 3]>]| {
            let width = (rows[b][0][axis] - rows[a][0][axis]).abs();
            rows[a]
                .iter()
                .zip(&rows[b])
                .map(|(p, q)| std::array::from_fn(|k| p[k] + (q[k] - p[k]) * d / width))
                .collect::<Vec<_>>()
        };
        let left = split(0, 1, self.width, &rows);
        let right = split(last, last - 1, self.width, &rows);
        rows.insert(last, right);
        rows.insert(1, left);
        if let Some([at, w]) = self.middle {
            let dist = |i: usize| (rows[i][0][axis] - at).abs();
            let j = (0..rows.len())
                .min_by(|&a, &b| dist(a).total_cmp(&dist(b)))
                .unwrap();
            let d = w * 0.5;
            if j < 2
                || j + 2 >= rows.len()
                || dist(j) > 1e-6
                || rows[j - 1][0][axis] >= at - d
                || rows[j + 1][0][axis] <= at + d
            {
                return Err("No room for an internal support at this station".into());
            }
            let a = split(j, j - 1, d, &rows);
            let b = split(j, j + 1, d, &rows);
            rows.insert(j + 1, b);
            rows.insert(j, a);
        }
        Ok(rows)
    }

    /// Join facing terminal patches through bridge_loops. The two halves of
    /// a middle patch share a single rim, so no internal wall is created.
    ///
    /// ```
    /// use sculta_core::spatial::{CrossBands,section_grid};
    /// let bands=CrossBands{width:0.03,middle:None};
    /// let profiles=[-0.01,0.01].map(|z| {
    ///     let rows=[-0.045,0.045].map(|x|vec![[x,-0.005,z-0.004],[x,0.005,z-0.004],
    ///         [x,0.005,z+0.004],[x,-0.005,z+0.004]]);
    ///     section_grid(&bands.stations(rows.to_vec()).unwrap(),true).unwrap()
    /// });
    /// let out=bands.join(&profiles).unwrap();
    /// assert_eq!((out.verts.len(),out.faces.len()),(32,32));
    /// assert!(out.build_adjacency().cap_loops().unwrap().is_empty());
    /// ```
    pub fn join(&self, pieces: &[crate::mesh::PolyMesh]) -> Result<crate::mesh::PolyMesh, String> {
        use crate::boundary::{check_solid, polygon_vector};
        use std::collections::BTreeSet;
        self.validate()?;
        if pieces.len() < 2 {
            return Err("Choose at least two rails".into());
        }
        let mut mesh = crate::mesh::PolyMesh::new();
        let mut profiles = Vec::new();
        for p in pieces {
            check_solid(p, 1e-12)?;
            let start = mesh.faces.len();
            mesh.append_mesh(p);
            profiles.push((
                Envelope::measure(p.verts.iter().copied())?,
                start..mesh.faces.len(),
            ))
        }
        let env = Envelope::measure(mesh.verts.iter().copied())?;
        let across = major_extent(Envelope::measure(profiles.iter().map(|(e, _)| e.center))?);
        let lo = env.bounds.min.to_array();
        let hi = env.bounds.max.to_array();
        let span = env.longest;
        let along = major_extent(env);
        if along == across
            || profiles.iter().any(|(e, _)| {
                e.bounds.min.to_array()[along] - lo[along] > 1e-5
                    || hi[along] - e.bounds.max.to_array()[along] > 1e-5
            })
        {
            return Err("Rail ends are not aligned".into());
        }
        profiles.sort_by(|(a, _), (b, _)| {
            a.bounds.min.to_array()[across].total_cmp(&b.bounds.min.to_array()[across])
        });
        let mut bands = vec![
            vec![(lo[along], lo[along] + self.width)],
            vec![(hi[along] - self.width, hi[along])],
        ];
        if let Some([at, w]) = self.middle {
            bands.push(vec![(at - w * 0.5, at), (at, at + w * 0.5)])
        }
        let mut plans = Vec::new();
        let mut used = BTreeSet::new();
        for pair in profiles.windows(2) {
            let gap =
                pair[1].0.bounds.min.to_array()[across] - pair[0].0.bounds.max.to_array()[across];
            if !(gap > 0. && gap < span * 0.25) {
                return Err("Profiles overlap or are too far apart for end bridges".into());
            }
            for band in &bands {
                let mut patches = [Vec::new(), Vec::new()];
                for (j, (_, faces)) in pair.iter().enumerate() {
                    for &(a, b) in band {
                        let mut best = None;
                        for i in faces.clone() {
                            let row = &mesh.faces[i].verts;
                            if row.len() != 4 || used.contains(&i) {
                                continue;
                            }
                            let pts: [_; 4] =
                                std::array::from_fn(|k| mesh.verts[row[k]].to_array());
                            let mut stations = pts.map(|v| v[along]);
                            stations.sort_by(f64::total_cmp);
                            if stations
                                .iter()
                                .zip([a, a, b, b])
                                .any(|(v, t)| (v - t).abs() > 1e-6)
                            {
                                continue;
                            }
                            let n = Vec3::from_array(polygon_vector(pts, true));
                            let score = (if j == 0 { 1. } else { -1. }) * n.to_array()[across]
                                / n.len().max(1e-14);
                            if score > 0.75 && best.is_none_or(|(s, _)| score >= s) {
                                best = Some((score, i))
                            }
                        }
                        let (_, id) = best.ok_or("No compatible terminal faces")?;
                        used.insert(id);
                        patches[j].push(mesh.faces[id].verts.to_vec());
                    }
                }
                plans.push(patches);
            }
        }
        for [a, b] in plans {
            let rim = |patch: &[Vec<usize>]| -> Result<Vec<usize>, String> {
                if patch.len() == 1 {
                    let mut row = patch[0].clone();
                    row.rotate_right(1);
                    return Ok(row);
                }
                let graph = crate::mesh::EdgeAdjacency::from_loops(patch.iter().map(Vec::as_slice));
                let mut loops = graph.cap_loops()?;
                if loops.len() != 1 || loops[0].vertices.len() != 6 {
                    return Err("split support must share an edge".into());
                }
                let mut row = loops.remove(0).vertices;
                row.reverse();
                Ok(row)
            };
            let first = rim(&a)?;
            let second = rim(&b)?;
            let n = first.len();
            let partner = |i: usize, t: usize| second[(t + n - i) % n];
            let cost = |t| {
                first
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (mesh.verts[v] - mesh.verts[partner(i, t)]).len_sq())
                    .sum::<f64>()
            };
            let twist = (0..n).min_by(|&u, &v| cost(u).total_cmp(&cost(v))).unwrap();
            if first.iter().enumerate().any(|(i, &v)| {
                (mesh.verts[v] - mesh.verts[partner(i, twist)]).to_array()[along].abs() > 1e-5
            }) {
                return Err("Twisted end bridge".into());
            }
            if a.len() > 1 {
                mesh.faces.retain(|f| {
                    !a.iter()
                        .chain(&b)
                        .any(|q| q.as_slice() == f.verts.as_slice())
                });
            }
            let start = mesh.faces.len() - if a.len() == 1 { 2 } else { 0 };
            mesh = crate::bridge::bridge_loops(&mesh, &first, &second, twist as i32, 0)?.mesh;
            // Keep the original patch order, excluding the common interior edge.
            if a.len() > 1 {
                let mut next = start;
                for q in &a {
                    for i in 0..q.len() {
                        let edge = [q[(i + q.len() - 1) % q.len()], q[i]];
                        if let Some(k) = (next..mesh.faces.len())
                            .find(|&j| mesh.faces[j].verts.starts_with(&edge))
                        {
                            mesh.faces.swap(next, k);
                            next += 1;
                        }
                    }
                }
                if next != mesh.faces.len() {
                    return Err("inconsistent wall order".into());
                }
            }
        }
        Ok(mesh)
    }
}

/// Source labels and local polygon indices of a patch. Faces retain request
/// order, vertex labels are sorted. No welding or corner rotation.
pub struct FacePatch {
    pub ids: Vec<usize>,
    pub vertices: Vec<usize>,
    pub faces: Vec<Vec<usize>>,
}

/// Resolve a complete point selection to one polygon and return its
/// corner addresses in selection order, independent of the starting edge.
pub fn selected_polygon(
    faces: &[Vec<usize>],
    selection: &[usize],
) -> Result<(usize, Vec<usize>), String> {
    let slots: std::collections::HashMap<_, _> = selection
        .iter()
        .copied()
        .enumerate()
        .map(|(i, v)| (v, i))
        .collect();
    if selection.len() < 3 || selection.len() != slots.len() {
        return Err("expected distinct polygon points".into());
    }
    let mut matched = None;
    for (face, row) in faces.iter().enumerate() {
        if row.len() != selection.len() || !row.iter().all(|v| slots.contains_key(v)) {
            continue;
        }
        let mut corners = vec![usize::MAX; row.len()];
        for (corner, v) in row.iter().enumerate() {
            corners[slots[v]] = corner;
        }
        if corners.contains(&usize::MAX) {
            continue;
        }
        if matched.replace((face, corners)).is_some() {
            return Err("ambiguous polygon selection".into());
        }
    }
    matched.ok_or_else(|| "missing selected polygon".into())
}

/// A regular closed loop and the four off-loop neighbors of its first
/// directed edge. A diagonal sharing a face is not an incident edge.
pub struct SupportSpan {
    pub edges: Vec<[usize; 2]>,
    pub anchors: [usize; 4],
}

impl SupportSpan {
    pub fn from_mask(faces: &[Vec<usize>], ids: &[usize]) -> Result<Self, String> {
        let index = crate::quad_ring::QuadLoops::new(faces.iter().map(Vec::as_slice))?;
        let path = index.support(ids)?;
        let second = index.trace([path.vertices[1], path.vertices[0]], ids.len())?;
        let mut anchors = [path.rails[0], path.rails[1], second.rails[0], second.rails[1]];
        anchors.sort_unstable();
        if anchors.windows(2).any(|p| p[0] == p[1])
            || anchors.iter().any(|id| ids.contains(id))
        {
            return Err("ambiguous support rails".into());
        }
        let edges = crate::boundary::sides(&path.vertices).map(|(a, b)| [a, b]).collect();
        Ok(Self { edges, anchors })
    }

    /// Identify one quad by its persistent vertex labels, retaining the
    /// output mesh's own starting corner and winding after renumbering.
    pub fn locate(
        faces: &[Vec<usize>],
        labels: &[u64],
        mut corners: [u64; 4],
    ) -> Result<[usize; 4], String> {
        corners.sort_unstable();
        if corners.windows(2).any(|p| p[0] == p[1]) {
            return Err("repeated support label".into());
        }
        let mut found = None;
        for face in faces {
            let Ok(row) = <[usize; 4]>::try_from(face.as_slice()) else { continue };
            if row.iter().any(|&i| i >= labels.len()) {
                return Err("invalid support address".into());
            }
            let mut ids = row.map(|i| labels[i]);
            ids.sort_unstable();
            if ids == corners && found.replace(row).is_some() {
                return Err("ambiguous merged quad".into());
            }
        }
        found.ok_or_else(|| "missing merged quad".into())
    }
}

/// Address a quadrilateral in a 2 by 2 lattice with the second axis
/// varying fastest. The positive first axis follows the first edge.
pub struct QuadLattice {
    pub ring: [usize; 4],
    pub corners: [usize; 4],
}

impl QuadLattice {
    pub fn unit_cell() -> Self {
        let ring = [(0, 0), (1, 0), (1, 1), (0, 1)].map(|(x, y)| 2 * x + y);
        let mut corners = [0; 4];
        for (i, &v) in ring.iter().enumerate() {
            corners[v] = i;
        }
        Self { ring, corners }
    }

    /// Match a permutation of all vertices in a laminated cell to front
    /// corners. The first layer must retain the original vertex labels.
    pub fn project(
        &self,
        front: [u64; 4],
        layers: &[[u64; 4]],
        visible: &[u64],
    ) -> Result<Vec<usize>, String> {
        if layers.first() != Some(&self.corners.map(|i| front[i]))
            || layers.len().checked_mul(4) != Some(visible.len())
        {
            return Err("unmatched front lattice".into());
        }
        let mut labels = std::collections::BTreeMap::new();
        for row in layers {
            for (&label, corner) in row.iter().zip(self.corners) {
                if labels.insert(label, corner).is_some() {
                    return Err("repeated layer label".into());
                }
            }
        }
        visible
            .iter()
            .map(|id| labels.remove(id).ok_or_else(|| "unmatched lattice label".into()))
            .collect()
    }
}

/// Recover the source face and its local corners for each wall of a
/// two-layer surface. Layers share vertex indexing up to a fixed offset.
/// The wall traverses the front edge opposite to its incident face.
pub fn layer_walls(
    stride: usize,
    front: &[Vec<usize>],
    walls: &[[usize; 4]],
) -> Result<Vec<(usize, [usize; 4])>, String> {
    use crate::mesh::{edge_key, EdgeAdjacency};

    if stride > usize::MAX / 2 || front.is_empty()
        || front.iter().any(|f| f.len() < 3 || f.iter().any(|&v| v >= stride))
    {
        return Err("invalid front layer".into());
    }
    let topology = EdgeAdjacency::from_loops(front.iter().map(Vec::as_slice));
    let mut boundary = std::collections::BTreeMap::new();
    for (&(a, b), faces) in &topology.edge_faces {
        match faces.as_slice() {
            &[face] => {
                boundary.insert((a, b), face);
            }
            [_, _] if topology.directed_counts.contains_key(&(a, b))
                && topology.directed_counts.contains_key(&(b, a)) => {}
            _ => return Err("inconsistent front incidence".into()),
        }
    }
    let mut donors = Vec::with_capacity(walls.len());
    for &[b, a, inner_a, inner_b] in walls {
        let face = boundary.remove(&edge_key(a, b)).ok_or("unexpected wall edge")?;
        if inner_a != stride + a || inner_b != stride + b {
            return Err("misaligned wall layers".into());
        }
        let row = &front[face];
        let i = crate::boundary::sides(row)
            .position(|pair| pair == (a, b))
            .ok_or("inconsistent wall winding")?;
        let j = (i + 1) % row.len();
        donors.push((face, [j, i, i, j]));
    }
    if !boundary.is_empty() {
        return Err("missing wall edges".into());
    }
    Ok(donors)
}

/// Indices of every copy of a split vertex, including its first occurrence.
/// Source labels need not be dense or arranged by component.
pub fn repeated_vertices(source: &[usize]) -> Vec<usize> {
    let mut frequency = std::collections::HashMap::new();
    for &id in source {
        *frequency.entry(id).or_insert(0usize) += 1;
    }
    (0..source.len()).filter(|&i| frequency[&source[i]] > 1).collect()
}

/// Project singly incident edges to source labels. Incidence is counted
/// before projection so the two sides of a cut cannot cancel each other.
pub fn source_boundary(
    source: &[usize],
    faces: &[Vec<usize>],
) -> Result<Vec<(usize, usize)>, String> {
    use crate::mesh::{edge_key, EdgeAdjacency};

    if faces.iter().any(|row| row.len() < 3 || row.iter().any(|&i| i >= source.len())) {
        return Err("invalid indices in split surface".into());
    }
    let topology = EdgeAdjacency::from_loops(faces.iter().map(Vec::as_slice));
    let mut edges = std::collections::BTreeSet::new();
    for ((a, b), uses) in topology.edge_faces {
        if uses.len() == 1 {
            edges.insert(edge_key(source[a], source[b]));
        }
    }
    Ok(edges.into_iter().collect())
}

/// Cancel opposite half edges with multiplicity. Return the remaining
/// directions in order of first appearance, with their excess count.
pub fn patch_boundary(rows: &[Vec<usize>]) -> Vec<(usize, usize, usize)> {
    let mut counts =
        crate::mesh::EdgeAdjacency::from_loops(rows.iter().map(Vec::as_slice)).directed_counts;
    let mut edges = Vec::new();
    for (a, b) in rows.iter().flat_map(|q| crate::boundary::sides(q)) {
        if let Some(n) = counts.remove(&(a, b)) {
            let m = counts.remove(&(b, a)).unwrap_or(0);
            if n > m {
                edges.push((a, b, n - m))
            }
            if m > n {
                counts.insert((b, a), m - n);
            }
        }
    }
    edges
}

impl FacePatch {
    pub fn read(mesh: &PolyMesh, ids: &[usize]) -> Result<Self, String> {
        use std::collections::BTreeSet;
        if ids.is_empty() || ids.iter().copied().collect::<BTreeSet<_>>().len() != ids.len() {
            return Err("Expected distinct source faces".into());
        }
        let mut labels = BTreeSet::new();
        for &i in ids {
            let row = &mesh.faces.get(i).ok_or("Unknown face")?.verts;
            if row.len() < 3 || row.iter().any(|&v| v >= mesh.verts.len()) {
                return Err("Invalid patch polygon".into());
            }
            labels.extend(row.iter().copied());
        }
        let vertices = labels.into_iter().collect::<Vec<_>>();
        let faces = ids
            .iter()
            .map(|&i| {
                mesh.faces[i]
                    .verts
                    .iter()
                    .map(|v| vertices.binary_search(v).unwrap())
                    .collect()
            })
            .collect();
        Ok(Self {
            ids: ids.to_vec(),
            vertices,
            faces,
        })
    }

    /// Select the closest face centroid and expand by shared edges inside
    /// the optional mask. Ties prefer the lowest original face index.
    ///
    /// ```
    /// use sculta_core::{spatial::{FacePatch,patch_boundary},primitives::make_box};
    /// let mesh=make_box(1.,2.,3.,0);
    /// let patch=FacePatch::around(&mesh,mesh.face_centroid(0),None,1).unwrap();
    /// assert_eq!(patch.ids.len(),5);
    /// assert_eq!(patch_boundary(&patch.faces).len(),4);
    /// let result=FacePatch::replace(&mesh,&patch.ids,&[],&patch.faces).unwrap();
    /// assert_eq!(result.retained.len(),1);
    /// let mut bad=patch.faces.clone();
    /// bad[0].reverse();
    /// assert!(FacePatch::replace(&mesh,&patch.ids,&[],&bad).is_err());
    /// ```
    pub fn around(
        mesh: &PolyMesh,
        at: Vec3,
        scope: Option<&[usize]>,
        rings: usize,
    ) -> Result<Self, String> {
        use std::collections::BTreeSet;
        let allowed: BTreeSet<_> = match scope {
            Some(ids) => ids.iter().copied().collect(),
            None => (0..mesh.faces.len()).collect(),
        };
        let mut centers = Vec::with_capacity(allowed.len());
        for &i in &allowed {
            let f = mesh.faces.get(i).ok_or("Invalid face mask")?;
            if f.verts.len() < 3 || f.verts.iter().any(|&v| v >= mesh.verts.len()) {
                return Err("Invalid face".into());
            }
            centers.push(mesh.face_centroid(i));
        }
        let id = nearest_points(&[at], &centers)?[0].0;
        let mut selected = BTreeSet::from([*allowed.iter().nth(id).unwrap()]);
        if rings > 0 {
            let adj = mesh.build_adjacency();
            for _ in 0..rings {
                let mut next = BTreeSet::new();
                for pair in adj.edge_faces.values() {
                    if pair.iter().any(|j| selected.contains(j)) {
                        next.extend(
                            pair.iter()
                                .copied()
                                .filter(|j| allowed.contains(j) && !selected.contains(j)),
                        );
                    }
                }
                if next.is_empty() {
                    break;
                }
                selected.extend(next);
            }
        }
        Self::read(mesh, &selected.into_iter().collect::<Vec<_>>())
    }

    /// Replace selected polygons using patch-local indices followed by new
    /// points. Validate the directed seam and connectivity to the retained
    /// mesh. The caller still needs to check solid validity and channels.
    pub fn replace(
        mesh: &PolyMesh,
        ids: &[usize],
        extra: &[[f64; 3]],
        rows: &[Vec<usize>],
    ) -> Result<PatchReplay, String> {
        use std::collections::BTreeSet;
        let src = Self::read(mesh, ids)?;
        let mut seam = patch_boundary(&src.faces);
        let mut dst = patch_boundary(rows);
        seam.sort_unstable();
        dst.sort_unstable();
        if seam.is_empty() || seam != dst {
            return Err("Replacement must match every directed boundary edge".into());
        }
        let mut points = mesh.verts.iter().map(|p| p.to_array()).collect::<Vec<_>>();
        if extra.iter().flatten().any(|x| !x.is_finite()) {
            return Err("Invalid patch coordinate".into());
        }
        points.extend_from_slice(extra);
        let mut map = src.vertices;
        map.extend(mesh.verts.len()..points.len());
        let removed = ids.iter().copied().collect::<BTreeSet<_>>();
        let retained = (0..mesh.faces.len())
            .filter(|i| !removed.contains(i))
            .collect::<Vec<_>>();
        if retained.is_empty() {
            return Err("Local replacement must preserve surrounding faces".into());
        }
        let mut faces = retained
            .iter()
            .map(|&i| mesh.faces[i].verts.to_vec())
            .collect::<Vec<_>>();
        let mut seen = faces.iter().flatten().copied().collect::<BTreeSet<_>>();
        for row in rows {
            patch_key(row, &map)?;
            faces.push(row.iter().map(|&i| map[i]).collect());
        }
        let mut remaining = faces[retained.len()..].iter().collect::<Vec<_>>();
        while !remaining.is_empty() {
            let n = remaining.len();
            remaining.retain(|q| {
                if !q.iter().any(|i| seen.contains(i)) {
                    return true;
                }
                seen.extend(q.iter().copied());
                false
            });
            if remaining.len() == n {
                return Err("Disconnected replacement".into());
            }
        }
        if (mesh.verts.len()..points.len()).any(|i| !seen.contains(&i)) {
            return Err("Unused patch point".into());
        }
        Ok(PatchReplay {
            points,
            faces,
            retained,
        })
    }
}

impl FacePatch {
    /// Validate a caller-supplied partition of planar caps in source indices.
    /// All corners must be pinned on the surrounding surface. Child triangles
    /// and quads are returned in patch-local indices for Self::replace.
    ///
    /// ```
    /// use sculta_core::spatial::{section_grid,FacePatch};
    /// let ring=[[0.,0.],[1.,0.],[2.,0.],[2.,1.],[1.,1.],[0.,1.]];
    /// let mesh=section_grid(&[0.,1.].map(|z|ring.map(|[x,y]|[x,y,z]).to_vec()),true).unwrap();
    /// let rows=vec![vec![6,7,10,11],vec![7,8,9,10]];
    /// let local=FacePatch::partition(&mesh,&[7],&[rows],2e-6,0.00025).unwrap();
    /// assert_eq!(local,vec![vec![0,1,4,5],vec![1,2,3,4]]);
    /// assert_eq!(FacePatch::replace(&mesh,&[7],&[],&local).unwrap().faces.len(),9);
    /// ```
    pub fn partition(
        mesh: &PolyMesh,
        ids: &[usize],
        groups: &[Vec<Vec<usize>>],
        plane_tolerance: f64,
        min_edge: f64,
    ) -> Result<Vec<Vec<usize>>, String> {
        use std::collections::BTreeSet;
        if groups.len() != ids.len()
            || ![plane_tolerance, min_edge]
                .iter()
                .all(|v| v.is_finite() && *v >= 0.)
        {
            return Err("Invalid partition arguments".into());
        }
        let source = Self::read(mesh, ids)?;
        if source.vertices.len() != source.faces.iter().map(Vec::len).sum::<usize>() {
            return Err("Select disjoint caps with independent boundary anchors".into());
        }
        let removed = ids.iter().copied().collect::<BTreeSet<_>>();
        let retained = mesh
            .faces
            .iter()
            .enumerate()
            .filter(|(i, _)| !removed.contains(i))
            .flat_map(|(_, q)| q.verts.iter().copied())
            .collect::<BTreeSet<_>>();
        if source.vertices.iter().any(|i| !retained.contains(i)) {
            return Err("All cap corners must remain pinned to surrounding faces".into());
        }
        let mut out = Vec::new();
        for (&i, rows) in ids.iter().zip(groups) {
            let cap = mesh.faces[i].verts.as_slice();
            let corners = cap
                .iter()
                .map(|&v| mesh.verts[v].to_array())
                .collect::<Vec<_>>();
            let frame = crate::boundary::PolygonFrame::measure(&corners, true, 1e-14)?;
            if frame.magnitude < 1e-12
                || cap.iter().any(|&v| {
                    (mesh.verts[v] - mesh.verts[cap[0]]).dot(frame.normal).abs() > plane_tolerance
                })
            {
                return Err("The cap must be planar".into());
            }
            if rows.len() < 2
                || rows.len() > cap.len() - 2
                || rows.iter().any(|q| !(3..=4).contains(&q.len()))
                || rows.iter().map(|q| q.len() - 2).sum::<usize>() != cap.len() - 2
            {
                return Err("Invalid cap partition size".into());
            }
            let mut edges = patch_boundary(rows);
            edges.sort_unstable();
            let mut rim = patch_boundary(&[cap.to_vec()]);
            rim.sort_unstable();
            if edges != rim {
                return Err("Partition does not cover the directed cap boundary".into());
            }
            for row in rows {
                if row.iter().any(|v| !cap.contains(v)) {
                    return Err("Only inspected cap corners can be used".into());
                }
                let child = row
                    .iter()
                    .map(|&v| mesh.verts[v].to_array())
                    .collect::<Vec<_>>();
                if frame.minimum_turn(&child, min_edge) <= 0. {
                    return Err("Expected convex, outward faces".into());
                }
                out.push(
                    row.iter()
                        .map(|v| source.vertices.binary_search(v).unwrap())
                        .collect(),
                );
            }
        }
        Ok(out)
    }
}

/// Preserve the parent chart on a four-triangle fan with a new vertex
/// on the normal through the quad center. No inference from proximity.
/// The outer loop must retain its directed source vertices and coordinates.
///
/// ```
/// use sculta_core::{spatial::quad_fan_uv,math::Vec3};
/// let q=[Vec3::ZERO,Vec3::X,Vec3::X+Vec3::Y,Vec3::Y];
/// let points=[q[0],q[1],q[2],q[3],Vec3::new(0.5,0.5,0.2)];
/// let rows=[[0,1,4],[1,2,4],[4,2,3],[3,0,4]];
/// let uv=[[0.,0.],[1.,0.],[1.,1.],[0.,1.]];
/// let labels=[(0,0),(1,1),(2,2),(3,3)];
/// let result=quad_fan_uv(q,[0,1,2,3],(4,&labels),&points,rows,uv,1e-6).unwrap();
/// let mut stale=labels.to_vec();
/// stale.push((4,4));
/// assert!(quad_fan_uv(q,[0,1,2,3],(5,&stale),&points,rows,uv,1e-6).is_none());
/// assert_eq!(result[2],[[0.5,0.5],uv[2],uv[3]]);
/// ```
pub fn quad_fan_uv(
    source: [Vec3; 4],
    base: [usize; 4],
    labels: (usize, &[(usize, usize)]),
    points: &[Vec3],
    faces: [[usize; 3]; 4],
    uv: [[f32; 2]; 4],
    tolerance: f64,
) -> Option<[[[f32; 2]; 3]; 4]> {
    let remap = crate::boundary::ComponentRemap::new(labels.0, points.len(), labels.1).ok()?;
    let rim: [usize; 4] = remap.picks(&base).ok()?.try_into().ok()?;
    let pole = *faces[0].iter().find(|i| !rim.contains(i))?;
    if labels.1.iter().any(|&(v, _)| v == pole) {
        return None;
    }
    if !tolerance.is_finite() || tolerance < 0. {
        return None;
    }
    let frame =
        crate::boundary::PolygonFrame::measure(&source.map(Vec3::to_array), true, 1e-14).ok()?;
    if frame.minimum_turn(&source.map(Vec3::to_array), 0.) <= 0.
        || !crate::boundary::PackingError::convex_domain(&source, frame.normal, tolerance)
    {
        return None;
    }
    let offset = *points.get(pole)? - frame.center;
    if !offset.is_finite() || offset.cross(frame.normal).len() > tolerance {
        return None;
    }
    for (i, &v) in rim.iter().enumerate() {
        let d = *points.get(v)? - source[i];
        if rim[..i].contains(&v) || !d.is_finite() || d.len() > tolerance {
            return None;
        }
    }
    let mut seen = [false; 4];
    let center = crate::quad_refine::sample_rows(&uv, &[vec![0, 1, 2, 3]]).ok()?[0];
    let mut out = [[center; 3]; 4];
    for (row, target) in faces.iter().zip(&mut out) {
        let k = row.iter().position(|&i| i == pole)?;
        let i = rim.iter().position(|&i| i == row[(k + 1) % 3])?;
        if seen[i] || row[(k + 2) % 3] != rim[(i + 1) % 4] {
            return None;
        }
        seen[i] = true;
        target[(k + 1) % 3] = uv[i];
        target[(k + 2) % 3] = uv[(i + 1) % 4];
    }
    Some(out)
}

/// Source quads and resulting local loops for the removal of one
/// regular support. Distance is a diagnostic. Removing a bent side is
/// lossy even below a caller's display threshold.
///
/// ```
/// use sculta_core::{primitives::make_box,quad_ring::cut_quad_ring,spatial::{SupportRemoval,RemovedBand}};
/// let base=make_box(1.,1.,1.,0);
/// let cut=cut_quad_ring(&base,[0,1],&[0.5],1).unwrap();
/// let strip=SupportRemoval::inspect(&cut.mesh,cut.edges[0],Some(&cut.edges),12).unwrap();
/// assert!(strip.straight && strip.error==0.);
/// let kept=cut.source_faces.iter().enumerate().filter(|(i,_)|!strip.patch.ids.contains(i))
///     .map(|(i,&source)|(source,i)).collect::<Vec<_>>();
/// let band=RemovedBand{before:&(0..10).collect::<Vec<_>>(),after:&(0..6).collect::<Vec<_>>(),
///     points:&(0..8).map(|i|(i,i)).collect::<Vec<_>>(),faces:&kept,layers:Default::default()};
/// assert_eq!(band.donors(&cut.mesh,&base,12).unwrap().len(),4);
/// ```
pub struct SupportRemoval {
    pub patch: FacePatch,
    pub replacement: Vec<Vec<usize>>,
    pub error: f64,
    pub straight: bool,
    pub loop_ids: Vec<usize>,
    pub pairs: Vec<[usize; 2]>,
}

impl SupportRemoval {
    /// Compare the displayed deviation in the requested units. Keep the
    /// full-precision value available for subsequent geometry operations.
    pub fn deviation_report(
        &self,
        units: f64,
        places: usize,
        limit: f64,
        relative: Option<(f64, f64)>,
    ) -> Result<(f64, f64, bool), String> {
        if !units.is_finite() || units <= 0. || !limit.is_finite() || limit < 0. {
            return Err("invalid deviation scale or limit".into());
        }
        let raw = self.error * units;
        let display = MotionProfile::rounded(raw, places)?;
        let bound = match relative {
            Some((span, scale)) if span.is_finite() && span >= 0. && scale.is_finite() && scale >= 0. => {
                limit.min(span * scale)
            }
            Some(_) => return Err("invalid relative deviation limit".into()),
            None => limit,
        };
        Ok((raw, display, display <= bound))
    }

    /// Seed order determines the strip order. An explicit edge selection
    /// must describe exactly that cycle, with no extras or repetitions.
    pub fn inspect(
        mesh: &PolyMesh,
        seed: [usize; 2],
        expected: Option<&[[usize; 2]]>,
        limit: usize,
    ) -> Result<Self, String> {
        use std::collections::BTreeSet;
        let index =
            crate::quad_ring::QuadLoops::new(mesh.faces.iter().map(|q| q.verts.as_slice()))?;
        let path = index.trace(seed, limit)?;
        let ids = path.vertices;
        let mask = ids.iter().copied().collect::<BTreeSet<_>>();
        let key = |a: usize, b: usize| [a.min(b), a.max(b)];
        let cycle = crate::boundary::sides(&ids)
            .map(|(a, b)| key(a, b))
            .collect::<Vec<_>>();
        if let Some(selected) = expected {
            let set = selected
                .iter()
                .map(|&[a, b]| key(a, b))
                .collect::<BTreeSet<_>>();
            if selected.len() != cycle.len() || !cycle.iter().all(|e| set.contains(e)) {
                return Err("Selection is not exactly one closed quad loop".into());
            }
        }
        let graph = mesh.build_adjacency();
        let point = |i: usize| {
            mesh.verts
                .get(i)
                .copied()
                .filter(|v| v.is_finite())
                .ok_or("Missing support vertex")
        };
        let mut pairs = Vec::new();
        let mut rims = Vec::new();
        let mut error = 0f64;
        let mut straight = true;
        for [a, b] in cycle {
            let pair: [usize; 2] = graph
                .edge_faces
                .get(&(a, b))
                .ok_or("Missing support edge")?
                .as_slice()
                .try_into()
                .map_err(|_| "Expected two adjacent faces")?;
            let rim = patch_rim(&pair.map(|i| mesh.faces[i].verts.as_slice()), true)?;
            if rim.iter().filter(|&v| mask.contains(v)).count() != 2 {
                return Err("Support meets another edge of the patch".into());
            }
            for id in [a, b] {
                let i = rim
                    .iter()
                    .position(|&v| v == id)
                    .ok_or("Missing support corner")?;
                let origin = point(rim[(i + 5) % 6])?;
                let axis = point(rim[(i + 1) % 6])? - origin;
                let delta = point(id)? - origin;
                let dot = delta.dot(axis);
                let len2 = axis.len_sq();
                let t = (dot / len2.max(1e-15)).clamp(0., 1.);
                let distance = (delta - axis * t).len();
                if !distance.is_finite() || !len2.is_finite() {
                    return Err("Invalid support distance".into());
                }
                error = error.max(distance);
                straight &= dot > 0. && dot < len2 && axis.cross(delta).len() <= 1e-10 * len2;
            }
            pairs.push(pair);
            rims.push(rim);
        }
        let patches = pairs.iter().flatten().copied().collect::<Vec<_>>();
        let patch = FacePatch::read(mesh, &patches)?;
        let replacement = rims
            .iter()
            .map(|r| {
                r.iter()
                    .filter(|&v| !mask.contains(v))
                    .map(|v| patch.vertices.binary_search(v).unwrap())
                    .collect()
            })
            .collect();
        Ok(Self {
            patch,
            replacement,
            error,
            straight,
            loop_ids: ids,
            pairs,
        })
    }
}

/// Match a single removed cycle in the selected component, with exact
/// vertex identities and directed corner provenance after renumbering.
pub struct RemovedBand<'a> {
    pub before: &'a [usize],
    pub after: &'a [usize],
    pub points: &'a [(usize, usize)],
    pub faces: &'a [(usize, usize)],
    pub layers: BandLayers<'a>,
}
#[derive(Default)]
pub struct BandLayers<'a> {
    pub uv: Option<&'a [[f32; 2]]>,
    pub flags: Option<&'a [u32]>,
    pub normals: Option<&'a [[f32; 3]]>,
    pub colors: Option<&'a [[f32; 4]]>,
}

impl BandLayers<'_> {
    /// Check the same seam and straightness constraints before and after a removal.
    pub fn check(
        &self,
        old: &PolyMesh,
        strip: &SupportRemoval,
    ) -> Result<Vec<std::collections::BTreeMap<usize, usize>>, String> {
        use std::collections::{BTreeMap, BTreeSet};
        let removed = strip.loop_ids.iter().copied().collect::<BTreeSet<_>>();
        let mut total = 0;
        let offsets = old
            .faces
            .iter()
            .map(|q| {
                let s = total;
                total += q.verts.len();
                s
            })
            .collect::<Vec<_>>();
        if [
            self.flags.map(<[_]>::len),
            self.normals.map(<[_]>::len),
            self.colors.map(<[_]>::len),
            self.uv.map(<[_]>::len),
        ]
        .into_iter()
        .flatten()
        .any(|len| len != total)
        {
            return Err("Incomplete dissolve corner data".into());
        }
        let mut out = Vec::new();
        for pair in &strip.pairs {
            let mut boundary = BTreeMap::new();
            let mut rows = [[0usize; 4]; 2];
            for (row, &i) in rows.iter_mut().zip(pair) {
                let face = &old.faces.get(i).ok_or("Missing support face")?.verts;
                if face.len() != 4 || face.iter().any(|&v| v >= old.verts.len()) {
                    return Err("Expected quad support".into());
                }
                let start = (0..4)
                    .find(|&k| !removed.contains(&face[k]) && removed.contains(&face[(k + 1) % 4]))
                    .ok_or("Missing boundary")?;
                for k in 0..4 {
                    let v = face[k];
                    let index = offsets[i] + k;
                    if removed.contains(&v) && removed.contains(&face[(k + 1) % 4]) {
                        if self.flags.is_some_and(|f| f[index] != 0) {
                            return Err("Cannot dissolve a marked seam or sharp edge".into());
                        }
                    } else {
                        boundary.insert(v, index);
                    }
                }
                *row = std::array::from_fn(|k| offsets[i] + (start + k) % 4);
            }
            let first = rows[0][0];
            if rows.iter().flatten().any(|&i| {
                self.normals.is_some_and(|a| a[i] != a[first])
                    || self.colors.is_some_and(|a| a[i] != a[first])
            }) {
                return Err("Dissolve requires uniform colors and normals across each pair".into());
            }
            let [left, mut right] = rows;
            right.rotate_left(2);
            if self
                .flags
                .is_some_and(|f| f[left[0]] != f[right[0]] || f[left[2]] != f[right[2]])
            {
                return Err("Dissolve would merge differently marked boundary segments".into());
            }
            if let Some(uv) = self.uv {
                if rows.iter().flatten().any(|&i| uv[i] != uv[first]) {
                    let [l, r] = pair.map(|i| old.faces[i].verts.as_slice());
                    let [a, m, n, d] = left.map(|k| l[k - offsets[pair[0]]]);
                    let [u, b, c, v] = right.map(|k| r[k - offsets[pair[1]]]);
                    if u != m || v != n {
                        return Err("Invalid shared side".into());
                    }
                    let pts = [a, b, c, d, m, n].map(|i| old.verts[i]);
                    crate::quad_ring::dissolved_quad_uvs(
                        pts,
                        left.map(|k| uv[k]),
                        right.map(|k| uv[k]),
                    )
                    .ok_or("Dissolve would remove a UV seam or change the chart")?;
                }
            }

            out.push(boundary);
        }
        if !strip.straight {
            return Err("Dissolve cannot merge a bent boundary".into());
        }
        Ok(out)
    }
}

impl RemovedBand<'_> {
    /// For each new face, return its two source polygons and source corner
    /// indices in the order of the new polygon.
    pub fn donors(
        &self,
        old: &PolyMesh,
        new: &PolyMesh,
        limit: usize,
    ) -> Result<Vec<(usize, [usize; 2], [usize; 4])>, String> {
        use std::collections::{BTreeMap, BTreeSet};
        let Some(n) = old.verts.len().checked_sub(new.verts.len()) else {
            return Err("Unexpected added points".into());
        };
        if !(3..=limit).contains(&n)
            || self.points.len() != new.verts.len()
            || old.faces.len() != new.faces.len() + n
            || self.faces.len() + n != new.faces.len()
        {
            return Err("Expected one removed loop".into());
        }
        crate::boundary::ComponentRemap::new(old.verts.len(), new.verts.len(), self.points)?;
        crate::boundary::ComponentRemap::new(old.faces.len(), new.faces.len(), self.faces)?;
        let mut labels = vec![0; new.verts.len()];
        for &(j, i) in self.points {
            if old.verts[i] != new.verts[j] {
                return Err("Support removal moved a retained point".into());
            }
            labels[j] = i;
        }
        let kept = labels.iter().copied().collect::<BTreeSet<_>>();
        let before = self.before.iter().copied().collect::<BTreeSet<_>>();
        let mut removed = BTreeSet::new();
        for &i in &before {
            let row = &old.faces.get(i).ok_or("Missing source face")?.verts;
            removed.extend(row.iter().copied().filter(|v| !kept.contains(v)));
        }
        if removed.len() != n {
            return Err("Incomplete loop membership".into());
        }
        let edges = old
            .build_adjacency()
            .edge_faces
            .keys()
            .filter(|(a, b)| removed.contains(a) && removed.contains(b))
            .map(|&(a, b)| [a, b])
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        if edges.len() != n {
            return Err("Expected one regular support".into());
        }
        let strip = SupportRemoval::inspect(old, edges[0], Some(&edges), limit)?;
        let boundaries = self.layers.check(old, &strip)?;
        let known = self.faces.iter().map(|&(j, _)| j).collect::<BTreeSet<_>>();
        let mut used = self.faces.iter().map(|&(_, i)| i).collect::<BTreeSet<_>>();
        let mut targets = BTreeMap::new();
        for &j in self.after {
            if known.contains(&j) {
                continue;
            }
            let key = patch_key(
                &new.faces.get(j).ok_or("Missing target face")?.verts,
                &labels,
            )?;
            if targets.insert(key, j).is_some() {
                return Err("Ambiguous target quad".into());
            }
        }
        let mut out = Vec::new();
        for ((pair, q), boundary) in strip.pairs.iter().zip(&strip.replacement).zip(boundaries) {
            let key = patch_key(q, &strip.patch.vertices)?;
            let j = targets.remove(&key).ok_or("Missing directed output quad")?;
            if pair.iter().any(|i| !before.contains(i) || !used.insert(*i)) {
                return Err("Overlapping or unrelated support faces".into());
            }
            let indices = new.faces[j]
                .verts
                .iter()
                .map(|&v| {
                    boundary
                        .get(&labels[v])
                        .copied()
                        .ok_or("Missing boundary donor")
                })
                .collect::<Result<Vec<_>, _>>()?;
            out.push((
                j,
                *pair,
                indices.try_into().map_err(|_| "Expected one quad")?,
            ))
        }
        if !targets.is_empty() || used.len() != old.faces.len() {
            return Err("Incomplete dissolve coverage".into());
        }
        Ok(out)
    }
}
/// Sample uniformly spaced signed offsets along a normalized interval.
/// The region is relative to the bounds. A missing dimension lies at 0.5.
/// The optional parabolic envelope falls to zero on the two transverse
/// boundaries. Offsets and threshold use the caller's displacement units.
///
/// ```
/// use sculta_core::{spatial::profile_offsets,math::Vec3};
/// let points=[Vec3::ZERO,Vec3::Y*0.5,Vec3::Y];
/// let shifts=profile_offsets(&points,[1,2],[[0.;3],[1.;3]],&[0.,0.,2.,4.],true,0.01).unwrap();
/// assert_eq!(shifts,vec![(1,Vec3::Z),(2,Vec3::Z*4.)]);
/// ```
pub fn profile_offsets(
    points: &[Vec3],
    [along, axis]: [usize; 2],
    region: [[f64; 3]; 2],
    samples: &[f64],
    fade: bool,
    minimum: f64,
) -> Result<Vec<(usize, Vec3)>, String> {
    if along >= 3
        || axis >= 3
        || along == axis
        || samples.len() < 2
        || samples.iter().any(|d| !d.is_finite())
        || !minimum.is_finite()
        || minimum < 0.
        || (0..3)
            .any(|i| !(0. <= region[0][i] && region[0][i] < region[1][i] && region[1][i] <= 1.))
    {
        return Err("Invalid displacement profile".into());
    }
    let bounds = Envelope::measure(points.iter().copied())?;
    let size = bounds.size.to_array();
    if size[along] < 1e-8 {
        return Err("No span along profile direction".into());
    }
    let coords = bounds
        .unit_points(points, f64::MIN_POSITIVE, false)?
        .into_iter()
        .map(|p| {
            let a = p.to_array();
            Vec3::from_array(std::array::from_fn(|i| {
                let v = if size[i] == 0. { 0.5 } else { a[i] };
                (v - region[0][i]) / (region[1][i] - region[0][i])
            }))
        })
        .collect::<Vec<_>>();
    let inside = region_mask(
        &coords,
        &[Aabb {
            min: Vec3::ZERO,
            max: Vec3::new(1., 1., 1.),
        }],
        1e-7,
    )?;
    let unit = [Vec3::X, Vec3::Y, Vec3::Z][axis];
    let n = samples.len() - 1;
    let mut out = Vec::new();
    for (i, p) in coords.iter().enumerate() {
        if !inside[i] {
            continue;
        }
        let local = p.to_array();
        let s = local[along].clamp(0., 1.) * n as f64;
        let left = (s as usize).min(n - 1);
        let mut offset = if s >= n as f64 {
            samples[n]
        } else {
            samples[left] + (samples[left + 1] - samples[left]) * (s - left as f64)
        };
        if fade {
            let t = local[3 - along - axis];
            offset *= 4. * t * (1. - t);
        }
        if !offset.is_finite() {
            return Err("Profile displacement overflow".into());
        }
        if offset.abs() >= minimum {
            out.push((i, unit * offset))
        }
    }
    Ok(out)
}

/// An alternative tiling of a disk. Indices after the input positions
/// refer to added samples, in order. The original boundary is immutable.
pub struct PatchSupport {
    pub kind: &'static str,
    pub added: Vec<Vec3>,
    pub faces: Vec<Vec<usize>>,
}

impl PatchSupport {
    /// Rank ordinary internal edges by increasing cosine, then face and edge
    /// IDs. Optionally require the picked face and allow one adjacent extension.
    pub fn regions(
        points: &[Vec3],
        rows: &[&[usize]],
        scope: &[usize],
        anchor: Option<usize>,
        cosine: f64,
        budgets: [usize; 3],
    ) -> Result<Vec<Vec<usize>>, String> {
        use crate::boundary::{PolygonFrame, polygon_edges};
        use std::collections::{BTreeSet, HashMap};
        if !(-1.0..=1.0).contains(&cosine)
            || anchor.is_some_and(|i| i >= rows.len())
            || scope.iter().any(|&i| i >= rows.len())
        {
            return Err("invalid support scope".into());
        }
        let graph = polygon_edges(rows.iter().copied())?;
        let mut allowed = BTreeSet::new();
        if let Some(hit) = anchor {
            for owners in &graph.owners {
                if owners.contains(&hit) {
                    allowed.extend(owners.iter().copied());
                }
            }
        } else {
            allowed.extend(scope.iter().copied());
        }
        let mut normals = HashMap::new();
        let mut quads = Vec::new();
        for i in allowed {
            let face = rows[i];
            if !(3..=4).contains(&face.len()) {
                continue;
            }
            if face.len() == 4 {
                quads.push(i);
            }
            let xyz = face
                .iter()
                .map(|&v| {
                    points
                        .get(v)
                        .map(|p| p.to_array())
                        .ok_or("missing support vertex")
                })
                .collect::<Result<Vec<_>, _>>()?;
            normals.insert(i, PolygonFrame::measure(&xyz, true, 1e-14)?.normal);
        }
        let mut ordered = Vec::new();
        for (&edge, owners) in graph.edges.iter().zip(&graph.owners) {
            let &[a, b] = owners.as_slice() else {
                continue;
            };
            if anchor.is_some_and(|i| i != a && i != b) {
                continue;
            }
            let (Some(x), Some(y)) = (normals.get(&a), normals.get(&b)) else {
                continue;
            };
            let score = x.dot(*y);
            if score >= cosine {
                ordered.push((score, [a.min(b), a.max(b)], edge));
            }
        }
        ordered.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        ordered.truncate(budgets[0]);
        let mut regions = ordered.iter().map(|x| x.1.to_vec()).collect::<Vec<_>>();
        let mut seen = BTreeSet::new();
        for &(_, pair, edge) in ordered.iter().take(budgets[1]) {
            if pair.iter().all(|i| quads.binary_search(i).is_ok()) {
                let strip = grow_quad_strip(rows, &quads, pair, edge, 3)?;
                let mut key = strip.clone();
                key.sort_unstable();
                if strip.len() > 2 && seen.insert(key) {
                    regions.push(strip);
                }
            }
        }
        if anchor.is_some() {
            let mut triples = BTreeSet::new();
            let mut start = vec![0usize];
            for q in rows {
                start.push(start.last().unwrap() + q.len());
            }
            for (_, pair, _) in ordered {
                for j in pair {
                    for &e in &graph.corner_edges[start[j]..start[j + 1]] {
                        for &k in &graph.owners[e] {
                            if !pair.contains(&k) && (3..=4).contains(&rows[k].len()) {
                                let mut triple = [pair[0], pair[1], k];
                                triple.sort_unstable();
                                triples.insert(triple);
                            }
                        }
                    }
                }
            }
            regions.extend(triples.into_iter().take(budgets[2]).map(|q| q.to_vec()));
        }
        Ok(regions)
    }

    /// Interpolate between opposing chains with fixed end displacements,
    /// or connect alternate corners to an offset barycentre. Positive depth
    /// follows the oriented rim. Exclude unchanged interior tilings.
    pub fn layouts(
        points: &[Vec3],
        rows: &[&[usize]],
        depth: f64,
        cosine: f64,
        min_edge: f64,
        min_turn: f64,
        scale: f64,
    ) -> Result<Vec<Self>, String> {
        use crate::boundary::PolygonFrame;
        use std::collections::BTreeSet;
        if !depth.is_finite()
            || !(-1.0..=1.0).contains(&cosine)
            || !min_edge.is_finite()
            || min_edge <= 0.
            || !(0.0..=1.0).contains(&min_turn)
            || !scale.is_finite()
            || scale <= 0.
        {
            return Err("invalid disk thresholds".into());
        }
        let Ok(rim) = patch_rim(rows, false) else {
            return Ok(vec![]);
        };
        let count = rim.len();
        if !(4..=16).contains(&count) {
            return Ok(vec![]);
        }
        let coords = |q: &[usize]| {
            q.iter()
                .map(|&i| {
                    points
                        .get(i)
                        .map(|p| p.to_array())
                        .ok_or("missing disk vertex")
                })
                .collect::<Result<Vec<_>, _>>()
        };
        let xyz = coords(&rim)?;
        let frame = PolygonFrame::measure(&xyz, true, 1e-14)?;
        for q in rows {
            if PolygonFrame::measure(&coords(q)?, true, 1e-14)?
                .normal
                .dot(frame.normal)
                < cosine
            {
                return Ok(vec![]);
            }
        }
        let offset = frame.normal * depth;
        let base = points.len();
        let interior = rows.iter().any(|q| q.iter().any(|i| !rim.contains(i)));
        let accept = |added: Vec<Vec3>,
                      faces: Vec<Vec<usize>>,
                      kind|
         -> Result<Option<Self>, String> {
            let at = |i: usize| if i < base { points[i] } else { added[i - base] };
            for face in &faces {
                let polygon = face.iter().map(|&i| at(i).to_array()).collect::<Vec<_>>();
                if polygon.iter().flatten().any(|v| !v.is_finite()) {
                    return Err("invalid support position".into());
                }
                if frame.minimum_turn(&polygon, min_edge) <= min_turn {
                    return Ok(None);
                }
            }
            if interior && faces.len() == rows.len() {
                let key = |q: &[usize]| {
                    q.iter()
                        .map(|&i| grid_cell(at(i), scale).map(crate::import::exact_position_key))
                        .collect::<Result<BTreeSet<_>, _>>()
                };
                let before = rows
                    .iter()
                    .map(|q| key(q))
                    .collect::<Result<BTreeSet<_>, _>>()?;
                let after = faces
                    .iter()
                    .map(|q| key(q))
                    .collect::<Result<BTreeSet<_>, _>>()?;
                if before == after {
                    return Ok(None);
                }
            }
            Ok(Some(Self { kind, added, faces }))
        };
        let mut result = Vec::new();
        if count >= 8 && count % 2 == 0 {
            let w = count / 2 - 2;
            for shift in 0..count / 2 {
                let corner = |i: usize| rim[(i + shift) % count];
                let top = (0..=w).map(corner).collect::<Vec<_>>();
                let bottom = (0..=w).map(|i| corner(count - 2 - i)).collect::<Vec<_>>();
                let left = corner(count - 1);
                let right = corner(w + 1);
                let mid = |i: usize| (points[top[i]] + points[bottom[i]]) * 0.5;
                let start = points[left] - mid(0);
                let end = points[right] - mid(w);
                let added = (1..w)
                    .map(|i| {
                        let t = i as f64 / w as f64;
                        mid(i) + start * (1. - t) + end * t + offset * (4. * t * (1. - t))
                    })
                    .collect::<Vec<_>>();
                let mut center = vec![left];
                center.extend(base..base + added.len());
                center.push(right);
                let mut faces = Vec::new();
                for (a, b) in [(&top, &center), (&center, &bottom)] {
                    for i in 0..w {
                        faces.push(vec![a[i], a[i + 1], b[i + 1], b[i]]);
                    }
                }
                result.extend(accept(added, faces, "grid")?);
            }
        }
        if !interior && count <= 8 {
            result.extend(
                patch_layouts(points, rows, min_edge, 0.02)?
                    .into_iter()
                    .map(|faces| Self {
                        kind: "reroute",
                        added: vec![],
                        faces,
                    }),
            );
        }
        if count >= 5 {
            let pole = frame.center + offset;
            for shift in 0..if count % 2 == 0 { 2 } else { count } {
                let mut faces = Vec::new();
                for i in (0..count).step_by(2) {
                    let mut q = (i..=(i + 2).min(count))
                        .map(|j| rim[(shift + j) % count])
                        .collect::<Vec<_>>();
                    q.push(base);
                    faces.push(q);
                }
                result.extend(accept(vec![pole], faces, "support")?);
            }
        }
        Ok(result)
    }
}

/// Envelope of the original edge crossings at each normalized station.
/// Include the lower endpoint only. Empty cuts retain their station index.
pub fn edge_sections(
    points: &[Vec3],
    edges: &[[usize; 2]],
    axis: usize,
    stations: &[f64],
) -> Result<Vec<Option<Envelope>>, String> {
    let bounds = Envelope::measure(points.iter().copied())?;
    if axis >= 3 || edges.iter().flatten().any(|&v| v >= points.len()) {
        return Err("invalid section axis or endpoint".into());
    }
    let coord = |p: Vec3| p.to_array()[axis];
    stations
        .iter()
        .map(|&s| {
            let level = coord(bounds.bounds.min) + s * coord(bounds.size);
            if !level.is_finite() {
                return Err("invalid section level".into());
            }
            let mut hits = edges
                .iter()
                .filter_map(|&[a, b]| {
                    let (p, q) = (points[a], points[b]);
                    if (coord(p) <= level) == (coord(q) <= level) {
                        return None;
                    }
                    Some(p + (q - p) * ((level - coord(p)) / (coord(q) - coord(p))))
                })
                .peekable();
            if hits.peek().is_none() {
                Ok(None)
            } else {
                Envelope::measure(hits).map(Some)
            }
        })
        .collect()
}

/// Matched disjoint quadrilaterals with consistent normal displacement.
pub struct QuadDisplacement {
    pub min_edge: f64,
    pub median: f64,
}

impl QuadDisplacement {
    /// For each face use the strongest fully sampled field, preserving the
    /// first field on ties. Measure each face in its own winding.
    pub fn measure(
        points: &[Vec3],
        quads: &[[usize; 4]],
        motions: &[Vec<(usize, Vec3)>],
        floor: f64,
    ) -> Result<Option<Self>, String> {
        use std::collections::{BTreeMap, BTreeSet};
        let mut fields = Vec::new();
        for motion in motions {
            let mut field = BTreeMap::new();
            for &(id, v) in motion {
                if id >= points.len() || !v.is_finite() || field.insert(id, v).is_some() {
                    return Err("invalid displacement field".into());
                }
            }
            fields.push(field);
        }
        let mut used = BTreeSet::new();
        let mut min_edge = f64::INFINITY;
        let mut depths = Vec::new();
        for &face in quads {
            if face.iter().any(|&i| i >= points.len()) {
                return Err("missing quad vertex".into());
            }
            if face.iter().any(|&i| !used.insert(i)) {
                return Ok(None);
            }
            let normal = quad_direction(face.map(|i| points[i].to_array()), floor)?;
            let mut best: f64 = 0.;
            for field in &fields {
                if face.iter().all(|i| field.contains_key(i)) {
                    let depth = face.iter().map(|i| field[i].dot(normal)).sum::<f64>() * 0.25;
                    if !depth.is_finite() {
                        return Err("invalid projected displacement".into());
                    }
                    if depth.abs() > best.abs() {
                        best = depth;
                    }
                }
            }
            if best == 0. {
                return Ok(None);
            }
            depths.push(best);
            for j in 0..4 {
                min_edge = min_edge.min((points[face[j]] - points[face[(j + 1) % 4]]).len());
            }
        }
        let n = depths.len();
        if n == 0 {
            return Ok(None);
        }
        depths.sort_unstable_by(f64::total_cmp);
        if depths[0] * depths[n - 1] <= 0. {
            return Ok(None);
        }
        let median = (depths[(n - 1) / 2] + depths[n / 2]) * 0.5;
        if !median.is_finite() || !min_edge.is_finite() {
            return Err("invalid quad measurements".into());
        }
        Ok(Some(Self { min_edge, median }))
    }
}

/// A quadrilateral with two opposite sides shared by editable neighbours.
pub struct QuadSupport {
    pub face: usize,
    pub edges: [[usize; 2]; 2],
    pub center: Vec3,
    pub normal: Vec3,
    pub width: f64,
    pub folded: bool,
    pub score: f64,
}

/// Geometric and topological constraints in the source coordinate frame.
pub struct QuadQuery<'a> {
    pub face: Option<usize>,
    pub allowed: Option<&'a [usize]>,
    pub obstacles: &'a [Aabb],
    pub margin: f64,
    pub target: Option<Vec3>,
    pub alignment: Option<Vec3>,
    pub min_edge: f64,
    pub min_area: f64,
    pub plane_tolerance: f64,
    pub direction_weight: f64,
}

impl QuadSupport {
    /// Preserve the source tessellation on a warped face. The central fan
    /// and the trimmed frame each lie within the original pair of triangles.
    pub fn charts(
        points: [Vec3; 4],
        ids: [usize; 4],
        saved: Option<[[usize; 3]; 2]>,
        fraction: f64,
        min_edge: f64,
        min_turn: f64,
    ) -> Result<[PatchSupport; 2], String> {
        use crate::boundary::{PolygonFrame, quad_vector};
        let xyz = points.map(Vec3::to_array);
        let mut frame = PolygonFrame::measure(&xyz, true, 1e-14)?;
        let vector = Vec3::from_array(quad_vector(xyz));
        let area = vector.len();
        if !fraction.is_finite()
            || !(0. < fraction && fraction < 1.)
            || !area.is_finite()
            || area == 0.
            || !min_edge.is_finite()
            || min_edge <= 0.
            || !(0.0..=1.0).contains(&min_turn)
        {
            return Err("invalid support chart".into());
        }
        frame.normal = vector / area;
        if frame.minimum_turn(&xyz, min_edge) <= min_turn {
            return Err("nonconvex support chart".into());
        }
        let mut order = ids;
        order.sort_unstable();
        if order.windows(2).any(|p| p[0] == p[1]) {
            return Err("duplicate support corner".into());
        }
        let rim = ids.map(|i| order.binary_search(&i).unwrap());
        let mut triangles = if let Some(pair) = saved {
            pair
        } else {
            crate::boundary::CornerTriangulator::default()
                .triangles(&xyz)?
                .as_slice()
                .try_into()
                .map_err(|_| "missing quad tessellation")?
        };
        // A saved draw stream can have the opposite winding. Reverse each
        // triplet as a whole, keeping its position in the draw stream.
        let mut sides = std::collections::BTreeSet::new();
        for tri in triangles {
            for k in 0..3 {
                let u = tri[k];
                let v = tri[(k + 1) % 3];
                if u >= 4 || u == v || !sides.insert((u, v)) {
                    return Err("invalid quad triangle".into());
                }
            }
        }
        let forward = sides.contains(&(0, 1));
        for u in 0..4 {
            let v = (u + 1) % 4;
            if !sides.remove(&if forward { (u, v) } else { (v, u) }) {
                return Err("invalid quad perimeter".into());
            }
        }
        if sides
            .iter()
            .any(|&(u, v)| !sides.contains(&(v, u)) || (u + 2) % 4 != v)
        {
            return Err("invalid shared diagonal".into());
        }
        if !forward {
            for tri in &mut triangles {
                tri.reverse();
            }
        }
        let [a, b] = &triangles;
        let shared = a
            .iter()
            .filter(|i| b.contains(i))
            .copied()
            .collect::<Vec<_>>();
        let [i, j] = shared.as_slice() else {
            return Err("missing quad diagonal".into());
        };
        let pivot = (points[*i] + points[*j]) * 0.5;
        let mut fan = Vec::new();
        let mut panels = Vec::new();
        for i in 0..4 {
            let j = (i + 1) % 4;
            fan.push(vec![rim[i], rim[j], 4]);
            panels.push(vec![rim[i], rim[j], j + 4, i + 4]);
        }
        for tri in triangles {
            panels.push(tri.map(|i| 4 + i).to_vec());
        }
        Ok([
            PatchSupport {
                kind: "fan",
                added: vec![pivot],
                faces: fan,
            },
            PatchSupport {
                kind: "frame",
                added: points.map(|p| p + (pivot - p) * fraction).to_vec(),
                faces: panels,
            },
        ])
    }

    fn is_folded(points: [Vec3; 4], tolerance: f64) -> bool {
        let vector = Vec3::from_array(crate::boundary::polygon_vector(
            points.into_iter().map(Vec3::to_array), true,
        ));
        let mut span = 0f64;
        let mut error = 0f64;
        for p in points {
            let delta = p - points[0];
            span = span.max(delta.len());
            error = error.max(delta.dot(vector).abs());
        }
        error > span * vector.len() * tolerance
    }

    /// Recover fan or frame corner values after a uniform normal lift.
    /// The directed perimeter fixes the identity of each inner vertex. Prove
    /// the replacement against the original tessellation before interpolation.
    pub fn lifted_chart_uv(
        source: [Vec3; 4],
        base: [usize; 4],
        retained: (usize, &[(usize, usize)]),
        saved: [[usize; 3]; 2],
        uv: [[f32; 2]; 4],
        points: &[Vec3],
        rows: &[Vec<usize>],
        fraction: f64,
        tolerance: f64,
        plane_tolerance: f64,
    ) -> Option<Vec<Vec<[f32; 2]>>> {
        if !matches!(rows.len(), 4 | 6) || !plane_tolerance.is_finite() || plane_tolerance < 0.
            || (rows.len() == 4 && !Self::is_folded(source, plane_tolerance))
            || !tolerance.is_finite() || tolerance < 0.
            || !uv.iter().flatten().all(|v| v.is_finite())
        {
            return None;
        }
        let labels = crate::boundary::ComponentRemap::new(retained.0, points.len(), retained.1).ok()?;
        let rim: [usize; 4] = labels.picks(&base).ok()?.try_into().ok()?;
        let [fan, frame] = Self::charts(source, [0, 1, 2, 3], Some(saved), fraction, 1e-14, 0.).ok()?;
        let mut ids = rim.to_vec();
        for i in 0..4 {
            let outer = *points.get(rim[i])? - source[i];
            if !outer.is_finite() || outer.len() > tolerance {
                return None;
            }
        }
        let plan = if rows.len() == 4 {
            let pole = *rows[0].iter().find(|id| !rim.contains(id))?;
            if retained.1.iter().any(|&(v, _)| v == pole) {
                return None;
            }
            ids.push(pole);
            fan
        } else {
            for i in 0..4 {
                let inner = rows.iter().filter(|row| row.len() == 4).find_map(|row| {
                    let k = row.iter().position(|&id| id == rim[i])?;
                    (row[(k + 1) % 4] == rim[(i + 1) % 4]).then_some(row[(k + 3) % 4])
                })?;
                if ids.contains(&inner) || retained.1.iter().any(|&(v, _)| v == inner) {
                    return None;
                }
                ids.push(inner);
            }
            frame
        };
        let normal = Vec3::from_array(crate::boundary::quad_vector(source.map(Vec3::to_array)));
        let lift = *points.get(ids[4])? - plan.added[0];
        if !lift.is_finite() || lift.cross(normal).len() > tolerance * normal.len() {
            return None;
        }
        for (&id, &base) in ids[4..].iter().zip(&plan.added) {
            let drift = *points.get(id)? - base - lift;
            if !drift.is_finite() || drift.len() > tolerance {
                return None;
            }
        }
        let mut values = uv.to_vec();
        let diagonal: Vec<_> = saved[0].iter().filter(|k| saved[1].contains(k)).collect();
        let [a, b] = diagonal[..] else { return None };
        let midpoint: [f64; 2] = std::array::from_fn(|axis| {
            (uv[*a][axis] as f64 + uv[*b][axis] as f64) * 0.5
        });
        if rows.len() == 4 {
            values.push(midpoint.map(|v| v as f32));
        } else {
            for corner in uv {
                values.push(std::array::from_fn(|axis| {
                    let v = corner[axis] as f64;
                    (v + fraction * (midpoint[axis] - v)) as f32
                }));
            }
        }
        let mut expected = plan.faces;
        let mut out = Vec::new();
        for row in rows {
            let local = row.iter().map(|id| ids.iter().position(|j| j == id))
                .collect::<Option<Vec<_>>>()?;
            let index = expected.iter().position(|face| {
                face.len() == local.len() && (0..face.len()).any(|start| {
                    face.iter().cycle().skip(start).take(face.len()).eq(&local)
                })
            })?;
            expected.swap_remove(index);
            out.push(local.iter().map(|&i| values[i]).collect());
        }
        Some(out)
    }

    /// Keep mesh and edge order on ties. Without an explicit target, prefer
    /// planar donors with planar neighbours, then larger projected areas.
    pub fn ranked(
        points: &[Vec3],
        rows: &[&[usize]],
        query: &QuadQuery,
    ) -> Result<Vec<Self>, String> {
        use crate::boundary::{polygon_edges, quad_vector};
        use std::collections::BTreeSet;
        if points.iter().any(|p| !p.is_finite())
            || rows.iter().any(|q| q.iter().any(|&i| i >= points.len()))
            || query.face.is_some_and(|i| i >= rows.len())
            || query.target.is_some_and(|p| !p.is_finite())
            || query.alignment.is_some_and(|p| !p.is_finite())
            || query.obstacles.iter().any(|b| !b.is_valid())
            || [
                query.margin,
                query.min_edge,
                query.min_area,
                query.plane_tolerance,
                query.direction_weight,
            ]
            .iter()
            .any(|x| !x.is_finite() || *x < 0.)
            || query.min_area == 0.
        {
            return Err("invalid quad search".into());
        }
        let graph = polygon_edges(rows.iter().copied())?;
        let scope = query
            .allowed
            .map(|s| s.iter().copied().collect::<BTreeSet<_>>());
        let eligible = |i: usize| scope.as_ref().is_none_or(|s| s.contains(&i));
        let mut folded = vec![false; rows.len()];
        if query.target.is_none() {
            for (i, &q) in rows.iter().enumerate() {
                if q.len() != 4 {
                    continue;
                }
                folded[i] = Self::is_folded(
                    [points[q[0]], points[q[1]], points[q[2]], points[q[3]]],
                    query.plane_tolerance,
                );
            }
        }
        let mut result = Vec::new();
        let mut corner = 0;
        for (i, &row) in rows.iter().enumerate() {
            let start = corner;
            corner += row.len();
            if query.face.is_some_and(|id| id != i) || !eligible(i) {
                continue;
            }
            let Ok(ids) = <[usize; 4]>::try_from(row) else {
                continue;
            };
            let p = ids.map(|j| points[j]);
            let width = (0..4)
                .map(|k| (p[k] - p[(k + 1) % 4]).len())
                .fold(f64::INFINITY, f64::min);
            if width < query.min_edge {
                continue;
            }
            let vector = Vec3::from_array(quad_vector(p.map(Vec3::to_array)));
            let area = vector.len();
            if !area.is_finite() || !width.is_finite() {
                return Err("unrepresentable quad".into());
            }
            if area < query.min_area {
                continue;
            }
            let bounds = Envelope::measure(p)?.bounds;
            if query
                .obstacles
                .iter()
                .any(|b| bounds.overlaps(b, query.margin))
            {
                continue;
            }
            let center = centroid(&p.map(Vec3::to_array));
            for j in 0..2 {
                let sides = [j, j + 2];
                let owners = sides.map(|k| &graph.owners[graph.corner_edges[start + k]]);
                if owners.iter().any(|pair| {
                    pair.len() != 2
                        || pair
                            .iter()
                            .any(|&id| !eligible(id) || !(3..=4).contains(&rows[id].len()))
                }) {
                    continue;
                }
                let adjacent = owners
                    .iter()
                    .any(|pair| pair.iter().any(|&id| id != i && folded[id]));
                let edges = sides.map(|k| [ids[k], ids[(k + 1) % 4]]);
                let [a, b] = edges.map(|[u, v]| (points[u] + points[v]) * 0.5);
                let d = b - a;
                let length = d.len();
                let score = if let Some(target) = query.target {
                    let align = query
                        .alignment
                        .map_or(0., |axis| d.dot(axis).abs() / length.max(1e-9));
                    (center - target).len() + width * query.direction_weight * (1. - align)
                } else {
                    0.
                };
                if !score.is_finite() || !length.is_finite() {
                    return Err("invalid support rank".into());
                }
                result.push((
                    adjacent,
                    area,
                    length,
                    Self {
                        face: i,
                        edges,
                        center,
                        normal: vector / area,
                        width,
                        folded: folded[i],
                        score,
                    },
                ));
            }
        }
        result.sort_by(|a, b| {
            if query.target.is_some() {
                a.3.score.total_cmp(&b.3.score)
            } else {
                a.3.folded
                    .cmp(&b.3.folded)
                    .then(a.0.cmp(&b.0))
                    .then(b.1.total_cmp(&a.1))
                    .then(b.2.total_cmp(&a.2))
            }
        });
        Ok(result.into_iter().map(|r| r.3).collect())
    }
}

/// Ordered component statistics. Do not recover the total by multiplying a
/// rounded mean; both are independently consumed by downstream measurements.
pub struct SampleStatistics {
    pub envelope: Envelope,
    pub total: Vec3,
    pub mean: Vec3,
}
impl SampleStatistics {
    pub fn measure(samples: &[[f64; 3]]) -> Result<Self, String> {
        let mut total = Vec3::ZERO;
        let envelope = Envelope::measure(samples.iter().map(|&p| {
            let v = Vec3::from_array(p);
            total += v;
            v
        }))?;
        if samples.is_empty() || !total.is_finite() {
            return Err("undefined component sum".into());
        }
        Ok(Self {
            envelope,
            total,
            mean: total / samples.len() as f64,
        })
    }
}

/// Projected polygon areas and directed normal angles, using a local
/// origin to retain precision on distant meshes.
pub struct RingMeasure {
    vector: Vec3,
    pub area: f64,
}
impl RingMeasure {
    pub fn read(ring: &[[f64; 3]]) -> Result<Self, String> {
        let vector = Vec3::from_array(crate::boundary::polygon_vector(ring.iter().copied(), true));
        let area = vector.len() / 2.;
        if ring.len() < 3 || !area.is_finite() {
            return Err("invalid area witness".into());
        }
        Ok(Self { vector, area })
    }
    pub fn angle(&self, other: &Self) -> Result<Option<f64>, String> {
        let product = self.vector.len() * other.vector.len();
        if product == 0. {
            return Ok(None);
        }
        let cosine = self.vector.dot(other.vector) / product;
        if !cosine.is_finite() {
            return Err("invalid angle witness".into());
        }
        Ok(Some(cosine.clamp(-1., 1.).acos()))
    }
}

impl Envelope {
    /// Clip a cubic window to fractional coordinates. A flat axis has no
    /// location within the interval, so it retains the entire unit range.
    pub fn clipped_window(&self, center: Vec3, span: f64) -> Result<Aabb, String> {
        if !span.is_finite() || span < 0. || !center.is_finite() {
            return Err("invalid section window".into());
        }
        let half = Vec3::from_array([span / 2.; 3]);
        let origin = self.bounds.min;
        let size = self.size.to_array();
        let project = |p: Vec3, flat: f64| -> Result<Vec3, String> {
            if !p.is_finite() {
                return Err("invalid window endpoint".into());
            }
            let delta = (p - origin).to_array();
            Ok(Vec3::from_array(std::array::from_fn(|i| {
                if size[i] > 0. {
                    (delta[i] / size[i]).clamp(0., 1.)
                } else {
                    flat
                }
            })))
        };
        Ok(Aabb {
            min: project(center - half, 0.)?,
            max: project(center + half, 1.)?,
        })
    }
}

/// Characterize an ordered selection using the summed oriented area
/// vector, or the first shortest extent with an oblique offset for a cloud.
pub struct SelectionFrame {
    pub center: Vec3,
    pub diagonal: f64,
    pub direction: Vec3,
}
/// Rank orthogonal views by visible motion relative to the projected crop.
/// A tied score prefers the larger caller-supplied direction key.
pub fn projected_views(
    scene: [[f64; 3]; 2],
    focus: [[f64; 3]; 2],
    motion: [f64; 3],
    direction_keys: [[usize; 2]; 3],
    limits: [f64; 3],
) -> Result<[(usize, f64); 2], String> {
    let [minimum, padding, context] = limits;
    let [origin, size] = scene;
    let [center, extent] = focus;
    if limits.iter().any(|v| !v.is_finite() || *v <= 0.)
        || origin.iter().chain(&center).any(|v| !v.is_finite())
        || size.iter().chain(&extent).chain(&motion).any(|v| !v.is_finite() || *v < 0.)
    {
        return Err("invalid projected view bounds".into());
    }
    let mut options = [(0., 0, 0.); 3];
    for (axis, [i, j]) in [[1, 2], [0, 2], [0, 1]].into_iter().enumerate() {
        let span = minimum
            .max(extent[i].max(extent[j]) * padding)
            .max(size[i].max(size[j]) * context);
        let distance = (motion[i] * motion[i] + motion[j] * motion[j]).sqrt();
        let score = distance / span;
        if !score.is_finite() || !span.is_finite() {
            return Err("invalid projected view span".into());
        }
        let side = usize::from(center[axis] > origin[axis]);
        options[axis] = (score, direction_keys[axis][side], span);
    }
    options.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));
    Ok([options[0], options[1]].map(|(_, key, span)| (key, span)))
}

impl SelectionFrame {
    pub fn measure(
        points: &[[f64; 3]],
        sizes: &[u32],
        oblique: Vec3,
        floor: f64,
    ) -> Result<Self, String> {
        if !oblique.is_finite() || !floor.is_finite() || floor < 0. {
            return Err("invalid selection limits".into());
        }
        let bounds = Envelope::measure(points.iter().copied().map(Vec3::from_array))?;
        let diagonal = bounds.size.len();
        if !diagonal.is_finite() {
            return Err("selection too large".into());
        }
        let direction = if sizes.is_empty() {
            let axis = bounds
                .size
                .to_array()
                .iter()
                .position(|&s| s == bounds.shortest)
                .ok_or("missing extent")?;
            oblique + [Vec3::X, Vec3::Y, Vec3::Z][axis]
        } else {
            let mut sum = Vec3::ZERO;
            let mut tail = points;
            for &n in sizes {
                let (ring, next) = tail
                    .split_at_checked(n as usize)
                    .ok_or("missing selection corners")?;
                sum += RingMeasure::read(ring)?.vector;
                tail = next;
            }
            if !tail.is_empty() || !sum.len().is_finite() {
                return Err("invalid selection loops".into());
            }
            if sum.len() <= floor { Vec3::ZERO } else { sum }
        };
        Ok(Self {
            center: bounds.center,
            diagonal,
            direction,
        })
    }
}

/// Limits expressed in model units and fractions of the reference extent.
pub struct InsetLimits {
    pub min_extent: f64,
    pub min_edge: f64,
    pub width_fraction: f64,
    pub max_travel_fraction: f64,
    pub min_travel: f64,
    pub min_ratio: f64,
    pub max_ratio: f64,
}
impl QuadDisplacement {
    /// Return width ratio, signed depth ratio and signed travel in model units.
    pub fn inset(&self, extent: f64, limits: &InsetLimits) -> Result<Option<[f64; 3]>, String> {
        let l = limits;
        if [
            extent,
            self.min_edge,
            l.min_extent,
            l.min_edge,
            l.width_fraction,
            l.max_travel_fraction,
            l.min_travel,
            l.min_ratio,
            l.max_ratio,
        ]
        .iter()
        .any(|x| !x.is_finite() || *x < 0.)
            || !self.median.is_finite()
            || l.min_ratio > l.max_ratio
        {
            return Err("invalid inset limits".into());
        }
        if extent == 0. || extent < l.min_extent || self.min_edge < l.min_edge {
            return Ok(None);
        }
        let width = self.min_edge * l.width_fraction;
        let ratio = width / extent;
        let maximum = width.min(extent * l.max_travel_fraction);
        let travel = self.median.clamp(-maximum, maximum);
        if ratio < l.min_ratio || travel.abs() < l.min_travel {
            return Ok(None);
        }
        Ok(Some([ratio.min(l.max_ratio), travel / extent, travel]))
    }
}

/// Reconstruct a relative move before decimal storage. Preserve subtraction
/// and addition separately so half-step cases agree with recorded moves.
pub fn stored_offsets(
    before: &[Vec3],
    after: &[Vec3],
    decimals: usize,
    tolerance: f64,
) -> Result<Vec<Vec3>, String> {
    let delta = ordered_offsets(before, after)?;
    before
        .iter()
        .zip(delta)
        .map(|(&p, d)| crate::quad_ring::stored_displacement(p, p + d, decimals, tolerance))
        .collect()
}

/// Rigid panel placement. World-space sample origins include translation,
/// while directions use only the orthonormal basis supplied by the caller.
pub struct QuadPlacement {
    pub rotation: [[f64; 3]; 3],
    pub translation: Vec3,
}

impl QuadPlacement {
    pub fn local_direction(&self, direction: Vec3) -> Vec3 {
        direction.mul_mat3(&std::array::from_fn(|i| self.rotation.map(|row| row[i])))
    }
    pub fn local_point(&self, point: Vec3) -> Vec3 {
        self.local_direction(point - self.translation)
    }
    pub fn local_bounds(&self, points: &[[f64; 3]]) -> Result<Aabb, String> {
        Ok(Envelope::measure(
            points
                .iter()
                .map(|&p| self.local_point(Vec3::from_array(p))),
        )?
        .bounds)
    }
}

/// Linear dimensions are in model units. All ratios use the original
/// mesh extents or the minimum edge length of the chosen patch.
pub struct LiftLimits {
    pub max_travel: f64,
    pub edge_fraction: f64,
    pub extent_fraction: f64,
    pub min_travel: f64,
    pub min_width_ratio: f64,
    pub max_width_ratio: f64,
    pub width_fraction: f64,
    pub default_fraction: f64,
    pub minimum_fraction: f64,
}

pub struct LiftRange {
    pub maximum: f64,
    pub default: f64,
    pub width_ratio: f64,
    extent: f64,
    normal: Vec3,
}

/// The requested distance in display units and its unrounded model-space effects.
pub struct LiftMeasurement {
    pub depth: f64,
    pub display: f64,
    pub offset: Vec3,
    pub ratio: f64,
}

impl LiftRange {
    /// Compare the signed request by magnitude in its original units. Round
    /// only the displayed distance, never the displacement or eligibility.
    pub fn measure(
        &self,
        requested: Option<f64>,
        minimum: f64,
        units: f64,
        places: usize,
    ) -> Result<(f64, Option<LiftMeasurement>), String> {
        if !minimum.is_finite() || minimum < 0. || !units.is_finite() || units <= 0. {
            return Err("invalid lift measurement scale".into());
        }
        let maximum = self.maximum * units;
        let depth = requested.unwrap_or(self.default * units);
        if !(minimum * units..=maximum).contains(&depth.abs()) {
            return Ok((maximum, None));
        }
        let (offset, ratio) = self.displacement(depth / units)?;
        let lift = LiftMeasurement {
            depth,
            display: MotionProfile::rounded(depth, places)?,
            offset,
            ratio,
        };
        Ok((maximum, Some(lift)))
    }

    pub fn displacement(&self, depth: f64) -> Result<(Vec3, f64), String> {
        let movement = self.normal * depth;
        let ratio = depth / self.extent;
        if !movement.is_finite() || !ratio.is_finite() {
            return Err("invalid lift displacement".into());
        }
        Ok((movement, ratio))
    }
}

pub struct SurfaceExposure {
    pub center: Vec3,
    pub rays: Vec<(Vec3, Vec3)>,
}

impl QuadSupport {
    /// Bound a target search by a fraction of the full diagonal, with
    /// absolute slack for small models.
    pub fn in_reach(&self, bounds: &Envelope, ratio: f64, minimum: f64) -> bool {
        self.score <= (bounds.size.len() * ratio).max(minimum)
    }
    /// Return offset ray origins only for directions with sufficient
    /// absolute projection onto the transformed surface normal.
    pub fn exposure(
        &self,
        placement: &QuadPlacement,
        directions: &[Vec3],
        projection: f64,
        clearance: f64,
    ) -> Result<SurfaceExposure, String> {
        if !(0.0..=1.0).contains(&projection) || !clearance.is_finite() || clearance < 0. {
            return Err("invalid ray tolerances".into());
        }
        let center = self.center.mul_mat3(&placement.rotation) + placement.translation;
        let normal = self.normal.mul_mat3(&placement.rotation);
        if !center.is_finite() || !normal.is_finite() {
            return Err("invalid world transform".into());
        }
        let mut rays = Vec::new();
        for &d in directions {
            let origin = center + d * clearance;
            if !origin.is_finite() {
                return Err("invalid ray direction".into());
            }
            if normal.dot(d).abs() > projection {
                rays.push((origin, d));
            }
        }
        Ok(SurfaceExposure { center, rays })
    }
    /// The projected target controls the sign. Use a positive default only
    /// when the caller supplied no target.
    pub fn lift_range(
        &self,
        bounds: &Envelope,
        target: Option<Vec3>,
        limits: &LiftLimits,
    ) -> Result<Option<LiftRange>, String> {
        let l = limits;
        if [
            l.max_travel,
            l.edge_fraction,
            l.extent_fraction,
            l.min_travel,
            l.min_width_ratio,
            l.max_width_ratio,
            l.width_fraction,
            l.default_fraction,
            l.minimum_fraction,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v < 0.)
            || l.minimum_fraction > 1.
            || l.min_width_ratio > l.max_width_ratio
        {
            return Err("invalid lift limits".into());
        }
        let extent = bounds.shortest;
        let width = l.width_fraction * self.width;
        let maximum = l
            .max_travel
            .min(self.width * l.edge_fraction)
            .min(extent * l.extent_fraction);
        if extent <= 0. || maximum < l.min_travel || width < extent * l.min_width_ratio {
            return Ok(None);
        }
        let gap = target.map_or((maximum * l.default_fraction).max(l.min_travel), |p| {
            (p - self.center).dot(self.normal)
        });
        if !gap.is_finite() {
            return Err("invalid projected depth".into());
        }
        let default = gap
            .abs()
            .clamp(maximum * l.minimum_fraction, maximum)
            .copysign(gap);
        Ok(Some(LiftRange {
            maximum,
            default,
            width_ratio: (width / extent).min(l.max_width_ratio),
            extent,
            normal: self.normal,
        }))
    }
}

/// A face selection includes all its vertices. A vertex selection only
/// collects incident faces: it must not grow to every point on those faces.
pub struct PolygonScope {
    pub faces: Vec<usize>,
    pub points: Vec<usize>,
    pub matches: Vec<Vec<usize>>,
}

impl PolygonScope {
    /// Resolve vertex or edge queries in original face order. A diagonal
    /// inside a polygon is not one of its authored sides.
    pub fn collect(
        rows: &[Vec<usize>],
        mut faces: Vec<usize>,
        points: &[usize],
        edges: &[[usize; 2]],
        probes: &[Vec<usize>],
    ) -> Result<Self, String> {
        use std::collections::BTreeSet;
        let mut selected: BTreeSet<_> = points.iter().copied().collect();
        if faces.is_empty() && selected.is_empty() {
            selected.extend(edges.iter().flatten().copied());
        }
        let expand = faces.is_empty();
        for &face in &faces {
            let row = rows.get(face).ok_or("Unknown polygon")?;
            selected.extend(row.iter().copied());
        }
        if probes.iter().any(|q| !(1..=2).contains(&q.len())) {
            return Err("Expected one vertex or an endpoint pair".into());
        }
        let mut matches = vec![Vec::new(); probes.len()];
        for (i, row) in rows.iter().enumerate() {
            if row.len() < 3 {
                return Err("Incomplete polygon".into());
            }
            if expand && row.iter().any(|id| selected.contains(id)) {
                faces.push(i);
            }
            for (query, hits) in probes.iter().zip(&mut matches) {
                if query.len() == 1 && row.contains(&query[0]) {
                    hits.push(i);
                }
            }
        }
        if probes.iter().any(|q| q.len() == 2) {
            let graph = crate::boundary::polygon_edges(rows.iter().map(Vec::as_slice))?;
            for (query, hits) in probes.iter().zip(&mut matches) {
                if let &[a, b] = query.as_slice() {
                    let edge = [a.min(b), a.max(b)];
                    if let Some(i) = graph.edges.iter().position(|pair| *pair == edge) {
                        hits.clone_from(&graph.owners[i]);
                    }
                }
            }
        }
        Ok(Self {
            faces,
            points: selected.into_iter().collect(),
            matches,
        })
    }
}

/// Rank unselected boxes by their best connection to a selected box.
/// Direct links take precedence over spatial proximity. Equal surface gaps
/// use doubled centre separation, then the original input order.
pub fn box_neighbors(
    boxes: &[Aabb],
    parents: &[Option<usize>],
    selected: &[usize],
    limit: usize,
) -> Result<Vec<usize>, String> {
    let n = boxes.len();
    if selected.is_empty()
        || parents.len() != n
        || selected.iter().chain(parents.iter().flatten()).any(|&i| i >= n)
        || boxes.iter().any(|b| !b.is_valid() || !b.min.is_finite() || !b.max.is_finite())
    {
        return Err("Invalid boxes or references".into());
    }
    let mut ranked = Vec::new();
    for (i, b) in boxes.iter().enumerate() {
        if selected.contains(&i) {
            continue;
        }
        let mut best = (true, f64::INFINITY, f64::INFINITY);
        for &j in selected {
            let a = &boxes[j];
            let indirect = parents[i] != Some(j) && parents[j] != Some(i);
            let gap = Vec3::ZERO.max(b.min - a.max).max(a.min - b.max).len();
            let offset = (b.min + b.max - a.min - a.max).len();
            if !gap.is_finite() || !offset.is_finite() {
                return Err("Box distance overflow".into());
            }
            let score = (indirect, gap, offset);
            if score < best {
                best = score;
            }
        }
        ranked.push((best, i));
    }
    ranked.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    Ok(ranked.into_iter().take(limit).map(|(_, i)| i).collect())
}

/// An unoriented line segment represented by its midpoint and the
/// supplied direction. Keep the original direction magnitude so rounded
/// source observations remain on the same side of a strict cutoff.
pub struct EdgeHint {
    pub midpoint: Vec3,
    pub direction: Vec3,
}
impl EdgeHint {
    /// Test both angular support and separation within a reference box.
    /// A zero-length diagonal never qualifies, even for coincident centres.
    pub fn nearby(
        &self,
        other: &Self,
        limits: [Vec3; 2],
        alignment: f64,
        relative: f64,
    ) -> Result<bool, String> {
        let dot = self.direction.dot(other.direction);
        let separation = (self.midpoint - other.midpoint).len();
        let diagonal = (limits[1] - limits[0]).len();
        if !dot.is_finite()
            || !separation.is_finite()
            || !diagonal.is_finite()
            || !(0.0..=1.0).contains(&alignment)
            || !relative.is_finite()
            || relative < 0.
        {
            return Err("invalid segment comparison".into());
        }
        Ok(dot.abs() > alignment && separation < relative * diagonal)
    }
}

impl CloudRegion {
    /// Derive the minimum gap in world units from a reference diagonal.
    pub fn relative(
        points: &[Vec3],
        sizes: &[usize],
        axes: &[usize],
        diagonal: f64,
        relative: f64,
        fraction: f64,
    ) -> Result<Self, String> {
        if !diagonal.is_finite() || diagonal < 0. || !relative.is_finite() || relative < 0. {
            return Err("invalid reference size".into());
        }
        Self::select(points, sizes, axes, diagonal * relative, fraction)
    }
}

/// Dominant signed direction between two sets of labelled landmarks.
/// Each landmark contributes its bounding centre once, regardless of
/// corner duplication or tessellation density. Keep source f32 precision.
pub fn landmark_axis(
    points: &[[f32; 3]],
    corners: &[u32],
    sizes: &[u32],
    owners: &[u32],
    classes: &[u8],
    axes: [usize; 2],
    floor: f32,
) -> Result<Option<(usize, bool)>, String> {
    if sizes.len() != owners.len()
        || axes[0] == axes[1]
        || axes.iter().any(|&a| a > 2)
        || !floor.is_finite()
        || floor < 0.
        || classes.iter().any(|&c| c > 2)
    {
        return Err("invalid axis labels".into());
    }
    let mut limits = vec![([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]); classes.len()];
    let mut rest = corners;
    for (&size, &owner) in sizes.iter().zip(owners) {
        let Some((face, tail)) = rest.split_at_checked(size as usize) else {
            return Err("missing landmark ring".into());
        };
        rest = tail;
        let (low, high) = limits
            .get_mut(owner as usize)
            .ok_or("missing landmark owner")?;
        if classes[owner as usize] == 0 {
            continue;
        }
        for &id in face {
            let point = points.get(id as usize).ok_or("missing landmark point")?;
            for k in 0..2 {
                let value = point[axes[k]];
                if !value.is_finite() {
                    return Err("invalid landmark coordinate".into());
                }
                low[k] = low[k].min(value);
                high[k] = high[k].max(value);
            }
        }
    }
    if !rest.is_empty() {
        return Err("unused landmark corners".into());
    }
    let mut totals = [[0f32; 2]; 2];
    let mut counts = [0usize; 2];
    for (&class, (low, high)) in classes.iter().zip(limits) {
        if class == 0 {
            continue;
        }
        let group = class as usize - 1;
        counts[group] += 1;
        for k in 0..2 {
            totals[group][k] += (low[k] + high[k]) * 0.5;
        }
    }
    if counts.contains(&0) {
        return Ok(None);
    }
    let separation = |k: usize| totals[0][k] / counts[0] as f32 - totals[1][k] / counts[1] as f32;
    let delta = [separation(0), separation(1)];
    if delta.iter().any(|v| !v.is_finite()) {
        return Err("invalid landmark separation".into());
    }
    let k = usize::from(delta[1].abs() >= delta[0].abs());
    Ok((delta[k].abs() > floor).then_some((axes[k], delta[k] > 0.)))
}

/// Traverse one oriented polygon patch from its lowest boundary label.
/// A hole or an inconsistent interior edge makes the rim ambiguous.
///
/// ```
/// use sculta_core::spatial::patch_rim;
/// let rows:&[&[usize]]=&[&[0,1,4,3], &[1,2,5,4]];
/// assert_eq!(patch_rim(rows,true).unwrap(), [0,1,2,5,4,3]);
/// assert!(patch_rim(&[rows[0], &[4,5,2,1]],true).is_err());
/// ```
pub fn patch_rim(rows: &[&[usize]], strip: bool) -> Result<Vec<usize>, String> {
    let graph = crate::mesh::EdgeAdjacency::from_loops(rows.iter().copied());
    let [border] = <[_; 1]>::try_from(graph.cap_loops()?).map_err(|_| "Expected one patch rim")?;
    let rim = border.wall_order()?.vertices;
    if rim.len() < 3
        || strip && (rows.iter().any(|q| q.len() != 4) || rim.len() != 2 * rows.len() + 2)
    {
        return Err("Invalid patch rim".into());
    }
    Ok(rim)
}

/// Local corner numbers of each incident polygon in source winding.
/// Restricting the face list makes boundary status relative to that subset.
pub struct ElementSides {
    pub uses: Vec<(usize, Vec<usize>)>,
    pub length: Option<f64>,
}

/// Read point or edge uses in request order. Reversing the requested
/// endpoints never swaps the corner channels of the two polygons.
///
/// ```
/// use sculta_core::{spatial::element_sides, math::Vec3};
/// let points=[Vec3::ZERO,Vec3::X,Vec3::Y,Vec3::Z];
/// let rows:&[&[usize]]=&[&[0,1,2], &[0,3,1]];
/// let result=element_sides(&points,rows,&[vec![1,0],vec![0]]).unwrap();
/// assert_eq!(result[0].length,Some(1.));
/// assert_eq!(result[0].uses,[(0,vec![0,1]),(1,vec![2,0])]);
/// assert_eq!(result[1].uses,[(0,vec![0]),(1,vec![0])]);
/// ```
pub fn element_sides(
    points: &[Vec3],
    rows: &[&[usize]],
    requests: &[Vec<usize>],
) -> Result<Vec<ElementSides>, String> {
    use std::collections::BTreeMap;
    let (edges, indices) = crate::boundary::directed_edges(rows)?;
    let mut wanted = BTreeMap::new();
    let mut out = Vec::new();
    for (i, pick) in requests.iter().enumerate() {
        let (key, length) = match pick.as_slice() {
            &[a] => ((a, a), None),
            &[a, b] if a != b => {
                let x = points.get(a).ok_or("Missing endpoint")?;
                let y = points.get(b).ok_or("Missing endpoint")?;
                let d = (*x - *y).len();
                if !d.is_finite() {
                    return Err("Invalid edge length".into());
                }
                ((a.min(b), a.max(b)), Some(d))
            }
            _ => return Err("Expected point or edge".into()),
        };
        if wanted.insert(key, i).is_some() {
            return Err("Repeated element".into());
        }
        out.push(ElementSides {
            uses: Vec::new(),
            length,
        });
    }
    let mut offset = 0;
    for (face, row) in rows.iter().enumerate() {
        for (k, &a) in row.iter().enumerate() {
            if !points.get(a).is_some_and(|p| p.is_finite()) {
                return Err("Invalid polygon point".into());
            }
            if let Some(&j) = wanted.get(&(a, a)) {
                out[j].uses.push((face, vec![k]))
            }
            let [u, v] = edges[indices[offset + k]].ends;
            if let Some(&j) = wanted.get(&(u, v)) {
                out[j].uses.push((face, vec![k, (k + 1) % row.len()]))
            }
        }
        offset += row.len()
    }
    if out.iter().any(|x| x.uses.is_empty()) {
        return Err("Missing element".into());
    }
    Ok(out)
}

/// Alternative triangle/quad layouts for a small disk with a fixed rim.
/// Require the minimum triangle count before ranking for shape. Corner
/// quality uses the signed sine relative to the whole patch's normal.
/// This enumerates connectivity only. Check the actual embedding after replacement.
///
/// ```
/// use sculta_core::{spatial::patch_layouts,math::Vec3};
/// let points=(0..6).map(|i|{
///     let a=std::f64::consts::TAU * i as f64 / 6.;
///     Vec3::new(a.cos(),a.sin(),0.)
/// }).collect::<Vec<_>>();
/// let choices=patch_layouts(&points,&[&[0,1,2,3,4,5]],1e-5,0.02).unwrap();
/// assert_eq!(choices.len(),3);
/// assert!(choices.iter().all(|c|c.len()==2 && c.iter().all(|q|q.len()==4)));
/// ```
pub fn patch_layouts(
    points: &[Vec3],
    rows: &[&[usize]],
    min_edge: f64,
    min_turn: f64,
) -> Result<Vec<Vec<Vec<usize>>>, String> {
    use crate::boundary::PolygonFrame;
    use std::collections::BTreeSet;
    type Layout = Vec<Vec<usize>>;
    if !min_edge.is_finite() || min_edge <= 0. || !(0.0..=1.0).contains(&min_turn) {
        return Err("Invalid patch thresholds".into());
    }
    let rim = patch_rim(rows, false)?;
    if !(4..=8).contains(&rim.len()) || rows.iter().flat_map(|q| q.iter()).any(|i| !rim.contains(i))
    {
        return Err("Expected a small disk without interior vertices".into());
    }
    let xyz = rim
        .iter()
        .map(|&i| {
            points
                .get(i)
                .copied()
                .map(|p| p.to_array())
                .ok_or("Missing rim corner")
        })
        .collect::<Result<Vec<_>, _>>()?;
    let frame = PolygonFrame::measure(&xyz, true, 1e-14)?;
    let allowed = |q: &[usize]| {
        let p = q
            .iter()
            .map(|&id| points[id].to_array())
            .collect::<Vec<_>>();
        frame.minimum_turn(&p, min_edge) > min_turn
    };
    fn split(r: &[usize], allowed: &impl Fn(&[usize]) -> bool) -> Vec<Layout> {
        if r.len() == 2 {
            return vec![vec![]];
        }
        let last = r.len() - 1;
        let mut results = Vec::new();
        // One polygon touches the closing side. Each gap bounds a subdisk.
        for size in [4, 3] {
            if size == 3 && r.len() % 2 == 0 {
                continue;
            }
            for a in 1..last {
                for b in a + 1..=last {
                    if (size == 3) != (b == last) {
                        continue;
                    }
                    let mut at = vec![0, a, b];
                    if b != last {
                        at.push(last)
                    }
                    // Each odd subdisk needs at least one triangle. Charge all gaps together.
                    if at.windows(2).filter(|p| (p[1] - p[0]) % 2 == 0).count()
                        + usize::from(size == 3)
                        > r.len() % 2
                    {
                        continue;
                    }
                    let face = at.iter().map(|&k| r[k]).collect::<Vec<_>>();
                    if !allowed(&face) {
                        continue;
                    }
                    let mut layouts = vec![vec![face]];
                    for pair in at.windows(2) {
                        let tails = split(&r[pair[0]..=pair[1]], allowed);
                        layouts = layouts
                            .into_iter()
                            .flat_map(|head| {
                                tails.iter().map(move |tail| {
                                    let mut next = head.clone();
                                    next.extend_from_slice(tail);
                                    next
                                })
                            })
                            .collect();
                        if layouts.is_empty() {
                            break;
                        }
                    }
                    results.extend(layouts);
                }
            }
        }
        results
    }
    let key = |q: &[usize]| q.iter().copied().collect::<BTreeSet<_>>();
    let original = rows.iter().map(|q| key(q)).collect::<BTreeSet<_>>();
    let mut choices = split(&rim, &allowed);
    let budget = rim.len() % 2;
    choices.retain(|group| {
        group.iter().filter(|q| q.len() == 3).count() == budget
            && group.iter().map(|q| key(q)).collect::<BTreeSet<_>>() != original
    });
    Ok(choices)
}

/// Compare the largest crease on polygon edges with the largest crease
/// in their display tessellation. Angles in radians, distances in mesh units.
pub struct PatchMeasures {
    pub crease: f64,
    pub draw: f64,
    pub deviation: f64,
    pub fold: f64,
    pub turn: f64,
    pub triangles: usize,
    pub display: usize,
}

fn peak_bend(mesh: &PolyMesh) -> f64 {
    let mut peak = 0f64;
    for pair in mesh.build_adjacency().edge_faces.values() {
        if let &[i, j] = pair.as_slice() {
            peak = peak.max(mesh.dihedral_angle(i, j));
        }
    }
    peak
}

impl PatchMeasures {
    /// Measure one candidate in its source coordinates with a signed
    /// axis map for choosing the display triangles. A warped quad can show a fold without any shared edge.
    ///
    /// ```
    /// use sculta_core::{spatial::PatchMeasures,math::Vec3};
    /// let p=[Vec3::ZERO,Vec3::X,Vec3::new(1.,1.,0.1),Vec3::Y];
    /// let m=PatchMeasures::read(&p,&[&[0,1,2,3]],[1,2,3],0.00025).unwrap();
    /// assert_eq!(m.crease,0.);
    /// assert!(m.fold>0. && (m.fold-m.draw).abs()<1e-12);
    /// ```
    pub fn read(
        points: &[Vec3],
        rows: &[&[usize]],
        axes: [i8; 3],
        min_edge: f64,
    ) -> Result<Self, String> {
        use crate::boundary::{CornerTriangulator, PolygonFrame, quad_fold};
        if rows.is_empty() || !min_edge.is_finite() || min_edge <= 0. {
            return Err("Expected polygons and a positive edge threshold".into());
        }
        let mut splitter = CornerTriangulator::default();
        let mut mesh = PolyMesh::new();
        mesh.verts = points.to_vec();
        let mut out = Self {
            turn: 1.,
            crease: 0.,
            draw: 0.,
            fold: 0.,
            deviation: 0.,
            triangles: 0,
            display: 0,
        };
        let mut draw = Vec::new();
        for row in rows {
            let vertices = row
                .iter()
                .map(|&id| points.get(id).copied().ok_or("Missing patch point"))
                .collect::<Result<Vec<_>, _>>()?;
            let xyz = vertices.iter().map(|v| v.to_array()).collect::<Vec<_>>();
            let frame = PolygonFrame::measure(&xyz, true, 1e-14)?;
            mesh.add_face(row.to_vec(), 0, None);
            out.deviation = out.deviation.max(frame.deviation(&xyz));
            out.turn = out.turn.min(frame.minimum_turn(&xyz, min_edge));
            out.triangles += usize::from(row.len() == 3);
            let rotated = signed_axes(&vertices, axes)?
                .iter()
                .map(|v| v.to_array())
                .collect::<Vec<_>>();
            let split = splitter.triangles(&rotated)?;
            if let (Ok(quad), Ok(pair)) = (xyz.as_slice().try_into(), split.as_slice().try_into()) {
                out.fold = out.fold.max(quad_fold(quad, pair)?.1)
            }
            for tri in split {
                let face = tri.map(|k| row[k]);
                draw.push(face);
            }
        }
        out.crease = peak_bend(&mesh);
        out.display = draw.len();
        mesh.faces.clear();
        for tri in draw {
            mesh.add_face(tri.to_vec(), 0, None);
        }
        out.draw = peak_bend(&mesh);
        Ok(out)
    }
}

/// A wire frame centered on its bounds. Polygon edges keep their first
/// occurrence order and canonical endpoint indices.
pub struct WireFrame {
    pub center: Vec3,
    pub radius: f64,
    points: Vec<Vec3>,
    edges: crate::boundary::PolygonEdges,
    normals: Vec<Vec3>,
}

impl WireFrame {
    /// Estimate each incident plane at the first corner of its polygon.
    pub fn from_loops(points: &[Vec3], loops: &[Vec<usize>], floor: f64) -> Result<Self, String> {
        let center = Envelope::measure(points.iter().copied())?.center;
        if !floor.is_finite() || floor <= 0. {
            return Err("Invalid area floor".into());
        }
        let edges = crate::boundary::polygon_edges(loops.iter().map(Vec::as_slice))?;
        let mut normals = Vec::with_capacity(loops.len());
        for row in loops {
            if row.iter().any(|&v| v >= points.len()) {
                return Err("Missing wire vertex".into());
            }
            let p = points[row[0]];
            let n = (points[row[1]] - p).cross(points[row[row.len() - 1]] - p);
            if !n.len().is_finite() {
                return Err("Invalid corner plane".into());
            }
            normals.push(n / n.len().max(floor));
        }
        let points = points.to_vec();
        let radius = points.iter().map(|&p| (p - center).len()).fold(0., f64::max);
        if !radius.is_finite() || radius == 0. {
            return Err("Invalid wire radius".into());
        }
        Ok(Self { center, radius, points, edges, normals })
    }

    /// Return centered segments with the normals of their two incident faces.
    /// The minimum length is expressed as a fraction of the frame radius.
    pub fn creases(&self, cosine: f64, fraction: f64) -> impl Iterator<Item = [[Vec3; 2]; 2]> + '_ {
        let length = self.radius * fraction;
        self.edges.edges.iter().zip(&self.edges.owners).filter_map(move |(&ends, uses)| {
            let &[i, j] = uses.as_slice() else { return None };
            let pair = [self.normals[i], self.normals[j]];
            let line = ends.map(|v| self.points[v] - self.center);
            (pair[0].dot(pair[1]) < cosine && (line[1] - line[0]).len() > length)
                .then_some([line, pair])
        })
    }

    /// Density is measured per radius. Sample a bounded subsequence of the vertices followed by interior
    /// edge stations. Skip unused stations without allocating the dense cloud.
    pub fn samples(&self, density: f64, cap: usize, budget: usize) -> Result<Vec<Vec3>, String> {
        if !density.is_finite() || density < 0. || budget < 2 {
            return Err("Invalid sampling budget".into());
        }
        let mut total = self.points.len();
        let mut ends = Vec::with_capacity(self.edges.edges.len());
        for &[a, b] in &self.edges.edges {
            let count = ((self.points[b] - self.points[a]).len() * density / self.radius) as usize;
            total = total.checked_add(count.min(cap)).ok_or("Wire sample overflow")?;
            ends.push(total);
        }
        if total as u64 > 1_u64 << 53 {
            return Err("Wire sample index exceeds precision".into());
        }
        let size = total.min(budget);
        let step = (total - 1) as f64 / (size - 1) as f64;
        let mut result = Vec::new();
        result.try_reserve(size).map_err(|_| "Wire sample allocation failed")?;
        for i in 0..size {
            let k = if i + 1 == size { total - 1 } else { (i as f64 * step) as usize };
            if let Some(&v) = self.points.get(k) {
                result.push(v - self.center);
            } else {
                let edge = ends.partition_point(|&end| end <= k);
                let start = if edge == 0 { self.points.len() } else { ends[edge - 1] };
                let [a, b] = self.edges.edges[edge].map(|v| self.points[v]);
                let t = (k - start + 1) as f64 / (ends[edge] - start + 1) as f64;
                result.push(a + (b - a) * t - self.center);
            }
        }
        Ok(result)
    }
}

/// Signed exterior angles in radians for consistently oriented manifold
/// hinges. Skip ambiguous face pairs and zero-area loops. No draw triangles.
pub fn hinge_angles(
    vertices: &[Vec3],
    loops: &[Vec<usize>],
) -> Result<Vec<([usize; 2], f64)>, String> {
    use crate::boundary::{ordered_pairs, polygon_vector};
    let mut normals = Vec::with_capacity(loops.len());
    for row in loops {
        if row.iter().any(|&v| !vertices.get(v).is_some_and(|p| p.is_finite())) {
            return Err("Invalid hinge vertex".into());
        }
        let area = polygon_vector(row.iter().map(|&v| vertices[v].to_array()), true);
        let n = Vec3::from_array(area);
        if !n.len().is_finite() {
            return Err("Invalid hinge area".into());
        }
        normals.push(n.normalized());
    }
    let mut owners = Vec::new();
    // The edge ID is undirected. Recover winding from the source corner.
    let mut corner = 0;
    ordered_pairs(loops.iter().map(Vec::as_slice), |i, id, _| {
        let row = &loops[i];
        let a = row[corner];
        corner = (corner + 1) % row.len();
        let b = row[corner];
        if id == owners.len() {
            owners.push((i, a, b, None));
        } else {
            let (first, u, v, second) = &mut owners[id];
            if second.is_none() && *first != i && (*v, *u) == (a, b) {
                *second = Some(i);
            } else {
                *second = Some(*first);
            }
        }
    })?;
    let mut angles = std::collections::BTreeMap::new();
    for (i, a, b, other) in owners {
        let Some(j) = other else { continue };
        let axis = (vertices[b] - vertices[a]).normalized();
        let (p, q) = (normals[i], normals[j]);
        if i == j || axis.len_sq() == 0. || p.len_sq() == 0. || q.len_sq() == 0. {
            continue;
        }
        let angle = axis.dot(p.cross(q)).atan2(p.dot(q));
        angles.entry([i, j]).and_modify(|v| *v = None).or_insert(Some(angle));
    }
    Ok(angles.into_iter().filter_map(|(k, v)| Some((k, v?))).collect())
}

/// Classify bends exceeding a minimum angle, including equality.
/// The flag is true for inward folds under the incident winding.
pub fn sharp_hinges(
    points: &[Vec3],
    rows: &[Vec<usize>],
    max_cosine: f64,
) -> Result<Vec<(usize, usize, bool)>, String> {
    if !(-1.0..=1.0).contains(&max_cosine) {
        return Err("Invalid hinge threshold".into());
    }
    let limit = max_cosine.acos();
    Ok(hinge_angles(points, rows)?
        .into_iter()
        .filter(|(_, angle)| angle.abs() >= limit)
        .map(|([i, j], angle)| (i, j, angle < 0.))
        .collect())
}

impl Envelope {
    /// Area of the largest axis-aligned side and whether its short edge
    /// spans at least the requested fraction of its long edge.
    pub fn broad_side(&self, ratio: f64) -> Result<(f64, bool), String> {
        let mut lengths = self.size.to_array();
        lengths.sort_by(f64::total_cmp);
        let [_, width, height] = lengths;
        let area = width * height;
        if !area.is_finite() || !(0.0..=1.0).contains(&ratio) {
            return Err("Invalid side dimensions or aspect ratio".into());
        }
        Ok((area, width > 0. && width >= ratio * height))
    }
}

/// Unsigned dot products in input order. Vector magnitudes are retained.
pub fn absolute_projections(axis: Vec3, vectors: &[Vec3]) -> Result<Vec<f64>, String> {
    if !axis.is_finite() {
        return Err("Nonfinite projection axis".into());
    }
    vectors
        .iter()
        .map(|&v| {
            let value = axis.dot(v).abs();
            value.is_finite().then_some(value).ok_or_else(|| "Invalid projection".into())
        })
        .collect()
}

/// Compare source and visible bends at a specified common polygon edge.
/// Each triangle uses local corner addresses. Reversed draw winding is
/// aligned independently on each side before comparison.
///
/// ```
/// use sculta_core::{spatial::edge_bends,math::Vec3};
/// let points=[Vec3::ZERO,Vec3::X,Vec3::Y,Vec3::Z];
/// let result=edge_bends(&points,[&[0,1,2],&[1,0,3]],[&[[2,1,0]],&[[0,1,2]]],[0,1]).unwrap();
/// assert_eq!(result,[std::f64::consts::FRAC_PI_2;2]);
/// ```
pub fn edge_bends(
    points: &[Vec3],
    pair: [&[usize]; 2],
    draw: [&[[usize; 3]]; 2],
    edge: [usize; 2],
) -> Result<[f64; 2], String> {
    let mut mesh = PolyMesh::new();
    mesh.verts = points.to_vec();
    for row in pair {
        if row.len() < 3
            || row
                .iter()
                .any(|&i| !points.get(i).is_some_and(|p| p.is_finite()))
            || !crate::boundary::sides(row)
                .any(|(a, b)| a != b && ([a, b] == edge || [b, a] == edge))
        {
            return Err("Missing shared patch edge".into());
        }
        mesh.add_face(row.to_vec(), 0, None);
    }
    let source = mesh.dihedral_angle(0, 1);
    let mut visible = [0, 1];
    for i in 0..2 {
        if draw[i].is_empty() {
            continue;
        }
        let mut found = false;
        for tri in draw[i] {
            if tri.iter().any(|&k| k >= pair[i].len()) {
                return Err("Missing triangle corner".into());
            }
            let mut ids = tri.map(|k| pair[i][k]);
            if !edge.iter().all(|v| ids.contains(v)) {
                continue;
            }
            if found {
                return Err("Ambiguous display edge".into());
            }
            found = true;
            visible[i] = mesh.faces.len();
            mesh.add_face(ids.to_vec(), 0, None);
            let normal = mesh.face_normal(visible[i]);
            if normal.len_sq() == 0. {
                return Err("Collapsed display triangle".into());
            }
            if normal.dot(mesh.face_normal(i)) < 0. {
                ids.swap(1, 2);
                mesh.faces[visible[i]].verts.copy_from_slice(&ids);
            }
        }
        if !found {
            return Err("Missing display edge".into());
        }
    }
    Ok([source, mesh.dihedral_angle(visible[0], visible[1])])
}

/// Suggest correspondences between similarly proportioned point sets.
/// Test the two bounds fits in preference order. Only reflect about
/// the axis of greatest separation. Equal sample counts keep the first
/// fit. Suggestions do not prove identity or authorize an edit.
///
/// ```
/// use sculta_core::{spatial::{peer_points,peer_polygons},math::Vec3};
/// let a=[Vec3::ZERO, Vec3::X, Vec3::X+Vec3::Y, Vec3::Y];
/// let b=a.map(|p|p+Vec3::X*4.);
/// let f=peer_points(&a,&b,true).unwrap().unwrap();
/// let r=peer_points(&b,&a,true).unwrap().unwrap();
/// assert_eq!(f,[Some(1),Some(0),Some(3),Some(2)]);
/// assert_eq!(peer_polygons(&[&[0,1,2,3]], &[&[0,1,2,3]], &f,&r).unwrap(),[Some(0)]);
/// assert!(peer_polygons(&[&[0,1,2,3]], &[&[0,2,1,3]], &f,&r).unwrap()[0].is_none());
/// ```
pub fn peer_points(
    source: &[Vec3],
    target: &[Vec3],
    prefer_reflection: bool,
) -> Result<Option<Vec<Option<usize>>>, String> {
    let a = Envelope::measure(source.iter().copied())?;
    let b = Envelope::measure(target.iter().copied())?;
    let separation = (b.center - a.center).to_array().map(f64::abs);
    let mut axis = 0;
    for i in 1..3 {
        if separation[i] > separation[axis] {
            axis = i
        }
    }
    let size = Envelope::span_scale(b.size, 1e-6)?;
    let small = (0.012 * size).powi(2);
    let large = (0.04 * size).powi(2);
    let span = a.size.to_array();
    let scale: [f64; 3] = std::array::from_fn(|i| {
        if span[i] > 1e-6 {
            b.size.to_array()[i] / span[i]
        } else {
            1.
        }
    });
    let mut best = None;
    let mut score = 0;
    for mirror in [prefer_reflection, !prefer_reflection] {
        let mut factors = scale;
        if mirror {
            factors[axis] *= -1.
        }
        let mut points = Vec::with_capacity(source.len());
        for p in source {
            let d = (*p - a.center).to_array();
            points.push(Vec3::from_array(std::array::from_fn(|i| d[i] * factors[i])) + b.center)
        }
        let sample = points
            .iter()
            .step_by((points.len() / 32).max(1))
            .copied()
            .collect::<Vec<_>>();
        let count = nearest_points(&sample, target)?
            .into_iter()
            .filter(|&(_, d)| d < small)
            .count();
        if count * 100 >= 65 * sample.len() && count > score {
            best = Some(points);
            score = count;
            if count == sample.len() {
                break;
            }
        }
    }
    let Some(points) = best else { return Ok(None) };
    Ok(Some(
        nearest_points(&points, target)?
            .into_iter()
            .map(|(i, d)| (d < large).then_some(i))
            .collect(),
    ))
}

/// Display folds for every quad and incident bend angles for interior
/// edges. Uses source normals on polygons other than quads. Distances
/// in mesh units and angles in radians.
pub struct SurfaceBends {
    pub folds: Vec<(usize, f64)>,
    pub edges: Vec<([usize; 2], f64, f64)>,
}
/// Rounded inspection angles and eligibility in the original measurement order.
pub struct BendCandidates {
    pub folds: Vec<(usize, f64, bool)>,
    pub edges: Vec<([usize; 2], f64, bool)>,
}

impl SurfaceBends {
    /// Apply the review thresholds to the reported angle, retaining the
    /// original edge length in model units for the span test.
    pub fn candidates(&self, span: f64) -> Result<BendCandidates, String> {
        if !span.is_finite() || span <= 0. {
            return Err("Invalid surface span".into());
        }
        let degrees = |angle: f64| format!("{:.2}", angle.to_degrees()).parse::<f64>().unwrap();
        let folds = self.folds.iter().map(|&(i, angle)| {
            let deg = degrees(angle);
            (i, deg, (8.0..90.0).contains(&deg))
        }).collect();
        let edges = self.edges.iter().map(|&(edge, length, angle)| {
            let deg = degrees(angle);
            (edge, deg, length >= span * 0.035 && (8.0..=48.0).contains(&deg))
        }).collect();
        Ok(BendCandidates { folds, edges })
    }
}

impl SurfaceBends {
    /// ```
    /// use sculta_core::{spatial::SurfaceBends,primitives::make_box};
    /// let mesh=make_box(1.,1.,1.,0);
    /// let rows=mesh.faces.iter().map(|f|f.verts.as_slice()).collect::<Vec<_>>();
    /// let report=SurfaceBends::read(&mesh.verts,&rows,[1,2,3]).unwrap();
    /// assert_eq!(report.folds.len(),6);
    /// assert_eq!(report.edges.len(),12);
    /// assert!(report.edges.iter().all(|e|e.2==std::f64::consts::FRAC_PI_2));
    /// ```
    pub fn read(points: &[Vec3], rows: &[&[usize]], axes: [i8; 3]) -> Result<Self, String> {
        use crate::boundary::{CornerTriangulator, directed_edges, quad_fold};
        let (edges, _) = directed_edges(rows)?;
        let transformed = signed_axes(points, axes)?;
        let mut splitter = CornerTriangulator::default();
        let mut out = Self {
            folds: Vec::new(),
            edges: Vec::new(),
        };
        let mut splits = vec![Vec::new(); rows.len()];
        for (i, &row) in rows.iter().enumerate() {
            if row.iter().any(|&v| v >= points.len()) {
                return Err("Missing surface point".into());
            }
            if let Ok(q) = <[usize; 4]>::try_from(row) {
                let split = splitter.triangles(&q.map(|j| transformed[j].to_array()))?;
                let pair = split
                    .as_slice()
                    .try_into()
                    .map_err(|_| "Incomplete display quad")?;
                let (_, angle) = quad_fold(&q.map(|j| points[j].to_array()), pair)?;
                out.folds.push((i, angle));
                splits[i] = split.into_vec();
            }
        }
        let mut index = vec![usize::MAX; points.len()];
        let mut local = Vec::new();
        for edge in edges {
            let &[(i, _), (j, _)] = edge.uses.as_slice() else {
                continue;
            };
            local.clear();
            let mut pair = [Vec::new(), Vec::new()];
            for (dest, row) in pair.iter_mut().zip([rows[i], rows[j]]) {
                for &v in row {
                    dest.push(crate::quad_ring::first_use(
                        v, points, &mut index, &mut local,
                    )?)
                }
            }
            let ends = edge.ends.map(|v| index[v]);
            let angle =
                edge_bends(&local, [&pair[0], &pair[1]], [&splits[i], &splits[j]], ends)?[1];
            let [a, b] = edge.ends;
            out.edges
                .push((edge.ends, (points[a] - points[b]).len(), angle));
            for &v in rows[i].iter().chain(rows[j]) {
                index[v] = usize::MAX
            }
        }
        Ok(out)
    }
}

/// Index both surfaces once. Match unique cycles (either winding) only
/// where each target corner maps back to its source. Results follow source rows.
pub fn peer_polygons(
    rows: &[&[usize]],
    faces: &[&[usize]],
    forward: &[Option<usize>],
    reverse: &[Option<usize>],
) -> Result<Vec<Option<usize>>, String> {
    use crate::mesh::DirectedFaceIndex;
    fn cycle(row: &[usize], labels: &[usize]) -> Result<Vec<usize>, String> {
        let mut key = patch_key(row, labels)?;
        if key[1] > key[key.len() - 1] {
            key[1..].reverse()
        }
        Ok(key)
    }
    fn cycles(rows: &[&[usize]], count: usize) -> Result<Vec<Vec<usize>>, String> {
        let labels = (0..count).collect::<Vec<_>>();
        rows.iter().map(|row| cycle(row, &labels)).collect()
    }
    let source = cycles(rows, forward.len())?;
    let target = cycles(faces, reverse.len())?;
    let mut left = DirectedFaceIndex::new(source.iter().map(Vec::as_slice));
    let mut right = DirectedFaceIndex::new(target.iter().map(Vec::as_slice));
    let mut out = vec![None; rows.len()];
    for (i, key) in source.iter().enumerate() {
        if left.take(key).is_none() {
            continue;
        }
        let Some(ids) = key
            .iter()
            .map(|&v| forward[v].filter(|&j| reverse.get(j) == Some(&Some(v))))
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        let mapped = cycle(&(0..ids.len()).collect::<Vec<_>>(), &ids)?;
        out[i] = right.take(&mapped).map(|p| p.0);
    }
    Ok(out)
}
/// Single-axis correction suggested by a four-point surface pick.
/// The caller still has to validate the full edited mesh and its attachments.
pub struct CornerLevel {
    pub picks: [usize; 4],
    pub vertex: usize,
    pub axis: usize,
    pub displacement: f64,
    pub checked: usize,
    pub neighbors: usize,
    pub worst: Option<usize>,
    pub increase: f64,
    pub before: f64,
    pub after: f64,
}

/// Try the plane through the other three picked points and measure how
/// the edit affects neighboring folds. Lengths are metres, angles radians.
/// Restrict perpendicular returns to convex, consistently oriented corners.
///
/// ```
/// use sculta_core::{spatial::level_corner, math::Vec3};
/// let p=[Vec3::ZERO,Vec3::X,Vec3::new(1.,1.,0.05),Vec3::Y];
/// let result=level_corner(&p,&[&[0,1,2,3]],&[0],[1,2,3]).unwrap().unwrap();
/// assert_eq!(result.axis,2);
/// assert!(result.after<1e-6 && result.before>0.01);
/// ```
pub fn level_corner(
    points: &[Vec3],
    rows: &[&[usize]],
    region: &[usize],
    axes: [i8; 3],
) -> Result<Option<CornerLevel>, String> {
    use crate::boundary::{CornerTriangulator, PolygonFrame, quad_fold};
    use std::collections::BTreeSet;
    if !(1..=2).contains(&region.len()) || region.iter().any(|&i| i >= rows.len()) {
        return Err("Expected one picked quad or a triangle pair".into());
    }
    let ring = region
        .iter()
        .flat_map(|&i| rows[i].iter().copied())
        .collect::<BTreeSet<_>>();
    if (region.len() == 1 && rows[region[0]].len() != 4) || ring.len() != 4 {
        return Ok(None);
    }
    if let &[i, j] = region {
        if i == j
            || rows[i].len() != 3
            || rows[j].len() != 3
            || patch_rim(&[rows[i], rows[j]], false)?.len() != 4
        {
            return Ok(None);
        }
    }
    let size = Envelope::measure(points.iter().copied())?.size.len();
    let mut support = Vec::new();
    let coords = |row: &[usize], v: &[Vec3]| {
        row.iter()
            .map(|&id| v.get(id).map(|p| p.to_array()).ok_or("Unknown corner"))
            .collect::<Result<Vec<_>, _>>()
    };
    let frame = |row: &[usize]| PolygonFrame::measure(&coords(row, points)?, true, 1e-14);
    let main = frame(rows[region[0]])?.normal;
    let mut panel = Vec::new();
    let mut adjacent = Vec::new();
    let fold = |v: &[Vec3], row: &[usize]| -> Result<f64, String> {
        let q: [usize; 4] = row.try_into().map_err(|_| "Expected four corners")?;
        let p = signed_axes(&q.map(|j| v[j]), axes)?;
        let split = CornerTriangulator::default()
            .triangles(&p.iter().map(|x| x.to_array()).collect::<Vec<_>>())?;
        Ok(quad_fold(
            &q.map(|j| v[j].to_array()),
            split
                .as_slice()
                .try_into()
                .map_err(|_| "Missing diagonal")?,
        )?
        .1)
    };
    for (i, &row) in rows.iter().enumerate() {
        if !row.iter().any(|v| ring.contains(v)) {
            continue;
        }
        let info = frame(row)?;
        if info.normal.dot(main) > 0.82 {
            panel.push(row)
        }
        if row.len() == 4 && !region.contains(&i) {
            adjacent.push((i, fold(points, row)?))
        }
        support.push((row, info));
    }
    if panel.is_empty() || panel.len() > 40 {
        return Ok(None);
    }
    let measures = |v: &[Vec3]| PatchMeasures::read(v, &panel, axes, 0.00025);
    let before = measures(points)?;
    let deg = |r: f64| (r.to_degrees() * 100.).round_ties_even() / 100.;
    let mut best = None;
    let mut edited = points.to_vec();
    for &id in &ring {
        let mut fixed = ring.iter().filter(|&&v| v != id).map(|&v| points[v]);
        let a = fixed.next().unwrap();
        let normal = (fixed.next().unwrap() - a).cross(fixed.next().unwrap() - a);
        let n = normal.to_array();
        let mut axis = 0;
        for i in 1..3 {
            if n[i].abs() > n[axis].abs() {
                axis = i
            }
        }
        if n[axis].abs() < 1e-12 {
            continue;
        }
        let d = (a - points[id]).dot(normal) / n[axis];
        if !(d.abs() > 1e-5 && d.abs() < size * 0.1) {
            continue;
        }
        let d = (d * 1e6).round_ties_even() / 1e6;
        edited[id] = points[id] + [Vec3::X, Vec3::Y, Vec3::Z][axis] * d;
        let mut valid = true;
        for (row, info) in &support {
            if row.contains(&id) && info.minimum_turn(&coords(row, &edited)?, 0.00025) <= 0. {
                valid = false;
                break;
            }
        }
        let candidate = if valid { measures(&edited).ok() } else { None };
        let mut worst = None;
        let mut increase = 0f64;
        if candidate.is_some() {
            for &(i, old) in &adjacent {
                if !rows[i].contains(&id) {
                    continue;
                }
                let Ok(next) = fold(&edited, rows[i]) else {
                    valid = false;
                    break;
                };
                let change = deg(next) - deg(old);
                if change > 0. && change >= increase {
                    increase = change;
                    worst = Some(i)
                }
            }
        }
        edited[id] = points[id];
        let Some(after) = candidate else { continue };
        if !valid
            || deg(after.draw) >= deg(before.draw) - 1.
            || deg(after.fold) > deg(before.fold) + 1.
        {
            continue;
        }
        let score = ((deg(after.draw) * 10.).round_ties_even(), increase, d.abs());
        if best.as_ref().is_none_or(|(s, _)| score < *s) {
            best = Some((
                score,
                CornerLevel {
                    picks: ring.iter().copied().collect::<Vec<_>>().try_into().unwrap(),
                    vertex: id,
                    axis,
                    displacement: d,
                    checked: panel.len(),
                    neighbors: adjacent.len(),
                    worst,
                    increase: increase.to_radians(),
                    before: before.draw,
                    after: after.draw,
                },
            ));
        }
    }
    Ok(best.map(|(_, proposal)| proposal))
}

/// Viewpoint for inspecting a face or one of its boundary segments.
/// Distances are in metres. A boxed-in view needs isolation of the subject.
pub struct FaceView {
    pub eye: Vec3,
    pub target: Vec3,
    pub fov: f64,
    pub near: f64,
    pub isolate: bool,
}
impl FaceView {
    /// Rank by weighted projected double area, excluding small faces
    /// relative to the squared bounds diagonal. A zero weight skips a row.
    /// The first face wins an exact tie. Returned scores have area units.
    pub fn prioritize(
        points: &[Vec3],
        rows: &[&[usize]],
        weights: &[f64],
        minimum: f64,
    ) -> Result<Option<(f64, usize)>, String> {
        if rows.len() != weights.len() || !minimum.is_finite() || minimum < 0. {
            return Err("Invalid face selection weights".into());
        }
        let size = Envelope::measure(points.iter().copied())?
            .size
            .len()
            .max(1e-6);
        let mut best = None;
        let mut corners = Vec::new();
        for (i, (&row, &weight)) in rows.iter().zip(weights).enumerate() {
            if !weight.is_finite() || weight < 0. {
                return Err("Expected nonnegative face weight".into());
            }
            if weight == 0. {
                continue;
            }
            corners.clear();
            for &j in row {
                corners.push(points.get(j).ok_or("Unknown view corner")?.to_array());
            }
            let area = crate::boundary::PolygonFrame::measure(&corners, true, 1e-14)?.magnitude;
            if area <= 0. || area < size * size * minimum {
                continue;
            }
            let score = area * weight;
            if !score.is_finite() {
                return Err("Invalid weighted area".into());
            }
            if best.is_none_or(|(s, _)| score > s) {
                best = Some((score, i))
            }
        }
        Ok(best)
    }
    /// Prefer the normal direction, then test four oblique directions
    /// against the same surface index. A segment is specified by corner indices.
    ///
    /// ```
    /// use sculta_core::{features::SurfaceRays, math::Vec3, spatial::FaceView};
    /// let scene=SurfaceRays::new([[Vec3::ZERO,Vec3::X,Vec3::Y]]).unwrap();
    /// let row=[Vec3::ZERO,Vec3::X,Vec3::X+Vec3::Y,Vec3::Y];
    /// let view=FaceView::plan(&row,Some([0,1]),&scene).unwrap();
    /// assert_eq!(FaceView::prioritize(&row,&[&[0,1,2,3]],&[0.5],0.).unwrap(),Some((1.,0)));
    /// assert!(!view.isolate && view.eye.z>0.);
    /// assert!((view.target.y-0.1).abs()<1e-12);
    /// ```
    pub fn plan(
        row: &[Vec3],
        edge: Option<[usize; 2]>,
        scene: &crate::features::SurfaceRays,
    ) -> Result<Self, String> {
        use crate::boundary::PolygonFrame;
        use crate::features::Clearance;
        let frame = PolygonFrame::measure(
            &row.iter().map(|p| p.to_array()).collect::<Vec<_>>(),
            true,
            1e-14,
        )?;
        if frame.magnitude < 1e-14 {
            return Err("Missing inspection normal".into());
        }
        let mut target = frame.center;
        if let Some([a, b]) = edge {
            if a >= row.len() || b >= row.len() || ![1, row.len() - 1].contains(&a.abs_diff(b)) {
                return Err("Expected consecutive corners".into());
            }
            target = target * 0.2 + (row[a] + row[b]) * 0.4;
        }
        let distance =
            (row.iter().map(|&p| (p - target).len()).fold(0., f64::max) * 1.45).max(0.001);
        let normal = frame.normal;
        let axis = normal.to_array().map(f64::abs);
        let i = (0..3).min_by(|&a, &b| axis[a].total_cmp(&axis[b])).unwrap();
        let tangent = normal.cross([Vec3::X, Vec3::Y, Vec3::Z][i]).normalized();
        let up = normal.cross(tangent);
        let mut travel = 0.;
        let mut direction = normal;
        for offset in [Vec3::ZERO, up, -up, tangent, -tangent] {
            let d = (normal + offset * 0.65).normalized();
            let hit = Clearance::METRES.ahead(scene, target, d, distance * 1.1)?;
            let available = hit.map_or(distance, |h| h.distance * 0.9);
            if available > travel {
                travel = available;
                direction = d
            }
            if available >= distance * 0.95 {
                break;
            }
        }
        let isolate = travel < distance * 0.42;
        if isolate {
            travel = distance;
            direction = normal
        }
        let fov = (2. * (distance * 0.75 / travel).atan()).min(105_f64.to_radians());
        Ok(Self {
            eye: target + direction * travel,
            target,
            fov,
            near: (travel * 0.01).max(1e-5),
            isolate,
        })
    }
}

/// Compute new positions for an isolated face without modifying geometry
/// or cached certificates. Results use single precision storage.
pub fn detached_positions(
    mesh: &crate::mesh::PolyMesh,
    face: usize,
    distance: f64,
) -> Result<Vec<(usize, Vec3)>, String> {
    let ring = &mesh.faces.get(face).ok_or("Missing face")?.verts;
    let ids: std::collections::HashSet<_> = ring.iter().copied().collect();
    if ids.len() != ring.len() || ids.len() < 3 || ids.iter().any(|&v| v >= mesh.verts.len()) {
        return Err("Invalid face boundary".into());
    }
    for (index, other) in mesh.faces.iter().enumerate() {
        if index != face && other.verts.iter().any(|v| ids.contains(v)) {
            return Err("Face shares a vertex".into());
        }
    }
    let normal = mesh.face_normal(face);
    if normal.len_sq() == 0. || !distance.is_finite() {
        return Err("Invalid offset direction or distance".into());
    }
    let shift = normal * distance;
    ring.iter().map(|&id| {
        let q = (mesh.verts[id] + shift).to_array().map(|v| f64::from(v as f32));
        let stored = Vec3::from_array(q);
        stored.is_finite().then_some((id, stored)).ok_or_else(|| "Offset exceeds storage range".into())
    }).collect()
}

/// Compare ordered displacements against the first pair and the requested
/// travel. No recentering or correspondence search is permitted.
pub fn matches_travel(
    before: &[Vec3],
    after: &[Vec3],
    travel: f64,
    tolerance: f64,
) -> Result<bool, String> {
    if !travel.is_finite() || travel < 0. || !tolerance.is_finite() || tolerance < 0. {
        return Err("Invalid travel tolerance".into());
    }
    let offsets = ordered_offsets(before, after)?;
    let first = *offsets.first().ok_or("Missing displacement")?;
    Ok((first.len() - travel).abs() <= tolerance
        && offsets.iter().all(|&d| (d - first).to_array().iter().all(|x| x.abs() <= tolerance)))
}

/// Symmetric offsets at a polygon's vertex mean. Bound the motion by both
/// local edge length and footprint radius. All lengths are in scaled units.
pub struct NormalOffsets {
    pub center: Vec3,
    pub radius: f64,
    pub offsets: [Vec3; 2],
}

impl NormalOffsets {
    /// Round displayed landmarks on their coordinate grids. Compute the
    /// framing span from the unrounded radius before decimal rounding.
    pub fn report(&self, framing_factor: f64) -> Result<(Self, f64), String> {
        if !framing_factor.is_finite() || framing_factor <= 0. {
            return Err("invalid offset framing factor".into());
        }
        let center = quantized_landmarks(&[self.center.to_array()], 1., 10_000.)?;
        let steps = quantized_landmarks(&self.offsets.map(Vec3::to_array), 1., 100_000.)?;
        let frame = Self {
            center: Vec3::from_array(center[0]),
            radius: MotionProfile::rounded(self.radius, 4)?,
            offsets: [Vec3::from_array(steps[0]), Vec3::from_array(steps[1])],
        };
        let span = MotionProfile::rounded(self.radius * framing_factor, 4)?;
        Ok((frame, span))
    }

    pub fn measure(
        ring: &[[f64; 3]],
        scale: f64,
        min_area_vector: f64,
        min_radius: f64,
        edge_fraction: f64,
        radial_fraction: f64,
    ) -> Result<Self, String> {
        if ring.len() < 3 || [scale, min_area_vector, min_radius, edge_fraction, radial_fraction]
            .iter().any(|&v| !v.is_finite() || v <= 0.)
        {
            return Err("Invalid normal offset parameters".into());
        }
        let mut points: Vec<_> = ring.iter().map(|p| p.map(|x| x * scale)).collect();
        let center = landmark_center(&points)?;
        let mut radius = min_radius;
        let mut shortest = f64::INFINITY;
        let mut previous = Vec3::from_array(points[points.len() - 1]);
        for row in &mut points {
            let current = Vec3::from_array(*row);
            shortest = shortest.min(WitnessGap::measure(previous, current, 0.)?.distance);
            let spoke = WitnessGap::measure(center, current, 0.)?;
            radius = radius.max(spoke.distance);
            *row = spoke.delta.to_array();
            previous = current;
        }
        let frame = crate::boundary::PolygonFrame::measure(&points, false, min_area_vector)?;
        if frame.magnitude < min_area_vector {
            return Err("No stable face normal".into());
        }
        let step = frame.normal * (edge_fraction * shortest).min(radial_fraction * radius);
        if !step.is_finite() {
            return Err("Invalid normal offset".into());
        }
        Ok(Self { center, radius, offsets: [step, -step] })
    }
}

/// Retain ordered samples outside earlier open exclusion balls in the same
/// group. Only retained rows reserve their key. Distances use input units.
pub fn spaced_samples(
    samples: &[([f64; 3], f64, usize, usize)],
    fraction: f64,
    limit: usize,
) -> Result<Vec<usize>, String> {
    if !fraction.is_finite() || fraction < 0. {
        return Err("Invalid spacing fraction".into());
    }
    let mut keys = std::collections::HashSet::new();
    let mut kept = Vec::new();
    let mut regions = Vec::new();
    'candidate: for (id, &(xyz, span, group, key)) in samples.iter().enumerate() {
        if kept.len() == limit {
            break;
        }
        let point = Vec3::from_array(xyz);
        let radius = fraction * span;
        if !point.is_finite() || !radius.is_finite() || span < 0. {
            return Err("Invalid sample region".into());
        }
        if keys.contains(&key) {
            continue;
        }
        for &(owner, center, r) in &regions {
            if group == owner && WitnessGap::measure(center, point, r)?.distance < r {
                continue 'candidate;
            }
        }
        keys.insert(key);
        regions.push((group, point, radius));
        kept.push(id);
    }
    Ok(kept)
}

/// Partition a ring by a chord after an optional cyclic advance of both
/// endpoints. Child loops address the original corner slots. A missing
/// partition indicates a boundary side or a fold against the parent area.
pub fn oriented_chord(
    ring: &[[f64; 3]],
    ends: [usize; 2],
    advance: i32,
) -> Result<([usize; 2], Option<[Vec<usize>; 2]>), String> {
    use crate::boundary::{CornerTriangulator, polygon_vector};

    let n = ring.len();
    if !(4..=256).contains(&n)
        || ends.iter().any(|&i| i >= n)
        || ring.iter().flatten().any(|x| !x.is_finite())
    {
        return Err("Invalid ring or endpoint".into());
    }
    let stride = advance.rem_euclid(n as i32) as usize;
    let mut edge = ends.map(|i| (i + stride) % n);
    edge.sort_unstable();
    let [a, b] = edge;
    if b - a < 2 || b - a == n - 1 {
        return Ok((edge, None));
    }
    let normal = Vec3::from_array(polygon_vector(ring.iter().copied(), true));
    let mut draw = CornerTriangulator::default();
    let mut children = [Vec::new(), Vec::new()];
    for (row, (start, stop)) in children.iter_mut().zip([(a, b), (b, a + n)]) {
        row.extend((start..=stop).map(|k| k % n));
        let points: Vec<_> = row.iter().map(|&i| ring[i]).collect();
        // A triangle needs no diagonal and no normalized face normal.
        // Test its signed area directly, including very small triangles.
        let triangles = if points.len() == 3 {
            smallvec::smallvec![[0, 1, 2]]
        } else if let Ok(rows) = draw.triangles(&points) {
            rows
        } else {
            return Ok((edge, None));
        };
        for tri in triangles {
            let area = polygon_vector(tri.map(|i| points[i]), true);
            let aligned = normal.dot(Vec3::from_array(area));
            if !aligned.is_finite() || aligned <= 0. {
                return Ok((edge, None));
            }
        }
    }
    Ok((edge, Some(children)))
}

/// A spatial descriptor with an optional orientation and extent. Missing
/// channels can be represented by zero on both sides of the comparison.
#[derive(Clone, Copy)]
pub struct SpatialDescriptor {
    pub center: Vec3,
    pub direction: Vec3,
    pub extent: f64,
}

impl SpatialDescriptor {
    /// Rank by squared residual. The position window is closed and the
    /// direction window is open. Weights apply only after both gates pass.
    pub fn residual(
        self,
        sample: Self,
        radius: f64,
        direction_limit_sq: f64,
        weights: [f64; 2],
    ) -> Result<Option<f64>, String> {
        let p = sample.center - self.center;
        let d = sample.direction - self.direction;
        let h = sample.extent - self.extent;
        let (r2, d2) = (p.dot(p), d.dot(d));
        let cost = r2 + d2 * weights[0] + (h * h) * weights[1];
        if ![cost, radius, direction_limit_sq, weights[0], weights[1]]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.)
        {
            return Err("Invalid spatial metric".into());
        }
        Ok((r2 <= radius * radius && d2 < direction_limit_sq).then_some(cost))
    }
}

/// Count coordinate matches without welding coincident source vertices.
/// A single matching index is returned only for an unambiguous hit.
pub fn locate_sample(
    points: &[[f64; 3]],
    scale: f64,
    target: [f64; 3],
    tolerance: f64,
) -> Result<(usize, Option<usize>), String> {
    if !scale.is_finite() || scale <= 0. || !tolerance.is_finite() || tolerance < 0.
        || !target.iter().all(|v| v.is_finite())
    {
        return Err("Invalid coordinate search".into());
    }
    let mut count = 0;
    let mut index = None;
    for (i, p) in points.iter().enumerate() {
        let q = p.map(|x| x * scale);
        if !q.iter().all(|v| v.is_finite()) {
            return Err("Invalid source coordinate".into());
        }
        if (0..3).all(|k| (q[k] - target[k]).abs() <= tolerance) {
            count += 1;
            index = Some(i);
        }
    }
    Ok((count, index.filter(|_| count == 1)))
}

/// Check that a short series of distinct landmarks spans at least two
/// independent directions. Measure rank on consecutive displacements.
pub fn spans_directions(points: &[[f64; 3]]) -> Result<bool, String> {
    if points.len() < 3 || !points.iter().flatten().all(|v| v.is_finite()) {
        return Ok(false);
    }
    let mut seen = std::collections::HashSet::new();
    if points.iter().any(|p| !seen.insert(p.map(|x| if x == 0. { 0 } else { x.to_bits() }))) {
        return Ok(false);
    }
    let mut steps: Vec<[f64; 3]> = points.windows(2)
        .map(|pair| std::array::from_fn(|k| pair[1][k] - pair[0][k]))
        .collect();
    let (_, values) = orthogonal_columns(&mut steps)?;
    let limit = values.into_iter().fold(0., f64::max) * steps.len().max(3) as f64 * f64::EPSILON;
    Ok(values.into_iter().filter(|&v| v > limit).count() >= 2)
}

/// Report scalar measurements at a fixed decimal precision without
/// first scaling into integer ticks or passing through single precision.
pub fn decimal_measurements(values: &[f64], places: usize) -> Result<Vec<f64>, String> {
    values.iter().map(|&v| MotionProfile::rounded(v, places)).collect()
}

/// A signed section sampled at equally spaced stations about its midpoint.
/// Missing rays stay missing. A broken trace has no chord-relative relief.
pub struct SectionReadout<const N: usize> {
    pub offsets: [f64; N],
    pub relief: Option<f64>,
    pub amplitude: f64,
    pub step: f64,
}

impl<const N: usize> SectionReadout<N> {
    /// Distances share the caller's units. Precision applies separately to
    /// offsets, midpoint relief and station spacing, never to the amplitude.
    pub fn measure(
        samples: [f64; N], span: f64, minimum: f64, precision: [usize; 3],
    ) -> Result<Self, String> {
        if N < 3 || N % 2 == 0 || !span.is_finite() || span <= 0.
            || !minimum.is_finite() || minimum < 0. || !samples[N / 2].is_finite()
        {
            return Err("invalid section sampling".into());
        }
        let mut offsets = samples;
        let mut amplitude = minimum;
        let mut complete = true;
        for value in &mut offsets {
            if value.is_nan() {
                complete = false;
                continue;
            }
            amplitude = amplitude.max(value.abs());
            *value = MotionProfile::rounded(*value, precision[0])?;
        }
        let relief = complete.then(|| MotionProfile::rounded(samples[N / 2], precision[1])).transpose()?;
        let step = MotionProfile::rounded(span / (N - 1) as f64, precision[2])?;
        Ok(Self { offsets, relief, amplitude, step })
    }
}

/// A bounded Cartesian grid for comparing two sets of samples.
pub struct ComparisonGrid {
    pub origin: [f64; 3],
    pub step: [f64; 3],
    pub shape: [usize; 3],
    pub tolerance: f64,
}

pub struct ComparisonCell {
    pub index: [usize; 3],
    pub bands: [u8; 2],
    pub bounds: [[f64; 3]; 2],
}

pub struct ComparisonRegions {
    pub cells: Vec<ComparisonCell>,
    pub windows: Vec<[[f64; 3]; 2]>,
    pub tolerance_mm: f64,
}

impl ComparisonGrid {
    fn valid(&self) -> bool {
        self.shape.iter().all(|&n| (1..=64).contains(&n))
            && self.step.iter().all(|&s| s.is_finite() && s > 0.0)
            && self.origin.iter().all(|v| v.is_finite())
            && self.tolerance.is_finite() && self.tolerance >= 0.0
    }

    /// Each [cell, vertex count] contributes a polygon once. The last row
    /// holds totals. Columns are reference, candidate and signed difference.
    pub fn triangle_costs(
        cells: usize,
        reference: &[[i64; 2]],
        candidate: &[[i64; 2]],
    ) -> Result<Vec<[i64; 3]>, String> {
        if !(1..=64 * 64 * 64).contains(&cells) {
            return Err("Invalid comparison cell count".into());
        }
        let mut rows = vec![[0_i64; 3]; cells + 1];
        for (column, faces) in [reference, candidate].into_iter().enumerate() {
            for &[index, vertices] in faces {
                if !(0..cells as i64).contains(&index) || vertices < 3 {
                    return Err("Invalid polygon cost".into());
                }
                let cost = vertices - 2;
                rows[cells][column] = rows[cells][column]
                    .checked_add(cost)
                    .ok_or("Triangle count overflow")?;
                // Each cell is bounded by the checked running total.
                rows[index as usize][column] += cost;
            }
        }
        for row in &mut rows {
            row[2] = row[0] - row[1];
        }
        Ok(rows)
    }

    /// Enumerate cells in the same row-major order as classify. Detail
    /// windows overlap cells and never contribute to the triangle budget.
    pub fn regions(&self, windows_mm: &[[[f64; 3]; 2]]) -> Result<ComparisonRegions, String> {
        if !self.valid()
            || windows_mm.iter().flatten().flatten().any(|v| !v.is_finite())
        {
            return Err("Invalid comparison regions".into());
        }
        let mut cells = Vec::with_capacity(self.shape.iter().product());
        for i in 0..self.shape[0] {
            for j in 0..self.shape[1] {
                for k in 0..self.shape[2] {
                    let index = [i, j, k];
                    let bands = [0_usize, 2].map(|axis| {
                        let center = (index[axis] as f64 + 0.5) / self.shape[axis] as f64;
                        if center < 0.33 { 0 } else if center > 0.67 { 2 } else { 1 }
                    });
                    let low = std::array::from_fn(|a| self.origin[a] + self.step[a] * index[a] as f64);
                    let high = std::array::from_fn(|a| low[a] + self.step[a]);
                    cells.push(ComparisonCell { index, bands, bounds: [low, high] });
                }
            }
        }
        let windows = windows_mm.iter().map(|[low, high]| [
            low.map(|x| x / 1000.0 - self.tolerance),
            high.map(|x| x / 1000.0 + self.tolerance),
        ]).collect();
        let tolerance_mm = MotionProfile::rounded(1000.0 * self.tolerance, 3)?;
        Ok(ComparisonRegions { cells, windows, tolerance_mm })
    }

    /// Fit a comparison lattice to two packed mesh envelopes. The reference
    /// span controls both the cell count and the edge matching tolerance.
    pub fn from_packed_bounds(
        reference: [[f32; 3]; 2],
        candidate: [[f32; 3]; 2],
    ) -> Result<(Self, [f32; 3], f64), String> {
        for bounds in [reference, candidate] {
            if bounds.iter().flatten().any(|v| !v.is_finite())
                || (0..3).any(|i| bounds[0][i] > bounds[1][i])
            {
                return Err("Invalid mesh bounds".into());
            }
        }
        let span = (0..3)
            .map(|i| reference[1][i] - reference[0][i])
            .fold(0.0_f32, f32::max);
        if !span.is_finite() || f64::from(span) < 1e-8 {
            return Err("No reference extent".into());
        }
        let low: [f32; 3] = std::array::from_fn(|i| reference[0][i].min(candidate[0][i]));
        let high: [f32; 3] = std::array::from_fn(|i| reference[1][i].max(candidate[1][i]));
        let extent: [f32; 3] = std::array::from_fn(|i| high[i] - low[i]);
        if extent.iter().any(|v| !v.is_finite()) {
            return Err("Unrepresentable comparison bounds".into());
        }
        let scale = f64::from(span);
        let shape = extent.map(|v| (v / span * 7.0).ceil().clamp(1.0, 7.0) as usize);
        let step = std::array::from_fn(|i| {
            (f64::from(extent[i]) / shape[i] as f64).max(scale * 0.0001)
        });
        let grid = Self {
            origin: low.map(f64::from),
            step,
            shape,
            tolerance: scale * 0.003,
        };
        Ok((grid, high, scale))
    }

    /// Assign each polygon once. Keep packed precision through subtraction
    /// of the origin, then divide by the double-precision step.
    pub fn packed_face_cells(
        &self,
        corners: &[[f32; 3]],
        width: usize,
    ) -> Result<Vec<i64>, String> {
        if width < 3 || corners.is_empty() || corners.len() % width != 0 {
            return Err("Invalid polygon group".into());
        }
        let offsets: Vec<_> = corners.chunks_exact(width).map(|face| {
            std::array::from_fn(|i| {
                let mean = face.iter().map(|p| p[i]).sum::<f32>() / width as f32;
                f64::from(mean - self.origin[i] as f32)
            })
        }).collect();
        let relative = Self { origin: [0.0; 3], ..*self };
        relative.classify(&offsets, &[], 0)?.ok_or_else(|| "Invalid face bins".into())
    }

    /// Return row-major cell indices, or None when the directed candidate
    /// count in the expanded cells exceeds the supplied pair budget.
    pub fn classify(
        &self,
        points: &[[f64; 3]],
        other: &[[f64; 3]],
        budget: u64,
    ) -> Result<Option<Vec<i64>>, String> {
        if !self.valid()
            || points.iter().chain(other).flatten().any(|v| !v.is_finite())
        {
            return Err("Invalid comparison grid or samples".into());
        }
        let index = |[x, y, z]: [usize; 3]| (x * self.shape[1] + y) * self.shape[2] + z;
        let mut bins = Vec::with_capacity(points.len());
        for point in points {
            let cell = std::array::from_fn(|i| {
                let t = (point[i] - self.origin[i]) / self.step[i];
                (t.floor() as usize).min(self.shape[i] - 1)
            });
            bins.push(index(cell) as i64);
        }
        if (points.len() as u128) * (other.len() as u128) <= u128::from(budget) {
            return Ok(Some(bins));
        }
        let mut counts = vec![0_u64; self.shape.iter().product()];
        for &bin in &bins {
            counts[bin as usize] += 1;
        }
        let bounds: [Vec<_>; 3] = std::array::from_fn(|i| {
            (0..self.shape[i])
                .map(|j| {
                    let lo = self.origin[i] + self.step[i] * j as f64;
                    (lo - self.tolerance, lo + self.step[i] + self.tolerance)
                })
                .collect()
        });
        let mut remaining = budget;
        for point in other {
            // A sample on a shared boundary contributes to both closed intervals.
            let cells: [u64; 3] = std::array::from_fn(|i| {
                let mut mask = 0;
                for (j, &(lo, hi)) in bounds[i].iter().enumerate() {
                    if lo <= point[i] && point[i] <= hi {
                        mask |= 1_u64 << j;
                    }
                }
                mask
            });
            let members = |mut mask: u64| {
                std::iter::from_fn(move || {
                    if mask == 0 {
                        return None;
                    }
                    let bit = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    Some(bit)
                })
            };
            for x in members(cells[0]) {
                for y in members(cells[1]) {
                    for z in members(cells[2]) {
                        let Some(left) = remaining.checked_sub(counts[index([x, y, z])]) else {
                            return Ok(None);
                        };
                        remaining = left;
                    }
                }
            }
        }
        Ok(Some(bins))
    }
}

/// Midpoint samples in first-use edge order. Crease flags are indexed by
/// edge, while the other arrays have one entry per subdivision.
pub struct WireSamples {
    pub positions: Vec<[f64; 3]>,
    pub directions: Vec<[f64; 3]>,
    pub mass: Vec<f64>,
    pub edges: Vec<i64>,
    pub sharp: Vec<u8>,
}

impl WireSamples {
    /// Return None if the subdivided wire would exceed the sample budget.
    pub fn from_polygons(
        points: &[[f32; 3]],
        faces: &[&[usize]],
        tolerance: f64,
        budget: usize,
    ) -> Result<Option<Self>, String> {
        if faces.is_empty() || !tolerance.is_finite() || tolerance <= 0.0
            || points.iter().flatten().any(|v| !v.is_finite())
        {
            return Err("Invalid wire comparison".into());
        }
        let point = |i: usize| points[i].map(f64::from);
        let mut normals = Vec::with_capacity(faces.len());
        let mut ids = std::collections::HashMap::new();
        let mut edges = Vec::new();
        let mut uses = Vec::new();
        for (face, &ring) in faces.iter().enumerate() {
            if ring.len() < 3 || ring.iter().any(|&i| i >= points.len()) {
                return Err("Invalid wire polygon".into());
            }
            let area = crate::boundary::polygon_vector(ring.iter().copied().map(point), false);
            let normal = Vec3::from_array(area);
            normals.push(normal / normal.len().max(1e-12));
            // Diagnostic input can contain repeated corners. Keep the point
            // edge and its zero weight rather than certifying a solid.
            for (a, b) in crate::boundary::sides(ring) {
                let key = crate::mesh::edge_key(a, b);
                let id = *ids.entry(key).or_insert_with(|| {
                    edges.push(key);
                    uses.push(([0; 2], 0));
                    edges.len() - 1
                });
                if edges.len() > budget {
                    return Ok(None);
                }
                let (pair, count) = &mut uses[id];
                if *count < 2 {
                    pair[*count] = face;
                }
                *count += 1;
            }
        }
        drop(ids);
        let mut counts = Vec::with_capacity(edges.len());
        let mut total = 0;
        for &(a, b) in &edges {
            let start = Vec3::from_array(point(a));
            let delta = Vec3::from_array(point(b)) - start;
            let length = delta.len();
            let count = (length / tolerance).ceil().clamp(1.0, 512.0) as usize;
            if count > budget - total {
                return Ok(None);
            }
            total += count;
            counts.push(count);
        }
        let mut data = Self {
            positions: Vec::with_capacity(total),
            directions: Vec::with_capacity(total),
            mass: Vec::with_capacity(total),
            edges: Vec::with_capacity(total),
            sharp: Vec::with_capacity(edges.len()),
        };
        let limit = 25.0_f64.to_radians().cos();
        for (id, ((a, b), count)) in edges.into_iter().zip(counts).enumerate() {
            let start = Vec3::from_array(point(a));
            let delta = Vec3::from_array(point(b)) - start;
            let length = delta.len();
            let sharp = match uses[id] {
                ([a, b], 2) => normals[a].dot(normals[b]) < limit,
                _ => true,
            };
            data.sharp.push(u8::from(sharp));
            let axis = (delta / length.max(1e-10)).to_array();
            let mass = (length / count as f64) * if sharp { 2.0 } else { 1.0 };
            for i in 0..count {
                let t = (i as f64 + 0.5) / count as f64;
                data.positions.push((start + delta * t).to_array());
                data.directions.push(axis);
                data.mass.push(mass);
                data.edges.push(id as i64);
            }
        }
        Ok(Some(data))
    }
}

/// Match oriented edge samples in both directions. Each row is a point and
/// a tangent. Mark all counterparts, even when several share a single hit.
pub fn edge_sample_matches(
    left: &[[[f64; 3]; 2]],
    right: &[[[f64; 3]; 2]],
    bounds: [[f32; 3]; 2],
    tolerance: f64,
) -> Result<Vec<u8>, String> {
    let [low, high] = bounds;
    let extent: [f32; 3] = std::array::from_fn(|i| high[i] - low[i]);
    if !tolerance.is_finite() || tolerance <= 0.0
        || extent.iter().any(|v| !v.is_finite() || *v < 0.0)
        || left.iter().chain(right).flatten().flatten().any(|v| !v.is_finite())
    {
        return Err("Invalid edge comparison".into());
    }
    let span = extent.into_iter().fold(0.0, f32::max);
    let width = (tolerance * 2.01).max(f64::from(span) / (1 << 20) as f64);
    let cell = |p: [f64; 3], shift: f64| -> [i32; 3] {
        std::array::from_fn(|i| {
            let at = (p[i] - f64::from(low[i])) / width;
            (at - shift).floor() as i32
        })
    };
    let mut bins = std::collections::HashMap::<_, Vec<usize>>::new();
    for (j, &[point, _]) in right.iter().enumerate() {
        bins.entry(cell(point, 0.0)).or_default().push(j);
    }
    // Preserve the XYZ reduction order at the alignment and distance limits.
    let dot = |a: [f64; 3], b: [f64; 3]| (a[0] * b[0] + a[2] * b[2]) + a[1] * b[1];
    let limit = tolerance * tolerance;
    let mut hits = vec![0; left.len() + right.len()];
    let (found, used) = hits.split_at_mut(left.len());
    for (i, &[point, axis]) in left.iter().enumerate() {
        let lower = cell(point, 0.5);
        // Width exceeds the diameter, so at most two bins per axis intersect.
        for mask in 0..8 {
            let key: [i32; 3] = std::array::from_fn(|k| lower[k].saturating_add((mask >> k) & 1));
            let Some(indices) = bins.get(&key) else { continue };
            for &j in indices {
                if found[i] != 0 && used[j] != 0 {
                    continue;
                }
                let [target, direction] = right[j];
                let delta = std::array::from_fn(|k| point[k] - target[k]);
                if dot(delta, delta) <= limit && dot(axis, direction).abs() >= 0.94 {
                    found[i] = 1;
                    used[j] = 1;
                }
            }
        }
    }
    Ok(hits)
}

/// Preserve sample order and retain only the weight of unmatched samples.
pub fn unmatched_weights(weights: &[f64], matched: &[u8]) -> Result<Vec<f64>, String> {
    if weights.len() != matched.len()
        || weights.iter().any(|&v| !v.is_finite() || v < 0.0)
        || matched.iter().any(|&hit| hit > 1)
    {
        return Err("Invalid sample weights or match flags".into());
    }
    Ok(weights
        .iter()
        .zip(matched)
        .map(|(&w, &hit)| if hit == 0 { w } else { 0.0 })
        .collect())
}

/// Ordered samples of an edge network. Mass and residual are lengths,
/// optionally weighted by a feature class. Edge IDs may repeat.
pub struct EdgeSamples<'a> {
    pub positions: &'a [[f64; 3]],
    pub directions: &'a [[f64; 3]],
    pub cells: &'a [i64],
    pub edges: &'a [i64],
    pub mass: &'a [f64],
    pub residual: &'a [f64],
}

pub struct EdgeMarker {
    pub edge: usize,
    pub center_mm: [f64; 3],
    pub direction: [f64; 3],
}

pub struct RegionComparison {
    pub bounds_mm: [[f64; 3]; 2],
    pub discrepancy: f64,
    pub importance: f64,
    pub fractions: [f64; 2],
    pub markers: [Option<EdgeMarker>; 2],
}

// Balance long contiguous runs without changing the order of the eight
// accumulators or mixing the short tail into their reduction.
fn edge_mass<T: Copy + Default + std::ops::Add<Output = T> + std::ops::AddAssign>(values: &[T]) -> T {
    fn block<T: Copy + Default + std::ops::Add<Output = T> + std::ops::AddAssign>(values: &[T]) -> T {
        if values.len() > 128 {
            let at = (values.len() / 2) & !7;
            return block(&values[..at]) + block(&values[at..]);
        }
        let mut lanes = [T::default(); 8];
        let mut chunks = values.chunks_exact(8);
        for chunk in chunks.by_ref() {
            for (lane, x) in lanes.iter_mut().zip(chunk) {
                *lane += *x;
            }
        }
        let [a, b, c, d, e, f, g, h] = lanes;
        let head = ((a + b) + (c + d)) + ((e + f) + (g + h));
        chunks.remainder().iter().fold(head, |sum, &x| sum + x)
    }
    values.chunks(8192).fold(T::default(), |sum, row| sum + block(row))
}

impl EdgeSamples<'_> {
    fn selected_mass(
        &self, bounds: &[[f64; 3]; 2], cell: Option<i64>, mark: bool,
    ) -> Result<(f64, f64, Option<EdgeMarker>), String> {
        let n = self.positions.len();
        if [self.directions.len(), self.cells.len(), self.edges.len(),
            self.mass.len(), self.residual.len()].iter().any(|&v| v != n)
        {
            return Err("unequal sample counts".into());
        }
        let mut lengths = Vec::new();
        let mut errors = Vec::new();
        let mut counts = std::collections::BTreeMap::<i64, f64>::new();
        let mut unmatched = Vec::new();
        for (i, p) in self.positions.iter().enumerate() {
            let included = match cell {
                Some(id) => self.cells[i] == id,
                None => (0..3).all(|a| bounds[0][a] <= p[a] && p[a] <= bounds[1][a]),
            };
            if !included {
                continue;
            }
            let (total, gap) = (self.mass[i], self.residual[i]);
            if !total.is_finite() || !gap.is_finite() || gap < 0. || gap > total
                || self.edges[i] < 0 || p.iter().any(|v| !v.is_finite())
            {
                return Err("invalid weighted edge sample".into());
            }
            lengths.push(total);
            errors.push(gap);
            if mark && gap > 0. {
                *counts.entry(self.edges[i]).or_default() += gap;
                unmatched.push(i);
            }
        }
        let (total, gap) = (edge_mass(&lengths), edge_mass(&errors));
        // Strict replacement in ascending key order retains the lowest ID on ties.
        let winner = counts.into_iter().reduce(|a, b| if b.1 > a.1 { b } else { a });
        let Some((id, _)) = winner else { return Ok((total, gap, None)) };
        let mut hits = unmatched.into_iter().filter(|&i| self.edges[i] == id);
        let first = hits.next().ok_or("missing edge sample")?;
        let mut sum = Vec3::from_array(self.positions[first]);
        let mut count = 1usize;
        for i in hits {
            sum += Vec3::from_array(self.positions[i]);
            count += 1;
        }
        let center = (sum / count as f64).to_array();
        let marker = EdgeMarker {
            edge: usize::try_from(id).map_err(|_| "invalid edge index")?,
            center_mm: quantized_landmarks(&[center], 1000., 1.)?[0],
            direction: quantized_landmarks(&[self.directions[first]], 1., 1000.)?[0],
        };
        Ok((total, gap, Some(marker)))
    }
}

impl RegionComparison {
    /// Compare a disjoint cell or an inclusive window of two sampled networks.
    /// Bounds and reference extent are in metres. Only the displayed fractions
    /// are decimal-rounded. Importance uses the nearest fixed-grid value.
    pub fn measure(
        clouds: [EdgeSamples<'_>; 2], bounds: [[f64; 3]; 2], cell: Option<i64>,
        extent: f64, mark: bool,
    ) -> Result<Self, String> {
        if !extent.is_finite() || extent <= 0. || cell.is_some_and(|id| id < 0)
            || (0..3).any(|i| bounds[0][i] > bounds[1][i])
        {
            return Err("invalid comparison region".into());
        }
        let corners = quantized_landmarks(&bounds, 1000., 100.)?;
        let (a, x, left) = clouds[0].selected_mass(&bounds, cell, mark)?;
        let (b, y, right) = clouds[1].selected_mass(&bounds, cell, mark)?;
        let full = a + b;
        let error = x + y;
        let ratio = |gap: f64, total: f64| MotionProfile::rounded(gap / total.max(1e-10), 4);
        let importance = error / (extent * full).max(1e-10).sqrt();
        if !importance.is_finite() || !full.is_finite() {
            return Err("invalid region mass".into());
        }
        Ok(Self {
            bounds_mm: [corners[0], corners[1]],
            discrepancy: ratio(error, full)?,
            importance: (importance * 100_000.).round_ties_even() / 100_000.,
            fractions: [ratio(x, a)?, ratio(y, b)?],
            markers: [left, right],
        })
    }
}

impl WitnessMap {
    /// Match a leaf to reference envelopes already sampled in millimetres.
    /// Keep the editor's Number(toFixed(4)) after computing each target.
    pub fn leaf_alignment(
        leaf: [[f64; 3]; 2],
        reference: [[f64; 3]; 2],
    ) -> Result<[[f64; 3]; 5], String> {
        use crate::packed_decimal::{decimal_value, DecimalTie};
        let mut targets = [[0.; 3]; 5];
        for i in 0..3 {
            let (min, max) = (leaf[0][i], leaf[1][i]);
            let (lo, hi) = (reference[0][i], reference[1][i]);
            if min > max || lo > hi {
                return Err("reversed alignment bounds".into());
            }
            let half = (max - min) / 2.;
            let values = [(lo + hi) / 2., lo + half, hi - half, lo - half, hi + half];
            for (target, value) in targets.iter_mut().zip(values) {
                target[i] = decimal_value(value, 4, DecimalTie::Away)
                    .ok_or("invalid alignment coordinate")?;
            }
        }
        Ok(targets)
    }

    /// Keep a full 70-pixel gap between region labels. Round only the
    /// accepted world sample, which is already in millimetres.
    pub fn region_mark(
        pixel: [i32; 2],
        previous: &[[i32; 2]],
        surface_mm: [f64; 3],
    ) -> Result<Option<[f64; 3]>, String> {
        if previous.len() >= 4 || surface_mm.iter().any(|x| !x.is_finite()) {
            return Err("invalid region mark".into());
        }
        for other in previous {
            let dx = i128::from(pixel[0]) - i128::from(other[0]);
            let dy = i128::from(pixel[1]) - i128::from(other[1]);
            if dx * dx + dy * dy < 70 * 70 {
                return Ok(None);
            }
        }
        Ok(Some(quantized_landmarks(&[surface_mm], 1., 10.)?[0]))
    }

    /// Quantize a copy for a camera receipt. Coordinate grids preserve
    /// signed zero. Scalar lengths and angles round the original value.
    pub fn reported(mut self) -> Result<Self, String> {
        let grid = if self.eye_mm.is_some() { 1e11 } else { 1e8 };
        for x in self.rows.iter_mut().flatten() {
            *x = (*x * grid).round_ties_even() / grid;
            if !x.is_finite() {
                return Err("invalid reported projection".into());
            }
        }
        let point = |p| quantized_landmarks(&[p], 1., 100.).map(|rows| rows[0]);
        self.target_mm = point(self.target_mm)?;
        self.eye_mm = self.eye_mm.map(point).transpose()?;
        self.span_mm = MotionProfile::rounded(self.span_mm, 2)?;
        self.fov_degrees = self.fov_degrees.map(|x| MotionProfile::rounded(x, 2)).transpose()?;
        self.near_mm = self.near_mm.map(|x| MotionProfile::rounded(x, 3)).transpose()?;
        Ok(self)
    }
}

/// Round scores before ordering them. Equal reported values keep their
/// source order, including a tie between negative and positive zero.
pub fn rank_measurements(values: &[f64], places: usize) -> Result<Vec<(usize, f64)>, String> {
    let mut ranked: Vec<_> = decimal_measurements(values, places)?
        .into_iter().enumerate().collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    Ok(ranked)
}

/// Select a peak when each accepted score is stored at report precision.
/// Only a strict improvement replaces the incumbent. Prefix a later batch
/// with the previous reported score to continue the same ordered reduction.
pub fn reported_peak(values: &[f64], places: usize) -> Result<(usize, f64), String> {
    let first = *values.first().ok_or("missing score")?;
    let mut best = (0, MotionProfile::rounded(first, places)?);
    for (i, &value) in values.iter().enumerate().skip(1) {
        if !value.is_finite() {
            return Err("invalid score".into());
        }
        if value > best.1 {
            best = (i, MotionProfile::rounded(value, places)?);
        }
    }
    Ok(best)
}

/// Inclusive tolerance flags for nonnegative relative measurement errors.
pub fn bounded_errors(errors: &[f64], tolerance: f64) -> Result<Vec<bool>, String> {
    if !tolerance.is_finite() || tolerance < 0.
        || errors.iter().any(|e| !e.is_finite() || *e < 0.)
    {
        return Err("invalid relative error or tolerance".into());
    }
    Ok(errors.iter().map(|&error| error <= tolerance).collect())
}

/// Express ordered samples on a fixed grid in the requested output units.
/// Keep conversion and grid scaling separate to preserve half-step ties.
pub fn quantized_landmarks(
    points: &[[f64; 3]],
    units: f64,
    ticks: f64,
) -> Result<Vec<[f64; 3]>, String> {
    if !units.is_finite() || units <= 0. || !ticks.is_finite() || ticks <= 0. {
        return Err("invalid landmark scale".into());
    }
    points
        .iter()
        .map(|p| {
            let row = p.map(|x| (x * units * ticks).round_ties_even() / ticks);
            if row.iter().all(|v| v.is_finite()) {
                Ok(row)
            } else {
                Err("invalid landmark sample".into())
            }
        })
        .collect()
}

/// Centroid of an ordered set of landmark samples, in input units.
/// The coordinate mean deliberately gives each sample the same weight.
pub fn landmark_center(points: &[[f64; 3]]) -> Result<Vec3, String> {
    if points.is_empty() {
        return Err("Missing landmark samples".into());
    }
    let center = centroid(points);
    if !center.is_finite() {
        return Err("Invalid landmark samples".into());
    }
    Ok(center)
}

/// Geometry of a candidate crease on one mesh and a corresponding
/// segment or polygon on another. Does not grant correspondence.
pub struct CreaseEvidence {
    pub projected_area: f64,
    pub location: Vec3,
    pub first: Option<usize>,
    pub weight: f64,
}

impl CreaseEvidence {
    /// Compare a bend (degrees) with its reciprocal peer. Landmark order
    /// matters: the first compatible sample inside the open radius wins.
    pub fn compare(
        face: &[[f64; 3]], peer: &[[f64; 3]], samples: &[([f64; 3], f64)],
        [angle, other]: [f64; 2], [source_span, peer_span]: [f64; 2],
    ) -> Result<Option<(Option<usize>, f64)>, String> {
        if [angle, other, source_span, peer_span].iter().any(|&v| !v.is_finite() || v < 0.)
            || samples.iter().any(|(_, deg)| !deg.is_finite())
        {
            return Err("Invalid crease comparison".into());
        }
        let distinct = other <= 4. && angle - other >= 8.;
        let mut positions = Vec::new();
        let mut indices = Vec::new();
        for (i, &(p, deg)) in samples.iter().enumerate() {
            if (angle - deg).abs() <= 4_f64.max(angle * 0.25) {
                positions.push(Vec3::from_array(p));
                indices.push(i);
            }
        }
        if !distinct && positions.is_empty() {
            return Ok(None);
        }
        let evidence = Self::read(face, peer, &positions, peer_span * 0.025, angle.min(30.))?;
        let first = evidence.first.map(|i| indices[i]);
        if !(distinct || (first.is_some() && (angle - other).abs() < 4.))
            || evidence.projected_area < 0.00015 * (source_span * source_span)
        {
            return Ok(None);
        }
        let weight = if first.is_some() { evidence.weight * 4. } else { evidence.weight };
        Ok(Some((first, weight)))
    }
}

impl CreaseEvidence {
    /// Compare against an ordered list of previous samples. The first
    /// point within the open radius wins, even if a later one is closer.
    /// Weight is the square root of projected area times angular weight.
    ///
    /// ```
    /// use sculta_core::{spatial::CreaseEvidence,math::Vec3};
    /// let face=[[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]];
    /// let old=[Vec3::new(0.51,0.,0.),Vec3::new(0.5,0.,0.)];
    /// let r=CreaseEvidence::read(&face,&face[..2],&old,0.02,2.).unwrap();
    /// assert_eq!((r.first,r.weight),(Some(0),2.));
    /// ```
    pub fn read(
        face: &[[f64; 3]],
        peer: &[[f64; 3]],
        samples: &[Vec3],
        radius: f64,
        angular_weight: f64,
    ) -> Result<Self, String> {
        if !radius.is_finite()
            || radius < 0.
            || !angular_weight.is_finite()
            || angular_weight < 0.
            || peer.len() < 2
            || samples.iter().any(|p| !p.is_finite())
        {
            return Err("Invalid crease evidence".into());
        }
        let projected_area =
            crate::boundary::PolygonFrame::measure(face, true, 1e-14)?.magnitude * 0.5;
        let location = landmark_center(peer)?;
        let first = samples.iter().position(|&p| (p - location).len() < radius);
        let weight = projected_area.sqrt() * angular_weight;
        if !weight.is_finite() {
            return Err("Invalid crease weight".into());
        }
        Ok(Self {
            projected_area,
            location,
            first,
            weight,
        })
    }
}

impl Envelope {
    /// Scale of a box for relative comparisons, in the same units as its extents.
    /// A positive floor keeps flat and coincident samples comparable.
    pub fn span_scale(size: Vec3, floor: f64) -> Result<f64, String> {
        let length = size.len();
        if !length.is_finite() || size.to_array().iter().any(|&v| v < 0.)
            || !floor.is_finite() || floor <= 0.
        {
            return Err("invalid box scale".into());
        }
        Ok(length.max(floor))
    }

    /// Largest absolute component discrepancy from a reference size,
    /// expressed as a fraction of that size's diagonal.
    pub fn relative_span_error(reference: Vec3, other: Vec3, floor: f64) -> Result<f64, String> {
        if !reference.is_finite()
            || !other.is_finite()
            || !floor.is_finite()
            || floor <= 0.
            || reference
                .to_array()
                .into_iter()
                .chain(other.to_array())
                .any(|x| x < 0.)
        {
            return Err("Invalid reference extent".into());
        }
        let delta = (reference - other).to_array().map(f64::abs);
        Ok(delta.into_iter().fold(0., f64::max) / reference.len().max(floor))
    }
}

/// Extend a connected pair by one edge neighbor whose polygon changes
/// in a valid disk layout. Prefer fewer triangles, then less visible
/// bending, then better minimum corner sine. Preserve source order on ties.
///
/// ```
/// use sculta_core::{spatial::wider_patch,math::Vec3};
/// let points=(0..8).map(|i|{let a=i as f64*std::f64::consts::FRAC_PI_4;
///     Vec3::new(a.cos(),a.sin(),0.)}).collect::<Vec<_>>();
/// let rows:&[&[usize]]=&[&[0,5,6,7],&[0,1,2,3],&[0,3,4,5]];
/// assert_eq!(wider_patch(&points,rows,[0,2],[1,2,3],0.00025,0.02).unwrap(),Some(1));
/// assert_eq!(wider_patch(&points,rows,[0,1],[1,2,3],0.00025,0.02).unwrap(),None);
/// ```
pub fn wider_patch(
    points: &[Vec3],
    rows: &[&[usize]],
    pair: [usize; 2],
    axes: [i8; 3],
    min_edge: f64,
    min_turn: f64,
) -> Result<Option<usize>, String> {
    use crate::boundary::{PolygonFrame, directed_edges};
    use std::collections::BTreeSet;
    if pair[0] == pair[1]
        || !pair
            .iter()
            .all(|&i| rows.get(i).is_some_and(|q| (3..=4).contains(&q.len())))
    {
        return Err("Expected two distinct triangle or quad rows".into());
    }
    let mut near = BTreeSet::new();
    let mut joined = false;
    for edge in directed_edges(rows)?.0 {
        if let &[(i, a), (j, b)] = edge.uses.as_slice() {
            if i == j || a == b {
                continue;
            }
            match (pair.contains(&i), pair.contains(&j)) {
                (true, true) => joined = true,
                (true, false) => {
                    near.insert(j);
                }
                (false, true) => {
                    near.insert(i);
                }
                _ => {}
            }
        }
    }
    if !joined {
        return Ok(None);
    }
    let normal = |j: usize| -> Result<Vec3, String> {
        let xyz = rows[j]
            .iter()
            .map(|&id| {
                points
                    .get(id)
                    .map(|p| p.to_array())
                    .ok_or("Unknown patch corner")
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(PolygonFrame::measure(&xyz, true, 1e-14)?.normal)
    };
    let n = normal(pair[0])?;
    let mut best = None;
    let mut map = vec![usize::MAX; points.len()];
    let bend = |r: f64| (r.to_degrees() * 100.).round_ties_even() as i64;
    for j in near {
        if !(3..=4).contains(&rows[j].len()) || normal(j)?.dot(n) < 0.9 {
            continue;
        }
        let mut local = Vec::new();
        let mut loops = Vec::new();
        for i in [pair[0], pair[1], j] {
            let mut ids = Vec::new();
            for &id in rows[i] {
                ids.push(crate::quad_ring::first_use(
                    id, points, &mut map, &mut local,
                )?)
            }
            loops.push(ids)
        }
        let region = loops.iter().map(Vec::as_slice).collect::<Vec<_>>();
        for i in [pair[0], pair[1], j] {
            for &id in rows[i] {
                map[id] = usize::MAX
            }
        }
        let choices = match patch_layouts(&local, &region, min_edge, min_turn) {
            Ok(choices) => choices,
            Err(e)
                if e.starts_with("cap loops:")
                    || matches!(
                        e.as_str(),
                        "Expected a small disk without interior vertices"
                            | "Expected one patch rim"
                            | "Invalid patch rim"
                    ) =>
            {
                continue;
            }
            Err(e) => return Err(e),
        };
        let before = PatchMeasures::read(&local, &region, axes, min_edge)?;
        for choice in choices {
            if choice
                .iter()
                .any(|q| q.len() == region[2].len() && q.iter().all(|id| region[2].contains(id)))
            {
                continue;
            }
            let layout = choice.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let after = PatchMeasures::read(&local, &layout, axes, min_edge)?;
            let rank = (
                after.triangles as i64 - before.triangles as i64,
                bend(after.draw) - bend(before.draw),
                -(after.turn * 10000.).round_ties_even() as i64,
                j,
            );
            if best.is_none_or(|score| rank < score) {
                best = Some(rank)
            }
        }
    }
    Ok(best.map(|r| r.3))
}

/// Extend a quad strip across opposite edges, visiting the second seed
/// first. Stop at scope boundaries, ambiguous crossings and repeated vertices.
/// This is an open selection, so it never closes a ring.
///
/// ```
/// use sculta_core::spatial::grow_quad_strip;
/// let rows:&[&[usize]]=&[&[0,1,6,5],&[1,2,7,6],&[2,3,8,7],&[3,4,9,8]];
/// let result=grow_quad_strip(rows,&[0,1,2,3],[1,2],[2,7],7).unwrap();
/// assert_eq!(result,[1,2,3,0]);
/// ```
pub fn grow_quad_strip(
    rows: &[&[usize]],
    scope: &[usize],
    pair: [usize; 2],
    edge: [usize; 2],
    limit: usize,
) -> Result<Vec<usize>, String> {
    use crate::mesh::{EdgeAdjacency, edge_key};
    use std::collections::HashSet;
    let allowed = scope.iter().copied().collect::<HashSet<_>>();
    if limit < 2
        || pair[0] == pair[1]
        || !pair.iter().all(|i| allowed.contains(i))
        || scope.iter().any(|&i| {
            !rows.get(i).is_some_and(|q| {
                q.len() == 4 && q.iter().enumerate().all(|(k, v)| !q[..k].contains(v))
            })
        })
    {
        return Err("Expected two selected quads and a valid scope".into());
    }
    let graph = EdgeAdjacency::from_loops(rows.iter().copied());
    let seed = edge_key(edge[0], edge[1]);
    let across = |key: (usize, usize), current: usize| -> Option<usize> {
        let &[a, b] = graph.edge_faces.get(&key)?.as_slice() else {
            return None;
        };
        if graph.directed_counts.get(&key) != Some(&1)
            || graph.directed_counts.get(&(key.1, key.0)) != Some(&1)
        {
            return None;
        }
        if a == current {
            Some(b)
        } else if b == current {
            Some(a)
        } else {
            None
        }
    };
    let mut used = pair
        .iter()
        .flat_map(|&i| rows[i].iter().copied())
        .collect::<HashSet<_>>();
    if across(seed, pair[0]) != Some(pair[1]) || used.len() != 6 {
        return Err("Expected a shared seed edge".into());
    }
    let mut region = pair.to_vec();
    for mut current in pair.into_iter().rev() {
        let mut shared = seed;
        while region.len() < limit {
            let q = rows[current];
            let j = (0..4)
                .find(|&j| edge_key(q[j], q[(j + 1) % 4]) == shared)
                .ok_or("Missing strip edge")?;
            shared = edge_key(q[(j + 2) % 4], q[(j + 3) % 4]);
            let Some(next) = across(shared, current) else {
                break;
            };
            if !allowed.contains(&next)
                || rows[next].iter().filter(|v| used.contains(*v)).count() != 2
            {
                break;
            }
            region.push(next);
            used.extend(rows[next].iter().copied());
            current = next;
        }
    }
    Ok(region)
}

/// A raised or recessed candidate on a strip without interior vertices.
/// The new points follow rim order. New polygon labels follow the existing
/// vertex buffer. This is a replacement patch, not a closed solid.
pub struct StripCollar {
    pub added: Vec<Vec3>,
    pub rows: Vec<Vec<usize>>,
    pub width: f64,
    pub height: f64,
}

impl StripCollar {
    /// Retain the supplied internal seams and offset the entire perimeter
    /// in a common direction. Bound the miter near folds and reject poor turns.
    /// Distances in metres. Callers still need a full intersection check.
    ///
    /// ```
    /// use sculta_core::{spatial::StripCollar,math::Vec3};
    /// let p=[Vec3::ZERO,Vec3::X,Vec3::X+Vec3::Y,Vec3::Y,Vec3::X*2.,Vec3::X*2.+Vec3::Y];
    /// let r=StripCollar::build(&p,&[&[0,1,2,3],&[1,4,5,2]],Vec3::Z,0.003).unwrap().unwrap();
    /// assert_eq!((r.added.len(),r.rows.len()),(6,8));
    /// ```
    pub fn build(
        points: &[Vec3],
        region: &[&[usize]],
        normal: Vec3,
        depth: f64,
    ) -> Result<Option<Self>, String> {
        use crate::boundary::PolygonFrame;
        if !normal.is_finite() || (normal.len() - 1.).abs() > 1e-6 || !depth.is_finite() {
            return Err("Expected unit direction and finite depth".into());
        }
        let Ok(rim) = patch_rim(region, true) else {
            return Ok(None);
        };
        let n = rim.len();
        let mut inward = Vec::with_capacity(n);
        let mut width = 0.025f64;
        for i in 0..n {
            let a = points.get(rim[i]).ok_or("Missing strip point")?;
            let b = points.get(rim[(i + 1) % n]).ok_or("Missing strip point")?;
            let edge = *b - *a;
            let len = edge.len();
            if !len.is_finite() {
                return Err("Invalid strip edge".into());
            }
            width = width.min(0.19 * len);
            inward.push(normal.cross(edge / len.max(1e-10)));
        }
        if width <= 0.0005 {
            return Ok(None);
        }
        let height = depth.clamp(-width * 1.6, width * 1.6);
        let mut added = Vec::with_capacity(n);
        let mut lookup = std::collections::BTreeMap::new();
        for (i, &id) in rim.iter().enumerate() {
            let (a, b) = (inward[(i + n - 1) % n], inward[i]);
            let step = (a + b) / (1. + a.dot(b)).max(0.3);
            added.push(points[id] + step * width + normal * height);
            lookup.insert(id, points.len() + i);
        }
        let mut rows = Vec::with_capacity(region.len() + n);
        for row in region {
            rows.push(
                row.iter()
                    .map(|id| lookup.get(id).copied().ok_or("Interior strip vertex"))
                    .collect::<Result<Vec<_>, _>>()?,
            )
        }
        for i in 0..n {
            let (a, b) = (rim[i], rim[(i + 1) % n]);
            rows.push(vec![a, b, lookup[&b], lookup[&a]]);
        }
        for row in &rows {
            let xyz = row
                .iter()
                .map(|&i| {
                    if i < points.len() {
                        points[i]
                    } else {
                        added[i - points.len()]
                    }
                })
                .map(Vec3::to_array)
                .collect::<Vec<_>>();
            let mut frame = PolygonFrame::measure(&xyz, true, 1e-14)?;
            frame.normal = normal;
            if frame.minimum_turn(&xyz, 0.00025) <= 0.17 {
                return Ok(None);
            }
        }
        Ok(Some(Self {
            added,
            rows,
            width,
            height,
        }))
    }
}

/// Unit direction from quad diagonals, retaining the supplied lower
/// bound for near-zero areas instead of amplifying numerical noise.
pub fn quad_direction(points: [[f64; 3]; 4], floor: f64) -> Result<Vec3, String> {
    let n = Vec3::from_array(crate::boundary::quad_vector(points));
    if !(floor.is_finite() && floor > 0. && n.is_finite() && n.len().is_finite()) {
        return Err("Invalid quadrilateral direction".into());
    }
    Ok(n / n.len().max(floor))
}

/// A shared edge with supporting displacements from each alternative.
/// Depth uses metres and is zero for conflicting signed suggestions.
pub struct SupportedPair {
    pub pair: [usize; 2],
    pub edge: [usize; 2],
    pub direction: Vec3,
    pub depth: f64,
    pub allowed: Vec<usize>,
    pub turns: Vec<[[usize; 4]; 2]>,
}

impl SupportedPair {
    /// Rank in first-edge order on equal support, and offer alternate
    /// diagonals only for nearly flat patches with improved corner angles.
    ///
    /// ```
    /// use sculta_core::{spatial::SupportedPair,math::Vec3};
    /// let p=[Vec3::ZERO,Vec3::X,Vec3::X+Vec3::Y,Vec3::Y,Vec3::X*2.,Vec3::X*2.+Vec3::Y];
    /// let m=vec![(0,Vec3::Z*0.002)];
    /// let r=SupportedPair::rank(&p,&[&[0,1,2,3],&[1,4,5,2]],&[0,1],&[m.clone(),m],1,true).unwrap();
    /// assert_eq!((r[0].edge,r[0].depth),([1,2],0.002));
    /// ```
    pub fn rank(
        points: &[Vec3],
        rows: &[&[usize]],
        scope: &[usize],
        motions: &[Vec<(usize, Vec3)>],
        limit: usize,
        turns: bool,
    ) -> Result<Vec<Self>, String> {
        use crate::boundary::{PolygonFrame, polygon_edges};
        use std::collections::{BTreeMap, BTreeSet};
        let graph = polygon_edges(rows.iter().copied())?;
        let edges = graph.edges.iter().copied().collect::<BTreeSet<_>>();
        let mut normals = BTreeMap::new();
        let coords = |q: [usize; 4]| q.map(|j| points[j].to_array());
        for &i in scope {
            let row = *rows.get(i).ok_or("Unknown scope polygon")?;
            if row.len() != 4 {
                continue;
            }
            if row.iter().any(|&v| v >= points.len()) {
                return Err("Unknown quad vertex".into());
            }
            normals.insert(i, quad_direction(coords(row.try_into().unwrap()), 1e-12)?);
        }
        let mut inputs = Vec::new();
        if motions.is_empty() {
            return Ok(vec![]);
        }
        for moves in motions {
            let mut field = BTreeMap::new();
            for &(id, d) in moves {
                if id >= points.len() || !d.is_finite() || field.insert(id, d).is_some() {
                    return Err("Invalid displacement sample".into());
                }
            }
            inputs.push(field);
        }
        let mut ranked = Vec::new();
        for (&edge, owners) in graph.edges.iter().zip(graph.owners) {
            let &[a, b] = owners.as_slice() else { continue };
            let (Some(&na), Some(&nb)) = (normals.get(&a), normals.get(&b)) else {
                continue;
            };
            if na.dot(nb) < 0.965 {
                continue;
            }
            let direction = (na + nb).normalized();
            let ids = rows[a]
                .iter()
                .chain(rows[b])
                .copied()
                .collect::<BTreeSet<_>>();
            if ids.len() != 6 {
                continue;
            }
            let mut depth = 0f64;
            let mut support = 0;
            let mut pos = false;
            let mut neg = false;
            for field in &inputs {
                let mut d = ids
                    .iter()
                    .filter_map(|id| field.get(id).map(|p| p.dot(direction)))
                    .collect::<Vec<_>>();
                if d.is_empty() {
                    support = 0;
                    break;
                }
                support += d.len();
                d.sort_by(f64::total_cmp);
                let m = (d[d.len() / 2] + d[(d.len() - 1) / 2]) * 0.5;
                if !m.is_finite() {
                    return Err("Unrepresentable displacement".into());
                }
                pos |= m > 0.0001;
                neg |= m < -0.0001;
                if m.abs() > depth.abs() {
                    depth = m
                }
            }
            if support == 0 {
                continue;
            }
            if pos && neg {
                depth = 0.
            }
            let count = support as f64;
            let score = count * depth.abs().min(0.025) + 0.0001 * count;
            ranked.push((score, [a, b], edge, direction, depth));
        }
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut results = Vec::new();
        for (_, pair, edge, direction, depth) in ranked.into_iter().take(limit) {
            let allowed = normals
                .iter()
                .filter_map(|(&i, &n)| (n.dot(direction) > 0.96).then_some(i))
                .collect();
            let mut result = Self {
                pair,
                edge,
                direction,
                depth,
                allowed,
                turns: Vec::new(),
            };
            if turns {
                let picked = pair.map(|i| rows[i]);
                if let Ok(rim) = patch_rim(&picked, true) {
                    let quality = |q: [usize; 4]| -> Result<f64, String> {
                        let xyz = coords(q);
                        let mut frame = PolygonFrame::measure(&xyz, true, 1e-14)?;
                        frame.normal = direction;
                        Ok(frame.minimum_turn(&xyz, 0.00025))
                    };
                    let prior = quality(picked[0].try_into().unwrap())?
                        .min(quality(picked[1].try_into().unwrap())?);
                    let mut lo = f64::INFINITY;
                    let mut hi = f64::NEG_INFINITY;
                    for &id in &rim {
                        let h = points[id].dot(direction);
                        lo = lo.min(h);
                        hi = hi.max(h);
                    }
                    for shift in 0..3 {
                        let [a, b, c, d, e, f]: [usize; 6] =
                            std::array::from_fn(|k| rim[(k + shift) % 6]);
                        if edges.contains(&[a.min(d), a.max(d)])
                            || hi - lo > (points[d] - points[a]).len() * 0.035
                        {
                            continue;
                        }
                        let next = [[a, b, c, d], [d, e, f, a]];
                        if quality(next[0])?.min(quality(next[1])?) >= (prior + 0.04).max(0.25) {
                            result.turns.push(next)
                        }
                    }
                }
            }
            results.push(result)
        }
        Ok(results)
    }
}
/// Validate outward corner samples on two regions before marking the
/// directed interface. Require close agreement on marked flat caps and
/// a common hemisphere on the remaining faces. Order follows face corners.
///
/// ```
/// use sculta_core::{spatial::checked_interface,math::Vec3};
/// let n=[Vec3::Z;6];
/// let rows:&[&[usize]]=&[&[0,1,2],&[0,2,1]];
/// assert_eq!(checked_interface(rows,&[true,false],&n,&n).unwrap().len(),6);
/// let mut other=n;
/// other[0]=Vec3::X;
/// assert!(checked_interface(rows,&[true,false],&other,&n).is_err());
/// ```
pub fn checked_interface(
    rows: &[&[usize]],
    marked: &[bool],
    samples: &[Vec3],
    reference: &[Vec3],
) -> Result<Vec<usize>, String> {
    if rows.len() != marked.len()
        || samples.len() != reference.len()
        || rows.iter().map(|q| q.len()).sum::<usize>() != samples.len()
    {
        return Err("Incomplete interface samples".into());
    }
    let marks = rows
        .iter()
        .zip(marked)
        .flat_map(|(q, &cap)| std::iter::repeat_n(cap, q.len()));
    for ((&value, &placed), cap) in samples.iter().zip(reference).zip(marks) {
        let agreement = value.dot(placed);
        if !value.is_finite()
            || !placed.is_finite()
            || !agreement.is_finite()
            || (value.len() - 1.).abs() > 1e-6
            || agreement <= 0.
            || (cap && agreement < 1. - 1e-5)
        {
            return Err("Invalid interface normal".into());
        }
    }
    crate::boundary::interface_corners(rows, marked)
}

/// Return exact source corner offsets for a replacement disk, without
/// inventing a polygon parent. All vertices must remain on one directed
/// rim with the same positions. Samples may include several joined channels.
/// A discontinuity at a vertex of a matched disk is an error, not a reason
/// to project a different chart.
///
/// ```
/// use sculta_core::{spatial::retiled_corners,math::Vec3};
/// let p=[Vec3::ZERO,Vec3::X,Vec3::X*2.,Vec3::X*2.+Vec3::Y,Vec3::X+Vec3::Y,Vec3::Y];
/// let labels=(0..6).map(|i|(i,i)).collect::<Vec<_>>();
/// let old:&[&[usize]]=&[&[0,1,2,3],&[3,4,5,0]];
/// let new:&[&[usize]]=&[&[1,2,3,4],&[4,5,0,1]];
/// let mut samples=[[0.;2];8];
/// assert_eq!(retiled_corners(&p,&p,old,new,&labels,&samples).unwrap().unwrap(),[1,2,3,5,5,6,0,1]);
/// samples[7][0]=f32::EPSILON;
/// assert!(retiled_corners(&p,&p,old,new,&labels,&samples).is_err());
/// ```
pub fn retiled_corners<const N: usize>(
    source: &[Vec3],
    target: &[Vec3],
    before: &[&[usize]],
    after: &[&[usize]],
    labels: &[(usize, usize)],
    samples: &[[f32; N]],
) -> Result<Option<Vec<usize>>, String> {
    use std::collections::{BTreeMap, BTreeSet};
    fn disk(rows: &[&[usize]]) -> Option<Vec<usize>> {
        if rows.is_empty()
            || rows.iter().any(|q| {
                !(3..=4).contains(&q.len())
                    || q.iter().enumerate().any(|(i, id)| q[..i].contains(id))
            })
        {
            return None;
        }
        let rim = patch_rim(rows, false).ok()?;
        let ids = rim.iter().copied().collect::<BTreeSet<_>>();
        let count = rows.iter().map(|q| q.len()).sum::<usize>();
        if ids.len() != rim.len()
            || count != rim.len() + 2 * (rows.len() - 1)
            || rows.iter().any(|q| q.iter().any(|id| !ids.contains(id)))
        {
            return None;
        }
        Some(rim)
    }
    let Some(rim) = disk(before) else {
        return Ok(None);
    };
    let Some(target_rim) = disk(after) else {
        return Ok(None);
    };
    let used = target_rim.into_iter().collect::<BTreeSet<_>>();
    let mut map = BTreeMap::new();
    let mut claimed = BTreeSet::new();
    for &(to, from) in labels {
        if used.contains(&to) && (map.insert(to, from).is_some() || !claimed.insert(from)) {
            return Ok(None);
        }
    }
    let mut mapped = Vec::new();
    for row in after {
        let mut ids = Vec::new();
        for v in *row {
            let Some(&id) = map.get(v) else {
                return Ok(None);
            };
            let point = source.get(id).ok_or("Unknown source corner")?;
            if !point.is_finite() || target.get(*v) != Some(point) {
                return Ok(None);
            }
            ids.push(id)
        }
        mapped.push(ids)
    }
    let rows = mapped.iter().map(Vec::as_slice).collect::<Vec<_>>();
    if disk(&rows).as_ref() != Some(&rim) {
        return Ok(None);
    }
    if samples.len() != before.iter().map(|q| q.len()).sum::<usize>()
        || samples.iter().flatten().any(|v| !v.is_finite())
    {
        return Err("Invalid disk samples".into());
    }
    let mut donors = BTreeMap::new();
    for (i, &v) in before.iter().flat_map(|q| q.iter()).enumerate() {
        let old = *donors.entry(v).or_insert(i);
        if samples[old] != samples[i] {
            return Err("Replacement crosses a corner seam".into());
        }
    }
    Ok(Some(mapped.iter().flatten().map(|v| donors[v]).collect()))
}

/// Keep component order and local face numbers when a sequence of
/// contiguous face groups is resized. Refuse selection loss or accidental
/// reassignment to a neighboring group. Prefix faces are unchanged.
///
/// ```
/// use sculta_core::spatial::resized_face_selection;
/// assert_eq!(resized_face_selection(4,[8,9],&[2,2],&[3,2],&[2,4,5]).unwrap(),[2,4,5]);
/// assert_eq!(resized_face_selection(4,[8,9],&[2,2],&[3,2],&[7,6]).unwrap(),[8,7]);
/// assert!(resized_face_selection(4,[9,8],&[3,2],&[2,2],&[6]).is_err());
/// ```
pub fn resized_face_selection(
    prefix: usize,
    totals: [usize; 2],
    old: &[usize],
    new: &[usize],
    selected: &[usize],
) -> Result<Vec<usize>, String> {
    let mut groups = Vec::new();
    let mut a = prefix;
    let mut b = prefix;
    for (&n, &m) in old.iter().zip(new) {
        groups.push((a, b, m));
        a = a.checked_add(n).ok_or("Face count overflow")?;
        b = b.checked_add(m).ok_or("Face count overflow")?;
    }
    if old.len() != new.len() || totals != [a, b] {
        return Err("Unexpected face group layout".into());
    }
    remap_selection(prefix, a, selected, |i| {
        groups[groups.partition_point(|g| g.0 <= i) - 1]
    })
}

fn remap_selection(
    prefix: usize,
    total: usize,
    selected: &[usize],
    group: impl Fn(usize) -> (usize, usize, usize),
) -> Result<Vec<usize>, String> {
    let mut seen = std::collections::BTreeSet::new();
    selected
        .iter()
        .map(|&i| {
            if i >= total || !seen.insert(i) {
                return Err("Invalid face selection".into());
            }
            if i < prefix {
                return Ok(i);
            }
            let (start, out, count) = group(i);
            if i - start >= count {
                return Err("Resizing would remove a selected face".into());
            }
            Ok(out + (i - start))
        })
        .collect()
}

/// Selection on an ordered set of equal-width strips.
pub fn resized_strip_selection(
    prefix: usize,
    totals: [usize; 2],
    runs: usize,
    selected: &[usize],
) -> Result<Vec<usize>, String> {
    if runs == 0
        || runs > 1_000_000
        || totals
            .iter()
            .any(|&n| n <= prefix || (n - prefix) % runs != 0)
    {
        return Err("Invalid strip dimensions".into());
    }
    // The validated totals bound both products, even for sparse selections.
    let [old, new] = totals.map(|n| (n - prefix) / runs);
    remap_selection(prefix, totals[0], selected, |i| {
        let run = (i - prefix) / old;
        (prefix + run * old, prefix + run * new, new)
    })
}

pub(crate) fn follows_strip(a: &[usize], b: &[usize]) -> bool {
    a.len() == 4 && b.len() == 4 && [a[1], a[2]] == [b[0], b[3]]
}

struct ProfileRails {
    interior: std::collections::HashSet<usize>,
    spans: Vec<([usize; 2], [[f32; 3]; 4])>,
    segments: usize,
}

impl ProfileRails {
    fn trace(mesh: &PolyMesh, prefix: usize, maximum: usize) -> Option<Self> {
        let mut rim = std::collections::HashMap::new();
        for (face, polygon) in mesh.faces.get(..prefix)?.iter().enumerate() {
            for (a, b) in crate::boundary::sides(&polygon.verts) {
                if rim.insert((b, a), face).is_some() {
                    return None;
                }
            }
        }
        let mut interior = std::collections::HashSet::new();
        let mut spans = Vec::new();
        let mut segments = None;
        let mut current = None;
        for (index, polygon) in mesh.faces.iter().enumerate().skip(prefix) {
            let &[a, b, c, d] = polygon.verts.as_slice() else {
                return None;
            };
            let pair = [*rim.get(&(a, b))?, *rim.get(&(c, d))?];
            let (start, owners) = *current.get_or_insert((index, pair));
            if owners != pair || pair[0] == pair[1] {
                return None;
            }
            if !rim.contains_key(&(b, c)) {
                let next = &mesh.faces.get(index + 1)?.verts;
                if !follows_strip(&polygon.verts, next)
                    || !interior.insert(b)
                    || !interior.insert(c)
                {
                    return None;
                }
                continue;
            }
            let size = index + 1 - start;
            if !(2..=maximum).contains(&size) || *segments.get_or_insert(size) != size {
                return None;
            }
            let first = &mesh.faces[start].verts;
            let ids = [first[0], first[3], b, c];
            if ids.iter().any(|&v| v >= mesh.verts.len()) {
                return None;
            }
            spans.push((pair, ids.map(|id| mesh.verts[id].to_f32_array())));
            current = None;
        }
        Some(Self {
            interior,
            spans,
            segments: segments?,
        })
    }
}

/// Match independently indexed strip profiles by their ordered terminal
/// faces and packed endpoints. Return the number of runs on each base face.
pub fn revised_strip_rails(
    source: &PolyMesh,
    target: &PolyMesh,
    prefix: usize,
    maximum: usize,
    tolerance: f64,
) -> Option<Vec<usize>> {
    let old = ProfileRails::trace(source, prefix, maximum)?;
    let new = ProfileRails::trace(target, prefix, maximum)?;
    if old.spans != new.spans || !tolerance.is_finite() || tolerance < 0. {
        return None;
    }
    let mut usage = vec![0; prefix];
    for (ends, _) in old.spans {
        for id in ends {
            usage[id] += 1;
        }
    }
    for (i, &runs) in usage.iter().enumerate() {
        let a = &source.faces[i];
        let b = &target.faces[i];
        if a.verts.iter().any(|&v| v >= source.verts.len())
            || b.verts.iter().any(|&v| v >= target.verts.len())
            || a.verts.len() + runs * new.segments != b.verts.len() + runs * old.segments
        {
            return None;
        }
        let before = a.verts.iter().filter(|v| !old.interior.contains(v));
        let after = b.verts.iter().filter(|v| !new.interior.contains(v));
        if !before
            .map(|&v| source.verts[v].to_f32_array())
            .eq(after.map(|&v| target.verts[v].to_f32_array()))
        {
            return None;
        }
        if runs > 0 {
            let plane = source.surfaces.get(a.surface?.id as usize)?;
            if !matches!(plane, crate::AnalyticSurface::Plane { .. })
                || !b
                    .verts
                    .iter()
                    .all(|&v| plane.signed_distance(target.verts[v]).abs() <= tolerance)
            {
                return None;
            }
        }
    }
    Some(usage)
}

/// Validate ordered quad runs appended after the retained faces. Both
/// rails must remain attached to the same terminal faces, in order.
pub fn revised_strip_caps(
    source: &[Vec3],
    target: &[Vec3],
    before: &[&[usize]],
    after: &[&[usize]],
    points: &[(usize, usize)],
    faces: &[(usize, usize)],
    totals: [usize; 2],
    runs: usize,
) -> Result<Vec<usize>, String> {
    use std::collections::{BTreeMap, BTreeSet};
    let prefix = before
        .len()
        .checked_sub(totals[0])
        .ok_or("Missing strip faces")?;
    if after.len().checked_sub(totals[1]) != Some(prefix)
        || prefix < 4
        || runs == 0
        || [before, after].iter().any(|rows| {
            rows.len() <= prefix
                || (rows.len() - prefix) % runs != 0
                || rows.iter().any(|q| q.len() < 3)
        })
    {
        return Err("Invalid strip dimensions".into());
    }
    if source.len() as i128 - target.len() as i128
        != 2 * (before.len() as i128 - after.len() as i128)
        || before.iter().any(|q| q.iter().any(|&v| v >= source.len()))
        || after.iter().any(|q| q.iter().any(|&v| v >= target.len()))
    {
        return Err("Invalid strip positions".into());
    }
    let caps = (0..prefix)
        .filter(|&j| before[j].len() != after[j].len())
        .collect::<BTreeSet<_>>();
    let point_map = points.iter().copied().collect::<BTreeMap<_, _>>();
    let face_map = faces.iter().copied().collect::<BTreeMap<_, _>>();
    if caps.is_empty()
        || face_map.len() != faces.len()
        || faces.len() != prefix - caps.len()
        || points.len() != point_map.len()
    {
        return Err("Invalid retained strip labels".into());
    }
    for j in (0..prefix).filter(|j| !caps.contains(j)) {
        if face_map.get(&j) != Some(&j)
            || after[j].iter().any(|v| {
                !target[*v].is_finite()
                    || point_map.get(v).and_then(|&id| source.get(id)) != Some(&target[*v])
            })
        {
            return Err("Strip revision changed unrelated faces or points".into());
        }
    }
    let supports = |rows: &[&[usize]]| -> Result<Vec<usize>, String> {
        let count = (rows.len() - prefix) / runs;
        let mut ends = Vec::new();
        for chain in rows[prefix..].chunks_exact(count) {
            if chain.iter().any(|q| q.len() != 4)
                || chain
                    .windows(2)
                    .any(|p| !follows_strip(p[0], p[1]))
            {
                return Err("Unexpected bevel strip order".into());
            }
            for (a, b) in [(0, 1), (3, 2)] {
                let rail = std::iter::once(chain[0][a])
                    .chain(chain.iter().map(|q| q[b]))
                    .collect::<BTreeSet<_>>();
                let mut donors = caps
                    .iter()
                    .copied()
                    .filter(|&j| rail.iter().all(|v| rows[j].contains(v)));
                let id = donors.next().ok_or("Missing strip support")?;
                if rail.len() != count + 1 || donors.next().is_some() {
                    return Err("Ambiguous strip support".into());
                }
                ends.push(id);
            }
        }
        Ok(ends)
    };
    let ends = supports(before)?;
    let delta = (after.len() as i128 - before.len() as i128) / runs as i128;
    if ends != supports(after)?
        || caps.iter().any(|&j| {
            after[j].len() as i128 - before[j].len() as i128
                != delta * ends.iter().filter(|&&id| id == j).count() as i128
        })
    {
        return Err("Bevel revision changed terminal supports".into());
    }
    Ok(caps.into_iter().collect())
}

/// Incidence and appended face counts for an explicit bevel selection.
/// Strips follow edge order, then junctions are emitted in point order.
/// Point-only fans follow the caller's order. Does not test geometric fit.
///
/// ```
/// use sculta_core::spatial::BevelRuns;
/// let b=BevelRuns::inspect(&[[0,1],[0,2],[0,3]],&[],&[],false,false).unwrap();
/// assert_eq!(b.widths(2,false).unwrap(),[2,2,2,3]);
/// assert_eq!(b.widths(3,false).unwrap(),[3,3,3,7]);
/// assert_eq!(b.widths(3,true).unwrap(),[3,3,3,1]);
/// ```
pub struct BevelRuns {
    degrees: std::collections::BTreeMap<usize, usize>,
    terminals: std::collections::BTreeMap<usize, usize>,
    fans: Vec<usize>,
    edges: usize,
}
impl BevelRuns {
    pub(crate) fn selected_degrees(edges: &[[usize; 2]]) -> Result<std::collections::BTreeMap<usize, usize>, String> {
        use std::collections::{BTreeMap, BTreeSet};
        let mut degree = BTreeMap::new();
        let mut unique = BTreeSet::new();
        for &[a, b] in edges {
            if a == b || !unique.insert((a.min(b), a.max(b))) {
                return Err("Invalid or repeated bevel edge".into());
            }
            for p in [a, b] {
                *degree.entry(p).or_insert(0usize) += 1;
            }
        }
        Ok(degree)
    }

    pub fn inspect(
        edges: &[[usize; 2]],
        points: &[usize],
        corners: &[usize],
        terminal_fans: bool,
        terminal_polygons: bool,
    ) -> Result<Self, String> {
        use std::collections::{BTreeMap, BTreeSet};
        if edges.is_empty() == points.is_empty() {
            return Err("Expected either edges or points".into());
        }
        let degree = Self::selected_degrees(edges)?;
        let valence = Self::visits(corners.iter().copied());
        if points.iter().collect::<BTreeSet<_>>().len() != points.len()
            || points
                .iter()
                .any(|v| valence.get(v).map_or(0, |row| row.0) < 3)
        {
            return Err("Invalid vertex grid fan".into());
        }
        let mut terminals = BTreeMap::new();
        if terminal_fans {
            for (&v, &d) in &degree {
                let n = valence.get(&v).map_or(0, |row| row.0);
                if Self::terminal(d, n, terminal_polygons) {
                    terminals.insert(v, n);
                }
            }
        }
        Ok(Self {
            degrees: degree,
            terminals,
            fans: points.iter().map(|v| valence[v].0).collect(),
            edges: edges.len(),
        })
    }
    fn terminal(degree: usize, valence: usize, polygons: bool) -> bool {
        degree == 1 && (valence == 4 || polygons && valence > 4)
    }

    fn visits(corners: impl Iterator<Item = usize>) -> std::collections::BTreeMap<usize, (usize, usize)> {
        let mut visits = std::collections::BTreeMap::new();
        for (index, v) in corners.enumerate() {
            visits.entry(v).or_insert((0, index)).0 += 1;
        }
        visits
    }

    /// Return full source valences and first-use order for multi-step patches.
    /// The order is independent of both vertex IDs and edge selection order.
    pub fn profile_order(
        edges: &[[usize; 2]],
        rows: &[&[usize]],
    ) -> Result<Vec<(usize, usize, bool)>, String> {
        let degree = Self::selected_degrees(edges)?;
        let visits = Self::visits(rows.iter().flat_map(|row| row.iter().copied()).filter(|v| degree.contains_key(v)));
        let mut order = Vec::new();
        for (v, d) in degree {
            let &(n, first) = visits.get(&v).ok_or("Unknown profile vertex")?;
            order.push((first, (v, n, Self::terminal(d, n, true))));
        }
        order.sort_unstable_by_key(|e| e.0);
        Ok(order.into_iter().map(|e| e.1).collect())
    }

    pub fn maximum(&self) -> usize {
        self.degrees.values().copied().max().unwrap_or(0)
    }
    pub fn has_degree(&self, d: usize) -> bool {
        self.degrees.values().any(|&v| v == d)
    }
    pub fn has_terminals(&self) -> bool {
        !self.terminals.is_empty()
    }
    pub fn widths(&self, n: usize, inward: bool) -> Result<Vec<usize>, String> {
        if !(1..=1000).contains(&n) || (self.has_terminals() && n < 2) {
            return Err("Invalid terminal or profile resolution".into());
        }
        let grid = ProfileGrid::new(n, inward && self.edges > 0)?;
        let size = |d| grid.faces(d);
        if self.edges == 0 {
            return self.fans.iter().copied().map(size).collect();
        }
        let mut widths = vec![n; self.edges];
        for (&v, &d) in &self.degrees {
            if let Some(&terminal) = self.terminals.get(&v) {
                widths.push(terminal_face_count(terminal, n))
            } else if d >= 3 {
                widths.push(size(d)?)
            }
        }
        Ok(widths)
    }
}

/// Layout of the corner patches following a sequence of bevel strips.
pub struct ProfileGrid {
    segments: usize,
    inward: bool,
}

impl ProfileGrid {
    pub fn new(segments: usize, inward: bool) -> Result<Self, String> {
        if !(1..=1000).contains(&segments) {
            return Err("Invalid profile resolution".into());
        }
        Ok(Self { segments, inward })
    }

    pub fn midpoint(&self) -> usize {
        self.segments / 2
    }

    pub fn sector(&self) -> usize {
        self.midpoint() * self.segments.div_ceil(2)
    }

    pub fn faces(&self, sides: usize) -> Result<usize, String> {
        let width = if self.inward { 0 } else { self.sector() };
        sides.checked_mul(width)
            .and_then(|v| v.checked_add(self.segments % 2))
            .ok_or_else(|| String::from("Fan size overflow"))
    }

    /// Map vertex IDs to (first face, face count) in emission order.
    /// Input triples contain vertex, number of selected rails, source valence.
    /// Only junctions and single-rail terminals contribute patch rows.
    pub fn patches(
        &self,
        rows: &[[usize; 3]],
        total: usize,
    ) -> Result<std::collections::BTreeMap<usize, (usize, usize)>, String> {
        let mut plan = std::collections::BTreeMap::new();
        for &[vertex, degree, valence] in rows {
            let count = if BevelRuns::terminal(degree, valence, true) && self.segments > 1 {
                terminal_face_count(valence, self.segments)
            } else if degree >= 3 && degree <= valence {
                self.faces(degree)?
            } else {
                return Err("Invalid bevel patch incidence".into());
            };
            if plan.insert(vertex, (0, count)).is_some() {
                return Err("Duplicate bevel patch vertex".into());
            }
        }
        let mut cursor = 0usize;
        for (start, width) in plan.values_mut() {
            *start = cursor;
            cursor = cursor.checked_add(*width).ok_or("Bevel patch count overflow")?;
        }
        if cursor != total {
            return Err("Unexpected bevel grid faces".into());
        }
        Ok(plan)
    }
    /// Match whole emitted grids to junctions by boundary vertices. The
    /// order of equal-width grids need not agree with the source IDs.
    /// Terminal patches keep the spans established by the emission plan.
    pub fn bind(
        &self,
        rows: &[[usize; 3]],
        fans: &[(usize, Vec<Vec<usize>>)],
        cells: &[Vec<usize>],
    ) -> Result<std::collections::BTreeMap<usize, (usize, usize)>, String> {
        use std::collections::BTreeMap;
        let mut plan = self.patches(rows, cells.len())?;
        let mut pending = BTreeMap::new();
        let mut corners = BTreeMap::new();
        for &[vertex, degree, _] in rows {
            if degree == 1 {
                continue;
            }
            if self.segments < 2 || (self.inward && degree != 3) {
                return Err("Unsupported bevel fan".into());
            }
            pending.insert(vertex, degree);
            let span @ (start, width) = plan[&vertex];
            if width == 0 {
                continue;
            }
            let grid = &cells[start..start + width];
            if self.inward && grid[0].len() != degree {
                return Err("Inward corner requires a center triangle".into());
            }
            for i in 0..degree {
                let key = if self.inward {
                    grid[0][i]
                } else {
                    *grid[i * self.sector()].first().ok_or("Empty sector face")?
                };
                if corners.insert(key, span).is_some() {
                    return Err("Duplicated bevel grid corner".into());
                }
            }
        }
        for (vertex, rails) in fans {
            if pending.remove(vertex) != Some(rails.len()) {
                return Err("Invalid bevel fan membership".into());
            }
            let (_, width) = plan[vertex];
            let mut start = None;
            let position = if self.inward { self.midpoint() } else { 0 };
            for rail in rails {
                if rail.len() != self.segments + 1 {
                    return Err("Invalid bevel grid rails".into());
                }
                if width != 0 {
                    let (at, count) = corners.remove(&rail[position]).ok_or("Missing bevel grid")?;
                    if count != width || *start.get_or_insert(at) != at {
                        return Err("Crossed bevel grid".into());
                    }
                }
            }
            plan.insert(*vertex, (start.unwrap_or(0), width));
        }
        if !pending.is_empty() || !corners.is_empty() {
            return Err("Incomplete bevel grid binding".into());
        }
        Ok(plan)
    }

    /// Check the two ordered profiles at each welded endpoint. Optional
    /// center IDs refer to the midpoint on an actual retained profile.
    /// A capped profile can carry a center without sharing a weld.
    pub fn check_rails(
        &self,
        profiles: &[(usize, Vec<usize>, bool, Option<usize>)],
    ) -> Result<(), String> {
        use std::collections::btree_map::Entry;
        let mut pairs = std::collections::BTreeMap::new();
        for (vertex, rail, welded, center) in profiles {
            if rail.len() != self.segments + 1 {
                return Err("Invalid bevel rail width".into());
            }
            if center.is_some_and(|id| id != rail[self.midpoint()]) {
                return Err("Retained point outside rail midpoint".into());
            }
            if *welded {
                match pairs.entry(vertex) {
                    Entry::Vacant(slot) => {
                        slot.insert(Some(rail.as_slice()));
                    }
                    Entry::Occupied(mut slot) => {
                        let other = slot.get_mut().take().ok_or("Excess welded rail")?;
                        if !other.iter().eq(rail.iter().rev()) {
                            return Err("Unmatched welded bevel rails".into());
                        }
                    }
                }
            }
        }
        if pairs.values().any(Option::is_some) {
            return Err("Missing welded bevel profile".into());
        }
        Ok(())
    }

    /// Read source neighbors in the order of the emitted junction sectors.
    /// Each label is [junction ID, local rail number, opposite source ID].
    /// Only complete, noncollapsed labelled fans can establish this order.
    pub fn sector_neighbors(
        &self,
        rows: &[[usize; 3]],
        fans: &[(usize, Vec<Vec<usize>>)],
        cells: &[Vec<usize>],
        labels: &[[usize; 3]],
    ) -> Result<(
        std::collections::BTreeMap<usize, (usize, usize)>,
        std::collections::BTreeMap<usize, Vec<usize>>,
    ), String> {
        use std::collections::{BTreeMap, BTreeSet};
        let offsets = self.bind(rows, fans, cells)?;
        let mut order = BTreeMap::new();
        if labels.is_empty() {
            return Ok((offsets, order));
        }
        let stride = self.sector();
        if self.inward || stride == 0 {
            return Err("Labels require separate sectors".into());
        }
        let mut pending = BTreeMap::new();
        let mut seen = BTreeSet::new();
        for &[center, position, opposite] in labels {
            if center == opposite || !seen.insert((center, opposite))
                || pending.insert((center, position), opposite).is_some()
            {
                return Err("Invalid sector label".into());
            }
        }
        let full: BTreeSet<_> = rows.iter()
            .filter_map(|&[v, n, degree]| (n == degree).then_some(v)).collect();
        for (center, paths) in fans {
            let mut boundary = BTreeMap::new();
            for (slot, path) in paths.iter().enumerate() {
                if let Some(neighbor) = pending.remove(&(*center, slot)) {
                    // bind proved the width of every rail.
                    let end = path[self.segments];
                    let prev = path[self.segments - 1];
                    if boundary.insert((end, prev), neighbor).is_some() {
                        return Err("Duplicate labelled arc".into());
                    }
                }
            }
            if boundary.is_empty() {
                continue;
            }
            if !full.contains(center) || boundary.len() != paths.len() {
                return Err("Incomplete sector labels".into());
            }
            let (base, _) = offsets[center];
            let mut neighbors = Vec::with_capacity(paths.len());
            for i in 0..paths.len() {
                let [a, b, ..] = cells[base + stride * i].as_slice() else {
                    return Err("Missing leading sector edge".into());
                };
                neighbors.push(boundary.remove(&(*a, *b)).ok_or("Unknown sector edge")?);
            }
            order.insert(*center, neighbors);
        }
        if !pending.is_empty() {
            return Err("Unknown labelled rail".into());
        }
        Ok((offsets, order))
    }

}

/// Convert a measured width or depth to an edge offset ratio.
/// Blender Authors, GPL-2.0-or-later, fbe6228777e7 bmesh_bevel.cc,
/// bevel_vert_construct. Face normals give the supplementary angle.
pub fn bevel_offset_ratio(dihedral: f64, width: bool) -> f64 {
    let half = dihedral * 0.5;
    let divisor = if width { 2. * half.cos() } else { half.sin() };
    if divisor < 1e-6 {
        0.01
    } else {
        divisor.recip()
    }
}

/// Support positions on an edge bevel. Percent is a fraction of each
/// incident leg, Absolute a distance in the units of the input points.
/// Blender Authors (GPL-2.0-or-later), fbe6228777e7 bmesh_bevel.cc,
/// slide_dist and offset_meet_lines_percent_or_absolute.
#[derive(Clone, Copy)]
pub enum LegSlide {
    Percent(f64),
    Absolute(f64),
}
impl LegSlide {
    pub fn distance(self, length: f64) -> Result<f64, String> {
        let d = match self {
            Self::Percent(fraction) => fraction * length,
            Self::Absolute(distance) => distance,
        };
        if !length.is_finite() || !d.is_finite() || d <= 1e-12 || d >= length {
            return Err("bevel: slide must stay inside the adjacent leg".into());
        }
        Ok(d)
    }
    pub fn along(self, ray: Vec3) -> Result<Vec3, String> {
        let length = ray.len();
        Ok(ray * (self.distance(length)? / length))
    }

    /// Check all four corners against the incident leg or, for a welded
    /// pair, against both offset segments. No corner may be reused.
    ///
    /// ```
    /// use sculta_core::{spatial::LegSlide,math::Vec3};
    /// let p=[Vec3::ZERO,Vec3::X,Vec3::X+Vec3::Y,Vec3::Y,Vec3::Z,Vec3::X+Vec3::Z];
    /// let q=[Vec3::Y*0.1,Vec3::X+Vec3::Y*0.1,Vec3::Z*0.1,Vec3::X+Vec3::Z*0.1];
    /// LegSlide::Percent(0.1).verify(&p,[0,1],[&[0,1,2,3],&[1,0,4,5]],q,&[],2e-6).unwrap();
    /// ```
    pub fn verify(
        self,
        p: &[Vec3],
        ends: [usize; 2],
        rows: [&[usize]; 2],
        corners: [Vec3; 4],
        adjacent: &[[usize; 2]],
        tol: f64,
    ) -> Result<(), String> {
        if !tol.is_finite()
            || tol < 0.
            || ends[0] == ends[1]
            || !corners.iter().all(|q| q.is_finite())
        {
            return Err("Invalid slide input".into());
        }
        let mut used = [false; 4];
        let slide =
            |v: usize, w: usize| -> Result<Vec3, String> { Ok(p[v] + self.along(p[w] - p[v])?) };
        let on = |q: Vec3, a: Vec3, b: Vec3| {
            let len = (b - a).len();
            if len <= 1e-9 {
                return false;
            }
            let dir = (b - a) / len;
            (-tol..=len + tol).contains(&(q - a).dot(dir)) && (q - a).cross(dir).len() <= tol
        };
        for row in rows {
            if row.len() < 3 || row.iter().any(|&v| v >= p.len()) {
                return Err("Invalid slide support".into());
            }
            for [v, other] in [ends, [ends[1], ends[0]]] {
                let k = row
                    .iter()
                    .position(|&i| i == v)
                    .ok_or("Missing slide endpoint")?;
                let n = row.len();
                let step = if row[(k + n - 1) % n] == other {
                    1
                } else if row[(k + 1) % n] == other {
                    n - 1
                } else {
                    return Err("Missing slide edge".into());
                };
                let w = row[(k + step) % n];
                let expected = slide(v, w)?;
                let lines = if adjacent.iter().any(|&e| e == [v, w] || e == [w, v]) {
                    Some((
                        slide(other, row[(k + 2 * (n - step)) % n])?,
                        slide(v, other)?,
                        slide(w, row[(k + 2 * step) % n])?,
                    ))
                } else {
                    None
                };
                let mut hits = (0..4).filter(|&i| {
                    !used[i]
                        && match lines {
                            Some((far, across, opposite)) => {
                                on(corners[i], expected, far) && on(corners[i], across, opposite)
                            }
                            None => (corners[i] - expected).len() <= tol,
                        }
                });
                let i = hits.next().ok_or("Unmatched bevel slide")?;
                if hits.next().is_some() {
                    return Err("Ambiguous bevel slide".into());
                }
                used[i] = true;
            }
        }
        Ok(())
    }
}

/// Offset from the original support quads, in metres. A width spans
/// the two rails. A depth measures inward from the old edge.
pub fn measured_quad_offset(
    supports: [[[f64; 3]; 4]; 2],
    amount_mm: f64,
    width: Option<bool>,
) -> Result<f64, String> {
    let mut offset = amount_mm / 1000.;
    if let Some(w) = width {
        let [a, b] = supports;
        let x = quad_direction(a, 1e-12)?;
        let y = quad_direction(b, 1e-12)?;
        if x.len() < 1. - 1e-8 || y.len() < 1. - 1e-8 {
            return Err("Degenerate bevel support".into());
        }
        offset *= bevel_offset_ratio(x.dot(y).clamp(-1., 1.).acos(), w);
    }
    if !offset.is_finite() || offset <= 0. {
        return Err("Invalid bevel offset".into());
    }
    Ok(offset)
}

/// Affine samples on a two-leg support. Coordinates are deliberately
/// unclamped, since a curved profile can extend past its straight chord.
/// The residual is returned in model coordinates.
pub fn leg_coordinates(
    support: [Vec3; 3],
    points: &[Vec3],
) -> Result<Vec<([f64; 3], Vec3)>, String> {
    let [o, a, b] = support;
    let (u, v) = (a - o, b - o);
    let cross = u.cross(v);
    let area = cross.len();
    let sum = u.len_sq() + v.len_sq();
    let major_sq = 0.5 * (sum + (u.len_sq() - v.len_sq()).hypot(2. * u.dot(v)));
    if !area.is_finite() || !major_sq.is_finite() || area <= 3. * f64::EPSILON * major_sq {
        return Err("Degenerate leg pair".into());
    }
    let n = cross / area;
    points
        .iter()
        .map(|&p| {
            let d = p - o;
            let x = d.cross(v).dot(n) / area;
            let y = u.cross(d).dot(n) / area;
            let error = u * x + v * y - d;
            let w = [1. - (x + y), x, y];
            if !error.is_finite() || !w.iter().all(|v| v.is_finite()) {
                return Err("Nonfinite leg sample".into());
            }
            Ok((w, error))
        })
        .collect()
}

/// How the supplied bevel amount is measured on the original mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BevelMeasure {
    /// Perpendicular distance on each supporting face.
    Offset,
    /// Distance between the two rails of a chamfer.
    Width,
    /// Distance from the original edge to the chamfer plane.
    Depth,
    /// Slide along each adjacent leg by a percentage of its length (0 < amount < 100).
    Percent,
    /// Slide along each adjacent leg by the same distance in mesh units.
    Absolute,
}

// Blender Authors, GPL-2.0-or-later, bmesh_bevel.cc fbe6228777e7:
// bevel_vert_construct. The reference axis is the sum of unit edge
// directions rather than a normal weighted by face areas.
impl BevelMeasure {
    pub fn vertex_axis(self, rays: impl Iterator<Item = Vec3>) -> Vec3 {
        rays.fold(Vec3::ZERO, |total, r| total + r.normalized())
    }
    fn vertex_factor(self, axis: Vec3, ray: Vec3) -> f64 {
        match self {
            Self::Offset | Self::Absolute => 1.,
            Self::Percent => 100. / ray.len(),
            Self::Width => 2. * axis.cross(ray.normalized()).len(),
            Self::Depth => axis.dot(ray.normalized()).abs(),
        }
    }
    fn tiny(self, factor: f64) -> bool {
        matches!(self, Self::Width | Self::Depth) && factor < 1e-6
    }
    /// Portion of a directed edge consumed by one unit of the measure.
    pub fn vertex_rate(self, axis: Vec3, ray: Vec3) -> f64 {
        let factor = self.vertex_factor(axis, ray);
        if self.tiny(factor) {
            0.01 / ray.len()
        } else {
            1. / (factor * ray.len())
        }
    }
    /// Preserve direct division when placing an individual unprofiled cut.
    pub fn vertex_fraction(self, axis: Vec3, ray: Vec3, amount: f64) -> f64 {
        let factor = self.vertex_factor(axis, ray);
        if self == Self::Percent {
            return amount / 100.;
        }
        (if self.tiny(factor) {
            amount * 0.01
        } else {
            amount / factor
        }) / ray.len()
    }
    fn accepts_cut(self, axis: Vec3, ray: Vec3, step: Vec3, amount: f64, tol: f64) -> bool {
        let unit = ray.normalized();
        let along = unit.dot(step);
        let factor = self.vertex_factor(axis, ray);
        let (actual, expected) = if self == Self::Percent {
            (along, ray.len() * amount / 100.)
        } else if self.tiny(factor) {
            (along, amount * 0.01)
        } else {
            (along * factor, amount)
        };
        along > 0.
            && along < ray.len()
            && (actual - expected).abs() <= tol
            && step.cross(unit).len() <= tol
    }
}

/// Evidence for a set of single-polygon vertex truncations. The trimmed
/// loops precede the caps, in source face and selected vertex order.
/// Each cap corner identifies its incident source face, its source corner
/// and the matching endpoint of the reversed edge in the trimmed loop.
pub struct VertexTrims {
    pub caps: Vec<Vec<[usize; 3]>>,
    pub incident: Vec<[usize; 3]>,
}
impl VertexTrims {
    pub fn inspect(
        source: &PolyMesh,
        output: &PolyMesh,
        chosen: &[usize],
        parents: &[Option<usize>],
        measure: BevelMeasure,
        amount: f64,
        tolerance: f64,
    ) -> Result<Self, String> {
        use std::collections::{BTreeMap, HashMap, HashSet};
        let count = source.faces.len();
        if chosen.is_empty()
            || count.checked_add(chosen.len()) != Some(output.faces.len())
            || parents.len() != output.verts.len()
            || !amount.is_finite()
            || amount <= 0.
            || measure == BevelMeasure::Percent && amount >= 100.
            || !tolerance.is_finite()
            || tolerance < 0.
        {
            return Err("invalid vertex trim domain".into());
        }
        let mut removed = HashSet::new();
        for &v in chosen {
            if v >= source.verts.len() || !removed.insert(v) {
                return Err("invalid vertex selection".into());
            }
        }
        let mut seen = removed.clone();
        for &v in parents.iter().flatten() {
            if v >= source.verts.len() || !seen.insert(v) {
                return Err("ambiguous point ancestry".into());
            }
        }
        if seen.len() != source.verts.len() {
            return Err("missing original point".into());
        }
        let mut remaining =
            crate::mesh::DirectedFaceIndex::new(source.faces.iter().map(|f| f.verts.as_slice()));
        let mut frames = BTreeMap::<usize, Vec<Vec3>>::new();
        let mut incident = Vec::new();
        let mut rim = HashMap::new();
        let mut legs = HashMap::new();
        let mut samples = HashMap::new();
        for (face, row) in source.faces.iter().enumerate() {
            let ids = &row.verts;
            let n = ids.len();
            let cut = &output.faces[face].verts;
            if n < 3
                || ids.iter().any(|&v| v >= source.verts.len())
                || cut.iter().any(|&v| v >= parents.len())
            {
                return Err("invalid face index".into());
            }
            if !ids.iter().any(|v| removed.contains(v)) {
                let ring = cut
                    .iter()
                    .map(|&v| parents[v])
                    .collect::<Option<Vec<_>>>()
                    .ok_or("unexpected trim")?;
                if remaining.take(&ring).map(|p| p.0) != Some(face) {
                    return Err("unrelated face changed".into());
                }
                continue;
            }
            let mut slot = 0;
            for (k, &v) in ids.iter().enumerate() {
                if !removed.contains(&v) {
                    if cut.get(slot).and_then(|&p| parents[p]) != Some(v) {
                        return Err("moved unrelated corner".into());
                    }
                    slot += 1;
                    continue;
                }
                let Some(&[left, right]) = cut.get(slot..slot + 2) else {
                    return Err("missing cut pair".into());
                };
                let next = ids[(k + 1) % n];
                frames
                    .entry(v)
                    .or_default()
                    .push(source.verts[next] - source.verts[v]);
                incident.push([v, face, k]);
                if left == right
                    || rim
                        .insert((right, left), (v, [face, k, slot + 1]))
                        .is_some()
                {
                    return Err("duplicate trim side".into());
                }
                for (id, to) in [(left, ids[(k + n - 1) % n]), (right, next)] {
                    let edge = (v, to);
                    if parents[id].is_some()
                        || legs.insert(id, edge).is_some_and(|e| e != edge)
                        || samples.insert(edge, id).is_some_and(|p| p != id)
                    {
                        return Err("ambiguous cut sample".into());
                    }
                }
                slot += 2;
            }
            if slot != cut.len() {
                return Err("unexpected trim corners".into());
            }
        }
        if legs.len() != parents.iter().filter(|v| v.is_none()).count() {
            return Err("unclaimed cut sample".into());
        }
        let mut axes = HashMap::new();
        for (v, rays) in frames {
            let axis = measure.vertex_axis(rays.into_iter());
            if matches!(measure, BevelMeasure::Width | BevelMeasure::Depth) && axis.len() < 1e-6 {
                return Err("undefined fan direction".into());
            }
            axes.insert(v, axis.normalized());
        }
        for (p, (v, w)) in legs {
            let origin = source.verts[v];
            if !measure.accepts_cut(
                axes[&v],
                source.verts[w] - origin,
                output.verts[p] - origin,
                amount,
                tolerance,
            ) {
                return Err("cut outside measured leg".into());
            }
        }
        let mut caps = Vec::new();
        for (&v, cap) in chosen.iter().zip(&output.faces[count..]) {
            let ids = &cap.verts;
            if ids.len() < 3 {
                return Err("incomplete cap".into());
            }
            let mut links = Vec::new();
            if ids.iter().collect::<HashSet<_>>().len() != ids.len() {
                return Err("repeated rim point".into());
            }
            for (i, &p) in ids.iter().enumerate() {
                let Some((owner, data)) = rim.remove(&(p, ids[(i + 1) % ids.len()])) else {
                    return Err("missing opposite side".into());
                };
                if owner != v {
                    return Err("wrong cap owner".into());
                }
                links.push(data);
            }
            caps.push(links);
        }
        if !rim.is_empty() {
            return Err("unpaired trim sides".into());
        }
        Ok(Self { caps, incident })
    }
}

/// Return the origin and two endpoint weights in rail order.
pub fn rail_weights(origin: Vec3, points: &[Vec3], concave: bool) -> Result<Vec<[f64; 3]>, String> {
    if points.len() < 2 {
        return Err("Incomplete bevel rail".into());
    }
    leg_coordinates([origin, points[0], points[points.len() - 1]], points)?
        .into_iter()
        .map(|(w, error)| {
            let [_, x, y] = w;
            let max = if concave { x.max(y) } else { x + y };
            if error.to_array().iter().any(|d| d.abs() > 2e-6) || x.min(y) < -1e-5 || max > 1.00001
            {
                return Err("Invalid bevel weld plane".into());
            }
            Ok(w)
        })
        .collect()
}

/// Sparse affine samples of a junction bounded by a cycle of rails.
/// Returns three rail indices and four weights, with the origin first.
///
/// ```
/// use sculta_core::{spatial::junction_weights,math::Vec3};
/// let axes=[Vec3::X,Vec3::Y,Vec3::Z];
/// let sample=junction_weights(Vec3::ZERO,&axes,&[1,2,0],&[(Vec3::X+Vec3::Z)*0.25]).unwrap();
/// assert_eq!(sample[0],([0,1,2],[0.5,0.25,0.,0.25]));
/// ```
pub fn junction_weights(
    origin: Vec3,
    bounds: &[Vec3],
    next: &[usize],
    points: &[Vec3],
) -> Result<Vec<([usize; 3], [f64; 4])>, String> {
    let n = bounds.len();
    if n < 3 || next.len() != n || !origin.is_finite() {
        return Err("Incomplete junction".into());
    }
    let mut order = Vec::new();
    let mut seen = vec![false; n];
    let mut i = 0;
    for _ in 0..n {
        if i >= n || seen[i] {
            return Err("Disconnected corner rails".into());
        }
        seen[i] = true;
        order.push(i);
        i = next[i];
    }
    if i != 0 {
        return Err("Open corner rails".into());
    }
    if n == 3 {
        order.sort_unstable()
    }
    let vectors = bounds.iter().map(|&v| v - origin).collect::<Vec<_>>();
    let mut rows = vectors.iter().map(|v| v.to_array()).collect::<Vec<_>>();
    let (_, scales) = orthogonal_columns(&mut rows)?;
    if !full_rank(scales, 0., n as f64 * f64::EPSILON) {
        return Err("Ambiguous bevel corner supports".into());
    }
    sample_junction(origin, &vectors, &order, points, JunctionFan::Ranked)
}

/// Sample a fan whose donor order is already established. Unlike an
/// inferred cycle, an ordered fan admits a nonzero determinant exactly
/// on the relative threshold. Equally good samples keep the first donor.
pub fn ordered_junction_weights(
    origin: Vec3,
    bounds: &[Vec3],
    points: &[Vec3],
) -> Result<Vec<([usize; 3], [f64; 4])>, String> {
    if bounds.len() < 3 || !origin.is_finite() {
        return Err("Incomplete junction".into());
    }
    let vectors = bounds.iter().map(|&v| v - origin).collect::<Vec<_>>();
    let order = (0..bounds.len()).collect::<Vec<_>>();
    sample_junction(origin, &vectors, &order, points, JunctionFan::Ordered)
}

enum JunctionFan {
    Ranked,
    Ordered,
}

fn sample_junction(
    origin: Vec3,
    vectors: &[Vec3],
    order: &[usize],
    points: &[Vec3],
    fan: JunctionFan,
) -> Result<Vec<([usize; 3], [f64; 4])>, String> {
    let mut best = vec![None; points.len()];
    let mut scores = vec![-1.; points.len()];
    for pair in order[1..].windows(2) {
        let ids = [0, pair[0], pair[1]];
        let [a, b, c] = ids.map(|j| vectors[j]);
        let det = a.dot(b.cross(c));
        let limit = 1e-12 * a.len() * b.len() * c.len();
        let degenerate = match fan {
            JunctionFan::Ranked => det.abs() <= limit,
            JunctionFan::Ordered => det == 0. || det.abs() < limit,
        };
        if degenerate {
            continue;
        }
        let dual = [b.cross(c), c.cross(a), a.cross(b)];
        for (j, &p) in points.iter().enumerate() {
            let [x, y, z] = dual.map(|v| v.dot(p - origin) / det);
            let weights = [1. - x - y - z, x, y, z];
            let score = x.min(y).min(z);
            if score > scores[j] + 1e-8 && weights.iter().all(|w| (-0.51..=1.01).contains(w)) {
                scores[j] = score;
                best[j] = Some((ids, weights));
            }
        }
    }
    best.into_iter()
        .map(|x| x.ok_or_else(|| String::from("Unbound bevel grid samples")))
        .collect()
}

/// Validate the complete directed rim before deriving sparse donors.
/// Input rail IDs and polygon loops share a single local point table.
pub fn checked_grid(
    origin: Vec3,
    pts: &[Vec3],
    rails: &[Vec<usize>],
    cells: &[Vec<usize>],
    inward: bool,
    center: Option<usize>,
) -> Result<Vec<(usize, [usize; 3], [f64; 4])>, String> {
    use std::collections::{BTreeMap, BTreeSet};
    let sides = rails.len();
    if sides < 3
        || (inward || center.is_some()) && sides != 3
        || rails[0].len() < 3
        || rails[0].len() > 1001
        || rails
            .iter()
            .any(|r| r.len() != rails[0].len() || r.iter().any(|&v| v >= pts.len()))
    {
        return Err("Invalid bevel grid rails".into());
    }
    let n = rails[0].len() - 1;
    let layout = ProfileGrid::new(n, inward)?;
    let (h, odd) = (layout.midpoint(), n % 2);
    let sector = layout.sector();
    if cells.len() != layout.faces(sides)? {
        return Err("Incomplete bevel grid".into());
    }
    let index = rails
        .iter()
        .enumerate()
        .map(|(i, r)| (r[0], i))
        .collect::<BTreeMap<_, _>>();
    if index.len() != sides {
        return Err("Repeated junction endpoint".into());
    }
    let mut next = Vec::new();
    let mut border = BTreeSet::new();
    let bounds = rails.iter().map(|r| pts[r[0]]).collect::<Vec<_>>();
    for rail in rails {
        let &k = index.get(&rail[n]).ok_or("Missing junction endpoint")?;
        next.push(k);
        for pair in rail.windows(2) {
            if !border.insert((pair[1], pair[0])) {
                return Err("Duplicate rail segment".into());
            }
        }
        if inward {
            let pivot = (bounds[0] + bounds[1] + bounds[2] - origin) * 0.5;
            for j in 0..=h {
                let t = j as f64 / (h as f64 + odd as f64 * std::f64::consts::FRAC_1_SQRT_2);
                let a = pts[rail[n]];
                let d = pts[rail[n - j]] - (a + (pivot - a) * t);
                if rails[k][j] != rail[n - j]
                    || !d.is_finite()
                    || d.to_array().iter().any(|v| v.abs() > 2e-6)
                {
                    return Err("Inward arms diverged".into());
                }
            }
        }
    }
    let mut arcs = BTreeSet::new();
    for (pos, q) in cells.iter().enumerate() {
        let want = if inward || pos == sides * sector {
            sides
        } else {
            4
        };
        if q.len() != want
            || q.iter().copied().collect::<BTreeSet<_>>().len() != want
            || q.iter().any(|&v| v >= pts.len())
        {
            return Err("Invalid bevel cell".into());
        }
        for j in 0..want {
            if !arcs.insert((q[j], q[(j + 1) % want])) {
                return Err("Repeated directed cell edge".into());
            }
        }
    }
    let exterior = |edges: &BTreeSet<(usize, usize)>| {
        edges
            .iter()
            .copied()
            .filter(|&(a, b)| !edges.contains(&(b, a)))
            .collect::<BTreeSet<_>>()
    };
    if exterior(&arcs) != if inward { exterior(&border) } else { border } {
        return Err("Grid does not reverse strip borders".into());
    }
    if let Some(v) = center {
        if inward || (1..=3).any(|i| cells[i * sector - 1][2] != v) {
            return Err("Inconsistent square bevel center".into());
        }
    }
    let ids: BTreeSet<_> = if inward {
        rails.iter().flatten().copied().collect()
    } else {
        arcs.iter().map(|&(i, _)| i).collect()
    };
    let count = if inward {
        3 * (h + odd) + 1 - odd
    } else {
        sides * n + sides * h * (h + odd - 1) + 1 - odd
    };
    if ids.len() != count {
        return Err("Unexpected junction point count".into());
    }
    let targets = ids.iter().map(|&v| pts[v]).collect::<Vec<_>>();
    let samples = junction_weights(origin, &bounds, &next, &targets)?;
    Ok(ids
        .into_iter()
        .zip(samples)
        .map(|(p, (i, w))| (p, i, w))
        .collect())
}

/// Bind a profile to two ordered face-corner streams by point identity.
/// A reversed rail requires reversed supports even at coincident positions.
pub fn rail_donors(rail: &[usize], supports: [(usize, &[usize]); 2]) -> Result<[usize; 2], String> {
    if rail.len() < 2 || rail.iter().collect::<std::collections::BTreeSet<_>>().len() != rail.len()
    {
        return Err("Invalid rail identity".into());
    }
    let mut ids = [0; 2];
    for (i, (start, row)) in supports.into_iter().enumerate() {
        let end = if i == 0 {
            rail[0]
        } else {
            rail[rail.len() - 1]
        };
        let mut hits = row.iter().enumerate().filter(|&(_, &v)| v == end);
        let (k, _) = hits
            .next()
            .ok_or("Rail endpoint missing from its support")?;
        if hits.next().is_some() || row.len() < 3 {
            return Err("Ambiguous rail support".into());
        }
        ids[i] = start.checked_add(k).ok_or("Invalid corner offset")?;
    }
    if ids[0] == ids[1] {
        return Err("Duplicate rail donor".into());
    }
    Ok(ids)
}

/// Correspondence from a reduced box surface to a quadrangulated source.
/// All coincident samples are reported so the caller can check opaque data.
pub struct ReductionCharts {
    pub sides: [Vec<usize>; 6],
    pub vertices: Vec<usize>,
    pub regions: Vec<Vec<usize>>,
    pub samples: Vec<Vec<usize>>,
}

fn check_planar_texture(data: &[[f64; 3]], uv: &[[f64; 3]]) -> Result<(), String> {
    let mut columns = data.to_vec();
    let (axes, lengths) = orthogonal_columns(&mut columns)?;
    let relative = f64::EPSILON * data.len() as f64;
    let cutoff = lengths.into_iter().fold(0., f64::max) * relative;
    if !full_rank(lengths, 0., relative) {
        return Err("singular chart coordinates".into());
    }
    let fit = column_fit(axes, lengths, cutoff, &columns, uv);
    let jacobian = Vec3::from_array(fit[0]).cross(Vec3::from_array(fit[1])).z;
    if !jacobian.is_finite() || jacobian.abs() < 1e-10 {
        return Err("collapsed texture chart".into());
    }
    for (p, q) in data.iter().zip(uv) {
        for component in 0..2 {
            let prediction = (0..3).map(|k| p[k] * fit[k][component]).sum::<f64>();
            if !prediction.is_finite() || (prediction - q[component]).abs() > 1e-6 {
                return Err("texture map is not affine".into());
            }
        }
    }
    Ok(())
}

impl ReductionCharts {
    /// Round a fractional budget to the nearest complete triangle pair.
    pub fn paired_budget(pairs: usize, fraction: f64) -> Result<usize, String> {
        if pairs == 0 || pairs > u32::MAX as usize || !(0. < fraction && fraction < 1.) {
            return Err("invalid pair budget".into());
        }
        let count = (pairs as f64 * fraction + 0.5).floor() as usize;
        count.checked_mul(2).ok_or_else(|| "triangle budget overflow".into())
    }

    /// Preserve the source vertex set by exact lookup, allowing a subset.
    /// A regular lattice can reduce to one quad per side or to four quads
    /// per side, each spanning the one-ring of an eliminated center.
    pub fn recover(
        source: &[[f64; 3]],
        quads: &[Vec<usize>],
        texels: &[[f64; 2]],
        reduced: &[[f64; 3]],
        loops: &[Vec<usize>],
        directions: &[[f64; 3]],
        lattice: Option<usize>,
        patches: bool,
    ) -> Result<Self, String> {
        use crate::import::exact_position_key;
        use std::collections::{BTreeMap, HashMap, HashSet};
        if source.len() > 10000
            || quads.len() > 10000
            || texels.len() != 4 * quads.len()
            || texels.iter().flatten().any(|v| !v.is_finite())
            || reduced.len() > source.len()
            || loops.len() > 2 * quads.len()
            || lattice.is_some_and(|n| !(2..=100).contains(&n))
            || (patches && lattice.is_none())
        {
            return Err("incompatible reduction domains".into());
        }
        let bounds = Envelope::measure(source.iter().copied().map(Vec3::from_array))?;
        let mut keys = HashMap::new();
        for (i, &p) in source.iter().enumerate() {
            if keys
                .insert(exact_position_key(Vec3::from_array(p)), i)
                .is_some()
            {
                return Err("ambiguous source position".into());
            }
        }
        if let Some(n) = lattice {
            for axis in 0..3 {
                let stations = keys
                    .keys()
                    .map(|key| key[axis])
                    .collect::<HashSet<_>>();
                if stations.len() != n {
                    return Err("incomplete lattice".into());
                }
            }
        }
        let mut selected = HashSet::new();
        let mut vertices = Vec::new();
        for &p in reduced {
            let &id = keys
                .get(&exact_position_key(Vec3::from_array(p)))
                .ok_or("new reduction point")?;
            if !selected.insert(id) {
                return Err("repeated reduction point".into());
            }
            vertices.push(id);
        }
        let planes = [bounds.bounds.min.to_array(), bounds.bounds.max.to_array()];
        let side = |ring: &[usize]| -> Result<usize, String> {
            let mut candidates = (0..6).filter(|&k| {
                ring.iter()
                    .all(|&v| v < source.len() && source[v][k % 3] == planes[k / 3][k % 3])
            });
            let id = candidates.next().ok_or("face left support plane")?;
            if candidates.next().is_some() {
                return Err("ambiguous support plane".into());
            }
            Ok(id)
        };
        let mut sides: [Vec<usize>; 6] = Default::default();
        for (f, ring) in quads.iter().enumerate() {
            if ring.len() != 4 {
                return Err("expected quad chart".into());
            }
            sides[side(ring)?].push(f);
        }
        for (index, rows) in sides.iter().enumerate() {
            let mut labels = BTreeMap::new();
            for &f in rows {
                for (j, &v) in quads[f].iter().enumerate() {
                    let sample = texels[4 * f + j];
                    if labels.insert(v, sample).is_some_and(|old| old != sample) {
                        return Err("discontinuous texture samples".into());
                    }
                }
            }
            if rows.is_empty()
                || lattice.is_some_and(|n| labels.len() != n * n || rows.len() != (n - 1).pow(2))
            {
                return Err("missing support chart".into());
            }
            let mut design = Vec::new();
            let mut texture = Vec::new();
            for (v, [u, w]) in labels {
                design.push([source[v][(index + 1) % 3], source[v][(index + 2) % 3], 1.]);
                texture.push([u, w, 0.]);
            }
            check_planar_texture(&design, &texture)?;
        }
        let width = if lattice.is_some() { 4 } else { 3 };
        if directions.len() != width * loops.len() {
            return Err("incomplete directions".into());
        }
        let mut samples = Vec::new();
        let mut regions = Vec::new();
        let mut coverage = vec![0usize; quads.len()];
        for (face, row) in loops.iter().enumerate() {
            if row.len() != width || row.iter().any(|&v| v >= vertices.len()) {
                return Err("invalid reduced cycle".into());
            }
            let boundary: Vec<_> = row.iter().map(|&v| vertices[v]).collect();
            let candidates = &sides[side(&boundary)?];
            let area = crate::boundary::polygon_vector(row.iter().map(|&i| reduced[i]), true);
            let axis = area
                .iter()
                .position(|&x| x != 0.)
                .ok_or("zero projected area")?;
            let mut expected = [0.; 3];
            expected[axis] = area[axis].signum();
            if !area[axis].is_finite()
                || directions[face * width..][..width]
                    .iter()
                    .any(|&n| n != expected)
            {
                return Err("inconsistent flat direction".into());
            }
            let mut region = candidates.clone();
            if patches {
                // In the bipartite point/face graph the center is the only
                // vertex sharing a source cell with every retained corner.
                let mut adjacent = HashMap::<usize, usize>::new();
                for &f in candidates {
                    let mask = boundary.iter().enumerate().fold(0, |bits, (k, v)| {
                        bits | ((quads[f].contains(v) as usize) << k)
                    });
                    for &v in &quads[f] {
                        *adjacent.entry(v).or_default() |= mask;
                    }
                }
                let mut centers = adjacent.into_iter().filter(|(_, bits)| *bits == 15);
                let (center, _) = centers.next().ok_or("missing patch center")?;
                region.retain(|&f| quads[f].contains(&center));
                if centers.next().is_some()
                    || region.len() != 4
                    || region
                        .iter()
                        .any(|&f| quads[f].iter().filter(|v| boundary.contains(v)).count() != 1)
                {
                    return Err("invalid patch footprint".into());
                }
            }
            for &f in &region {
                coverage[f] += 1;
            }
            for v in boundary {
                let mut occurrences = Vec::new();
                for &f in &region {
                    for (j, &id) in quads[f].iter().enumerate() {
                        if v == id {
                            occurrences.push(4 * f + j);
                        }
                    }
                }
                if occurrences.is_empty() {
                    return Err("no source sample".into());
                }
                samples.push(occurrences);
            }
            regions.push(region);
        }
        if coverage
            .iter()
            .any(|&n| n == 0 || lattice.is_some() && n != 1)
        {
            return Err("incomplete chart coverage".into());
        }
        Ok(Self {
            sides,
            vertices,
            regions,
            samples,
        })
    }
}

/// Apply one affine combination in a stable donor order. The first
/// sample is the old corner. The others are trimmed support corners.
pub fn affine_channels<const N: usize>(
    samples: &[[f64; N]],
    weights: &[f64],
    sides: &[usize],
) -> Result<[f64; N], String> {
    if !(3..=4).contains(&weights.len())
        || samples.len() != weights.len()
        || sides.len() + 1 != samples.len()
        || (weights.iter().sum::<f64>() - 1.).abs() > 1e-10
    {
        return Err("Invalid affine sample".into());
    }
    let mut order = (1..samples.len()).collect::<Vec<_>>();
    order.sort_by_key(|&i| sides[i - 1]);
    let mut result = [0.; N];
    for i in std::iter::once(0).chain(order) {
        for (v, s) in result.iter_mut().zip(samples[i]) {
            *v += s * weights[i];
        }
    }
    if result.iter().any(|v| !v.is_finite()) {
        return Err("Nonfinite affine sample".into());
    }
    Ok(result)
}

/// One source face and the corresponding trimmed face in local corner order.
/// Indices refer to their respective meshes. Include only the fan of the
/// selected vertex, not the complete meshes.
pub struct TrimFace {
    pub source: Vec<(usize, Vec3)>,
    pub child: Vec<(usize, Vec3)>,
}

/// Reconstruct the unselected gaps around the central vertex. A projected
/// weld spans two consecutive gaps. Other gaps must be isolated spokes.
pub struct TrimFan<'a> {
    faces: &'a [TrimFace],
    gaps: Vec<Vec<usize>>,
    origin: Vec3,
}

impl<'a> TrimFan<'a> {
    pub fn inspect(
        center: usize,
        edges: &[[usize; 2]],
        faces: &'a [TrimFace],
    ) -> Result<Self, String> {
        use std::collections::{BTreeMap, BTreeSet};
        let mut chosen = BTreeSet::new();
        for &[a, b] in edges {
            if a == b {
                return Err("Invalid bevel edge".into());
            }
            if a == center || b == center {
                chosen.insert(if a == center { b } else { a });
            }
        }
        let mut gaps = Vec::new();
        let mut source = BTreeMap::new();
        let mut child = BTreeMap::new();
        let mut count = BTreeMap::new();
        for row in faces {
            for (ring, table) in [(&row.source, &mut source), (&row.child, &mut child)] {
                let mut ids = BTreeSet::new();
                for &(i, p) in ring {
                    if !p.is_finite()
                        || !ids.insert(i)
                        || table
                            .insert(i, p)
                            .is_some_and(|q: Vec3| q.to_array() != p.to_array())
                    {
                        return Err("Inconsistent bevel support".into());
                    }
                }
                if ids.len() < 3 {
                    return Err("Incomplete bevel support".into());
                }
            }
            let n = row.source.len();
            let k = row
                .source
                .iter()
                .position(|&(v, _)| v == center)
                .ok_or("Missing bevel vertex")?;
            let adjacent = [row.source[(k + n - 1) % n].0, row.source[(k + 1) % n].0];
            for v in adjacent {
                *count.entry(v).or_insert(0usize) += 1;
            }
            gaps.push(
                adjacent
                    .into_iter()
                    .filter(|v| !chosen.contains(v))
                    .collect(),
            );
        }
        if chosen.len() < 2
            || chosen.iter().any(|v| !count.contains_key(v))
            || count.values().any(|&n| n != 2)
        {
            return Err("Incomplete bevel fan".into());
        }
        Ok(Self {
            faces,
            gaps,
            origin: source[&center],
        })
    }

    pub fn projects(&self) -> bool {
        self.faces.len() == 4 && self.gaps.iter().any(|g| g.len() == 2)
    }

    /// Verify the two trimmed faces meet strictly inside their shared leg.
    pub fn check_spokes(&self, bounds: &[usize]) -> Result<(), String> {
        use std::collections::{BTreeMap, BTreeSet};
        let mut seen = BTreeSet::new();
        let mut pairs = BTreeMap::new();
        for (i, gap) in self.gaps.iter().enumerate() {
            if gap.len() > 1 {
                return Err("Multiple unselected spokes in a bevel sector".into());
            }
            if let Some(&v) = gap.first() {
                pairs.entry(v).or_insert_with(Vec::new).push(i);
            }
        }
        let bound: BTreeSet<_> = bounds.iter().copied().collect();
        for (v, pair) in pairs {
            let &[left, right] = pair.as_slice() else {
                return Err("Missing bevel spoke face".into());
            };
            let a = &self.faces[left];
            let b = &self.faces[right];
            let mut matches = a
                .child
                .iter()
                .filter(|(p, _)| bound.contains(p) && b.child.iter().any(|q| q.0 == *p));
            let &(i, p) = matches.next().ok_or("Missing shared bevel support")?;
            if matches.next().is_some() || !seen.insert(i) {
                return Err("Ambiguous shared bevel support".into());
            }
            let ray = a
                .source
                .iter()
                .find(|q| q.0 == v)
                .ok_or("Missing bevel spoke")?
                .1
                - self.origin;
            check_spoke(ray, p - self.origin)?;
        }
        Ok(())
    }

    /// Project the three triangular supports and share only the new common sample.
    pub fn projected_samples(
        &self,
        uv: &[Vec<[f64; 2]>],
    ) -> Result<(usize, Vec<(usize, [[f64; 2]; 3])>), String> {
        let region: Vec<_> = self
            .gaps
            .iter()
            .enumerate()
            .filter_map(|(i, g)| (!g.is_empty()).then_some(i))
            .collect();
        if !self.projects() || region.len() != 3 || uv.len() != self.faces.len() {
            return Err("Projected bevel needs three continuous UV trims".into());
        }
        let mut shared = self.faces[region[0]].child.iter().filter(|q| {
            region
                .iter()
                .all(|&i| self.faces[i].child.iter().any(|p| p.0 == q.0))
        });
        let p = shared
            .next()
            .ok_or("Missing projected bevel intersection")?
            .0;
        if shared.next().is_some() {
            return Err("Ambiguous projected bevel intersection".into());
        }
        let mut result = Vec::new();
        let mut mean = [0.; 2];
        let mut slots = Vec::new();
        for i in region {
            let row = &self.faces[i];
            if row.source.len() != 3 || row.child.len() != 3 || uv[i].len() != 3 {
                return Err("Projected bevel requires triangular supports".into());
            }
            let src = std::array::from_fn(|k| row.source[k].1);
            let dst: [Vec3; 3] = std::array::from_fn(|k| row.child[k].1);
            let mut samples = [[0.; 2]; 3];
            for (k, (w, residual)) in leg_coordinates(src, &dst)?.into_iter().enumerate() {
                let common = row.child[k].0 == p;
                let side = self.gaps[i].len() == 1;
                if (residual.len() > 2e-6) != (common && side)
                    || (common && !side && w.iter().any(|&x| x < -2e-5))
                {
                    return Err("Projected bevel missed the intermediate face".into());
                }
                for (t, x) in samples[k].iter_mut().enumerate() {
                    *x = (0..3).map(|j| w[j] * uv[i][j][t]).sum();
                    if !x.is_finite() {
                        return Err("Invalid projected sample".into());
                    }
                    if common {
                        mean[t] += *x;
                    }
                }
                if common {
                    slots.push(k);
                }
            }
            result.push((i, samples));
        }
        let mean = mean.map(|x| x / 3.);
        if !mean.iter().all(|x| x.is_finite()) {
            return Err("Invalid projected mean".into());
        }
        for ((_, samples), k) in result.iter_mut().zip(slots) {
            samples[k] = mean;
        }
        Ok((p, result))
    }
}

/// Number of retained cap faces for an isolated strip endpoint.
/// Standard profiles use a triangle fan at valence four and one polygon
/// above that. Blender Authors, GPL-2.0-or-later, fbe6228777e7
/// bmesh_bevel.cc build_boundary_terminal_edge and bevel_build_trifan.
/// Custom curves with an in-plane support are not handled here.
pub fn terminal_face_count(valence: usize, segments: usize) -> usize {
    if valence == 4 {
        segments
    } else if valence > 4 {
        1
    } else {
        0
    }
}

/// Confirm directed strip incidence and recover the original faces bordering
/// the terminal cuts. The lookup is in reverse child boundary order.
///
/// ```
/// use sculta_core::spatial::terminal_border;
/// let grid=&[&[7,8,9][..],&[7,9,6][..]];
/// let owner=|edge|match edge{(6,7)=>Some(2),(7,8)=>Some(3),_=>None};
/// let (roots,faces)=terminal_border(4,&[6,9,8],grid,owner).unwrap();
/// assert_eq!((roots,faces),(vec![7],vec![2,3]));
/// assert!(terminal_border(4,&[8,9,6],grid,owner).is_err());
/// ```
pub fn terminal_border(
    valence: usize,
    rail: &[usize],
    grid: &[&[usize]],
    owner: impl Fn((usize, usize)) -> Option<usize>,
) -> Result<(Vec<usize>, Vec<usize>), String> {
    use std::collections::BTreeSet;
    if rail.len() < 2
        || grid.is_empty()
        || grid.len() != terminal_face_count(valence, rail.len() - 1)
    {
        return Err("Missing terminal faces".into());
    }
    let first = grid[0];
    let roots = if valence == 4 {
        let &root = first.first().ok_or("Missing terminal root")?;
        if grid
            .iter()
            .zip(rail.windows(2).rev())
            .any(|(&face, q)| face != [root, q[1], q[0]])
        {
            return Err("Terminal fan does not reverse the strip".into());
        }
        vec![root]
    } else {
        if first.len().checked_sub(rail.len()) != Some(valence - 3)
            || !first.iter().take(rail.len()).eq(rail.iter().rev())
        {
            return Err("Terminal polygon does not reverse the strip".into());
        }
        first[rail.len()..].to_vec()
    };
    if rail.iter().chain(&roots).collect::<BTreeSet<_>>().len() != rail.len() + roots.len() {
        return Err("Repeated terminal point".into());
    }
    let mut border = vec![rail[0]];
    border.extend_from_slice(&roots);
    border.push(rail[rail.len() - 1]);
    let owners = border
        .windows(2)
        .map(|p| owner((p[0], p[1])).ok_or("Missing terminal support"))
        .collect::<Result<Vec<_>, _>>()?;
    if owners.iter().collect::<BTreeSet<_>>().len() != owners.len() {
        return Err("Repeated terminal support".into());
    }
    Ok((roots, owners))
}

/// Blender Authors, GPL-2.0-or-later, fbe6228777e7 build_boundary_terminal_edge.
/// Keep solver and verification on the same inward profile scale.
pub fn terminal_slide(distance: f64, profile: f64) -> LegSlide {
    LegSlide::Absolute(if profile < 0.25 {
        distance * 2.0_f64.sqrt()
    } else {
        distance
    })
}

pub fn check_spoke(ray: Vec3, d: Vec3) -> Result<(), String> {
    let len = ray.len_sq();
    if !len.is_finite() || len <= 1e-24 {
        return Err("Degenerate bevel spoke".into());
    }
    let t = d.dot(ray) / len;
    if !(t > 0. && t < 1. && (d - ray * t).len() <= 2e-6) {
        return Err("Bevel moved a support off the intermediate spoke".into());
    }
    Ok(())
}
/// Validate cut locations on a terminal patch against the same leg slide
/// used to construct it. Face and point IDs are local to the supplied meshes.
pub struct TerminalPatch<'a> {
    pub center: usize,
    pub neighbor: usize,
    pub sides: [usize; 2],
    pub source: &'a [(usize, Vec<(usize, Vec3)>)],
    pub child: &'a [(usize, Vec3)],
}
impl TerminalPatch<'_> {
    pub fn verify(
        &self,
        roots: &[usize],
        owners: &[usize],
        slide: LegSlide,
        profile: f64,
    ) -> Result<(), String> {
        use std::collections::{BTreeMap, BTreeSet};
        let mut points = BTreeMap::new();
        let mut before = None;
        let mut faces = BTreeMap::new();
        for (i, q) in self.source {
            let n = q.len();
            if n < 3 || faces.insert(*i, q).is_some() {
                return Err("Invalid terminal source".into());
            }
            let k = q
                .iter()
                .position(|p| p.0 == self.center)
                .ok_or("Missing terminal point")?;
            for &(id, p) in q {
                if !p.is_finite()
                    || points
                        .insert(id, p)
                        .is_some_and(|x: Vec3| x.to_array() != p.to_array())
                {
                    return Err("Invalid terminal point".into());
                }
            }
            if self.sides.contains(i)
                && q[(k + n - 1) % n].0 == self.neighbor
                && before.replace(q[(k + 1) % n].1).is_some()
            {
                return Err("Ambiguous terminal direction".into());
            }
        }
        if roots.is_empty()
            || owners.len() != roots.len() + 1
            || self.source.len() != owners.len() + 2
            || !owners
                .iter()
                .chain(&self.sides)
                .collect::<BTreeSet<_>>()
                .into_iter()
                .eq(faces.keys())
        {
            return Err("Unbound terminal supports".into());
        }
        let origin = points[&self.center];
        let distance = match slide {
            LegSlide::Percent(_) => {
                slide.distance((before.ok_or("Missing terminal direction")? - origin).len())?
            }
            LegSlide::Absolute(d) => d,
        };
        let step = terminal_slide(distance, profile);
        let child: BTreeMap<_, _> = self.child.iter().copied().collect();
        if child.len() != self.child.len() {
            return Err("Ambiguous terminal locations".into());
        }
        for (root, pair) in roots.iter().zip(owners.windows(2)) {
            let first = faces[&pair[0]];
            let second = faces[&pair[1]];
            let mut shared = first
                .iter()
                .filter(|p| p.0 != self.center && second.iter().any(|q| q.0 == p.0));
            let opposite = shared.next().ok_or("Missing opposite leg")?.1;
            if shared.next().is_some() {
                return Err("Ambiguous opposite leg".into());
            }
            let expected = step.along(opposite - origin)?;
            let actual = *child.get(root).ok_or("Missing terminal location")? - origin;
            if !actual.is_finite() || (expected - actual).len() > 2e-6 {
                return Err("Terminal root does not match the opposite leg".into());
            }
        }
        Ok(())
    }
}
impl Envelope {
    /// Translation along one axis from an envelope center to an absolute target.
    /// Both the displacement and the relative control refer to the unmodified bounds.
    ///
    /// ```
    /// use sculta_core::{spatial::Envelope,math::Vec3};
    /// let a=[Vec3::ZERO, Vec3::X*2.+Vec3::Y];
    /// let e=Envelope::measure(a).unwrap();
    /// let (shift,offset)=e.center_placement(0,1.5).unwrap();
    /// assert_eq!((shift,offset),(Vec3::X*0.5,Vec3::X*0.25));
    /// assert!(e.center_placement(2,1.).is_err());
    /// ```
    pub fn center_placement(&self, axis: usize, target: f64) -> Result<(Vec3, Vec3), String> {
        if axis >= 3 || !target.is_finite() {
            return Err("invalid placement axis or target".into());
        }
        let span = self.size.to_array()[axis];
        if span <= 0. || !span.is_finite() {
            return Err("zero or invalid placement span".into());
        }
        let mut delta = [0.; 3];
        delta[axis] = target - self.center.to_array()[axis];
        let shift = Vec3::from_array(delta);
        let offset = shift / span;
        if !shift.is_finite() || !offset.is_finite() {
            return Err("unrepresentable placement".into());
        }
        Ok((shift, offset))
    }
}

/// Numeric primitive inputs. Dimensions and center use the caller's Y-up frame.
pub enum PrimitiveSize {
    Box(Vec3),
    Sheet(f64, f64),
    Revolution(f64, f64),
    Sphere(f64),
    Torus(f64, f64),
}

impl PrimitiveSize {
    pub fn span(&self) -> Result<Vec3, String> {
        let v = match *self {
            Self::Box(v) => v,
            Self::Sheet(w, d) => Vec3::new(w, 0., d),
            Self::Revolution(r, h) => Vec3::new(2. * r, h, 2. * r),
            Self::Sphere(r) => Vec3::new(2. * r, 2. * r, 2. * r),
            Self::Torus(r, t) if r > t => Vec3::new(2. * (r + t), 2. * t, 2. * (r + t)),
            Self::Torus(..) => return Err("invalid torus radii".into()),
        };
        if !v.is_finite()
            || v.x <= 0.
            || v.z <= 0.
            || (v.y <= 0. && !matches!(self, Self::Sheet(..)))
        {
            return Err("invalid primitive dimensions".into());
        }
        Ok(v)
    }

    /// Keep the original addition order before converting millimetres to metres.
    pub fn sheet_mm(&self, center: Vec3) -> Result<[Vec3; 4], String> {
        let Self::Sheet(w, d) = *self else {
            return Err("expected a sheet".into());
        };
        self.span()?;
        if !center.is_finite() {
            return Err("invalid sheet center".into());
        }
        Ok([(-1., 1.), (1., 1.), (1., -1.), (-1., -1.)].map(|(i, j)| {
            Vec3::new(
                (center.x + i * w / 2.) / 1000.,
                center.y / 1000.,
                (center.z + j * d / 2.) / 1000.,
            )
        }))
    }

    pub fn check_mm(&self, center: Vec3, points: &[Vec3]) -> Result<(), String> {
        let bounds = Envelope::measure(points.iter().copied())?;
        let near = |v: Vec3| v.to_array().iter().all(|x| x.abs() <= 0.02);
        if !near(bounds.center * 1000. - center) || !near(bounds.size * 1000. - self.span()?) {
            return Err("unexpected primitive bounds".into());
        }
        if matches!(self, Self::Sheet(..))
            && (points.len() != 4 || (points[1] - points[0]).cross(points[2] - points[0]).y <= 0.)
        {
            return Err("expected an upward sheet".into());
        }
        Ok(())
    }

    /// Check ordered single-precision cap coordinates after a direct replay.
    pub fn check_sheet_mm(
        &self,
        center: Vec3,
        depth_mm: f64,
        points: &[Vec3],
    ) -> Result<(), String> {
        let top = self.sheet_mm(center)?;
        if !depth_mm.is_finite()
            || depth_mm < 0.
            || points.len() != if depth_mm == 0. { 4 } else { 8 }
        {
            return Err("invalid sheet replay".into());
        }
        for (i, p) in top.iter().enumerate() {
            let mut stored = p.to_array().map(|x| x as f32);
            if points[i].to_array() != stored.map(f64::from) {
                return Err("changed sheet cap".into());
            }
            if depth_mm > 0. {
                stored[1] -= (depth_mm / 1000.) as f32;
                let bottom = points[7 - i];
                let delta = bottom - Vec3::from_array(stored.map(f64::from));
                if !bottom.is_finite()
                    || bottom.y >= points[0].y
                    || delta.to_array().iter().any(|x| x.abs() > 8e-6)
                {
                    return Err("changed sheet extrusion".into());
                }
            }
        }
        Ok(())
    }
}

/// Convert the destination and optional linked source to native Z-up metres.
pub fn primitive_move_mm(center: Vec3, source: Option<Vec3>) -> Vec3 {
    let native = |p: Vec3| Vec3::new(p.x / 1000., -p.z / 1000., p.y / 1000.);
    source.map_or(native(center), |p| native(center) - native(p))
}

/// Face and corner streams follow the assembly order. Point IDs follow first
/// use in the selected faces, including disconnected islands of the same part.
pub struct PartMembership {
    pub faces: Vec<usize>,
    pub points: Vec<usize>,
    pub corners: Vec<bool>,
}

impl PartMembership {
    /// Owners are interned with requested names first. Use a single
    /// requested name when verifying that its point set is independent.
    pub fn collect(
        point_count: usize,
        sizes: &[u32],
        labels: &[u32],
        owners: &[u32],
        selected_count: u32,
        independent: bool,
    ) -> Result<Self, String> {
        if sizes.len() != owners.len() || point_count == 0 || (independent && selected_count != 1) {
            return Err("invalid assembly ownership".into());
        }
        let mut result = Self {
            faces: vec![],
            points: vec![],
            corners: Vec::with_capacity(labels.len()),
        };
        let mut used = vec![0u8; point_count];
        for (face, (&size, &owner)) in sizes.iter().zip(owners).enumerate() {
            let start = result.corners.len();
            let size = size as usize;
            if size < 3 || size > labels.len() - start {
                return Err("invalid assembly face".into());
            }
            let active = owner < selected_count;
            if active {
                result.faces.push(face);
            }
            for &id in &labels[start..start + size] {
                let id = id as usize;
                let state = used.get_mut(id).ok_or("invalid assembly point")?;
                if active && *state & 1 == 0 {
                    result.points.push(id);
                }
                *state |= if active { 1 } else { 2 };
                if independent && *state == 3 {
                    return Err("shared assembly point".into());
                }
                result.corners.push(active);
            }
        }
        if result.corners.len() != labels.len() || result.faces.is_empty() {
            return Err("missing assembly faces".into());
        }
        Ok(result)
    }

    /// Resolve part-local face and corner pairs in request order. Each row
    /// contains the local point, assembly face, assembly point and absolute
    /// loop offset. Distinct slots at a shared point stay distinct.
    pub fn corner_addresses(
        point_count: usize,
        sizes: &[u32],
        labels: &[u32],
        owners: &[u32],
        picks: &[[u32; 2]],
    ) -> Result<Vec<[u32; 4]>, String> {
        if point_count > u32::MAX as usize || labels.len() > u32::MAX as usize {
            return Err("assembly address overflow".into());
        }
        let part = Self::collect(point_count, sizes, labels, owners, 1, true)?;
        let mut local = vec![0u32; point_count];
        for (i, &point) in part.points.iter().enumerate() {
            local[point] = i as u32;
        }
        let mut starts = Vec::with_capacity(sizes.len());
        let mut offset = 0;
        for &size in sizes {
            starts.push(offset);
            offset += size;
        }
        let mut rows = Vec::with_capacity(picks.len());
        for &[face, slot] in picks {
            let &id = part.faces.get(face as usize).ok_or("invalid part face")?;
            if slot >= sizes[id] {
                return Err("invalid face corner".into());
            }
            let address = starts[id] + slot;
            let point = labels[address as usize];
            rows.push([local[point as usize], id as u32, point, address]);
        }
        Ok(rows)
    }
}

/// Compare complete ordered streams before reporting only the requested
/// changes. Repeated edits can return a selected point to its initial position.
pub fn owned_changes(
    before: &[Vec3],
    after: &[Vec3],
    permitted: &[usize],
) -> Result<Vec<usize>, String> {
    if before.len() != after.len() || permitted.is_empty() {
        return Err("invalid assembly stream".into());
    }
    let mut allowed = vec![false; before.len()];
    let mut changed = Vec::new();
    for &id in permitted {
        if id >= allowed.len() || allowed[id] {
            return Err("invalid assembly selection".into());
        }
        allowed[id] = true;
        if before[id] != after[id] {
            changed.push(id);
        }
    }
    for ((a, b), active) in before.iter().zip(after).zip(allowed) {
        if !a.is_finite() || !b.is_finite() || (!active && a != b) {
            return Err("invalid or unowned point change".into());
        }
    }
    Ok(changed)
}

/// Ordered observations for a manual change. A zero initial span has no ratio.
pub fn movement_observations_mm(
    before: &[Vec3],
    after: &[Vec3],
    changes: &[usize],
) -> Result<Vec<Vec3>, String> {
    if before.len() != after.len() || changes.is_empty() {
        return Err("invalid movement observations".into());
    }
    let a = Envelope::measure(before.iter().copied())?.size * 1000.;
    let b = Envelope::measure(after.iter().copied())?.size * 1000.;
    let ratio = |x: f64, y: f64| if x == 0. { -1. } else { y / x };
    let mut rows = vec![
        a,
        b,
        Vec3::new(ratio(a.x, b.x), ratio(a.y, b.y), ratio(a.z, b.z)),
    ];
    for &id in changes {
        if id >= before.len() {
            return Err("unknown changed point".into());
        }
        rows.push((after[id] - before[id]) * 1000.);
    }
    Ok(rows)
}

/// Component-wise tolerances preserve the acceptance cube of the stored
/// channels. A radial cutoff would reject diagonal offsets near its corners.
pub fn within_components(a: &[Vec3], b: &[Vec3], tolerance: f64) -> Result<bool, String> {
    if a.len() != b.len()
        || a.is_empty()
        || tolerance < 0.
        || !tolerance.is_finite()
        || a.iter().chain(b).any(|p| !p.is_finite())
    {
        return Err("invalid coordinate comparison".into());
    }
    Ok(a.iter()
        .zip(b)
        .all(|(&x, &y)| (x - y).to_array().iter().all(|v| v.abs() <= tolerance)))
}

/// Match the decimal replacement and packed positions used by point edits.
pub fn stored_targets_mm(start: &[Vec3], delta_mm: &[Vec3]) -> Result<Vec<[f64; 3]>, String> {
    if start.is_empty() || start.len() != delta_mm.len() {
        return Err("invalid displacement count".into());
    }
    start
        .iter()
        .zip(delta_mm)
        .map(|(&p, &d)| {
            crate::quad_ring::decimal_position(
                p + Vec3::new(d.x / 1000., d.y / 1000., d.z / 1000.),
                6,
            )
        })
        .collect()
}

/// Check a signed change of span along one axis while preserving every
/// transverse coordinate. This does not imply uniform scaling along the axis.
pub fn verify_span_change(
    before: &[Vec3],
    after: &[Vec3],
    axis: usize,
    sign: i8,
    epsilon: f64,
) -> Result<(), String> {
    if axis >= 3
        || !matches!(sign, -1 | 1)
        || before.len() != after.len()
        || !epsilon.is_finite()
        || epsilon < 0.
    {
        return Err("invalid span comparison".into());
    }
    let a = Envelope::measure(before.iter().copied())?;
    let b = Envelope::measure(after.iter().copied())?;
    let change = (b.size - a.size).to_array()[axis];
    if change * sign as f64 <= 0.
        || before.iter().zip(after).any(|(&p, &q)| {
            (q - p)
                .to_array()
                .iter()
                .enumerate()
                .any(|(i, x)| i != axis && x.abs() > epsilon)
        })
    {
        return Err("inconsistent dimension edit".into());
    }
    Ok(())
}

/// Recheck the requested translation in point order, without fitting it to the result.
/// Passing a prior center preserves the coordinates of a parametric primitive,
/// whose sampled bounds need not be centered on its construction origin.
pub fn verify_placement(
    before: &[Vec3],
    after: &[Vec3],
    axis: usize,
    target: f64,
    prior: Option<f64>,
    epsilon: f64,
) -> Result<(), String> {
    let delta = if let Some(origin) = prior {
        if axis >= 3 || !origin.is_finite() || !target.is_finite() {
            return Err("invalid axis translation".into());
        }
        let mut d = [0.; 3];
        d[axis] = target - origin;
        Vec3::from_array(d)
    } else {
        Envelope::measure(before.iter().copied())?
            .center_placement(axis, target)?
            .0
    };
    crate::quad_ring::verify_displacements(
        before,
        after,
        &(0..before.len()).collect::<Vec<_>>(),
        &[delta],
        epsilon,
    )
}

/// A two-layer linear lattice with uniform controls on each X end.
/// Return the X scale about the lower bound and the eight control offsets
/// in X-fastest order. Equal ends give a translation.
pub fn lattice_ends(width: f64, low: f64, high: f64) -> Result<(f64, [Vec3; 8]), String> {
    let scale = 1. + (high - low) / width;
    if !width.is_finite() || width <= 0. || !scale.is_finite() || scale <= 0. {
        return Err("unresolvable lattice width or scale".into());
    }
    Ok((
        scale,
        std::array::from_fn(|i| Vec3::new(if i % 2 == 0 { low } else { high }, 0., 0.)),
    ))
}

/// Ordered point displacements after a checked transform. No nearest-neighbor
/// lookup or rounding. Use the actual stored coordinates as the second input.
pub fn ordered_offsets(before: &[Vec3], after: &[Vec3]) -> Result<Vec<Vec3>, String> {
    if before.len() != after.len() {
        return Err("point count changed".into());
    }
    before
        .iter()
        .zip(after)
        .map(|(&a, &b)| {
            let d = b - a;
            if d.is_finite() {
                Ok(d)
            } else {
                Err("invalid point offset".into())
            }
        })
        .collect()
}

impl Envelope {
    /// Uniform cast of a rectangular box toward its concentric sphere.
    /// All eight corners have the same distance from the center.
    pub fn corner_cast(&self, ratio: f64, factor: f64) -> Result<(f64, f64), String> {
        let radius = self.size.len() * 0.5 * ratio;
        let scale = 1. + factor * (ratio - 1.);
        if self.shortest <= 0.
            || !radius.is_finite()
            || radius <= 0.
            || !scale.is_finite()
            || scale <= 0.
        {
            return Err("invalid box cast".into());
        }
        Ok((radius, scale))
    }

    /// Displace rectangular corners along the unit bisectors of their
    /// three equal-angle faces. Return positive center-relative factors.
    ///
    /// ```
    /// use sculta_core::{spatial::Envelope,math::Vec3};
    /// let e=Envelope::measure([Vec3::ZERO,Vec3::new(1.,2.,4.)]).unwrap();
    /// let s=e.corner_displacement(3f64.sqrt(),0.5).unwrap();
    /// assert_eq!(s,Vec3::new(2.,1.5,1.25));
    /// assert!(e.corner_displacement(-1.,0.).is_err());
    /// ```
    pub fn corner_displacement(&self, strength: f64, mid: f64) -> Result<Vec3, String> {
        let distance = normal_offset(strength, mid)?;
        let span = 2. * distance / 3f64.sqrt();
        let scale = Vec3::from_array(self.size.to_array().map(|s| 1. + span / s));
        if self.shortest <= 0. || !scale.is_finite() || scale.x.min(scale.y).min(scale.z) <= 0. {
            return Err("displacement collapses the box".into());
        }
        Ok(scale)
    }
}

/// Convert a requested span to a scale from the original definition, while
/// checking the change against the last evaluated result.
pub fn resize_ratio(initial: f64, current: f64, target: f64, minimum: f64) -> Result<f64, String> {
    if ![initial, current, target]
        .iter()
        .all(|v| v.is_finite() && *v > 0.)
        || !minimum.is_finite()
        || minimum < 0.
        || (target - current).abs() <= minimum
        || !(target / initial).is_finite()
    {
        return Err("invalid or unobservable resize".into());
    }
    Ok(target / initial)
}

/// Constraints for removing the internal edge of a two-quad cap.
/// Area is measured as the length of the diagonal cross product.
pub struct SeamLimits {
    pub alignment: f64,
    pub min_area: f64,
    pub plane_span: f64,
    pub min_clearance: f64,
    pub max_travel_fraction: f64,
    pub min_travel: f64,
}

/// A replacement expressed in the input's point labels. Only the four
/// corners of the reduced cap have new positions.
pub struct SeamCap {
    pub region: [usize; 8],
    pub corners: [usize; 4],
    pub positions: [[f64; 3]; 4],
    pub polygons: Vec<Vec<usize>>,
    pub travel: f64,
}

impl SeamCap {
    /// Traverse in first-use edge order. Each candidate must own both
    /// adjacent faces and a complete, consistently wound six-quad collar.
    pub fn find(
        points: &[Vec3],
        faces: &[Vec<usize>],
        allowed: &[usize],
        offsets: &[(usize, Vec3)],
        limits: &SeamLimits,
    ) -> Result<Vec<Self>, String> {
        use crate::boundary::{polygon_edges, quad_vector};
        use std::collections::{BTreeSet, HashMap};

        if !(0. ..=1.).contains(&limits.alignment)
            || !(0. ..=1.).contains(&limits.max_travel_fraction)
            || [limits.min_area, limits.min_clearance, limits.min_travel]
                .iter()
                .any(|&v| !v.is_finite() || v <= 0.)
            || !limits.plane_span.is_finite()
            || limits.plane_span < 0.
            || points.iter().any(|p| !p.is_finite())
            || faces.iter().flatten().any(|&i| i >= points.len())
            || allowed.iter().any(|&i| i >= faces.len())
            || offsets
                .iter()
                .any(|(i, p)| *i >= points.len() || !p.is_finite())
        {
            return Err("invalid cap samples or limits".into());
        }
        let field: HashMap<_, _> = offsets.iter().copied().collect();
        if field.len() != offsets.len() {
            return Err("ambiguous point offsets".into());
        }
        let scope: BTreeSet<_> = allowed.iter().copied().collect();
        let topology = polygon_edges(faces.iter().map(Vec::as_slice))?;
        let owners: HashMap<_, _> = topology
            .edges
            .iter()
            .copied()
            .zip(topology.owners.iter())
            .collect();
        let quad = |face: usize, from: usize, to: usize| -> Option<[usize; 4]> {
            let mut ring: [usize; 4] = faces[face].as_slice().try_into().ok()?;
            let start = ring.iter().position(|&id| id == from)?;
            ring.rotate_left(start);
            (ring[1] == to).then_some(ring)
        };
        let mut results = Vec::new();
        for (&[u, v], adjacent) in topology.edges.iter().zip(&topology.owners) {
            let &[left, right] = adjacent.as_slice() else {
                continue;
            };
            if left == right || !scope.contains(&left) || !scope.contains(&right) {
                continue;
            }
            let Some([a, b, x, y]) = quad(left, u, v).or_else(|| quad(left, v, u)) else {
                continue;
            };
            let Some([_, _, z, w]) = quad(right, b, a) else {
                continue;
            };
            let rim = [x, y, a, z, w, b];
            let corners = [x, y, z, w];
            if rim.into_iter().collect::<BTreeSet<_>>().len() != 6
                || !corners.iter().all(|i| field.contains_key(i))
            {
                continue;
            }
            let straight = |i: usize| {
                let p = points[rim[i]];
                let l = points[rim[i - 1]] - p;
                let r = points[rim[(i + 1) % 6]] - p;
                l.dot(r) < -limits.alignment * l.len() * r.len()
            };
            if !straight(2) || !straight(5) {
                continue;
            }
            let area = Vec3::from_array(quad_vector(corners.map(|i| points[i].to_array())));
            let length = area.len();
            if !length.is_finite() || length < limits.min_area {
                continue;
            }
            let n = area / length;
            let plane = corners.map(|i| points[i].dot(n));
            let (low, high) = plane
                .iter()
                .fold((plane[0], plane[0]), |(lo, hi), &p| (lo.min(p), hi.max(p)));
            if high - low > limits.plane_span {
                continue;
            }
            let mut region = [left, right, 0, 0, 0, 0, 0, 0];
            let mut outer = [0; 6];
            let mut next = [0; 6];
            let enclosed = (0..6).all(|i| {
                let (p, q) = (rim[i], rim[(i + 1) % 6]);
                let Some(pair) = owners.get(&[p.min(q), p.max(q)]) else {
                    return false;
                };
                let &[s, t] = pair.as_slice() else {
                    return false;
                };
                let wall = if s == left || s == right { t } else { s };
                if !scope.contains(&wall) || region[..i + 2].contains(&wall) {
                    return false;
                }
                let Some([_, _, near, far]) = quad(wall, q, p) else {
                    return false;
                };
                region[i + 2] = wall;
                outer[i] = near;
                next[i] = far;
                true
            });
            if !enclosed
                || (0..6).any(|i| next[i] != outer[(i + 1) % 6])
                || rim.into_iter().chain(outer).collect::<BTreeSet<_>>().len() != 12
            {
                continue;
            }
            let heights =
                std::array::from_fn::<_, 6, _>(|i| (points[rim[i]] - points[outer[i]]).dot(n));
            if heights.iter().any(|h| {
                !h.is_finite()
                    || h.abs() < limits.min_clearance
                    || h.is_sign_positive() != heights[0].is_sign_positive()
            }) {
                continue;
            }
            let clearance = heights
                .into_iter()
                .map(f64::abs)
                .fold(f64::INFINITY, f64::min);
            let limit = clearance * limits.max_travel_fraction;
            let mut steps = corners.map(|i| field[&i].dot(n));
            steps.sort_by(f64::total_cmp);
            let travel = ((steps[1] + steps[2]) * 0.5).clamp(-limit, limit);
            if !travel.is_finite() || travel.abs() < limits.min_travel {
                continue;
            }
            let positions = corners.map(|i| (points[i] + n * travel).to_array());
            if !positions.iter().flatten().all(|v| v.is_finite()) {
                return Err("unrepresentable cap coordinates".into());
            }
            // Keep the backing hexagon. Each merged pair of side faces
            // terminates at the middle backing vertex with one triangle.
            let mut polygons = vec![corners.to_vec()];
            for i in [0, 3] {
                polygons.push(vec![rim[i + 1], rim[i], outer[i], outer[i + 1]]);
            }
            for i in [1, 4] {
                let j = (i + 2) % 6;
                polygons.push(vec![rim[j], rim[i], outer[i], outer[i + 1]]);
                polygons.push(vec![rim[j], outer[i + 1], outer[j]]);
            }
            results.push(Self {
                region,
                corners,
                positions,
                polygons,
                travel,
            });
        }
        Ok(results)
    }
}

/// Axis-aligned extent of a cloud, centered at the mean of a chosen
/// landmark set. The landmarks need not cover the whole cloud.
pub struct SampleFrame {
    pub center: Vec3,
    pub size: Vec3,
    pub axis: usize,
}

impl SampleFrame {
    /// Report a focus centre and a padded span in the caller's units.
    /// The centre lies on a fixed grid. Round the scalar span in decimal
    /// after applying its independent framing factor, then enforce the floor.
    pub fn report(
        center: [f64; 3],
        span: f64,
        units: f64,
        factor: f64,
        floor: f64,
    ) -> Result<([f64; 3], f64), String> {
        if !span.is_finite() || span < 0. || !factor.is_finite() || factor <= 0.
            || !floor.is_finite() || floor < 0.
        {
            return Err("invalid focus extent".into());
        }
        let point = quantized_landmarks(&[center], units, 1000.)?[0];
        let extent = MotionProfile::rounded(span * factor, 3)?;
        Ok((point, extent.max(floor)))
    }

    /// Report a span in the same display units as its centre, keeping
    /// nearest-grid coordinates distinct from decimal scalar rounding.
    pub fn detail_report(
        center: [f64; 3],
        span: f64,
        units: f64,
        places: usize,
    ) -> Result<([f64; 3], f64), String> {
        if places > 16 || !span.is_finite() || span < 0. {
            return Err("invalid detail report".into());
        }
        let point = quantized_landmarks(&[center], units, 10_f64.powi(places as i32))?[0];
        let width = MotionProfile::rounded(span * units, places)?;
        Ok((point, width))
    }

    /// Fit a detail within its scene. A nested crop must improve on the
    /// parent span before either of its minimum size constraints is applied.
    pub fn detail_span(
        extent: f64,
        scene: f64,
        padding: f64,
        minimum: f64,
        parent: Option<(f64, f64, f64)>,
    ) -> Result<Option<f64>, String> {
        let valid = |v: f64| v.is_finite() && v >= 0.;
        let padded = extent * padding;
        let floor = scene * minimum;
        if ![extent, scene, padding, minimum, padded, floor].into_iter().all(valid) {
            return Err("invalid detail extent".into());
        }
        let mut span = padded.max(floor);
        if let Some((outer, cutoff, fraction)) = parent {
            let bound = outer * cutoff;
            let limit = outer * fraction;
            if ![outer, cutoff, fraction, bound, limit].into_iter().all(valid) {
                return Err("invalid parent extent".into());
            }
            if padded >= bound {
                return Ok(None);
            }
            span = span.max(limit);
        }
        Ok(Some(span))
    }

    /// Return the rounded frame extent only for motion reaching the minimum distance.
    pub fn motion_span(
        delta: Vec3,
        minimum: f64,
        radius: f64,
        factor: f64,
    ) -> Result<Option<f64>, String> {
        if !radius.is_finite() || radius <= 0. || !factor.is_finite() || factor <= 0. {
            return Err("invalid motion frame".into());
        }
        let gap = WitnessGap::measure(Vec3::from_array([0.; 3]), delta, minimum)?;
        if gap.distance < minimum {
            return Ok(None);
        }
        MotionProfile::rounded(radius * factor, 3).map(Some)
    }

    /// Match an earlier frame by centre proximity and relative field of view.
    /// The optional crop is present only when the current view must be reduced.
    pub fn revisit(
        current: [f64; 4],
        previous: [f64; 4],
        fraction: f64,
        maximum: f64,
        padding: f64,
    ) -> Result<(bool, bool, bool, Option<f64>), String> {
        let near = Self::within_span(current, previous, fraction)?;
        let limit = maximum * previous[3];
        let crop = padding * previous[3];
        if ![limit, crop].into_iter().all(|v| v.is_finite() && v >= 0.) {
            return Err("invalid revisit scale".into());
        }
        Ok((
            near,
            near && current[3] <= limit,
            current[3] > previous[3],
            (crop < current[3]).then_some(crop),
        ))
    }

    /// Keep the ordinary witness norm for relative focus comparisons.
    pub fn within_span(
        a: [f64; 4],
        b: [f64; 4],
        fraction: f64,
    ) -> Result<bool, String> {
        if [a[3], b[3], fraction].iter().any(|v| !v.is_finite() || *v < 0.) {
            return Err("invalid relative focus extent".into());
        }
        let center = |[x, y, z, _]: [f64; 4]| Vec3::new(x, y, z);
        let gap = WitnessGap::measure(center(a), center(b), fraction * a[3].min(b[3]))?;
        Ok(gap.within)
    }

    pub fn measure(
        points: &[[f64; 3]],
        landmarks: &[[f64; 3]],
        divisor: f64,
    ) -> Result<Self, String> {
        let bounds = Envelope::measure(points.iter().copied().map(Vec3::from_array))?;
        if landmarks.is_empty() || !divisor.is_finite() || divisor <= 0. {
            return Err("invalid scale or empty landmarks".into());
        }
        let center = centroid(landmarks);
        let size = bounds.size / divisor;
        if !center.is_finite() || !size.is_finite() {
            return Err("unrepresentable local frame".into());
        }
        Ok(Self {
            center,
            size,
            axis: major_extent(bounds),
        })
    }

    /// Stretch around the landmark mean on the longest axis. A relative
    /// change of zero leaves every coordinate unchanged.
    pub fn stretch(&self, points: &mut [[f64; 3]], change: f64) -> Result<(), String> {
        if self.axis >= 3 || !change.is_finite() || change <= -1. {
            return Err("invalid axial stretch".into());
        }
        let origin = self.center.to_array()[self.axis];
        let scaled = |p: &[f64; 3]| p[self.axis] + (p[self.axis] - origin) * change;
        if points.iter().any(|p| !Vec3::from_array(*p).is_finite() || !scaled(p).is_finite()) {
            return Err("unrepresentable stretch".into());
        }
        for p in points {
            p[self.axis] = scaled(p);
        }
        Ok(())
    }
}

/// Normalized intersection volume after expanding each box by half the
/// supplied width on each side. Thin and flat boxes need positive padding.
pub fn padded_overlap(a: Aabb, b: Aabb, width: f64) -> Result<f64, String> {
    if !a.is_valid() || !b.is_valid() || !width.is_finite() || width < 0. {
        return Err("invalid padded bounds".into());
    }
    let volume = |span: Vec3| {
        let v = (span + Vec3::new(width, width, width)).max(Vec3::ZERO);
        v.x * v.y * v.z
    };
    let scale = (volume(a.size()) * volume(b.size())).sqrt();
    let intersection = volume(a.max.min(b.max) - a.min.max(b.min));
    if scale <= 0. || !scale.is_finite() || !intersection.is_finite() {
        return Err("unrepresentable box overlap".into());
    }
    Ok(intersection / scale)
}

/// Representative of an ordered sample set inside an axis-aligned region.
/// Optional labels restrict both the count and the representative. Ties
/// between owners use ascending labels, ties between samples use input order.
pub struct RegionSamples {
    pub count: usize,
    pub nearest: Option<usize>,
    pub owners: Vec<usize>,
}

impl RegionSamples {
    pub fn select(
        points: &[Vec3],
        region: Aabb,
        filter: Option<(&[i32], &[bool])>,
        bias: Option<(Vec3, f64, f64)>,
    ) -> Result<Self, String> {
        if !region.is_valid() || filter.is_some_and(|(tags, _)| tags.len() != points.len()) {
            return Err("invalid sample region or labels".into());
        }
        let center = region.center();
        let target = match bias {
            None => center,
            Some((focus, weight, rest))
                if focus.is_finite() && weight >= 0. && rest >= 0. && weight + rest == 1. =>
            {
                focus * weight + center * rest
            }
            _ => return Err("invalid sample bias".into()),
        };
        let mut counts = std::collections::BTreeMap::new();
        let mut nearest = None;
        let mut count = 0;
        let mut distance = f64::INFINITY;
        for (i, inside) in region_mask(points, &[region], 0.)?.into_iter().enumerate() {
            if !inside {
                continue;
            }
            if let Some((tags, allowed)) = filter {
                let Ok(owner) = usize::try_from(tags[i]) else {
                    continue;
                };
                if !*allowed.get(owner).ok_or("unknown sample owner")? {
                    continue;
                }
                *counts.entry(owner).or_insert(0usize) += 1;
            }
            count += 1;
            let gap = WitnessGap::measure(points[i], target, 0.)?;
            if gap.distance < distance {
                distance = gap.distance;
                nearest = Some(i);
            }
        }
        let mut owners: Vec<_> = counts.keys().copied().collect();
        owners.sort_by_key(|i| std::cmp::Reverse(counts[i]));
        Ok(Self {
            count,
            nearest,
            owners,
        })
    }
}

/// Relative footprint of an axis-aligned rectangular contact. Coordinates of
/// the four seat corners use the two remaining axes in increasing order.
pub struct RectangularSeat {
    pub side: i32,
    pub center: [f64; 2],
    pub size: [f64; 3],
    pub corners: [[f64; 2]; 4],
    pub layout: Vec<[i64; 3]>,
}

impl RectangularSeat {
    pub fn inspect(
        moving: &[[Vec3; 3]],
        support: &[[Vec3; 3]],
        points: &[Vec3],
        epsilon: f64,
        scale: f64,
    ) -> Option<Self> {
        if points.is_empty()
            || !epsilon.is_finite()
            || epsilon < 0.
            || !scale.is_finite()
            || scale <= 0.
        {
            return None;
        }
        let bounds = |tris: &[[Vec3; 3]]| Envelope::measure(tris.iter().flatten().copied()).ok();
        let a = bounds(moving)?;
        let b = bounds(support)?;
        if a.shortest.min(b.shortest) <= epsilon {
            return None;
        }
        let lo = a.bounds.min.to_array();
        let hi = a.bounds.max.to_array();
        let low = b.bounds.min.to_array();
        let high = b.bounds.max.to_array();
        let mut joint = None;
        for i in 0..3 {
            for (sign, x, y) in [(1, lo[i], high[i]), (-1, hi[i], low[i])] {
                if (x - y).abs() <= epsilon && joint.replace((i, sign, x, y)).is_some() {
                    return None;
                }
            }
        }
        let (axis, sign, x, y) = joint?;
        let uv = [[1, 2], [0, 2], [0, 1]][axis];
        // Encode each projected endpoint by its pair of rectangle sides.
        // Two triangles cover a rectangle iff they meet across a diagonal.
        let rectangle = |tris: &[[Vec3; 3]], plane: f64| -> Option<[[f64; 2]; 4]> {
            let mut rows = tris.iter().filter(|tri| {
                tri.iter()
                    .all(|v| (v.to_array()[axis] - plane).abs() <= epsilon)
            });
            let pair = [rows.next()?, rows.next()?];
            if rows.next().is_some() {
                return None;
            }
            let bounds = Envelope::measure(pair.iter().flat_map(|t| t.iter().copied())).ok()?;
            let sides = uv.map(|i| {
                [
                    bounds.bounds.min.to_array()[i],
                    bounds.bounds.max.to_array()[i],
                ]
            });
            if sides.iter().any(|s| s[0] == s[1]) {
                return None;
            }
            let corners = std::array::from_fn::<_, 4, _>(|i| [sides[0][i / 2], sides[1][i % 2]]);
            let mut masks = [0u8; 2];
            for (t, row) in pair.iter().enumerate() {
                for v in *row {
                    let p = uv.map(|i| v.to_array()[i]);
                    masks[t] |= 1 << corners.iter().position(|q| *q == p)?;
                }
                if masks[t].count_ones() != 3 {
                    return None;
                }
            }
            matches!(masks[0] & masks[1], 0b1001 | 0b0110).then_some(corners)
        };
        let seat = rectangle(moving, x)?;
        let face = rectangle(support, y)?;
        if (0..2).any(|i| seat[0][i] < face[0][i] - epsilon || seat[3][i] > face[3][i] + epsilon) {
            return None;
        }
        let mut layout = Vec::with_capacity(points.len());
        let span = a.size.to_array();
        for p in points {
            let q = std::array::from_fn::<_, 3, _>(|i| {
                ((p.to_array()[i] - lo[i]) / span[i] * scale).round_ties_even()
            });
            if q.iter()
                .any(|v| !v.is_finite() || v.abs() >= i64::MAX as f64)
            {
                return None;
            }
            layout.push(q.map(|v| v as i64));
        }
        layout.sort_unstable();
        if layout.windows(2).any(|w| w[0] == w[1]) {
            return None;
        }
        let parent = b.size.to_array();
        let center = uv.map(|i| (lo[i] + hi[i] - low[i] - high[i]) / (2. * parent[i]));
        let size = std::array::from_fn(|i| span[i] / parent[i]);
        let corners = seat.map(|p| std::array::from_fn(|j| (p[j] - low[uv[j]]) / parent[uv[j]]));
        Some(Self {
            side: sign * (axis as i32 + 1),
            center,
            size,
            corners,
            layout,
        })
    }
}

/// First minimum in each directed loop. Ordering uses either stable labels
/// or exact coordinates, never a tolerance or a reversed cycle.
pub fn loop_origins(
    points: &[Vec3],
    ids: Option<&[u64]>,
    sizes: &[u32],
    corners: &[u32],
) -> Result<Vec<usize>, String> {
    if ids.is_some_and(|v| v.len() != points.len()) || points.iter().any(|v| !v.is_finite()) {
        return Err("invalid loop keys".into());
    }
    let mut result = Vec::with_capacity(sizes.len());
    let mut offset = 0;
    for &size in sizes {
        let n = size as usize;
        if n < 3 || n > corners.len() - offset {
            return Err("invalid loop size".into());
        }
        let row = &corners[offset..offset + n];
        let mut first = 0;
        for (i, &id) in row.iter().enumerate() {
            let v = id as usize;
            if v >= points.len() {
                return Err("unknown corner".into());
            }
            let u = row[first] as usize;
            let earlier = match ids {
                Some(labels) => labels[v] < labels[u],
                None => points[v].to_array() < points[u].to_array(),
            };
            if earlier {
                first = i;
            }
        }
        result.push(first);
        offset += n;
    }
    if offset != corners.len() {
        return Err("unclaimed corner".into());
    }
    Ok(result)
}

/// Return the number of displacements strictly above a threshold and the
/// largest length, both measured after converting to reporting units.
pub fn movement_summary(
    pairs: &[[Vec3; 2]],
    units: f64,
    threshold: f64,
) -> Result<(usize, f64), String> {
    if !units.is_finite() || units <= 0. || !threshold.is_finite() || threshold < 0. {
        return Err("invalid measurement units".into());
    }
    let mut count = 0;
    let mut peak = 0f64;
    for &[a, b] in pairs {
        let d = WitnessGap::measure(a, b, 0.)?.distance * units;
        if !d.is_finite() {
            return Err("unrepresentable movement".into());
        }
        count += usize::from(d > threshold);
        peak = peak.max(d);
    }
    Ok((count, peak))
}

/// Ordered polygon streams with dense owner labels. Component labels, when
/// present, belong to the whole assembly, even across a change of ownership.
pub struct ComponentState {
    pub points: Vec<Vec3>,
    pub polygons: Vec<Vec<u32>>,
    pub owners: Vec<usize>,
    pub point_ids: Option<Vec<u64>>,
    pub face_ids: Option<Vec<u64>>,
}

/// Changes to one owner's surviving components. A missing comparison means
/// that the input did not provide stable labels on both sides.
pub struct ComponentChange {
    pub counts: [usize; 2],
    pub same_loops: Option<bool>,
    pub movement: Option<(usize, f64)>,
    pub retired_points: Vec<u64>,
    pub retired_faces: Vec<u64>,
}

#[derive(Default)]
struct LabeledPatch {
    positions: std::collections::BTreeMap<u64, Vec3>,
    loops: Vec<(Option<u64>, Vec<u64>)>,
}

impl ComponentState {
    fn labels(ids: &Option<Vec<u64>>, n: usize) -> Option<std::collections::BTreeSet<u64>> {
        let ids = ids.as_ref().filter(|v| v.len() == n)?;
        let unique: std::collections::BTreeSet<_> = ids.iter().copied().collect();
        (unique.len() == n).then_some(unique)
    }

    fn patches(
        &self,
        count: usize,
        points: bool,
        faces: bool,
    ) -> Result<Vec<LabeledPatch>, String> {
        if self.polygons.len() != self.owners.len() {
            return Err("Missing polygon owner".into());
        }
        let sizes = self
            .polygons
            .iter()
            .map(|p| u32::try_from(p.len()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| "Polygon too large")?;
        let corners = self.polygons.iter().flatten().copied().collect::<Vec<_>>();
        let ids = self.point_ids.as_deref().filter(|_| points);
        let labels = self.face_ids.as_deref().filter(|_| faces);
        let starts = loop_origins(&self.points, ids, &sizes, &corners)?;
        let mut patches = Vec::new();
        patches.resize_with(count, LabeledPatch::default);
        for (i, start) in starts.into_iter().enumerate() {
            let Some(patch) = patches.get_mut(self.owners[i]) else {
                continue;
            };
            let row = &self.polygons[i];
            let mut keys = Vec::with_capacity(row.len());
            for &v in row {
                let key = ids.map_or(v as u64, |values| values[v as usize]);
                patch.positions.insert(key, self.points[v as usize]);
                keys.push(key);
            }
            keys.rotate_left(start);
            patch.loops.push((labels.map(|values| values[i]), keys));
        }
        for patch in &mut patches {
            patch.loops.sort_unstable();
        }
        Ok(patches)
    }

    /// Compare owners 0..count. Loop rotation and row order are immaterial.
    /// Winding and the binding between each face ID and its cycle matter.
    pub fn changes(
        &self,
        next: &Self,
        count: usize,
        units: f64,
        threshold: f64,
    ) -> Result<Vec<ComponentChange>, String> {
        let live_points = Self::labels(&next.point_ids, next.points.len());
        let live_faces = Self::labels(&next.face_ids, next.polygons.len());
        let points =
            live_points.is_some() && Self::labels(&self.point_ids, self.points.len()).is_some();
        let faces =
            live_faces.is_some() && Self::labels(&self.face_ids, self.polygons.len()).is_some();
        let before = self.patches(count, points, faces)?;
        let after = next.patches(count, points, faces)?;
        let mut changes = Vec::with_capacity(count);
        for (a, b) in before.into_iter().zip(after) {
            let mut retired_points = Vec::new();
            let mut retired_faces = Vec::new();
            let mut pairs = Vec::new();
            if let Some(live) = live_points.as_ref().filter(|_| points) {
                for (&id, &p) in &a.positions {
                    if let Some(&q) = b.positions.get(&id) {
                        pairs.push([p, q]);
                    } else if !live.contains(&id) {
                        retired_points.push(id);
                    }
                }
            }
            if let Some(live) = live_faces.as_ref().filter(|_| faces) {
                retired_faces.extend(
                    a.loops
                        .iter()
                        .filter_map(|(id, _)| id.filter(|v| !live.contains(v))),
                );
            }
            changes.push(ComponentChange {
                counts: [a.loops.len(), b.loops.len()],
                same_loops: points.then(|| a.loops == b.loops),
                movement: (!pairs.is_empty())
                    .then(|| movement_summary(&pairs, units, threshold))
                    .transpose()?,
                retired_points,
                retired_faces,
            });
        }
        Ok(changes)
    }
}

/// Measurements for two ordered rectangular solids in face contact.
pub struct FlushResize {
    pub prior: f64,
    pub width: f64,
    pub travel: f64,
    pub anchor: Vec3,
    pub area: f64,
    pub plane_z: f64,
    pub error: f64,
}

impl FlushResize {
    /// Verify a change along X about the lower X bound. A second solid
    /// follows a fractional anchor on the positive Z face without scaling.
    pub fn check(
        host: &crate::PolyMesh,
        child: &crate::PolyMesh,
        host_after: &[Vec3],
        child_after: &[Vec3],
        fraction: Vec3,
        requested: f64,
        tolerance: f64,
    ) -> Result<Self, String> {
        if fraction.z != 1.
            || !fraction.is_finite()
            || requested <= 0.
            || !requested.is_finite()
            || !tolerance.is_finite()
            || tolerance < 0.
        {
            return Err("invalid size or attachment".into());
        }
        let bounds = |base: &crate::PolyMesh, points: &[Vec3]| {
            let mut shape = base.clone();
            shape.verts = points.to_vec();
            crate::box_grid::box_panels(&shape)?;
            Envelope::measure(points.iter().copied())
        };
        let contact = |a: &[Vec3], b: &[Vec3]| -> Result<_, String> {
            let slab = bounds(host, a)?;
            let mount = bounds(child, b)?;
            let low = slab.bounds.min;
            let high = slab.bounds.max;
            let p = low
                + Vec3::new(
                    fraction.x * slab.size.x,
                    fraction.y * slab.size.y,
                    slab.size.z,
                );
            let u = mount.bounds.min;
            let v = mount.bounds.max;
            if high.z != u.z
                || u.x < low.x
                || u.y < low.y
                || v.x > high.x
                || v.y > high.y
                || !(u.x < p.x && p.x < v.x && u.y < p.y && p.y < v.y)
            {
                return Err("missing face contact around anchor".into());
            }
            Ok((slab, mount, p))
        };
        let (initial, _, _) = contact(&host.verts, &child.verts)?;
        let (result, mount, anchor) = contact(host_after, child_after)?;
        let prior = initial.size.x;
        let width = result.size.x;
        let change = width - prior;
        let left = initial.bounds.min.x;
        let mut error = (width - requested).abs();
        for (&p, &q) in host.verts.iter().zip(host_after) {
            if p.y != q.y || p.z != q.z || (p.x == left && p.x != q.x) {
                return Err("fixed side or transverse coordinate changed".into());
            }
            if p.x != left {
                error = error.max((q.x - left - width).abs());
            }
        }
        let mut sum = 0.;
        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        for (&p, &q) in child.verts.iter().zip(child_after) {
            if p.y != q.y || p.z != q.z {
                return Err("unexpected transverse movement".into());
            }
            let dx = q.x - p.x;
            error = error.max((dx - fraction.x * change).abs());
            low = low.min(dx);
            high = high.max(dx);
            sum += dx;
        }
        error = error.max(high - low);
        if error > tolerance || change.abs() <= tolerance {
            return Err("invalid resize or attachment drift".into());
        }
        Ok(Self {
            prior,
            width,
            travel: sum / child_after.len() as f64,
            anchor,
            plane_z: mount.bounds.min.z,
            area: mount.size.x * mount.size.y,
            error,
        })
    }
}

/// Signed distances on the four rails of an inset, extruded quadrilateral.
pub struct RecessChange {
    pub walls: [usize; 4],
    pub prior: [f64; 4],
    pub heights: [f64; 4],
    pub levels: [f64; 4],
    pub error: f64,
}

impl RecessChange {
    /// The four rim faces immediately precede the cap. The four side faces
    /// are last, in arbitrary order. All distances use the input point units.
    pub fn check(
        mesh: &crate::PolyMesh,
        after: &[Vec3],
        cap: usize,
        inset: f64,
        from: f64,
        to: f64,
        tolerance: f64,
    ) -> Result<Self, String> {
        let n = mesh.faces.len();
        if cap < 4
            || cap >= n.saturating_sub(4)
            || !(0. < from && from < -inset && 0. < to && to < -inset)
            || ![inset, from, to, tolerance].iter().all(|v| v.is_finite())
            || tolerance < 0.
        {
            return Err("invalid recessed cap".into());
        }
        let quad = |i: usize| -> Result<[usize; 4], String> {
            mesh.faces[i]
                .verts
                .as_slice()
                .try_into()
                .map_err(|_| "expected a quad".into())
        };
        let top = quad(cap)?;
        let mut outer = [0; 4];
        let mut base = [0; 4];
        for i in 0..4 {
            let ring = quad(cap - 4 + i)?;
            outer[i] = ring[0];
            base[i] = ring[3];
        }
        let mut unique = std::collections::HashSet::new();
        if outer
            .iter()
            .chain(&base)
            .chain(&top)
            .any(|&v| v >= mesh.verts.len() || !unique.insert(v))
        {
            return Err("ambiguous cap vertices".into());
        }
        for f in mesh.faces[..cap - 4]
            .iter()
            .chain(&mesh.faces[cap + 1..n - 4])
        {
            if f.verts
                .iter()
                .any(|id| base.contains(id) || top.contains(id))
            {
                return Err("shared cap vertices".into());
            }
        }
        owned_changes(&mesh.verts, after, &top)?;
        let area = Vec3::from_array(crate::boundary::polygon_vector(
            outer.map(|v| mesh.verts[v].to_array()).into_iter(),
            true,
        ));
        let magnitude = area.len();
        if !magnitude.is_finite() || magnitude <= 1e-12 {
            return Err("degenerate rim".into());
        }
        let axis = area * (1. / magnitude);
        let origin = mesh.verts[outer[0]];
        let level = |p: Vec3| (p - origin).dot(axis);
        let mut result = Self {
            walls: [0; 4],
            prior: [0.; 4],
            heights: [0.; 4],
            levels: [0.; 4],
            error: 0.,
        };
        for i in 0..4 {
            let j = (i + 1) % 4;
            if quad(cap - 4 + i)? != [outer[i], outer[j], base[j], base[i]] {
                return Err("broken inset loop".into());
            }
            result.walls[i] = (n - 4..n)
                .find(|&k| mesh.faces[k].verts.as_slice() == [base[i], base[j], top[j], top[i]])
                .ok_or("missing side face")?;
            let foot = mesh.verts[base[i]];
            let a = mesh.verts[top[i]];
            let b = after[top[i]];
            let v = a - foot;
            let w = b - foot;
            let step = to - from;
            for e in [
                level(mesh.verts[outer[i]]),
                level(foot) - inset,
                level(a) - (inset + from),
                level(b) - (inset + to),
                (v - axis * from).len(),
                (w - axis * to).len(),
                (w - v - axis * step).len(),
            ] {
                if !e.is_finite() || e.abs() > tolerance {
                    return Err("off-axis cap displacement".into());
                }
                result.error = result.error.max(e.abs());
            }
            result.prior[i] = v.dot(axis);
            result.heights[i] = w.dot(axis);
            result.levels[i] = level(b);
            if (w - v).dot(axis) * step.signum() <= tolerance
                || level(a).max(level(b)) >= -tolerance
                || result.prior[i].min(result.heights[i]) <= tolerance
            {
                return Err("cap left the recess or did not move".into());
            }
        }
        Ok(result)
    }
}

/// Signed travel along a unit normal at full intensity.
pub fn normal_offset(strength: f64, mid: f64) -> Result<f64, String> {
    let distance = (1. - mid) * strength;
    if !distance.is_finite() {
        return Err("invalid normal displacement".into());
    }
    Ok(distance)
}

/// Sum unit face normals in mesh order for an outward displacement.
/// Every selected face must have positive travel. Leave normalization to
/// the extrusion operator so the direction is rounded only once.
pub fn outward_face_sum(mesh: &PolyMesh, sorted_faces: &[usize]) -> Option<Vec3> {
    if *sorted_faces.last()? >= mesh.faces.len()
        || sorted_faces.windows(2).any(|p| p[0] >= p[1])
    {
        return None;
    }
    let normals: Vec<_> = sorted_faces.iter().map(|&id| mesh.face_normal(id)).collect();
    let mut axis = Vec3::ZERO;
    for &normal in &normals {
        axis += normal;
    }
    normals.iter().all(|n| axis.dot(*n) > 0.).then_some(axis)
}

/// Invert full-intensity travel. At a neutral sample the strength is indeterminate.
pub fn normal_strength(distance: f64, mid: f64) -> Result<f64, String> {
    let gain = normal_offset(1., mid)?;
    if gain == 0. || !(distance / gain).is_finite() {
        return Err("invalid normal displacement gain".into());
    }
    Ok(distance / gain)
}

/// A checked cap of an axis-aligned rectangular solid.
pub struct BoxPanel {
    pub face: usize,
    pub axis: usize,
    pub upper: bool,
    pub points: [Vec3; 4],
}

impl BoxPanel {
    /// Resolve a complete ordered point selection. For a whole-box
    /// projection the positive X face is the fixed panel.
    pub fn resolve(
        mesh: &crate::mesh::PolyMesh,
        ids: &[usize],
        opposite: bool,
    ) -> Result<Self, String> {
        let labels = crate::box_grid::box_panels(mesh)?;
        let key = if opposite && ids.iter().copied().eq(0..8) {
            (0, 1)
        } else {
            let i = mesh
                .faces
                .iter()
                .position(|f| {
                    let mut v = f.verts.to_vec();
                    v.sort_unstable();
                    v == ids
                })
                .ok_or("select one complete box panel in vertex order")?;
            let (axis, side) = labels[i];
            (axis, if opposite { 1 - side } else { side })
        };
        let face = labels
            .iter()
            .position(|&k| k == key)
            .ok_or("missing box panel")?;
        Ok(Self {
            face,
            axis: key.0,
            upper: key.1 == 1,
            points: std::array::from_fn(|i| mesh.verts[mesh.faces[face].verts[i]]),
        })
    }

    /// Recover triangle corner addresses and certify the directed perimeter.
    pub fn triangle_corners(&self, draw: [Vec3; 6]) -> Result<Vec<usize>, String> {
        let ids = draw
            .iter()
            .map(|p| {
                self.points
                    .iter()
                    .position(|q| q == p)
                    .ok_or("unknown panel sample")
            })
            .collect::<Result<Vec<_>, _>>()?;
        // Draw buffers may have an opposite front-face convention. Preserve
        // their exact corner order, accepting only a consistent reversal.
        if crate::boundary::quad_split_sides(&ids).is_err() {
            let mut reversed = ids.clone();
            for row in reversed.chunks_exact_mut(3) {
                row.reverse()
            }
            crate::boundary::quad_split_sides(&reversed)?;
        }
        Ok(ids)
    }

    /// Require nearest samples on the fixed plane, with both transverse
    /// coordinates unchanged. Only the opposite four vertices may move.
    pub fn projection_offsets(
        &self,
        points: &[Vec3],
        nearest: &[Vec3],
        ids: &[usize],
        strength: f64,
    ) -> Result<Vec<Vec3>, String> {
        if self.axis >= 3 || points.len() != 8 || !strength.is_finite() {
            return Err("invalid box projection".into());
        }
        let delta = ordered_offsets(points, nearest)?;
        if delta.iter().filter(|&&d| d != Vec3::ZERO).count() != 4
            || nearest.iter().zip(&delta).any(|(p, d)| {
                p.to_array()[self.axis] != self.points[0].to_array()[self.axis]
                    || d.to_array()
                        .into_iter()
                        .enumerate()
                        .any(|(k, x)| k != self.axis && x != 0.)
            })
        {
            return Err("projection did not reach the opposite panel".into());
        }
        ids.iter()
            .map(|&i| {
                delta
                    .get(i)
                    .map(|&d| d * strength)
                    .ok_or_else(|| "unknown projected point".into())
            })
            .collect()
    }
}

/// Validate a one-sided axial pulse on the low X face of a box. Re-evaluate
/// active Y displacements at stored precision when requested.
pub fn box_pulse(
    points: &[Vec3],
    offsets: &[Vec3],
    start: f64,
    height: f64,
    precision: Option<usize>,
) -> Result<Vec<Vec3>, String> {
    if points.len() != 8
        || offsets.len() != 8
        || !height.is_finite()
        || height == 0.
        || !start.is_finite()
    {
        return Err("invalid pulse samples".into());
    }
    let mut level = None;
    let mut count = 0;
    let mut out = offsets.to_vec();
    for (&p, d) in points.iter().zip(&mut out) {
        if !p.is_finite() || !d.is_finite() || d.x != 0. || d.z != 0. {
            return Err("invalid pulse direction".into());
        }
        if p.x != start {
            if *d != Vec3::ZERO {
                return Err("pulse moved a stationary corner".into());
            }
            continue;
        }
        let fraction = d.y / height;
        if *level.get_or_insert(d.y) != d.y || !(fraction > 0. && fraction <= 1.) {
            return Err("invalid pulse amplitude".into());
        }
        count += 1;
        if let Some(decimals) = precision {
            d.y = crate::quad_ring::stored_displacement(p, p + *d, decimals, 1e-6)?.y;
            if d.y * height <= 0. {
                return Err("pulse lost at storage precision".into());
            }
        }
    }
    if count != 4 {
        return Err("expected four active pulse corners".into());
    }
    Ok(out)
}

/// Apply scale and offset in order, then round before testing the ceiling.
/// None denotes the ceiling itself, including equality.
pub fn measured_step(
    value: f64,
    scale: f64,
    offset: f64,
    places: usize,
    ceiling: Option<f64>,
) -> Result<Option<f64>, String> {
    let result = MotionProfile::rounded(value * scale + offset, places)?;
    if let Some(cap) = ceiling {
        if !cap.is_finite() {
            return Err("invalid step ceiling".into());
        }
        if result >= cap {
            return Ok(None);
        }
    }
    Ok(Some(result))
}

/// Separable scaling about a common pivot with opposite fractional changes on two axes.
pub fn paired_stretch(factor: f64) -> Result<[f64; 2], String> {
    if !factor.is_finite() || factor.abs() >= 1. {
        return Err("invalid opposing stretch".into());
    }
    Ok([1. + factor, 1. - factor])
}

/// Certify ordered stored coordinates against the pre-storage mesh. A
/// fixed row or explicitly protected component must survive bit-for-value.
/// The return value counts vertices that actually moved.
pub fn check_stored_rows(
    before: &[Vec3],
    expected: &[Vec3],
    stored: &[Vec3],
    keep_equal: bool,
    fixed: [bool; 3],
) -> Result<usize, String> {
    if before.len() != expected.len() || before.len() != stored.len() {
        return Err("stored row count changed".into());
    }
    let mut moved = 0;
    for ((&a, &b), &c) in before.iter().zip(expected).zip(stored) {
        if !a.is_finite() || !b.is_finite() || !c.is_finite() {
            return Err("invalid stored point".into());
        }
        if a != c {
            moved += 1
        }
        for (i, ((x, y), z)) in a
            .to_array()
            .into_iter()
            .zip(b.to_array())
            .zip(c.to_array())
            .enumerate()
        {
            if (fixed[i] || a == b || (keep_equal && x == y)) && x != z {
                return Err("storage changed a protected component".into());
            }
        }
    }
    Ok(moved)
}

/// Verify a stored affine deformation around the original center or low X plane.
pub fn check_bound_scale(
    before: &[Vec3],
    stored: &[Vec3],
    scale: Vec3,
    stretch: Option<f64>,
    epsilon: f64,
) -> Result<(), String> {
    let bounds = Envelope::measure(before.iter().copied())?;
    let (pivot, factors) = if let Some(extension) = stretch {
        let minimum = bounds.bounds.min.x;
        if before
            .iter()
            .zip(stored)
            .any(|(a, b)| a.x == minimum && a != b)
        {
            return Err("lost fixed lattice plane".into());
        }
        let (factor, _) = lattice_ends(bounds.size.x, 0., extension)?;
        (bounds.bounds.min, Vec3::new(factor, 1., 1.))
    } else {
        (bounds.center, scale)
    };
    let offsets = crate::quad_ring::scale_displacements(
        before,
        Some(pivot),
        [Vec3::X, Vec3::Y, Vec3::Z],
        factors,
    )?;
    crate::quad_ring::verify_displacements(
        before,
        stored,
        &(0..before.len()).collect::<Vec<_>>(),
        &offsets,
        epsilon,
    )
}

/// Dissolve a shared seam on the boundary of a two-cell rectangular grid.
/// All input edges must join consecutive samples on one coordinate axis.
/// This is a stricter domain than PolyMesh::planar_quad_join.
pub fn two_cell_join(
    mesh: &crate::mesh::PolyMesh,
    faces: [usize; 2],
    limit: f64,
) -> Result<crate::boundary::QuadJoin, String> {
    use std::collections::BTreeSet;
    if mesh.faces.len() != 10 || mesh.verts.len() != 12 || mesh.verts.iter().any(|v| !v.is_finite())
    {
        return Err("expected two rectangular cells".into());
    }
    let grid: [Vec<_>; 3] = std::array::from_fn(|i| {
        let mut column: Vec<_> = mesh.verts.iter().map(|p| p.to_array()[i]).collect();
        column.sort_by(f64::total_cmp);
        column.dedup();
        column
    });
    let mut counts = grid.each_ref().map(Vec::len);
    counts.sort_unstable();
    let mut keys = BTreeSet::new();
    if counts != [2, 2, 3] {
        return Err("unexpected grid dimensions".into());
    }
    let mut coords = Vec::<[usize; 3]>::new();
    for p in &mesh.verts {
        let mut cell = [0; 3];
        for i in 0..3 {
            cell[i] = grid[i]
                .iter()
                .position(|&x| x == p.to_array()[i])
                .ok_or("missing coordinate")?;
        }
        if !keys.insert(cell) {
            return Err("duplicate grid vertex".into());
        }
        coords.push(cell);
    }
    let mut panels = BTreeSet::new();
    let exterior = |ids: &[usize]| {
        (0..3).any(|axis| {
            let x = coords[ids[0]][axis];
            (x == 0 || x + 1 == grid[axis].len()) && ids.iter().all(|&id| coords[id][axis] == x)
        })
    };
    for face in &mesh.faces {
        let ids = &face.verts;
        let mut key = ids.to_vec();
        key.sort_unstable();
        key.dedup();
        if ids.len() != 4 || key.len() != 4 || key[3] >= 12 || !panels.insert(key) || !exterior(ids)
        {
            return Err("invalid exterior grid panel".into());
        }
        for j in 0..4 {
            let (a, b) = (coords[ids[j]], coords[ids[(j + 1) % 4]]);
            if (0..3).map(|k| a[k].abs_diff(b[k])).sum::<usize>() != 1 {
                return Err("grid edge skips a station".into());
            }
        }
    }
    let plan = mesh.planar_quad_join(faces, limit)?;
    if !exterior(&plan.vertices) {
        return Err("join crosses a grid corner".into());
    }
    Ok(plan)
}

/// Select the native diagonal through a single reflex corner (no limit)
/// or across an acute fold above the supplied limit in radians.
/// Coordinates are in metres. Only the latter returns an angle.
///
/// ```
/// use sculta_core::spatial::connect_quad;
/// let q=[[0.,0.,0.],[2.,0.,0.],[0.5,0.5,0.],[0.,2.,0.]];
/// let (children,angle)=connect_quad(q,None).unwrap();
/// assert!(children.iter().all(|t|t.contains(&2)) && angle.is_none());
/// assert!(connect_quad(q,Some(0.1)).is_err());
/// let saddle=[[0.,0.,0.],[1.,0.,0.1],[1.,1.,0.],[0.,1.,0.1]];
/// let (children,_) = connect_quad(saddle,Some(0.05)).unwrap();
/// assert_eq!(children, [[1,2,0],[0,2,3]]);
/// ```
pub fn connect_quad(
    q: [[f64; 3]; 4],
    limit: Option<f64>,
) -> Result<([[usize; 3]; 2], Option<f64>), String> {
    use crate::boundary::{CornerTriangulator, PolygonFrame, quad_fold};
    let pair = CornerTriangulator::default()
        .ordered_triangles(&q, limit.is_none())?
        .as_slice()
        .try_into()
        .map_err(|_| "missing quad split")?;
    let (diagonal, angle) = quad_fold(&q, pair)?;
    if let Some(minimum) = limit {
        if !(minimum > 0. && angle > minimum && angle < std::f64::consts::FRAC_PI_2) {
            return Err("expected an acute fold above the requested limit".into());
        }
        return Ok((pair, Some(angle)));
    }
    let n = quad_direction(q, 1e-12)?;
    let v = q.map(Vec3::from_array);
    if v.iter().any(|&p| (p - v[0]).dot(n).abs() > 1e-6) {
        return Err("expected a planar reflex quad".into());
    }
    let turns = [0, 1, 2, 3].map(|i| (v[i] - v[(i + 3) % 4]).cross(v[(i + 1) % 4] - v[i]).dot(n));
    if turns.iter().filter(|&&a| a > 0.).count() != 3 || !diagonal.iter().any(|&i| turns[i] < 0.) {
        return Err("expected a diagonal through the only reflex vertex".into());
    }
    for tri in pair {
        let points = tri.map(|i| q[i]);
        let mut frame = PolygonFrame::measure(&points, true, 1e-14)?;
        frame.normal = n;
        if frame.minimum_turn(&points, 0.00025) <= 0.02 {
            return Err("poor triangle at reflex corner".into());
        }
    }
    Ok((pair, None))
}

/// Check the two directed triangles of every ordered quad against its
/// source direction, allowing a different coordinate precision after packing.
pub fn flat_quad_samples(
    source: &[[[f64; 3]; 4]],
    stored: &[[[f64; 3]; 4]],
    triangles: &[[u32; 3]],
    tolerance: f64,
) -> Result<(Vec<usize>, Vec<[f64; 3]>, Vec<[f64; 3]>), String> {
    use crate::boundary::{quad_split_sides, triangle_owners};
    if source.is_empty()
        || source.len() != stored.len()
        || !tolerance.is_finite()
        || !(0.0..1.0).contains(&tolerance)
    {
        return Err("invalid panel comparison".into());
    }
    let owners = triangle_owners(&vec![4; source.len()], source.len() * 4, triangles)?;
    let mut before = Vec::with_capacity(source.len());
    let mut after = Vec::with_capacity(triangles.len());
    for (i, pair) in triangles.chunks_exact(2).enumerate() {
        if owners[2 * i..2 * i + 2] != [i, i] {
            return Err("unexpected triangle order".into());
        }
        let corners = pair
            .iter()
            .flatten()
            .map(|&j| j as usize % 4)
            .collect::<Vec<_>>();
        quad_split_sides(&corners)?;
        let n = ring_unit(&source[i])?.to_array();
        before.push(n);
        for tri in pair {
            let m = ring_unit(&tri.map(|j| stored[i][j as usize % 4]))?.to_array();
            if n.into_iter().zip(m).any(|(x, y)| (x - y).abs() > tolerance) {
                return Err("panel direction changed after triangulation".into());
            }
            after.push(m);
        }
    }
    Ok((owners, before, after))
}

/// Choose a strict interior reference point in a measured bounding box.
pub fn interior_center(points: &[Vec3], candidate: Option<Vec3>) -> Result<Vec3, String> {
    let bounds = Envelope::measure(points.iter().copied())?;
    let p = candidate.unwrap_or(bounds.center);
    if !(0..3).all(|i| {
        bounds.bounds.min.to_array()[i] < p.to_array()[i]
            && p.to_array()[i] < bounds.bounds.max.to_array()[i]
    }) {
        return Err("reference point must be strictly inside the bounds".into());
    }
    Ok(p)
}

/// Match ordered landmarks to a rigid component. An initial whole-mesh
/// translation is constrained to an X displacement within a fraction of its span.
/// Require multiple vertex-connected components in either case.
pub fn component_landmarks(
    mesh: &crate::mesh::PolyMesh,
    landmarks: &[Vec3],
    delta: Vec3,
    whole: bool,
) -> Result<Vec<usize>, String> {
    let groups = crate::boundary::vertex_face_groups(
        mesh.verts.len(),
        mesh.faces.iter().map(|f| f.verts.as_slice()),
    )?;
    if groups.len() < 2 || !delta.is_finite() || landmarks.is_empty() {
        return Err("invalid component selection".into());
    }
    let matches = |ids: &[usize]| {
        ids.iter()
            .map(|&i| mesh.verts[i])
            .eq(landmarks.iter().copied())
    };
    if whole {
        let width = Envelope::measure(mesh.verts.iter().copied())?.size.x;
        let ids: Vec<_> = (0..mesh.verts.len()).collect();
        if delta.y != 0.
            || delta.z != 0.
            || delta.x == 0.
            || delta.x.abs() > 0.05 * width
            || !matches(&ids)
        {
            return Err("invalid initial translation".into());
        }
        return Ok(ids);
    }
    if delta.len() < 1e-5 || delta.to_array().iter().any(|d| d.abs() > 10.) {
        return Err("invalid component offset".into());
    }
    let mut matched = None;
    for group in groups {
        let mut ids: Vec<usize> = group
            .iter()
            .flat_map(|&f| mesh.faces[f].verts.iter().copied())
            .collect();
        ids.sort_unstable();
        ids.dedup();
        if matches(&ids) && matched.replace(ids).is_some() {
            return Err("ambiguous component landmarks".into());
        }
    }
    matched.ok_or_else(|| "expected a complete ordered component".into())
}

/// Check a stored component translation, including untouched points.
pub fn check_component_shift(
    points: &[Vec3],
    stored: &[Vec3],
    ids: &[usize],
    delta: Vec3,
    tolerance: f64,
) -> Result<(), String> {
    crate::quad_ring::verify_displacements(points, stored, ids, &[delta], tolerance)?;
    let mut keys = std::collections::BTreeSet::new();
    if stored
        .iter()
        .any(|p| !keys.insert(p.to_array().map(|v| if v == 0. { 0 } else { v.to_bits() })))
    {
        return Err("translation merged two point positions".into());
    }
    Ok(())
}

/// Validate directions for a heterogeneous stream of flat polygon corners.
/// Unlike a packed f32 comparison this retains the precision of the measured plane.
pub fn flat_loop_samples(
    rings: &[Vec<[f64; 3]>],
    samples: &[[f64; 3]],
    tolerance: f64,
) -> Result<(), String> {
    if rings.is_empty()
        || rings.iter().any(|r| r.len() < 3)
        || rings.iter().map(Vec::len).sum::<usize>() != samples.len()
        || !(0.0..1.0).contains(&tolerance)
    {
        return Err("invalid flat sample layout".into());
    }
    let mut at = 0;
    for ring in rings {
        let dir = ring_unit(ring)?.to_array();
        for row in &samples[at..at + ring.len()] {
            if row
                .iter()
                .zip(dir)
                .any(|(&n, x)| !n.is_finite() || (n - x).abs() > tolerance)
            {
                return Err("corner differs from flat direction".into());
            }
        }
        at += ring.len();
    }
    Ok(())
}

/// Verify smooth normals on one split quad. Construct just the local
/// fan so that no unrelated adjacent face enters the diagonal average.
/// Input triangles address the four corners in source winding.
pub fn split_fan_samples(
    q: [[f64; 3]; 4],
    pair: [[usize; 3]; 2],
    samples: [[f64; 3]; 6],
    tolerance: f64,
) -> Result<(), String> {
    crate::boundary::quad_split_sides(pair.as_flattened())?;
    if !(0.0..1.0).contains(&tolerance) {
        return Err("invalid sample tolerance".into());
    }
    let n = ring_unit(&q)?;
    let mut patch = crate::mesh::PolyMesh::new();
    patch.smooth_angle_deg = Some(180.);
    patch.weighted_normals = true;
    patch.verts = q.map(Vec3::from_array).to_vec();
    for tri in pair {
        let ring = tri.map(|i| q[i]);
        if ring_unit(&ring)?.dot(n) <= 0. {
            return Err("split triangle reversed".into());
        }
        patch.add_face(tri.to_vec(), 0, None);
    }
    let (normals, _) = patch.compute_corner_normals_flat();
    if normals.len() != 6
        || normals.iter().zip(samples).any(|(n, row)| {
            n.to_array()
                .into_iter()
                .zip(row)
                .any(|(a, b)| !a.is_finite() || !b.is_finite() || (a - b).abs() > tolerance)
        })
    {
        return Err("split samples differ from the isolated fan".into());
    }
    Ok(())
}

/// Find the two opposite exact midpoint stations of a six-corner panel.
/// A supplied chart must agree at the stations and span a nondegenerate
/// parallelogram on the four remaining corners.
///
/// ```
/// use sculta_core::spatial::half_stations;
/// let mut uv=[[0.,0.],[1.,0.],[2.,0.],[2.,1.],[1.,1.],[0.,1.]];
/// let points=uv.map(|[x,y]|[x,y,0.]);
/// assert_eq!(half_stations(points,Some(uv)).unwrap(),Some([1,4]));
/// uv[4][0]+=1e-10;
/// assert!(half_stations(points,Some(uv)).is_err());
/// ```
pub fn half_stations(
    points: [[f64; 3]; 6],
    chart: Option<[[f64; 2]; 6]>,
) -> Result<Option<[usize; 2]>, String> {
    if points.iter().flatten().any(|x| !x.is_finite()) {
        return Err("invalid panel".into());
    }
    let q = points.map(Vec3::from_array);
    let mid: Vec<_> = (0..6)
        .filter(|&i| q[i] * 2. == q[(i + 5) % 6] + q[(i + 1) % 6])
        .collect();
    if mid.len() != 2 || mid[1] != mid[0] + 3 {
        if chart.is_none() {
            return Ok(None);
        }
        return Err("expected opposite midpoint stations".into());
    }
    if let Some(uv) = chart {
        if uv.iter().flatten().any(|x| !x.is_finite())
            || mid
                .iter()
                .any(|&i| (0..2).any(|k| 2. * uv[i][k] != uv[(i + 5) % 6][k] + uv[(i + 1) % 6][k]))
        {
            return Err("inexact midpoint in panel chart".into());
        }
        let corners: Vec<_> = (0..6).filter(|i| !mid.contains(i)).map(|i| uv[i]).collect();
        let (a, b, c, d) = (corners[0], corners[1], corners[2], corners[3]);
        let area = (b[0] - a[0]) * (d[1] - a[1]) - (b[1] - a[1]) * (d[0] - a[0]);
        if (0..2).any(|k| a[k] + c[k] != b[k] + d[k]) || !area.is_finite() || area.abs() <= 1e-12 {
            return Err("expected a nondegenerate affine panel chart".into());
        }
    }
    Ok(Some([mid[0], mid[1]]))
}

/// Compare minimum signed turn for two directed triangles before and
/// after a checked rotation, using the original first face as reference.
pub fn improved_diagonal(
    before: [[[f64; 3]; 3]; 2],
    after: [[[f64; 3]; 3]; 2],
    min_edge: f64,
    gain: f64,
) -> Result<[f64; 2], String> {
    if !(min_edge.is_finite() && min_edge >= 0. && gain.is_finite() && gain >= 0.) {
        return Err("invalid turn thresholds".into());
    }
    let n = ring_unit(&before[0])?;
    let mut scores = [1f64; 2];
    for (quality, pair) in scores.iter_mut().zip([before, after]) {
        for triangle in pair {
            let mut frame = crate::boundary::PolygonFrame::measure(&triangle, true, 1e-14)?;
            frame.normal = n;
            *quality = quality.min(frame.minimum_turn(&triangle, min_edge))
        }
    }
    if scores[0] <= 0. || scores[1] <= scores[0] + gain {
        return Err("rotation must improve both triangles' minimum quality".into());
    }
    Ok(scores)
}

/// A face-local interpolation stencil. Indices address the original polygon,
/// even when a shared position has different values on its two sides.
pub struct CornerStencil {
    pub offsets: [usize; 3],
    pub coefficients: [f64; 3],
}
impl CornerStencil {
    pub fn evaluate<const D: usize>(&self, field: &[[f32; D]]) -> [f32; D] {
        mix_corner_values(self.coefficients, &self.offsets.map(|slot| field[slot]))
            .map(|x| x as f32)
    }
}

pub enum FaceCoverage {
    Missing,
    Conflict,
    Exhausted,
    Unique {
        polygon: usize,
        samples: Vec<CornerStencil>,
        on_surface: bool,
    },
}

/// Locate a child loop on a single source polygon. Use the triangulation of
/// the original surface, but evaluate containment in the encoded positions.
/// Reserved polygons still participate in ambiguity detection.
///
/// ```
/// use sculta_core::{mesh::PolyMesh,math::Vec3,spatial::{FaceCoverage,ChartIndex}};
/// let mut m=PolyMesh::new();
/// m.verts=vec![Vec3::ZERO,Vec3::X,Vec3::Y];
/// m.add_face(vec![0,1,2],0,None);
/// let mut index=ChartIndex::new(&m,&m.verts,&[false],100,100).unwrap();
/// let FaceCoverage::Unique{polygon,samples,..}=index.find(&m.verts,Vec3::Z) else {panic!()};
/// assert_eq!(polygon,0);
/// assert_eq!(samples[1].evaluate(&[[1.],[2.],[3.]]),[2.]);
/// m.add_face(vec![0,1,2],0,None);
/// let mut index=ChartIndex::new(&m,&m.verts,&[false,true],100,100).unwrap();
/// assert!(matches!(index.find(&m.verts,Vec3::Z),FaceCoverage::Conflict));
/// ```
pub struct ChartIndex<'a> {
    mesh: &'a PolyMesh,
    encoded: &'a [Vec3],
    reserved: &'a [bool],
    aabbs: Vec<Aabb>,
    bvh: Bvh4,
    hits: Vec<u32>,
    searches: usize,
    credits: usize,
}
impl<'a> ChartIndex<'a> {
    pub fn new(
        mesh: &'a PolyMesh,
        encoded: &'a [Vec3],
        reserved: &'a [bool],
        searches: usize,
        credits: usize,
    ) -> Result<Self, String> {
        if encoded.len() != mesh.verts.len()
            || reserved.len() != mesh.faces.len()
            || reserved.is_empty()
        {
            return Err("incomplete chart index".into());
        }
        let mut aabbs = Vec::with_capacity(reserved.len());
        for ring in &mesh.faces {
            if ring.verts.len() < 3 || ring.verts.iter().any(|&v| v >= encoded.len()) {
                return Err("invalid source loop".into());
            }
            aabbs.push(point_bounds(ring.verts.iter().map(|&v| encoded[v]))?);
        }
        let bvh = Bvh4::build(aabbs.len(), |i| aabbs[i], |i| aabbs[i].center());
        Ok(Self {
            mesh,
            encoded,
            reserved,
            aabbs,
            bvh,
            hits: Vec::new(),
            searches,
            credits,
        })
    }

    pub fn find(&mut self, query: &[Vec3], axis: Vec3) -> FaceCoverage {
        use FaceCoverage::*;
        if query.len() < 3 || !axis.is_finite() || axis.len_sq() == 0. {
            return Missing;
        }
        let Ok(extent) = point_bounds(query.iter().copied()) else {
            return Missing;
        };
        let radius =
            extent.max.len().max(extent.min.len()).max(1e-6) * (2. * f64::from(f32::EPSILON));
        let center = extent.center();
        let Some(left) = self.searches.checked_sub(self.bvh.nodes.len()) else {
            return Exhausted;
        };
        self.searches = left;
        self.bvh.query_aabb(
            &Aabb {
                min: center,
                max: center,
            },
            radius,
            &mut self.hits,
        );
        let mut answer = Missing;
        for &face in &self.hits {
            let id = face as usize;
            if self.credits == 0 {
                return Exhausted;
            }
            self.credits -= 1;
            let source = self.aabbs[id];
            if (0..3).any(|k| {
                source.min.to_array()[k] > extent.min.to_array()[k] + radius
                    || source.max.to_array()[k] < extent.max.to_array()[k] - radius
            }) {
                continue;
            }
            let width = self.mesh.faces[id].verts.len();
            let cost = width
                .saturating_pow(if width <= 4 { 2 } else { 3 })
                .saturating_add(width.saturating_mul(query.len()));
            let Some(left) = self.credits.checked_sub(cost) else {
                return Exhausted;
            };
            self.credits = left;
            if let Some(samples) = self.cover(id, query, axis, radius) {
                if self.reserved[id] || !matches!(answer, Missing) {
                    return Conflict;
                }
                let on_surface = self.mesh.faces[id]
                    .surface
                    .and_then(|r| self.mesh.surfaces.get(r.id as usize))
                    .is_some_and(|s| {
                        query
                            .iter()
                            .all(|&p| s.signed_distance(p).abs() <= radius + 1e-6)
                    });
                answer = Unique {
                    polygon: id,
                    samples,
                    on_surface,
                };
            }
        }
        answer
    }

    fn cover(
        &self,
        id: usize,
        query: &[Vec3],
        axis: Vec3,
        radius: f64,
    ) -> Option<Vec<CornerStencil>> {
        use crate::boundary::PackingError;
        let reference = self.mesh.face_normal(id);
        if reference.dot(axis) <= 0. {
            return None;
        }
        let indices = &self.mesh.faces[id].verts;
        let mut nearest: Vec<Option<(f64, CornerStencil)>> =
            (0..query.len()).map(|_| None).collect();
        let mut contained = false;
        for offsets in self.mesh.triangulate_face_corners(id) {
            let t = offsets.map(|k| self.encoded[indices[k]]);
            if (t[1] - t[0]).cross(t[2] - t[0]).dot(axis) <= 0. {
                continue;
            }
            let mut entire = true;
            for (record, &p) in nearest.iter_mut().zip(query) {
                match closest_barycentric_on_tri(p, &t) {
                    Some((error, coefficients))
                        if error <= radius * radius
                            && PackingError::on_plane(p, &t)
                            && coefficients.iter().all(|v| v.is_finite()) =>
                    {
                        if record.as_ref().is_none_or(|(best, _)| error < *best) {
                            *record = Some((
                                error,
                                CornerStencil {
                                    offsets,
                                    coefficients,
                                },
                            ));
                        }
                    }
                    _ => entire = false,
                }
            }
            contained |= entire;
        }
        let rows = nearest
            .into_iter()
            .map(|v| v.map(|(_, s)| s))
            .collect::<Option<Vec<_>>>()?;
        if !contained {
            let original: Vec<_> = indices.iter().map(|&v| self.mesh.verts[v]).collect();
            if !PackingError::convex_domain(&original, reference, radius) {
                return None;
            }
        }
        Some(rows)
    }
}

/// Clamped interpolation in a triangle, optionally extending across the
/// opposite edge into the complementary triangle of a parallelogram.
/// Unlike unbounded affine fitting, a small overrun snaps to the boundary.
///
/// ```
/// use sculta_core::{spatial::clamped_patch,math::Vec3};
/// let basis=[Vec3::ZERO,Vec3::X,Vec3::Y];
/// let sample=(Vec3::X+Vec3::Y)*0.75;
/// assert_eq!(clamped_patch(sample,basis,false,2e-6),None);
/// assert_eq!(clamped_patch(sample,basis,true,2e-6),Some([-0.5,0.75,0.75]));
/// ```
pub fn clamped_patch(point: Vec3, basis: [Vec3; 3], extend: bool, limit: f64) -> Option<[f64; 3]> {
    if !limit.is_finite()
        || limit < 0.
        || !point.is_finite()
        || !basis.iter().all(|v| v.is_finite())
    {
        return None;
    }
    let sample = |domain| {
        let (d, w) = closest_barycentric_on_tri(point, &domain)?;
        (d <= limit * limit && w.iter().all(|x| x.is_finite())).then_some(w)
    };
    sample(basis).or_else(|| {
        if !extend {
            return None;
        }
        let [base, u, v] = basis;
        let [far, left, right] = sample([u + (v - base), u, v])?;
        Some([-far, left + far, right + far])
    })
}

/// Orthogonal rulers from the unbounded line of an edge to four strip corners.
/// The simple strip has no projected-sector exceptions.
///
/// ```
/// use sculta_core::{math::Vec3,spatial::strip_rulers};
/// let ends=[Vec3::ZERO,Vec3::X];
/// let corners=[Vec3::Y,Vec3::X+Vec3::Y,Vec3::X+Vec3::Z,Vec3::Z];
/// let rulers=strip_rulers(ends,corners,1.,1e-6).unwrap();
/// assert_eq!(rulers[1],[Vec3::X,corners[1]]);
/// assert!(strip_rulers(ends,corners,1.0000015,1e-6).is_err());
/// assert!(strip_rulers([ends[0];2],corners,1.,1e-6).is_err());
/// ```
pub fn strip_rulers(
    ends: [Vec3; 2],
    outer: [Vec3; 4],
    width: f64,
    tolerance: f64,
) -> Result<[[Vec3; 2]; 4], String> {
    let axis = strip_axis(ends)?;
    let rulers = outer.map(|p| [ends[0] + axis * (p - ends[0]).dot(axis), p]);
    check_strip_distances(ends[0], axis, outer, width, tolerance, [false; 4])?;
    Ok(rulers)
}

fn strip_axis([a, b]: [Vec3; 2]) -> Result<Vec3, String> {
    let ray = b - a;
    let len = ray.len();
    if !len.is_finite() || len <= 1e-12 {
        return Err("Unresolvable profile offset".into());
    }
    Ok(ray / len)
}

/// Directed source corners retained when exactly one two-sided edge
/// disappears and no polygons are deleted. The endpoint order is known
/// for a directed collapse. A station dissolve instead supplies the two
/// incident corners it removed.
pub struct ContractedCorners {
    pub donors: Vec<usize>,
    pub removed: [usize; 2],
    pub source: usize,
    pub original_ids: Vec<usize>,
    pub compact_ids: Vec<usize>,
    pub ordered_faces: Vec<Vec<usize>>,
    pub unchanged: Vec<usize>,
    pub span: Option<[usize; 2]>,
}

impl ContractedCorners {
    pub fn inspect(
        before: &PolyMesh,
        after: &PolyMesh,
        vertices: &[usize],
        [source, target]: [usize; 2],
        removed: [(usize, usize); 2],
        midpoint: bool,
    ) -> Result<Self, String> {
        let n = before.verts.len();
        if source >= n
            || target >= n
            || source == target
            || vertices.len() != n
            || after.verts.len() + 1 != n
            || vertices[source] != vertices[target]
            || before.faces.len() != after.faces.len()
            || removed[0].0 >= removed[1].0
            || removed[1].0 >= before.faces.len()
        {
            return Err("Invalid contracted edge layout".into());
        }
        for (i, &v) in before.verts.iter().enumerate() {
            if i == source {
                continue;
            }
            let expected = if i == target && midpoint {
                before.verts[source] * 0.5 + v * 0.5
            } else {
                v
            };
            let index = i - usize::from(i > source);
            if vertices[i] != index || !expected.is_finite() || after.verts[index] != expected {
                return Err("Contraction changed vertex order or placement".into());
            }
        }
        let mut order = vec![usize::MAX; n - 1];
        let mut ordered_faces = Vec::with_capacity(after.faces.len());
        let mut coordinates = Vec::with_capacity(n - 1);
        let mut unchanged = Vec::new();
        let mut adjacent = std::collections::BTreeSet::new();
        let mut donors = Vec::new();
        let mut skipped = [0; 2];
        let mut offset = 0;
        for (i, (a, b)) in before.faces.iter().zip(&after.faces).enumerate() {
            if a.verts.len() < 3 {
                return Err("Missing input boundary".into());
            }
            if let Some(k) = a.verts.iter().position(|&id| id == source) {
                let size = a.verts.len();
                adjacent.insert(a.verts[(k + size - 1) % size]);
                adjacent.insert(a.verts[(k + 1) % size]);
            } else {
                unchanged.push(i);
            }
            ordered_faces.push(
                b.verts
                    .iter()
                    .map(|&id| {
                        crate::quad_ring::first_use(id, &after.verts, &mut order, &mut coordinates)
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            );
            let start = donors.len();
            let cut = removed.iter().position(|&(face, _)| face == i);
            if let Some(slot) = cut {
                if a.verts.get(removed[slot].1) != Some(&source) || !a.verts.contains(&target) {
                    return Err("Contraction lost its directed source corner".into());
                }
            }
            for (k, &v) in a.verts.iter().enumerate() {
                if let Some(slot) = cut.filter(|&slot| removed[slot].1 == k) {
                    skipped[slot] = offset + k;
                    continue;
                }
                if v >= n || b.verts.get(donors.len() - start) != Some(&vertices[v]) {
                    return Err("Contraction changed the directed boundary".into());
                }
                donors.push(offset + k);
            }
            if b.verts.len() < 3 || donors.len() - start != b.verts.len() {
                return Err("Contraction changed the polygon size".into());
            }
            offset += a.verts.len();
        }
        if order.contains(&usize::MAX)
            || adjacent.iter().any(|&v| v >= n || v == source)
            || !adjacent.contains(&target)
        {
            return Err("Invalid contracted vertex neighborhood".into());
        }
        let mut compact_ids = vec![0; n - 1];
        for (i, &j) in order.iter().enumerate() {
            compact_ids[j] = i;
        }
        let original_ids = compact_ids
            .iter()
            .map(|&i| i + usize::from(i >= source))
            .collect();
        let span = if adjacent.len() == 2 {
            let mut ids = adjacent.into_iter().map(|i| order[vertices[i]]);
            let (x, y) = (ids.next().unwrap(), ids.next().unwrap());
            Some([x.min(y), x.max(y)])
        } else {
            None
        };
        Ok(Self {
            donors,
            removed: skipped,
            source,
            original_ids,
            compact_ids,
            ordered_faces,
            unchanged,
            span,
        })
    }
}

/// Validate every retained corner against its individual donors. For a
/// removed station compare both immediate neighbors on that face only.
pub fn check_retained_directions(
    sizes: &[usize],
    before: &[[f64; 3]],
    after: &[[f64; 3]],
    donors: &[Vec<usize>],
    removed: &[usize],
    tolerance: f64,
) -> Result<(), String> {
    if !(0.0..1.).contains(&tolerance)
        || sizes.is_empty()
        || after.len() != donors.len()
        || donors.is_empty()
        || before.iter().any(|&v| {
            let len = Vec3::from_array(v).len();
            !len.is_finite() || (len - 1.).abs() > tolerance
        })
    {
        return Err("Invalid source directions".into());
    }
    let agrees =
        |a: &[f64; 3], b: &[f64; 3]| a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tolerance);
    for (row, new) in donors.iter().zip(after) {
        if row.is_empty()
            || !row
                .iter()
                .all(|&id| before.get(id).is_some_and(|v| agrees(v, new)))
        {
            return Err("Retained corner direction changed".into());
        }
    }
    let mut at = 0;
    let mut cuts = removed.iter().copied().peekable();
    for &size in sizes {
        if size < 3 || size > before.len() - at {
            return Err("Invalid direction layout".into());
        }
        let ring = &before[at..at + size];
        while let Some(i) = cuts.next_if(|&i| i < at + size) {
            let k = i.checked_sub(at).ok_or("Removed corners out of order")?;
            if !agrees(&ring[k], &ring[(k + size - 1) % size])
                || !agrees(&ring[k], &ring[(k + 1) % size])
            {
                return Err("Removed corner carries a distinct direction".into());
            }
        }
        at += size;
    }
    if at != before.len() || cuts.next().is_some() {
        return Err("Incomplete direction layout".into());
    }
    Ok(())
}

/// Measurements of a four-corner strip on a packed edge. Both endpoints
/// and all corners use the same coordinate system. Distances are to the
/// infinite axis, not clamped to the source segment.
pub struct StripMeasures {
    wall: [Vec3; 4],
    distances: [f64; 4],
    pub tolerance: f64,
}

impl StripMeasures {
    pub fn inspect(ends: [Vec3; 2], wall: [Vec3; 4], ulps: u8) -> Result<Self, String> {
        let [a, b] = ends;
        let axis = strip_axis(ends)?;
        let tolerance = f64::from(ulps) * f64::from(f32::EPSILON) * a.len().max(b.len());
        if ulps == 0 || !tolerance.is_finite() || (b - a).len() <= tolerance {
            return Err("Unresolvable strip edge".into());
        }
        let distances = strip_distances(a, axis, wall);
        if distances.iter().any(|d| !d.is_finite()) {
            return Err("Invalid strip corner".into());
        }
        Ok(Self {
            wall,
            distances,
            tolerance,
        })
    }

    /// Check a supplied width, or infer it from the first corner.
    pub fn width(&self, expected: Option<f64>) -> Result<f64, String> {
        let w = expected.unwrap_or(self.distances[0]);
        if !w.is_finite()
            || w <= self.tolerance.max(1e-7)
            || self
                .distances
                .iter()
                .any(|&d| (d - w).abs() > self.tolerance)
        {
            return Err("Strip width does not match offset".into());
        }
        Ok(w)
    }

    /// For a trusted variable-width cut only require each sample to
    /// be resolvable. Otherwise also check the common offset.
    pub fn resolved(&self, common: Option<&mut Option<f64>>) -> Result<(), String> {
        if self
            .distances
            .iter()
            .any(|&d| d <= self.tolerance.max(1e-7))
        {
            return Err("Unresolvable strip offset".into());
        }
        if let Some(width) = common {
            *width = Some(self.width(*width)?);
        }
        Ok(())
    }

    pub fn verify(&self, parents: [&[[f64; 3]]; 2], twisted: bool) -> Result<(), String> {
        use crate::boundary::PolygonFrame;
        let direction = |points: &[[f64; 3]]| match points.try_into() {
            Ok(quad) => quad_direction(quad, 1e-12),
            Err(_) => Ok(PolygonFrame::measure(points, true, 1e-12)?.normal),
        };
        let normal = quad_direction(self.wall.map(Vec3::to_array), 1e-12)?;
        self.winding(
            normal,
            [direction(parents[0])?, direction(parents[1])?],
            twisted,
        )
    }

    /// Test a proportional setback on both flanks of an edge. Assign each
    /// corner to exactly one directed leg, then compare travel fractions
    /// in the original corner order using the leg length as the scale.
    pub fn proportional(
        &self,
        edge: [usize; 2],
        flanks: [&[usize]; 2],
        point: impl Fn(usize) -> Vec3,
    ) -> bool {
        let mut hits = [None; 4];
        for ring in flanks {
            for (&u, &v) in ring.iter().zip(ring.iter().cycle().skip(1)) {
                let key = match (edge.contains(&u), edge.contains(&v)) {
                    (true, false) => (u, v),
                    (false, true) => (v, u),
                    _ => continue,
                };
                let leg = [point(key.0), point(key.1)];
                for (&sample, hit) in self.wall.iter().zip(&mut hits) {
                    if let Some(t) = crate::quad_ring::rail_fraction(leg, sample, self.tolerance) {
                        if hit.replace((key, t, (leg[1] - leg[0]).len())).is_some() {
                            return false;
                        }
                    }
                }
            }
        }
        let Some((_, reference, _)) = hits[0] else {
            return false;
        };
        let mut used = [(0, 0); 4];
        for (i, hit) in hits.into_iter().enumerate() {
            let Some((key, t, length)) = hit else {
                return false;
            };
            if used[..i].contains(&key) || (t - reference).abs() * length > self.tolerance {
                return false;
            }
            used[i] = key;
        }
        true
    }

    fn faces_parents(normal: Vec3, parents: [Vec3; 2]) -> bool {
        normal.is_finite() && parents.iter().all(|p| p.is_finite() && p.dot(normal) > 0.)
    }

    /// An isolated chamfer must separate two distinct supporting planes.
    /// A profiled strip can span tangent parents and only needs the facing test.
    pub fn faces_crease(normal: Vec3, parents: [Vec3; 2]) -> bool {
        Self::faces_parents(normal, parents) && parents[0].cross(parents[1]).len_sq() > 1e-12
    }

    /// Ordered corners must turn outwards and agree with both parent
    /// directions. A ruled slide may be twisted, but never folded.
    pub fn winding(&self, normal: Vec3, parents: [Vec3; 2], twisted: bool) -> Result<(), String> {
        let wall = self.wall;
        if !Self::faces_parents(normal, parents) {
            return Err("Reversed strip wall".into());
        }
        for i in 0..4 {
            let a = wall[i];
            let b = wall[(i + 1) % 4];
            let c = wall[(i + 2) % 4];
            let turn = (b - a).cross(c - b).dot(normal);
            if !turn.is_finite()
                || turn <= 0.
                || (!twisted && (a - wall[0]).dot(normal).abs() > self.tolerance.min(2e-6))
            {
                return Err("Invalid strip plane or winding".into());
            }
        }
        Ok(())
    }
}

fn strip_distances(origin: Vec3, axis: Vec3, outer: [Vec3; 4]) -> [f64; 4] {
    outer.map(|p| (p - origin).cross(axis).len())
}

fn check_strip_distances(
    origin: Vec3,
    axis: Vec3,
    outer: [Vec3; 4],
    width: f64,
    tolerance: f64,
    exceptions: [bool; 4],
) -> Result<(), String> {
    if !width.is_finite() || width <= 0. || !tolerance.is_finite() || tolerance < 0. {
        return Err("Invalid profile offset".into());
    }
    for (i, distance) in strip_distances(origin, axis, outer).into_iter().enumerate() {
        if !distance.is_finite() || ((distance - width).abs() > tolerance && !exceptions[i]) {
            return Err("Profile offset mismatch".into());
        }
    }
    Ok(())
}

/// Check a serialized guide independently of the chosen width.
pub fn check_strip_rulers(
    ends: [Vec3; 2],
    rulers: [[Vec3; 2]; 4],
    tolerance: f64,
) -> Result<(), String> {
    let axis = strip_axis(ends)?;
    if !tolerance.is_finite() || tolerance < 0. {
        return Err("Invalid ruler tolerance".into());
    }
    for [start, end] in rulers {
        let error = (start - ends[0]).cross(axis).len();
        let along = (end - start).dot(axis);
        if !error.is_finite() || !along.is_finite() || error > tolerance || along.abs() > tolerance
        {
            return Err("Invalid strip ruler".into());
        }
    }
    Ok(())
}

/// Check the four exterior corners in the strip's directed order.
/// Only a previously projected sector intersection may miss an offset.
pub fn verify_rail_offset(
    [a, b]: [Vec3; 2],
    outer: [Vec3; 4],
    width: f64,
    ids: [usize; 4],
    projected: [Option<usize>; 2],
) -> Result<(), String> {
    let axis = strip_axis([a, b])?;
    let exceptions = std::array::from_fn(|i| projected[i % 2] == Some(ids[i]));
    check_strip_distances(a, axis, outer, width, 2e-6, exceptions)
}

/// Produce a disposable triangle mesh for bevel overlap checks without
/// replacing editable face loops. Generated corner patches can span more
/// than one support plane. Untouched surfaces still require a planar fan.
pub fn bevel_validation_mesh(
    mesh: &PolyMesh,
    first: usize,
    linear: bool,
    warped_strips: bool,
) -> Result<PolyMesh, String> {
    if first > mesh.faces.len() {
        return Err("Invalid bevel boundary".into());
    }
    let mut check = PolyMesh::new();
    check.verts.clone_from(&mesh.verts);
    for (id, face) in mesh.faces.iter().enumerate() {
        let ring = &face.verts;
        if ring.len() < 3
            || ring
                .iter()
                .any(|&v| !mesh.verts.get(v).is_some_and(|p| p.is_finite()))
        {
            return Err("Invalid bevel face".into());
        }
        let flexible =
            id >= first && (warped_strips || (ring.len() > 4 && face.has_tag("bevel_corner")));
        let normal = mesh.face_normal(id);
        let begin = check.faces.len();
        if linear && !flexible {
            // Straight profiles can introduce collinear boundary runs.
            let c = check.add_vert(
                ring.iter().fold(Vec3::ZERO, |a, &v| a + mesh.verts[v]) / ring.len() as f64,
            );
            for (i, &v) in ring.iter().enumerate() {
                check.add_face(
                    smallvec::smallvec![c, v, ring[(i + 1) % ring.len()]],
                    1,
                    None,
                );
            }
        } else {
            let tris = mesh.triangulate_face(id);
            if tris.len() != ring.len() - 2 {
                return Err("Incomplete bevel cap triangulation".into());
            }
            for tri in tris {
                check.add_face(smallvec::SmallVec::<[usize; 4]>::from_slice(&tri), 1, None);
            }
        }
        let min_dot = if flexible { 1e-6 } else { 1. - 1e-7 };
        for i in begin..check.faces.len() {
            let dot = check.face_normal(i).dot(normal);
            if !dot.is_finite() || dot < min_dot {
                return Err("Folded bevel cap".into());
            }
        }
    }
    Ok(check)
}

/// Detect planar source quads replaced by their two exact triangles.
/// Part labels prevent coincident triangles on other instances from counting.
/// Both diagonals count, irrespective of winding. This is a loss detector,
/// not a validation of triangle orientation.
///
/// ```
/// use sculta_core::{math::Vec3,spatial::split_planar_quads};
/// let [a,b,c,d]=[Vec3::ZERO,Vec3::X,Vec3::X+Vec3::Y,Vec3::Y];
/// let q=[(0,[a,b,c,d])];
/// let check=|rows:&[(usize,[Vec3;3])]|split_planar_quads(&q,rows,1e6,1e-5).unwrap();
/// assert_eq!(check(&[(0,[a,b,d]),(0,[b,c,d])]),vec![0]);
/// assert!(check(&[(0,[a,b,d]),(1,[b,c,d])]).is_empty());
/// ```
pub fn split_planar_quads(
    quads: &[(usize, [Vec3; 4])],
    triangles: &[(usize, [Vec3; 3])],
    scale: f64,
    tolerance: f64,
) -> Result<Vec<usize>, String> {
    use crate::import::exact_position_key;
    if !scale.is_finite() || scale <= 0. || !tolerance.is_finite() || tolerance < 0. {
        return Err("Invalid panel thresholds".into());
    }
    let tri = |a, b, c| {
        let mut key = [a, b, c].map(exact_position_key);
        key.sort_unstable();
        key
    };
    let snap = |p| grid_cell(p, scale).map(|v| v / scale);
    let mut set = std::collections::HashSet::with_capacity(triangles.len());
    for &(part, [a, b, c]) in triangles {
        set.insert((part, tri(snap(a)?, snap(b)?, snap(c)?)));
    }
    let mut result = Vec::new();
    for (i, &(part, [a, b, c, d])) in quads.iter().enumerate() {
        let [a, b, c, d] = [snap(a)?, snap(b)?, snap(c)?, snap(d)?];
        let has = |p, q, r| set.contains(&(part, tri(p, q, r)));
        if !(has(a, b, c) && has(c, d, a) || has(a, b, d) && has(b, c, d)) {
            continue;
        }
        let normal = (b - a).cross(c - a);
        let area = normal.len();
        let height = normal.dot(d - a).abs();
        if !area.is_finite() || !height.is_finite() {
            return Err("Panel measure overflow".into());
        }
        if area > 0. && height <= tolerance * area {
            result.push(i)
        }
    }
    Ok(result)
}

/// Polygon layout before tessellation. Keep the nominal triangle count
/// separate from the number of authored triangles or actual index buffer.
#[derive(Default, Debug, PartialEq, Eq)]
pub struct FaceTally {
    pub triangles: usize,
    pub quads: usize,
    pub ngons: usize,
    pub tessellated: usize,
}
impl FaceTally {
    pub fn measure(sizes: &[usize]) -> Result<Self, String> {
        let mut t = Self::default();
        for &n in sizes {
            match n {
                0..=2 => return Err("Invalid face size".into()),
                3 => t.triangles += 1,
                4 => t.quads += 1,
                _ => t.ngons += 1,
            }
            t.tessellated = t
                .tessellated
                .checked_add(n - 2)
                .ok_or("Triangle count overflow")?;
        }
        Ok(t)
    }
}

/// Diagnostics over authored loops without modifying them. Rows in each
/// issue vector are face indices, once each, in source order. The optional
/// density uses projected polygon areas, not a particular triangulation.
#[derive(Debug, Default)]
pub struct FaceReview {
    pub tally: FaceTally,
    pub boundary: usize,
    pub overused: usize,
    pub inconsistent: usize,
    pub pinches: usize,
    pub inverted: usize,
    pub duplicates: Vec<usize>,
    pub collapsed: Vec<usize>,
    pub folded: Vec<usize>,
    pub triangles: Vec<usize>,
    pub ngons: Vec<usize>,
    pub transitions: Vec<usize>,
    pub density: Option<f64>,
}

/// ```
/// use sculta_core::{spatial::review_faces,math::Vec3};
/// let v=[Vec3::ZERO,Vec3::X,Vec3::X+Vec3::Y,Vec3::Y];
/// let r=review_faces(&v,&[&[0,1,2,3]],Some(32.)).unwrap();
/// assert_eq!((r.boundary,r.density),(4,Some(2.)));
/// assert_eq!(review_faces(&v,&[&[0,1,3,2]],None).unwrap().collapsed,[0]);
/// ```
pub fn review_faces(
    points: &[Vec3],
    faces: &[&[usize]],
    jump_ratio: Option<f64>,
) -> Result<FaceReview, String> {
    use crate::boundary::{polygon_vector, vertex_face_groups};
    use std::collections::{BTreeSet, HashSet};
    if faces.is_empty()
        || points.is_empty()
        || jump_ratio.is_some_and(|x| !x.is_finite() || x <= 1.)
    {
        return Err("Invalid face review inputs".into());
    }
    let sizes: Vec<_> = faces.iter().map(|q| q.len()).collect();
    let mut out = FaceReview {
        tally: FaceTally::measure(&sizes)?,
        ..Default::default()
    };
    let mut seen = HashSet::with_capacity(faces.len());
    let mut volumes = Vec::with_capacity(faces.len());
    let mut areas = Vec::with_capacity(faces.len());
    for (i, &row) in faces.iter().enumerate() {
        let mut key = row.to_vec();
        key.sort_unstable();
        if key.last().is_some_and(|&v| v >= points.len()) || key.windows(2).any(|p| p[0] == p[1]) {
            return Err("Invalid polygon indices".into());
        }
        if !seen.insert(key) {
            out.duplicates.push(i)
        }
        let normal = Vec3::from_array(polygon_vector(
            row.iter().map(|&v| points[v].to_array()),
            true,
        ));
        let area = normal.len();
        volumes.push((points[row[0]] - points[0]).dot(normal));
        areas.push(area * 0.5);
        let collapsed = area < 1e-12 || !area.is_finite();
        if collapsed {
            out.collapsed.push(i)
        }
        match row.len() {
            3 => out.triangles.push(i),
            4 => {
                if !collapsed
                    && (0..4).any(|k| {
                        let prev = points[row[(k + 3) % 4]];
                        let cur = points[row[k]];
                        let next = points[row[(k + 1) % 4]];
                        (cur - prev).cross(next - cur).dot(normal) <= 0.
                    })
                {
                    out.folded.push(i)
                }
            }
            _ => out.ngons.push(i),
        }
    }
    let adj = crate::mesh::EdgeAdjacency::from_loops(faces.iter().copied());
    let report = adj.surface_report()?;
    out.boundary = report.boundary_edges;
    out.overused = report.overused_edges;
    out.inconsistent = report.inconsistent_edges;
    out.pinches = report.disconnected_fans.len();
    if out.boundary == 0 && out.overused == 0 && out.inconsistent == 0 {
        for shell in vertex_face_groups(points.len(), faces.iter().copied())? {
            if shell.iter().map(|&i| volumes[i]).sum::<f64>() < 0. {
                out.inverted += 1;
            }
        }
    }
    if let Some(ratio) = jump_ratio {
        let sum = areas.iter().sum::<f64>();
        if sum.is_finite() && sum > 0. {
            out.density = Some(out.tally.tessellated as f64 / sum);
            if areas.iter().copied().fold(0., f64::max)
                > ratio * areas.iter().copied().fold(f64::INFINITY, f64::min)
            {
                let mut jumps = BTreeSet::new();
                for owners in adj.edge_faces.values() {
                    if let &[a, b] = owners.as_slice() {
                        if areas[a] > ratio * areas[b] {
                            jumps.insert(b);
                        }
                        if areas[b] > ratio * areas[a] {
                            jumps.insert(a);
                        }
                    }
                }
                out.transitions = jumps.into_iter().collect();
            }
        }
    }
    Ok(out)
}

fn centroid(rows: &[[f64; 3]]) -> Vec3 {
    rows.iter()
        .fold(Vec3::ZERO, |sum, &v| sum + Vec3::from_array(v))
        / (rows.len() as f64)
}

/// Check a vertex permutation against every directed face. Corner starts
/// can rotate, but ambiguous donors and duplicate claims are rejected.
pub fn verify_sources(
    source: &[&[usize]],
    target: &[&[usize]],
    pairs: Vec<Option<usize>>,
) -> Option<Vec<usize>> {
    let ids: Vec<_> = pairs.into_iter().collect::<Option<_>>()?;
    if ids.is_empty() || source.len() != target.len() {
        return None;
    }
    let mut used = vec![false; ids.len()];
    for &i in &ids {
        if std::mem::replace(used.get_mut(i)?, true) {
            return None;
        }
    }
    let mut index = crate::mesh::DirectedFaceIndex::new(source.iter().copied());
    let mut row = Vec::new();
    for face in target {
        row.clear();
        for &id in *face {
            row.push(*ids.get(id)?);
        }
        index.take(&row)?;
    }
    Some(ids)
}

/// Undo the mean displacement before unique matching so coincident
/// positions across a translation do not take another vertex's identity.
///
/// ```
/// use sculta_core::spatial::translated_sources;
/// let a=[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]];
/// let b=[[2.,0.,0.],[1.,1.,0.],[1.,0.,0.]];
/// let faces=&[&[0,1,2][..]];
/// assert_eq!(translated_sources(&a,&b,faces,faces,1e-6),Some(vec![1,2,0]));
/// assert_eq!(translated_sources(&a,&b,faces,&[&[2,1,0]],1e-6),None);
/// ```
pub fn translated_sources(
    source: &[[f64; 3]],
    target: &[[f64; 3]],
    old: &[&[usize]],
    new: &[&[usize]],
    epsilon: f64,
) -> Option<Vec<usize>> {
    if source.is_empty() || source.len() != target.len() || old.is_empty() || old.len() != new.len()
    {
        return None;
    }
    let shift = centroid(source) - centroid(target);
    let local: Vec<_> = target
        .iter()
        .map(|&v| (Vec3::from_array(v) + shift).to_array())
        .collect();
    let map = crate::mesh::unique_point_matches(
        source,
        &local,
        crate::mesh::PointTolerance::PerAxis(epsilon),
    )
    .ok()?;
    verify_sources(old, new, map)
}

fn column_fit(
    axes: [[f64; 3]; 3],
    lengths: [f64; 3],
    cutoff: f64,
    projected: &[[f64; 3]],
    y: &[[f64; 3]],
) -> [[f64; 3]; 3] {
    let mut fit = [[0.; 3]; 3];
    for i in 0..3 {
        if lengths[i] <= cutoff {
            continue;
        }
        let mut value = Vec3::ZERO;
        for (p, &q) in projected.iter().zip(y) {
            value += Vec3::from_array(q) * p[i];
        }
        fit[i] = (value / (lengths[i] * lengths[i])).to_array();
    }
    crate::instancing::mat3_mul(&axes, &fit)
}

fn full_rank(values: [f64; 3], floor: f64, rcond: f64) -> bool {
    let max = values.into_iter().fold(floor, f64::max);
    values.iter().all(|&v| v > rcond * max)
}

/// ```
/// use sculta_core::spatial::affine_match;
/// let a=[[0.,0.,0.],[1.,0.,0.],[0.,2.,0.],[0.,0.,3.],[1.,2.,3.]];
/// let mut b=a.map(|[x,y,z]|[x+0.25*y,y-z,2.*z+5.]);
/// assert!(affine_match(&a,&b,1e-6,1e-8));
/// b[4][0]+=0.01;
/// assert!(!affine_match(&a,&b,1e-6,1e-8));
/// ```
/// Check a full-rank, orientation-preserving affine fit. Per-coordinate
/// uncertainty applies to both sets of samples. Does not infer topology.
pub fn affine_match(source: &[[f64; 3]], target: &[[f64; 3]], epsilon: f64, rcond: f64) -> bool {
    if source.len() != target.len()
        || source.len() < 4
        || !rcond.is_finite()
        || rcond <= 0.
        || !epsilon.is_finite()
        || epsilon < 0.
    {
        return false;
    }
    let center = |rows: &[[f64; 3]]| {
        let c = centroid(rows);
        rows.iter()
            .map(|&p| (Vec3::from_array(p) - c).to_array())
            .collect::<Vec<_>>()
    };
    let x = center(source);
    let y = center(target);
    let mut projected = x.clone();
    let Ok((axes, lengths)) = orthogonal_columns(&mut projected) else {
        return false;
    };
    if !full_rank(lengths, 0., rcond) {
        return false;
    }
    let matrix = column_fit(axes, lengths, 0., &projected, &y);
    let [a, b, c] = matrix.map(Vec3::from_array);
    if a.dot(b.cross(c)) <= 0. {
        return false;
    }
    let mut cols = matrix;
    let Ok((_, scales)) = orthogonal_columns(&mut cols) else {
        return false;
    };
    if !full_rank(scales, 1., rcond) {
        return false;
    }
    let transpose = std::array::from_fn(|i| matrix.map(|row| row[i]));
    let limits = transpose.map(|row| epsilon * (1. + row.iter().map(|v| v.abs()).sum::<f64>()));
    x.into_iter().zip(y).all(|(p, q)| {
        let d = Vec3::from_array(p).mul_mat3(&transpose) - Vec3::from_array(q);
        d.to_array().iter().zip(limits).all(|(v, t)| v.abs() <= t)
    })
}

/// Resolve a complete mapping where local point indices are in first-use
/// order. Prefer proven translation over a general affine explanation.
/// Isolated edits require at least two stationary neighbors per moving point.
pub fn corresponding_sources(
    source: &[[f64; 3]],
    target: &[[f64; 3]],
    old: &[&[usize]],
    new: &[&[usize]],
    epsilon: f64,
    rcond: f64,
) -> Option<Vec<usize>> {
    if source.is_empty()
        || source.len() != target.len()
        || old.is_empty()
        || old.len() != new.len()
        || !epsilon.is_finite()
        || epsilon <= 0.
        || !source.iter().chain(target).flatten().all(|x| x.is_finite())
    {
        return None;
    }
    if old
        .iter()
        .chain(new)
        .any(|row| row.len() < 3 || row.iter().any(|&v| v >= source.len()))
    {
        return None;
    }
    let mut index = crate::mesh::DirectedFaceIndex::new(old.iter().copied());
    let aligned = new
        .iter()
        .enumerate()
        .all(|(i, f)| index.take(f).is_some_and(|(j, _)| i == j));
    let identity = || (0..source.len()).collect::<Vec<_>>();
    let mut affine = false;
    if aligned {
        let movement: Vec<_> = source
            .iter()
            .zip(target)
            .map(|(&p, &q)| Vec3::from_array(q) - Vec3::from_array(p))
            .collect();
        if Envelope::measure(movement.iter().copied()).ok()?.longest < 2. * epsilon {
            return Some(identity());
        }
        affine = affine_match(source, target, epsilon, rcond);
        if !affine {
            let fixed: Vec<_> = movement
                .iter()
                .map(|p| p.to_array().iter().all(|x| x.abs() < epsilon))
                .collect();
            let adjacency = crate::boundary::polygon_edges(new.iter().copied()).ok()?;
            if fixed.iter().enumerate().all(|(i, &still)| {
                still
                    || adjacency.neighbors.get(&i).is_some_and(|row| {
                        row.iter()
                            .filter(|&&v| fixed.get(v) == Some(&true))
                            .take(2)
                            .count()
                            == 2
                    })
            }) {
                return Some(identity());
            }
        }
    }
    translated_sources(source, target, old, new, 2. * epsilon).or_else(|| affine.then(identity))
}

/// Verify a width-only change to a centered rectangular band in XZ.
/// Each of its four corners has an inner and outer pair at opposite
/// Y levels. Width changes may alter every vertex, so require unchanged
/// labels, starting corners and winding in addition to the metric checks.
pub fn band_width_change(
    before: &crate::mesh::PolyMesh,
    after: &crate::mesh::PolyMesh,
    epsilon: f64,
) -> bool {
    if !epsilon.is_finite()
        || epsilon < 0.
        || before.faces.len() != 16
        || after.faces.len() != 16
        || before.verts.len() != 16
        || after.verts.len() != 16
    {
        return false;
    }
    if before
        .faces
        .iter()
        .zip(&after.faces)
        .any(|(a, b)| a.verts != b.verts || a.verts.len() != 4)
    {
        return false;
    }
    let levels = |mesh: &crate::mesh::PolyMesh, axis: usize| {
        let mut values: Vec<_> = mesh
            .verts
            .iter()
            .map(|p| p.to_array()[axis].abs())
            .collect();
        values.sort_by(f64::total_cmp);
        values.dedup();
        values
    };
    let x = levels(before, 0);
    let z = levels(before, 2);
    let y = levels(before, 1);
    let width = levels(after, 0);
    if x.len() != 2
        || width.len() != 2
        || z.len() != 2
        || y.len() != 1
        || !x
            .iter()
            .chain(&y)
            .chain(&z)
            .chain(&width)
            .all(|&d| d.is_finite() && d > 0.)
    {
        return false;
    }
    let delta = width[0] - x[0];
    let wall = z[1] - z[0];
    if delta.abs() <= epsilon
        || (width[1] - x[1] - delta).abs() > epsilon
        || [x.as_slice(), width.as_slice()]
            .iter()
            .any(|r| (r[1] - r[0] - wall).abs() > epsilon)
    {
        return false;
    }
    let mut ids = [usize::MAX; 16];
    for (i, (a, b)) in before.verts.iter().zip(&after.verts).enumerate() {
        let ring = usize::from(a.x.abs() == x[1]);
        if a.z.abs() != z[ring] || a.y != b.y || a.z != b.z || a.x.signum() * width[ring] != b.x {
            return false;
        }
        let corner = match (a.x > 0., a.z > 0.) {
            (true, true) => 0,
            (false, true) => 1,
            (false, false) => 2,
            (true, false) => 3,
        };
        let offset = match (ring, a.y > 0.) {
            (1, true) => 0,
            (0, true) => 1,
            (0, false) => 2,
            _ => 3,
        };
        if std::mem::replace(&mut ids[4 * corner + offset], i) != usize::MAX {
            return false;
        }
    }
    let mut faces =
        crate::mesh::DirectedFaceIndex::new(before.faces.iter().map(|f| f.verts.as_slice()));
    for i in 0..16 {
        let next = (i + 4) % 16;
        let previous = |k: usize| (k & !3) + ((k + 3) % 4);
        if faces
            .take(&[ids[i], ids[next], ids[previous(next)], ids[previous(i)]])
            .is_none()
        {
            return false;
        }
    }
    true
}

/// Extend unique point anchors along oriented polygon sides. Incomplete
/// seeds may be supplemented by unique orthographic projections on the
/// supplied grid. Never choose between conflicting complete bijections.
///
/// ```
/// use sculta_core::spatial::deformed_sources;
/// let p=[[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]];
/// let q=[[2.,1.,0.],[0.,1.,0.],[0.,0.,0.],[2.,0.,0.]];
/// let ring=&[&[0,1,2,3][..]];
/// assert_eq!(deformed_sources(ring,ring,&p,&q,&[None,Some(3),Some(0),None],1e5),Some(vec![2,3,0,1]));
/// ```
pub fn deformed_sources(
    old: &[&[usize]],
    new: &[&[usize]],
    src: &[[f32; 3]],
    dst: &[[f32; 3]],
    anchors: &[Option<usize>],
    scale: f64,
) -> Option<Vec<usize>> {
    use crate::boundary::sides;
    use std::collections::HashMap;
    let n = src.len();
    if n < 3
        || dst.len() != n
        || anchors.len() != n
        || old.is_empty()
        || old.len() != new.len()
        || !scale.is_finite()
        || scale <= 0.
        || src
            .iter()
            .chain(dst)
            .flatten()
            .any(|&v| !v.is_finite() || (f64::from(v) * scale).abs() >= i64::MAX as f64)
        || old
            .iter()
            .chain(new)
            .any(|f| f.len() < 3 || f.iter().any(|&v| v >= n))
    {
        return None;
    }
    let mut donors = HashMap::new();
    for &row in old {
        for (i, key) in sides(row).enumerate() {
            donors
                .entry(key)
                .and_modify(|v| *v = None)
                .or_insert(Some((row, i)));
        }
    }
    let mut incident = vec![Vec::new(); n];
    for (index, &row) in new.iter().enumerate() {
        for &v in row {
            incident[v].push(index);
        }
    }
    let extend = |mut map: Vec<Option<usize>>| -> Option<Vec<usize>> {
        let mut taken = vec![false; n];
        for &v in map.iter().flatten() {
            if std::mem::replace(taken.get_mut(v)?, true) {
                return None;
            }
        }
        let mut work: Vec<_> = (0..new.len()).collect();
        let mut done = vec![false; new.len()];
        while let Some(i) = work.pop() {
            if done[i] {
                continue;
            }
            let row = new[i];
            if row.iter().all(|&v| map[v].is_some()) {
                done[i] = true;
                continue;
            }
            let Some((start, (src, offset))) = sides(row)
                .enumerate()
                .find_map(|(j, (a, b))| Some((j, (*donors.get(&(map[a]?, map[b]?))?)?)))
            else {
                continue;
            };
            if row.len() != src.len() {
                return None;
            }
            done[i] = true;
            for (&to, &from) in row
                .iter()
                .cycle()
                .skip(start)
                .take(row.len())
                .zip(src.iter().cycle().skip(offset))
            {
                match map[to] {
                    Some(v) if v != from => return None,
                    Some(_) => continue,
                    None if taken[from] => return None,
                    None => {
                        map[to] = Some(from);
                        taken[from] = true;
                        work.extend_from_slice(&incident[to]);
                    }
                }
            }
        }
        verify_sources(old, new, map)
    };
    if let Some(full) = extend(anchors.to_vec()) {
        return Some(full);
    }
    let mut answer = None;
    for skip in 0..3 {
        let project =
            |p: &[f32; 3]| [1, 2].map(|d| (f64::from(p[(skip + d) % 3]) * scale).round() as i64);
        let mut index = HashMap::new();
        for (i, p) in src.iter().enumerate() {
            index
                .entry(project(p))
                .and_modify(|v| *v = None)
                .or_insert(Some(i));
        }
        let seeds: Vec<_> = anchors
            .iter()
            .zip(dst)
            .map(|(&v, p)| v.or_else(|| index.get(&project(p)).copied().flatten()))
            .collect();
        if seeds == anchors {
            continue;
        }
        if let Some(full) = extend(seeds) {
            if answer.as_ref().is_some_and(|prior| prior != &full) {
                return None;
            }
            answer = Some(full);
        }
    }
    answer
}

/// Attribute donors for one reflected piece, indexed in flattened face
/// order. Half-edge attributes follow the outgoing side, not its start.
pub struct ReflectedCopy {
    pub mesh: crate::mesh::PolyMesh,
    pub channels: ReflectionChannels,
}
pub struct ReflectionChannels {
    pub corners: Vec<usize>,
    pub sides: Vec<usize>,
    pub axes: [i8; 3],
}
impl ReflectionChannels {
    pub fn new(sizes: impl IntoIterator<Item = usize>, axis: usize) -> Result<Self, String> {
        let mut axes = [1, 2, 3];
        *axes.get_mut(axis).ok_or("unknown reflection axis")? *= -1;
        let mut corners = Vec::new();
        let mut sides = Vec::new();
        for n in sizes {
            if n < 3 {
                return Err("invalid reflected face size".into());
            }
            let start = corners.len();
            let end = start.checked_add(n).ok_or("corner count overflow")?;
            corners.try_reserve(n).map_err(|_| "reflection too large")?;
            sides.try_reserve(n).map_err(|_| "reflection too large")?;
            corners.push(start);
            corners.extend((start + 1..end).rev());
            sides.extend((start..end).rev());
        }
        Ok(Self {
            corners,
            sides,
            axes,
        })
    }
}
impl ReflectedCopy {
    /// Append a separate reflection, keeping the first corner of every ring.
    /// Input is geometry only; callers transfer channels using the receipts.
    ///
    /// ```
    /// use sculta_core::{mesh::PolyMesh,math::Vec3,spatial::ReflectedCopy};
    /// let mut m=PolyMesh::new();
    /// m.verts=vec![Vec3::new(1.,0.,0.),Vec3::new(2.,0.,0.),Vec3::new(2.,1.,0.)];
    /// m.add_face(vec![0,1,2],0,None);
    /// let out=ReflectedCopy::from_geometry(&m,0).unwrap();
    /// assert_eq!(out.mesh.faces[1].verts.as_slice(),[3,5,4]);
    /// assert_eq!(out.channels.corners,[0,2,1]);
    /// assert_eq!(out.channels.sides,[2,1,0]);
    /// ```
    pub fn from_geometry(mesh: &crate::mesh::PolyMesh, axis: usize) -> Result<Self, String> {
        let &label = ['x', 'y', 'z'].get(axis).ok_or("unknown reflection axis")?;
        let mut source = crate::mesh::PolyMesh::new();
        source.verts = mesh.verts.clone();
        for face in &mesh.faces {
            if face.verts.len() < 3 || face.verts.iter().any(|&v| v >= mesh.verts.len()) {
                return Err("invalid reflection polygon".into());
            }
            source.add_face(face.verts.clone(), 0, None);
        }
        let other = crate::ops::mirror_mesh(&source, label, false, 0)?;
        let channels = ReflectionChannels::new(other.faces.iter().map(|f| f.verts.len()), axis)?;
        Ok(Self {
            mesh: join_reflected(source, other),
            channels,
        })
    }
}

/// Reject repeated connected geometry between separate copies at f32
/// precision. Compare directed rings up to rotation. Adjacent floats
/// count only for overlapping volumes so a flush joint remains valid.
pub fn check_copy_shells(mesh: &crate::mesh::PolyMesh, stride: usize) -> Result<(), String> {
    use std::collections::HashMap;
    if stride == 0 || mesh.faces.is_empty() || mesh.faces.len() % stride != 0 {
        return Err("invalid copy boundaries".into());
    }
    let groups = crate::boundary::vertex_face_groups(
        mesh.verts.len(),
        mesh.faces.iter().map(|f| f.verts.as_slice()),
    )?;
    // Signed ranks identify both zeros and place subnormals on either side.
    let rank = |v: f64| {
        let x = v as f32;
        if !x.is_finite() {
            return Err("non-finite packed position".to_string());
        }
        let k = x.abs().to_bits() as i32;
        Ok(if x < 0. { -k } else { k })
    };
    type Key = [i32; 3];
    let points = mesh
        .verts
        .iter()
        .map(|p| Ok([rank(p.x)?, rank(p.y)?, rank(p.z)?]))
        .collect::<Result<Vec<Key>, String>>()?;
    struct Shell {
        owner: usize,
        loops: Vec<Vec<Key>>,
        lo: Key,
        hi: Key,
    }
    let mut table: HashMap<Key, Vec<Shell>> = HashMap::new();
    for group in groups {
        let owner = group[0] / stride;
        let mut loops = Vec::new();
        let mut lo = [i32::MAX; 3];
        let mut hi = [i32::MIN; 3];
        for f in group {
            if f / stride != owner {
                return Err("copies share point identities".into());
            }
            let mut row: Vec<_> = mesh.faces[f].verts.iter().map(|&v| points[v]).collect();
            for p in &row {
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
            let first = row.iter().enumerate().min_by_key(|(_, p)| *p).unwrap().0;
            row.rotate_left(first);
            loops.push(row);
        }
        loops.sort_unstable();
        let anchor = loops[0][0];
        for x in -1..=1 {
            for y in -1..=1 {
                for z in -1..=1 {
                    let key = [anchor[0] + x, anchor[1] + y, anchor[2] + z];
                    for other in table.get(&key).into_iter().flatten() {
                        if other.owner == owner || other.loops.len() != loops.len() {
                            continue;
                        }
                        let overlap =
                            (0..3).all(|k| hi[k].min(other.hi[k]) > lo[k].max(other.lo[k]));
                        if loops == other.loops
                            || (overlap
                                && loops.iter().zip(&other.loops).all(|(a, b)| {
                                    a.len() == b.len()
                                        && a.iter()
                                            .flatten()
                                            .zip(b.iter().flatten())
                                            .all(|(&u, &v)| u.abs_diff(v) <= 1)
                                }))
                        {
                            return Err("a copy duplicates an entire connected component".into());
                        }
                    }
                }
            }
        }
        table.entry(anchor).or_default().push(Shell {
            owner,
            loops,
            lo,
            hi,
        });
    }
    Ok(())
}

/// Check an ordered positive-X array after conversion to packed points.
/// Keep the original unchanged and snap only the new X coordinates for
/// fixed-decimal exchange. Recheck separation on the final f32 values.
pub fn packed_x_array(
    source: &crate::mesh::PolyMesh,
    output: &mut crate::mesh::PolyMesh,
    count: usize,
    step: f64,
) -> Result<(), String> {
    let n = source.verts.len();
    if n == 0
        || source.faces.is_empty()
        || count < 2
        || !step.is_finite()
        || step <= 0.
        || n.checked_mul(count) != Some(output.verts.len())
        || source.faces.len().checked_mul(count) != Some(output.faces.len())
    {
        return Err("invalid linear array dimensions".into());
    }
    let ordered = crate::ops::array_linear_bounded(
        source,
        count,
        Vec3::new(step, 0., 0.),
        false,
        output.faces.len(),
        0,
    )?;
    if ordered
        .faces
        .iter()
        .zip(&output.faces)
        .any(|(a, b)| a.verts != b.verts)
        || ordered
            .verts
            .iter()
            .zip(&output.verts)
            .any(|(a, b)| a.to_array().map(|x| x as f32 as f64) != b.to_array())
    {
        return Err("array changed ordered points or face corners".into());
    }
    let mut last = f32::NEG_INFINITY;
    let mut packed = Vec::with_capacity(output.verts.len());
    for (i, piece) in output.verts.chunks_exact(n).enumerate() {
        let mut next = f32::NEG_INFINITY;
        for p in piece {
            let x = if i == 0 {
                p.x
            } else {
                crate::quad_ring::obj_position(*p)[0]
            };
            if !x.is_finite() || (x as f32) <= last || (p.x as f32) <= last {
                return Err("array copies touch at packed precision".into());
            }
            next = next.max(x as f32);
            packed.push(x);
        }
        last = next;
    }
    for (point, x) in output.verts.iter_mut().zip(packed) {
        point.x = x;
    }
    Ok(())
}

/// Placement of disconnected, strictly separated copies. A mirror
/// transform returns only the reflected piece from the operation. An
/// array returns all pieces. Call `join_result` on those raw results.
#[derive(Clone, Copy)]
pub struct CopyPlacement {
    pub offset: Vec3,
    pub scale: Vec3,
    count: usize,
    mirror: Option<usize>,
}
impl CopyPlacement {
    pub fn separate(
        points: &[Vec3],
        count: usize,
        step: Vec3,
        margin: f64,
    ) -> Result<Self, String> {
        let size = Envelope::measure(points.iter().copied())?.size;
        if count < 2
            || count > 256
            || !margin.is_finite()
            || margin < 0.
            || !step.is_finite()
            || !step
                .to_array()
                .iter()
                .zip(size.to_array())
                .any(|(s, w)| s.abs() > w + margin)
        {
            return Err("separate the copy bounds along at least one axis".into());
        }
        Ok(Self {
            offset: step,
            scale: Vec3::new(1., 1., 1.),
            count,
            mirror: None,
        })
    }
    pub fn reflected(
        points: &[Vec3],
        axis: usize,
        plane: f64,
        margin: f64,
    ) -> Result<Self, String> {
        let bounds = Envelope::measure(points.iter().copied())?.bounds;
        if axis >= 3
            || !(plane * 2.).is_finite()
            || !margin.is_finite()
            || margin < 0.
            || (bounds.min.to_array()[axis] - margin <= plane
                && plane <= bounds.max.to_array()[axis] + margin)
        {
            return Err("keep the plane clear of the original solid".into());
        }
        let mut offset = [0.; 3];
        offset[axis] = 2. * plane;
        let mut scale = [1.; 3];
        scale[axis] = -1.;
        Ok(Self {
            offset: Vec3::from_array(offset),
            scale: Vec3::from_array(scale),
            count: 2,
            mirror: Some(axis),
        })
    }
    /// Verify every directed corner of an evaluated copy even after
    /// renumbering. Keep the actual positions and restore just the start
    /// of each mirrored ring for per-corner transfer.
    ///
    /// ```
    /// use sculta_core::{primitives::make_box,spatial::CopyPlacement,ops,math::Vec3};
    /// let mut m=make_box(1.,1.,1.,1);
    /// m.translate(Vec3::X*2.);
    /// let p=CopyPlacement::reflected(&m.verts,0,0.5,0.).unwrap();
    /// let mut raw=ops::mirror_mesh(&m,'x',false,0).unwrap();
    /// raw.translate(p.offset);
    /// let full=p.join_result(&m,raw,0.,0.).unwrap();
    /// assert_eq!(full.verts.len(),2*m.verts.len());
    /// ```
    pub fn join_result(
        &self,
        source: &crate::mesh::PolyMesh,
        raw: crate::mesh::PolyMesh,
        abs: f64,
        rel: f64,
    ) -> Result<crate::mesh::PolyMesh, String> {
        if !abs.is_finite() || abs < 0. || !rel.is_finite() || rel < 0. {
            return Err("invalid packing tolerance".into());
        }
        let expected = if let Some(axis) = self.mirror {
            let mut copy = crate::ops::mirror_mesh(source, ['x', 'y', 'z'][axis], false, 0)?;
            copy.translate(self.offset);
            copy
        } else {
            crate::ops::array_linear_bounded(
                source,
                self.count,
                self.offset,
                false,
                raw.faces.len(),
                0,
            )?
        };
        let map = ordered_sources(&expected, &raw).ok_or("copy changed ordered topology")?;
        for (p, i) in raw.verts.iter().zip(map) {
            let q = expected.verts[i];
            if !p.is_finite()
                || !q.is_finite()
                || p.to_array()
                    .iter()
                    .zip(q.to_array())
                    .any(|(a, b)| (a - b).abs() > abs + rel * b.abs())
            {
                return Err("copy changed directed corner positions".into());
            }
        }
        if self.mirror.is_none() {
            return Ok(raw);
        }
        Ok(join_reflected(source.clone(), raw))
    }
}
fn join_reflected(
    mut original: crate::mesh::PolyMesh,
    mut raw: crate::mesh::PolyMesh,
) -> crate::mesh::PolyMesh {
    for f in &mut raw.faces {
        f.verts.rotate_right(1);
        if f.uvs.len() == f.verts.len() {
            f.uvs.rotate_right(1);
        }
        if f.colors.len() == f.verts.len() {
            f.colors.rotate_right(1);
        }
    }
    original.append_mesh(&raw);
    original
}

/// Separate inherited corner attributes from identities. Copies have
/// polygon donors but only the unmodified first piece keeps source IDs.
pub struct CopyReceipt {
    pub parents: Vec<usize>,
    pub starts: Vec<(usize, usize)>,
    pub retained_points: Vec<(usize, usize)>,
    pub retained_faces: Vec<(usize, usize)>,
}
impl CopyReceipt {
    pub fn verify(
        source: &crate::mesh::PolyMesh,
        output: &crate::mesh::PolyMesh,
        count: usize,
    ) -> Result<Self, String> {
        let n = source.verts.len();
        let m = source.faces.len();
        if n == 0
            || m == 0
            || count < 2
            || n.checked_mul(count) != Some(output.verts.len())
            || m.checked_mul(count) != Some(output.faces.len())
            || source.verts != output.verts[..n]
            || source
                .faces
                .iter()
                .zip(&output.faces)
                .any(|(a, b)| a.verts != b.verts)
        {
            return Err("copy changed the original topology or positions".into());
        }
        check_copy_shells(output, m)?;
        let mut parents = Vec::with_capacity(output.faces.len());
        let mut starts = std::collections::BTreeMap::new();
        for (i, face) in output.faces.iter().enumerate() {
            let parent = i % m;
            let donor = &source.faces[parent];
            if donor.verts.len() != face.verts.len() || face.verts.iter().any(|&v| v / n != i / m) {
                return Err("unexpected copy polygon boundaries".into());
            }
            if starts
                .insert(face.verts[0], donor.verts[0])
                .is_some_and(|id| id != donor.verts[0])
            {
                return Err("ambiguous first corner correspondence".into());
            }
            parents.push(parent);
        }
        Ok(Self {
            parents,
            starts: starts.into_iter().collect(),
            retained_points: (0..n).map(|i| (i, i)).collect(),
            retained_faces: (0..m).map(|i| (i, i)).collect(),
        })
    }
}

impl CopyReceipt {
    /// Recover the full attribute lineage of evaluated copies. Persistent IDs
    /// are kept separately. A reflected shell may reorder its local points.
    pub fn attribute_origins(
        source: &crate::mesh::PolyMesh,
        output: &crate::mesh::PolyMesh,
        reflection_axis: Option<usize>,
    ) -> Result<(Vec<usize>, Vec<usize>), String> {
        let n = source.verts.len();
        if n == 0 {
            return Err("Missing source vertices".into());
        }
        let count = output.verts.len() / n;
        let receipt = Self::verify(source, output, count)?;
        let mut points = Vec::with_capacity(output.verts.len());
        if let Some(axis) = reflection_axis {
            if count != 2 || axis > 2 {
                return Err("Expected one reflected shell".into());
            }
            let mut other = crate::mesh::PolyMesh::new();
            other.verts.extend_from_slice(&output.verts[n..]);
            for face in &output.faces[source.faces.len()..] {
                // verify guarantees that every index belongs to this shell.
                let local: Vec<_> = face.verts.iter().map(|&v| v - n).collect();
                other.add_face(local, 0, None);
            }
            let (reflected, _) = ReflectionChannels::between(source, &other, axis)?;
            points.extend(0..n);
            points.extend(reflected);
        } else {
            points.extend((0..n).cycle().take(output.verts.len()));
        }
        Ok((points, receipt.parents))
    }
}

impl ReflectionChannels {
    /// Match one reflected mesh with exact coordinates. First corners may
    /// rotate, but the polygon sequence and the reversed winding must hold.
    /// Returns target-to-source point indices and flattened channel donors.
    ///
    /// ```
    /// use sculta_core::{primitives::make_box,spatial::ReflectionChannels,ops};
    /// let m=make_box(1.,1.,1.,1);
    /// let r=ops::mirror_mesh(&m,'x',false,0).unwrap();
    /// let (_,channels)=ReflectionChannels::between(&m,&r,0).unwrap();
    /// assert_eq!(&channels.corners[..4],&[3,2,1,0]);
    /// assert_eq!(&channels.sides[..4],&[2,1,0,3]);
    /// ```
    pub fn between(
        source: &crate::mesh::PolyMesh,
        output: &crate::mesh::PolyMesh,
        axis: usize,
    ) -> Result<(Vec<usize>, Self), String> {
        use std::collections::{HashMap, HashSet};
        let n = source.verts.len();
        if n == 0
            || n != output.verts.len()
            || source.faces.is_empty()
            || source.faces.len() != output.faces.len()
        {
            return Err("reflection changed mesh size".into());
        }
        let mut map = Self::new(source.faces.iter().map(|f| f.verts.len()), axis)?;
        let key = |v: Vec3| v.to_array().map(|x| if x == 0. { 0 } else { x.to_bits() });
        let points = signed_axes(&source.verts, map.axes)?;
        let mut index: HashMap<_, _> = points
            .into_iter()
            .enumerate()
            .map(|(i, p)| (key(p), i))
            .collect();
        if index.len() != n {
            return Err("ambiguous reflected point".into());
        }
        let vertices = output
            .verts
            .iter()
            .map(|p| {
                index
                    .remove(&key(*p))
                    .ok_or_else(|| "reflection has no exact point bijection".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut covered = vec![false; n];
        let mut seen = HashSet::new();
        let mut offset = 0;
        for (a, b) in source.faces.iter().zip(&output.faces) {
            let size = a.verts.len();
            let mut ids = a.verts.to_vec();
            ids.sort_unstable();
            if size != b.verts.len() || ids.windows(2).any(|p| p[0] == p[1]) || !seen.insert(ids) {
                return Err("expected distinct reflection polygons".into());
            }
            let start = a
                .verts
                .iter()
                .position(|v| Some(v) == vertices.get(b.verts[0]))
                .ok_or("missing reflected first corner")?;
            let corners = &mut map.corners[offset..offset + size];
            corners.rotate_right(start);
            map.sides[offset..offset + size].rotate_right(start);
            for (&to, &corner) in b.verts.iter().zip(corners.iter()) {
                let from = a.verts[corner - offset];
                if vertices.get(to) != Some(&from) {
                    return Err("reflection did not reverse the directed loop".into());
                }
                covered[from] = true;
            }
            offset += size;
        }
        if covered.contains(&false) {
            return Err("unreferenced reflection vertex".into());
        }
        Ok((vertices, map))
    }
}

/// Verify a supplied sequence of diagonal scales. The factors come
/// from the operation, never from a fit to the resulting point bounds.
/// Every point must admit the same translation within packing error.
///
/// ```
/// use sculta_core::{spatial::ordered_scale_change,primitives::make_box,math::Vec3};
/// let a=make_box(1.,1.,1.,1);
/// let mut b=a.clone();
/// let scale=Vec3::new(1.5,0.75,1.25);
/// b.scale(scale); b.translate(Vec3::X);
/// assert_eq!(ordered_scale_change(&a,&b,&[],&[scale],1e-6),Some(scale));
/// b.verts[0].y+=0.01;
/// assert_eq!(ordered_scale_change(&a,&b,&[],&[scale],1e-6),None);
/// ```
pub fn ordered_scale_change(
    source: &crate::mesh::PolyMesh,
    output: &crate::mesh::PolyMesh,
    before: &[Vec3],
    after: &[Vec3],
    epsilon: f64,
) -> Option<Vec3> {
    if !epsilon.is_finite()
        || epsilon < 0.
        || source.verts.len() != output.verts.len()
        || source.faces.len() != output.faces.len()
        || source
            .faces
            .iter()
            .zip(&output.faces)
            .any(|(a, b)| a.verts != b.verts)
    {
        return None;
    }
    let product = |rows: &[Vec3]| {
        rows.iter().fold([1.; 3], |acc, v| {
            std::array::from_fn::<_, 3, _>(|k| acc[k] * v.to_array()[k])
        })
    };
    let a = product(before);
    let b = product(after);
    let ratio = std::array::from_fn::<_, 3, _>(|k| b[k] / a[k]);
    if ratio == [1.; 3] || a.iter().chain(&ratio).any(|&v| !v.is_finite() || v <= 0.) {
        return None;
    }
    let residuals = source.verts.iter().zip(&output.verts).map(|(p, q)| {
        Vec3::from_array(std::array::from_fn(|i| {
            q.to_array()[i] - ratio[i] * p.to_array()[i]
        }))
    });
    let spread = Envelope::measure(residuals).ok()?.size.to_array();
    (0..3)
        .all(|k| spread[k] <= epsilon * (1. + ratio[k]))
        .then_some(Vec3::from_array(ratio))
}

/// Decide which directly matched split directions may survive a shape
/// edit. Nonmatching corners have no donor and need a separate sample.
/// Exact plane and direction equality prevent approximate matches from
/// overwriting a custom split normal.
pub fn supported_directions(
    source: &[[f64; 3]],
    output: &[[f64; 3]],
    sizes: &[usize],
    donors: &[Option<usize>],
    authored: &[[f32; 3]],
    display: &[[f32; 3]],
    fixed_plane: bool,
    tolerance: f64,
) -> Result<Vec<bool>, String> {
    let count = output.len();
    if count == 0
        || sizes.iter().any(|&v| v < 3)
        || sizes.iter().try_fold(0usize, |n, &k| n.checked_add(k)) != Some(count)
        || authored.len() != count
        || display.len() != count
        || donors.len() != count
        || donors.iter().flatten().any(|&i| i >= source.len())
        || !tolerance.is_finite()
        || tolerance < 0.
        || !source.iter().chain(output).flatten().all(|v| v.is_finite())
    {
        return Err("invalid support samples".into());
    }
    let mut keep = Vec::with_capacity(count);
    for &size in sizes {
        let start = keep.len();
        let span = start..start + size;
        let complete = donors[span.clone()].iter().all(Option::is_some);
        if !complete {
            keep.extend(span.map(|i| donors[i].is_none()));
            continue;
        }
        let at = |i: usize| Vec3::from_array(source[donors[i].unwrap()]);
        let to = |i: usize| Vec3::from_array(output[i]);
        let normal = |p: [f32; 3]| Vec3::from_array(p.map(f64::from));
        let translated =
            Envelope::measure(span.clone().map(|i| to(i) - at(i)))?.longest <= tolerance;
        let flat = || {
            let n = normal(display[start]);
            if !n.is_finite()
                || (n.len() - 1.).abs() > 1e-6
                || span.clone().any(|i| display[i] != display[start])
            {
                return false;
            }
            let same = span.clone().all(|i| authored[i] == display[i]);
            if !same && (!fixed_plane || span.clone().any(|i| (to(i) - at(i)).dot(n) != 0.)) {
                return false;
            }
            let oriented = |sample: &dyn Fn(usize) -> Vec3| {
                let origin = sample(start);
                span.clone().all(|i| (sample(i) - origin).dot(n) == 0.)
                    && Vec3::from_array(crate::boundary::polygon_vector(
                        span.clone().map(|i| sample(i).to_array()),
                        true,
                    ))
                    .dot(n)
                        > 0.
            };
            oriented(&at) && oriented(&to)
        };
        let retained = translated || flat();
        keep.resize(start + size, retained);
    }
    Ok(keep)
}

/// Rules for carrying sampled directions across an edit.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DirectionEdit {
    Sample,
    FixedPlane,
    ReverseQuads,
    Reflected,
    Scaled,
}

/// Resolve sampled split normals in destination corner order. A reversed
/// quad must keep the original first corner and positions. Scaled and
/// reflected samples are already transformed and cannot be regenerated.
///
/// ```
/// use sculta_core::spatial::{resolve_directions,DirectionEdit};
/// let a=[[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]];
/// let order=[0,3,2,1];
/// let changed=resolve_directions(&a,&order.map(|i|a[i]),&[4],&[4],&order.map(Some),
///     vec![[0.,0.,1.];4],&[[0.,0.,-1.];4],vec![true;4],&[],DirectionEdit::ReverseQuads,1e-6).unwrap();
/// assert_eq!(changed,(vec![[0.,0.,-1.];4],vec![true;4]));
/// ```
pub fn resolve_directions(
    source: &[[f64; 3]],
    output: &[[f64; 3]],
    original: &[usize],
    sizes: &[usize],
    donors: &[Option<usize>],
    mut normals: Vec<[f32; 3]>,
    display: &[[f32; 3]],
    mut valid: Vec<bool>,
    walls: &[usize],
    edit: DirectionEdit,
    tolerance: f64,
) -> Result<(Vec<[f32; 3]>, Vec<bool>), String> {
    use DirectionEdit::*;
    let count = output.len();
    if sizes.iter().try_fold(0usize, |n, &k| n.checked_add(k)) != Some(count)
        || valid.len() != count
        || normals.len() != count
        || display.len() != count
        || donors.len() != count
        || original.iter().any(|&v| v < 3)
        || original.iter().try_fold(0usize, |n, &k| n.checked_add(k)) != Some(source.len())
        || !display
            .iter()
            .chain(&normals)
            .flatten()
            .all(|v| v.is_finite())
    {
        return Err("invalid direction streams".into());
    }
    let ordered = original == sizes && donors.iter().enumerate().all(|(i, &v)| v == Some(i));
    if edit == Scaled && (!ordered || !valid.iter().all(|&v| v) || !walls.is_empty()) {
        return Err("scale requires ordered normals".into());
    }
    if edit == ReverseQuads {
        if original != sizes
            || sizes.iter().any(|&v| v != 4)
            || source.len() != count
            || !valid.iter().all(|&v| v)
        {
            return Err("expected complete quad normals".into());
        }
        let mut flipped = Vec::new();
        let quad = RingReversal::new(4).unwrap();
        for i in (0..count).step_by(4) {
            let reverse = donors[i + 1] == Some(i + 3);
            for j in i..i + 4 {
                let prior = if reverse { i + quad.corners[j - i] } else { j };
                if donors[j] != Some(prior) || output[j] != source[prior] {
                    return Err("invalid reversed quad".into());
                }
                if reverse {
                    normals[j] = normals[j].map(|v| -v);
                    flipped.push(j);
                }
            }
        }
        // Preserve exact flat display zeros for a wholly geometric reversal.
        if flipped.iter().all(|&i| normals[i] == display[i]) {
            for i in flipped {
                normals[i] = display[i];
            }
        }
    }
    if edit != Scaled {
        let keep = supported_directions(
            source,
            output,
            sizes,
            donors,
            &normals,
            display,
            edit == FixedPlane && ordered,
            tolerance,
        )?;
        for (v, k) in valid.iter_mut().zip(keep) {
            *v &= k;
        }
    }
    let mut wall = vec![false; sizes.len()];
    for &i in walls {
        *wall.get_mut(i).ok_or("unknown wall")? = true;
    }
    let vector = |v: [f32; 3]| Vec3::from_array(v.map(f64::from));
    let mut i = 0;
    for (&size, is_wall) in sizes.iter().zip(wall) {
        for _ in 0..size {
            let g = vector(display[i]);
            if is_wall {
                normals[i] = display[i];
                valid[i] = (g.len() - 1.).abs() <= 1e-6;
            } else {
                let n = vector(normals[i]);
                let length = n.len();
                valid[i] &= length > 1e-8 && n.dot(g) > 0.;
                let normalize = (length - 1.).abs() > 1e-6;
                if matches!(edit, Scaled | Reflected) && (!valid[i] || normalize) {
                    return Err("cannot preserve transformed normal".into());
                }
                if !valid[i] {
                    normals[i] = display[i];
                } else if normalize {
                    normals[i] = (n / length).to_array().map(|v| v as f32);
                }
            }
            i += 1;
        }
    }
    Ok((normals, valid))
}

/// Source indices for a reversal that keeps the first corner in place.
/// An outgoing edge takes its flag from the preceding source corner.
#[derive(Debug)]
pub struct RingReversal {
    pub corners: Vec<usize>,
    pub outgoing: Vec<usize>,
}

impl RingReversal {
    /// Reverse winding in place while preserving the original corner zero.
    pub fn reverse_corners<T>(values: &mut [T]) {
        if let Some((_, tail)) = values.split_first_mut() {
            tail.reverse();
        }
    }
    /// Reverse the outgoing edge stream of a ring anchored at corner zero.
    pub fn reverse_edges<T>(values: &mut [T]) {
        values.reverse();
    }

    /// ```
    /// use sculta_core::spatial::RingReversal;
    /// let r=RingReversal::new(4).unwrap();
    /// assert_eq!(r.corners,[0,3,2,1]);
    /// assert_eq!(r.outgoing,[3,2,1,0]);
    /// ```
    pub fn new(size: usize) -> Option<Self> {
        if size < 3 {
            return None;
        }
        let mut corners: Vec<_> = (0..size).collect();
        let mut outgoing = corners.clone();
        Self::reverse_corners(&mut corners);
        Self::reverse_edges(&mut outgoing);
        Some(Self { corners, outgoing })
    }

    /// Transfer geometric flat samples only. A smooth vector needs its own
    /// rule for sharing across the seam and is rejected here.
    pub fn flat_normals(
        &self,
        points: &[[f64; 3]],
        normals: &[[f64; 3]],
        tolerance: f64,
    ) -> Result<Vec<[f64; 3]>, String> {
        if !tolerance.is_finite()
            || !(0.0..1.0).contains(&tolerance)
            || points.len() != self.corners.len()
            || points.len() != normals.len()
            || self.corners.iter().any(|&i| i >= points.len())
        {
            return Err("invalid flat samples".into());
        }
        let normal = ring_unit(points)?.to_array();
        if normals.iter().any(|n| {
            n.iter()
                .zip(normal)
                .any(|(&a, b)| !a.is_finite() || (a - b).abs() > tolerance)
        }) {
            return Err("cannot reverse non-geometric normals".into());
        }
        Ok(self
            .corners
            .iter()
            .map(|&i| normals[i].map(|v| -v))
            .collect())
    }
}
/// Check the signs of oriented area vectors on consecutive quad rows.
/// Only a declared whole range may change sides.
pub fn check_quad_turns(
    before: &[[f64; 3]],
    after: &[[f64; 3]],
    reversed: std::ops::Range<usize>,
) -> Result<(), String> {
    if before.is_empty()
        || before.len() != after.len()
        || before.len() % 4 != 0
        || reversed.start > reversed.end
        || reversed.end > before.len() / 4
    {
        return Err("invalid quad range".into());
    }
    let area = |row: &[[f64; 3]]| {
        Vec3::from_array(crate::boundary::polygon_vector(row.iter().copied(), true))
    };
    for (i, (a, b)) in before
        .chunks_exact(4)
        .zip(after.chunks_exact(4))
        .enumerate()
    {
        let dot = area(a).dot(area(b));
        if !dot.is_finite() || dot == 0. || (dot < 0.) != reversed.contains(&i) {
            return Err("unexpected change of quad orientation".into());
        }
    }
    Ok(())
}

/// Validate outward unit samples on ordered quads, reporting whether
/// every value is the exact geometric direction. A split direction is
/// permitted only by callers that retain the original supporting plane.
///
/// ```
/// use sculta_core::spatial::geometric_quad_samples;
/// let p=[[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]];
/// let mut n=[[0.,0.,1.];4];
/// assert_eq!(geometric_quad_samples(&p,&n,1e-6),Ok(true));
/// n[1]=[0.,0.6,0.8];
/// assert_eq!(geometric_quad_samples(&p,&n,1e-6),Ok(false));
/// n[1]=[0.,0.,-1.];
/// assert!(geometric_quad_samples(&p,&n,1e-6).is_err());
/// ```
pub fn geometric_quad_samples(
    corners: &[[f64; 3]],
    normals: &[[f64; 3]],
    epsilon: f64,
) -> Result<bool, String> {
    if corners.is_empty()
        || corners.len() != normals.len()
        || corners.len() % 4 != 0
        || !(0.0..1.0).contains(&epsilon)
    {
        return Err("invalid quad samples".into());
    }
    let mut exact = true;
    for (ring, rows) in corners.chunks_exact(4).zip(normals.chunks_exact(4)) {
        let direction = ring_unit(ring)?;
        for &row in rows {
            let n = Vec3::from_array(row);
            if !n.is_finite() || (n.len() - 1.).abs() > epsilon || n.dot(direction) <= epsilon {
                return Err("expected outward unit corner normals".into());
            }
            exact &= row == direction.to_array();
        }
    }
    Ok(exact)
}

fn ring_unit(points: &[[f64; 3]]) -> Result<Vec3, String> {
    let area = Vec3::from_array(crate::boundary::polygon_vector(
        points.iter().copied(),
        true,
    ));
    let length = area.len();
    if !length.is_finite() || length == 0. {
        return Err("degenerate face".into());
    }
    Ok(area / length)
}

/// Verify a subset of quads with anchored corner order. Return the
/// corresponding outgoing edge labels and signed normal samples.
///
/// ```
/// use sculta_core::spatial::quad_donors;
/// let n=[[0.,0.,1.];8];
/// let (turned,edges,v)=quad_donors(2,&[1],&[4,7,6,5],Some(&n)).unwrap();
/// assert!(turned);
/// assert_eq!(edges,[7,6,5,4]);
/// assert_eq!(v.unwrap()[0],[0.,0.,-1.]);
/// assert!(quad_donors(2,&[0],&[0,7,6,5],None).is_err());
/// ```
pub fn quad_donors(
    count: usize,
    parents: &[usize],
    corners: &[usize],
    normals: Option<&[[f32; 3]]>,
) -> Result<(bool, Vec<usize>, Option<Vec<[f32; 3]>>), String> {
    let limit = count.checked_mul(4).ok_or("invalid quad count")?;
    if parents.is_empty()
        || parents.len().checked_mul(4) != Some(corners.len())
        || normals.is_some_and(|samples| samples.len() != limit)
    {
        return Err("invalid quad streams".into());
    }
    let quad = RingReversal::new(4).unwrap();
    let mut edges = Vec::with_capacity(corners.len());
    let mut values = normals.map(|_| Vec::with_capacity(corners.len()));
    let mut turned = false;
    let mut used = std::collections::BTreeSet::new();
    for (&face, row) in parents.iter().zip(corners.chunks_exact(4)) {
        if face >= count || !used.insert(face) {
            return Err("invalid or repeated donor".into());
        }
        let start = 4 * face;
        let reverse = row[1] == start + quad.corners[1];
        turned |= reverse;
        for (j, &i) in row.iter().enumerate() {
            if i != start + if reverse { quad.corners[j] } else { j } {
                return Err("unexpected directed donor".into());
            }
            edges.push(start + if reverse { quad.outgoing[j] } else { j });
            if let (Some(samples), Some(out)) = (normals, values.as_mut()) {
                let n = samples[i];
                if !n.iter().all(|v| v.is_finite()) {
                    return Err("invalid normal".into());
                }
                out.push(if reverse { n.map(|v| -v) } else { n });
            }
        }
    }
    Ok((turned, edges, values))
}

/// Check a band returned by FaceBand::replacement against the original
/// split normals. The last two corners of each side touch
/// the cap in reverse order. Copy their explicit directions only when
/// the entire original chart survives and both samples face outward.
/// Straight lifts can have a tangent cap sample on a perpendicular side.
///
/// ```
/// use sculta_core::{boundary::FaceBand, spatial::band_directions};
/// let band = FaceBand{cap:4,start:1,walls:vec![0,1,2,3]};
/// let mut corners=vec![[0.,0.8,0.6];16];
/// corners.extend([[0.,1.,0.];4]);
/// let out=band_directions(&band,0,&[0,4],&[0,4,8,12,16,20],&[None;20],
///     &[[0.,1.,0.];4],&corners,&[false;16].into_iter().chain([true;4]).collect::<Vec<_>>(),
///     &[[0.,0.8,0.6];4],true).unwrap();
/// assert_eq!(&out[..4],&[[0.,0.8,0.6],[0.,0.8,0.6],[0.,1.,0.],[0.,1.,0.]]);
/// let mut lift=vec![[1.,0.,0.];16];
/// lift.extend([[0.,1.,0.];4]);
/// let side=band_directions(&band,0,&[0,4],&[0,4,8,12,16,20],&[None;20],
///     &[[0.,1.,0.];4],&lift,&[false;16].into_iter().chain([true;4]).collect::<Vec<_>>(),
///     &[[1.,0.,0.];4],false).unwrap();
/// assert_eq!(&side[..4],&[[1.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,1.,0.]]);
/// ```
pub fn band_directions(
    band: &crate::boundary::FaceBand,
    donor: usize,
    starts: &[usize],
    offsets: &[usize],
    gather: &[Option<usize>],
    authored: &[[f32; 3]],
    normals: &[[f32; 3]],
    valid: &[bool],
    axes: &[[f64; 3]],
    recessed: bool,
) -> Option<Vec<[f32; 3]>> {
    let n = band.walls.len();
    let layout = |rows: &[usize], count| {
        rows.first() == Some(&0)
            && rows.last() == Some(&count)
            && rows
                .windows(2)
                .all(|pair| pair[1].checked_sub(pair[0]).is_some_and(|k| k >= 3))
    };
    if n < 3
        || band.start >= n
        || n != axes.len()
        || recessed && n != 4
        || !layout(starts, authored.len())
        || !layout(offsets, normals.len())
        || valid.len() != normals.len()
        || gather.len() != normals.len()
        || donor >= starts.len() - 1
        || band.cap >= offsets.len() - 1
        || starts[donor + 1] - starts[donor] != n
        || offsets[band.cap + 1] - offsets[band.cap] != n
    {
        return None;
    }
    let cap = offsets[band.cap];
    let mut donors = gather.to_vec();
    let mut out = normals.to_vec();
    for i in 0..n {
        let j = starts[donor] + (band.start + i) % n;
        donors[cap + i] = Some(j);
        if recessed && authored[j] == out[cap + i] {
            out[cap + i] = authored[j];
        }
    }
    let mut wall = vec![false; normals.len()];
    for (i, &j) in band.walls.iter().enumerate() {
        if j == band.cap
            || j >= offsets.len() - 1
            || offsets[j + 1] - offsets[j] != 4
            || wall[offsets[j]]
        {
            return None;
        }
        let axis = Vec3::from_array(axes[i]);
        if !axis.is_finite() || (axis.len() - 1.).abs() > 1e-6 {
            return None;
        }
        for k in 0..4 {
            let p = offsets[j] + k;
            wall[p] = true;
            if normals[p]
                .iter()
                .zip(axes[i])
                .any(|(&a, b)| !a.is_finite() || (f64::from(a) - b).abs() > 1e-6)
            {
                return None;
            }
            if k >= 2 {
                let sample = out[cap + (i + 3 - k) % n];
                let v = Vec3::from_array(sample.map(f64::from));
                let facing = v.dot(axis);
                let tangent = !recessed && facing.abs() <= 1e-6;
                if !v.is_finite() || (v.len() - 1.).abs() > 1e-6 || (!tangent && facing <= 1e-6) {
                    return None;
                }
                out[p] = sample;
            }
        }
    }
    let mut used = vec![false; authored.len()];
    for i in 0..out.len() {
        if wall[i] == valid[i] {
            return None;
        }
        if wall[i] {
            continue;
        }
        let j = donors[i]?;
        if *used.get(j)? || authored[j].map(f32::to_bits) != out[i].map(f32::to_bits) {
            return None;
        }
        used[j] = true;
    }
    used.into_iter().all(|v| v).then_some(out)
}

/// Verify one continuous affine chart across two adjacent quads and the
/// result of a shared inset. Source and target are in directed corner
/// order. The first six target faces form the rim, then two cap faces,
/// then all surviving faces in original order.
pub fn verify_patch_chart(
    before: &crate::mesh::PolyMesh,
    after: &crate::mesh::PolyMesh,
    ids: [usize; 2],
    original: &[[f32; 2]],
    current: &[[f32; 2]],
    fit_tol: f64,
    sample_tol: f64,
) -> Result<(), String> {
    let n = before.faces.len();
    if after.faces.len() != n + 6
        || after.verts.len() != before.verts.len() + 6
        || ids[0] == ids[1]
        || ids.iter().any(|&i| i >= n)
        || original.len() != 4 * n
        || current.len() != 4 * (n + 6)
        || !fit_tol.is_finite()
        || fit_tol < 0.
        || !sample_tol.is_finite()
        || sample_tol < 0.
        || original
            .iter()
            .chain(current)
            .flatten()
            .any(|v| !v.is_finite())
    {
        return Err("invalid patch chart layout".into());
    }
    for mesh in [before, after] {
        if mesh
            .faces
            .iter()
            .any(|f| f.verts.len() != 4 || f.verts.iter().any(|&i| i >= mesh.verts.len()))
            || mesh.verts.iter().any(|p| !p.is_finite())
        {
            return Err("expected finite quads".into());
        }
    }
    let coords = |p: [f32; 2]| Vec3::new(p[0] as f64, p[1] as f64, 0.);
    let origin = before.verts[before.faces[ids[0]].verts[0]];
    let base = coords(original[4 * ids[0]]);
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut samples = std::collections::BTreeMap::new();
    let mut patch = crate::mesh::PolyMesh::new();
    for i in ids {
        let q = &before.faces[i].verts;
        patch.add_face(q.to_vec(), 0, None);
        for (k, &v) in q.iter().enumerate() {
            let uv = original[4 * i + k];
            if samples.insert(v, uv).is_some_and(|old| old != uv) {
                return Err("patch crosses a UV seam".into());
            }
            x.push((before.verts[v] - origin).to_array());
            y.push((coords(uv) - base).to_array());
        }
    }
    let loops = patch.build_adjacency().cap_loops()?;
    if loops.len() != 1 || loops[0].vertices.len() != 6 || samples.len() != 6 {
        return Err("expected a six-sided patch".into());
    }
    let mut projected = x.clone();
    let (axes, lengths) = orthogonal_columns(&mut projected)?;
    let mut uv_columns = y.clone();
    let (_, uv_lengths) = orthogonal_columns(&mut uv_columns)?;
    let cutoff = |s: [f64; 3]| s.into_iter().fold(0., f64::max) * 8. * f64::EPSILON;
    let rank = |s: [f64; 3]| s.iter().filter(|&&v| v > cutoff(s)).count();
    if rank(lengths) != 2 || rank(uv_lengths) != 2 {
        return Err("expected rank two for positions and UVs".into());
    }
    let fit = column_fit(axes, lengths, cutoff(lengths), &projected, &y);
    let matrix = std::array::from_fn(|i| fit.map(|row| row[i]));
    let matches = |p: Vec3, q: Vec3, t: f64| {
        (p.mul_mat3(&matrix) - q)
            .to_array()
            .iter()
            .all(|v| v.abs() <= t)
    };
    if x.iter()
        .zip(&y)
        .any(|(&p, &q)| !matches(Vec3::from_array(p), Vec3::from_array(q), fit_tol))
    {
        return Err("inconsistent planar chart".into());
    }
    // Projection tolerances do not authorize a split at a shared point.
    let mut joined = std::collections::BTreeMap::new();
    for (j, f) in after.faces[..8].iter().enumerate() {
        for (k, &v) in f.verts.iter().enumerate() {
            let uv = current[4 * j + k];
            if joined.insert(v, uv).is_some_and(|other| other != uv) {
                return Err("discontinuous inset chart".into());
            }
            if !matches(
                after.verts[v] - origin,
                coords(uv) - base,
                sample_tol,
            ) {
                return Err("changed patch chart".into());
            }
        }
    }
    let border = &loops[0].vertices;
    let mut used = [false; 6];
    for (j, f) in after.faces[..6].iter().enumerate() {
        let mut found = (0..6).filter(|&i| {
            before.verts[border[i]] == after.verts[f.verts[0]]
                && before.verts[border[(i + 5) % 6]] == after.verts[f.verts[1]]
        });
        let i = found.next().ok_or("missing patch donor")?;
        if found.next().is_some()
            || std::mem::replace(&mut used[i], true)
            || current[4 * j] != samples[&border[i]]
            || current[4 * j + 1] != samples[&border[(i + 5) % 6]]
        {
            return Err("ambiguous or changed outer chart edge".into());
        }
    }
    for (j, i) in (0..n).filter(|i| !ids.contains(i)).enumerate() {
        let k = j + 8;
        if original[4 * i..4 * i + 4] != current[4 * k..4 * k + 4]
            || before.faces[i]
                .verts
                .iter()
                .zip(after.faces[k].verts.iter())
                .any(|(&a, &b)| before.verts[a] != after.verts[b])
        {
            return Err("changed exterior chart".into());
        }
    }
    Ok(())
}

/// Check an observed signed offset on every cap corner after decimal
/// coordinate formatting and two independent single precision conversions.
/// The ordered walls must link each retained base edge to its cap edge.
///
/// ```
/// use sculta_core::{spatial::observed_depth,mesh::PolyMesh,math::Vec3};
/// let base=[Vec3::ZERO,Vec3::X,Vec3::Y];
/// let mut m=PolyMesh::new();
/// m.verts.extend(base);
/// m.verts.extend(base.map(|p|p-Vec3::Z*0.02));
/// for q in [[0,1,4,3],[1,2,5,4],[2,0,3,5]]{m.add_face(q,0,None);}
/// m.add_face(vec![3,4,5],0,None);
/// assert!(observed_depth(&base,&m,0,-0.02,1e-6));
/// assert!(!observed_depth(&base,&m,0,0.02,1e-6));
/// m.verts[5].z=0.;
/// assert!(!observed_depth(&base,&m,0,-0.02,1e-6));
/// ```
pub fn observed_depth(
    base: &[Vec3],
    mesh: &crate::mesh::PolyMesh,
    first: usize,
    depth: f64,
    precision: f64,
) -> bool {
    let n = base.len();
    let Some(end) = first.checked_add(n) else {
        return false;
    };
    if n < 3
        || end >= mesh.faces.len()
        || !precision.is_finite()
        || precision < 0.
        || !depth.is_finite()
        || depth == 0.
    {
        return false;
    }
    let Ok(frame) = crate::boundary::PolygonFrame::measure(
        &base.iter().map(|p| p.to_array()).collect::<Vec<_>>(),
        true,
        1e-12,
    ) else {
        return false;
    };
    if frame.magnitude <= 1e-12 {
        return false;
    }
    let rows = &mesh.faces[first..end];
    let ids = &mesh.faces[end].verts;
    let Some(bottom) = rows
        .iter()
        .map(|f| f.verts.first().copied())
        .collect::<Option<Vec<_>>>()
    else {
        return false;
    };
    let Some(order) =
        crate::boundary::band_order(&bottom, ids, rows.iter().map(|f| f.verts.as_slice()))
    else {
        return false;
    };
    if !order.into_iter().eq(0..n) {
        return false;
    }
    let abs = |v: Vec3| Vec3::from_array(v.to_array().map(f64::abs));
    for (i, &id) in ids.iter().enumerate() {
        let a = base[i];
        let Some(&b) = mesh.verts.get(id) else {
            return false;
        };
        if mesh.verts.get(bottom[i]) != Some(&a) || !b.is_finite() {
            return false;
        }
        let error = (Vec3::splat(precision) + (abs(a) + abs(b)) * f64::from(f32::EPSILON))
            .dot(abs(frame.normal));
        let measured = (b - a).dot(frame.normal);
        if !measured.is_finite()
            || (measured - depth).abs() > error
            || measured * depth.signum() <= error
        {
            return false;
        }
    }
    true
}

/// Oriented area contributions from a single precision index buffer.
/// Reverse the winding for display after evaluating the input differences.
/// Keeps the original arithmetic origin for thin, oblique triangles.
pub fn indexed_directions(
    points: &[[f32; 3]],
    triangles: &[[u32; 3]],
    reverse: bool,
) -> Result<Vec<[f32; 3]>, String> {
    let areas = indexed_areas(points, triangles)?;
    Ok(oriented_indices(points.len(), triangles, &areas, reverse)?.1)
}

/// Keep one vector per triangle. Input ordering matters at single precision.
pub fn indexed_areas(points: &[[f32; 3]], triangles: &[[u32; 3]]) -> Result<Vec<[f32; 3]>, String> {
    if points.iter().flatten().any(|v| !v.is_finite()) {
        return Err("nonfinite position".into());
    }
    let mut contributions = Vec::with_capacity(triangles.len());
    for &[a, b, c] in triangles {
        let point = |i: u32| {
            points
                .get(i as usize)
                .copied()
                .ok_or("missing indexed point")
        };
        let p = point(a)?;
        let q = point(b)?;
        let r = point(c)?;
        let mut area = [0f32; 3];
        for (i, t) in area.iter_mut().enumerate() {
            let j = (i + 1) % 3;
            let k = (i + 2) % 3;
            let v = (q[j] - p[j]) * (r[k] - p[k]) - (q[k] - p[k]) * (r[j] - p[j]);
            if !v.is_finite() {
                return Err("nonfinite triangle".into());
            }
            *t = v;
        }
        contributions.push(area);
    }
    Ok(contributions)
}

/// Accumulate one contribution per corner in column order. The optional
/// index reversal leaves coordinates and corner labels untouched.
pub fn oriented_indices(
    count: usize,
    indices: &[[u32; 3]],
    contributions: &[[f32; 3]],
    reverse: bool,
) -> Result<(Vec<[u32; 3]>, Vec<[f32; 3]>), String> {
    if contributions.iter().flatten().any(|v| !v.is_finite()) {
        return Err("nonfinite triangle".into());
    }
    if indices.len() != contributions.len() {
        return Err("area count differs from index count".into());
    }
    let mut triangles = indices.to_vec();
    if reverse {
        for t in &mut triangles {
            t.reverse();
        }
    }
    let mut result = vec![[0f32; 3]; count];
    for i in 0..3 {
        for (tri, row) in triangles.iter().zip(contributions) {
            let id = tri[i] as usize;
            for (dst, &v) in result
                .get_mut(id)
                .ok_or("missing point")?
                .iter_mut()
                .zip(row)
            {
                *dst += if reverse { v } else { -v };
            }
        }
    }
    for row in &mut result {
        let d = row.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-10);
        if !d.is_finite() {
            return Err("nonfinite indexed normal".into());
        }
        for v in row {
            *v /= d;
        }
    }
    Ok((triangles, result))
}

/// Signed volume contributions (six times volume) of an indexed surface.
/// Keep the terms separate for a winding decision spanning multiple meshes.
///
/// ```
/// use sculta_core::spatial::{indexed_areas, volume_terms, oriented_indices, positive_volume};
/// let points=[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]];
/// let triangles=[[0,1,2]];
/// let areas=indexed_areas(&points,&triangles).unwrap();
/// let terms=volume_terms(&points,&triangles,&areas).unwrap();
/// assert!(positive_volume(&terms).unwrap());
/// let (out,n)=oriented_indices(3,&triangles,&areas,true).unwrap();
/// assert_eq!(out,[[2,1,0]]);
/// assert!(n[0].iter().all(|v|*v>0.));
/// ```
pub fn volume_terms(
    points: &[[f32; 3]],
    triangles: &[[u32; 3]],
    areas: &[[f32; 3]],
) -> Result<Vec<[f32; 3]>, String> {
    if triangles.len() != areas.len() {
        return Err("area count differs from triangle count".into());
    }
    triangles
        .iter()
        .zip(areas)
        .map(|(tri, area)| {
            let p = points.get(tri[0] as usize).ok_or("invalid volume anchor")?;
            let terms: [f32; 3] = std::array::from_fn(|i| p[i] * area[i]);
            if terms.iter().any(|v| !v.is_finite()) {
                return Err("nonfinite volume".into());
            }
            Ok(terms)
        })
        .collect()
}

/// Require a directed change between two positive solid volumes, strictly
/// beyond the specified fraction of the original volume.
pub fn volume_changed(before: f64, after: f64, growth: bool, fraction: f64) -> bool {
    let delta = if growth { after - before } else { before - after };
    before.is_finite()
        && after.is_finite()
        && fraction.is_finite()
        && before > 0.0
        && after > 0.0
        && fraction >= 0.0
        && delta > before * fraction
}

/// Match the single precision display reduction, including near-cancelling
/// contributions. Each block uses eight independent lanes and a balanced sum.
pub fn positive_volume(terms: &[[f32; 3]]) -> Result<bool, String> {
    fn reduce(values: &[f32]) -> f32 {
        if values.len() > 128 {
            let mid = (values.len() / 2) & !7;
            return reduce(&values[..mid]) + reduce(&values[mid..]);
        }
        let mut chunks = values.chunks_exact(8);
        let mut lanes = [0f32; 8];
        for chunk in chunks.by_ref() {
            for (dst, v) in lanes.iter_mut().zip(chunk) {
                *dst += *v;
            }
        }
        let [a, b, c, d, e, f, g, h] = lanes;
        let mut total = ((a + b) + (c + d)) + ((e + f) + (g + h));
        for v in chunks.remainder() {
            total += v;
        }
        total
    }
    let value = terms
        .as_flattened()
        .chunks(8192)
        .fold(0f32, |s, row| s + reduce(row));
    if !value.is_finite() {
        return Err("nonfinite signed volume".into());
    }
    Ok(value > 0.)
}

/// Resolve a geometric wall direction only when the entire drawn quad
/// reproduces its normals from the saved triangles. The winding must point
/// out of the verified plane on both sides of the diagonal.
pub fn wall_witness(
    ring: &[[f32; 3]; 4],
    order: &[u32],
    display: &[[f32; 3]],
    axis: [f64; 3],
) -> bool {
    if order.len() != 6 || display.len() != 4 {
        return false;
    }
    let direction = Vec3::from_array(axis);
    let Ok(normal) = ring_unit(&ring.map(|p| p.map(f64::from))) else {
        return false;
    };
    if !direction.is_finite() || (normal - direction).len() > 1e-6 {
        return false;
    }
    let mut triangles = vec![
        [order[0], order[1], order[2]],
        [order[3], order[4], order[5]],
    ];
    let ids = [0, 1, 2, 3];
    if crate::boundary::draw_corner_order(ring, &[4], &ids, ring, &triangles).is_err() {
        return false;
    }
    for &[a, b, c] in &triangles {
        let at = |i: u32| Vec3::from_array(ring[i as usize].map(f64::from));
        if (at(c) - at(a)).cross(at(b) - at(a)).dot(direction) <= 0. {
            return false;
        }
    }
    if indexed_directions(ring, &triangles, false).is_ok_and(|v| v == display) {
        return true;
    }
    for t in &mut triangles {
        t.reverse();
    }
    indexed_directions(ring, &triangles, true).is_ok_and(|v| v == display)
}

/// Canonicalize only proved geometric display samples on new side faces.
/// Preserve arbitrary authored directions elsewhere for subsequent checks.
///
/// ```
/// use sculta_core::spatial::wall_witness;
/// let ring=[[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]];
/// let mut samples=[[0.,0.,1.];4];
/// let indices=[2,1,0,3,2,0];
/// assert!(wall_witness(&ring,&indices,&samples,[0.,0.,1.]));
/// samples[1]=[0.,1.,0.];
/// assert!(!wall_witness(&ring,&indices,&samples,[0.,0.,1.]));
/// ```
pub fn canonical_sides(
    offsets: &[usize],
    walls: &[usize],
    axes: &[[f64; 3]],
    vertices: &[[f32; 3]],
    indices: &[[u32; 3]],
    normals: &mut [[f32; 3]],
) -> Result<(), String> {
    if offsets.first() != Some(&0)
        || offsets.last() != Some(&vertices.len())
        || vertices.len() != normals.len()
        || axes.len() != walls.len()
    {
        return Err("invalid side layout".into());
    }
    let sizes = offsets
        .windows(2)
        .map(|p| {
            p[1].checked_sub(p[0])
                .and_then(|n| u32::try_from(n).ok())
                .ok_or("invalid face sizes")
        })
        .collect::<Result<Vec<_>, _>>()?;
    let ids = (0..vertices.len()).map(|i| i as u32).collect::<Vec<_>>();
    let rows = crate::boundary::draw_corner_order(vertices, &sizes, &ids, vertices, indices)?;
    for (&id, &axis) in walls.iter().zip(axes) {
        let order = rows.get(id).ok_or("missing side")?;
        let span = offsets[id]..offsets[id + 1];
        let ring = vertices[span.clone()]
            .try_into()
            .map_err(|_| "expected four side corners")?;
        if wall_witness(ring, order, &normals[span.clone()], axis) {
            normals[span].fill(axis.map(|v| v as f32));
        }
    }
    Ok(())
}

#[inline]
fn tri_tri_closest(t1: &[Vec3; 3], t2: &[Vec3; 3]) -> (f64, Vec3, Vec3) {
    let mut best_d2 = f64::INFINITY;
    let mut best_a = t1[0];
    let mut best_b = t2[0];

    // Vertex-to-triangle checks (6)
    for &p in t1 {
        let q = closest_pt_on_tri(p, t2[0], t2[1], t2[2]);
        let d2 = (p - q).len_sq();
        if d2 < best_d2 {
            best_d2 = d2;
            best_a = p;
            best_b = q;
        }
    }
    for &q in t2 {
        let p = closest_pt_on_tri(q, t1[0], t1[1], t1[2]);
        let d2 = (p - q).len_sq();
        if d2 < best_d2 {
            best_d2 = d2;
            best_a = p;
            best_b = q;
        }
    }
    // Edge-to-edge checks (9)
    for i in 0..3 {
        let a0 = t1[i];
        let a1 = t1[(i + 1) % 3];
        for j in 0..3 {
            let b0 = t2[j];
            let b1 = t2[(j + 1) % 3];
            let (p, q) = closest_pts_seg_seg(a0, a1, b0, b1);
            let d2 = (p - q).len_sq();
            if d2 < best_d2 {
                best_d2 = d2;
                best_a = p;
                best_b = q;
            }
        }
    }
    (best_d2, best_a, best_b)
}

fn point_inside_tris(tris: &[FastTri], p: Vec3) -> bool {
    point_inside_triangles(tris.iter().map(|t| t.v), p)
}

pub(crate) fn point_inside_triangles(tris: impl Iterator<Item = [Vec3; 3]>, p: Vec3) -> bool {
    let mut sum = 0.0;
    for [a, b, c] in tris {
        let (a, b, c) = (a - p, b - p, c - p);
        let la = a.len();
        let lb = b.len();
        let lc = c.len();
        let det = a.dot(b.cross(c));
        let denom = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
        sum += 2.0 * det.atan2(denom);
    }
    (sum / (4.0 * PI)).abs() > 0.5
}

/// Compact 4-wide SIMD AABB-BVH for O(log N) closest-surface, point-distance, and overlap queries.
struct SpatialBvh(Bvh4);

impl SpatialBvh {
    fn build(tris: &[FastTri]) -> Self {
        Self(Bvh4::build(
            tris.len(),
            |i| tris[i].aabb,
            |i| tris[i].aabb.min + tris[i].aabb.max,
        ))
    }

    /// Branch-and-bound closest triangle search against `ta`, updating `best` in place.
    /// Returns `true` if exact contact (`d2 == 0.0`) is found.
    fn closest_to_tri(&self, tris_b: &[FastTri], ta: &FastTri, best: &mut (f64, Vec3, Vec3)) -> bool {
        let mut best_d2 = best.0;
        self.0.traverse_closest(&ta.aabb, &mut best_d2, false, |leaf, cur_best_d2| {
            for &bi in leaf {
                let tb = &tris_b[bi as usize];
                let lb = aabb_dist_sq(&ta.aabb, &tb.aabb);
                if lb >= *cur_best_d2 {
                    continue;
                }
                if lb == 0.0 {
                    if let Some(p) =
                        piercing_point(&ta.v, &tb.v).or_else(|| piercing_point(&tb.v, &ta.v))
                    {
                        *best = (0.0, p, p);
                        *cur_best_d2 = 0.0;
                        return true;
                    }
                }
                let cand = tri_tri_closest(&ta.v, &tb.v);
                if cand.0 < *cur_best_d2 {
                    *best = cand;
                    *cur_best_d2 = cand.0;
                    if *cur_best_d2 == 0.0 {
                        return true;
                    }
                }
            }
            false
        })
    }

    fn query_overlap(&self, q: &Aabb, out: &mut Vec<u32>) {
        self.0.query_aabb(q, 0.0, out);
    }

    /// Index of the triangle of `tris` nearest to point `p`.
    fn nearest_tri(&self, tris: &[FastTri], p: Vec3) -> Option<usize> {
        self.nearest_row(tris, p, false)
    }

    fn nearest_row(&self, tris: &[FastTri], p: Vec3, ordered: bool) -> Option<usize> {
        let pbb = Aabb { min: p, max: p };
        let mut best_d2 = f64::INFINITY;
        let mut best = None;
        self.0.traverse_closest(&pbb, &mut best_d2, ordered, |leaf, cur| {
            for &ti in leaf {
                let t = &tris[ti as usize];
                let bound = aabb_dist_sq(&pbb, &t.aabb);
                if bound > *cur || (!ordered && bound == *cur) {
                    continue;
                }
                let d2 = (closest_pt_on_tri(p, t.v[0], t.v[1], t.v[2]) - p).len_sq();
                let earlier = ordered && d2 == *cur && best.is_some_and(|id| (ti as usize) < id);
                if d2 < *cur || earlier {
                    *cur = d2;
                    best = Some(ti as usize);
                }
            }
            false
        });
        best
    }

    /// Returns `true` if point `p` is within `<= max_d2` squared distance of any triangle in `tris`.
    fn point_within_dist_sq(&self, tris: &[FastTri], p: Vec3, max_d2: f64) -> bool {
        let pbb = Aabb { min: p, max: p };
        let mut limit = max_d2;
        self.0.traverse_closest(&pbb, &mut limit, true, |leaf, _| {
            for &ti in leaf {
                let t = &tris[ti as usize];
                if aabb_dist_sq(&pbb, &t.aabb) > max_d2 {
                    continue;
                }
                let q = closest_pt_on_tri(p, t.v[0], t.v[1], t.v[2]);
                if (p - q).len_sq() <= max_d2 {
                    return true;
                }
            }
            false
        })
    }
}

fn closest_surfaces_with_bvh(
    a: &[FastTri],
    b: &[FastTri],
    bvh_b: Option<&SpatialBvh>,
    bounds_b: &Aabb,
) -> (f64, Vec3, Vec3) {
    if a.is_empty() || b.is_empty() {
        return (f64::INFINITY, Vec3::ZERO, Vec3::ZERO);
    }
    if let Some(bvh) = bvh_b {
        // Order triangles of `a` by lower-bound distance to `bounds_b` so the tightest bound is found immediately.
        let mut order: Vec<(f64, u32)> = Vec::with_capacity(a.len());
        for (i, ta) in a.iter().enumerate() {
            order.push((aabb_dist_sq(&ta.aabb, bounds_b), i as u32));
        }
        order.sort_unstable_by(|x, y| x.0.total_cmp(&y.0));
        let mut best = (f64::INFINITY, Vec3::ZERO, Vec3::ZERO);
        for &(lb, ai) in &order {
            if lb >= best.0 {
                break;
            }
            if bvh.closest_to_tri(b, &a[ai as usize], &mut best) {
                return best;
            }
        }
        return best;
    }
    let mut best = (f64::INFINITY, Vec3::ZERO, Vec3::ZERO);
    for ta in a {
        if aabb_dist_sq(&ta.aabb, bounds_b) >= best.0 {
            continue;
        }
        for tb in b {
            let lower_bound = aabb_dist_sq(&ta.aabb, &tb.aabb);
            if lower_bound >= best.0 {
                continue;
            }
            if lower_bound == 0.0 {
                if let Some(p) = piercing_point(&ta.v, &tb.v).or_else(|| piercing_point(&tb.v, &ta.v)) {
                    return (0.0, p, p);
                }
            }
            let candidate = tri_tri_closest(&ta.v, &tb.v);
            if candidate.0 < best.0 {
                best = candidate;
                if best.0 == 0.0 {
                    return best;
                }
            }
        }
    }
    best
}

/// With disjoint surfaces, containment is constant on each connected component.
/// Sample each used component once, including smaller islands after the first.
fn has_contained_component(mesh: &PolyMesh, other: &[FastTri], bounds: &Aabb) -> bool {
    use crate::invariants::{dsu_find, dsu_union};
    let mut parents: Vec<u32> = (0..mesh.verts.len() as u32).collect();
    for face in &mesh.faces {
        for pair in face.verts.windows(2) {
            dsu_union(&mut parents, pair[0] as u32, pair[1] as u32);
        }
    }
    let mut checked = vec![false; parents.len()];
    for face in &mesh.faces {
        let Some(&vertex) = face.verts.first() else { continue };
        let id = dsu_find(&mut parents, vertex as u32) as usize;
        if !std::mem::replace(&mut checked[id], true) {
            let p = mesh.verts[vertex];
            if bounds.overlaps(&Aabb { min: p, max: p }, 0.0) && point_inside_tris(other, p) {
                return true;
            }
        }
    }
    false
}

/// Minimum surface distance with flush-contact vs. volumetric-intersection detection,
/// consistent with `classify_pair_contact` (`lint`).
pub fn clearance(a: &PolyMesh, b: &PolyMesh) -> ClearanceReport {
    let bba = a.aabb();
    let bbb = b.aabb();
    let gap = [
        (bba.min.x - bbb.max.x).max(bbb.min.x - bba.max.x),
        (bba.min.y - bbb.max.y).max(bbb.min.y - bba.max.y),
        (bba.min.z - bbb.max.z).max(bbb.min.z - bba.max.z),
    ];
    let tris_a = mesh_tris(a);
    let tris_b = mesh_tris(b);
    let bvh_b = if tris_b.len() > 24 && tris_a.len() > 8 {
        Some(SpatialBvh::build(&tris_b))
    } else {
        None
    };
    let (d2, pa, pb) = closest_surfaces_with_bvh(&tris_a, &tris_b, bvh_b.as_ref(), &bbb);
    let scale = bba.size().len().max(bbb.size().len()).max(1e-12);
    let contact_eps = 1e-12 * scale;
    let contact_eps2 = contact_eps * contact_eps;
    let flush_eps = 1e-4 * scale;
    let aabb_strictly_overlaps = ContactBounds::minimum_overlap(bba, bbb) > flush_eps;
    let touching = d2 < contact_eps2;
    let contained = !touching
        && d2.is_finite()
        && aabb_strictly_overlaps
        && (has_contained_component(a, &tris_b, &bbb) || has_contained_component(b, &tris_a, &bba));

    let (intersecting, flush_contact) = if contained {
        (true, false)
    } else if !touching {
        (false, false)
    } else if !aabb_strictly_overlaps {
        // AABBs overlap by <= 1e-4*scale along at least one axis: flush mating contact.
        (false, true)
    } else {
        let bvh_b_ref = bvh_b.unwrap_or_else(|| SpatialBvh::build(&tris_b));
        let bvh_a = SpatialBvh::build(&tris_a);
        if has_deep_penetration(&tris_a, &tris_b, &bvh_a, &bvh_b_ref, &bba, &bbb, scale) {
            (true, false)
        } else {
            (false, true)
        }
    };

    ClearanceReport {
        min_distance: if intersecting || flush_contact { 0.0 } else { d2.sqrt() },
        intersecting,
        flush_contact,
        closest_a: pa.to_array(),
        closest_b: pb.to_array(),
        aabb_gap: gap,
    }
}

struct AnalyticCylRecord {
    origin: Vec3,
    axis: Vec3,
    radius: f64,
    is_bore: bool,
    t_min: f64,
    t_max: f64,
    faces: Vec<usize>,
    inner_poly_r: f64,
}

fn canonical_cyl_axis(a: Vec3) -> Vec3 {
    let u = a.normalized();
    if u.len_sq() < 0.5 {
        return Vec3::Z;
    }
    let (ax, ay, az) = (u.x.abs(), u.y.abs(), u.z.abs());
    let sign = if az >= ay && az >= ax {
        if u.z < 0.0 { -1.0 } else { 1.0 }
    } else if ay >= ax {
        if u.y < 0.0 { -1.0 } else { 1.0 }
    } else if u.x < 0.0 {
        -1.0
    } else {
        1.0
    };
    u * sign
}

fn extract_analytic_cylinders(mesh: &PolyMesh) -> Vec<AnalyticCylRecord> {
    if mesh.surfaces.is_empty() || mesh.faces.is_empty() {
        return Vec::new();
    }
    let bb = mesh.aabb();
    let diag = bb.size().len().max(1e-9);
    let merge_tol = (1e-4 * diag).max(1e-7);

    struct Group {
        surf: AnalyticSurface,
        same_sense: bool,
        faces: Vec<usize>,
    }
    let mut groups: Vec<Group> = Vec::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        if f.verts.len() < 3 {
            continue;
        }
        let Some(sr) = f.surface else { continue };
        let Some(&surf) = mesh.surfaces.get(sr.id as usize) else {
            continue;
        };
        if !matches!(surf, AnalyticSurface::Cylinder { .. }) || !surf.is_valid() {
            continue;
        }
        if let Some(g) = groups.iter_mut().find(|g| {
            g.surf
                .same_oriented_quadric(g.same_sense, &surf, sr.same_sense, merge_tol)
        }) {
            g.faces.push(fi);
        } else {
            groups.push(Group {
                surf,
                same_sense: sr.same_sense,
                faces: vec![fi],
            });
        }
    }

    let mut out = Vec::new();
    for g in groups {
        let AnalyticSurface::Cylinder {
            origin,
            axis: raw_axis,
            radius,
            ..
        } = g.surf
        else {
            continue;
        };
        if !radius.is_finite() || radius <= 1e-9 {
            continue;
        }
        let axis = canonical_cyl_axis(raw_axis);
        let mut vert_ids: Vec<usize> = Vec::new();
        for &fi in &g.faces {
            vert_ids.extend_from_slice(&mesh.faces[fi].verts);
        }
        vert_ids.sort_unstable();
        vert_ids.dedup();
        if vert_ids.len() < 6 {
            continue;
        }
        let max_tol = (0.04 * radius).max(1e-4 * diag);
        let mut t_min = f64::INFINITY;
        let mut t_max = f64::NEG_INFINITY;
        let mut valid_geom = true;
        for &vi in &vert_ids {
            let p = mesh.verts[vi];
            let d = p - origin;
            let t = p.dot(axis);
            let radial = (d - axis * d.dot(axis)).len();
            if (radial - radius).abs() > max_tol {
                valid_geom = false;
                break;
            }
            t_min = t_min.min(t);
            t_max = t_max.max(t);
        }
        if !valid_geom || !(t_max - t_min).is_finite() || t_max - t_min <= 1e-9 {
            continue;
        }
        // Compute minimum radial distance from cylinder axis to any edge midpoint of `g.faces`
        // (equals the polygon apothem R * cos(pi / segs) for a regular prism bore).
        let mut inner_poly_r = radius;
        for &fi in &g.faces {
            let fv = &mesh.faces[fi].verts;
            for i in 0..fv.len() {
                let p0 = mesh.verts[fv[i]];
                let p1 = mesh.verts[fv[(i + 1) % fv.len()]];
                if (p1.dot(axis) - p0.dot(axis)).abs() <= 1e-4 * diag {
                    let mid = (p0 + p1) * 0.5;
                    let d = mid - origin;
                    let mr = (d - axis * d.dot(axis)).len();
                    if mr > 1e-9 && mr < inner_poly_r {
                        inner_poly_r = mr;
                    }
                }
            }
        }
        out.push(AnalyticCylRecord {
            origin,
            axis,
            radius,
            is_bore: !g.same_sense,
            t_min,
            t_max,
            faces: g.faces,
            inner_poly_r,
        });
    }
    out
}

/// Opt-in coaxial analytic clearance between two meshes.
///
/// When both meshes carry matching parallel, axially overlapping [`AnalyticSurface::Cylinder`]
/// bore/shaft records (`|axis_a · axis_b| >= 1 - 1e-5`, shaft axis within bore radius, and not
/// radially shielded by another concentric cylinder on either part), computes the exact radial
/// clearance `R_bore - R_shaft - axis_offset` independent of circumferential tessellation phase
/// and marks the result as [`ClearanceSource::Analytic`]. Otherwise falls back to mesh
/// [`clearance`] and marks the result as [`ClearanceSource::Mesh`].
pub fn clearance_analytic(a: &PolyMesh, b: &PolyMesh) -> AnalyticClearanceReport {
    let bba = a.aabb();
    let bbb = b.aabb();
    let aabb_gap = [
        (bba.min.x - bbb.max.x).max(bbb.min.x - bba.max.x),
        (bba.min.y - bbb.max.y).max(bbb.min.y - bba.max.y),
        (bba.min.z - bbb.max.z).max(bbb.min.z - bba.max.z),
    ];

    let cyls_a = extract_analytic_cylinders(a);
    let cyls_b = extract_analytic_cylinders(b);

    struct MatchCandidate {
        bore_radius: f64,
        shaft_radius: f64,
        radius_diff: f64,
        axis_offset: f64,
        signed_gap: f64,
        closest_a: Vec3,
        closest_b: Vec3,
        bore_on_a: bool,
        bore_idx: usize,
        shaft_idx: usize,
    }

    let is_shielded = |cyls: &[AnalyticCylRecord],
                       skip_idx: usize,
                       axis: Vec3,
                       ref_origin: Vec3,
                       t0: f64,
                       t1: f64,
                       r_lo: f64,
                       r_hi: f64|
     -> bool {
        let eps = 1e-6 * r_hi.max(1.0);
        for (idx, c) in cyls.iter().enumerate() {
            if idx == skip_idx {
                continue;
            }
            if c.axis.dot(axis).abs() < 1.0 - 1e-5 {
                continue;
            }
            let overlap = c.t_max.min(t1) - c.t_min.max(t0);
            if overlap <= 1e-9 {
                continue;
            }
            let d = c.origin - ref_origin;
            let off = (d - axis * d.dot(axis)).len();
            if off < r_hi && c.radius > r_lo + eps && c.radius < r_hi - eps {
                return true;
            }
        }
        false
    };

    let mut best: Option<MatchCandidate> = None;
    let mut consider = |bore_list: &[AnalyticCylRecord],
                        shaft_list: &[AnalyticCylRecord],
                        bore_on_a: bool| {
        for (bi, bore) in bore_list.iter().enumerate() {
            if !bore.is_bore {
                continue;
            }
            for (si, shaft) in shaft_list.iter().enumerate() {
                if shaft.is_bore {
                    continue;
                }
                if bore.axis.dot(shaft.axis).abs() < 1.0 - 1e-5 {
                    continue;
                }
                let u = bore.axis;
                // Re-project shaft axial bounds onto bore's canonical axis `u` (handles opposite signs).
                let sign = if bore.axis.dot(shaft.axis) >= 0.0 {
                    1.0
                } else {
                    -1.0
                };
                let (st0, st1) = if sign > 0.0 {
                    (shaft.t_min, shaft.t_max)
                } else {
                    (-shaft.t_max, -shaft.t_min)
                };
                let t0 = bore.t_min.max(st0);
                let t1 = bore.t_max.min(st1);
                if t1 - t0 <= 1e-9 {
                    continue;
                }
                let delta = shaft.origin - bore.origin;
                let perp = delta - u * delta.dot(u);
                let axis_offset = perp.len();
                if axis_offset >= bore.radius {
                    continue;
                }
                let r_lo = bore.radius.min(shaft.radius);
                let r_hi = bore.radius.max(shaft.radius);
                if is_shielded(bore_list, bi, u, bore.origin, t0, t1, r_lo, r_hi)
                    || is_shielded(shaft_list, si, u, bore.origin, t0, t1, r_lo, r_hi)
                {
                    continue;
                }

                let radius_diff = (bore.radius - shaft.radius).abs();
                let signed_gap = bore.radius - shaft.radius - axis_offset;
                let t_mid = 0.5 * (t0 + t1);
                let c_bore = bore.origin + u * (t_mid - bore.origin.dot(u));
                let c_shaft = shaft.origin + u * (t_mid - shaft.origin.dot(u));
                let radial_dir = if axis_offset > 1e-12 {
                    (c_shaft - c_bore).normalized()
                } else {
                    ortho_ref_dir(u, None)
                };
                let p_bore = c_bore + radial_dir * bore.radius;
                let p_shaft = c_shaft + radial_dir * shaft.radius;
                let (closest_a, closest_b) = if bore_on_a {
                    (p_bore, p_shaft)
                } else {
                    (p_shaft, p_bore)
                };

                let cand = MatchCandidate {
                    bore_radius: bore.radius,
                    shaft_radius: shaft.radius,
                    radius_diff,
                    axis_offset,
                    signed_gap,
                    closest_a,
                    closest_b,
                    bore_on_a,
                    bore_idx: bi,
                    shaft_idx: si,
                };
                let replace = match &best {
                    None => true,
                    Some(prev) => cand.signed_gap < prev.signed_gap,
                };
                if replace {
                    best = Some(cand);
                }
            }
        }
    };

    consider(&cyls_a, &cyls_b, true);
    consider(&cyls_b, &cyls_a, false);

    if let Some(m) = best {
        let scale = m.bore_radius.max(m.shaft_radius).max(1e-12);
        let contact_eps = 1e-12 * scale;
        let (mut intersecting, mut flush_contact, mut min_distance) =
            if m.signed_gap < -contact_eps {
                (true, false, 0.0)
            } else if m.signed_gap <= contact_eps {
                (false, true, 0.0)
            } else {
                (false, false, m.signed_gap)
            };
        let mut closest_a = m.closest_a.to_array();
        let mut closest_b = m.closest_b.to_array();

        // When the radial bore/shaft fit itself is not intersecting, verify whole-part clearance
        // against non-bore geometry (e.g. a blind bore floor or mating collar) so axial penetration
        // or bottom contact is never masked as CLEAR (#875). To avoid false chordal interference
        // from coarse polygon bores (#813), shrink only the matched shaft cylinder's vertices
        // radially inside the bore's polygon apothem while keeping all axial coordinates exact.
        if !intersecting {
            let (bore_mesh, shaft_mesh, bore_rec, shaft_rec) = if m.bore_on_a {
                (a, b, &cyls_a[m.bore_idx], &cyls_b[m.shaft_idx])
            } else {
                (b, a, &cyls_b[m.bore_idx], &cyls_a[m.shaft_idx])
            };
            let chord_clearance = bore_rec.inner_poly_r - m.axis_offset;
            let safe_r = (chord_clearance - 2.0 * m.signed_gap.max(0.0))
                .min(chord_clearance * 0.99);
            let need_shrink = m.shaft_radius > safe_r && chord_clearance > 1e-6 * scale;
            let shrunk_shaft: Option<PolyMesh> = if need_shrink {
                let target_r = safe_r.max(0.5 * chord_clearance).max(1e-6 * scale);
                let factor = (target_r / m.shaft_radius).clamp(0.01, 0.999);
                let mut sm = shaft_mesh.clone();
                let u = shaft_rec.axis;
                let orig = shaft_rec.origin;
                let r_tol = m.shaft_radius + 1e-4 * scale;
                for p in &mut sm.verts {
                    let d = *p - orig;
                    let axial = u * d.dot(u);
                    let radial = d - axial;
                    let rl = radial.len();
                    if rl > 1e-12 && rl <= r_tol {
                        *p = orig + axial + radial * factor;
                    }
                }
                Some(sm)
            } else {
                None
            };
            let shaft_check = shrunk_shaft.as_ref().unwrap_or(shaft_mesh);
            let whole = if m.bore_on_a {
                clearance(bore_mesh, shaft_check)
            } else {
                clearance(shaft_check, bore_mesh)
            };
            if whole.intersecting {
                intersecting = true;
                flush_contact = false;
                min_distance = 0.0;
                closest_a = whole.closest_a;
                closest_b = whole.closest_b;
            } else if whole.flush_contact {
                flush_contact = true;
                min_distance = 0.0;
                closest_a = whole.closest_a;
                closest_b = whole.closest_b;
            } else if whole.min_distance < min_distance {
                // Exclude distance solely between the matched bore and shaft cylindrical walls
                // when `shrunk_shaft` wasn't needed (those already use the exact analytic gap).
                let non_cyl_dist = non_coaxial_min_dist(
                    bore_mesh,
                    &bore_rec.faces,
                    shaft_check,
                    &shaft_rec.faces,
                );
                if let Some((d, pb, ps)) = non_cyl_dist {
                    if d < min_distance {
                        min_distance = d;
                        if m.bore_on_a {
                            closest_a = pb.to_array();
                            closest_b = ps.to_array();
                        } else {
                            closest_a = ps.to_array();
                            closest_b = pb.to_array();
                        }
                    }
                }
            }
        }

        return AnalyticClearanceReport {
            source: ClearanceSource::Analytic,
            min_distance,
            intersecting,
            flush_contact,
            radius_diff: Some(m.radius_diff),
            axis_offset: Some(m.axis_offset),
            bore_radius: Some(m.bore_radius),
            shaft_radius: Some(m.shaft_radius),
            closest_a,
            closest_b,
            aabb_gap,
        };
    }

    let mesh_rep = clearance(a, b);
    AnalyticClearanceReport {
        source: ClearanceSource::Mesh,
        min_distance: mesh_rep.min_distance,
        intersecting: mesh_rep.intersecting,
        flush_contact: mesh_rep.flush_contact,
        radius_diff: None,
        axis_offset: None,
        bore_radius: None,
        shaft_radius: None,
        closest_a: mesh_rep.closest_a,
        closest_b: mesh_rep.closest_b,
        aabb_gap: mesh_rep.aabb_gap,
    }
}

/// Minimum surface distance between `bore_mesh` and `shaft_mesh` excluding pairs where
/// a triangle on `bore_faces` meets a triangle on `shaft_faces` (whose radial gap is already
/// evaluated analytically).
fn non_coaxial_min_dist(
    bore_mesh: &PolyMesh,
    bore_faces: &[usize],
    shaft_mesh: &PolyMesh,
    shaft_faces: &[usize],
) -> Option<(f64, Vec3, Vec3)> {
    let mut is_bore_f = vec![false; bore_mesh.faces.len()];
    for &fi in bore_faces {
        if fi < is_bore_f.len() {
            is_bore_f[fi] = true;
        }
    }
    let mut is_shaft_f = vec![false; shaft_mesh.faces.len()];
    for &fi in shaft_faces {
        if fi < is_shaft_f.len() {
            is_shaft_f[fi] = true;
        }
    }
    let collect_tagged = |m: &PolyMesh, mask: &[bool]| -> Vec<(FastTri, bool)> {
        let mut out = Vec::with_capacity(m.faces.len() * 2);
        for (fi, &tagged) in mask.iter().enumerate() {
            for [i0, i1, i2] in m.triangulate_face(fi) {
                let v0 = m.verts[i0];
                let v1 = m.verts[i1];
                let v2 = m.verts[i2];
                out.push((
                    FastTri {
                        v: [v0, v1, v2],
                        aabb: Aabb {
                            min: v0.min(v1).min(v2),
                            max: v0.max(v1).max(v2),
                        },
                    },
                    tagged,
                ));
            }
        }
        out
    };
    let ta = collect_tagged(bore_mesh, &is_bore_f);
    let tb = collect_tagged(shaft_mesh, &is_shaft_f);
    let mut best_d2 = f64::INFINITY;
    let mut best_pa = Vec3::ZERO;
    let mut best_pb = Vec3::ZERO;
    for (fa, a_cyl) in &ta {
        for (fb, b_cyl) in &tb {
            if *a_cyl && *b_cyl {
                continue;
            }
            if aabb_dist_sq(&fa.aabb, &fb.aabb) >= best_d2 {
                continue;
            }
            let (d2, pa, pb) = tri_tri_closest(&fa.v, &fb.v);
            if d2 < best_d2 {
                best_d2 = d2;
                best_pa = pa;
                best_pb = pb;
            }
        }
    }
    best_d2.is_finite().then_some((best_d2.sqrt(), best_pa, best_pb))
}

/// Pairwise assembly contact classification for Layer A deterministic critique.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContactKind {
    Intersecting,
    FlushContact,
    NearGap,
    Disjoint,
}

impl ContactKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Intersecting => "INTERSECTING",
            Self::FlushContact => "CONTACT",
            Self::NearGap => "NEAR_GAP",
            Self::Disjoint => "DISJOINT",
        }
    }
}

/// Pairwise contact entry between two named parts in a scene.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartContact {
    pub a: String,
    pub b: String,
    pub kind: ContactKind,
    pub min_distance: f64,
}

/// Returns an inward-side witness point along an edge of `edges` if that edge strictly pierces
/// the interior of `face` (rejecting coplanar or boundary-edge grazes such as a flush pin in a bore).
fn strict_piercing_witness(edges: &[Vec3; 3], face: &[Vec3; 3], eps: f64, nudge: f64) -> Option<Vec3> {
    let normal = (face[1] - face[0]).cross(face[2] - face[0]);
    let nlen = normal.len();
    if nlen < 1e-14 {
        return None;
    }
    let n_hat = normal * (1.0 / nlen);
    let heights = edges.map(|p| (p - face[0]).dot(n_hat));
    for i in 0..3 {
        let j = (i + 1) % 3;
        let (a, b) = (heights[i], heights[j]);
        if a.min(b) > -eps || a.max(b) < eps {
            continue;
        }
        let p = edges[i].lerp(edges[j], a / (a - b));
        let strictly_inside = (0..3).all(|k| {
            let e = face[(k + 1) % 3] - face[k];
            let elen = e.len();
            elen > 1e-14 && e.cross(p - face[k]).dot(n_hat) > eps * elen
        });
        if strictly_inside {
            // Step from `p` along the piercing segment into the inward (-n_hat) half-space of `face`.
            let inward_end = if a < 0.0 { edges[i] } else { edges[j] };
            let dir = inward_end - p;
            let dlen = dir.len();
            if dlen > 1e-12 {
                let step = nudge.min(0.5 * dlen);
                return Some(p + dir * (step / dlen));
            }
        }
    }
    None
}

fn has_deep_penetration(
    tris_a: &[FastTri],
    tris_b: &[FastTri],
    bvh_a: &SpatialBvh,
    bvh_b: &SpatialBvh,
    bba: &Aabb,
    bbb: &Aabb,
    scale: f64,
) -> bool {
    let eps = (1e-4 * scale).max(1e-9);
    let nudge = (2e-4 * scale).max(1e-7);
    let min_clear_sq = (eps * 0.25) * (eps * 0.25);
    let is_strictly_inside = |p: Vec3, dst: &[FastTri], dst_bvh: &SpatialBvh, dst_bb: &Aabb| -> bool {
        if !dst_bb.overlaps(&Aabb { min: p, max: p }, 0.0) || !point_inside_tris(dst, p) {
            return false;
        }
        !dst_bvh.point_within_dist_sq(dst, p, min_clear_sq)
    };

    // 1. BVH-accelerated overlap: only test triangle pairs whose AABBs actually touch.
    let mut cands: Vec<u32> = Vec::with_capacity(32);
    for ta in tris_a {
        if aabb_dist_sq(&ta.aabb, bbb) > 0.0 {
            continue;
        }
        bvh_b.query_overlap(&ta.aabb, &mut cands);
        for &bi in &cands {
            let tb = &tris_b[bi as usize];
            if aabb_dist_sq(&ta.aabb, &tb.aabb) > 0.0 {
                continue;
            }
            if let Some(q) = strict_piercing_witness(&ta.v, &tb.v, eps, nudge) {
                if is_strictly_inside(q, tris_b, bvh_b, bbb) {
                    return true;
                }
            }
            if let Some(q) = strict_piercing_witness(&tb.v, &ta.v, eps, nudge) {
                if is_strictly_inside(q, tris_a, bvh_a, bba) {
                    return true;
                }
            }
        }
    }
    // 2. Check whether any inward-nudged face centroid of A is strictly inside B (catches full containment).
    let check_centroids = |src: &[FastTri], dst: &[FastTri], dst_bvh: &SpatialBvh, dst_bb: &Aabb| -> bool {
        for t in src {
            if aabb_dist_sq(&t.aabb, dst_bb) > 0.0 {
                continue;
            }
            let c = (t.v[0] + t.v[1] + t.v[2]) * (1.0 / 3.0);
            let n = (t.v[1] - t.v[0]).cross(t.v[2] - t.v[0]);
            let nl = n.len();
            if nl < 1e-14 {
                continue;
            }
            let p_in = c - n * (nudge / nl);
            if is_strictly_inside(p_in, dst, dst_bvh, dst_bb) {
                return true;
            }
        }
        false
    };
    check_centroids(tris_a, tris_b, bvh_b, bbb) || check_centroids(tris_b, tris_a, bvh_a, bba)
}

/// Classify pairwise contact between `a` and `b` using scale-invariant grazing ratio
/// (`0 < min_dist < grazing_ratio * pair_diag`, or an absolute `abs_tolerance` in model units)
/// and deep-penetration vs flush-contact disambiguation.
pub fn classify_contact(
    a: &PolyMesh,
    b: &PolyMesh,
    grazing_ratio: f64,
    abs_tolerance: Option<f64>,
) -> (ContactKind, f64) {
    let bba = a.aabb();
    let bbb = b.aabb();
    if !bba.is_valid() || !bbb.is_valid() {
        return (ContactKind::Disjoint, f64::INFINITY);
    }
    let mut union_bb = bba;
    union_bb.include(bbb.min);
    union_bb.include(bbb.max);
    let scale = union_bb.size().len().max(1e-9);
    let grazing_max = abs_tolerance.map_or(grazing_ratio * scale, |t| t.max(1e-12));

    // Fast AABB lower bound reject
    let bb_d2 = aabb_dist_sq(&bba, &bbb);
    if bb_d2 > grazing_max * grazing_max {
        return (ContactKind::Disjoint, bb_d2.sqrt());
    }

    // Build triangles and BVH once and reuse across clearance + deep-penetration checks
    let tris_a = mesh_tris(a);
    let tris_b = mesh_tris(b);
    let bvh_b = if tris_b.len() > 24 && tris_a.len() > 8 {
        Some(SpatialBvh::build(&tris_b))
    } else {
        None
    };
    let (d2, _, _) = closest_surfaces_with_bvh(&tris_a, &tris_b, bvh_b.as_ref(), &bbb);
    let thresholds = ContactScale::from_bounds(bba, bbb);
    let contact_eps = thresholds.gap;
    let intersecting = d2 < contact_eps * contact_eps
        || (d2.is_finite()
            && bba.overlaps(&bbb, 0.0)
            && (has_contained_component(a, &tris_b, &bbb) || has_contained_component(b, &tris_a, &bba)));

    if !intersecting {
        let min_dist = d2.sqrt();
        if min_dist > 0.0 && min_dist < grazing_max {
            return (ContactKind::NearGap, min_dist);
        }
        return (ContactKind::Disjoint, min_dist);
    }

    // Disambiguate flush mating contact vs volumetric interpenetration:
    // if AABBs overlap by <= 1e-4*scale along any axis, the parts only touch along a plane.
    let flush_eps = thresholds.flush;
    if ContactBounds::minimum_overlap(bba, bbb) <= flush_eps {
        return (ContactKind::FlushContact, 0.0);
    }

    let bvh_b_ref = bvh_b.unwrap_or_else(|| SpatialBvh::build(&tris_b));
    let bvh_a = SpatialBvh::build(&tris_a);
    if has_deep_penetration(&tris_a, &tris_b, &bvh_a, &bvh_b_ref, &bba, &bbb, scale) {
        (ContactKind::Intersecting, 0.0)
    } else {
        (ContactKind::FlushContact, 0.0)
    }
}

/// Exact 2D horizontal cross-section query at elevation `Z = z`.
pub fn section_z(mesh: &PolyMesh, z: f64) -> SectionReport {
    // Use exact half-open [z, +inf) vertex classification so horizontal faces at exact z
    // do not double-count cross-section edges.
    let mesh_bb = mesh.aabb();
    let mesh_scale = if mesh_bb.is_valid() {
        (mesh_bb.max.x - mesh_bb.min.x)
            .hypot(mesh_bb.max.y - mesh_bb.min.y)
            .max(1e-12)
    } else {
        1.0
    };
    let min_seg_len = (mesh_scale * 1e-9).max(f64::EPSILON * 1e3);
    let mut segs: Vec<((f64, f64), (f64, f64))> = Vec::new();
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    for fi in 0..mesh.faces.len() {
        for [ia, ib, ic] in mesh.triangulate_face(fi) {
            let v = [mesh.verts[ia], mesh.verts[ib], mesh.verts[ic]];
            let d = [v[0].z - z, v[1].z - z, v[2].z - z];
            // Strictly above (>= 0) vs strictly below (< 0)
            let above = [d[0] >= 0.0, d[1] >= 0.0, d[2] >= 0.0];
            let cnt = above.iter().filter(|&&b| b).count();
            if cnt == 0 || cnt == 3 {
                continue;
            }
            let mut pts: [(f64, f64); 2] = [(0.0, 0.0); 2];
            let mut k = 0;
            for i in 0..3 {
                let j = (i + 1) % 3;
                if above[i] != above[j] {
                    let t = d[i] / (d[i] - d[j]);
                    let p = v[i].lerp(v[j], t);
                    if k < 2 {
                        pts[k] = (p.x, p.y);
                        k += 1;
                    }
                }
            }
            if k == 2 {
                let len = (pts[1].0 - pts[0].0).hypot(pts[1].1 - pts[0].1);
                if len > min_seg_len {
                    // Orient segment so interior of solid is to the LEFT (CCW outer, CW hole)
                    let n = (v[1] - v[0]).cross(v[2] - v[0]);
                    let seg_dx = pts[1].0 - pts[0].0;
                    let seg_dy = pts[1].1 - pts[0].1;
                    // Outward 2D normal of CCW segment (dx, dy) is (dy, -dx)
                    let oriented = if seg_dy * n.x - seg_dx * n.y >= 0.0 {
                        (pts[0], pts[1])
                    } else {
                        (pts[1], pts[0])
                    };
                    for &(x, y) in &[oriented.0, oriented.1] {
                        min_x = min_x.min(x);
                        min_y = min_y.min(y);
                        max_x = max_x.max(x);
                        max_y = max_y.max(y);
                    }
                    segs.push(oriented);
                }
            }
        }
    }

    if segs.is_empty() {
        return SectionReport {
            z,
            area: 0.0,
            perimeter: 0.0,
            loops: 0,
            bbox_min: [0.0, 0.0],
            bbox_max: [0.0, 0.0],
            size: [0.0, 0.0],
        };
    }

    let mut area2 = 0.0f64;
    let mut perimeter = 0.0f64;
    for &(a, b) in &segs {
        area2 += a.0 * b.1 - b.0 * a.1;
        perimeter += (b.0 - a.0).hypot(b.1 - a.1);
    }

    // Count connected closed loops via endpoint adjacency
    let diag = (max_x - min_x).hypot(max_y - min_y).max(mesh_scale);
    let min_len = segs
        .iter()
        .map(|&(a, b)| (b.0 - a.0).hypot(b.1 - a.1))
        .fold(f64::INFINITY, f64::min);
    let close_tol = (diag * 1e-5).min(min_len * 0.25).max(diag * 1e-9);
    let tol2 = close_tol * close_tol;
    let match_tol = (diag * 1e-4).max(close_tol * 4.0);
    let match_tol2 = match_tol * match_tol;

    let mut used = vec![false; segs.len()];
    let mut loops = 0usize;
    for start in 0..segs.len() {
        if used[start] {
            continue;
        }
        loops += 1;
        used[start] = true;
        let mut cur = segs[start].1;
        let origin = segs[start].0;
        let mut steps = 1usize;
        for _ in 0..segs.len() {
            if steps >= 2 && (cur.0 - origin.0).powi(2) + (cur.1 - origin.1).powi(2) < tol2 {
                break;
            }
            let mut next_idx = None;
            let mut best_d2 = match_tol2;
            for j in 0..segs.len() {
                if used[j] {
                    continue;
                }
                let d2 = (segs[j].0 .0 - cur.0).powi(2) + (segs[j].0 .1 - cur.1).powi(2);
                if d2 < best_d2 {
                    best_d2 = d2;
                    next_idx = Some(j);
                }
            }
            if let Some(ni) = next_idx {
                used[ni] = true;
                cur = segs[ni].1;
                steps += 1;
            } else {
                break;
            }
        }
    }

    SectionReport {
        z,
        area: 0.5 * area2.abs(),
        perimeter,
        loops,
        bbox_min: [min_x, min_y],
        bbox_max: [max_x, max_y],
        size: [max_x - min_x, max_y - min_y],
    }
}

/// Align `mesh`'s `min`, `center`, or `max` coordinate along `axis` ('x'|'y'|'z') to `target`.
pub fn align_mesh(mesh: &mut PolyMesh, axis: char, mode: &str, target: f64) -> Result<(), String> {
    let bb = mesh.aabb();
    if !bb.is_valid() {
        return Ok(());
    }
    let (mn, mx) = match axis.to_ascii_lowercase() {
        'x' => (bb.min.x, bb.max.x),
        'y' => (bb.min.y, bb.max.y),
        'z' => (bb.min.z, bb.max.z),
        _ => return Err(format!("invalid align axis '{axis}' (use x, y, z)")),
    };
    let cur = match mode.to_lowercase().as_str() {
        "min" | "bottom" | "left" | "front" | "lo" => mn,
        "max" | "top" | "right" | "back" | "hi" => mx,
        "center" | "mid" | "middle" => 0.5 * (mn + mx),
        _ => return Err(format!("invalid align mode '{mode}' (use min, center, max)")),
    };
    let delta = target - cur;
    match axis.to_ascii_lowercase() {
        'x' => mesh.translate(Vec3::new(delta, 0.0, 0.0)),
        'y' => mesh.translate(Vec3::new(0.0, delta, 0.0)),
        _ => mesh.translate(Vec3::new(0.0, 0.0, delta)),
    }
    Ok(())
}

/// Place `mesh` directly on top of `base` (`mesh.min.z = base.max.z + gap`).
pub fn place_on_mesh(mesh: &mut PolyMesh, base: &PolyMesh, gap: f64) {
    let bb_base = base.aabb();
    let bb_m = mesh.aabb();
    if bb_base.is_valid() && bb_m.is_valid() {
        mesh.translate(Vec3::new(0.0, 0.0, (bb_base.max.z + gap) - bb_m.min.z));
    }
}

/// Result of a stateless revolute (`swing_clearance`) or prismatic (`slide_clearance`) sweep.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SweepClearanceReport {
    /// Minimum surface clearance across all sampled poses (`< 0.0` indicates volumetric collision).
    pub min_clearance: f64,
    /// `true` if any sampled pose volumetrically penetrated the obstacle.
    pub colliding: bool,
    /// Angle (degrees) for `swing_clearance` or travel distance for `slide_clearance` at worst pose.
    pub worst_param: f64,
    /// Representative closest/hit point on the moving part at the worst pose.
    pub hit_point: [f64; 3],
    /// Total number of poses evaluated (including endpoints and tolerance extremes).
    pub samples_tested: usize,
}

impl SweepClearanceReport {
    /// Compact 1-line summary for observation logs.
    #[must_use]
    pub fn summary(&self, kind: &str, moving: &str, obstacle: &str, unit: &str) -> String {
        if self.colliding {
            format!(
                "{kind}({moving}, {obstacle}): COLLIDING at {:.2}{unit} hit=[{:.3},{:.3},{:.3}] (samples={})",
                self.worst_param,
                self.hit_point[0],
                self.hit_point[1],
                self.hit_point[2],
                self.samples_tested,
            )
        } else {
            format!(
                "{kind}({moving}, {obstacle}): CLEAR min_dist={:.4} at {:.2}{unit} (samples={})",
                self.min_clearance, self.worst_param, self.samples_tested,
            )
        }
    }
}

fn rotate_pt_about_axis(p: Vec3, origin: Vec3, axis_unit: Vec3, rad: f64) -> Vec3 {
    let v = p - origin;
    let (s, c) = rad.sin_cos();
    let k_dot_v = axis_unit.dot(v);
    let k_cross_v = axis_unit.cross(v);
    origin + v * c + k_cross_v * s + axis_unit * (k_dot_v * (1.0 - c))
}

fn build_sweep_samples(max_val: f64, steps: usize, tol: f64) -> Vec<f64> {
    let n = steps.clamp(2, 256);
    let mut vals = Vec::with_capacity(n + 3);
    for i in 0..=n {
        vals.push(max_val * (i as f64) / (n as f64));
    }
    if tol.is_finite() && tol > 0.0 {
        let sign = if max_val >= 0.0 { 1.0 } else { -1.0 };
        vals.push(-sign * tol);
        vals.push(max_val + sign * tol);
    }
    vals
}

/// Stateless revolute articulation clearance sweep around `(origin, axis)` from `0` to `deg`
/// (always testing exact endpoints and optional `tol_deg` overtravel extremes).
///
/// # Errors
/// Returns an error if `axis` is zero-length or parameters are non-finite.
pub fn swing_clearance(
    moving: &PolyMesh,
    obstacle: &PolyMesh,
    origin: Vec3,
    axis: Vec3,
    deg: f64,
    steps: usize,
    tol_deg: f64,
) -> Result<SweepClearanceReport, String> {
    if !deg.is_finite() || !tol_deg.is_finite() || tol_deg < 0.0 {
        return Err("swing_clear: deg must be finite and tol >= 0".into());
    }
    if axis.len_sq() <= 1e-18 || !axis.x.is_finite() || !axis.y.is_finite() || !axis.z.is_finite() {
        return Err("swing_clear: axis must be a non-zero finite vector".into());
    }
    let ax = axis.normalized();
    let samples = build_sweep_samples(deg, steps, tol_deg);

    let mut best_clear = f64::INFINITY;
    let mut colliding = false;
    let mut worst_param = 0.0;
    let mut hit_point = [0.0f64; 3];
    let mut posed = moving.clone();

    for &ang in &samples {
        let rad = ang.to_radians();
        for (dst, &src) in posed.verts.iter_mut().zip(&moving.verts) {
            *dst = rotate_pt_about_axis(src, origin, ax, rad);
        }
        let rep = clearance(&posed, obstacle);
        if rep.intersecting {
            return Ok(SweepClearanceReport {
                min_clearance: -1e-6,
                colliding: true,
                worst_param: ang,
                hit_point: rep.closest_a,
                samples_tested: samples.len(),
            });
        }
        let dist = if rep.flush_contact { 0.0 } else { rep.min_distance };
        if dist < best_clear {
            best_clear = dist;
            worst_param = ang;
            hit_point = rep.closest_a;
            colliding = false;
        }
    }

    Ok(SweepClearanceReport {
        min_clearance: if best_clear.is_finite() { best_clear } else { 0.0 },
        colliding,
        worst_param,
        hit_point,
        samples_tested: samples.len(),
    })
}

/// Stateless prismatic articulation clearance sweep translating `moving` along `dir` from `0` to
/// `dist` (always testing exact endpoints and optional `tol_dist` overtravel extremes).
///
/// # Errors
/// Returns an error if `dir` is zero-length or parameters are non-finite.
pub fn slide_clearance(
    moving: &PolyMesh,
    obstacle: &PolyMesh,
    dir: Vec3,
    dist: f64,
    steps: usize,
    tol_dist: f64,
) -> Result<SweepClearanceReport, String> {
    if !dist.is_finite() || !tol_dist.is_finite() || tol_dist < 0.0 {
        return Err("slide_clear: dist must be finite and tol >= 0".into());
    }
    if dir.len_sq() <= 1e-18 || !dir.x.is_finite() || !dir.y.is_finite() || !dir.z.is_finite() {
        return Err("slide_clear: dir must be a non-zero finite vector".into());
    }
    let d_unit = dir.normalized();
    let samples = build_sweep_samples(dist, steps, tol_dist);

    let mut best_clear = f64::INFINITY;
    let mut worst_param = 0.0;
    let mut hit_point = [0.0f64; 3];
    let mut posed = moving.clone();

    for &t in &samples {
        let delta = d_unit * t;
        for (dst, &src) in posed.verts.iter_mut().zip(&moving.verts) {
            *dst = src + delta;
        }
        let rep = clearance(&posed, obstacle);
        if rep.intersecting {
            return Ok(SweepClearanceReport {
                min_clearance: -1e-6,
                colliding: true,
                worst_param: t,
                hit_point: rep.closest_a,
                samples_tested: samples.len(),
            });
        }
        let d = if rep.flush_contact { 0.0 } else { rep.min_distance };
        if d < best_clear {
            best_clear = d;
            worst_param = t;
            hit_point = rep.closest_a;
        }
    }

    Ok(SweepClearanceReport {
        min_clearance: if best_clear.is_finite() { best_clear } else { 0.0 },
        colliding: false,
        worst_param,
        hit_point,
        samples_tested: samples.len(),
    })
}

/// Check whether a list of named assembly parts forms a single connected contact graph
/// (treating `FlushContact` and `Intersecting` part pairs as connected). Returns `(is_connected, component_count)`.
#[must_use]
pub fn is_assembly_connected(parts: &[(&str, &PolyMesh)], tol: Option<f64>) -> (bool, usize) {
    let n = parts.len();
    if n <= 1 {
        return (true, n);
    }
    let mut parents: Vec<u32> = (0..n as u32).collect();
    for i in 0..n {
        for j in (i + 1)..n {
            let (kind, _) = classify_contact(parts[i].1, parts[j].1, 1e-3, tol);
            if matches!(kind, ContactKind::FlushContact | ContactKind::Intersecting) {
                crate::invariants::dsu_union(&mut parents, i as u32, j as u32);
            }
        }
    }
    let mut roots: Vec<u32> = (0..n as u32)
        .map(|i| crate::invariants::dsu_find(&mut parents, i))
        .collect();
    roots.sort_unstable();
    roots.dedup();
    (roots.len() == 1, roots.len())
}

/// Transform unit normal samples for a positive diagonal scale. Preserve
/// the exact original for uniform scales, including signed zeros.
pub fn scale_unit_normals(normals: &[[f64; 3]], scale: [f64; 3]) -> Result<Vec<[f64; 3]>, String> {
    if !scale.iter().all(|v| (1e-8..=1e8).contains(v)) {
        return Err("invalid normal scale".into());
    }
    let uniform = scale == [scale[0]; 3];
    normals
        .iter()
        .map(|&v| {
            let n = Vec3::from_array(v);
            if !n.is_finite() || (n.len() - 1.).abs() > 1e-5 {
                return Err("expected unit corner normals".into());
            }
            let transformed = if uniform {
                n
            } else {
                n.scaled_normal(Vec3::from_array(scale))
            };
            let packed = Vec3::from_array(transformed.to_array().map(|x| x as f32 as f64));
            if (packed.len() - 1.).abs() > 1e-6 {
                return Err("invalid packed normal".into());
            }
            Ok(transformed.to_array())
        })
        .collect()
}

fn pt_aabb_dist_sq(p: Vec3, bb: &Aabb) -> f64 {
    let dx = (bb.min.x - p.x).max(p.x - bb.max.x).max(0.0);
    let dy = (bb.min.y - p.y).max(p.y - bb.max.y).max(0.0);
    let dz = (bb.min.z - p.z).max(p.z - bb.max.z).max(0.0);
    dx * dx + dy * dy + dz * dz
}

fn tri_tri_closest_bounded(
    t1: &[Vec3; 3],
    bb1: &Aabb,
    t2: &[Vec3; 3],
    bb2: &Aabb,
    limit_d2: f64,
) -> (f64, Vec3, Vec3) {
    let mut best_d2 = limit_d2;
    let mut best_a = t1[0];
    let mut best_b = t2[0];
    let mut improved = false;

    // Vertex-to-triangle checks (6) with point-AABB lower-bound prune
    for &p in t1 {
        if pt_aabb_dist_sq(p, bb2) >= best_d2 {
            continue;
        }
        let q = closest_pt_on_tri(p, t2[0], t2[1], t2[2]);
        let d2 = (p - q).len_sq();
        if d2 < best_d2 {
            best_d2 = d2;
            best_a = p;
            best_b = q;
            improved = true;
            if best_d2 == 0.0 {
                return (0.0, best_a, best_b);
            }
        }
    }
    for &q in t2 {
        if pt_aabb_dist_sq(q, bb1) >= best_d2 {
            continue;
        }
        let p = closest_pt_on_tri(q, t1[0], t1[1], t1[2]);
        let d2 = (p - q).len_sq();
        if d2 < best_d2 {
            best_d2 = d2;
            best_a = p;
            best_b = q;
            improved = true;
            if best_d2 == 0.0 {
                return (0.0, best_a, best_b);
            }
        }
    }
    // Edge-to-edge checks (9) with precomputed edge AABBs and per-edge coarse prune against `bb2`
    let e2_bb = [
        Aabb { min: t2[0].min(t2[1]), max: t2[0].max(t2[1]) },
        Aabb { min: t2[1].min(t2[2]), max: t2[1].max(t2[2]) },
        Aabb { min: t2[2].min(t2[0]), max: t2[2].max(t2[0]) },
    ];
    for i in 0..3 {
        let a0 = t1[i];
        let a1 = t1[if i + 1 < 3 { i + 1 } else { 0 }];
        let e1_bb = Aabb { min: a0.min(a1), max: a0.max(a1) };
        if aabb_dist_sq(&e1_bb, bb2) >= best_d2 {
            continue;
        }
        for (j, eb2) in e2_bb.iter().enumerate() {
            if aabb_dist_sq(&e1_bb, eb2) >= best_d2 {
                continue;
            }
            let b0 = t2[j];
            let b1 = t2[if j + 1 < 3 { j + 1 } else { 0 }];
            let (p, q) = closest_pts_seg_seg(a0, a1, b0, b1);
            let d2 = (p - q).len_sq();
            if d2 < best_d2 {
                best_d2 = d2;
                best_a = p;
                best_b = q;
                improved = true;
                if best_d2 == 0.0 {
                    return (0.0, best_a, best_b);
                }
            }
        }
    }
    if improved {
        (best_d2, best_a, best_b)
    } else {
        (limit_d2, best_a, best_b)
    }
}

fn compute_component_reps(mesh: &PolyMesh) -> Vec<Vec3> {
    use crate::invariants::{dsu_find, dsu_union};
    let mut parents: Vec<u32> = (0..mesh.verts.len() as u32).collect();
    for face in &mesh.faces {
        for pair in face.verts.windows(2) {
            dsu_union(&mut parents, pair[0] as u32, pair[1] as u32);
        }
    }
    let mut checked = vec![false; parents.len()];
    let mut reps = Vec::new();
    for face in &mesh.faces {
        let Some(&vertex) = face.verts.first() else { continue };
        let id = dsu_find(&mut parents, vertex as u32) as usize;
        if !std::mem::replace(&mut checked[id], true) {
            reps.push(mesh.verts[vertex]);
        }
    }
    reps
}

fn has_contained_component_reps(reps: &[Vec3], other: &[FastTri], bounds: &Aabb) -> bool {
    for &p in reps {
        if bounds.overlaps(&Aabb { min: p, max: p }, 0.0) && point_inside_tris(other, p) {
            return true;
        }
    }
    false
}

pub(crate) struct ContactAccel {
    aabb: Aabb,
    tris: Vec<FastTri>,
    bvh: std::sync::OnceLock<SpatialBvh>,
    component_reps: std::sync::OnceLock<Vec<Vec3>>,
}

impl ContactAccel {
    pub(crate) fn build(mesh: &PolyMesh, aabb: Aabb) -> Self {
        Self {
            aabb,
            tris: mesh_tris(mesh),
            bvh: std::sync::OnceLock::new(),
            component_reps: std::sync::OnceLock::new(),
        }
    }

    #[inline]
    fn bvh(&self) -> &SpatialBvh {
        self.bvh.get_or_init(|| SpatialBvh::build(&self.tris))
    }

    #[inline]
    fn component_reps(&self, mesh: &PolyMesh) -> &[Vec3] {
        self.component_reps
            .get_or_init(|| compute_component_reps(mesh))
    }
}

/// Fast exact squared minimum distance between `tris_a` and `tris_b` using dual-BVH traversal
/// when both meshes are large enough to warrant BVHs. Prunes pairs at or above `max_d2` and
/// stops early when `d2 < stop_eps2`.
fn closest_dist_sq_accel(
    acc_a: &ContactAccel,
    bba: &Aabb,
    acc_b: &ContactAccel,
    bbb: &Aabb,
    stop_eps2: f64,
    max_d2: f64,
) -> f64 {
    let tris_a = &acc_a.tris;
    let tris_b = &acc_b.tris;
    if tris_a.is_empty() || tris_b.is_empty() {
        return f64::INFINITY;
    }
    if tris_a.len() > 24 && tris_b.len() > 24 {
        let bvh_a = acc_a.bvh();
        let bvh_b = acc_b.bvh();
        let mut best_d2 = max_d2;
        bvh_a.0.traverse_closest_pair(&bvh_b.0, &mut best_d2, |la, lb, cur_best_d2| {
            for &ai in la {
                let ta = &tris_a[ai as usize];
                for &bi in lb {
                    let tb = &tris_b[bi as usize];
                    let lower = aabb_dist_sq(&ta.aabb, &tb.aabb);
                    if lower >= *cur_best_d2 {
                        continue;
                    }
                    if lower == 0.0
                        && (piercing_point(&ta.v, &tb.v).is_some()
                            || piercing_point(&tb.v, &ta.v).is_some())
                    {
                        *cur_best_d2 = 0.0;
                        return true;
                    }
                    let cand = tri_tri_closest_bounded(&ta.v, &ta.aabb, &tb.v, &tb.aabb, *cur_best_d2);
                    if cand.0 < *cur_best_d2 {
                        *cur_best_d2 = cand.0;
                        if *cur_best_d2 < stop_eps2 {
                            return true;
                        }
                    }
                }
            }
            false
        });
        return best_d2;
    }
    let bvh_b = if tris_b.len() > 24 && tris_a.len() > 8 {
        Some(acc_b.bvh())
    } else {
        None
    };
    let _ = bba;
    closest_surfaces_with_bvh(tris_a, tris_b, bvh_b, bbb).0
}

/// Distance below which two separate parts count as a near gap: the absolute tolerance when given,
/// otherwise a fraction of the diagonal of their combined bounds.
fn near_gap_window(grazing_ratio: f64, abs_tolerance: Option<f64>, pair_diag: f64) -> f64 {
    abs_tolerance.map_or(grazing_ratio * pair_diag, |t| t.max(1e-12))
}

/// Like [`classify_contact`], taking pre-built per-part [`ContactAccel`] handles.
/// When `need_disjoint_dist` is `false`, prunes the dual-BVH search above `grazing_max^2`
/// (preserving bit-exact `min_distance` for all `NearGap` / `FlushContact` / `Intersecting` pairs).
pub(crate) fn classify_contact_with_accel(
    a: &PolyMesh,
    acc_a: &ContactAccel,
    b: &PolyMesh,
    acc_b: &ContactAccel,
    grazing_ratio: f64,
    abs_tolerance: Option<f64>,
    need_disjoint_dist: bool,
) -> (ContactKind, f64) {
    let bba = acc_a.aabb;
    let bbb = acc_b.aabb;
    if !bba.is_valid() || !bbb.is_valid() {
        return (ContactKind::Disjoint, f64::INFINITY);
    }
    let mut union_bb = bba;
    union_bb.include(bbb.min);
    union_bb.include(bbb.max);
    let scale = union_bb.size().len().max(1e-9);
    let grazing_max = near_gap_window(grazing_ratio, abs_tolerance, scale);

    let bb_d2 = aabb_dist_sq(&bba, &bbb);
    if bb_d2 > grazing_max * grazing_max {
        return (ContactKind::Disjoint, bb_d2.sqrt());
    }

    let cscale = bba.size().len().max(bbb.size().len()).max(1e-12);
    let contact_eps = (1e-5 * cscale).min(1e-5);
    let contact_eps2 = contact_eps * contact_eps;
    let max_d2 = if need_disjoint_dist {
        f64::INFINITY
    } else {
        let bound_d2 = (grazing_max * grazing_max).max(contact_eps2);
        if bound_d2.is_finite() {
            f64::from_bits(bound_d2.to_bits().saturating_add(2))
        } else {
            f64::INFINITY
        }
    };
    let d2 = closest_dist_sq_accel(acc_a, &bba, acc_b, &bbb, contact_eps2, max_d2);
    let intersecting = d2 < contact_eps2
        || (d2.is_finite()
            && bba.overlaps(&bbb, 0.0)
            && (has_contained_component_reps(acc_a.component_reps(a), &acc_b.tris, &bbb)
                || has_contained_component_reps(acc_b.component_reps(b), &acc_a.tris, &bba)));

    if !intersecting {
        let min_dist = d2.sqrt();
        if min_dist > 0.0 && min_dist < grazing_max {
            return (ContactKind::NearGap, min_dist);
        }
        return (ContactKind::Disjoint, min_dist);
    }

    let ov_x = bba.max.x.min(bbb.max.x) - bba.min.x.max(bbb.min.x);
    let ov_y = bba.max.y.min(bbb.max.y) - bba.min.y.max(bbb.min.y);
    let ov_z = bba.max.z.min(bbb.max.z) - bba.min.z.max(bbb.min.z);
    let flush_eps = 1e-4 * scale;
    if ov_x <= flush_eps || ov_y <= flush_eps || ov_z <= flush_eps {
        return (ContactKind::FlushContact, 0.0);
    }

    if has_deep_penetration(
        &acc_a.tris,
        &acc_b.tris,
        acc_a.bvh(),
        acc_b.bvh(),
        &bba,
        &bbb,
        scale,
    ) {
        (ContactKind::Intersecting, 0.0)
    } else {
        (ContactKind::FlushContact, 0.0)
    }
}
#[path = "studio_spatial.rs"]
mod studio_spatial;
