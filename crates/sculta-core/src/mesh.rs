//! Polyhedral B-Rep mesh with double-precision vertices, half-edge adjacency queries,
//! persistent topological lineage, and semantic face tags.

use crate::analytic::{AnalyticSurface, SurfaceRef};
use crate::math::{Aabb, Vec3};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

pub type LineageId = u64;
#[inline]
fn newell_edge(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(
        (a.y - b.y) * (a.z + b.z),
        (a.z - b.z) * (a.x + b.x),
        (a.x - b.x) * (a.y + b.y),
    )
}
pub(crate) fn axis_slot(axis: char) -> Option<usize> {
    match axis.to_ascii_lowercase() {
        'x' => Some(0),
        'y' => Some(1),
        'z' => Some(2),
        _ => None,
    }
}

/// Whether the range `lo..hi` is long enough to divide by: finite, and above the rounding noise
/// of coordinates that size. The factor leaves about four digits beyond double precision.
pub(crate) fn has_extent(lo: f64, hi: f64) -> bool {
    let extent = hi - lo;
    extent.is_finite() && extent > 1e-12 * lo.abs().max(hi.abs())
}

/// Distance test for recovering vertex identities after coordinate rounding.
#[derive(Clone, Copy, Debug)]
pub enum PointTolerance {
    /// A separate absolute bound on each coordinate.
    PerAxis(f64),
    /// A bound on the Euclidean distance.
    Radius(f64),
}

/// Find unique source indices for targets in the same coordinate system.
/// Unlike a weld this never chooses a representative or changes geometry.
/// Missing and multiply matched targets return `None`. If multiple targets
/// claim the same unique source, all of those claims are discarded.
/// Callers still need to verify the directed faces before moving corner data.
pub fn unique_point_matches(
    source: &[[f64; 3]],
    target: &[[f64; 3]],
    tolerance: PointTolerance,
) -> Result<Vec<Option<usize>>, &'static str> {
    let (PointTolerance::PerAxis(eps) | PointTolerance::Radius(eps)) = tolerance;
    if !(eps > 0.0 && eps.is_finite()) {
        return Err("Expected a finite positive point tolerance");
    }
    // Leave room for rounding on both sides of a cell boundary. At large
    // magnitudes distinct representable coordinates are already farther
    // apart than eps, so a larger cell does not broaden the distance test.
    let cell = |p: &[f64; 3]| {
        let q = p.map(|x| (x / eps * 0.25).floor());
        if q.iter().all(|v| v.abs() < (1u64 << 62) as f64) {
            Ok(q.map(|v| v as i64))
        } else {
            Err("Non-finite point or coordinates too large for the tolerance")
        }
    };
    let mut bins = HashMap::<_, SmallVec<[usize; 1]>>::with_capacity(source.len());
    for (i, p) in source.iter().enumerate() {
        bins.entry(cell(p)?).or_default().push(i);
    }
    let mut claims = vec![0u8; source.len()];
    let mut result = Vec::with_capacity(target.len());
    for p in target {
        let [x, y, z] = cell(p)?;
        let mut donor = None;
        'search: for a in x - 1..=x + 1 {
            for b in y - 1..=y + 1 {
                for c in z - 1..=z + 1 {
                    let Some(ids) = bins.get(&[a, b, c]) else {
                        continue;
                    };
                    for &id in ids {
                        let [dx, dy, dz] = std::array::from_fn(|k| (source[id][k] - p[k]).abs());
                        let close = match tolerance {
                            PointTolerance::PerAxis(_) => dx.max(dy).max(dz) <= eps,
                            PointTolerance::Radius(_) => dx.hypot(dy).hypot(dz) <= eps,
                        };
                        if close && donor.replace(id).is_some() {
                            donor = None;
                            break 'search;
                        }
                    }
                }
            }
        }
        if let Some(i) = donor {
            claims[i] = claims[i].saturating_add(1);
        }
        result.push(donor);
    }
    for entry in &mut result {
        *entry = entry.filter(|&i| claims[i] == 1);
    }
    Ok(result)
}

/// Single-use face donors for transferring per-corner data between meshes
/// whose vertex indices have already been brought into the same index space.
///
/// A face is identified by its directed boundary, up to cyclic rotation.
/// Opposite windings are distinct. An ambiguous source boundary or a ring
/// containing a repeated vertex cannot supply an unambiguous corner map.
#[derive(Default)]
pub struct DirectedFaceIndex {
    donors: HashMap<SmallVec<[usize; 4]>, Option<(usize, usize)>>,
}

impl DirectedFaceIndex {
    fn boundary(vertices: &[usize]) -> Option<(SmallVec<[usize; 4]>, usize)> {
        if vertices.len() < 3 {
            return None;
        }
        let mut ring = SmallVec::<[usize; 4]>::from_slice(vertices);
        if ring.len() <= 4 {
            if ring.iter().enumerate().any(|(i, v)| ring[..i].contains(v)) {
                return None;
            }
        } else {
            let mut sorted = ring.clone();
            sorted.sort_unstable();
            if sorted.windows(2).any(|p| p[0] == p[1]) {
                return None;
            }
        }
        let start = vertices.iter().enumerate().min_by_key(|(_, v)| *v)?.0;
        ring.rotate_left(start);
        Some((ring, start))
    }

    /// Build once from the source faces in their original order.
    pub fn new<'a>(faces: impl IntoIterator<Item = &'a [usize]>) -> Self {
        let faces = faces.into_iter();
        let mut donors = HashMap::with_capacity(faces.size_hint().0);
        for (face, vertices) in faces.enumerate() {
            if let Some((ring, start)) = Self::boundary(vertices) {
                donors
                    .entry(ring)
                    .and_modify(|row| *row = None)
                    .or_insert(Some((face, start)));
            }
        }
        Self { donors }
    }

    /// Consume the unique donor and return (source face, source corner
    /// corresponding to target corner zero). Rotate source attributes left
    /// by the returned corner count. A second request for that face fails.
    pub fn take(&mut self, target: &[usize]) -> Option<(usize, usize)> {
        let (ring, start) = Self::boundary(target)?;
        let (face, origin) = self.donors.remove(&ring)??;
        Some((face, (origin + ring.len() - start) % ring.len()))
    }
}

/// A glTF image kept as its encoded PNG or JPEG bytes (never decoded), with the sampler it was
/// read with. Clones share the bytes.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Texture {
    /// Image name; may be empty.
    pub name: String,
    /// `image/png` or `image/jpeg`.
    pub mime: &'static str,
    /// The encoded file. Clones share it.
    pub data: Arc<[u8]>,
    /// glTF `magFilter`, `minFilter`, `wrapS`, `wrapT`; 0 leaves one unset.
    pub sampler: [u16; 4],
}

// Sorted lexicographically so `tag_histogram()` inserts static tags into `BTreeMap` in
// strict ascending order without internal key comparisons or node shifts.
const STATIC_TAGS: [&str; 13] = [
    "back",
    "bevel",
    "bevel_corner",
    "bottom",
    "cap",
    "front",
    "inner",
    "left",
    "outer",
    "right",
    "side",
    "surface",
    "top",
];

#[inline]
fn static_tag_id(s: &str) -> Option<u8> {
    match s {
        "back" => Some(0),
        "bevel" => Some(1),
        "bevel_corner" => Some(2),
        "bottom" => Some(3),
        "cap" => Some(4),
        "front" => Some(5),
        "inner" => Some(6),
        "left" => Some(7),
        "outer" => Some(8),
        "right" => Some(9),
        "side" => Some(10),
        "surface" => Some(11),
        "top" => Some(12),
        _ => None,
    }
}

#[derive(Clone)]
enum TagInner {
    Static(u8),
    Dynamic(Arc<str>),
}

/// An immutable semantic face tag. Built-in tags are zero-atomic static indices; custom tags
/// share a single `Arc<str>` allocation. Serialized as a plain string.
#[derive(Clone)]
pub struct Tag(TagInner);

const _: () = assert!(std::mem::size_of::<Tag>() == std::mem::size_of::<Arc<str>>());

impl Tag {
    pub(crate) const STATIC_BACK: Self = Self(TagInner::Static(0));
    pub(crate) const STATIC_BOTTOM: Self = Self(TagInner::Static(3));
    pub(crate) const STATIC_FRONT: Self = Self(TagInner::Static(5));
    pub(crate) const STATIC_LEFT: Self = Self(TagInner::Static(7));
    pub(crate) const STATIC_RIGHT: Self = Self(TagInner::Static(9));
    pub(crate) const STATIC_SIDE: Self = Self(TagInner::Static(10));
    pub(crate) const STATIC_SURFACE: Self = Self(TagInner::Static(11));
    pub(crate) const STATIC_TOP: Self = Self(TagInner::Static(12));

    #[inline(always)]
    pub(crate) fn is_bevel_tag(&self) -> bool {
        matches!(self.0, TagInner::Static(1 | 2))
    }

    #[inline(always)]
    pub fn as_str(&self) -> &str {
        match &self.0 {
            TagInner::Static(i) => STATIC_TAGS[*i as usize],
            TagInner::Dynamic(a) => a,
        }
    }
}

impl PartialEq for Tag {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (TagInner::Static(a), TagInner::Static(b)) => a == b,
            _ => self.as_str() == other.as_str(),
        }
    }
}

impl Eq for Tag {}

impl PartialOrd for Tag {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Tag {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.as_str().cmp(other.as_str())
    }
}

impl std::hash::Hash for Tag {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.as_str().hash(state);
    }
}

impl std::ops::Deref for Tag {
    type Target = str;
    #[inline(always)]
    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl std::borrow::Borrow<str> for Tag {
    #[inline(always)]
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

impl AsRef<str> for Tag {
    #[inline(always)]
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl std::fmt::Debug for Tag {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(self.as_str(), f)
    }
}

impl std::fmt::Display for Tag {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl From<&str> for Tag {
    #[inline]
    fn from(s: &str) -> Self {
        match static_tag_id(s) {
            Some(id) => Tag(TagInner::Static(id)),
            None => Tag(TagInner::Dynamic(s.into())),
        }
    }
}

impl From<String> for Tag {
    #[inline]
    fn from(s: String) -> Self {
        match static_tag_id(s.as_str()) {
            Some(id) => Tag(TagInner::Static(id)),
            None => Tag(TagInner::Dynamic(s.into())),
        }
    }
}

impl From<&String> for Tag {
    #[inline]
    fn from(s: &String) -> Self {
        Tag::from(s.as_str())
    }
}

impl From<&Tag> for Tag {
    #[inline]
    fn from(t: &Tag) -> Self {
        t.clone()
    }
}

impl PartialEq<str> for Tag {
    #[inline]
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

impl PartialEq<&str> for Tag {
    #[inline]
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl PartialEq<String> for Tag {
    #[inline]
    fn eq(&self, other: &String) -> bool {
        self.as_str() == other.as_str()
    }
}

impl Serialize for Tag {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for Tag {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        String::deserialize(d).map(Tag::from)
    }
}

#[inline]
fn default_emissive_strength() -> f32 {
    1.0
}

#[inline]
fn default_ior() -> f32 {
    1.5
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Material {
    pub name: String,
    /// Display sRGB `[r, g, b]` plus linear `alpha` in `0.0..=1.0`.
    /// Converted to linear RGB on glTF 2.0 `baseColorFactor` export.
    pub color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    /// Display sRGB emissive color `[r, g, b]` in `0.0..=1.0` (all zeros = non-emissive).
    #[serde(default)]
    pub emissive: [f32; 3],
    /// Emissive intensity multiplier (`>= 0.0`, default `1.0`; emits `KHR_materials_emissive_strength` when `!= 1.0`).
    #[serde(default = "default_emissive_strength")]
    pub emissive_strength: f32,
    /// Optical transmission factor `0.0..=1.0` (`KHR_materials_transmission`) for glass/water.
    #[serde(default)]
    pub transmission: f32,
    /// Index of refraction (`1.0..=3.0`, default `1.5`; emits `KHR_materials_ior` when `!= 1.5`).
    #[serde(default = "default_ior")]
    pub ior: f32,
    /// Render both sides of faces (emits glTF `doubleSided: true`).
    #[serde(default)]
    pub double_sided: bool,
    /// Base-colour image, multiplied with `color`. Kept in memory only.
    #[serde(skip)]
    pub base_color_tex: Option<Texture>,
    /// Emissive image, multiplied with `emissive`. Kept in memory only.
    #[serde(skip)]
    pub emissive_tex: Option<Texture>,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            name: "default".into(),
            color: [0.78, 0.80, 0.84, 1.0],
            metallic: 0.0,
            roughness: 0.55,
            emissive: [0.0, 0.0, 0.0],
            emissive_strength: 1.0,
            transmission: 0.0,
            ior: 1.5,
            double_sided: false,
            base_color_tex: None,
            emissive_tex: None,
        }
    }
}

/// Where a part's exported glTF node origin (pivot) sits. Geometry is written relative to the
/// pivot and the node is translated to it, so the part lands in the same world position.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub enum Pivot {
    /// World origin: vertices stay in world space and the node has no translation (legacy behaviour).
    #[default]
    Origin,
    /// Bounding-box centre.
    Center,
    /// Bounding-box bottom centre (centre in X/Y, minimum Z): the usual engine "BottomCenter" pivot.
    Base,
    /// Explicit point in model coordinates (for example a hinge axis).
    Point([f64; 3]),
}

impl Pivot {
    /// Parse a named pivot mode: `origin`, `center`/`centre`, or `base`/`bottom`.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "origin" | "world" => Ok(Pivot::Origin),
            "center" | "centre" => Ok(Pivot::Center),
            "base" | "bottom" => Ok(Pivot::Base),
            other => Err(format!(
                "unknown pivot '{other}' (expected origin, center, base, or a point (x,y,z))"
            )),
        }
    }

    /// Resolve the pivot to a point in model coordinates for `mesh`.
    pub fn resolve(&self, mesh: &PolyMesh) -> Vec3 {
        self.resolve_bounds(|| mesh.aabb())
    }

    pub(crate) fn resolve_bounds(&self, bounds: impl FnOnce() -> Aabb) -> Vec3 {
        match *self {
            Pivot::Origin => Vec3::ZERO,
            Pivot::Point(p) => Vec3::new(p[0], p[1], p[2]),
            Pivot::Center | Pivot::Base => {
                let bb = bounds();
                if !bb.is_valid() {
                    return Vec3::ZERO;
                }
                let c = (bb.min + bb.max) * 0.5;
                if *self == Pivot::Base {
                    Vec3::new(c.x, c.y, bb.min.z)
                } else {
                    c
                }
            }
        }
    }

    /// Short label used in diagnostics and glTF extras.
    pub fn label(&self) -> String {
        match *self {
            Pivot::Origin => "origin".into(),
            Pivot::Center => "center".into(),
            Pivot::Base => "base".into(),
            Pivot::Point(p) => format!("({}, {}, {})", p[0], p[1], p[2]),
        }
    }
}

/// Per-face-range normal smoothing policy recorded in [`MeshRenderMeta::smooth_spans`] when
/// heterogeneous meshes are merged via [`PolyMesh::append_mesh`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SmoothSpan {
    /// Exclusive upper face index covered by this span (spans are strictly ascending and
    /// partition `0..faces.len()`).
    pub face_end: usize,
    pub smooth_angle_deg: Option<f64>,
    pub weighted_normals: bool,
}

impl SmoothSpan {
    #[inline]
    pub(crate) fn same_policy(
        a: (Option<f64>, bool),
        b: (Option<f64>, bool),
    ) -> bool {
        a.1 == b.1
            && match (a.0, b.0) {
                (None, None) => true,
                (Some(x), Some(y)) => (x - y).abs() <= 1e-9,
                _ => false,
            }
    }
}

/// Optional rendering & decal metadata boxed on [`PolyMesh`] so intermediate CSG primitives
/// pay only 8 bytes and zero heap allocations when unused.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MeshRenderMeta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tangent_mode: Option<TangentMode>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub decal_anchors: Vec<DecalAnchor>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub smooth_spans: Vec<SmoothSpan>,
}
/// Tangent-frame generation policy for glTF 2.0 `TANGENT` (`VEC4`) export.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum TangentMode {
    /// MikkTSpace-style UV-derivative tangent frame weighted by corner opening angle.
    Mikk,
    /// Analytic circumferential/radial spun-metal tangent frame (`T = normalize(axis × (p - origin))`
    /// orthogonalized against `N`) around `(origin, axis)`.
    Radial { origin: Vec3, axis: Vec3 },
}

/// Oriented bounding-box (OBB) projection frame for compositing high-DPI 2D decals
/// (e.g. from Clipen) onto 3D surfaces at render or texture-bake time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecalAnchor {
    pub name: String,
    /// Anchor center on/near the target surface in model coordinates.
    pub origin: Vec3,
    /// Outward unit surface normal (`+Z` of the decal frame; projection shoots along `-normal`).
    pub normal: Vec3,
    /// Unit artwork "up" vector (`+Y` of the 2D decal, orthogonal to `normal`).
    pub up: Vec3,
    /// `[width, height, depth]` of the projection OBB in model units.
    pub size: [f64; 3],
    /// Optional compositor preset or tag (e.g. `"silkscreen"`, `"foil_sticker"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
}

impl DecalAnchor {
    /// Construct a validated, orthonormalized [`DecalAnchor`].
    ///
    /// # Errors
    /// Returns an error if `name` is empty, coordinates/dimensions are non-finite or non-positive,
    /// `normal` is zero-length, or an explicit `up` vector is parallel to `normal`.
    pub fn try_new(
        name: impl Into<String>,
        origin: Vec3,
        normal: Vec3,
        up: Option<Vec3>,
        size: [f64; 3],
        mode: Option<String>,
    ) -> Result<Self, String> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err("decal_anchor: name must not be empty".into());
        }
        if !origin.is_finite()
            || !normal.is_finite()
            || !size.iter().all(|x| x.is_finite() && *x > 1e-9)
        {
            return Err(format!(
                "decal_anchor '{name}': origin, normal, and positive size=[w,h,d] must be finite"
            ));
        }
        let n_len = normal.len();
        if n_len <= 1e-12 {
            return Err(format!(
                "decal_anchor '{name}': normal vector must be non-zero"
            ));
        }
        let n = normal / n_len;
        let u = if let Some(u_raw) = up {
            if !u_raw.is_finite() || u_raw.len_sq() <= 1e-18 {
                return Err(format!(
                    "decal_anchor '{name}': up vector must be finite and non-zero"
                ));
            }
            let proj = u_raw - n * n.dot(u_raw);
            let pl = proj.len();
            if pl <= 1e-9 {
                return Err(format!(
                    "decal_anchor '{name}': up vector ({:.3},{:.3},{:.3}) cannot be parallel to normal ({:.3},{:.3},{:.3})",
                    u_raw.x, u_raw.y, u_raw.z, n.x, n.y, n.z
                ));
            }
            proj / pl
        } else {
            let seed = if n.z.abs() > 0.9 { Vec3::Y } else { Vec3::Z };
            (seed - n * n.dot(seed)).normalized()
        };
        Ok(Self {
            name,
            origin,
            normal: n,
            up: u,
            size,
            mode: mode.filter(|s| !s.trim().is_empty()),
        })
    }

    /// Right-handed artwork `+X` basis vector (`right × up == normal`).
    #[inline]
    #[must_use]
    pub fn right(&self) -> Vec3 {
        self.up.cross(self.normal).normalized()
    }

    #[inline]
    #[must_use]
    pub fn translated(&self, delta: Vec3) -> Self {
        let mut out = self.clone();
        out.origin += delta;
        out
    }

    #[must_use]
    pub fn rotated_mat3(&self, m: &[[f64; 3]; 3]) -> Self {
        let n = self.normal.mul_mat3(m).normalized();
        let u_raw = self.up.mul_mat3(m);
        let u_proj = u_raw - n * n.dot(u_raw);
        let u = if u_proj.len_sq() > 1e-18 {
            u_proj.normalized()
        } else {
            let seed = if n.z.abs() > 0.9 { Vec3::Y } else { Vec3::Z };
            (seed - n * n.dot(seed)).normalized()
        };
        Self {
            name: self.name.clone(),
            origin: self.origin.mul_mat3(m),
            normal: n,
            up: u,
            size: self.size,
            mode: self.mode.clone(),
        }
    }

    #[must_use]
    pub fn scaled(&self, s: Vec3) -> Self {
        let r0 = self.right();
        let scale_vec = |v: Vec3| Vec3::new(v.x * s.x, v.y * s.y, v.z * s.z);
        let sx_r = scale_vec(r0).len().max(1e-12);
        let sy_u = scale_vec(self.up).len().max(1e-12);
        let sz_n = scale_vec(self.normal).len().max(1e-12);

        // Surface normal transforms by inverse-transpose (reflecting across negative axes).
        let n = self.normal.scaled_normal(s);
        let u_sc = scale_vec(self.up);
        let u_proj = u_sc - n * n.dot(u_sc);
        let u = if u_proj.len_sq() > 1e-18 {
            u_proj.normalized()
        } else {
            let seed = if n.z.abs() > 0.9 { Vec3::Y } else { Vec3::Z };
            (seed - n * n.dot(seed)).normalized()
        };
        Self {
            name: self.name.clone(),
            origin: scale_vec(self.origin),
            normal: n,
            up: u,
            size: [
                self.size[0] * sx_r,
                self.size[1] * sy_u,
                self.size[2] * sz_n,
            ],
            mode: self.mode.clone(),
        }
    }

    /// Serialize this anchor into glTF 2.0 JSON coordinates (scaled to metres, and rotated to Y-up when `yup`).
    #[must_use]
    pub fn to_gltf_json(
        &self,
        yup: bool,
        meters_per_unit: f64,
        part: Option<&str>,
    ) -> serde_json::Value {
        let conv = |v: Vec3| -> [f64; 3] {
            if yup {
                [v.x, v.z, -v.y]
            } else {
                [v.x, v.y, v.z]
            }
        };
        let r = self.right();
        let mut obj = serde_json::json!({
            "name": self.name,
            "origin": conv(self.origin * meters_per_unit),
            "right": conv(r),
            "up": conv(self.up),
            "normal": conv(self.normal),
            "size": [
                self.size[0] * meters_per_unit,
                self.size[1] * meters_per_unit,
                self.size[2] * meters_per_unit,
            ],
        });
        if let Some(p) = part {
            obj["part"] = serde_json::json!(p);
        }
        if let Some(ref m) = self.mode {
            obj["mode"] = serde_json::json!(m);
        }
        obj
    }
}

impl Material {
    /// True when the material uses alpha blending (`color[3] < 1.0`).
    #[inline]
    pub fn is_alpha_blended(&self) -> bool {
        self.color[3] < 1.0 - 1e-4
    }

    /// True when any emissive channel is non-zero with positive strength.
    #[inline]
    pub fn has_emissive(&self) -> bool {
        self.emissive_strength > 1e-4
            && (self.emissive[0] > 1e-6 || self.emissive[1] > 1e-6 || self.emissive[2] > 1e-6)
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Face {
    pub verts: SmallVec<[usize; 4]>,
    pub lineage: LineageId,
    pub tags: SmallVec<[Tag; 2]>,
    pub op_id: u32,
    #[serde(default)]
    pub mat_id: u16,
    #[serde(default)]
    pub uvs: Vec<[f32; 2]>,
    #[serde(default)]
    pub colors: Vec<[f32; 4]>,
    #[serde(default)]
    pub surface: Option<SurfaceRef>,
}

// Field-for-field the derived clone, but the vertex list is copied as one slice instead of
// element by element through `Extend`: whole-mesh copies are dominated by face clones.
impl Clone for Face {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            verts: SmallVec::from_slice(&self.verts),
            lineage: self.lineage,
            tags: if self.tags.is_empty() { SmallVec::new() } else { self.tags.clone() },
            op_id: self.op_id,
            mat_id: self.mat_id,
            uvs: if self.uvs.is_empty() { Vec::new() } else { self.uvs.clone() },
            colors: if self.colors.is_empty() { Vec::new() } else { self.colors.clone() },
            surface: self.surface,
        }
    }
}

impl Face {
    pub fn new(verts: impl Into<SmallVec<[usize; 4]>>, lineage: LineageId, op_id: u32) -> Self {
        Self {
            verts: verts.into(),
            lineage,
            tags: SmallVec::new(),
            op_id,
            mat_id: 0,
            uvs: Vec::new(),
            colors: Vec::new(),
            surface: None,
        }
    }

    pub fn with_tag(mut self, tag: impl Into<Tag>) -> Self {
        let t = tag.into();
        if !self.tags.iter().any(|x| x == &t) {
            self.tags.push(t);
        }
        self
    }

    pub fn add_tag(&mut self, tag: impl Into<Tag>) {
        let t = tag.into();
        if !self.tags.iter().any(|x| x == &t) {
            self.tags.push(t);
        }
    }

    pub fn has_tag(&self, tag: &str) -> bool {
        self.tags.iter().any(|t| t == tag)
    }
}

/// Canonical undirected edge key (min_v, max_v).
#[inline]
pub fn edge_key(a: usize, b: usize) -> (usize, usize) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

/// A quad with the original diagonal at corners 0 and 2. Each output
/// corner maps to a (face index, local corner index) in the source mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TriangleJoin {
    pub faces: [usize; 2],
    pub verts: [usize; 4],
    pub corners: [(usize, usize); 4],
}

/// Adjacency index computed on demand for O(1) topological queries.
#[derive(Debug, Clone)]
pub struct EdgeAdjacency {
    /// Undirected edge -> list of incident face indices.
    pub edge_faces: HashMap<(usize, usize), SmallVec<[usize; 2]>>,
    /// Directed half-edge (u, v) -> count of faces using it in that direction.
    pub directed_counts: HashMap<(usize, usize), usize>,
}

/// Topology of indexed open or closed polygons, independent of coordinates.
/// Counts apply to the supplied indices, without welding or triangulation.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct SurfaceReport {
    /// Edges incident to exactly one face.
    pub boundary_edges: usize,
    /// Edges with more than two uses.
    pub overused_edges: usize,
    /// Twice-used edges where both traversals run in the same direction.
    pub inconsistent_edges: usize,
    /// Sorted vertex indices with multiple edge-connected fans.
    pub disconnected_fans: Vec<usize>,
}

impl EdgeAdjacency {
    /// Index polygon loops in input order without allocating positions or face attributes.
    /// As in PolyMesh::build_adjacency, zero-length index pairs are skipped.
    pub fn from_loops<'a>(loops: impl IntoIterator<Item = &'a [usize]>) -> Self {
        let mut edge_faces: HashMap<(usize, usize), SmallVec<[usize; 2]>> = HashMap::new();
        let mut directed_counts: HashMap<(usize, usize), usize> = HashMap::new();
        for (fi, f) in loops.into_iter().enumerate() {
            for (u, v) in crate::boundary::sides(f) {
                if u == v {
                    continue;
                }
                edge_faces.entry(edge_key(u, v)).or_default().push(fi);
                *directed_counts.entry((u, v)).or_insert(0) += 1;
            }
        }
        EdgeAdjacency {
            edge_faces,
            directed_counts,
        }
    }

    /// Inspect simple polygon loops. Two incident faces belong to the same fan
    /// at a vertex when connected through edges containing that vertex.
    /// Open boundaries are allowed. This is not a solid validity certificate.
    pub fn surface_report(&self) -> Result<SurfaceReport, &'static str> {
        use crate::invariants::{dsu_find, dsu_union};

        let mut report = SurfaceReport::default();
        let mut corners = HashMap::new();
        let mut parent = Vec::new();
        for (&(a, b), faces) in &self.edge_faces {
            match faces.len() {
                1 => report.boundary_edges += 1,
                2 if self.directed_counts.get(&(a, b)) != Some(&1) => {
                    report.inconsistent_edges += 1;
                }
                2 => {}
                _ => report.overused_edges += 1,
            }
            for v in [a, b] {
                let mut first = None;
                for &face in faces {
                    let next = u32::try_from(parent.len()).map_err(|_| "too many corners")?;
                    let corner = *corners.entry((v, face)).or_insert_with(|| {
                        parent.push(next);
                        next
                    });
                    if let Some(other) = first {
                        dsu_union(&mut parent, other, corner);
                    } else {
                        first = Some(corner);
                    }
                }
            }
        }
        let mut roots = HashMap::new();
        for ((v, _), corner) in corners {
            let root = dsu_find(&mut parent, corner);
            let first = roots.entry(v).or_insert(Some(root));
            if first.is_some() && *first != Some(root) {
                report.disconnected_fans.push(v);
                *first = None;
            }
        }
        report.disconnected_fans.sort_unstable();
        Ok(report)
    }
}

/// Upstream name for the same ordered triangle join plan.
pub type PlanarTriangleJoin = TriangleJoin;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolyMesh {
    pub verts: Vec<Vec3>,
    pub faces: Vec<Face>,
    #[serde(default)]
    pub materials: Vec<Material>,
    #[serde(default)]
    pub smooth_angle_deg: Option<f64>,
    #[serde(default)]
    pub weighted_normals: bool,
    /// Per-part export pivot; `None` falls back to the scene's export default.
    #[serde(default)]
    pub pivot: Option<Pivot>,
    /// Optional explicit tangent-frame policy and named OBB decal projection frames.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub render_meta: Option<Box<MeshRenderMeta>>,
    #[serde(default)]
    pub surfaces: Vec<AnalyticSurface>,
    /// How many deliberately separate placements this mesh holds. Instancing sets it, as do
    /// linear and radial patterns that keep their copies apart; lint reads it.
    /// This local lint hint is cleared when separate meshes are combined.
    #[serde(skip)]
    pub placement_count: usize,
    /// Optional author-declared lint intents (`"seated"`, `"reveal"`, `"display"`, `"sheet"`) (#458, #396).
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub intents: BTreeSet<String>,
    next_lineage: LineageId,
    /// Geometry fingerprint (see [`PolyMesh::geometry_fingerprint`]) of the state in which this
    /// mesh was last proven free of self-intersections. Any later edit of `verts` or of a face's
    /// vertex list changes the fingerprint and so voids the certificate automatically; it is
    /// never serialized.
    #[serde(skip)]
    si_cert: Option<u128>,
    /// Geometry fingerprint of the state in which this mesh was last proven a closed, consistently
    /// oriented 2-manifold (every edge used twice in opposite directions, one closed fan around every
    /// vertex, no face repeating a vertex). Lets [`crate::MeshInvariants::compute`] skip the edge
    /// and vertex-fan passes. Voided by any edit, like `si_cert`; never serialized.
    #[serde(skip)]
    manifold_cert: Option<u128>,
}

/// Eight-lane multiply-rotate hasher for [`PolyMesh::geometry_fingerprint`] (deterministic,
/// platform-independent, no dependency). Not cryptographic: it guards against accidental reuse
/// of a certificate after an edit, not against adversarially crafted collisions. Eight independent
/// lanes break the serial multiply chain so 2 vertices (6 words) and 2 triangles/quads (8 words)
/// hash in parallel across integer execution pipes.
pub(crate) struct GeomHasher {
    a: u64,
    b: u64,
    c: u64,
    d: u64,
    e: u64,
    f: u64,
    g: u64,
    h: u64,
}

impl GeomHasher {
    const K0: u64 = 0x9E37_79B9_7F4A_7C15;
    const K1: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const K2: u64 = 0x94D0_49BB_1331_11EB;
    const K3: u64 = 0xBF58_476D_1CE4_E5B9;
    const K4: u64 = 0xD6E8_FEB8_6659_FD93;
    const K5: u64 = 0x5899_65CC_7537_4CC3;
    const K6: u64 = 0xA076_1D64_78BD_642F;
    const K7: u64 = 0xE703_7ED1_A0B4_28DB;

    pub(crate) fn new() -> Self {
        Self {
            a: 0x243F_6A88_85A3_08D3,
            b: 0x1319_8A2E_0370_7344,
            c: 0xA409_3822_299F_31D0,
            d: 0x082E_FA98_EC4E_6C89,
            e: 0x4528_21E6_38D0_1377,
            f: 0xBE54_66CF_34E9_0C6C,
            g: 0xC0AC_29B7_C97C_50DD,
            h: 0x3F84_D5B5_B547_0917,
        }
    }

    #[inline(always)]
    pub(crate) fn word(&mut self, x: u64) {
        self.a = (self.a.rotate_left(23) ^ x).wrapping_mul(Self::K0);
        self.b = (self.b ^ x.rotate_left(31)).wrapping_mul(Self::K1).rotate_left(29);
    }

    #[inline(always)]
    pub(crate) fn words3(&mut self, x0: u64, x1: u64, x2: u64) {
        self.a = (self.a.rotate_left(23) ^ x0).wrapping_mul(Self::K0);
        self.b = (self.b.rotate_left(29) ^ x1).wrapping_mul(Self::K1);
        self.c = (self.c.rotate_left(19) ^ x2).wrapping_mul(Self::K2);
    }

    #[inline(always)]
    fn words6(&mut self, x0: u64, x1: u64, x2: u64, x3: u64, x4: u64, x5: u64) {
        self.a = (self.a.rotate_left(23) ^ x0).wrapping_mul(Self::K0);
        self.b = (self.b.rotate_left(29) ^ x1).wrapping_mul(Self::K1);
        self.c = (self.c.rotate_left(19) ^ x2).wrapping_mul(Self::K2);
        self.d = (self.d.rotate_left(31) ^ x3).wrapping_mul(Self::K3);
        self.e = (self.e.rotate_left(17) ^ x4).wrapping_mul(Self::K4);
        self.f = (self.f.rotate_left(27) ^ x5).wrapping_mul(Self::K5);
    }

    #[inline(always)]
    fn words4(&mut self, x0: u64, x1: u64, x2: u64, x3: u64) {
        self.a = (self.a.rotate_left(23) ^ x0).wrapping_mul(Self::K0);
        self.b = (self.b.rotate_left(29) ^ x1).wrapping_mul(Self::K1);
        self.c = (self.c.rotate_left(19) ^ x2).wrapping_mul(Self::K2);
        self.d = (self.d.rotate_left(31) ^ x3).wrapping_mul(Self::K3);
    }

    #[inline(always)]
    fn words4_hi(&mut self, x0: u64, x1: u64, x2: u64, x3: u64) {
        self.e = (self.e.rotate_left(17) ^ x0).wrapping_mul(Self::K4);
        self.f = (self.f.rotate_left(27) ^ x1).wrapping_mul(Self::K5);
        self.g = (self.g.rotate_left(21) ^ x2).wrapping_mul(Self::K6);
        self.h = (self.h.rotate_left(33) ^ x3).wrapping_mul(Self::K7);
    }

    pub(crate) fn finish(&self) -> u128 {
        let fmix = |mut k: u64| {
            k ^= k >> 33;
            k = k.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
            k ^= k >> 33;
            k = k.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
            k ^ (k >> 33)
        };
        let lo = fmix(
            self.a
                ^ self.c.rotate_left(17)
                ^ self.e.rotate_left(11)
                ^ self.g.rotate_left(37),
        );
        let hi = fmix(
            self.b
                ^ self.d.rotate_left(23)
                ^ self.f.rotate_left(29)
                ^ self.h.rotate_left(41),
        );
        (u128::from(lo) << 64) | u128::from(hi)
    }
}

/// Cosine of a smoothing angle in degrees. Angles above 180 mean 180.
#[inline]
fn smooth_cosine(deg: f64) -> f64 {
    deg.min(180.0).to_radians().cos()
}

impl Default for GeomHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Default for PolyMesh {
    fn default() -> Self {
        Self::new()
    }
}

/// Default auto-smooth dihedral threshold in degrees (keeps 45°/60°/90° hard edges crisp
/// while smoothly shading curved primitives, multi-segment bevels, and organic surfaces).
pub const DEFAULT_SMOOTH_ANGLE_DEG: f64 = 35.0;

impl PolyMesh {
    /// Feed everything this mesh holds to a cache key.
    ///
    /// Both structs are taken apart without `..`, so a new field does not compile until someone
    /// decides how it enters the key.
    pub(crate) fn describe_content(&self, key: &mut crate::op_cache::OpKeyBuilder) {
        let Self {
            verts,
            faces,
            materials,
            smooth_angle_deg,
            weighted_normals,
            pivot,
            render_meta,
            surfaces,
            placement_count,
            intents,
            next_lineage,
            si_cert,
            manifold_cert,
        } = self;
        if materials
            .iter()
            .any(|m| m.base_color_tex.is_some() || m.emissive_tex.is_some())
        {
            key.reject();
        }
        if !key.is_usable() {
            return;
        }

        key.opt_float(*smooth_angle_deg);
        key.word(u64::from(*weighted_normals));
        key.word(*placement_count as u64);
        key.word(*next_lineage);
        key.opt_u128(*si_cert);
        key.opt_u128(*manifold_cert);
        // `Debug` prints floats in shortest round-trip form, which tells all values apart.
        key.debug(pivot);
        key.debug(render_meta);
        key.debug(intents);
        key.debug(materials);

        key.word(surfaces.len() as u64);
        for surface in surfaces {
            key.surface(surface);
        }
        key.word(verts.len() as u64);
        for &v in verts {
            key.point(v);
        }

        /// Marks a face whose tags equal those of the face before it. No tag list is this long.
        const SAME_TAGS: u64 = u32::MAX as u64;
        key.word(faces.len() as u64);
        let mut previous_tags: Option<&[Tag]> = None;
        for face in faces {
            let Face {
                verts,
                lineage,
                tags,
                op_id,
                mat_id,
                uvs,
                colors,
                surface,
            } = face;
            let repeated = previous_tags == Some(tags.as_slice());
            let tag_word = if repeated { SAME_TAGS } else { tags.len() as u64 };
            let surface_word = surface.map_or(0, |s| {
                1 | (u64::from(s.same_sense) << 1) | (u64::from(s.id) << 2)
            });
            let slot = key.op_slot(*op_id);
            key.word(verts.len() as u64 | (tag_word << 32));
            key.word(uvs.len() as u64 | ((colors.len() as u64) << 32));
            key.word(u64::from(slot) | (u64::from(*mat_id) << 32));
            key.word(*lineage);
            key.word(surface_word);
            for &vi in verts {
                key.word(vi as u64);
            }
            if !repeated {
                for tag in tags {
                    key.text(tag);
                }
                previous_tags = Some(tags.as_slice());
            }
            let pair = |a: f32, b: f32| u64::from(a.to_bits()) | (u64::from(b.to_bits()) << 32);
            for &[u, v] in uvs {
                key.word(pair(u, v));
            }
            for &[r, g, b, a] in colors {
                key.word(pair(r, g));
                key.word(pair(b, a));
            }
        }
    }

    /// Rough heap footprint in bytes, for cache budgeting.
    pub(crate) fn heap_estimate(&self) -> usize {
        fn of<T>(items: &[T]) -> usize {
            std::mem::size_of_val(items)
        }
        let per_face: usize = self.faces.iter().map(|f| of(&f.uvs) + of(&f.colors)).sum();
        of(&self.verts) + of(&self.faces) + of(&self.surfaces) + of(&self.materials) + per_face
    }

    /// Fingerprints behind the self-intersection and closed-manifold certificates.
    pub(crate) fn raw_certificates(&self) -> (Option<u128>, Option<u128>) {
        (self.si_cert, self.manifold_cert)
    }

    /// Take over the certificates of a mesh known to have the same content.
    pub(crate) fn set_raw_certificates(&mut self, certs: (Option<u128>, Option<u128>)) {
        (self.si_cert, self.manifold_cert) = certs;
    }

    pub fn new() -> Self {
        Self {
            verts: Vec::new(),
            faces: Vec::new(),
            materials: Vec::new(),
            smooth_angle_deg: Some(DEFAULT_SMOOTH_ANGLE_DEG),
            weighted_normals: true,
            pivot: None,
            render_meta: None,
            surfaces: Vec::new(),
            placement_count: 1,
            intents: BTreeSet::new(),
            next_lineage: 1,
            si_cert: None,
            manifold_cert: None,
        }
    }

    /// Per-face-range normal smoothing spans, non-empty only when heterogeneous parts were merged.
    #[inline]
    #[must_use]
    pub fn smooth_spans(&self) -> &[SmoothSpan] {
        self.render_meta
            .as_deref()
            .map_or(&[], |m| m.smooth_spans.as_slice())
    }

    /// True if any face in this mesh uses smooth shading (`smooth_angle_deg > 0`).
    #[inline]
    #[must_use]
    pub fn has_any_smooth(&self) -> bool {
        let spans = self.smooth_spans();
        if spans.is_empty() {
            self.smooth_angle_deg.is_some_and(|a| a > 0.0)
        } else {
            spans
                .iter()
                .any(|s| s.smooth_angle_deg.is_some_and(|a| a > 0.0))
        }
    }

    /// Return `(smooth_angle_deg, weighted_normals)` for face index `fi`.
    #[inline]
    #[must_use]
    pub fn face_smooth_policy(&self, fi: usize) -> (Option<f64>, bool) {
        let spans = self.smooth_spans();
        if spans.is_empty() {
            return (self.smooth_angle_deg, self.weighted_normals);
        }
        let idx = spans.partition_point(|s| s.face_end <= fi);
        spans
            .get(idx)
            .map_or((self.smooth_angle_deg, self.weighted_normals), |s| {
                (s.smooth_angle_deg, s.weighted_normals)
            })
    }

    /// Replace any heterogeneous per-part smoothing spans (e.g. after remapping faces).
    pub fn set_smooth_spans(&mut self, spans: Vec<SmoothSpan>) {
        if spans.is_empty() {
            if let Some(meta) = self.render_meta.as_deref_mut() {
                meta.smooth_spans.clear();
            }
            return;
        }
        self.render_meta
            .get_or_insert_with(|| Box::new(MeshRenderMeta::default()))
            .smooth_spans = spans;
    }

    /// Explicit tangent-frame generation mode, if configured.
    #[inline]
    #[must_use]
    pub fn tangent_mode(&self) -> Option<TangentMode> {
        self.render_meta.as_ref().and_then(|m| m.tangent_mode)
    }

    /// Set or clear the explicit tangent-frame generation mode.
    pub fn set_tangent_mode(&mut self, mode: Option<TangentMode>) {
        match mode {
            Some(tm) => {
                self.render_meta
                    .get_or_insert_with(|| Box::new(MeshRenderMeta::default()))
                    .tangent_mode = Some(tm);
            }
            None => {
                if let Some(ref mut meta) = self.render_meta {
                    meta.tangent_mode = None;
                    if meta.decal_anchors.is_empty() {
                        self.render_meta = None;
                    }
                }
            }
        }
    }

    /// Attached oriented bounding-box (OBB) decal projection frames.
    #[inline]
    #[must_use]
    pub fn decal_anchors(&self) -> &[DecalAnchor] {
        self.render_meta
            .as_ref()
            .map_or(&[], |m| m.decal_anchors.as_slice())
    }

    /// Infer a revolution `(origin, axis)` from this mesh's active analytic quadric surfaces
    /// (falling back to `(aabb.center(), +Z)` when no revolved surface is tagged).
    #[must_use]
    pub fn infer_radial_axis(&self) -> (Vec3, Vec3) {
        for f in &self.faces {
            if let Some(sr) = f.surface {
                if let Some(&surf) = self.surfaces.get(sr.id as usize) {
                    match surf {
                        AnalyticSurface::Cylinder { origin, axis, .. }
                        | AnalyticSurface::Cone { origin, axis, .. } => {
                            if axis.len_sq() > 1e-12 {
                                return (origin, axis.normalized());
                            }
                        }
                        AnalyticSurface::Torus { center, axis, .. } => {
                            if axis.len_sq() > 1e-12 {
                                return (center, axis.normalized());
                            }
                        }
                        AnalyticSurface::Plane { .. } | AnalyticSurface::Sphere { .. } => {}
                    }
                }
            }
        }
        let c = if self.verts.is_empty() {
            Vec3::ZERO
        } else {
            self.aabb().center()
        };
        (c, Vec3::Z)
    }

    /// Attach or replace a named [`DecalAnchor`] on this mesh.
    pub fn add_decal_anchor(&mut self, anchor: DecalAnchor) {
        let anchors = &mut self
            .render_meta
            .get_or_insert_with(|| Box::new(MeshRenderMeta::default()))
            .decal_anchors;
        if let Some(existing) = anchors.iter_mut().find(|a| a.name == anchor.name) {
            *existing = anchor;
        } else {
            anchors.push(anchor);
        }
    }

    /// 128-bit fingerprint of everything the self-intersection check reads: vertex positions
    /// (exact bits) and every face's vertex list in order. O(V + corners), no allocation.
    pub fn geometry_fingerprint(&self) -> u128 {
        let mut h = GeomHasher::new();
        h.word(self.verts.len() as u64);
        let mut vpairs = self.verts.chunks_exact(2);
        for pair in vpairs.by_ref() {
            let v0 = pair[0];
            let v1 = pair[1];
            h.words6(
                v0.x.to_bits(),
                v0.y.to_bits(),
                v0.z.to_bits(),
                v1.x.to_bits(),
                v1.y.to_bits(),
                v1.z.to_bits(),
            );
        }
        if let Some(&v) = vpairs.remainder().first() {
            h.words3(v.x.to_bits(), v.y.to_bits(), v.z.to_bits());
        }
        h.word(self.faces.len() as u64);
        #[inline(always)]
        fn pack_face4(fv: &[usize]) -> Option<[u64; 4]> {
            match *fv {
                [v0, v1, v2] => Some([3 | (1 << 63), v0 as u64, v1 as u64, v2 as u64]),
                [v0, v1, v2, v3] => {
                    let v0u = v0 as u64;
                    if v0u < (1u64 << 62) {
                        Some([v0u | (1u64 << 62), v1 as u64, v2 as u64, v3 as u64])
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }
        #[inline(always)]
        fn hash_face_lo(h: &mut GeomHasher, fv: &[usize]) {
            if let Some([w0, w1, w2, w3]) = pack_face4(fv) {
                h.words4(w0, w1, w2, w3);
            } else {
                h.word(fv.len() as u64 | (1 << 63));
                for &vi in fv {
                    h.word(vi as u64);
                }
            }
        }
        let mut fpairs = self.faces.chunks_exact(2);
        for pair in fpairs.by_ref() {
            let fv0 = pair[0].verts.as_slice();
            let fv1 = pair[1].verts.as_slice();
            if let (Some([a0, a1, a2, a3]), Some([b0, b1, b2, b3])) = (pack_face4(fv0), pack_face4(fv1)) {
                // Hash both faces in parallel across lanes a..d and e..h (2x ILP).
                h.words4(a0, a1, a2, a3);
                h.words4_hi(b0, b1, b2, b3);
            } else {
                hash_face_lo(&mut h, fv0);
                hash_face_lo(&mut h, fv1);
            }
        }
        if let Some(rem) = fpairs.remainder().first() {
            hash_face_lo(&mut h, rem.verts.as_slice());
        }
        h.finish()
    }

    /// True if this exact geometry was proven free of self-intersections (by the full check or
    /// incrementally by a boolean from a certified operand). Costs one fingerprint pass.
    pub fn self_intersection_certified(&self) -> bool {
        self.si_cert.is_some_and(|c| c == self.geometry_fingerprint())
    }

    /// True if this exact geometry was proven a closed, consistently oriented 2-manifold without
    /// pinched vertices (see `manifold_cert`). Costs one fingerprint pass.
    pub fn manifold_certified(&self) -> bool {
        self.manifold_cert.is_some_and(|c| c == self.geometry_fingerprint())
    }

    /// `(self_intersection_certified(), manifold_certified())` for one fingerprint pass.
    pub(crate) fn certificates(&self) -> (bool, bool) {
        if self.si_cert.is_none() && self.manifold_cert.is_none() {
            return (false, false);
        }
        let fp = self.geometry_fingerprint();
        (self.si_cert == Some(fp), self.manifold_cert == Some(fp))
    }

    /// Record the certificates just proven for the current geometry (one fingerprint pass); only
    /// the checks that prove them call this. A `false` leaves that certificate as it was: a stale
    /// one never matches the fingerprint.
    #[doc(hidden)]
    pub fn add_certificates(&mut self, self_intersection_free: bool, manifold: bool) {
        if !self_intersection_free && !manifold {
            return;
        }
        let fp = self.geometry_fingerprint();
        if self_intersection_free {
            self.si_cert = Some(fp);
        }
        if manifold {
            self.manifold_cert = Some(fp);
        }
    }

    /// True if no face lists a vertex twice (from face `from` on). With an edge-manifold,
    /// pinch-free proof this rules out the one case the boolean proofs and
    /// [`crate::MeshInvariants::compute`] judge differently: a face using an edge twice.
    pub(crate) fn faces_have_distinct_verts(&self, from: usize) -> bool {
        self.faces[from.min(self.faces.len())..].iter().all(|f| {
            let v = &f.verts;
            match v.len() {
                0..=2 => false,
                3 => v[0] != v[1] && v[1] != v[2] && v[0] != v[2],
                n => (1..n).all(|i| !v[..i].contains(&v[i])),
            }
        })
    }

    /// Append an exact [`AnalyticSurface`] entry to this mesh's surface table and return its ID.
    #[inline]
    pub fn add_surface(&mut self, surf: AnalyticSurface) -> u32 {
        let id = self.surfaces.len() as u32;
        self.surfaces.push(surf);
        id
    }

    /// Clear all analytic surface metadata (e.g. after nonlinear deformation or remeshing).
    pub fn clear_surfaces(&mut self) {
        self.surfaces.clear();
        for f in &mut self.faces {
            f.surface = None;
        }
    }

    /// Compute per-face-corner shading normals in flat contiguous buffers `(normals, face_offsets)`
    /// where face `fi`'s corner normals occupy `&normals[face_offsets[fi]..face_offsets[fi + 1]]`.
    pub fn compute_corner_normals_flat(&self) -> (Vec<Vec3>, Vec<usize>) {
        let nf = self.faces.len();
        let mut face_offsets: Vec<usize> = Vec::with_capacity(nf + 1);
        let mut total_corners = 0usize;
        face_offsets.push(0);
        let spans = self.smooth_spans();
        let has_spans = !spans.is_empty();
        let (face_cos_thresh, face_weighted, face_span_id, any_weighted, any_smooth): (
            Vec<Option<f64>>,
            Vec<bool>,
            Vec<usize>,
            bool,
            bool,
        ) = if has_spans {
            let mut f_ct = Vec::with_capacity(nf);
            let mut f_wt = Vec::with_capacity(nf);
            let mut f_sid = Vec::with_capacity(nf);
            let mut any_w = false;
            let mut any_s = false;
            let mut si = 0usize;
            for fi in 0..nf {
                while si < spans.len() && fi >= spans[si].face_end {
                    si += 1;
                }
                let (ang, wt) = spans
                    .get(si)
                    .map_or((self.smooth_angle_deg, self.weighted_normals), |s| {
                        (s.smooth_angle_deg, s.weighted_normals)
                    });
                let ct = ang
                    .filter(|&deg| deg > 0.0)
                    .map(smooth_cosine);
                if ct.is_some() {
                    any_s = true;
                    if wt {
                        any_w = true;
                    }
                }
                f_ct.push(ct);
                f_wt.push(wt);
                f_sid.push(si);
            }
            (f_ct, f_wt, f_sid, any_w, any_s)
        } else {
            let ct = self
                .smooth_angle_deg
                .filter(|&deg| deg > 0.0)
                .map(smooth_cosine);
            let wt = self.weighted_normals;
            (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                wt && ct.is_some(),
                ct.is_some(),
            )
        };
        let cos_thresh = if has_spans {
            None
        } else {
            self.smooth_angle_deg
                .filter(|&deg| deg > 0.0)
                .map(|deg| deg.clamp(0.0, 180.0).to_radians().cos())
        };
        let weighted = any_weighted;
        let face_ct = |fi: usize| -> Option<f64> {
            if has_spans {
                face_cos_thresh[fi]
            } else {
                cos_thresh
            }
        };
        let face_wt = |fi: usize| -> bool {
            if has_spans {
                face_weighted[fi]
            } else {
                weighted
            }
        };

        let mut raw_area = Vec::new();
        let mut is_bevel_face = Vec::new();
        let mut tri_verts: Vec<[u32; 3]> = Vec::new();
        let mut group_init: Vec<u32> = Vec::new();
        let mut any_bevel = false;
        let mut any_degen = false;
        let can_pack_tris = self.verts.len() <= u32::MAX as usize;
        let nf_u32 = nf as u32;
        let degenerate = nf_u32 + 2;
        let unweighted = nf_u32 + 3;
        let face_n = if weighted {
            let mut normals = Vec::with_capacity(nf);
            raw_area.reserve_exact(nf);
            group_init.reserve_exact(nf);
            if can_pack_tris
                && nf > 0
                && self.faces[0].verts.len() == 3
                && self.faces[nf / 2].verts.len() == 3
                && self.faces[nf - 1].verts.len() == 3
            {
                tri_verts.reserve_exact(nf);
            }
            for (fi, f) in self.faces.iter().enumerate() {
                total_corners += f.verts.len();
                face_offsets.push(total_corners);
                let (normal, area, is_degen) = match *f.verts.as_slice() {
                    [a, b, c] => {
                        if can_pack_tris && tri_verts.len() == fi {
                            tri_verts.push([a as u32, b as u32, c as u32]);
                        }
                        // The same cross product gives direction and twice the area with 1 sqrt.
                        let cross = self.triangle_cross(a, b, c);
                        let len = cross.len();
                        if len > 1e-15 {
                            (cross / len, 0.5 * len, false)
                        } else {
                            (Vec3::ZERO, 0.5 * len, true)
                        }
                    }
                    [a, b, c, d] => {
                        tri_verts.clear();
                        // Keep Newell's normal and the fan area in their original
                        // summation orders, sharing the translated coordinates.
                        let origin = self.verts[a];
                        let b = self.verts[b] - origin;
                        let c = self.verts[c] - origin;
                        let d = self.verts[d] - origin;
                        let mut normal = Vec3::ZERO;
                        for (u, v) in [(Vec3::ZERO, b), (b, c), (c, d), (d, Vec3::ZERO)] {
                            normal += newell_edge(u, v);
                        }
                        let area = 0.5 * (b.cross(c) + c.cross(d)).len();
                        let n = normal.normalized();
                        (n, area, n.len_sq() <= 1e-18)
                    }
                    _ => {
                        tri_verts.clear();
                        let n = self.face_normal(fi);
                        (n, self.face_area(fi), n.len_sq() <= 1e-18)
                    }
                };
                normals.push(normal);
                raw_area.push(area.max(1e-12));
                let bevel = !f.tags.is_empty() && f.tags.iter().any(Tag::is_bevel_tag);
                if bevel {
                    if !any_bevel {
                        any_bevel = true;
                        is_bevel_face.resize(nf, false);
                    }
                    is_bevel_face[fi] = true;
                }
                if is_degen {
                    any_degen = true;
                    group_init.push(degenerate);
                } else if has_spans && (!face_weighted[fi] || face_cos_thresh[fi].is_none()) {
                    group_init.push(unweighted);
                } else {
                    group_init.push(nf_u32 + u32::from(bevel));
                }
            }
            normals
        } else {
            let mut normals = Vec::with_capacity(nf);
            for (fi, f) in self.faces.iter().enumerate() {
                total_corners += f.verts.len();
                face_offsets.push(total_corners);
                let normal = if let &[a, b, c] = f.verts.as_slice() {
                    self.triangle_cross(a, b, c).normalized()
                } else {
                    self.face_normal(fi)
                };
                any_degen |= normal.len_sq() <= 1e-18;
                normals.push(normal);
            }
            if !any_smooth && !any_degen {
                let mut flat = Vec::with_capacity(total_corners);
                // A nondegenerate face has at least three corners, so this
                // total is possible only when every face is a triangle.
                if total_corners == 3 * nf {
                    for normal in normals {
                        flat.extend_from_slice(&[normal; 3]);
                    }
                } else {
                    for (&normal, &end) in normals.iter().zip(&face_offsets[1..]) {
                        flat.resize(end, normal);
                    }
                }
                return (flat, face_offsets);
            }
            // Even unweighted shading needs areas to repair degenerate faces.
            if any_degen {
                raw_area = (0..nf).map(|fi| self.face_area(fi).max(1e-12)).collect();
            }
            normals
        };

        // Store incident (face, global corner) pairs in face order. Both the coplanar
        // flood fill and the shading pass need this order for reproducible sums.
        let nv = self.verts.len();
        // Short, degenerate faces can reference missing vertices. Keep their
        // corners in a final bucket so they still receive the fallback normal.
        let mut v_ptr = vec![0u32; nv + 2];
        let all_tris = weighted && tri_verts.len() == nf;
        let mut all_in_bounds = all_tris;
        if all_tris {
            for &[a, b, c] in &tri_verts {
                let (au, bu, cu) = (a as usize, b as usize, c as usize);
                if au < nv && bu < nv && cu < nv {
                    v_ptr[au + 1] += 1;
                    v_ptr[bu + 1] += 1;
                    v_ptr[cu + 1] += 1;
                } else {
                    all_in_bounds = false;
                    v_ptr[au.min(nv) + 1] += 1;
                    v_ptr[bu.min(nv) + 1] += 1;
                    v_ptr[cu.min(nv) + 1] += 1;
                }
            }
        } else {
            for f in &self.faces {
                for &vi in &f.verts {
                    v_ptr[vi.min(nv) + 1] += 1;
                }
            }
        }
        // Each count becomes a write cursor, then the exclusive end of that vertex's fan.
        let mut start = 0;
        for count in &mut v_ptr[1..] {
            let len = *count;
            *count = start;
            start += len;
        }
        let total_inc = start as usize;
        let mut v_inc: Vec<(u32, u32)> = Vec::with_capacity(total_inc);
        {
            let spare = v_inc.spare_capacity_mut();
            if all_in_bounds {
                for (fi, &[a, b, c]) in tri_verts.iter().enumerate() {
                    let base = (fi * 3) as u32;
                    let fi32 = fi as u32;
                    let ea = &mut v_ptr[a as usize + 1];
                    spare[*ea as usize].write((fi32, base));
                    *ea += 1;
                    let eb = &mut v_ptr[b as usize + 1];
                    spare[*eb as usize].write((fi32, base + 1));
                    *eb += 1;
                    let ec = &mut v_ptr[c as usize + 1];
                    spare[*ec as usize].write((fi32, base + 2));
                    *ec += 1;
                }
            } else if all_tris {
                for (fi, &[a, b, c]) in tri_verts.iter().enumerate() {
                    let base = (fi * 3) as u32;
                    let fi32 = fi as u32;
                    for (ci, vi) in [a as usize, b as usize, c as usize].into_iter().enumerate() {
                        let end = &mut v_ptr[vi.min(nv) + 1];
                        spare[*end as usize].write((fi32, base + ci as u32));
                        *end += 1;
                    }
                }
            } else {
                for (fi, f) in self.faces.iter().enumerate() {
                    let base = face_offsets[fi];
                    let fi32 = fi as u32;
                    for (ci, &vi) in f.verts.iter().enumerate() {
                        let end = &mut v_ptr[vi.min(nv) + 1];
                        spare[*end as usize].write((fi32, (base + ci) as u32));
                        *end += 1;
                    }
                }
            }
        }
        // SAFETY: Pass 1 and Pass 2 visit the exact same vertex corners, advancing `v_ptr[1..]`
        // cursors across every slot in `0..total_inc` exactly once.
        unsafe { v_inc.set_len(total_inc) };

        let incident = |vi: usize| &v_inc[v_ptr[vi] as usize..v_ptr[vi + 1] as usize];
        let mut shared_groups = None;

        // Group edge-connected coplanar faces (`dihedral < ~0.08°`) with matching bevel-ness and
        // smoothing span so boolean triangulation into uneven sliver triangles never skews planar
        // CAD shading normals.
        let (face_eff_n, face_eff_area): (Vec<Vec3>, Vec<f64>) =
            if weighted && nf > 0 {
                // Group IDs are seed indices below nf. Larger values represent
                // unassigned primary, bevel, degenerate, and unweighted faces, respectively.
                let mut group = group_init;
                let mut eff_n = face_n;
                let mut eff_a: Vec<f64> = Vec::with_capacity(nf);
                let mut queue = Vec::with_capacity(16);
                let eff_a_buf = eff_a.spare_capacity_mut();
                for seed in 0..nf {
                    let pending = group[seed];
                    if pending < nf_u32 {
                        continue;
                    }
                    let seed_u32 = seed as u32;
                    group[seed] = seed_u32;
                    let n_seed = eff_n[seed];
                    if pending == degenerate {
                        eff_a_buf[seed].write(raw_area[seed]);
                        eff_n[seed] = Vec3::ZERO;
                        continue;
                    }
                    if pending == unweighted {
                        eff_a_buf[seed].write(raw_area[seed]);
                        continue;
                    }
                    let sid_seed = if has_spans { face_span_id[seed] } else { 0 };
                    let mut sum_a = 0.0;
                    let mut sum_n = Vec3::ZERO;
                    queue.push(seed);
                    while let Some(cur) = queue.pop() {
                        let a = raw_area[cur];
                        sum_a += a;
                        sum_n += eff_n[cur] * a;
                        if all_tris {
                            let [v0, v1, v2] = tri_verts[cur];
                            let i0 = incident(v0 as usize);
                            let i1 = incident(v1 as usize);
                            let i2 = incident(v2 as usize);
                            for (u32_u, iu, u32_v, iv) in [
                                (v0, i0, v1, i1),
                                (v1, i1, v2, i2),
                                (v2, i2, v0, i0),
                            ] {
                                if u32_u == u32_v {
                                    continue;
                                }
                                let (fan, other) = if iu.len() <= iv.len() {
                                    (iu, u32_v)
                                } else {
                                    (iv, u32_u)
                                };
                                for &(nb, _) in fan {
                                    let nb = nb as usize;
                                    if group[nb] == pending
                                        && (!has_spans || face_span_id[nb] == sid_seed)
                                    {
                                        let [ta, tb, tc] = tri_verts[nb];
                                        if (ta == other || tb == other || tc == other)
                                            && n_seed.dot(eff_n[nb]) >= 1.0 - 1e-6
                                        {
                                            group[nb] = seed_u32;
                                            queue.push(nb);
                                        }
                                    }
                                }
                            }
                        } else {
                            let verts = &self.faces[cur].verts;
                            let m = verts.len();
                            for i in 0..m {
                                let u = verts[i];
                                let v = verts[if i + 1 < m { i + 1 } else { 0 }];
                                if u == v {
                                    continue;
                                }
                                // Scan the smaller endpoint fan in face order. The other
                                // vertex must be adjacent, since it could lie on a diagonal.
                                let iu = incident(u);
                                let iv = incident(v);
                                let (fan, other) = if iu.len() <= iv.len() {
                                    (iu, v)
                                } else {
                                    (iv, u)
                                };
                                for &(nb, corner) in fan {
                                    let nb = nb as usize;
                                    if group[nb] == pending
                                        && (!has_spans || face_span_id[nb] == sid_seed)
                                        && n_seed.dot(eff_n[nb]) >= 1.0 - 1e-6
                                    {
                                        let ring = &self.faces[nb].verts;
                                        // Every pair of distinct triangle vertices is an edge.
                                        let adjacent = if let &[a, b, c] = ring.as_slice() {
                                            a == other || b == other || c == other
                                        } else {
                                            let at = corner as usize - face_offsets[nb];
                                            let prev = if at == 0 { ring.len() - 1 } else { at - 1 };
                                            let next = if at + 1 == ring.len() { 0 } else { at + 1 };
                                            ring[prev] == other || ring[next] == other
                                        };
                                        if adjacent {
                                            group[nb] = seed_u32;
                                            queue.push(nb);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // The flood fill consumed the seed's original normal. No later
                    // group can visit it, so its slot can hold the group result.
                    eff_a_buf[seed].write(sum_a.max(1e-12));
                    eff_n[seed] = if sum_n.len_sq() > 1e-18 {
                        sum_n.normalized()
                    } else {
                        n_seed
                    };
                }
                let mut shared = false;
                for (fi, &seed_u32) in group.iter().enumerate() {
                    let seed = seed_u32 as usize;
                    if fi != seed {
                        eff_n[fi] = eff_n[seed];
                        // SAFETY: `seed < fi` (assigned by an earlier outer-loop iteration) so
                        // `eff_a_buf[seed]` was already initialized above.
                        let sa = unsafe { eff_a_buf[seed].assume_init() };
                        eff_a_buf[fi].write(sa);
                        shared = true;
                    }
                }
                // SAFETY: Every face `fi` is either its own seed (written in the flood-fill loop)
                // or copied from its already-initialized seed in the propagation loop above.
                unsafe { eff_a.set_len(nf) };
                if shared {
                    // Singleton groups have no shared results to cache.
                    shared_groups = Some(group);
                }
                (eff_n, eff_a)
            } else {
                // Only weighted smoothing reads effective areas.
                (face_n, Vec::new())
            };

        // Lazily compute each face's area- and angle-weighted corner normals only when a vertex
        // actually blends across >= 2 distinct face normals, skipping `sqrt`/`acos` for all flat
        // coplanar regions and sharp-edge faces.
        let fn_valid: Vec<bool> = if any_degen {
            face_eff_n.iter().map(|n| n.len_sq() > 1e-18).collect()
        } else {
            Vec::new()
        };
        let fn_is_valid = |fi: usize| !any_degen || fn_valid[fi];
        let is_bevel = |fi: usize| any_bevel && is_bevel_face[fi];
        #[inline(always)]
        fn is_cardinal_unit(n: Vec3) -> bool {
            let zx = n.x.to_bits() == 0;
            let zy = n.y.to_bits() == 0;
            let zz = n.z.to_bits() == 0;
            (zx && zy && n.z.abs() == 1.0)
                || (zx && zz && n.y.abs() == 1.0)
                || (zy && zz && n.x.abs() == 1.0)
        }
        #[inline(always)]
        fn corner_angle_weighted(fn0: Vec3, w_base: f64, incoming: Vec3, outgoing: Vec3) -> Vec3 {
            let dot = incoming.dot(outgoing);
            let angle = if dot == 0.0 {
                // Exact IEEE-754 identity: `acos(±0.0) == FRAC_PI_2`, skipping libm on right corners.
                std::f64::consts::FRAC_PI_2
            } else {
                let clipped = if dot.abs() > 1.0 {
                    1.0_f64.copysign(dot)
                } else {
                    dot
                };
                clipped.acos().max(1e-4)
            };
            fn0 * (w_base * angle)
        }
        let eager = any_smooth && shared_groups.is_none();
        let mut corner_weighted_n: Vec<std::mem::MaybeUninit<Vec3>> = if eager {
            Vec::with_capacity(total_corners)
        } else {
            Vec::new()
        };
        if eager {
            for (fi, f) in self.faces.iter().enumerate() {
                if !fn_is_valid(fi) || (has_spans && face_cos_thresh[fi].is_none()) {
                    corner_weighted_n
                        .resize_with(face_offsets[fi + 1], || std::mem::MaybeUninit::new(Vec3::ZERO));
                    continue;
                }
                let fn0 = face_eff_n[fi];
                let w_base = if face_wt(fi) { face_eff_area[fi] } else { 1.0 };
                match *f.verts.as_slice() {
                    [a, b, c] => {
                        let (a, b, c) = (self.verts[a], self.verts[b], self.verts[c]);
                        let ab = (b - a).normalized();
                        let bc = (c - b).normalized();
                        let ca = (a - c).normalized();
                        corner_weighted_n.extend_from_slice(&[
                            std::mem::MaybeUninit::new(corner_angle_weighted(fn0, w_base, -ca, ab)),
                            std::mem::MaybeUninit::new(corner_angle_weighted(fn0, w_base, -ab, bc)),
                            std::mem::MaybeUninit::new(corner_angle_weighted(fn0, w_base, -bc, ca)),
                        ]);
                    }
                    [a, b, c, d] => {
                        let (a, b, c, d) =
                            (self.verts[a], self.verts[b], self.verts[c], self.verts[d]);
                        let ab = (b - a).normalized();
                        let bc = (c - b).normalized();
                        let cd = (d - c).normalized();
                        let da = (a - d).normalized();
                        corner_weighted_n.extend_from_slice(&[
                            std::mem::MaybeUninit::new(corner_angle_weighted(fn0, w_base, -da, ab)),
                            std::mem::MaybeUninit::new(corner_angle_weighted(fn0, w_base, -ab, bc)),
                            std::mem::MaybeUninit::new(corner_angle_weighted(fn0, w_base, -bc, cd)),
                            std::mem::MaybeUninit::new(corner_angle_weighted(fn0, w_base, -cd, da)),
                        ]);
                    }
                    _ => {
                        let k = f.verts.len();
                        let mut p = self.verts[f.verts[0]];
                        let closing = (p - self.verts[f.verts[k - 1]]).normalized();
                        let mut incoming = -closing;
                        for &next in &f.verts[1..] {
                            let q = self.verts[next];
                            let outgoing = (q - p).normalized();
                            corner_weighted_n.push(std::mem::MaybeUninit::new(
                                corner_angle_weighted(fn0, w_base, incoming, outgoing),
                            ));
                            incoming = -outgoing;
                            p = q;
                        }
                        corner_weighted_n.push(std::mem::MaybeUninit::new(
                            corner_angle_weighted(fn0, w_base, incoming, closing),
                        ));
                    }
                }
            }
        }
        let mut face_weighted_done: Vec<bool> = Vec::new();
        let ensure_face_weighted = |fi: usize,
                                    corner_weighted_n: &mut Vec<std::mem::MaybeUninit<Vec3>>,
                                    face_weighted_done: &mut Vec<bool>| {
            if corner_weighted_n.is_empty() {
                corner_weighted_n.reserve_exact(total_corners);
                // SAFETY: `MaybeUninit<Vec3>` requires no initialization; every read below is
                // guarded by `face_weighted_done[fi]`, which is set only after writing `off..off+k`.
                unsafe { corner_weighted_n.set_len(total_corners) };
                face_weighted_done.resize(nf, false);
            }
            if face_weighted_done[fi] {
                return;
            }
            face_weighted_done[fi] = true;
            let off = if all_tris { fi * 3 } else { face_offsets[fi] };
            if !fn_is_valid(fi) {
                for slot in &mut corner_weighted_n[off..face_offsets[fi + 1]] {
                    slot.write(Vec3::ZERO);
                }
                return;
            }
            let fn0 = face_eff_n[fi];
            let w_base = if face_wt(fi) { face_eff_area[fi] } else { 1.0 };
            if all_tris {
                let [a, b, c] = tri_verts[fi];
                let (a, b, c) = (
                    self.verts[a as usize],
                    self.verts[b as usize],
                    self.verts[c as usize],
                );
                let ab = (b - a).normalized();
                let bc = (c - b).normalized();
                let ca = (a - c).normalized();
                corner_weighted_n[off].write(corner_angle_weighted(fn0, w_base, -ca, ab));
                corner_weighted_n[off + 1].write(corner_angle_weighted(fn0, w_base, -ab, bc));
                corner_weighted_n[off + 2].write(corner_angle_weighted(fn0, w_base, -bc, ca));
                return;
            }
            let f = &self.faces[fi];
            match *f.verts.as_slice() {
                [a, b, c] => {
                    let (a, b, c) = (self.verts[a], self.verts[b], self.verts[c]);
                    let ab = (b - a).normalized();
                    let bc = (c - b).normalized();
                    let ca = (a - c).normalized();
                    corner_weighted_n[off].write(corner_angle_weighted(fn0, w_base, -ca, ab));
                    corner_weighted_n[off + 1].write(corner_angle_weighted(fn0, w_base, -ab, bc));
                    corner_weighted_n[off + 2].write(corner_angle_weighted(fn0, w_base, -bc, ca));
                }
                [a, b, c, d] => {
                    let (a, b, c, d) =
                        (self.verts[a], self.verts[b], self.verts[c], self.verts[d]);
                    let ab = (b - a).normalized();
                    let bc = (c - b).normalized();
                    let cd = (d - c).normalized();
                    let da = (a - d).normalized();
                    corner_weighted_n[off].write(corner_angle_weighted(fn0, w_base, -da, ab));
                    corner_weighted_n[off + 1].write(corner_angle_weighted(fn0, w_base, -ab, bc));
                    corner_weighted_n[off + 2].write(corner_angle_weighted(fn0, w_base, -bc, cd));
                    corner_weighted_n[off + 3].write(corner_angle_weighted(fn0, w_base, -cd, da));
                }
                _ => {
                    let k = f.verts.len();
                    let mut p = self.verts[f.verts[0]];
                    let closing = (p - self.verts[f.verts[k - 1]]).normalized();
                    let mut incoming = -closing;
                    for (ci, &next) in f.verts[1..].iter().enumerate() {
                        let q = self.verts[next];
                        let outgoing = (q - p).normalized();
                        corner_weighted_n[off + ci]
                            .write(corner_angle_weighted(fn0, w_base, incoming, outgoing));
                        incoming = -outgoing;
                        p = q;
                    }
                    corner_weighted_n[off + k - 1]
                        .write(corner_angle_weighted(fn0, w_base, incoming, closing));
                }
            }
        };

        // Area-weighted normal of the valid faces around a vertex, zero without any.
        let sharp: Vec<_> = self.faces.iter().map(|f| f.has_tag("studio:sharp_cap")).collect();
        let normal_around = |vi: usize| -> Vec3 {
            let mut acc = Vec3::ZERO;
            if vi < nv {
                for &(nfi_u32, _) in incident(vi) {
                    let nfi = nfi_u32 as usize;
                    if fn_is_valid(nfi) {
                        acc += face_eff_n[nfi] * raw_area[nfi];
                    }
                }
            }
            acc
        };

        // Unit normal for a corner at `vi` of a degenerate face `fi`: borrowed from the faces at
        // this corner, else from those at any of its corners, else up.
        let borrowed_normal = |fi: usize, vi: usize| -> Vec3 {
            let mut borrowed = normal_around(vi).normalized();
            if borrowed == Vec3::ZERO {
                for &ovi in &self.faces[fi].verts {
                    borrowed += normal_around(ovi);
                }
                borrowed = borrowed.normalized();
            }
            // False for NaN too, which malformed coordinates can cause.
            if (borrowed.len_sq() - 1.0).abs() < 1e-6 {
                borrowed
            } else {
                Vec3::Z
            }
        };

        // Each bit records one angle test. Reuse the masks across corners, growing
        // only for vertices with unusually many incident faces.
        const MASK_BITS: usize = u64::BITS as usize;
        let mut masks = Vec::new();
        // A fan of valid primary faces needs only one eligibility mask.
        let all_primary = !has_spans && weighted && !any_degen && !any_bevel;
        // Half-angle cosine bound for spherical triangle-inequality fast path:
        // if every face normal in a vertex fan satisfies `fn0.dot(fn_j) >= half_cos`, then
        // every pair satisfies `fn_i.dot(fn_j) >= cos_thresh > thresh`, so all corners share
        // the exact full-fan normal without computing `k^2` pairwise dot products.
        let half_cos = cos_thresh.map(|ct| {
            if ct <= -1.0 {
                -2.0
            } else {
                ((1.0 + ct) * 0.5).sqrt() + 1e-6
            }
        });
        const CACHE_SIZE: usize = 4;
        let mut flat: Vec<Vec3> = Vec::with_capacity(total_corners);
        {
            let flat_buf = flat.spare_capacity_mut();
            for vi in 0..=nv {
                let inc = incident(vi);
                if inc.is_empty() {
                    continue;
                }
                // Fast path for smooth interior vertices where all incident faces lie within
                // half the smoothing angle of the first face (spherical triangle inequality).
                if all_primary && !inc.iter().any(|&(f, _)| sharp[f as usize]) && vi < nv && inc.len() >= 2 && inc.len() <= MASK_BITS {
                    if let Some(hc) = half_cos {
                        let f0 = inc[0].0 as usize;
                        let fn0 = face_eff_n[f0];
                        // Check compact 4-byte coplanar group IDs first when shared groups exist:
                        // all interior flat-cap vertices match `g0` without touching 24 B `face_eff_n`
                        // or 8 B `face_eff_area` for the rest of the fan.
                        if let Some(groups) = shared_groups.as_ref().filter(|_| !inc.iter().any(|&(f, _)| sharp[f as usize])) {
                            let g0 = groups[f0];
                            if is_cardinal_unit(fn0)
                                && inc[1..].iter().all(|&(nfi, _)| groups[nfi as usize] == g0)
                            {
                                for &(_, corner) in inc {
                                    flat_buf[corner as usize].write(fn0);
                                }
                                continue;
                            }
                        }
                        let mut all_close = true;
                        let mut all_same = true;
                        let mut max_area = face_eff_area[f0];
                        for &(nfi, _) in &inc[1..] {
                            let nfi = nfi as usize;
                            let n_other = face_eff_n[nfi];
                            if n_other != fn0 {
                                all_same = false;
                                if fn0.dot(n_other) < hc {
                                    all_close = false;
                                    break;
                                }
                            }
                            max_area = max_area.max(face_eff_area[nfi]);
                        }
                        if all_same && is_cardinal_unit(fn0) {
                            for &(_, corner) in inc {
                                flat_buf[corner as usize].write(fn0);
                            }
                            continue;
                        }
                        if all_close {
                            let mut acc = Vec3::ZERO;
                            for &(nfi, corner) in inc {
                                let nfi_u = nfi as usize;
                                if face_eff_area[nfi_u] * 16.0 >= max_area {
                                    if !eager {
                                        ensure_face_weighted(nfi_u, &mut corner_weighted_n, &mut face_weighted_done);
                                    }
                                    // SAFETY: Either `eager` initialized all corners or `ensure_face_weighted`
                                    // initialized `nfi_u`'s corners (including `corner`).
                                    acc += unsafe { corner_weighted_n[corner as usize].assume_init() };
                                }
                            }
                            if acc.len_sq() > 1e-18 {
                                let n = acc.normalized();
                                for &(_, corner) in inc {
                                    flat_buf[corner as usize].write(n);
                                }
                                continue;
                            }
                        }
                    }
                }

                let mut cached = [(u32::MAX, 0usize); CACHE_SIZE];
                let mut next = 0;
                let mut last_mask = 0u64;
                let mut last_corner = 0usize;
                for &(fi, corner) in inc {
                    let fi = fi as usize;
                    let corner = corner as usize;
                    let fn0 = face_eff_n[fi];
                    let fn0_valid = fn_is_valid(fi);
                    let ct_opt = face_ct(fi);
                    let wt_here = face_wt(fi);
                    let sid_here = if has_spans { face_span_id[fi] } else { 0 };
                    // Without a smoothing angle the face normal stands alone.
                    let flat_shaded = ct_opt.is_none() && fn0_valid;
                    let mut acc = if flat_shaded { fn0 } else { Vec3::ZERO };
                    if let Some(ct) = ct_opt {
                        let thresh = ct - 1e-6;
                        if fn0_valid && vi < nv {
                            if let Some(groups) = shared_groups.as_ref().filter(|_| !inc.iter().any(|&(f, _)| sharp[f as usize])) {
                                let gid = groups[fi];
                                if let Some(&(_, prev)) = cached.iter().find(|&&(g, _)| g == gid) {
                                    // SAFETY: `prev` was written on an earlier iteration of this `inc` loop.
                                    let prev_n = unsafe { flat_buf[prev].assume_init() };
                                    flat_buf[corner].write(prev_n);
                                    continue;
                                }
                                cached[next] = (gid, corner);
                                next = (next + 1) % CACHE_SIZE;
                            }
                            if all_primary && inc.len() <= MASK_BITS {
                                let mut mask = 0u64;
                                let mut max_area = 0.0f64;
                                let mut same_normal = true;
                                for (i, &(nfi, _)) in inc.iter().enumerate() {
                                    let nfi = nfi as usize;
                                    if fi != nfi && (sharp[fi] || sharp[nfi]) { continue; }
                                    let n_other = face_eff_n[nfi];
                                    let eligible = if n_other == fn0 {
                                        true
                                    } else if fn0.dot(n_other) >= thresh {
                                        same_normal = false;
                                        true
                                    } else {
                                        false
                                    };
                                    mask |= (eligible as u64) << i;
                                    let area = face_eff_area[nfi];
                                    max_area = max_area.max(if eligible { area } else { 0.0 });
                                }
                                // The same mask selects the same areas and summands in
                                // the same order, even for different reference normals.
                                if mask != 0 && mask == last_mask {
                                    // SAFETY: `last_mask != 0` is only set after writing `flat_buf[last_corner]`.
                                    let prev_n = unsafe { flat_buf[last_corner].assume_init() };
                                    flat_buf[corner].write(prev_n);
                                    continue;
                                }
                                if mask != 0 && same_normal && is_cardinal_unit(fn0) {
                                    flat_buf[corner].write(fn0);
                                    last_mask = mask;
                                    last_corner = corner;
                                    continue;
                                }
                                let mut m = mask;
                                while m != 0 {
                                    let (nfi, c_idx) = inc[m.trailing_zeros() as usize];
                                    m &= m - 1;
                                    let nfi_u = nfi as usize;
                                    if face_eff_area[nfi_u] * 16.0 >= max_area {
                                        if !eager {
                                            ensure_face_weighted(nfi_u, &mut corner_weighted_n, &mut face_weighted_done);
                                        }
                                        // SAFETY: `corner_weighted_n[c_idx]` was initialized above or in `eager`.
                                        acc += unsafe { corner_weighted_n[c_idx as usize].assume_init() };
                                    }
                                }
                                // A cancelling sum falls back to the current face normal.
                                last_mask = if acc.len_sq() > 1e-18 { mask } else { 0 };
                                last_corner = corner;
                            } else if wt_here {
                                let (mut max_primary_area, mut max_any_area) = (0.0f64, 0.0f64);
                                masks.clear();
                                for chunk in inc.chunks(MASK_BITS) {
                                    let mut eligible = 0u64;
                                    let mut primary = 0u64;
                                    for (i, &(nfi, _)) in chunk.iter().enumerate() {
                                        let nfi = nfi as usize;
                                    if fi != nfi && (sharp[fi] || sharp[nfi]) { continue; }
                                        if fn_is_valid(nfi)
                                            && (!has_spans || face_span_id[nfi] == sid_here)
                                            && fn0.dot(face_eff_n[nfi]) >= thresh
                                        {
                                            let bit = 1u64 << i;
                                            eligible |= bit;
                                            let area = face_eff_area[nfi];
                                            max_any_area = max_any_area.max(area);
                                            if !is_bevel(nfi) {
                                                primary |= bit;
                                                max_primary_area = max_primary_area.max(area);
                                            }
                                        }
                                    }
                                    masks.push((eligible, primary));
                                }
                                // A primary CAD plane locks out bevels across the entire fan.
                                // Ignore faces smaller than 1/16 of the dominant area.
                                let use_primary = max_primary_area > 0.0;
                                let max_area = if use_primary {
                                    max_primary_area
                                } else {
                                    max_any_area
                                };
                                for (chunk, &(eligible, primary)) in inc.chunks(MASK_BITS).zip(&masks) {
                                    let mut m = if use_primary { primary } else { eligible };
                                    while m != 0 {
                                        let (nfi, c_idx) = chunk[m.trailing_zeros() as usize];
                                        m &= m - 1;
                                        let nfi_u = nfi as usize;
                                        if face_eff_area[nfi_u] * 16.0 >= max_area {
                                            if !eager {
                                                ensure_face_weighted(nfi_u, &mut corner_weighted_n, &mut face_weighted_done);
                                            }
                                            // SAFETY: `corner_weighted_n[c_idx]` was initialized above or in `eager`.
                                            acc += unsafe { corner_weighted_n[c_idx as usize].assume_init() };
                                        }
                                    }
                                }
                            } else {
                                let mut same_normal = true;
                                let mut any_hit = false;
                                for &(nfi, _) in inc {
                                    let nfi = nfi as usize;
                                    if fi != nfi && (sharp[fi] || sharp[nfi]) { continue; }
                                    if fn_is_valid(nfi)
                                        && (!has_spans || face_span_id[nfi] == sid_here)
                                    {
                                        let n_other = face_eff_n[nfi];
                                        if n_other == fn0 {
                                            any_hit = true;
                                        } else if fn0.dot(n_other) >= thresh {
                                            any_hit = true;
                                            same_normal = false;
                                            break;
                                        }
                                    }
                                }
                                if any_hit && same_normal && is_cardinal_unit(fn0) {
                                    acc = fn0;
                                } else if any_hit {
                                    for &(nfi, c_idx) in inc {
                                        let nfi = nfi as usize;
                                    if fi != nfi && (sharp[fi] || sharp[nfi]) { continue; }
                                        if fn_is_valid(nfi)
                                            && (!has_spans || face_span_id[nfi] == sid_here)
                                            && fn0.dot(face_eff_n[nfi]) >= thresh
                                        {
                                            if !eager {
                                                ensure_face_weighted(nfi, &mut corner_weighted_n, &mut face_weighted_done);
                                            }
                                            // SAFETY: `corner_weighted_n[c_idx]` was initialized above or in `eager`.
                                            acc += unsafe { corner_weighted_n[c_idx as usize].assume_init() };
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let n = match (acc.len_sq() > 1e-18, fn0_valid) {
                        (true, _) => acc.normalized(),
                        (false, true) => fn0,
                        (false, false) => borrowed_normal(fi, vi),
                    };
                    flat_buf[corner].write(n);
                }
            }
        }
        // SAFETY: Every corner in `0..total_corners` was bucketed into `v_inc[0..=nv]` and
        // written once along every control-flow path in the loop above.
        unsafe { flat.set_len(total_corners) };
        (flat, face_offsets)
    }

    /// Compute per-face-corner shading normals respecting `smooth_angle_deg` and `weighted_normals`.
    ///
    /// Every normal has unit length, including those of degenerate faces.
    pub fn compute_corner_normals(&self) -> Vec<Vec<Vec3>> {
        let (flat, offsets) = self.compute_corner_normals_flat();
        (0..self.faces.len())
            .map(|fi| flat[offsets[fi]..offsets[fi + 1]].to_vec())
            .collect()
    }

    /// Triangulate face `fi` returning local corner index triples `[ci0, ci1, ci2]` into `faces[fi].verts`
    /// with zero heap allocations for triangles and quads and zero HashMaps for n-gons.
    pub fn triangulate_face_corners(&self, fi: usize) -> SmallVec<[[usize; 3]; 2]> {
        let fv = &self.faces[fi].verts;
        let n = fv.len();
        let mut out = SmallVec::new();
        if n < 3 {
            return out;
        }
        if n == 3 {
            out.push([0, 1, 2]);
            return out;
        }
        if n == 4 {
            let v0 = self.verts[fv[0]];
            let v1 = self.verts[fv[1]];
            let v2 = self.verts[fv[2]];
            let v3 = self.verts[fv[3]];
            let e1 = v1 - v0;
            let e2 = v2 - v0;
            let e3 = v3 - v0;
            let c012 = e1.cross(e2);
            let c023 = e2.cross(e3);
            let n_approx = c012 + c023;
            let n_sq = n_approx.len_sq();
            let c130 = e1.cross(e3);
            let d0 = c012.dot(n_approx);
            let d1 = n_sq - d0;
            let d3 = c130.dot(n_approx);
            let d2 = n_sq - d3;
            let eps = 1e-12 * n_sq;
            let (split02_ok, split13_ok) = if n_sq > 1e-24
                && d0.abs() > eps
                && d1.abs() > eps
                && d2.abs() > eps
                && d3.abs() > eps
            {
                (d0 >= 0.0 && d1 >= 0.0, d2 >= 0.0 && d3 >= 0.0)
            } else {
                let normal = self.face_normal(fi);
                (
                    c012.dot(normal) >= 0.0 && c023.dot(normal) >= 0.0,
                    (v2 - v1).cross(v3 - v1).dot(normal) >= 0.0
                        && (v3 - v1).cross(v0 - v1).dot(normal) >= 0.0,
                )
            };
            let use_02 = match (split02_ok, split13_ok) {
                (true, false) => true,
                (false, true) => false,
                _ => (v0 - v2).len_sq() <= (v1 - v3).len_sq(),
            };
            if use_02 {
                out.push([0, 1, 2]);
                out.push([0, 2, 3]);
            } else {
                out.push([1, 2, 3]);
                out.push([1, 3, 0]);
            }
            return out;
        }
        let normal = self.face_normal(fi);
        if normal.len_sq() < 1e-18 {
            return out;
        }
        let u_axis = if normal.x.abs() < 0.9 {
            normal.cross(Vec3::X).normalized()
        } else {
            normal.cross(Vec3::Y).normalized()
        };
        let v_axis = normal.cross(u_axis).normalized();
        let origin = self.verts[fv[0]];
        let mut pts2d: SmallVec<[(f64, f64); 32]> = SmallVec::with_capacity(n);
        for &vi in fv {
            let d = self.verts[vi] - origin;
            pts2d.push((d.dot(u_axis), d.dot(v_axis)));
        }
        out.reserve_exact(n - 2);
        // O(n) fast path for strictly convex simple CCW caps (e.g., cylinder/cone/prism caps):
        // if every turn is strictly CCW with winding number 1 and every fan diagonal's endpoint
        // clearances strictly exceed 1e-9, unimodality of distance to chord `a -> c` along a
        // convex chain guarantees every interior vertex lies strictly outside the diagonal.
        let mut strictly_convex_simple = true;
        let mut wrap_count = 0u32;
        let mut prev_e = (
            pts2d[0].0 - pts2d[n - 1].0,
            pts2d[0].1 - pts2d[n - 1].1,
        );
        let mut prev_neg = prev_e.1 < 0.0 || (prev_e.1 == 0.0 && prev_e.0 < 0.0);
        for i in 0..n {
            let next_i = if i + 1 < n { i + 1 } else { 0 };
            let cur_e = (
                pts2d[next_i].0 - pts2d[i].0,
                pts2d[next_i].1 - pts2d[i].1,
            );
            let turn = prev_e.0 * cur_e.1 - prev_e.1 * cur_e.0;
            if turn <= 1e-12 {
                strictly_convex_simple = false;
                break;
            }
            let cur_neg = cur_e.1 < 0.0 || (cur_e.1 == 0.0 && cur_e.0 < 0.0);
            if prev_neg && !cur_neg {
                wrap_count += 1;
                if wrap_count > 1 {
                    strictly_convex_simple = false;
                    break;
                }
            }
            prev_e = cur_e;
            prev_neg = cur_neg;
        }
        let mut first = 0;
        if strictly_convex_simple && wrap_count == 1 {
            let a = pts2d[n - 1];
            let p_last = pts2d[n - 2];
            while first + 3 < n {
                let b = pts2d[first];
                let c = pts2d[first + 1];
                let cross = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
                if cross <= 1e-12 {
                    break;
                }
                let p_next = pts2d[first + 2];
                let acx = a.0 - c.0;
                let acy = a.1 - c.1;
                if acx * (p_next.1 - c.1) - acy * (p_next.0 - c.0) >= -1e-9
                    || acx * (p_last.1 - c.1) - acy * (p_last.0 - c.0) >= -1e-9
                {
                    break;
                }
                out.push([n - 1, first, first + 1]);
                first += 1;
            }
        } else {
            // On nearly-convex caps the first ear usually succeeds at every step. If all
            // remaining points are strictly outside its diagonal, the third side
            // test in point_in_tri_2d already rules them out. Keep the same ear
            // order and resume general clipping on the first ambiguous diagonal.
            while first + 3 < n {
                let a = pts2d[n - 1];
                let b = pts2d[first];
                let c = pts2d[first + 1];
                let cross = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
                if cross <= 1e-12
                    || pts2d[first + 2..n - 1]
                        .iter()
                        .any(|p| (a.0 - c.0) * (p.1 - c.1) - (a.1 - c.1) * (p.0 - c.0) >= -1e-12)
                {
                    break;
                }
                out.push([n - 1, first, first + 1]);
                first += 1;
            }
        }
        if first + 3 == n {
            out.push([first, first + 1, first + 2]);
            return out;
        }
        let mut poly: SmallVec<[usize; 32]> = (first..n).collect();
        let mut guard = n * n + 10;
        while poly.len() > 3 && guard > 0 {
            guard -= 1;
            let m = poly.len();
            let mut clipped = false;
            for i in 0..m {
                let prev = poly[(i + m - 1) % m];
                let curr = poly[i];
                let next = poly[(i + 1) % m];
                let a = pts2d[prev];
                let b = pts2d[curr];
                let c = pts2d[next];
                let cross = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
                if cross <= 1e-12 {
                    continue;
                }
                let (v_prev, v_curr, v_next) = (fv[prev], fv[curr], fv[next]);
                let min_x = a.0.min(b.0).min(c.0);
                let max_x = a.0.max(b.0).max(c.0);
                let min_y = a.1.min(b.1).min(c.1);
                let max_y = a.1.max(b.1).max(c.1);
                // Any point with all 3 edge signed areas >= -1e-12 satisfies barycentric
                // `w_k >= -1e-12 / cross`, so its coords lie within `2e-12 / cross * span` of AABB.
                let eps_w = 2.0e-12 / cross + 1e-12;
                let lo_x = min_x - eps_w * (max_x - min_x) - 1e-12;
                let hi_x = max_x + eps_w * (max_x - min_x) + 1e-12;
                let lo_y = min_y - eps_w * (max_y - min_y) - 1e-12;
                let hi_y = max_y + eps_w * (max_y - min_y) + 1e-12;
                let mut any_inside = false;
                for &cj in &poly[..m] {
                    let p = pts2d[cj];
                    if p.0 < lo_x || p.0 > hi_x || p.1 < lo_y || p.1 > hi_y {
                        continue;
                    }
                    let vj = fv[cj];
                    if vj == v_prev || vj == v_curr || vj == v_next {
                        continue;
                    }
                    if point_in_tri_2d(p, a, b, c) {
                        any_inside = true;
                        break;
                    }
                }
                if !any_inside {
                    out.push([prev, curr, next]);
                    poly.remove(i);
                    clipped = true;
                    break;
                }
            }
            if !clipped {
                for i in 1..(poly.len() - 1) {
                    out.push([poly[0], poly[i], poly[i + 1]]);
                }
                poly.clear();
                break;
            }
        }
        if poly.len() == 3 {
            out.push([poly[0], poly[1], poly[2]]);
        }
        out
    }

    /// Register a PBR material on this mesh (deduplicating by name/params) and return its material slot index.
    pub fn add_material(&mut self, mat: Material) -> u16 {
        if let Some(pos) = self.materials.iter().position(|m| m == &mat) {
            return pos as u16;
        }
        let idx = self.materials.len() as u16;
        self.materials.push(mat);
        idx
    }

    /// Assign a PBR material to faces matching `selector`.
    pub fn assign_material_selector(
        &mut self,
        mat: Material,
        selector: &crate::selector::FaceSelector,
    ) {
        let is_all = matches!(selector, crate::selector::FaceSelector::All);
        if !is_all && self.materials.is_empty() {
            self.materials.push(Material::default());
        }
        let selected = selector.select(self);
        let id = self.add_material(mat);
        for fi in selected {
            self.faces[fi].mat_id = id;
        }
    }

    /// Assign a PBR material to all faces, or only faces matching `tag_filter`
    /// (parsed as a [`crate::selector::FaceSelector`] so semantic selectors like `"sides"`,
    /// `"all"`, `"top"`, `"z>0"`, as well as arbitrary face tags, all work uniformly).
    pub fn assign_material(&mut self, mat: Material, tag_filter: Option<&str>) {
        if let Some(filter) = tag_filter {
            if let Ok(sel) = crate::selector::FaceSelector::parse_simple(filter) {
                self.assign_material_selector(mat, &sel);
                return;
            }
        }
        // Ensure slot 0 exists if we're assigning a subset of faces so untagged faces keep default
        if tag_filter.is_some() && self.materials.is_empty() {
            self.materials.push(Material::default());
        }
        let id = self.add_material(mat);
        for f in &mut self.faces {
            if tag_filter.is_none_or(|t| f.has_tag(t)) {
                f.mat_id = id;
            }
        }
    }

    pub fn alloc_lineage(&mut self) -> LineageId {
        let id = self.next_lineage;
        self.next_lineage += 1;
        id
    }

    pub fn add_vert(&mut self, p: Vec3) -> usize {
        let idx = self.verts.len();
        self.verts.push(p);
        idx
    }

    pub fn add_face(
        &mut self,
        verts: impl Into<SmallVec<[usize; 4]>>,
        op_id: u32,
        tag: Option<&str>,
    ) -> usize {
        let lid = self.alloc_lineage();
        let mut f = Face::new(verts, lid, op_id);
        if let Some(t) = tag {
            f.add_tag(t);
        }
        let idx = self.faces.len();
        self.faces.push(f);
        idx
    }

    /// Fast single-shot face insertion for primitive builders with a known static [`Tag`] and
    /// optional [`SurfaceRef`], avoiding `Option<&Tag>` branching and a second indexed write.
    #[inline(always)]
    pub(crate) fn push_face_fast(
        &mut self,
        verts: SmallVec<[usize; 4]>,
        op_id: u32,
        tag: Tag,
        surface: Option<SurfaceRef>,
    ) -> usize {
        let lid = self.next_lineage;
        self.next_lineage += 1;
        let idx = self.faces.len();
        self.faces.push(Face {
            verts,
            lineage: lid,
            tags: smallvec::smallvec![tag],
            op_id,
            mat_id: 0,
            uvs: Vec::new(),
            colors: Vec::new(),
            surface,
        });
        idx
    }

    /// Like [`Self::add_face`], reusing a pre-built [`Tag`] (`Arc::clone` instead of allocating).
    #[inline]
    pub fn add_face_with_tag(
        &mut self,
        verts: impl Into<SmallVec<[usize; 4]>>,
        op_id: u32,
        tag: Option<&Tag>,
    ) -> usize {
        let lid = self.alloc_lineage();
        let mut f = Face::new(verts, lid, op_id);
        if let Some(t) = tag {
            f.tags.push(t.clone());
        }
        let idx = self.faces.len();
        self.faces.push(f);
        idx
    }

    pub fn add_face_with_tags(
        &mut self,
        verts: impl Into<SmallVec<[usize; 4]>>,
        op_id: u32,
        lineage: Option<LineageId>,
        tags: &[Tag],
    ) -> usize {
        let lid = lineage.unwrap_or_else(|| self.alloc_lineage());
        let mut f = Face::new(verts, lid, op_id);
        for t in tags {
            f.add_tag(t.clone());
        }
        let idx = self.faces.len();
        self.faces.push(f);
        idx
    }

    pub fn tag_all_faces(&mut self, tag: &str) {
        let tag = Tag::from(tag);
        for f in &mut self.faces {
            f.add_tag(&tag);
        }
    }

    pub fn aabb(&self) -> Aabb {
        let mut bb = Aabb::empty();
        for &v in &self.verts {
            bb.include(v);
        }
        bb
    }

    #[inline]
    fn triangle_cross(&self, a: usize, b: usize, c: usize) -> Vec3 {
        let origin = self.verts[a];
        (self.verts[b] - origin).cross(self.verts[c] - origin)
    }

    /// Unit normal of face `fi`, or zero for fewer than 3 vertices and for a face without area.
    pub fn face_normal(&self, fi: usize) -> Vec3 {
        let fv = &self.faces[fi].verts;
        let n = fv.len();
        if n < 3 {
            return Vec3::ZERO;
        }
        if n == 3 {
            return self.triangle_cross(fv[0], fv[1], fv[2]).normalized();
        }
        let origin = self.verts[fv[0]];
        Vec3::from_array(crate::boundary::newell_vector(
            fv.iter().map(|&v| (self.verts[v] - origin).to_array()),
        )).normalized()
    }

    pub fn face_area(&self, fi: usize) -> f64 {
        let fv = &self.faces[fi].verts;
        if fv.len() < 3 {
            return 0.0;
        }
        let area_vec = Vec3::from_array(crate::boundary::polygon_vector(
            fv.iter().map(|&id| self.verts[id].to_array()), true,
        ));
        0.5 * area_vec.len()
    }

    pub fn face_centroid(&self, fi: usize) -> Vec3 {
        let fv = &self.faces[fi].verts;
        if fv.is_empty() {
            return Vec3::ZERO;
        }
        let mut sum = Vec3::ZERO;
        for &vi in fv {
            sum += self.verts[vi];
        }
        sum / (fv.len() as f64)
    }

    pub fn build_adjacency(&self) -> EdgeAdjacency {
        EdgeAdjacency::from_loops(self.faces.iter().map(|f| f.verts.as_slice()))
    }

    /// Dihedral angle (in radians, 0 = coplanar, pi/2 = 90deg corner) between two incident faces.
    pub fn dihedral_angle(&self, f0: usize, f1: usize) -> f64 {
        let n0 = self.face_normal(f0);
        let n1 = self.face_normal(f1);
        let d = n0.dot(n1).clamp(-1.0, 1.0);
        d.acos()
    }

    /// Unfold one outward extrusion wall across the attached cap edge.
    ///
    /// Supply cap UVs in loop order. The wall must be a quad ordered as in
    /// ops::extrude_faces (base edge, then reversed cap edge). Each wall uses
    /// its own seam and extrapolates the chart from the widest support triangle
    /// on the planar convex cap. UVs may extend outside the unit square.
    /// No mesh data is modified. A constant chart stays constant.
    pub fn extrusion_wall_uvs(
        &self,
        cap: usize,
        wall: usize,
        chart: &[[f32; 2]],
    ) -> Result<[[f32; 2]; 4], String> {
        let ring = &self.faces.get(cap).ok_or("missing cap")?.verts;
        let side = &self.faces.get(wall).ok_or("missing wall")?.verts;
        let &[a, b, d, c] = side.as_slice() else {
            return Err("expected a quad wall".into());
        };
        if cap == wall
            || ring.len() < 3
            || chart.len() != ring.len()
            || chart.iter().flatten().any(|x| !x.is_finite())
            || ring
                .iter()
                .chain(side.iter())
                .any(|&v| v >= self.verts.len() || !self.verts[v].is_finite())
            || a == b
            || ring.contains(&a)
            || ring.contains(&b)
            || ring
                .iter()
                .copied()
                .collect::<std::collections::HashSet<_>>()
                .len()
                != ring.len()
        {
            return Err("invalid cap, wall or UV corners".into());
        }
        let i = ring.iter().position(|&v| v == c).ok_or("no cap edge")?;
        let j = (i + 1) % ring.len();
        if ring[j] != d {
            return Err("wall must reverse the shared edge".into());
        }
        let donor: Vec<_> = ring.iter().map(|&v| self.verts[v]).collect();
        crate::boundary::wall_chart(&donor, chart, i, [self.verts[a], self.verts[b]])
    }

    /// Project one polygon toward its original plane, returning points in corner order.
    /// The caller validates the affected surface before applying the result.
    /// Factor is in [0, 1]. Distances up to 1e-5 mesh units are left unchanged.
    ///
    /// Single-face semantics from Blender Authors, GPL-2.0-or-later (fbe6228777e7),
    /// bmo_planar_faces_exec and BM_face_calc_center_median_weighted.
    pub fn planar_face_positions(&self, face: usize, factor: f64) -> Result<Vec<Vec3>, String> {
        let ids = &self.faces.get(face).ok_or("missing face")?.verts;
        let mut seen = std::collections::HashSet::new();
        if ids.len() < 4
            || !(0.0..=1.0).contains(&factor)
            || ids
                .iter()
                .any(|&i| !seen.insert(i) || i >= self.verts.len() || !self.verts[i].is_finite())
        {
            return Err(
                "expected a polygon with distinct valid vertices and factor in [0, 1]".into(),
            );
        }
        let normal = self.face_normal(face);
        if !normal.is_finite() || normal.len_sq() == 0.0 {
            return Err("undefined face normal".into());
        }
        // Weight both endpoints of each edge by its length relative to the first point.
        let origin = self.verts[ids[0]];
        let mut sum = Vec3::ZERO;
        let mut perimeter = 0.0;
        for (i, &id) in ids.iter().enumerate() {
            let a = self.verts[id];
            let b = self.verts[ids[(i + 1) % ids.len()]];
            let length = (b - a).len();
            if length == 0.0 {
                return Err("collapsed polygon edge".into());
            }
            sum += ((a - origin) + (b - origin)) * length;
            perimeter += length;
        }
        let center = origin + sum / (2.0 * perimeter);
        ids.iter()
            .map(|&id| {
                let p = self.verts[id];
                let distance = (p - center).dot(normal);
                let result = if distance.abs() <= 1e-5 {
                    p
                } else {
                    p - normal * (distance * factor)
                };
                if !result.is_finite() || !distance.is_finite() {
                    return Err("non-finite face projection".into());
                }
                Ok(result)
            })
            .collect()
    }

    /// Snap selected opposite vertex pairs across a coordinate plane through the origin.
    ///
    /// Returns positions in selection order without editing the mesh. The threshold is
    /// absolute. Both ends must be selected and each reflected position must have one
    /// unique match in the entire mesh. Center vertices are unsupported. Factor 0
    /// preserves the negative side, 1 preserves the positive side and 0.5 averages.
    /// The caller must validate the resulting surface.
    ///
    /// Pair interpolation follows Blender Authors, GPL-2.0-or-later,
    /// editmesh_tools.cc::mesh_symmetry_snap_exec (fbe6228777e7).
    pub fn symmetric_positions(
        &self,
        selection: &[usize],
        axis: char,
        threshold: f64,
        factor: f64,
    ) -> Result<Vec<Vec3>, String> {
        let dim = match axis.to_ascii_lowercase() {
            'x' => 0,
            'y' => 1,
            'z' => 2,
            _ => return Err("expected symmetry axis x, y or z".into()),
        };
        if selection.is_empty()
            || selection.len() % 2 != 0
            || selection.len() > self.verts.len()
            || !threshold.is_finite()
            || threshold < 0.0
            || !(0.0..=1.0).contains(&factor)
            || self.verts.iter().any(|v| !v.is_finite())
        {
            return Err("invalid symmetry selection, coordinates or controls".into());
        }
        let mut slots = HashMap::new();
        for (i, &v) in selection.iter().enumerate() {
            if v >= self.verts.len() || slots.insert(v, i).is_some() {
                return Err("expected distinct vertex indices in range".into());
            }
        }
        let reflect = |p: Vec3| {
            let mut xyz = p.to_array();
            xyz[dim] = -xyz[dim];
            Vec3::from_array(xyz)
        };
        let mut order: Vec<_> = (0..self.verts.len()).collect();
        let coord = |i: usize| self.verts[i].to_array()[dim];
        order.sort_unstable_by(|&a, &b| coord(a).total_cmp(&coord(b)));
        let mut out = vec![Vec3::ZERO; selection.len()];
        for &i in selection {
            let target = reflect(self.verts[i]);
            let lower = order.partition_point(|&j| coord(j) + coord(i) < -threshold);
            let mut matches = order[lower..]
                .iter()
                .copied()
                .take_while(|&j| coord(j) + coord(i) <= threshold)
                .filter(|&j| {
                    let d = self.verts[j] - target;
                    d.x.hypot(d.y).hypot(d.z) <= threshold
                });
            let j = matches.next().ok_or("missing symmetry partner")?;
            if matches.next().is_some()
                || !slots.contains_key(&j)
                || coord(i) == 0.0
                || coord(j) == 0.0
                || coord(i).signum() == coord(j).signum()
            {
                return Err("expected one unique selected opposite partner".into());
            }
            // Check both search directions, but interpolate the pair only once.
            if coord(i) < 0.0 {
                let a = self.verts[i];
                let b = reflect(self.verts[j]);
                let p = if factor == 1.0 {
                    b
                } else if factor == 0.0 {
                    a
                } else {
                    a.lerp(b, factor)
                };
                if !p.is_finite() {
                    return Err("non-finite symmetry interpolation".into());
                }
                out[slots[&i]] = p;
                out[slots[&j]] = reflect(p);
            }
        }
        Ok(out)
    }

    /// Return simultaneous uniform Laplacian updates in selection order.
    /// A factor of 1 moves to the mean of distinct edge neighbors, 0.5 to
    /// the mean of incident edge midpoints. Negative factors extrapolate.
    /// Unselected neighbors contribute at their original positions. Isolated
    /// vertices stay fixed. The caller must validate the deformed surface.
    pub fn smoothed_positions(
        &self,
        selection: &[usize],
        factor: f64,
    ) -> Result<Vec<Vec3>, String> {
        if !factor.is_finite() {
            return Err("expected a finite smoothing factor".into());
        }
        let mut slots = HashMap::new();
        for (i, &v) in selection.iter().enumerate() {
            if v >= self.verts.len() || slots.insert(v, i).is_some() {
                return Err("expected distinct vertex indices in range".into());
            }
        }
        let mut neighbors = vec![Vec::new(); selection.len()];
        for (u, v) in self.build_adjacency().edge_faces.into_keys() {
            for (p, q) in [(u, v), (v, u)] {
                if let Some(&slot) = slots.get(&p) {
                    neighbors[slot].push(q);
                }
            }
        }
        selection
            .iter()
            .zip(neighbors)
            .map(|(&v, mut ring)| {
                let p = self.verts[v];
                if !p.is_finite() {
                    return Err("invalid selected vertex".into());
                }
                if ring.is_empty() {
                    return Ok(p);
                }
                // The adjacency map is unordered. Sum in vertex order for replay.
                ring.sort_unstable();
                let mut sum = Vec3::ZERO;
                for &q in &ring {
                    sum = sum + *self.verts.get(q).ok_or("invalid edge endpoint")?;
                }
                let point = p + (sum / ring.len() as f64 - p) * factor;
                if !point.is_finite() {
                    return Err("non-finite smoothed position".into());
                }
                Ok(point)
            })
            .collect()
    }

    /// Fit the mesh's X interval to a horizontal segment without subdivision.
    ///
    /// Returns (X scale, Z rotation in degrees, translation), in application
    /// order. Points on the X axis at the mesh bounds map to start and end.
    /// Y offsets rotate with the segment and Z offsets stay upright. The
    /// cross section is measured from the axis, not the bounding-box center.
    /// This computes a transform only. It leaves the mesh and its layers intact.
    ///
    /// Reference: Blender Authors, GPL-2.0-or-later, Blender fbe6228777e7,
    /// curve_deform.cc, positive X with bounds stretch and a straight path.
    pub fn x_segment_transform(&self, start: Vec3, end: Vec3) -> Result<(f64, f64, Vec3), String> {
        if !start.is_finite() || !end.is_finite() || start.z != end.z {
            return Err("expected a finite horizontal segment".into());
        }
        if self.verts.is_empty() || self.verts.iter().any(|v| !v.is_finite()) {
            return Err("expected finite mesh vertices".into());
        }
        let bounds = self.aabb();
        let delta = end - start;
        let span = bounds.size().x;
        let length = delta.x.hypot(delta.y);
        if !(span > 0.0 && span.is_finite() && length > 0.0 && length.is_finite()) {
            return Err("expected a positive X span and segment length".into());
        }
        let scale = length / span;
        let angle = delta.y.atan2(delta.x);
        let shift = start - Vec3::new(bounds.min.x * scale, 0.0, 0.0).rotate_z(angle);
        if scale <= 0.0 || !scale.is_finite() || !shift.is_finite() {
            return Err("segment transform out of range".into());
        }
        Ok((scale, angle.to_degrees(), shift))
    }

    /// Sample a directed mesh edge for a constant-radius skin or sweep.
    ///
    /// Both endpoints are included. Each complete diameter adds one interior
    /// station, up to 128. Positions are interpolated in mesh precision.
    /// The count uses single-precision coordinates and radii to match the
    /// unbranched case in Blender's MOD_skin.cc, calc_edge_subdivisions
    /// (Blender Authors, GPL-2.0-or-later, fbe6228777e7).
    /// The caller chooses the section and joins via the sweep API.
    pub fn skin_link_path(&self, edge: [usize; 2], radius: f64) -> Result<Vec<Vec3>, String> {
        let [a, b] = edge;
        let r = radius as f32;
        if !(r > 0.0 && (r + r).is_finite()) {
            return Err("expected a positive finite skin radius in single precision".into());
        }
        if a == b || a >= self.verts.len() || b >= self.verts.len() {
            return Err("expected two distinct vertex indices in range".into());
        }
        if !self
            .build_adjacency()
            .edge_faces
            .contains_key(&edge_key(a, b))
        {
            return Err("skin endpoints must share an edge".into());
        }
        let (start, end) = (self.verts[a], self.verts[b]);
        let [x, y, z] =
            std::array::from_fn(|i| end.to_array()[i] as f32 - start.to_array()[i] as f32);
        let length = (x * x + y * y + z * z).sqrt();
        if !(length > 0.0 && length.is_finite()) {
            return Err("expected a positive finite edge length in single precision".into());
        }
        let intervals = 1 + (length / (r + r)).min(128.0) as usize;
        let mut path = Vec::with_capacity(intervals + 1);
        path.push(start);
        for i in 1..intervals {
            path.push(start.lerp(end, i as f64 / intervals as f64));
        }
        path.push(end);
        Ok(path)
    }

    /// One unit normal per vertex, with each incident polygon contributing
    /// its full area once. No patch grouping, angle cutoffs or shading splits.
    /// This is the neutral face-area case of Blender's MOD_weighted_normal.cc
    /// (wn_face_area, Blender Authors, GPL-2.0-or-later, fbe6228777e7).
    /// Reject isolated vertices and resultant areas at or below 1e-6.
    pub fn area_weighted_vertex_normals(&self) -> Result<Vec<Vec3>, String> {
        let mut field = vec![Vec3::ZERO; self.verts.len()];
        for (index, polygon) in self.faces.iter().enumerate() {
            if polygon.verts.len() < 3 || polygon.verts.iter().any(|&v| v >= field.len()) {
                return Err(format!("invalid polygon {index} in normal field"));
            }
            let vector = self.face_normal(index) * self.face_area(index);
            if !vector.is_finite() || vector.len_sq() == 0.0 {
                return Err(format!("undefined normal on polygon {index}"));
            }
            for &vertex in &polygon.verts {
                field[vertex] += vector;
            }
        }
        for (index, vector) in field.iter_mut().enumerate() {
            let square = vector.len_sq();
            if !square.is_finite() || square <= 1e-12 {
                return Err(format!("undefined area normal at vertex {index}"));
            }
            *vector = vector.normalized();
        }
        Ok(field)
    }

    /// Unit normals to concentric ellipsoids with the mesh bounds' aspect ratio.
    /// Uses the radial construction in Blender's MOD_normal_edit.cc
    /// (normalEditModifier_do_radial, Blender Authors, GPL-2.0-or-later, fbe6228777e7).
    /// The shortest extent must be at least 1e-6. A point at the center
    /// has no direction and fails the whole operation.
    pub fn radial_vertex_normals(&self, center: Vec3) -> Result<Vec<Vec3>, String> {
        let span = self.aabb().size();
        if !center.is_finite() || !span.is_finite() || span.x.min(span.y).min(span.z) < 1e-6 {
            return Err("expected a finite center and three positive extents".into());
        }
        let [xx, yy, zz] = span.to_array().map(|s| s * s);
        self.verts
            .iter()
            .enumerate()
            .map(|(index, &position)| {
                let offset = position - center;
                let gradient = Vec3::new(offset.x / xx, offset.y / yy, offset.z / zz);
                let square = gradient.len_sq();
                if !square.is_finite() || square < 1e-18 {
                    return Err(format!("undefined radial normal at vertex {index}"));
                }
                Ok(gradient.normalized())
            })
            .collect()
    }

    /// Scale about a bounds-relative anchor, then shift by a fraction of
    /// the original extents. Returns positions in input order without
    /// modifying the source mesh. All scales must be positive.
    ///
    /// An anchor of zero selects the bounds center. Use -0.5 or 0.5 on
    /// an axis to keep the corresponding low or high end fixed before
    /// translation. Flat inputs are allowed and have no shift on a flat axis.
    pub fn bounds_positions(
        &self,
        anchor: Vec3,
        scale: Vec3,
        offset: Vec3,
    ) -> Result<Vec<Vec3>, String> {
        if !anchor.is_finite()
            || !offset.is_finite()
            || !scale.is_finite()
            || scale.x.min(scale.y).min(scale.z) <= 0.0
        {
            return Err("expected finite bounds controls and positive scales".into());
        }
        let bounds = self.aabb();
        if !bounds.is_valid() {
            return Err("expected nonempty bounds".into());
        }
        let size = bounds.size();
        let relative = |v: Vec3| Vec3::new(size.x * v.x, size.y * v.y, size.z * v.z);
        let pivot = bounds.center() + relative(anchor);
        let mut points = Self::new();
        points.verts.clone_from(&self.verts);
        points.translate(-pivot);
        points.scale(scale);
        points.translate(pivot);
        points.translate(relative(offset));
        if points.verts.iter().any(|v| !v.is_finite()) {
            return Err("invalid transformed position".into());
        }
        Ok(points.verts)
    }

    /// Replace the shared edge of two compatible triangles by the opposite
    /// diagonal. Uses the same exclusive dihedral limit (radians) and seam
    /// rules as [Self::planar_triangle_joins]. The input stays unchanged.
    ///
    /// The returned rim gives the original corner addresses. The two face
    /// slots retain their lineage and take rim corners [0,1,3] and [1,2,3].
    /// Both UV triangles must keep their orientation. This local operation
    /// does not test intersections with distant geometry.
    ///
    /// Edge selection and existing-diagonal rejection reference Blender
    /// Authors, bmo_rotate_edges.cc (fbe6228777e7, GPL-2.0-or-later).
    pub fn rotate_triangle_edge(
        &self,
        edge: [usize; 2],
        angle_limit: f64,
    ) -> Result<(Self, TriangleJoin), String> {
        let adjacency = self.build_adjacency();
        let key = edge_key(edge[0], edge[1]);
        let incident = adjacency
            .edge_faces
            .get(&key)
            .ok_or("rotation: unknown edge")?;
        if incident.len() != 2 || incident[0] == incident[1] {
            return Err("rotation: expected two incident triangles".into());
        }
        let plan = self
            .triangle_joins_with_adjacency(incident, angle_limit, &adjacency)?
            .pop()
            .ok_or("rotation: incompatible triangles or corner seam")?;
        let [a, d, b, c] = plan.verts;
        if edge_key(a, b) != key || adjacency.edge_faces.contains_key(&edge_key(c, d)) {
            return Err("rotation: invalid or existing opposite diagonal".into());
        }
        if !self.faces[plan.faces[0]].uvs.is_empty() {
            let uv = plan
                .corners
                .map(|(i, k)| self.faces[i].uvs[k].map(f64::from));
            let mut sign = 0.0;
            for i in 0..4 {
                let [x, y] = uv[i];
                let [u, v] = uv[(i + 1) % 4];
                let [s, t] = uv[(i + 2) % 4];
                let cross = (u - x) * (t - y) - (v - y) * (s - x);
                if cross == 0.0 || sign * cross < 0.0 {
                    return Err("rotation: folded or degenerate UV chart".into());
                }
                sign = cross;
            }
        }
        let mut out = self.clone();
        for (face, indices) in plan.faces.into_iter().zip([[0, 1, 3], [1, 2, 3]]) {
            let row = &mut out.faces[face];
            for (k, r) in indices.into_iter().enumerate() {
                let (i, j) = plan.corners[r];
                row.verts[k] = plan.verts[r];
                if !row.uvs.is_empty() {
                    row.uvs[k] = self.faces[i].uvs[j];
                }
                if !row.colors.is_empty() {
                    row.colors[k] = self.faces[i].colors[j];
                }
            }
        }
        Ok((out, plan))
    }

    /// Plan disjoint triangle joins within a face selection. The threshold is
    /// exclusive, in radians. A smaller dihedral wins, then a longer diagonal,
    /// then the ordered vertex pair. No mesh or lineage is modified.
    ///
    /// Only manifold edges with opposite winding and compatible face data
    /// qualify. A seam in either corner channel prevents the join. Consumers
    /// with additional per-corner data can filter the returned plans.
    /// This is a pairwise operation, not a general polygon simplifier.
    pub fn planar_triangle_joins(
        &self,
        faces: &[usize],
        angle_limit: f64,
    ) -> Result<Vec<TriangleJoin>, String> {
        self.triangle_joins_with_adjacency(faces, angle_limit, &self.build_adjacency())
    }

    fn triangle_joins_with_adjacency(
        &self,
        faces: &[usize],
        angle_limit: f64,
        adjacency: &EdgeAdjacency,
    ) -> Result<Vec<TriangleJoin>, String> {
        if !(0.0..=std::f64::consts::PI).contains(&angle_limit) {
            return Err("expected an angle in [0, pi] radians".into());
        }
        let mut selected = vec![false; self.faces.len()];
        for &i in faces {
            let f = self.faces.get(i).ok_or("unknown face index")?;
            if selected[i] {
                return Err("duplicate face index".into());
            }
            selected[i] = true;
            if f.verts.len() != 3 {
                continue;
            }
            if f.verts
                .iter()
                .any(|&v| !self.verts.get(v).is_some_and(|p| p.is_finite()))
                || !matches!(f.uvs.len(), 0 | 3)
                || !matches!(f.colors.len(), 0 | 3)
                || !f.uvs.iter().flatten().all(|v| v.is_finite())
                || !f.colors.iter().flatten().all(|v| v.is_finite())
            {
                return Err("invalid triangle positions or corner data".into());
            }
        }
        let mut candidates = Vec::new();
        for (&edge, incident) in &adjacency.edge_faces {
            let &[i, j] = incident.as_slice() else {
                continue;
            };
            if !selected[i] || !selected[j] || i == j {
                continue;
            }
            let (a, b) = (&self.faces[i], &self.faces[j]);
            if a.verts.len() != 3
                || b.verts.len() != 3
                || a.mat_id != b.mat_id
                || a.tags != b.tags
                || a.surface != b.surface
                || a.uvs.len() != b.uvs.len()
                || a.colors.len() != b.colors.len()
            {
                continue;
            }
            let Some((verts, indices)) = crate::import::merge_glb_quad_tris(
                &self.verts,
                None,
                [a.verts[0], a.verts[1], a.verts[2]],
                [0, 1, 2],
                [b.verts[0], b.verts[1], b.verts[2]],
                [3, 4, 5],
            ) else {
                continue;
            };
            let seam = a.verts.iter().enumerate().any(|(s, v)| {
                b.verts.iter().position(|w| w == v).is_some_and(|t| {
                    a.uvs.get(s) != b.uvs.get(t) || a.colors.get(s) != b.colors.get(t)
                })
            });
            let angle = self.dihedral_angle(i, j);
            let length = (self.verts[edge.0] - self.verts[edge.1]).len_sq();
            if seam || !angle.is_finite() || angle >= angle_limit || !length.is_finite() {
                continue;
            }
            let corners = indices.map(|k| if k < 3 { (i, k) } else { (j, k - 3) });
            candidates.push((
                angle,
                length,
                edge,
                TriangleJoin {
                    faces: [i, j],
                    verts,
                    corners,
                },
            ));
        }
        candidates.sort_unstable_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        let mut joins = Vec::new();
        for (_, _, _, join) in candidates {
            let [i, j] = join.faces;
            if selected[i] && selected[j] {
                selected[i] = false;
                selected[j] = false;
                joins.push(join);
            }
        }
        Ok(joins)
    }

    /// Triangulate a single face using fan (for convex) or ear-clipping (for concave n-gons).
    pub fn triangulate_face(&self, fi: usize) -> SmallVec<[[usize; 3]; 2]> {
        let fv = &self.faces[fi].verts;
        let n = fv.len();
        let mut out = SmallVec::new();
        if n < 3 {
            return out;
        }
        if n == 3 {
            out.push([fv[0], fv[1], fv[2]]);
            return out;
        }
        if n == 4 {
            // For concave quads, only one diagonal stays inside the face; check signed triangle
            // orientations against the Newell face normal before choosing the shorter diagonal.
            let v0 = self.verts[fv[0]];
            let v1 = self.verts[fv[1]];
            let v2 = self.verts[fv[2]];
            let v3 = self.verts[fv[3]];
            let e1 = v1 - v0;
            let e2 = v2 - v0;
            let e3 = v3 - v0;
            // Only the sign of `dot(normal) >= 0.0` matters, so omit `face_normal`'s `sqrt` and
            // three divisions while preserving its `len <= 1e-15 -> Vec3::ZERO` guard.
            let norm = newell_edge(Vec3::ZERO, e1)
                + newell_edge(e1, e2)
                + newell_edge(e2, e3)
                + newell_edge(e3, Vec3::ZERO);
            let normal = if norm.len_sq() > 1e-30 { norm } else { Vec3::ZERO };
            let split02_ok = e1.cross(e2).dot(normal) >= 0.0
                && e2.cross(e3).dot(normal) >= 0.0;
            let split13_ok = (v2 - v1).cross(v3 - v1).dot(normal) >= 0.0
                && (v3 - v1).cross(v0 - v1).dot(normal) >= 0.0;
            let use_02 = match (split02_ok, split13_ok) {
                (true, false) => true,
                (false, true) => false,
                _ => e2.len_sq() <= (v1 - v3).len_sq(),
            };
            if use_02 {
                out.push([fv[0], fv[1], fv[2]]);
                out.push([fv[0], fv[2], fv[3]]);
            } else {
                out.push([fv[1], fv[2], fv[3]]);
                out.push([fv[1], fv[3], fv[0]]);
            }
            return out;
        }

        // Share the projected polygon and ear order with the UV/color path.
        // Reuse its output storage when converting corners to vertex indices.
        let mut triangles = self.triangulate_face_corners(fi);
        for tri in &mut triangles {
            *tri = tri.map(|corner| fv[corner]);
        }
        triangles
    }

    pub fn triangulated(&self) -> PolyMesh {
        let mut out = PolyMesh::new();
        out.verts = self.verts.clone();
        out.materials = self.materials.clone();
        out.smooth_angle_deg = self.smooth_angle_deg;
        out.weighted_normals = self.weighted_normals;
        out.pivot = self.pivot;
        out.render_meta = self.render_meta.clone();
        out.surfaces = self.surfaces.clone();
        out.next_lineage = self.next_lineage;
        let has_spans = !self.smooth_spans().is_empty();
        let mut new_spans: Vec<SmoothSpan> = Vec::new();
        for (fi, f) in self.faces.iter().enumerate() {
            let has_uvs = f.uvs.len() == f.verts.len();
            let has_colors = f.colors.len() == f.verts.len();
            if has_uvs || has_colors {
                for [ca, cb, cc] in self.triangulate_face_corners(fi) {
                    let tri = [f.verts[ca], f.verts[cb], f.verts[cc]];
                    let mut nf = Face::new(SmallVec::from_slice(&tri), f.lineage, f.op_id);
                    nf.tags = f.tags.clone();
                    nf.mat_id = f.mat_id;
                    if has_uvs {
                        nf.uvs = vec![f.uvs[ca], f.uvs[cb], f.uvs[cc]];
                    }
                    if has_colors {
                        nf.colors = vec![f.colors[ca], f.colors[cb], f.colors[cc]];
                    }
                    nf.surface = f.surface;
                    out.faces.push(nf);
                }
            } else {
                for tri in self.triangulate_face(fi) {
                    let mut nf = Face::new(SmallVec::from_slice(&tri), f.lineage, f.op_id);
                    nf.tags = f.tags.clone();
                    nf.mat_id = f.mat_id;
                    nf.surface = f.surface;
                    out.faces.push(nf);
                }
            }
            if has_spans && !out.faces.is_empty() {
                let (ang, wt) = self.face_smooth_policy(fi);
                let end = out.faces.len();
                if let Some(last) = new_spans.last_mut() {
                    if SmoothSpan::same_policy((last.smooth_angle_deg, last.weighted_normals), (ang, wt)) {
                        last.face_end = end;
                    } else {
                        new_spans.push(SmoothSpan {
                            face_end: end,
                            smooth_angle_deg: ang,
                            weighted_normals: wt,
                        });
                    }
                } else {
                    new_spans.push(SmoothSpan {
                        face_end: end,
                        smooth_angle_deg: ang,
                        weighted_normals: wt,
                    });
                }
            }
        }
        if has_spans {
            out.set_smooth_spans(new_spans);
        }
        out
    }

    pub fn translate(&mut self, delta: Vec3) {
        if delta == Vec3::ZERO {
            return;
        }
        let (keep_si, had_mf) = self.translate_certified(delta, None);
        if keep_si || had_mf {
            self.add_certificates(keep_si, had_mf);
        }
    }

    /// Translate in place when the caller tracks `(si_certified, manifold_certified)` across a
    /// pipeline and defers final certificate stamping (e.g. `Scene::set_part_certified`).
    #[doc(hidden)]
    pub fn translate_certified(
        &mut self,
        delta: Vec3,
        known_certs: Option<(bool, bool)>,
    ) -> (bool, bool) {
        if delta == Vec3::ZERO {
            return known_certs.unwrap_or_else(|| self.certificates());
        }
        let (had_si, had_mf) = known_certs.unwrap_or_else(|| self.certificates());
        let mut bb = crate::math::Aabb::empty();
        let mut all_finite = true;
        for v in &mut self.verts {
            *v += delta;
            if !v.is_finite() {
                all_finite = false;
            }
            if had_si {
                bb.include(*v);
            }
        }
        for s in &mut self.surfaces {
            *s = s.translated(delta);
        }
        if let Some(ref mut meta) = self.render_meta {
            if let Some(TangentMode::Radial { origin, axis }) = meta.tangent_mode {
                meta.tangent_mode = Some(TangentMode::Radial {
                    origin: origin + delta,
                    axis,
                });
            }
            for a in &mut meta.decal_anchors {
                *a = a.translated(delta);
            }
        }
        if all_finite && (had_si || had_mf) {
            // Preserve `si_cert` only when the rigid shift leaves >39 bits of IEEE-754 mantissa
            // precision relative to the mesh's own extent (preventing catastrophic rounding collapse).
            let keep_si = had_si && {
                let extent = bb.size().len();
                let shift = delta.x.abs().max(delta.y.abs()).max(delta.z.abs());
                extent.is_finite() && extent > 1e-12 && shift <= 1e4 * extent
            };
            (keep_si, had_mf)
        } else {
            (false, false)
        }
    }

    pub fn scale(&mut self, s: Vec3) {
        for v in &mut self.verts {
            v.x *= s.x;
            v.y *= s.y;
            v.z *= s.z;
        }
        if !self.surfaces.is_empty() {
            let mut valid = Vec::with_capacity(self.surfaces.len());
            for surf in &mut self.surfaces {
                if let Some(next) = surf.scaled(s) {
                    *surf = next;
                    valid.push(true);
                } else {
                    valid.push(false);
                }
            }
            if valid.iter().any(|&ok| !ok) {
                for f in &mut self.faces {
                    if let Some(sr) = f.surface {
                        if !valid.get(sr.id as usize).copied().unwrap_or(false) {
                            f.surface = None;
                        }
                    }
                }
            }
        }
        // Flip vertex winding if odd number of negative scale axes. Note: `AnalyticSurface::scaled`
        // preserves outward canonical normals across reflections, so `SurfaceRef::same_sense` stays
        // unchanged when reversing vertex order here.
        if s.x * s.y * s.z < 0.0 {
            for f in &mut self.faces {
                f.verts.reverse();
                if f.uvs.len() == f.verts.len() {
                    f.uvs.reverse();
                }
                if f.colors.len() == f.verts.len() {
                    f.colors.reverse();
                }
            }
        }
        if let Some(ref mut meta) = self.render_meta {
            if let Some(TangentMode::Radial { origin, axis }) = meta.tangent_mode {
                let scaled_orig = Vec3::new(origin.x * s.x, origin.y * s.y, origin.z * s.z);
                let scaled_axis = Vec3::new(axis.x * s.x, axis.y * s.y, axis.z * s.z);
                if scaled_axis.len_sq() > 1e-18 {
                    meta.tangent_mode = Some(TangentMode::Radial {
                        origin: scaled_orig,
                        axis: scaled_axis.normalized(),
                    });
                }
            }
            for a in &mut meta.decal_anchors {
                *a = a.scaled(s);
            }
        }
    }

    pub fn rotate_deg(&mut self, rx: f64, ry: f64, rz: f64) {
        let had_mf = self.manifold_certified();
        let m = Vec3::euler_xyz_deg_matrix(rx, ry, rz);
        for v in &mut self.verts {
            *v = v.mul_mat3(&m);
        }
        for s in &mut self.surfaces {
            *s = s.rotated_mat3(&m);
        }
        if let Some(ref mut meta) = self.render_meta {
            if let Some(TangentMode::Radial { origin, axis }) = meta.tangent_mode {
                let rot_ax = axis.mul_mat3(&m);
                meta.tangent_mode = Some(TangentMode::Radial {
                    origin: origin.mul_mat3(&m),
                    axis: if rot_ax.len_sq() > 1e-18 {
                        rot_ax.normalized()
                    } else {
                        axis
                    },
                });
            }
            for a in &mut meta.decal_anchors {
                *a = a.rotated_mat3(&m);
            }
        }
        if had_mf && self.verts.iter().all(|v| v.is_finite()) {
            self.add_certificates(false, true);
        }
    }

    pub fn flip_winding(&mut self) {
        for f in &mut self.faces {
            f.verts.reverse();
            if f.uvs.len() == f.verts.len() {
                f.uvs.reverse();
            }
            if f.colors.len() == f.verts.len() {
                f.colors.reverse();
            }
            if let Some(sr) = f.surface {
                f.surface = Some(sr.flipped());
            }
        }
    }

    pub fn signed_volume(&self) -> f64 {
        let origin = self.verts.first().copied().unwrap_or(Vec3::ZERO);
        let mut vol6 = 0.0;
        for (fi, f) in self.faces.iter().enumerate() {
            match *f.verts.as_slice() {
                [a, b, c] => {
                    let va = self.verts[a] - origin;
                    let vb = self.verts[b] - origin;
                    let vc = self.verts[c] - origin;
                    vol6 += va.dot(vb.cross(vc));
                }
                [i0, i1, i2, i3] => {
                    let v0 = self.verts[i0];
                    let v1 = self.verts[i1];
                    let v2 = self.verts[i2];
                    let v3 = self.verts[i3];
                    let e1 = v1 - v0;
                    let e2 = v2 - v0;
                    let e3 = v3 - v0;
                    let norm = newell_edge(Vec3::ZERO, e1)
                        + newell_edge(e1, e2)
                        + newell_edge(e2, e3)
                        + newell_edge(e3, Vec3::ZERO);
                    let normal = if norm.len_sq() > 1e-30 { norm } else { Vec3::ZERO };
                    let split02_ok =
                        e1.cross(e2).dot(normal) >= 0.0 && e2.cross(e3).dot(normal) >= 0.0;
                    let split13_ok = (v2 - v1).cross(v3 - v1).dot(normal) >= 0.0
                        && (v3 - v1).cross(v0 - v1).dot(normal) >= 0.0;
                    let use_02 = match (split02_ok, split13_ok) {
                        (true, false) => true,
                        (false, true) => false,
                        _ => e2.len_sq() <= (v1 - v3).len_sq(),
                    };
                    let va = v0 - origin;
                    let vb = v1 - origin;
                    let vc = v2 - origin;
                    let vd = v3 - origin;
                    if use_02 {
                        vol6 += va.dot(vb.cross(vc));
                        vol6 += va.dot(vc.cross(vd));
                    } else {
                        vol6 += vb.dot(vc.cross(vd));
                        vol6 += vb.dot(vd.cross(va));
                    }
                }
                _ => {
                    for [a, b, c] in self.triangulate_face(fi) {
                        let va = self.verts[a] - origin;
                        let vb = self.verts[b] - origin;
                        let vc = self.verts[c] - origin;
                        vol6 += va.dot(vb.cross(vc));
                    }
                }
            }
        }
        vol6 / 6.0
    }

    pub fn ensure_outward_winding(&mut self) -> bool {
        let origin = self.verts.first().copied().unwrap_or(Vec3::ZERO);
        let mut vol6 = 0.0f64;
        let mut err6 = 0.0f64;
        for (fi, f) in self.faces.iter().enumerate() {
            match *f.verts.as_slice() {
                [a, b, c] => {
                    let va = self.verts[a] - origin;
                    let vb = self.verts[b] - origin;
                    let vc = self.verts[c] - origin;
                    vol6 += va.dot(vb.cross(vc));
                }
                [i0, i1, i2, i3] => {
                    // For any quad (v0, v1, v2, v3), the two diagonal splits differ in signed
                    // volume by `|(v1 - v0) . ((v2 - v0) x (v3 - v0))| / 6` (0 for planar quads).
                    // Accumulating that exact upper bound avoids per-quad Newell normals and
                    // diagonal tests whenever `|vol6| > err6`.
                    let va = self.verts[i0] - origin;
                    let vb = self.verts[i1] - origin;
                    let vc = self.verts[i2] - origin;
                    let vd = self.verts[i3] - origin;
                    vol6 += va.dot(vb.cross(vc)) + va.dot(vc.cross(vd));
                    err6 += (vb - va).dot((vc - va).cross(vd - va)).abs();
                }
                _ => {
                    // For any planar n-gon (n > 4, e.g. gear/extrude/loft/revolve caps), Stokes'
                    // theorem gives exact signed volume via O(N) fan sum from `fv[0]` without
                    // O(N^2) ear-clipping triangulation. Fall back when out-of-plane warp exists.
                    let fv = f.verts.as_slice();
                    let n = fv.len();
                    if n >= 3 {
                        let v0 = self.verts[fv[0]];
                        let mut fan_n = Vec3::ZERO;
                        let mut area2_abs = 0.0f64;
                        for k in 1..(n - 1) {
                            let c = (self.verts[fv[k]] - v0).cross(self.verts[fv[k + 1]] - v0);
                            fan_n += c;
                            area2_abs += c.len();
                        }
                        let fn_len2 = fan_n.len_sq();
                        let planar_ok = if fn_len2 > 1e-24 {
                            let n_hat = fan_n / fn_len2.sqrt();
                            let mut max_dev = 0.0f64;
                            for &vi in &fv[1..] {
                                max_dev = max_dev.max((self.verts[vi] - v0).dot(n_hat).abs());
                            }
                            if max_dev <= 1e-7 {
                                vol6 += (v0 - origin).dot(fan_n);
                                err6 += area2_abs * max_dev * 2.0;
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if !planar_ok {
                            for [a, b, c] in self.triangulate_face(fi) {
                                let va = self.verts[a] - origin;
                                let vb = self.verts[b] - origin;
                                let vc = self.verts[c] - origin;
                                vol6 += va.dot(vb.cross(vc));
                            }
                        }
                    }
                }
            }
        }
        let neg = if vol6.is_finite() && err6.is_finite() && vol6.abs() > err6 * 1.0001 + 1e-9 {
            vol6 < 0.0
        } else {
            self.signed_volume() < 0.0
        };
        if neg {
            self.flip_winding();
            true
        } else {
            false
        }
    }

    /// Insert one shared midpoint per selected edge of an oriented manifold.
    /// A boundary edge inserts a corner in its sole incident face.
    /// New vertices follow all original vertices in selection order. Each
    /// incident face interpolates its own UVs and colors, retaining its
    /// lineage, tags, material and surface. Does not split the faces.
    ///
    /// Single-cut semantics reference Blender Authors, bmo_subdivide.cc,
    /// bmo_bisect_edges_exec (fbe6228777e7, GPL-2.0-or-later).
    pub fn bisect_edges(&self, edges: &[[usize; 2]]) -> Result<Self, String> {
        Ok(self.divide_impl::<false>(edges, 1)?.mesh)
    }

    /// Insert one or two points on each directed input edge, in selection order.
    /// Opposite faces traverse shared points in reverse and sample their own charts.
    /// Each row of the result gives the two source corners and the numerator of
    /// the second weight over `cuts + 1`. Original corners have equal labels.
    ///
    /// ```
    /// use sculta_core::primitives::make_box;
    /// let mut mesh = make_box(2., 4., 6., 1);
    /// mesh.faces[0].uvs = vec![[0.,0.], [3.,0.], [3.,3.], [0.,3.]];
    /// let q = &mesh.faces[0].verts;
    /// let d = mesh.divide_edges(&[[q[1], q[0]]], 2).unwrap();
    /// assert_eq!(&d.mesh.faces[0].verts[1..3], &[9, 8]);
    /// assert_eq!(d.corners[0][1], ([0, 1], 1));
    /// assert_eq!(d.corners[0][2], ([0, 1], 2));
    /// assert_eq!(&d.mesh.faces[0].uvs[1..3], &[[1.,0.], [2.,0.]]);
    /// ```
    pub fn divide_edges(
        &self,
        edges: &[[usize; 2]],
        cuts: usize,
    ) -> Result<crate::edge_split::Division, String> {
        self.divide_impl::<true>(edges, cuts)
    }

    fn divide_impl<const TRACK: bool>(
        &self,
        edges: &[[usize; 2]],
        cuts: usize,
    ) -> Result<crate::edge_split::Division, String> {
        if !(1..=2).contains(&cuts) {
            return Err("expected one or two cuts per edge".into());
        }
        use crate::quad_ring::interpolate;

        let n = self.verts.len();
        if edges.is_empty()
            || self.verts.iter().any(|v| !v.is_finite())
            || self.faces.iter().any(|f| f.verts.iter().any(|&v| v >= n))
            || !self.faces_have_distinct_verts(0)
        {
            return Err("bisect: invalid mesh or empty selection".into());
        }
        let before = crate::MeshInvariants::compute(self);
        let oriented = if before.watertight {
            before.is_valid_solid()
        } else {
            before.consistent_winding && before.non_manifold_verts == 0 && before.non_manifold_edges == 0
        };
        if !oriented || before.degenerate_faces != 0 {
            return Err("bisect: expected an oriented manifold".into());
        }
        let mut out = self.clone();
        let mut split = HashMap::new();
        for &[a, b] in edges {
            if a >= n || b >= n || a == b || split.contains_key(&edge_key(a, b)) {
                return Err("bisect: invalid or repeated edge".into());
            }
            let first = out.verts.len();
            for step in 1..=cuts {
                let t = step as f64 / (cuts + 1) as f64;
                let p = self.verts[a] * (1. - t) + self.verts[b] * t;
                if !p.is_finite() || p == self.verts[a] || p == self.verts[b]
                    || (step > 1 && out.verts.last() == Some(&p))
                {
                    return Err("bisect: collapsed edge division".into());
                }
                out.add_vert(p);
            }
            split.insert(edge_key(a, b), (a, first, 0usize));
        }
        let mut corners = Vec::with_capacity(if TRACK { self.faces.len() } else { 0 });
        let mut base = 0;
        for (id, face) in self.faces.iter().enumerate() {
            let size = face.verts.len();
            let child = &mut out.faces[id];
            if (!face.uvs.is_empty() && face.uvs.len() != size)
                || (!face.colors.is_empty() && face.colors.len() != size)
                || face.uvs.iter().flatten().chain(face.colors.iter().flatten()).any(|x| !x.is_finite())
            {
                return Err("bisect: invalid corner data".into());
            }
            let mut labels = Vec::with_capacity(if TRACK { size } else { 0 });
            child.verts.clear();
            child.uvs.clear();
            child.colors.clear();
            for (i, &v) in face.verts.iter().enumerate() {
                let j = (i + 1) % size;
                child.verts.push(v);
                if TRACK { labels.push(([base + i; 2], 0)); }
                if let Some(&uv) = face.uvs.get(i) {
                    child.uvs.push(uv);
                }
                if let Some(&color) = face.colors.get(i) {
                    child.colors.push(color);
                }
                let Some((start, first, uses)) = split.get_mut(&edge_key(v, face.verts[j])) else {
                    continue;
                };
                *uses += 1;
                for step in 1..=cuts {
                    let mid = *first + if *start == v { step - 1 } else { cuts - step };
                    if let Some(reference) = face.surface {
                        let surface = self.surfaces.get(reference.id as usize)
                            .ok_or("bisect: invalid surface reference")?;
                        let d = surface.signed_distance(out.verts[mid]);
                        if !d.is_finite() || d.abs() > 1e-9 * self.face_area(id).sqrt() {
                            // A saved axis plane can retain its analytic f64 origin while
                            // the endpoints have both gone through the f32 point buffer.
                            // Require the exact packed coordinate, not a wider tolerance.
                            let packed_plane = match surface {
                                AnalyticSurface::Plane { origin, normal, .. } => {
                                    let n = normal.to_array();
                                    (0..3).any(|axis| {
                                        let packed = origin.to_array()[axis] as f32;
                                        n[axis].abs() == 1.
                                            && (0..3).all(|k| k == axis || n[k] == 0.)
                                            && [v, face.verts[j]].iter().all(|&id|
                                                self.verts[id].to_array()[axis] == f64::from(packed))
                                            && out.verts[mid].to_f32_array()[axis] == packed
                                    })
                                }
                                _ => false,
                            };
                            if !d.is_finite() || !packed_plane {
                                return Err("bisect: point off analytic surface".into());
                            }
                        }
                    }
                    let t = step as f64 / (cuts + 1) as f64;
                    child.verts.push(mid);
                    if TRACK { labels.push(([base + i, base + j], step as u8)); }
                    if !face.uvs.is_empty() {
                        child.uvs.push(interpolate(&face.uvs, i, j, t));
                    }
                    if !face.colors.is_empty() {
                        child.colors.push(interpolate(&face.colors, i, j, t));
                    }
                }
            }
            if TRACK { corners.push(labels); }
            base += size;
        }
        if split.values().any(|&(_, _, count)| !(1..=2).contains(&count)) {
            return Err("bisect: expected one or two faces per selected edge".into());
        }
        Ok(crate::edge_split::Division { mesh: out, corners })
    }

    /// Classify an existing edge on distinct polygon loops before a short-edge
    /// dissolve. The first index is the two-face endpoint, the second is kept.
    /// This is only an incidence filter, not proof of a safe contraction.
    pub(crate) fn short_edge_endpoints(
        &self,
        [a, b]: [usize; 2],
    ) -> Result<([usize; 2], bool), String> {
        let n = self.verts.len();
        if a >= n || b >= n {
            return Err("dissolve: invalid vertex index".into());
        }
        let mut uses = vec![0usize; n];
        for face in &self.faces {
            for &v in &face.verts {
                *uses.get_mut(v).ok_or("dissolve: invalid vertex index")? += 1;
            }
        }
        let (mid, near) = match (uses[a] == 2, uses[b] == 2) {
            (true, false) => (a, b),
            (false, true) => (b, a),
            _ => return Err("dissolve: expected one two-face endpoint".into()),
        };
        Ok(([mid, near], uses.contains(&0)))
    }

    /// Dissolve a short edge on a closed solid if one endpoint lies strictly
    /// inside a straight span shared by two polygons. Keep the opposite endpoint,
    /// face order, lineage and surviving corner data. Returns the new mesh and
    /// old-to-new vertex indices (the removed point maps to its near neighbor).
    /// Both sides must interpolate their own UVs and colors at the removed point.
    /// This checks topology, not self-intersections.
    ///
    /// Strict length threshold references Blender Authors, bmo_dissolve.cc,
    /// bmo_dissolve_degenerate_exec (fbe6228777e7, GPL-2.0-or-later).
    pub fn dissolve_short_edge(
        &self,
        edge: [usize; 2],
        distance: f64,
    ) -> Result<(Self, Vec<usize>), String> {
        self.dissolve_short_edge_with_corners(edge, distance)
            .map(|(mesh, map, _)| (mesh, map))
    }

    /// Like dissolve_short_edge, with ordered origins for all surviving
    /// corners and compact point indices in polygon encounter order.
    pub fn dissolve_short_edge_with_corners(
        &self,
        edge: [usize; 2],
        distance: f64,
    ) -> Result<(Self, Vec<usize>, crate::spatial::ContractedCorners), String> {
        use crate::quad_ring::interpolate;

        let [a, b] = edge;
        let n = self.verts.len();
        if a == b
            || a >= n
            || b >= n
            || distance <= 0.0
            || !(distance * distance).is_normal()
            || self.verts.iter().any(|v| !v.is_finite())
            || !self.faces_have_distinct_verts(0)
        {
            return Err("dissolve: invalid mesh, edge or distance".into());
        }
        let ([mid, near], has_loose) = self.short_edge_endpoints(edge)?;
        let before = crate::MeshInvariants::compute(self);
        if has_loose || !before.is_valid_solid() || before.degenerate_faces != 0 {
            return Err("dissolve: expected a closed solid without loose vertices".into());
        }
        let mut out = self.clone();
        let mut span = None;
        let mut removed = Vec::new();
        for (row, face) in out.faces.iter_mut().enumerate() {
            let Some(i) = face.verts.iter().position(|&v| v == mid) else {
                continue;
            };
            let size = face.verts.len();
            let prev = (i + size - 1) % size;
            let next = (i + 1) % size;
            let pair = (face.verts[prev], face.verts[next]);
            if size < 4 || span.is_some_and(|p| p != (pair.1, pair.0)) {
                return Err("dissolve: expected two opposite polygon spans".into());
            }
            span = Some(pair);
            let (j, k) = if pair.0 == near {
                (prev, next)
            } else {
                (next, prev)
            };
            if face.verts[j] != near {
                return Err("dissolve: selected points do not share an edge".into());
            }
            let left = self.verts[mid] - self.verts[near];
            let right = self.verts[face.verts[k]] - self.verts[mid];
            let limit = distance * distance;
            if left.cross(right).to_array() != [0.0; 3]
                || left.dot(right) <= 0.0
                || !left.len_sq().is_normal()
                || !right.len_sq().is_normal()
                || left.len_sq() >= limit
                || right.len_sq() <= limit
            {
                return Err("dissolve: expected one short collinear segment".into());
            }
            let t = left.len_sq().sqrt() / (left.len_sq().sqrt() + right.len_sq().sqrt());
            fn remove<const N: usize>(
                data: &mut Vec<[f32; N]>,
                size: usize,
                i: usize,
                j: usize,
                k: usize,
                t: f64,
            ) -> Result<(), String> {
                if !data.is_empty() {
                    if data.len() != size
                        || data.iter().flatten().any(|v| !v.is_finite())
                        || data[i] != interpolate(data, j, k, t)
                    {
                        return Err("dissolve: cannot discard a distinct corner attribute".into());
                    }
                    data.remove(i);
                }
                Ok(())
            }
            remove(&mut face.uvs, size, i, j, k, t)?;
            remove(&mut face.colors, size, i, j, k, t)?;
            removed.push((row, i));
            face.verts.remove(i);
        }
        let mut map = out
            .compact_vertex_map()
            .ok_or("dissolve: no point removed")?;
        map[mid] = map[near];
        let after = crate::MeshInvariants::compute(&out);
        if !after.is_valid_solid()
            || after.degenerate_faces != 0
            || after.components != before.components
            || after.euler != before.euler
        {
            return Err("dissolve: invalid surface topology".into());
        }
        let cuts = removed.try_into().map_err(|_| "Expected two incident corners")?;
        let origins = crate::spatial::ContractedCorners::inspect(
            self, &out, &map, [mid, near], cuts, false,
        )?;
        Ok((out, map, origins))
    }

    /// Weld only selected vertices and return (mesh, old-to-new vertex indices).
    ///
    /// Uses the same distance groups as [Self::weld_and_clean] on the selection.
    /// Each group keeps its lowest original index and position. Rejects groups
    /// that would move any member farther than `tol`, loose vertices, collapsed
    /// polygons and non-manifold results. No faces or corners are removed.
    /// Faces with moved corners lose their analytic surface reference. This
    /// checks connectivity, not self-intersections or suitability for export.
    pub fn weld_selected(
        &self,
        selected: &[usize],
        tol: f64,
    ) -> Result<(Self, Vec<usize>), String> {
        let n = self.verts.len();
        if selected.len() < 2
            || selected.len() > n
            || selected.len() > u32::MAX as usize
            || tol < 0.0
            || !(tol * tol).is_finite()
            || (tol > 0.0 && !(tol * tol).is_normal())
        {
            return Err("weld: invalid selection size or tolerance".into());
        }
        let mut ids = selected.to_vec();
        ids.sort_unstable();
        if ids[ids.len() - 1] >= n
            || ids.windows(2).any(|w| w[0] == w[1])
            || self.verts.iter().any(|v| !v.is_finite())
        {
            return Err("weld: invalid vertex or duplicate index".into());
        }
        let mut used = vec![false; n];
        for v in self.faces.iter().flat_map(|f| &f.verts) {
            *used.get_mut(*v).ok_or("weld: invalid face index")? = true;
        }
        if used.contains(&false) {
            return Err("weld: loose vertex".into());
        }
        let points: Vec<_> = ids.iter().map(|&i| self.verts[i]).collect();
        let groups = weld_remap(&points, tol);
        let mut first = vec![usize::MAX; groups.verts.len()];
        let mut roots: Vec<_> = (0..n).collect();
        for (&i, group) in ids.iter().zip(groups.remap) {
            let root = first[group].min(i);
            first[group] = root;
            let a = self.verts[i];
            let b = self.verts[root];
            if (tol == 0.0 && a != b) || (a - b).len_sq() > tol * tol {
                return Err("weld: group exceeds survivor tolerance".into());
            }
            roots[i] = root;
        }
        let mut out = self.clone();
        for face in &mut out.faces {
            for v in &mut face.verts {
                let root = roots[*v];
                if self.verts[*v] != self.verts[root] {
                    face.surface = None;
                }
                *v = root;
            }
        }
        if !out.faces_have_distinct_verts(0) {
            return Err("weld: collapsed or invalid polygon".into());
        }
        if let Some(compact) = out.compact_vertex_map() {
            for root in &mut roots {
                *root = compact[*root];
            }
            out.placement_count = 1;
        }
        let inv = crate::MeshInvariants::compute(&out);
        if inv.non_manifold_edges != 0
            || inv.non_manifold_verts != 0
            || !inv.consistent_winding
            || inv.degenerate_faces != 0
        {
            return Err("weld: invalid surface topology".into());
        }
        Ok((out, roots))
    }

    /// Restore a previously detached perimeter. Every appended label must map
    /// back to a distinct original, and no other corner may change owner.
    /// The selected labels can be supplied in any order. If absent, use all
    /// endpoints of the recorded seam, for checking a proposed offset.
    pub fn restore_perimeter(
        &self,
        origins: &[usize],
        selected: Option<&[usize]>,
        distance: f64,
    ) -> Result<(Self, Vec<[usize; 2]>), String> {
        use crate::spatial::WitnessGap;
        let n = self.verts.len();
        if origins.len() != n {
            return Err("Missing seam origins".into());
        }
        let keep = origins
            .iter()
            .enumerate()
            .take_while(|(i, j)| *i == **j)
            .count();
        let width = n - keep;
        let mut expected = Vec::with_capacity(width * 2);
        let mut retired = Vec::with_capacity(width);
        if width < 3 || width > keep {
            return Err("Expected one appended perimeter".into());
        }
        let mut panels = self
            .faces
            .iter()
            .filter(|f| f.verts.iter().any(|&v| v >= keep));
        let face = panels.next().ok_or("Missing detached polygon")?;
        if panels.next().is_some() || !face.verts.iter().copied().eq(keep..n) {
            return Err("The seam must belong to one ordered detached polygon".into());
        }
        for (v, &source) in origins.iter().enumerate().skip(keep) {
            if source >= keep {
                return Err("Invalid perimeter origin".into());
            }
            expected.extend([source, v]);
            retired.push([v, source]);
        }
        expected.sort_unstable();
        if expected.windows(2).any(|p| p[0] == p[1]) {
            return Err("Repeated perimeter origin".into());
        }
        if let Some(selected) = selected {
            let mut ids = selected.to_vec();
            ids.sort_unstable();
            if ids != expected {
                return Err("Select the complete shifted panel seam".into());
            }
        }
        let mut gap = 0f64;
        for &[v, source] in &retired {
            gap =
                gap.max(WitnessGap::measure(self.verts[v], self.verts[source], distance)?.distance);
        }
        if gap > distance {
            return Err(format!(
                "Weld distance is below the measured panel gap of {gap:.9e}"
            ));
        }
        let (joined, map) = self.weld_selected(&expected, distance)?;
        if map != origins
            || joined.verts != self.verts[..keep]
            || joined.faces.len() != self.faces.len()
        {
            return Err("Weld must restore only the original panel seam".into());
        }
        for (a, b) in self.faces.iter().zip(&joined.faces) {
            if !a
                .verts
                .iter()
                .map(|&v| origins[v])
                .eq(b.verts.iter().copied())
            {
                return Err("Weld changed a directed panel corner".into());
            }
        }
        Ok((joined, retired))
    }

    /// Translate a detached polygon at single precision. Check that the entire
    /// ordered ring is the appended tail and the stored displacement still agrees.
    pub fn offset_detached(
        &self,
        face: usize,
        distance: f64,
        tolerance: f64,
    ) -> Result<(Self, Vec<usize>), String> {
        let stored = crate::spatial::detached_positions(self, face, distance)?;
        let start = self.verts.len() - stored.len();
        if !stored.iter().map(|p| p.0).eq(start..self.verts.len()) {
            return Err("Expected the appended face in directed order".into());
        }
        if self.verts[..start].iter().any(|v| {
            v.to_array()
                .iter()
                .any(|&x| !x.is_finite() || f64::from(x as f32) != x)
        }) {
            return Err("Packing would move an attached vertex".into());
        }
        let mut out = self.clone();
        for (i, p) in stored {
            out.verts[i] = p;
        }
        if !crate::spatial::matches_travel(
            &self.verts[start..],
            &out.verts[start..],
            distance,
            tolerance,
        )? {
            return Err("Panel offset lost precision".into());
        }
        out.faces[face].surface = None;
        Ok((out, (start..self.verts.len()).collect()))
    }

    /// Check the inverse weld using the same stored positions as the offset.
    /// The restored candidate is returned for additional caller-specific checks.
    pub fn checked_offset(
        &self,
        face: usize,
        distance: f64,
        tolerance: f64,
        origins: Option<&[usize]>,
        max_gap: f64,
    ) -> Result<(Self, Vec<usize>, Option<Self>), String> {
        if !max_gap.is_finite() || max_gap <= 0. {
            return Err("Invalid weld limit".into());
        }
        let (moved, panel) = self.offset_detached(face, distance, tolerance)?;
        let recovered = origins
            .map(|labels| {
                moved
                    .restore_perimeter(labels, None, (distance.abs() + tolerance).min(max_gap))
                    .map(|pair| pair.0)
            })
            .transpose()?;
        Ok((moved, panel, recovered))
    }

    /// Weld vertices within `tol` using a deterministic X-sorted sweep with a lazy Y/Z index,
    /// drop degenerate faces, and compact vertices.
    pub fn weld_and_clean(&mut self, tol: f64) {
        let nv = self.verts.len();
        if nv == 0 {
            return;
        }
        let WeldRemap {
            verts: new_verts,
            remap,
            ..
        } = weld_remap(&self.verts, tol);
        self.verts = new_verts;
        self.faces.retain_mut(|f| {
            let n = f.verts.len();
            if n == 3 {
                let a = remap[f.verts[0]];
                let b = remap[f.verts[1]];
                let c = remap[f.verts[2]];
                if a == b || b == c || c == a {
                    return false;
                }
                f.verts[0] = a;
                f.verts[1] = b;
                f.verts[2] = c;
                let v0 = self.verts[a];
                return (self.verts[b] - v0).cross(self.verts[c] - v0).len_sq() > 1e-24;
            }
            if n < 3 {
                return false;
            }
            // Most faces survive welding unchanged apart from the vertex indices.
            // Write a compact prefix, moving attributes only when a corner was skipped.
            let mut kept = 0;
            for i in 0..n {
                let vi = remap[f.verts[i]];
                if kept > 0 && f.verts[kept - 1] == vi {
                    continue;
                }
                f.verts[kept] = vi;
                if kept != i {
                    if f.uvs.len() == n {
                        f.uvs[kept] = f.uvs[i];
                    }
                    if f.colors.len() == n {
                        f.colors[kept] = f.colors[i];
                    }
                }
                kept += 1;
            }
            if kept > 1 && f.verts[0] == f.verts[kept - 1] {
                kept -= 1;
            }
            if kept < 3 {
                return false;
            }
            if kept != n {
                f.verts.truncate(kept);
                if f.uvs.len() == n {
                    f.uvs.truncate(kept);
                }
                if f.colors.len() == n {
                    f.colors.truncate(kept);
                }
            }
            let v0 = self.verts[f.verts[0]];
            let mut area2 = Vec3::ZERO;
            for k in 1..kept - 1 {
                area2 += (self.verts[f.verts[k]] - v0).cross(self.verts[f.verts[k + 1]] - v0);
            }
            area2.len_sq() > 1e-24
        });
        self.compact_unused_verts();
    }

    pub fn compact_unused_verts(&mut self) {
        self.compact_vertex_map();
    }

    fn compact_vertex_map(&mut self) -> Option<Vec<usize>> {
        let mut used = vec![false; self.verts.len()];
        for f in &self.faces {
            for &vi in &f.verts {
                if vi < used.len() {
                    used[vi] = true;
                }
            }
        }
        if used.iter().all(|&u| u) {
            return None;
        }
        let mut remap = vec![usize::MAX; self.verts.len()];
        let mut new_verts = Vec::with_capacity(self.verts.len());
        for (i, &u) in used.iter().enumerate() {
            if u {
                remap[i] = new_verts.len();
                new_verts.push(self.verts[i]);
            }
        }
        self.verts = new_verts;
        for f in &mut self.faces {
            for vi in &mut f.verts {
                *vi = remap[*vi];
            }
        }
        Some(remap)
    }

    /// Keep a nonempty proper subset of whole vertex-connected components.
    ///
    /// The binary mask is indexed by source vertex. A face crossing the selection
    /// is an error, never a request to clip or cap it. Returns the new mesh and
    /// its vertex and face indices into the input, both in original order.
    /// Requires indexed polygons without isolated vertices. This is a selection
    /// operation, not a check for watertightness or self-intersections.
    pub fn masked_shells(&self, keep: &[bool]) -> Result<(Self, Vec<usize>, Vec<usize>), String> {
        if keep.len() != self.verts.len() {
            return Err("expected one mask value per vertex".into());
        }
        let mut used = vec![false; keep.len()];
        let mut faces = Vec::new();
        for (i, face) in self.faces.iter().enumerate() {
            if face.verts.len() < 3 || face.verts.iter().any(|&v| v >= keep.len()) {
                return Err(format!("invalid polygon at face {i}"));
            }
            let selected = keep[face.verts[0]];
            for &v in &face.verts {
                if keep[v] != selected {
                    return Err(format!("mask crosses face {i}"));
                }
                used[v] = true;
            }
            if selected {
                faces.push(i);
            }
        }
        if used.contains(&false) || faces.is_empty() || faces.len() == self.faces.len() {
            return Err("select whole components of a mesh without isolated vertices".into());
        }
        let mut out = self.clone();
        out.faces.retain(|f| keep[f.verts[0]]);
        out.placement_count = 1;
        // Face boundaries move with the mask, including across removed runs.
        if !self.smooth_spans().is_empty() {
            let mut end = 0;
            let mut spans = Vec::new();
            for span in self.smooth_spans() {
                let next = faces.partition_point(|&i| i < span.face_end);
                if next > end {
                    spans.push(SmoothSpan {
                        face_end: next,
                        ..*span
                    });
                    end = next;
                }
            }
            out.set_smooth_spans(spans);
        }
        let remap = out.compact_vertex_map().ok_or("mask removed no vertices")?;
        let vertices = remap
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| (v != usize::MAX).then_some(i))
            .collect();
        Ok((out, vertices, faces))
    }

    /// Merge another mesh's geometry, materials, and analytic surfaces into self (disjoint append, no boolean).
    pub fn append_mesh(&mut self, other: &PolyMesh) {
        let base_faces = self.faces.len();
        let other_faces = other.faces.len();
        if other_faces > 0 {
            self.placement_count = 1;
            if base_faces == 0 {
                self.smooth_angle_deg = other.smooth_angle_deg;
                self.weighted_normals = other.weighted_normals;
                let other_spans = other.smooth_spans();
                if !other_spans.is_empty() {
                    self.set_smooth_spans(other_spans.to_vec());
                }
            } else {
                let self_has_spans = !self.smooth_spans().is_empty();
                let other_has_spans = !other.smooth_spans().is_empty();
                let diff_policy = !SmoothSpan::same_policy(
                    (self.smooth_angle_deg, self.weighted_normals),
                    (other.smooth_angle_deg, other.weighted_normals),
                );
                if self_has_spans || other_has_spans || diff_policy {
                    let mut spans = if self_has_spans {
                        self.smooth_spans().to_vec()
                    } else {
                        vec![SmoothSpan {
                            face_end: base_faces,
                            smooth_angle_deg: self.smooth_angle_deg,
                            weighted_normals: self.weighted_normals,
                        }]
                    };
                    let push_coalesced = |spans: &mut Vec<SmoothSpan>, span: SmoothSpan| {
                        if let Some(last) = spans.last_mut() {
                            if SmoothSpan::same_policy(
                                (last.smooth_angle_deg, last.weighted_normals),
                                (span.smooth_angle_deg, span.weighted_normals),
                            ) {
                                last.face_end = span.face_end;
                                return;
                            }
                        }
                        spans.push(span);
                    };
                    if other_has_spans {
                        for s in other.smooth_spans() {
                            push_coalesced(
                                &mut spans,
                                SmoothSpan {
                                    face_end: base_faces + s.face_end,
                                    smooth_angle_deg: s.smooth_angle_deg,
                                    weighted_normals: s.weighted_normals,
                                },
                            );
                        }
                    } else {
                        push_coalesced(
                            &mut spans,
                            SmoothSpan {
                                face_end: base_faces + other_faces,
                                smooth_angle_deg: other.smooth_angle_deg,
                                weighted_normals: other.weighted_normals,
                            },
                        );
                    }
                    self.set_smooth_spans(spans);
                }
            }
        }
        let offset = self.verts.len();
        self.verts.extend_from_slice(&other.verts);
        let surf_offset = self.surfaces.len() as u32;
        self.surfaces.extend_from_slice(&other.surfaces);
        let default_other_mat = if other.materials.is_empty()
            && !self.materials.is_empty()
            && !other.faces.is_empty()
        {
            Some(self.add_material(Material::default()))
        } else {
            None
        };
        let mat_remap: Vec<u16> = if other.materials.is_empty() {
            Vec::new()
        } else {
            if self.materials.is_empty() && !self.faces.is_empty() {
                self.materials.push(Material::default());
            }
            other
                .materials
                .iter()
                .map(|m| self.add_material(m.clone()))
                .collect()
        };
        for f in &other.faces {
            let mut nf = f.clone();
            for vi in &mut nf.verts {
                *vi += offset;
            }
            if !mat_remap.is_empty() {
                nf.mat_id = mat_remap.get(nf.mat_id as usize).copied().unwrap_or(0);
            } else if let Some(def_id) = default_other_mat {
                nf.mat_id = def_id;
            }
            if let Some(sr) = nf.surface {
                nf.surface = Some(SurfaceRef::new(sr.id + surf_offset, sr.same_sense));
            }
            nf.lineage = self.alloc_lineage();
            self.faces.push(nf);
        }
        if self.tangent_mode().is_none() {
            if let Some(tm) = other.tangent_mode() {
                self.set_tangent_mode(Some(tm));
            }
        }
        for anchor in other.decal_anchors() {
            self.add_decal_anchor(anchor.clone());
        }
    }

    pub(crate) fn clear_certs(&mut self) {
        self.si_cert = None;
        self.manifold_cert = None;
    }

    /// Record an author-declared lint intent (`"seated"`, `"reveal"`, `"display"`, or `"sheet"`)
    /// so `Scene::lint` reports matching findings as `Info` while keeping `clean == true` (#458, #396).
    pub fn add_intent(&mut self, intent: &str) -> Result<(), String> {
        let norm = intent.trim().to_ascii_lowercase();
        match norm.as_str() {
            "seated" | "reveal" | "display" | "sheet" => {
                self.intents.insert(norm);
                Ok(())
            }
            _ => Err(format!(
                "intent: unknown intent '{intent}' (accepted: seated, reveal, display, sheet)"
            )),
        }
    }

    pub fn tag_histogram(&self) -> BTreeMap<String, usize> {
        // Built-in static tags count directly into a tiny stack table (zero string-table loads or
        // pointer comparisons); dynamic tags fall back to a pointer cache before merging by name.
        const PTR_SLOTS: usize = 32;
        let mut static_counts = [0usize; STATIC_TAGS.len()];
        let mut by_ptr: SmallVec<[(&str, usize); PTR_SLOTS]> = SmallVec::new();
        let mut by_name: BTreeMap<String, usize> = BTreeMap::new();
        fn add(map: &mut BTreeMap<String, usize>, s: &str, count: usize) {
            if let Some(c) = map.get_mut(s) {
                *c += count;
            } else {
                map.insert(s.to_owned(), count);
            }
        }
        let mut last_ptr: *const u8 = std::ptr::null();
        let mut last_len: usize = usize::MAX;
        let mut last_idx: usize = 0;
        for f in &self.faces {
            for t in &f.tags {
                match &t.0 {
                    TagInner::Static(id) => {
                        static_counts[*id as usize] += 1;
                    }
                    TagInner::Dynamic(a) => {
                        let s: &str = a;
                        if s.as_ptr() == last_ptr && s.len() == last_len {
                            by_ptr[last_idx].1 += 1;
                        } else if let Some(idx) = by_ptr.iter().position(|(k, _)| std::ptr::eq(*k, s)) {
                            by_ptr[idx].1 += 1;
                            last_ptr = s.as_ptr();
                            last_len = s.len();
                            last_idx = idx;
                        } else if by_ptr.len() < PTR_SLOTS {
                            last_idx = by_ptr.len();
                            last_ptr = s.as_ptr();
                            last_len = s.len();
                            by_ptr.push((s, 1));
                        } else {
                            add(&mut by_name, s, 1);
                        }
                    }
                }
            }
        }
        for (id, &c) in static_counts.iter().enumerate() {
            if c > 0 {
                by_name.insert(STATIC_TAGS[id].to_owned(), c);
            }
        }
        for (s, c) in by_ptr {
            add(&mut by_name, s, c);
        }
        by_name
    }
}

pub(crate) struct WeldRemap {
    pub(crate) verts: Vec<Vec3>,
    pub(crate) remap: Vec<usize>,
    #[cfg(test)]
    index_attempts: usize,
    #[cfg(test)]
    indexed_at: Option<usize>,
}

// Long enough that ordinary sweeps never pay the index's hashing cost.
const WELD_SCAN_WINDOW: usize = 2048;

struct WeldIndex {
    h: f64,
    heads: HashMap<(i64, i64), usize>,
    prev: Vec<usize>,
    last_x: f64,
}

impl WeldIndex {
    fn new(verts: &[Vec3], tol: f64, reps: &[Vec3]) -> Option<Self> {
        let h = 4.0 * tol;
        if !tol.is_finite() || tol <= 0.0 || !(tol * tol).is_normal() || !h.is_finite() {
            return None;
        }
        // Four-tolerance cells retain rounded matches; bounded quotients limit division error to 2^-13.
        let limit = (1u64 << 40) as f64;
        if !verts.iter().all(|p| {
            let y = p.y / h;
            let z = p.z / h;
            p.is_finite() && y.is_finite() && z.is_finite() && y.abs() <= limit && z.abs() <= limit
        }) {
            return None;
        }
        let mut index = Self {
            h,
            heads: HashMap::with_capacity(reps.len()),
            prev: Vec::with_capacity(reps.len()),
            last_x: reps.last().map_or(f64::NEG_INFINITY, |p| p.x),
        };
        for (i, &p) in reps.iter().enumerate() {
            index.insert(p, i);
        }
        Some(index)
    }

    fn key(&self, p: Vec3) -> (i64, i64) {
        ((p.y / self.h).floor() as i64, (p.z / self.h).floor() as i64)
    }

    fn insert(&mut self, p: Vec3, i: usize) {
        debug_assert_eq!(self.prev.len(), i);
        let previous = self.heads.insert(self.key(p), i).unwrap_or(usize::MAX);
        self.prev.push(previous);
        self.last_x = p.x;
    }

    fn find(&self, p: Vec3, reps: &[Vec3], tol: f64, tol_sq: f64) -> Option<usize> {
        if p.x - self.last_x > tol {
            return None;
        }
        let (y, z) = self.key(p);
        let mut found: Option<usize> = None;
        for dy in -1..=1 {
            for dz in -1..=1 {
                let mut k = self
                    .heads
                    .get(&(y + dy, z + dz))
                    .copied()
                    .unwrap_or(usize::MAX);
                while k != usize::MAX {
                    let q = reps[k];
                    if p.x - q.x > tol {
                        break;
                    }
                    if (p - q).len_sq() <= tol_sq {
                        // The latest emitted representative wins, not the first bucket visited.
                        found = Some(found.map_or(k, |best| best.max(k)));
                        break;
                    }
                    k = self.prev[k];
                }
            }
        }
        found
    }
}

pub(crate) fn weld_remap(verts: &[Vec3], tol: f64) -> WeldRemap {
    let nv = verts.len();
    let tol_sq = tol * tol;
    // Branchless order-preserving total_cmp mapping to unsigned u64 (flips sign bit for
    // positives, inverts all bits for negatives, preserving signed zeros and NaN payloads).
    #[inline(always)]
    fn f64_ord_u64(v: f64) -> u64 {
        let bits = v.to_bits();
        let mask = ((bits as i64) >> 63) as u64;
        bits ^ (mask | (1u64 << 63))
    }
    // Pack the top 32 bits of `y`'s total-order key into the 4 bytes of padding beside `(u64, u32)`
    // (still 16 bytes total) so planar and meridian ties resolve in registers without random `verts`
    // gathers unless both `x` and the top 32 bits of `y` match.
    #[derive(Clone, Copy)]
    struct WeldOrder {
        x: u64,
        y_hi: u32,
        idx: u32,
    }
    #[inline(always)]
    fn cmp_weld_order(a: &WeldOrder, b: &WeldOrder, verts: &[Vec3]) -> std::cmp::Ordering {
        a.x.cmp(&b.x)
            .then_with(|| a.y_hi.cmp(&b.y_hi))
            .then_with(|| {
                let va = verts[a.idx as usize];
                let vb = verts[b.idx as usize];
                va.y.total_cmp(&vb.y)
                    .then_with(|| va.z.total_cmp(&vb.z))
                    .then_with(|| a.idx.cmp(&b.idx))
            })
    }
    #[inline(always)]
    fn sort_bucket(bucket: &mut [WeldOrder], verts: &[Vec3]) {
        let len = bucket.len();
        if len <= 1 {
            return;
        }
        if len <= 16 {
            for i in 1..len {
                let key = bucket[i];
                let mut j = i;
                while j > 0 && cmp_weld_order(&key, &bucket[j - 1], verts).is_lt() {
                    bucket[j] = bucket[j - 1];
                    j -= 1;
                }
                bucket[j] = key;
            }
        } else {
            bucket.sort_unstable_by(|a, b| cmp_weld_order(a, b, verts));
        }
    }
    let order: Vec<WeldOrder> = if nv >= 128 {
        // Linear-bucket radix scatter on finite `x` (or `y` when every `x` has identical bits).
        // Because `(v - min) * scale` is monotonically non-decreasing in IEEE-754 arithmetic for
        // finite `v in [min, max]` and `scale > 0`, buckets preserve exact `total_cmp` order
        // (including `-0.0` vs `+0.0`, which map to the same bucket and resolve via `cmp_weld_order`).
        let first_x_bits = verts[0].x.to_bits();
        let mut same_x_bits = true;
        let mut all_finite = true;
        let mut min_vx = f64::INFINITY;
        let mut max_vx = f64::NEG_INFINITY;
        let mut min_vy = f64::INFINITY;
        let mut max_vy = f64::NEG_INFINITY;
        for v in verts {
            let x = v.x;
            let y = v.y;
            if !x.is_finite() || !y.is_finite() {
                all_finite = false;
                break;
            }
            if x.to_bits() != first_x_bits {
                same_x_bits = false;
            }
            if x < min_vx {
                min_vx = x;
            }
            if x > max_vx {
                max_vx = x;
            }
            if y < min_vy {
                min_vy = y;
            }
            if y > max_vy {
                max_vy = y;
            }
        }
        let span_x = max_vx - min_vx;
        let span_y = max_vy - min_vy;
        let use_x = all_finite && span_x > 0.0 && span_x.is_finite();
        let use_y = !use_x && all_finite && same_x_bits && span_y > 0.0 && span_y.is_finite();
        if use_x || use_y {
            let (base_v, span) = if use_x { (min_vx, span_x) } else { (min_vy, span_y) };
            #[inline]
            fn bucket_sort_linear<const BUCKETS: usize>(
                verts: &[Vec3],
                use_x: bool,
                base_v: f64,
                span: f64,
            ) -> Vec<WeldOrder> {
                let nv = verts.len();
                let mut sorted = vec![
                    WeldOrder {
                        x: 0,
                        y_hi: 0,
                        idx: 0,
                    };
                    nv
                ];
                let scale = (BUCKETS - 1) as f64 / span;
                if scale.is_finite() && scale > 0.0 {
                    let mut counts = [0u32; BUCKETS];
                    if use_x {
                        for v in verts {
                            let b = (((v.x - base_v) * scale) as usize).min(BUCKETS - 1);
                            counts[b] += 1;
                        }
                    } else {
                        for v in verts {
                            let b = (((v.y - base_v) * scale) as usize).min(BUCKETS - 1);
                            counts[b] += 1;
                        }
                    }
                    let mut sum = 0u32;
                    for c in &mut counts {
                        let n = *c;
                        *c = sum;
                        sum += n;
                    }
                    if use_x {
                        for (i, v) in verts.iter().enumerate() {
                            let b = (((v.x - base_v) * scale) as usize).min(BUCKETS - 1);
                            let dst = counts[b] as usize;
                            counts[b] = (dst + 1) as u32;
                            sorted[dst] = WeldOrder {
                                x: f64_ord_u64(v.x),
                                y_hi: (f64_ord_u64(v.y) >> 32) as u32,
                                idx: i as u32,
                            };
                        }
                    } else {
                        for (i, v) in verts.iter().enumerate() {
                            let b = (((v.y - base_v) * scale) as usize).min(BUCKETS - 1);
                            let dst = counts[b] as usize;
                            counts[b] = (dst + 1) as u32;
                            sorted[dst] = WeldOrder {
                                x: f64_ord_u64(v.x),
                                y_hi: (f64_ord_u64(v.y) >> 32) as u32,
                                idx: i as u32,
                            };
                        }
                    }
                    let mut start = 0usize;
                    for end_u32 in counts {
                        let end = end_u32 as usize;
                        sort_bucket(&mut sorted[start..end], verts);
                        start = end;
                    }
                    sorted
                } else {
                    for (i, v) in verts.iter().enumerate() {
                        sorted[i] = WeldOrder {
                            x: f64_ord_u64(v.x),
                            y_hi: (f64_ord_u64(v.y) >> 32) as u32,
                            idx: i as u32,
                        };
                    }
                    sorted.sort_unstable_by(|a, b| cmp_weld_order(a, b, verts));
                    sorted
                }
            }
            if nv >= 4096 {
                bucket_sort_linear::<2048>(verts, use_x, base_v, span)
            } else if nv >= 1024 {
                bucket_sort_linear::<1024>(verts, use_x, base_v, span)
            } else {
                bucket_sort_linear::<256>(verts, use_x, base_v, span)
            }
        } else {
            let mut v_ord: Vec<WeldOrder> = verts
                .iter()
                .enumerate()
                .map(|(i, v)| WeldOrder {
                    x: f64_ord_u64(v.x),
                    y_hi: (f64_ord_u64(v.y) >> 32) as u32,
                    idx: i as u32,
                })
                .collect();
            v_ord.sort_unstable_by(|a, b| cmp_weld_order(a, b, verts));
            v_ord
        }
    } else {
        let mut v_ord: Vec<WeldOrder> = verts
            .iter()
            .enumerate()
            .map(|(i, v)| WeldOrder {
                x: f64_ord_u64(v.x),
                y_hi: (f64_ord_u64(v.y) >> 32) as u32,
                idx: i as u32,
            })
            .collect();
        v_ord.sort_unstable_by(|a, b| cmp_weld_order(a, b, verts));
        v_ord
    };

    let mut remap: Vec<usize> = vec![0; nv];
    let mut new_verts: Vec<Vec3> = Vec::with_capacity(nv);
    let mut index: Option<WeldIndex> = None;
    let mut may_index = true;
    let mut plane_x: Option<f64> = None;
    let mut plane_start = 0;
    let mut isolated = true;
    #[cfg(test)]
    let mut index_attempts = 0;
    #[cfg(test)]
    let mut indexed_at = None;
    for entry in &order {
        let orig_i = entry.idx as usize;
        let p = verts[orig_i];
        let mut found = None;
        if let Some(index) = &index {
            found = index.find(p, &new_verts, tol, tol_sq);
        } else {
            let start = new_verts.len();
            // Y is sorted only within one total_cmp group (including the sign of zero).
            // A gap wider than tol rules out every representative in earlier groups.
            if plane_x.map(f64::to_bits) != Some(p.x.to_bits()) {
                isolated = plane_x.is_none_or(|x| p.x - x > tol);
                plane_x = Some(p.x);
                plane_start = start;
            }
            let mut k = start;
            while k > 0 {
                k -= 1;
                let q = new_verts[k];
                let dx = p.x - q.x;
                if dx > tol {
                    break;
                }
                // Use the same rounded square as len_sq, including underflow at tiny scales.
                let dy = p.y - q.y;
                let dy2 = dy * dy;
                if dy2 > tol_sq {
                    if isolated {
                        break;
                    }
                    continue;
                }
                let dz = p.z - q.z;
                if dx * dx + dy2 + dz * dz <= tol_sq {
                    found = Some(k);
                    break;
                }
            }
            // Count the full plane even after a Y exit. A later X group may overlap it.
            let window = if isolated {
                start - plane_start
            } else {
                start - k
            };
            if found.is_none() && may_index && window >= WELD_SCAN_WINDOW {
                may_index = false;
                #[cfg(test)]
                {
                    index_attempts += 1;
                }
                index = WeldIndex::new(verts, tol, &new_verts);
                if index.is_some() {
                    #[cfg(test)]
                    {
                        indexed_at = Some(new_verts.len());
                    }
                }
            }
        }
        if let Some(ni) = found {
            remap[orig_i] = ni;
        } else {
            let ni = new_verts.len();
            new_verts.push(p);
            if let Some(index) = &mut index {
                index.insert(p, ni);
            }
            remap[orig_i] = ni;
        }
    }
    WeldRemap {
        verts: new_verts,
        remap,
        #[cfg(test)]
        index_attempts,
        #[cfg(test)]
        indexed_at,
    }
}
fn point_in_tri_2d(p: (f64, f64), a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> bool {
    let s1 = (b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0);
    let s2 = (c.0 - b.0) * (p.1 - b.1) - (c.1 - b.1) * (p.0 - b.0);
    let s3 = (a.0 - c.0) * (p.1 - c.1) - (a.1 - c.1) * (p.0 - c.0);
    s1 >= -1e-12 && s2 >= -1e-12 && s3 >= -1e-12
}

mod polygon_cut;
pub use polygon_cut::{PolygonCut, PolygonPaths, cut_polygon_path};
mod edge_collapse;
pub use edge_collapse::{EdgeCollapse, EdgePlacement};

#[cfg(test)]
mod triangulation_tests {
    use super::*;

    #[test]
    fn cap_fan_preserves_corner_order_through_the_last_triangle() {
        let mesh = crate::primitives::make_cylinder(0.5, 1.0, 128, 1);
        for fi in [128, 129] {
            let mut expected: Vec<_> = (0..125).map(|i| [127, i, i + 1]).collect();
            expected.push([125, 126, 127]);
            assert_eq!(mesh.triangulate_face_corners(fi).as_slice(), expected);
            for tri in &mut expected {
                *tri = tri.map(|corner| mesh.faces[fi].verts[corner]);
            }
            assert_eq!(mesh.triangulate_face(fi).as_slice(), expected);
        }
    }

    #[test]
    fn concave_polygon_resumes_clipping_after_the_first_ear() {
        let mut mesh = PolyMesh::new();
        for (x, y) in [(-1., 0.), (0., 0.), (2., 0.), (2., 2.), (1., 0.8), (0., 2.)] {
            mesh.add_vert(Vec3::new(x, y, 0.0));
        }
        mesh.add_face(vec![0, 1, 2, 3, 4, 5], 1, None);
        let expected = [[5, 0, 1], [2, 3, 4], [1, 2, 4], [1, 4, 5]];
        assert_eq!(mesh.triangulate_face_corners(0).as_slice(), expected);
        assert_eq!(mesh.triangulate_face(0).as_slice(), expected);
    }

    #[test]
    fn triangulate_face_quad_concave_and_degenerate_match_normal_sign() {
        // Concave dart with reflex vertex at 2 -> only diagonal (0, 2) stays inside.
        let mut dart = PolyMesh::new();
        for p in [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(0.4, 0.4, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
        ] {
            dart.add_vert(p);
        }
        dart.add_face(vec![0, 1, 2, 3], 1, None);
        assert_eq!(dart.triangulate_face(0).as_slice(), &[[0, 1, 2], [0, 2, 3]]);

        // Rotated dart with reflex vertex at 1 -> only diagonal (1, 3) stays inside.
        let mut dart2 = PolyMesh::new();
        for p in [
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(0.4, 0.4, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
        ] {
            dart2.add_vert(p);
        }
        dart2.add_face(vec![0, 1, 2, 3], 1, None);
        assert_eq!(dart2.triangulate_face(0).as_slice(), &[[1, 2, 3], [1, 3, 0]]);

        // Tiny sub-1e-15 degenerate quad falls back to shorter diagonal without NaN.
        let mut tiny = PolyMesh::new();
        for p in [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1e-9, 0.0, 0.0),
            Vec3::new(1e-9, 1e-9, 0.0),
            Vec3::new(0.0, 1e-9, 0.0),
        ] {
            tiny.add_vert(p);
        }
        tiny.add_face(vec![0, 1, 2, 3], 1, None);
        assert_eq!(tiny.triangulate_face(0).len(), 2);
    }

    #[test]
    fn geometry_fingerprint_four_lane_detects_vertex_face_and_winding_edits() {
        let base = crate::primitives::make_box(2.0, 2.0, 2.0, 1).triangulated();
        let fp0 = base.geometry_fingerprint();
        assert_eq!(fp0, base.geometry_fingerprint());

        let mut moved = base.clone();
        moved.verts[0].x += 1e-12;
        assert_ne!(fp0, moved.geometry_fingerprint());

        // Exercise 6-lane odd/even vertex counts and quad bit-62 tag sensitivity.
        let quad_box = crate::primitives::make_box(2.0, 2.0, 2.0, 1);
        let fp_q = quad_box.geometry_fingerprint();
        assert_ne!(fp_q, fp0);
        let mut moved_odd = quad_box.clone();
        moved_odd.add_vert(Vec3::new(9.0, 9.0, 9.0));
        let fp_odd = moved_odd.geometry_fingerprint();
        assert_ne!(fp_odd, fp_q);
        moved_odd.verts.last_mut().unwrap().z += 1e-12;
        assert_ne!(moved_odd.geometry_fingerprint(), fp_odd);
        let mut swapped_quad = quad_box;
        swapped_quad.faces[0].verts.swap(1, 3);
        assert_ne!(swapped_quad.geometry_fingerprint(), fp_q);

        let mut flipped = base;
        flipped.faces[0].verts.swap(1, 2);
        assert_ne!(fp0, flipped.geometry_fingerprint());

        let quad = crate::primitives::make_box(2.0, 2.0, 2.0, 1);
        assert_ne!(fp0, quad.geometry_fingerprint());
    }

    #[test]
    fn ensure_outward_winding_handles_inverted_warped_quads_and_shared_tags() {
        // Inverted planar quad box -> fast quad path flips to positive volume.
        let mut inverted_box = crate::primitives::make_box(2.0, 3.0, 4.0, 1);
        for f in &mut inverted_box.faces {
            f.verts.reverse();
        }
        assert!(inverted_box.signed_volume() < 0.0);
        inverted_box.ensure_outward_winding();
        assert!((inverted_box.signed_volume() - 24.0).abs() < 1e-9);

        // Inverted nearly-flat warped quad box -> tetrahedral warp bound triggers exact signed_volume fallback.
        let mut warped = crate::primitives::make_box(2.0, 2.0, 0.05, 1);
        warped.verts[4].z += 0.25;
        warped.verts[6].z += 0.25;
        let orig_vol = warped.signed_volume();
        assert!(orig_vol > 0.0);
        for f in &mut warped.faces {
            f.verts.reverse();
        }
        warped.ensure_outward_winding();
        assert!((warped.signed_volume() - orig_vol).abs() < 1e-9);

        // Shared Tag reference via add_face_with_tag preserves identical tag values.
        let mut m = PolyMesh::new();
        for p in [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z] {
            m.add_vert(p);
        }
        let shared = Tag::from("shared_side");
        m.add_face_with_tag(vec![0, 2, 1], 1, Some(&shared));
        m.add_face_with_tag(vec![0, 1, 3], 1, Some(&shared));
        assert_eq!(m.faces[0].tags.first().map(|t| t.as_ref()), Some("shared_side"));
        assert_eq!(m.faces[1].tags.first().map(|t| t.as_ref()), Some("shared_side"));
    }

    #[test]
    fn planar_ngon_outward_winding_and_translate_certificates() {
        let mut gear = crate::primitives::make_gear(24, 0.5, 1.0, 20.0, 0.0, 1).expect("gear");
        assert!(gear.signed_volume() > 0.0);
        gear.flip_winding();
        assert!(gear.signed_volume() < 0.0);
        assert!(gear.ensure_outward_winding());
        assert!(gear.signed_volume() > 0.0);

        let mut b = crate::primitives::make_box(2.0, 3.0, 1.0, 2);
        assert!(b.self_intersection_certified() && b.manifold_certified());
        // Zero shift is a no-op keeping both certificates.
        b.translate(Vec3::ZERO);
        assert!(b.self_intersection_certified() && b.manifold_certified());
        // Moderate shift keeps both certificates.
        b.translate(Vec3::new(10.0, -20.0, 5.0));
        assert!(b.self_intersection_certified() && b.manifold_certified());
        // Extreme shift (> 1e4 * extent) drops `si_cert` while retaining `manifold_cert`.
        b.translate(Vec3::new(1e8, 0.0, 0.0));
        assert!(!b.self_intersection_certified() && b.manifold_certified());
    }

    #[test]
    fn corner_normals_half_angle_and_quad_fast_paths_are_unit_and_consistent() {
        // Smooth sphere exercises the spherical half-angle fast path on interior fans.
        let mut sph = crate::primitives::make_sphere(1.0, 24, 16, 1);
        sph.smooth_angle_deg = Some(60.0);
        sph.weighted_normals = true;
        let (norms, offs) = sph.compute_corner_normals_flat();
        assert_eq!(offs.len(), sph.faces.len() + 1);
        assert_eq!(norms.len(), *offs.last().unwrap());
        for (fi, f) in sph.faces.iter().enumerate() {
            for (ci, &vi) in f.verts.iter().enumerate() {
                let n = norms[offs[fi] + ci];
                assert!((n.len() - 1.0).abs() < 1e-9);
                // On a unit sphere centered at origin, smooth normal aligns with radial direction.
                assert!(n.dot(sph.verts[vi].normalized()) > 0.98);
            }
        }
        // Creased all-quad subsurf box exercises the 4-vert quad corner path + u32 coplanar flood-fill.
        let mut bx = crate::ops::subsurf_catmull_clark_creased(
            &crate::primitives::make_box(2.0, 2.0, 1.0, 2),
            2,
            Some(55.0),
            3,
        );
        bx.smooth_angle_deg = Some(45.0);
        bx.weighted_normals = true;
        let (bnorms, boffs) = bx.compute_corner_normals_flat();
        assert_eq!(bnorms.len(), *boffs.last().unwrap());
        assert!(bnorms.iter().all(|n| (n.len() - 1.0).abs() < 1e-9));
    }

    #[test]
    fn weld_remap_linear_bucket_and_triangle_fast_path_exactness() {
        // Reference total_cmp sort + sweep for exact comparison across all bucket sizes & edge cases.
        fn ref_weld(verts: &[Vec3], tol: f64) -> (Vec<Vec3>, Vec<usize>) {
            let tol_sq = tol * tol;
            let mut order: Vec<usize> = (0..verts.len()).collect();
            order.sort_by(|&a, &b| {
                verts[a]
                    .x
                    .total_cmp(&verts[b].x)
                    .then_with(|| verts[a].y.total_cmp(&verts[b].y))
                    .then_with(|| verts[a].z.total_cmp(&verts[b].z))
                    .then_with(|| a.cmp(&b))
            });
            let mut remap = vec![0usize; verts.len()];
            let mut reps: Vec<Vec3> = Vec::new();
            for oi in order {
                let p = verts[oi];
                let mut found = None;
                let mut k = reps.len();
                while k > 0 {
                    k -= 1;
                    let q = reps[k];
                    if p.x - q.x > tol {
                        break;
                    }
                    if (p - q).len_sq() <= tol_sq {
                        found = Some(k);
                        break;
                    }
                }
                if let Some(ni) = found {
                    remap[oi] = ni;
                } else {
                    remap[oi] = reps.len();
                    reps.push(p);
                }
            }
            (reps, remap)
        }

        let mut rng = 0x517C_C1B7_2722_0A95u64;
        let mut next_f = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
        };
        // Exercise 256-bucket (300), 1024-bucket (1200), and 2048-bucket (4500) paths.
        for n in [300usize, 1200, 4500] {
            let mut verts = Vec::with_capacity(n);
            for i in 0..n {
                if i % 3 == 0 {
                    verts.push(Vec3::new(next_f(), next_f(), next_f()));
                } else {
                    let base = verts[i - 1];
                    verts.push(base + Vec3::new(next_f() * 1e-6, next_f() * 1e-6, next_f() * 1e-6));
                }
            }
            let got = weld_remap(&verts, 1e-5);
            let (exp_v, exp_r) = ref_weld(&verts, 1e-5);
            assert_eq!(got.remap, exp_r, "remap mismatch at n={n}");
            assert_eq!(got.verts.len(), exp_v.len(), "len mismatch at n={n}");
            for (a, b) in got.verts.iter().zip(exp_v.iter()) {
                assert_eq!(a.x.to_bits(), b.x.to_bits());
                assert_eq!(a.y.to_bits(), b.y.to_bits());
                assert_eq!(a.z.to_bits(), b.z.to_bits());
            }
        }
        // Planar YZ slice with identical x bits (hits `use_y`) and mixed -0.0/+0.0 x bits (must NOT use_y).
        let yz_same: Vec<Vec3> = (0..260).map(|i| Vec3::new(1.5, ((i * 37) % 260) as f64 * 0.01, 0.0)).collect();
        let got_same = weld_remap(&yz_same, 1e-5);
        let (exp_v, exp_r) = ref_weld(&yz_same, 1e-5);
        assert_eq!(got_same.remap, exp_r);
        assert_eq!(got_same.verts.len(), exp_v.len());

        let yz_signed_zero: Vec<Vec3> = (0..260)
            .map(|i| Vec3::new(if i % 2 == 0 { -0.0 } else { 0.0 }, (260 - i) as f64, 0.0))
            .collect();
        let got_sz = weld_remap(&yz_signed_zero, 1e-5);
        let (exp_sz_v, exp_sz_r) = ref_weld(&yz_signed_zero, 1e-5);
        assert_eq!(got_sz.remap, exp_sz_r);
        for (a, b) in got_sz.verts.iter().zip(exp_sz_v.iter()) {
            assert_eq!(a.x.to_bits(), b.x.to_bits());
        }

        // Non-finite fallback (NaN + Inf).
        let mut with_nan = yz_same;
        with_nan[10].x = f64::NAN;
        with_nan[20].x = f64::INFINITY;
        let got_nan = weld_remap(&with_nan, 1e-5);
        let (exp_nan_v, exp_nan_r) = ref_weld(&with_nan, 1e-5);
        assert_eq!(got_nan.remap, exp_nan_r);
        assert_eq!(got_nan.verts.len(), exp_nan_v.len());

        // `weld_and_clean` n == 3 fast path: drops welded-degenerate & sliver tris, keeps valid tri.
        let mut m = PolyMesh::new();
        m.verts = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(1e-8, 0.0, 0.0), // welds into v0
            Vec3::new(0.5, 0.0, 0.0),  // collinear with v0-v1
        ];
        m.faces.push(Face::new(vec![0, 1, 2], 1, 1)); // valid
        m.faces.push(Face::new(vec![0, 3, 2], 2, 1)); // collapses to [0,0,2] -> dropped
        m.faces.push(Face::new(vec![0, 4, 1], 3, 1)); // zero area -> dropped
        m.weld_and_clean(1e-5);
        assert_eq!(m.faces.len(), 1);
        assert_eq!(m.verts.len(), 3);
    }

    #[test]
    fn triangulate_face_corners_convex_cap_and_nonconvex_fallback() {
        // 24-gon and 32-gon strictly convex cylinder caps hit the O(n) fast path.
        for segs in [16usize, 24, 32] {
            let cyl = crate::primitives::make_cylinder(1.5, 2.0, segs, 1);
            for fi in 0..cyl.faces.len() {
                let n = cyl.faces[fi].verts.len();
                let tris = cyl.triangulate_face_corners(fi);
                assert_eq!(tris.len(), n - 2);
                if n > 4 {
                    for (k, t) in tris.iter().enumerate() {
                        if k + 1 < tris.len() {
                            assert_eq!(*t, [n - 1, k, k + 1]);
                        } else {
                            assert_eq!(*t, [n - 3, n - 2, n - 1]);
                        }
                    }
                }
            }
        }
        // Concave L-shaped 6-gon must fall back to ear clipping without emitting inverted triangles.
        let mut m = PolyMesh::new();
        m.verts = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(2.0, 1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(1.0, 2.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
        ];
        m.faces.push(Face::new(vec![0, 1, 2, 3, 4, 5], 1, 1));
        let tris = m.triangulate_face_corners(0);
        assert_eq!(tris.len(), 4);
        let area: f64 = tris
            .iter()
            .map(|&[a, b, c]| 0.5 * (m.verts[b] - m.verts[a]).cross(m.verts[c] - m.verts[a]).z)
            .sum();
        assert!((area - 3.0).abs() < 1e-12);
    }

    #[test]
    fn tag_interning_and_histogram_last_ptr_cache_exact() {
        for name in ["top", "bottom", "front", "back", "left", "right", "side", "cap", "inner", "outer"] {
            let a = Tag::from(name);
            let b = Tag::from(name);
            assert!(std::ptr::eq(a.as_str(), b.as_str()), "built-in tag '{name}' must share static Arc");
        }
        let custom = Tag::from("custom_flange_tag");
        assert_eq!(custom.as_str(), "custom_flange_tag");

        let cyl = crate::primitives::make_cylinder(2.0, 5.0, 32, 1);
        let hist = cyl.tag_histogram();
        assert_eq!(hist.get("side"), Some(&32));
        assert_eq!(hist.get("top"), Some(&1));
        assert_eq!(hist.get("bottom"), Some(&1));

        // Verify overflow (>32 distinct tags) + repeated runs match naive counts.
        let mut m = crate::primitives::make_box(1.0, 1.0, 1.0, 2);
        for i in 0..40 {
            m.faces[0].tags.push(Tag::from(format!("extra_{i}").as_str()));
        }
        let mut naive = BTreeMap::new();
        for f in &m.faces {
            for t in &f.tags {
                *naive.entry(t.as_str().to_owned()).or_insert(0) += 1;
            }
        }
        assert_eq!(m.tag_histogram(), naive);
    }

    #[test]
    fn static_tag_variants_ord_hash_serde_and_sphere_histogram() {
        use std::collections::HashSet;
        for name in [
            "top", "bottom", "front", "back", "left", "right", "side", "cap", "inner", "outer",
            "surface", "bevel", "bevel_corner",
        ] {
            let from_str = Tag::from(name);
            let from_string = Tag::from(name.to_string());
            assert_eq!(from_str, from_string);
            assert!(std::ptr::eq(from_str.as_str(), from_string.as_str()));
            let json = serde_json::to_string(&from_str).unwrap();
            let back: Tag = serde_json::from_str(&json).unwrap();
            assert_eq!(back, from_str);
            assert!(std::ptr::eq(back.as_str(), from_str.as_str()));
        }
        let mut set = HashSet::new();
        set.insert(Tag::from("surface"));
        set.insert(Tag::from("custom_tag"));
        assert!(set.contains("surface"));
        assert!(set.contains("custom_tag"));
        let tag_bevel = Tag::from("bevel");
        let tag_surface = Tag::from("surface");
        assert!(tag_bevel < tag_surface);

        let sph = crate::primitives::make_sphere(1.0, 24, 16, 1);
        let hist = sph.tag_histogram();
        assert_eq!(hist.get("surface"), Some(&(24 * 16)));
        assert_eq!(hist.len(), 1);
    }

    #[test]
    fn lazy_corner_normals_handles_flat_smooth_bevel_and_unweighted() {
        // Weighted smooth sphere (all curved, blends across every vertex).
        let mut sph = crate::primitives::make_sphere(1.0, 16, 12, 1);
        sph.smooth_angle_deg = Some(60.0);
        sph.weighted_normals = true;
        let (ns, offs) = sph.compute_corner_normals_flat();
        assert_eq!(offs.len(), sph.faces.len() + 1);
        assert!(ns.iter().all(|n| (n.len() - 1.0).abs() < 1e-6));

        // Flat sharp box with smooth_angle_deg = Some(30.0) (zero blended vertices -> zero acos).
        let mut bx = crate::primitives::make_box(2.0, 3.0, 4.0, 2);
        bx.smooth_angle_deg = Some(30.0);
        bx.weighted_normals = true;
        let (bns, _) = bx.compute_corner_normals_flat();
        assert!(bns.iter().all(|n| (n.len() - 1.0).abs() < 1e-12));

        // Unweighted smooth cylinder.
        let mut cyl = crate::primitives::make_cylinder(1.0, 2.0, 24, 3);
        cyl.smooth_angle_deg = Some(45.0);
        cyl.weighted_normals = false;
        let (cns, _) = cyl.compute_corner_normals_flat();
        assert!(cns.iter().all(|n| (n.len() - 1.0).abs() < 1e-6));
    }

    #[test]
    fn eight_lane_fingerprint_static_tag_histogram_and_packed_tri_flood_fill() {
        // Static vs dynamic tags + `is_bevel_tag` + lexicographic `STATIC_TAGS` invariant.
        assert!(STATIC_TAGS.windows(2).all(|w| w[0] < w[1]));
        for (i, &name) in STATIC_TAGS.iter().enumerate() {
            assert_eq!(static_tag_id(name), Some(i as u8));
            assert_eq!(Tag::from(name).as_str(), name);
        }
        assert!(Tag::from("bevel").is_bevel_tag());
        assert!(Tag::from("bevel_corner").is_bevel_tag());
        assert!(!Tag::STATIC_SURFACE.is_bevel_tag());
        assert!(!Tag::from("custom_bevel").is_bevel_tag());

        // Odd and even face counts exercise both 8-lane face pairs and the remainder face.
        let mut m = crate::primitives::make_box(2.0, 3.0, 4.0, 1);
        let fp6 = m.geometry_fingerprint();
        m.faces.pop();
        let fp5 = m.geometry_fingerprint();
        assert_ne!(fp6, fp5);
        let mut m2 = crate::primitives::make_box(2.0, 3.0, 4.0, 1);
        m2.faces[5].verts.swap(1, 2);
        assert_ne!(fp6, m2.geometry_fingerprint());

        // All-triangle boolean mesh uses packed `tri_verts` flood fill; compare against
        // adding a dummy 4-vert face? No, verify exact unit normals & group consistency on flange.
        let plate = crate::primitives::make_box(4.0, 2.0, 0.4, 1);
        let hole = crate::primitives::make_cylinder(0.5, 1.0, 20, 2);
        let flange = crate::boolean::boolean_op(&plate, &hole, crate::boolean::BoolOp::Difference, None, 3)
            .expect("flange");
        assert!(flange.faces.iter().all(|f| f.verts.len() == 3));
        let (ns, offs) = flange.compute_corner_normals_flat();
        assert_eq!(offs.len(), flange.faces.len() + 1);
        assert!(ns.iter().all(|n| (n.len() - 1.0).abs() < 1e-6));
    }

    #[test]
    fn corner_normals_right_angle_acos_and_lazy_bevel_degen_paths_are_exact() {
        // Confirm IEEE-754 bit identity behind the right-angle `dot == 0.0` shortcut.
        assert_eq!((0.0_f64).acos().to_bits(), std::f64::consts::FRAC_PI_2.to_bits());
        assert_eq!((-0.0_f64).acos().to_bits(), std::f64::consts::FRAC_PI_2.to_bits());

        // 1. All-triangle cylinder with orthogonal wall triangles (`all_in_bounds = true`, `!any_bevel`).
        let mut cyl = crate::primitives::make_cylinder(1.0, 2.0, 24, 1).triangulated();
        cyl.smooth_angle_deg = Some(45.0);
        cyl.weighted_normals = true;
        let (cns, coffs) = cyl.compute_corner_normals_flat();
        assert_eq!(coffs.len(), cyl.faces.len() + 1);
        assert!(cns.iter().all(|n| (n.len() - 1.0).abs() < 1e-12));

        // 2. Beveled mesh (`any_bevel = true`, lazy `is_bevel_face` allocation).
        let bx = crate::primitives::make_box(2.0, 2.0, 2.0, 2);
        let mut bev = crate::ops::bevel_edges(&bx, &crate::selector::EdgeSelector::All, 0.1, 1, 3)
            .expect("bevel box");
        bev.smooth_angle_deg = Some(45.0);
        bev.weighted_normals = true;
        let (bns, _) = bev.compute_corner_normals_flat();
        assert!(bns.iter().all(|n| (n.len() - 1.0).abs() < 1e-12));

        // 3. Degenerate collinear sliver face (`any_degen = true`, lazy `fn_valid` fallback).
        let mut deg = crate::primitives::make_box(2.0, 2.0, 2.0, 4).triangulated();
        deg.smooth_angle_deg = Some(45.0);
        deg.weighted_normals = true;
        let v0 = deg.faces[0].verts[0];
        let v1 = deg.faces[0].verts[1];
        deg.add_face(SmallVec::from_slice(&[v0, v1, v0]), 5, None);
        let (dns, doffs) = deg.compute_corner_normals_flat();
        assert_eq!(doffs.len(), deg.faces.len() + 1);
        assert!(dns.iter().all(|n| (n.len() - 1.0).abs() < 1e-12));

        // 4. Coplanar flat cap with shared group interior vertices (`shared_groups` `g0` fast path).
        let plate = crate::primitives::make_box(4.0, 2.0, 0.4, 6);
        let hole = crate::primitives::make_cylinder(0.4, 1.0, 16, 7);
        let mut cut = crate::boolean::boolean_op(&plate, &hole, crate::boolean::BoolOp::Difference, None, 8)
            .expect("plate hole");
        cut.smooth_angle_deg = Some(35.0);
        cut.weighted_normals = true;
        let (pns, poffs) = cut.compute_corner_normals_flat();
        assert_eq!(poffs.len(), cut.faces.len() + 1);
        assert!(pns.iter().all(|n| (n.len() - 1.0).abs() < 1e-12));
    }

    #[test]
    fn quad_triangulation_fast_path_matches_exact_newell_across_convex_concave_and_degen() {
        let cases: [([Vec3; 4], &str); 6] = [
            // Convex rectangle (diagonal 0-2 shorter)
            (
                [
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(2.0, 0.0, 0.0),
                    Vec3::new(1.5, 1.0, 0.0),
                    Vec3::new(-0.5, 1.0, 0.0),
                ],
                "convex_02",
            ),
            // Convex rhombus (diagonal 1-3 shorter)
            (
                [
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(1.5, -0.5, 0.0),
                    Vec3::new(3.0, 0.0, 0.0),
                    Vec3::new(1.5, 0.5, 0.0),
                ],
                "convex_13",
            ),
            // Concave chevron forcing 0-2 diagonal (v2 reflex)
            (
                [
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(2.0, 0.0, 0.0),
                    Vec3::new(0.5, 0.5, 0.0),
                    Vec3::new(0.0, 2.0, 0.0),
                ],
                "concave_02",
            ),
            // Concave chevron forcing 1-3 diagonal (v3 reflex)
            (
                [
                    Vec3::new(2.0, 0.0, 0.0),
                    Vec3::new(2.0, 2.0, 0.0),
                    Vec3::new(0.0, 2.0, 0.0),
                    Vec3::new(1.5, 1.5, 0.0),
                ],
                "concave_13",
            ),
            // Exact-tie UV-sphere isosceles trapezoid
            (
                [
                    Vec3::new(-1.0, 0.0, 0.0),
                    Vec3::new(1.0, 0.0, 0.0),
                    Vec3::new(0.7, 1.0, 0.2),
                    Vec3::new(-0.7, 1.0, 0.2),
                ],
                "trapezoid_tie",
            ),
            // Degenerate collinear quad (triggers exact fallback)
            (
                [
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(1.0, 0.0, 0.0),
                    Vec3::new(2.0, 0.0, 0.0),
                    Vec3::new(3.0, 0.0, 0.0),
                ],
                "degenerate",
            ),
        ];
        for (verts, label) in cases {
            let mut m = PolyMesh::new();
            m.verts.extend_from_slice(&verts);
            m.faces.push(Face::new(vec![0, 1, 2, 3], 1, 1));
            let normal = m.face_normal(0);
            let split02_ok = (verts[1] - verts[0]).cross(verts[2] - verts[0]).dot(normal) >= 0.0
                && (verts[2] - verts[0]).cross(verts[3] - verts[0]).dot(normal) >= 0.0;
            let split13_ok = (verts[2] - verts[1]).cross(verts[3] - verts[1]).dot(normal) >= 0.0
                && (verts[3] - verts[1]).cross(verts[0] - verts[1]).dot(normal) >= 0.0;
            let exp_02 = match (split02_ok, split13_ok) {
                (true, false) => true,
                (false, true) => false,
                _ => (verts[0] - verts[2]).len_sq() <= (verts[1] - verts[3]).len_sq(),
            };
            let exp: [[usize; 3]; 2] = if exp_02 {
                [[0, 1, 2], [0, 2, 3]]
            } else {
                [[1, 2, 3], [1, 3, 0]]
            };
            assert_eq!(m.triangulate_face_corners(0).as_slice(), &exp, "corners {label}");
            assert_eq!(m.triangulate_face(0).as_slice(), &exp, "face {label}");
        }
    }
}

#[cfg(test)]
mod weld_tests;

#[path = "studio_channels.rs"]
mod studio_channels;
