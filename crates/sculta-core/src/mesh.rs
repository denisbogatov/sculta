//! Polyhedral B-Rep mesh with double-precision vertices, half-edge adjacency queries,
//! persistent topological lineage, and semantic face tags.

use crate::analytic::{AnalyticSurface, SurfaceRef};
use crate::math::{Aabb, Vec3};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

pub type LineageId = u64;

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
    pub name: String,
    /// `image/png` or `image/jpeg`, the two image formats glTF 2.0 core allows.
    pub mime: &'static str,
    pub data: Arc<[u8]>,
    /// glTF sampler `[magFilter, minFilter, wrapS, wrapT]`; `0` means the field is not set.
    pub sampler: [u16; 4],
}

/// An immutable semantic face tag. Clones share one allocation, so copying a mesh does not copy
/// every face's tag strings. Serialized as a plain string.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Tag(std::sync::Arc<str>);

impl Tag {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::ops::Deref for Tag {
    type Target = str;
    fn deref(&self) -> &str {
        &self.0
    }
}

impl std::borrow::Borrow<str> for Tag {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for Tag {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Debug for Tag {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&*self.0, f)
    }
}

impl std::fmt::Display for Tag {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<&str> for Tag {
    fn from(s: &str) -> Self {
        Tag(s.into())
    }
}

impl From<String> for Tag {
    fn from(s: String) -> Self {
        Tag(s.into())
    }
}

impl From<&String> for Tag {
    fn from(s: &String) -> Self {
        Tag(s.as_str().into())
    }
}

impl From<&Tag> for Tag {
    fn from(t: &Tag) -> Self {
        t.clone()
    }
}

impl PartialEq<str> for Tag {
    fn eq(&self, other: &str) -> bool {
        &*self.0 == other
    }
}

impl PartialEq<&str> for Tag {
    fn eq(&self, other: &&str) -> bool {
        &*self.0 == *other
    }
}

impl PartialEq<String> for Tag {
    fn eq(&self, other: &String) -> bool {
        &*self.0 == other.as_str()
    }
}

impl Serialize for Tag {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.0)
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
    /// glTF `baseColorTexture`, sampled with the faces' `uvs` (`TEXCOORD_0`).
    #[serde(skip)]
    pub base_color_tex: Option<Texture>,
    /// glTF `emissiveTexture`, sampled with the faces' `uvs` (`TEXCOORD_0`).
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
    fn same_policy(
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
    /// Number of bodies requested by multi-point placements or non-union patterns.
    /// This local lint hint is cleared when separate meshes are combined.
    #[serde(skip)]
    pub placement_count: usize,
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

/// Two-lane multiply-rotate hasher for [`PolyMesh::geometry_fingerprint`] (deterministic,
/// platform-independent, no dependency). Not cryptographic: it guards against accidental reuse
/// of a certificate after an edit, not against adversarially crafted collisions.
struct GeomHasher {
    a: u64,
    b: u64,
}

impl GeomHasher {
    fn new() -> Self {
        Self { a: 0x243F_6A88_85A3_08D3, b: 0x1319_8A2E_0370_7344 }
    }

    #[inline]
    fn word(&mut self, x: u64) {
        self.a = (self.a.rotate_left(23) ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.b = (self.b ^ x.rotate_left(31)).wrapping_mul(0xC2B2_AE3D_27D4_EB4F).rotate_left(29);
    }

    fn finish(self) -> u128 {
        let fmix = |mut k: u64| {
            k ^= k >> 33;
            k = k.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
            k ^= k >> 33;
            k = k.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
            k ^ (k >> 33)
        };
        let (a, b) = (fmix(self.a ^ self.b.rotate_left(17)), fmix(self.b ^ self.a));
        (u128::from(a) << 64) | u128::from(b)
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

    /// True if any face in this mesh uses smooth shading (`smooth_angle_deg.is_some()`).
    #[inline]
    #[must_use]
    pub fn has_any_smooth(&self) -> bool {
        let spans = self.smooth_spans();
        if spans.is_empty() {
            self.smooth_angle_deg.is_some()
        } else {
            spans.iter().any(|s| s.smooth_angle_deg.is_some())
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
        for v in &self.verts {
            h.word(v.x.to_bits());
            h.word(v.y.to_bits());
            h.word(v.z.to_bits());
        }
        h.word(self.faces.len() as u64);
        for f in &self.faces {
            h.word(f.verts.len() as u64 | 1 << 63);
            for &vi in &f.verts {
                h.word(vi as u64);
            }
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
        for f in &self.faces {
            total_corners += f.verts.len();
            face_offsets.push(total_corners);
        }

        let face_n: Vec<Vec3> = (0..nf).map(|fi| self.face_normal(fi)).collect();
        let any_degen = face_n.iter().any(|n| n.len_sq() <= 1e-18);

        let spans = self.smooth_spans();
        if !self.has_any_smooth() && !any_degen {
            let mut flat = Vec::with_capacity(total_corners);
            for (fi, f) in self.faces.iter().enumerate() {
                let n = face_n[fi];
                for _ in 0..f.verts.len() {
                    flat.push(n);
                }
            }
            return (flat, face_offsets);
        }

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
                let ct = ang.map(|deg| deg.clamp(0.0, 180.0).to_radians().cos());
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
                .map(|deg| deg.clamp(0.0, 180.0).to_radians().cos());
            let wt = self.weighted_normals;
            (
                vec![ct; nf],
                vec![wt; nf],
                vec![0usize; nf],
                wt && ct.is_some(),
                ct.is_some(),
            )
        };

        let raw_area: Vec<f64> = if any_weighted || any_degen {
            (0..nf).map(|fi| self.face_area(fi).max(1e-12)).collect()
        } else {
            vec![1.0; nf]
        };
        let is_bevel_face: Vec<bool> = if any_weighted {
            self.faces
                .iter()
                .map(|f| f.has_tag("bevel") || f.has_tag("bevel_corner"))
                .collect()
        } else {
            vec![false; nf]
        };

        // Group edge-connected coplanar faces (`dihedral < ~0.08°`) with matching bevel-ness and
        // smoothing span so boolean triangulation into uneven sliver triangles never skews planar
        // CAD shading normals.
        let (face_eff_n, face_eff_area): (Vec<Vec3>, Vec<f64>) =
            if any_weighted && any_smooth && nf > 0 {
                let adj = self.build_adjacency();
                let mut cid = vec![usize::MAX; nf];
                let mut c_area: Vec<f64> = Vec::new();
                let mut c_nrm: Vec<Vec3> = Vec::new();
                let mut queue: Vec<usize> = Vec::new();
                for seed in 0..nf {
                    if cid[seed] != usize::MAX {
                        continue;
                    }
                    let id = c_area.len();
                    cid[seed] = id;
                    let n_seed = face_n[seed];
                    if !face_weighted[seed]
                        || face_cos_thresh[seed].is_none()
                        || n_seed.len_sq() <= 1e-18
                    {
                        c_area.push(raw_area[seed]);
                        c_nrm.push(if n_seed.len_sq() <= 1e-18 {
                            Vec3::ZERO
                        } else {
                            n_seed
                        });
                        continue;
                    }
                    let bev_seed = is_bevel_face[seed];
                    let sid_seed = face_span_id[seed];
                    let mut sum_a = 0.0;
                    let mut sum_n = Vec3::ZERO;
                    queue.clear();
                    queue.push(seed);
                    while let Some(cur) = queue.pop() {
                        let a = raw_area[cur];
                        sum_a += a;
                        sum_n += face_n[cur] * a;
                        let verts = &self.faces[cur].verts;
                        let m = verts.len();
                        for i in 0..m {
                            let ek = edge_key(verts[i], verts[(i + 1) % m]);
                            if let Some(inc) = adj.edge_faces.get(&ek) {
                                for &nb in inc {
                                    if cid[nb] == usize::MAX
                                        && face_span_id[nb] == sid_seed
                                        && is_bevel_face[nb] == bev_seed
                                        && face_n[nb].len_sq() > 1e-18
                                        && n_seed.dot(face_n[nb]) >= 1.0 - 1e-6
                                    {
                                        cid[nb] = id;
                                        queue.push(nb);
                                    }
                                }
                            }
                        }
                    }
                    c_area.push(sum_a.max(1e-12));
                    c_nrm.push(if sum_n.len_sq() > 1e-18 {
                        sum_n.normalized()
                    } else {
                        n_seed
                    });
                }
                let eff_n = (0..nf).map(|fi| c_nrm[cid[fi]]).collect();
                let eff_a = (0..nf).map(|fi| c_area[cid[fi]]).collect();
                (eff_n, eff_a)
            } else {
                (face_n, raw_area.clone())
            };

        // Flat CSR vertex -> incident `(face_idx, global_corner_idx)` table (2 allocations vs V Vecs).
        let nv = self.verts.len();
        let mut v_ptr = vec![0u32; nv + 1];
        for f in &self.faces {
            for &vi in &f.verts {
                if vi < nv {
                    v_ptr[vi + 1] += 1;
                }
            }
        }
        for i in 0..nv {
            v_ptr[i + 1] += v_ptr[i];
        }
        let mut v_fill = v_ptr.clone();
        let mut v_inc: Vec<(u32, u32)> = vec![(0, 0); v_ptr[nv] as usize];
        for (fi, f) in self.faces.iter().enumerate() {
            let base = face_offsets[fi];
            for (ci, &vi) in f.verts.iter().enumerate() {
                if vi < nv {
                    let slot = v_fill[vi] as usize;
                    v_inc[slot] = (fi as u32, (base + ci) as u32);
                    v_fill[vi] += 1;
                }
            }
        }

        // Precompute `(area * opening_angle) * face_eff_n` once per corner instead of `valence` times!
        let mut corner_weighted_n = vec![Vec3::ZERO; total_corners];
        let mut fn_valid = vec![false; nf];
        for (fi, f) in self.faces.iter().enumerate() {
            let fn0 = face_eff_n[fi];
            if fn0.len_sq() <= 1e-18 {
                continue;
            }
            fn_valid[fi] = true;
            if face_cos_thresh[fi].is_some() {
                let base = face_offsets[fi];
                let k = f.verts.len();
                let w_base = if face_weighted[fi] {
                    face_eff_area[fi]
                } else {
                    1.0
                };
                for ci in 0..k {
                    let mut w = w_base;
                    if k >= 3 {
                        let p = self.verts[f.verts[ci]];
                        let prev = self.verts[f.verts[(ci + k - 1) % k]];
                        let next = self.verts[f.verts[(ci + 1) % k]];
                        let e1 = (prev - p).normalized();
                        let e2 = (next - p).normalized();
                        let ang = e1.dot(e2).clamp(-1.0, 1.0).acos().max(1e-4);
                        w *= ang;
                    }
                    corner_weighted_n[base + ci] = fn0 * w;
                }
            }
        }

        let incident_fallback = |vi: usize| -> Vec3 {
            let mut acc = Vec3::ZERO;
            if vi < nv {
                for &(nfi_u32, _) in &v_inc[v_ptr[vi] as usize..v_ptr[vi + 1] as usize] {
                    let nfi = nfi_u32 as usize;
                    if fn_valid[nfi] {
                        acc += face_eff_n[nfi] * raw_area[nfi];
                    }
                }
            }
            acc
        };

        let mut flat = Vec::with_capacity(total_corners);
        for (fi, f) in self.faces.iter().enumerate() {
            let fn0 = face_eff_n[fi];
            let fn0_valid = fn_valid[fi];
            let ct_opt = face_cos_thresh[fi];
            let wt_here = face_weighted[fi];
            let sid_here = face_span_id[fi];
            for &vi in &f.verts {
                let mut acc = Vec3::ZERO;
                if let Some(ct) = ct_opt {
                    let thresh = ct - 1e-6;
                    if fn0_valid && vi < nv {
                        let inc = &v_inc[v_ptr[vi] as usize..v_ptr[vi + 1] as usize];
                        let (mut max_primary_area, mut max_any_area) = (0.0f64, 0.0f64);
                        if wt_here {
                            for &(nfi_u32, _) in inc {
                                let nfi = nfi_u32 as usize;
                                if fn_valid[nfi]
                                    && (!has_spans || face_span_id[nfi] == sid_here)
                                    && fn0.dot(face_eff_n[nfi]) >= thresh
                                {
                                    let a = face_eff_area[nfi];
                                    max_any_area = max_any_area.max(a);
                                    if !is_bevel_face[nfi] {
                                        max_primary_area = max_primary_area.max(a);
                                    }
                                }
                            }
                        }
                        for &(nfi_u32, ngci_u32) in inc {
                            let nfi = nfi_u32 as usize;
                            if fn_valid[nfi]
                                && (!has_spans || face_span_id[nfi] == sid_here)
                                && fn0.dot(face_eff_n[nfi]) >= thresh
                            {
                                if wt_here {
                                    // G1 fillet-rail & dominant CAD plane normal locking:
                                    // Primary (non-bevel) CAD planes never absorb chord error from
                                    // `bevel` strips or micro-chamfers >= 16x smaller in coplanar area,
                                    // while adjacent fillet rail corners snap cleanly to the primary plane.
                                    if max_primary_area > 0.0 {
                                        if is_bevel_face[nfi]
                                            || face_eff_area[nfi] * 16.0 < max_primary_area
                                        {
                                            continue;
                                        }
                                    } else if face_eff_area[nfi] * 16.0 < max_any_area {
                                        continue;
                                    }
                                }
                                acc += corner_weighted_n[ngci_u32 as usize];
                            }
                        }
                    }
                } else if fn0_valid {
                    acc = fn0;
                }

                let n = if acc.len_sq() > 1e-18 {
                    acc.normalized()
                } else if fn0_valid {
                    fn0.normalized()
                } else {
                    // Degenerate/collinear sliver face: inherit unit normal from incident valid faces
                    let fb = incident_fallback(vi);
                    if fb.len_sq() > 1e-18 {
                        fb.normalized()
                    } else {
                        let mut face_fb = Vec3::ZERO;
                        for &ovi in &f.verts {
                            face_fb += incident_fallback(ovi);
                        }
                        if face_fb.len_sq() > 1e-18 {
                            face_fb.normalized()
                        } else {
                            Vec3::Z
                        }
                    }
                };
                flat.push(n);
            }
        }
        (flat, face_offsets)
    }

    /// Compute per-face-corner shading normals respecting `smooth_angle_deg` and `weighted_normals`.
    /// When `smooth_angle_deg` is `None`, returns flat face normals with guaranteed unit-length
    /// fallback from incident non-degenerate faces on collinear/micro-sliver faces.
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
            let normal = self.face_normal(fi);
            let split02_ok = (v1 - v0).cross(v2 - v0).dot(normal) >= 0.0
                && (v2 - v0).cross(v3 - v0).dot(normal) >= 0.0;
            let split13_ok = (v2 - v1).cross(v3 - v1).dot(normal) >= 0.0
                && (v3 - v1).cross(v0 - v1).dot(normal) >= 0.0;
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
        let mut pts2d: SmallVec<[(f64, f64); 16]> = SmallVec::with_capacity(n);
        for &vi in fv {
            let d = self.verts[vi] - origin;
            pts2d.push((d.dot(u_axis), d.dot(v_axis)));
        }
        let mut poly: SmallVec<[usize; 16]> = (0..n).collect();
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
                let mut any_inside = false;
                for &cj in &poly[..m] {
                    let vj = fv[cj];
                    if vj == v_prev || vj == v_curr || vj == v_next {
                        continue;
                    }
                    if point_in_tri_2d(pts2d[cj], a, b, c) {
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

    /// Origin-shifted Newell's method for translation-invariant, robust polygon normal.
    pub fn face_normal(&self, fi: usize) -> Vec3 {
        let fv = &self.faces[fi].verts;
        let n = fv.len();
        if n < 3 {
            return Vec3::ZERO;
        }
        let origin = self.verts[fv[0]];
        if n == 3 {
            let e1 = self.verts[fv[1]] - origin;
            let e2 = self.verts[fv[2]] - origin;
            return e1.cross(e2).normalized();
        }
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
            let normal = self.face_normal(fi);
            let split02_ok = (v1 - v0).cross(v2 - v0).dot(normal) >= 0.0
                && (v2 - v0).cross(v3 - v0).dot(normal) >= 0.0;
            let split13_ok = (v2 - v1).cross(v3 - v1).dot(normal) >= 0.0
                && (v3 - v1).cross(v0 - v1).dot(normal) >= 0.0;
            let use_02 = match (split02_ok, split13_ok) {
                (true, false) => true,
                (false, true) => false,
                _ => (v0 - v2).len_sq() <= (v1 - v3).len_sq(),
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

        // General ear-clipping projected onto face normal plane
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

        let proj = |vi: usize| -> (f64, f64) {
            let d = self.verts[vi] - origin;
            (d.dot(u_axis), d.dot(v_axis))
        };

        let mut poly: Vec<usize> = fv.iter().copied().collect();
        let mut guard = poly.len() * poly.len() + 10;
        while poly.len() > 3 && guard > 0 {
            guard -= 1;
            let m = poly.len();
            let mut clipped = false;
            for i in 0..m {
                let prev = poly[(i + m - 1) % m];
                let curr = poly[i];
                let next = poly[(i + 1) % m];
                let a = proj(prev);
                let b = proj(curr);
                let c = proj(next);
                let cross = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
                if cross <= 1e-12 {
                    continue;
                }
                let mut any_inside = false;
                for &vj in &poly[..m] {
                    if vj == prev || vj == curr || vj == next {
                        continue;
                    }
                    if point_in_tri_2d(proj(vj), a, b, c) {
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
                // Fallback fan if polygon is slightly non-planar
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
        let had_mf = self.manifold_certified();
        for v in &mut self.verts {
            *v += delta;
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
        if had_mf && self.verts.iter().all(|v| v.is_finite()) {
            self.add_certificates(false, true);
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
        for fi in 0..self.faces.len() {
            for [a, b, c] in self.triangulate_face(fi) {
                let va = self.verts[a] - origin;
                let vb = self.verts[b] - origin;
                let vc = self.verts[c] - origin;
                vol6 += va.dot(vb.cross(vc));
            }
        }
        vol6 / 6.0
    }

    pub fn ensure_outward_winding(&mut self) -> bool {
        if self.signed_volume() < 0.0 {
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
        let mut clean_faces: Vec<Face> = Vec::with_capacity(self.faces.len());
        for mut f in self.faces.drain(..) {
            let has_uvs = f.uvs.len() == f.verts.len();
            let has_colors = f.colors.len() == f.verts.len();
            let mut dedup: SmallVec<[usize; 4]> = SmallVec::new();
            let mut dedup_uvs: Vec<[f32; 2]> = Vec::with_capacity(f.uvs.len());
            let mut dedup_colors: Vec<[f32; 4]> = Vec::with_capacity(f.colors.len());
            for (idx, &vi) in f.verts.iter().enumerate() {
                let nvi = remap[vi];
                if dedup.last().copied() != Some(nvi) {
                    dedup.push(nvi);
                    if has_uvs {
                        dedup_uvs.push(f.uvs[idx]);
                    }
                    if has_colors {
                        dedup_colors.push(f.colors[idx]);
                    }
                }
            }
            if dedup.len() > 1 && dedup.first() == dedup.last() {
                dedup.pop();
                if has_uvs {
                    dedup_uvs.pop();
                }
                if has_colors {
                    dedup_colors.pop();
                }
            }
            if dedup.len() < 3 {
                continue;
            }
            f.verts = dedup;
            if has_uvs {
                f.uvs = dedup_uvs;
            }
            if has_colors {
                f.colors = dedup_colors;
            }
            let v0 = self.verts[f.verts[0]];
            let mut area2 = Vec3::ZERO;
            for k in 1..(f.verts.len() - 1) {
                area2 += (self.verts[f.verts[k]] - v0).cross(self.verts[f.verts[k + 1]] - v0);
            }
            if area2.len_sq() > 1e-24 {
                clean_faces.push(f);
            }
        }
        self.faces = clean_faces;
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

    pub fn tag_histogram(&self) -> BTreeMap<String, usize> {
        // Faces mostly share a handful of interned tag strings: count by string pointer in a short
        // list first, then merge equal strings held by different allocations by name. Past the
        // list's size the remaining tags are counted by name directly.
        const PTR_SLOTS: usize = 32;
        let mut by_ptr: Vec<(&str, usize)> = Vec::new();
        let mut by_name: BTreeMap<&str, usize> = BTreeMap::new();
        for f in &self.faces {
            for t in &f.tags {
                let s = t.as_str();
                if let Some((_, c)) = by_ptr.iter_mut().find(|(k, _)| std::ptr::eq(*k, s)) {
                    *c += 1;
                } else if by_ptr.len() < PTR_SLOTS {
                    by_ptr.push((s, 1));
                } else {
                    *by_name.entry(s).or_insert(0) += 1;
                }
            }
        }
        for (s, c) in by_ptr {
            *by_name.entry(s).or_insert(0) += c;
        }
        by_name.into_iter().map(|(t, c)| (t.to_string(), c)).collect()
    }
}

struct WeldRemap {
    verts: Vec<Vec3>,
    remap: Vec<usize>,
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

fn weld_remap(verts: &[Vec3], tol: f64) -> WeldRemap {
    let nv = verts.len();
    let tol_sq = tol * tol;
    // Inline `x` into sort key so 99% of sort comparisons avoid indirect `verts[idx]` cache misses.
    let mut order: Vec<(f64, u32)> = verts
        .iter()
        .enumerate()
        .map(|(i, v)| (v.x, i as u32))
        .collect();
    order.sort_unstable_by(|&(ax, ai), &(bx, bi)| {
        ax.total_cmp(&bx).then_with(|| {
            let va = verts[ai as usize];
            let vb = verts[bi as usize];
            va.y.total_cmp(&vb.y)
                .then_with(|| va.z.total_cmp(&vb.z))
                .then_with(|| ai.cmp(&bi))
        })
    });

    let mut remap: Vec<usize> = vec![0; nv];
    let mut new_verts: Vec<Vec3> = Vec::with_capacity(nv);
    let mut index: Option<WeldIndex> = None;
    let mut may_index = true;
    #[cfg(test)]
    let mut index_attempts = 0;
    #[cfg(test)]
    let mut indexed_at = None;
    for &(_, orig_u32) in &order {
        let orig_i = orig_u32 as usize;
        let p = verts[orig_i];
        let mut found = None;
        if let Some(index) = &index {
            found = index.find(p, &new_verts, tol, tol_sq);
        } else {
            let start = new_verts.len();
            let mut k = start;
            while k > 0 {
                k -= 1;
                let q = new_verts[k];
                if p.x - q.x > tol {
                    break;
                }
                if (p - q).len_sq() <= tol_sq {
                    found = Some(k);
                    break;
                }
            }
            if found.is_none() && may_index && start - k >= WELD_SCAN_WINDOW {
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
mod weld_tests;
