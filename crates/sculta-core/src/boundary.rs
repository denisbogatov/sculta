//! Read open borders without welding vertices or triangulating the mesh.
//! As in repair_mesh, the cap traverses each boundary edge opposite its wall.

use crate::mesh::EdgeAdjacency;
use std::collections::BTreeMap;

/// Undirected edges numbered by first use in the original face loops.
/// Each corner maps to the outgoing edge, including the closing edge.
/// Owner indices follow face order, even on non-manifold input.
#[derive(Debug, PartialEq, Eq)]
pub struct PolygonEdges {
    pub edges: Vec<[usize; 2]>,
    pub corner_edges: Vec<usize>,
    pub owners: Vec<Vec<usize>>,
    pub neighbors: std::collections::HashMap<usize, Vec<usize>>,
}

/// Per-face half-open slices into a shared list of neighboring faces.
/// One face may occur on more than one edge. A fan of k faces needs
/// at most 2k slices, even when every face can reach every other one.
pub struct FaceLinks {
    pub faces: Vec<usize>,
    pub ranges: Vec<Vec<[usize; 2]>>,
}

impl PolygonEdges {
    /// Keep edges within each label and omit the querying face itself.
    pub fn face_links(&self, labels: &[u32]) -> Result<FaceLinks, String> {
        let mut links = FaceLinks {
            faces: Vec::new(),
            ranges: vec![Vec::new(); labels.len()],
        };
        let mut fan = Vec::new();
        for row in &self.owners {
            if row.iter().any(|&face| face >= labels.len()) {
                return Err("missing face label".into());
            }
            if row.len() < 2 {
                continue;
            }
            fan.clear();
            fan.extend_from_slice(row);
            fan.sort_unstable_by_key(|&face| (labels[face], face));
            fan.dedup();
            for group in fan.chunk_by(|&a, &b| labels[a] == labels[b]) {
                if group.len() < 2 {
                    continue;
                }
                let start = links.faces.len();
                links.faces.extend_from_slice(group);
                let end = links.faces.len();
                for (offset, &face) in group.iter().enumerate() {
                    let pivot = start + offset;
                    if pivot > start {
                        links.ranges[face].push([start, pivot]);
                    }
                    if pivot + 1 < end {
                        links.ranges[face].push([pivot + 1, end]);
                    }
                }
            }
        }
        Ok(links)
    }
}

/// Index authoring polygons without welding or introducing diagonals.
/// Sparse labels are allowed. The map's values follow first edge use,
/// not angular order. This does not certify a manifold surface.
///
/// ```
/// use sculta_core::boundary::polygon_edges;
/// let topo = polygon_edges([&[4,9,2,7][..], &[2,9,6]]).unwrap();
/// assert_eq!(topo.edges[1], [2,9]);
/// assert_eq!(topo.corner_edges, [0,1,2,3,1,4,5]);
/// assert_eq!(topo.owners[1], [0,1]);
/// assert_eq!(topo.neighbors[&9], [4,2,6]);
/// assert!(polygon_edges([&[0,1,1][..]]).is_err());
/// ```
pub fn polygon_edges<'a>(
    faces: impl IntoIterator<Item = &'a [usize]>,
) -> Result<PolygonEdges, String> {
    use std::collections::HashMap;
    let mut corner_edges = Vec::new();
    let mut owners = Vec::<Vec<usize>>::new();
    let mut neighbors = HashMap::<usize, Vec<usize>>::new();
    let edges = ordered_pairs(faces, |i, id, [u, v]| {
        if id == owners.len() {
            owners.push(Vec::new());
            neighbors.entry(u).or_default().push(v);
            neighbors.entry(v).or_default().push(u);
        }
        owners[id].push(i);
        corner_edges.push(id);
    })?;
    Ok(PolygonEdges {
        edges,
        corner_edges,
        owners,
        neighbors,
    })
}

pub(crate) fn ordered_pairs<'a>(
    faces: impl IntoIterator<Item = &'a [usize]>,
    mut visit: impl FnMut(usize, usize, [usize; 2]),
) -> Result<Vec<[usize; 2]>, String> {
    let mut ids = std::collections::HashMap::new();
    let mut edges = Vec::new();
    for (i, row) in faces.into_iter().enumerate() {
        if row.len() < 3 {
            return Err("edges: incomplete face".into());
        }
        for (u, v) in sides(row) {
            if u == v {
                return Err("edges: repeated adjacent vertex".into());
            }
            let pair = crate::mesh::edge_key(u, v);
            let id = *ids.entry(pair).or_insert_with(|| {
                edges.push([pair.0, pair.1]);
                edges.len() - 1
            });
            visit(i, id, edges[id]);
        }
    }
    Ok(edges)
}

pub(crate) fn sides<T: Copy>(row: &[T]) -> impl Iterator<Item = (T, T)> + '_ {
    row.iter().copied().zip(row.iter().copied().cycle().skip(1))
}

/// A diagnostic sample of an indexed open edge, in face traversal order.
pub struct BoundarySample {
    pub endpoints: [usize; 2],
    pub length: f64,
    pub midpoint: [f64; 3],
    pub covered: bool,
}

/// Results are read-only. Complete geometric coverage does not weld edges.
pub struct BoundaryCoverage {
    pub length: f64,
    pub samples: Option<Vec<BoundarySample>>,
}

/// Measure coverage by oppositely directed, collinear boundary intervals.
/// Longer edges can be covered by multiple shorter segments. Above the
/// supplied limit, report total length without the quadratic pairing pass.
///
/// ```
/// use sculta_core::boundary::boundary_coverage;
/// let p=[[0.,0.,0.],[2.,0.,0.],[0.,1.,0.],[2.,0.,0.],[1.,0.,0.],[0.,0.,0.],[0.,-1.,0.]];
/// let f:&[&[usize]]=&[&[0,1,2],&[3,4,5,6]];
/// let c=boundary_coverage(&p,f,1e-6,64).unwrap();
/// assert_eq!(c.samples.unwrap().iter().filter(|s|s.covered).count(),3);
/// ```
pub fn boundary_coverage(
    points: &[[f64; 3]],
    faces: &[&[usize]],
    tolerance: f64,
    limit: usize,
) -> Result<BoundaryCoverage, String> {
    use crate::math::Vec3;
    if tolerance < 0.
        || !tolerance.is_finite()
        || faces
            .iter()
            .any(|f| f.len() < 3 || f.iter().any(|&i| i >= points.len()))
    {
        return Err("invalid boundary samples".into());
    }
    let adjacency = crate::mesh::EdgeAdjacency::from_loops(faces.iter().copied());
    let mut length = 0.;
    let count = adjacency
        .edge_faces
        .values()
        .filter(|f| f.len() == 1)
        .count();
    let mut spans = Vec::with_capacity(if count > limit { 0 } else { count });
    for &face in faces {
        for (u, v) in sides(face) {
            if u == v {
                return Err("collapsed edge".into());
            }
            if adjacency.edge_faces[&crate::mesh::edge_key(u, v)].len() != 1 {
                continue;
            }
            let p = Vec3::from_array(points[u]);
            let q = Vec3::from_array(points[v]);
            let span = q - p;
            let size = span.len();
            length += size;
            if !length.is_finite() {
                return Err("nonfinite boundary length".into());
            }
            if count <= limit {
                spans.push(([u, v], p, q, span / size.max(1e-15), size));
            }
        }
    }
    if count > limit {
        return Ok(BoundaryCoverage {
            length,
            samples: None,
        });
    }
    let mut samples = Vec::with_capacity(count);
    let mut intervals = Vec::new();
    for &(endpoints, p, _, axis, size) in &spans {
        intervals.clear();
        for &(_, start, end, other, _) in &spans {
            if other.dot(axis) >= -0.99999 {
                continue;
            }
            let a = start - p;
            let b = end - p;
            let hi = a.dot(axis);
            let lo = b.dot(axis);
            if (a - axis * hi).len() <= tolerance && (b - axis * lo).len() <= tolerance {
                intervals.push((lo, hi));
            }
        }
        intervals.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        let mut stop = 0f64;
        for &(lo, hi) in &intervals {
            if lo > stop + tolerance {
                break;
            }
            stop = stop.max(hi);
        }
        samples.push(BoundarySample {
            endpoints,
            length: size,
            midpoint: (p + axis * size / 2.).to_array(),
            covered: size > tolerance && stop >= size - tolerance,
        });
    }
    Ok(BoundaryCoverage {
        length,
        samples: Some(samples),
    })
}

/// Validate an indexed solid for replay. This checks local polygons,
/// edge incidence, connected fans and net volume, not self-intersections.
pub fn check_solid(mesh: &crate::mesh::PolyMesh, minimum_area_vector: f64) -> Result<(), String> {
    let points = &mesh.verts;
    if points.is_empty()
        || mesh.faces.is_empty()
        || points.iter().any(|v| !v.is_finite())
        || !minimum_area_vector.is_finite()
        || minimum_area_vector <= 0.
    {
        return Err("Invalid solid geometry".into());
    }
    let mut seen = std::collections::HashSet::new();
    for face in &mesh.faces {
        seen.clear();
        let row = &face.verts;
        if row.len() < 3 || row.iter().any(|&v| v >= points.len() || !seen.insert(v)) {
            return Err("Collapsed polygon".into());
        }
        let area = crate::math::Vec3::from_array(polygon_vector(
            row.iter().map(|&i| points[i].to_array()),
            true,
        ))
        .len();
        if !area.is_finite() || area < minimum_area_vector {
            return Err("Zero-area polygon".into());
        }
    }
    let report = mesh.build_adjacency().surface_report()?;
    for (name, total) in [
        ("boundary edges", report.boundary_edges),
        ("overused edges", report.overused_edges),
        ("inconsistent edges", report.inconsistent_edges),
        ("disconnected fans", report.disconnected_fans.len()),
    ] {
        if total != 0 {
            return Err(format!("{name}: {total}"));
        }
    }
    let volume = mesh.signed_volume();
    if !volume.is_finite() || volume <= 0. {
        return Err("Inverted or flat solid".into());
    }
    Ok(())
}

/// Index parent corners for diagonal splits without relying on planarity.
/// This subset relation differs from an exact directed face match: one
/// polygon may donate to several children.
#[derive(Default)]
pub struct SubfaceIndex {
    positions: std::collections::HashMap<usize, BTreeMap<usize, usize>>,
}

impl SubfaceIndex {
    /// Source IDs are the zero-based positions in this iterator.
    pub fn new<'a>(faces: impl IntoIterator<Item = &'a [usize]>) -> Result<Self, String> {
        let mut index = Self::default();
        for (i, row) in faces.into_iter().enumerate() {
            if row.len() < 3 {
                return Err("incomplete polygon".into());
            }
            for (slot, &v) in row.iter().enumerate() {
                if index
                    .positions
                    .entry(v)
                    .or_default()
                    .insert(i, slot)
                    .is_some()
                {
                    return Err("repeated parent corner".into());
                }
            }
        }
        Ok(index)
    }

    /// Look up a renumbered child using a target-to-source vertex map.
    /// A newly inserted corner has no direct donor.
    pub fn locate_mapped(
        &self,
        child: &[usize],
        source: &std::collections::HashMap<usize, usize>,
    ) -> Option<(usize, Vec<usize>)> {
        let vertices = child
            .iter()
            .map(|id| source.get(id).copied())
            .collect::<Option<Vec<_>>>()?;
        self.locate(&vertices)
    }

    /// Return the unique parent and its local corners in child order.
    /// Require a single containing polygon even before checking winding.
    ///
    /// ```
    /// use sculta_core::boundary::SubfaceIndex;
    /// let index=SubfaceIndex::new([&[5,7,9,2][..],&[7,5,8]]).unwrap();
    /// assert_eq!(index.locate(&[9,5,7]),Some((0,vec![2,0,1])));
    /// assert_eq!(index.locate_mapped(&[0,1,3],&[(0,9),(1,5),(3,7)].into()),Some((0,vec![2,0,1])));
    /// assert_eq!(index.locate(&[9,7,5]),None);
    /// assert_eq!(index.locate(&[9,5,8]),None);
    /// ```
    pub fn locate(&self, child: &[usize]) -> Option<(usize, Vec<usize>)> {
        if child.len() < 3 {
            return None;
        }
        let candidates = self.positions.get(child.first()?)?;
        let mut parents = candidates.keys().filter(|&&id| {
            child
                .iter()
                .all(|v| self.positions.get(v).is_some_and(|r| r.contains_key(&id)))
        });
        let &parent = parents.next()?;
        if parents.next().is_some() {
            return None;
        }
        let indices = child
            .iter()
            .map(|v| self.positions[v][&parent])
            .collect::<Vec<_>>();
        (sides(&indices).filter(|(x, y)| x >= y).count() == 1).then_some((parent, indices))
    }
}

/// None requests the entire domain. Explicit picks are deduplicated in
/// caller order. Edge endpoints may be supplied in either direction.
pub enum ComponentQuery<'a> {
    Vertices(Option<&'a [usize]>),
    Edges(Option<&'a [[usize; 2]]>),
    Faces(Option<&'a [usize]>),
}

/// Index within the requested domain. For an edge, use the returned edge table.
pub struct ComponentCenter {
    pub index: usize,
    pub normalized: [f64; 3],
}

impl crate::mesh::PolyMesh {
    /// Select by component center in the closed normalized object bounds.
    /// A flat axis maps to zero. A polygon center is the mean of its vertices.
    /// No implicit triangulation or changes to the mesh.
    ///
    /// ```
    /// use sculta_core::{primitives::make_box,boundary::ComponentQuery};
    /// let mesh=make_box(2.,2.,2.,1);
    /// let filter=[[0.;3],[1.;3]];
    /// let (edges,rows)=mesh.component_centers(ComponentQuery::Edges(Some(&[[1,0],[0,1]])),filter).unwrap();
    /// assert_eq!(rows.len(),1);
    /// assert_eq!(edges.edges[rows[0].index],[0,1]);
    /// assert_eq!(rows[0].normalized.iter().filter(|&&c|c==0.5).count(),1);
    /// assert!(mesh.component_centers(ComponentQuery::Vertices(Some(&[0,8])),filter).is_err());
    /// ```
    pub fn component_centers(
        &self,
        query: ComponentQuery<'_>,
        bounds: [[f64; 3]; 2],
    ) -> Result<(PolygonEdges, Vec<ComponentCenter>), String> {
        use std::collections::{HashMap, HashSet};
        let [lo, hi] = bounds;
        if !(0..3).all(|k| 0. <= lo[k] && lo[k] <= hi[k] && hi[k] <= 1.) {
            return Err("components: invalid normalized bounds".into());
        }
        if self.verts.is_empty()
            || self.verts.iter().any(|p| !p.is_finite())
            || self
                .faces
                .iter()
                .any(|f| f.verts.iter().any(|&v| v >= self.verts.len()))
        {
            return Err("components: invalid mesh".into());
        }
        let edges = polygon_edges(self.faces.iter().map(|f| f.verts.as_slice()))?;
        let aabb = self.aabb();
        let size = aabb.size().to_array();
        let min = aabb.min.to_array();
        if size.iter().any(|s| !s.is_finite()) {
            return Err("components: unrepresentable extent".into());
        }
        let mut rows = Vec::new();
        let mut emit = |index, center: crate::math::Vec3| -> Result<(), String> {
            let c = center.to_array();
            if !center.is_finite() {
                return Err("components: unrepresentable center".into());
            }
            let normalized = std::array::from_fn(|k| {
                if size[k] == 0. {
                    0.
                } else {
                    ((c[k] - min[k]) / size[k]).clamp(0., 1.)
                }
            });
            if (0..3).all(|k| lo[k] <= normalized[k] && normalized[k] <= hi[k]) {
                rows.push(ComponentCenter { index, normalized });
            }
            Ok(())
        };
        let mut seen = HashSet::new();
        let count = match query {
            ComponentQuery::Vertices(_) => self.verts.len(),
            ComponentQuery::Edges(_) => edges.edges.len(),
            ComponentQuery::Faces(_) => self.faces.len(),
        };
        let mut visit = |i: usize| -> Result<(), String> {
            if i >= count {
                return Err("components: absent index".into());
            }
            let center = match query {
                ComponentQuery::Vertices(_) => self.verts[i],
                ComponentQuery::Faces(_) => self.face_centroid(i),
                ComponentQuery::Edges(_) => {
                    let [a, b] = edges.edges[i];
                    self.verts[a].lerp(self.verts[b], 0.5)
                }
            };
            emit(i, center)
        };
        match query {
            ComponentQuery::Vertices(Some(ids)) | ComponentQuery::Faces(Some(ids)) => {
                for &id in ids {
                    if seen.insert(id) {
                        visit(id)?;
                    }
                }
            }
            ComponentQuery::Edges(Some(ids)) => {
                let lookup: HashMap<_, _> = edges
                    .edges
                    .iter()
                    .enumerate()
                    .map(|(i, &e)| (e, i))
                    .collect();
                for &[a, b] in ids {
                    let id = *lookup
                        .get(&[a.min(b), a.max(b)])
                        .ok_or("components: absent edge")?;
                    if seen.insert(id) {
                        visit(id)?;
                    }
                }
            }
            _ => {
                for i in 0..count {
                    visit(i)?;
                }
            }
        }
        Ok((edges, rows))
    }
}

/// A face-local field on explicit triangles. Each triangle indexes the
/// supplied loop, allowing adjacent polygons to carry different corner data.
pub struct CornerField {
    points: Vec<crate::math::Vec3>,
    values: Vec<Vec<f64>>,
    triangles: Vec<[usize; 3]>,
    center: crate::math::Vec3,
    normal: crate::math::Vec3,
    radius: f64,
}

/// Distinguish an uncovered face from two possible sources on a seam.
#[derive(Debug, PartialEq)]
pub enum FieldMatch {
    Missing,
    Ambiguous,
    Unique {
        source: usize,
        coplanar: bool,
        values: Vec<Vec<f64>>,
    },
}

impl CornerField {
    fn geometry(
        points: &[crate::math::Vec3],
    ) -> Result<(crate::math::Vec3, crate::math::Vec3, f64), String> {
        if points.len() < 3 || points.iter().any(|p| !p.is_finite()) {
            return Err("invalid polygon positions".into());
        }
        let mut mesh = crate::mesh::PolyMesh::new();
        mesh.verts = points.to_vec();
        mesh.add_face((0..points.len()).collect::<Vec<_>>(), 0, None);
        Ok((
            mesh.face_centroid(0),
            mesh.face_normal(0),
            mesh.face_area(0),
        ))
    }

    /// The caller specifies the triangle order. An empty list permits
    /// only translation and exact corner correspondence.
    pub fn new(
        points: Vec<crate::math::Vec3>,
        values: Vec<Vec<f64>>,
        triangles: Vec<[usize; 3]>,
    ) -> Result<Self, String> {
        let (center, normal, _) = Self::geometry(&points)?;
        if values.len() != points.len()
            || values[0].is_empty()
            || values
                .iter()
                .any(|v| v.len() != values[0].len() || v.iter().any(|x| !x.is_finite()))
            || (!triangles.is_empty() && triangles.len() != points.len() - 2)
            || triangles.iter().flatten().any(|&i| i >= points.len())
        {
            return Err("invalid corner field".into());
        }
        let radius = points
            .iter()
            .map(|&p| (p - center).len())
            .fold(0., f64::max);
        Ok(Self {
            points,
            values,
            triangles,
            center,
            normal,
            radius,
        })
    }

    fn close(d: crate::math::Vec3, eps: f64) -> bool {
        d.to_array().iter().all(|v| v.abs() <= eps)
    }

    /// Find a cyclic shift under translation without reversing winding.
    pub fn translated_start(
        source: &[crate::math::Vec3],
        target: &[crate::math::Vec3],
        eps: f64,
    ) -> Option<usize> {
        if !eps.is_finite() || eps < 0. || source.len() != target.len() || source.len() < 3 {
            return None;
        }
        let mean = |row: &[crate::math::Vec3]| {
            row.iter().fold(crate::math::Vec3::ZERO, |a, &b| a + b) / (row.len() as f64)
        };
        let shift = mean(source) - mean(target);
        let delta = |i: usize, j: usize| target[i] + shift - source[j];
        let first = (0..source.len())
            .min_by(|&a, &b| delta(0, a).len_sq().total_cmp(&delta(0, b).len_sq()))?;
        (0..target.len())
            .all(|i| Self::close(delta(i, (i + first) % source.len()), eps))
            .then_some(first)
    }

    /// Orthogonal, unclamped interpolation. A small negative weight may be
    /// permitted at a boundary. Never extend the chart across a missing face.
    pub fn sample(
        &self,
        points: &[crate::math::Vec3],
        eps: f64,
        margin: f64,
    ) -> Option<Vec<Vec<f64>>> {
        if !eps.is_finite()
            || eps < 0.
            || !margin.is_finite()
            || margin < 0.
            || points.iter().any(|p| !p.is_finite())
        {
            return None;
        }
        if let Some(i) = Self::translated_start(&self.points, points, eps) {
            return Some(
                self.values
                    .iter()
                    .cycle()
                    .skip(i)
                    .take(points.len())
                    .cloned()
                    .collect(),
            );
        }
        points
            .iter()
            .map(|&p| {
                let mut hits = self
                    .points
                    .iter()
                    .enumerate()
                    .filter(|&(_, &q)| Self::close(q - p, eps));
                if let (Some((i, _)), None) = (hits.next(), hits.next()) {
                    return Some(self.values[i].clone());
                }
                for &tri in &self.triangles {
                    let [a, b, c] = tri.map(|k| self.points[k]);
                    let normal = (b - a).cross(c - a);
                    let d = normal.len_sq();
                    if d < 1e-28 || !d.is_finite() {
                        continue;
                    }
                    let v = (p - a).cross(c - a).dot(normal) / d;
                    let w = (b - a).cross(p - a).dot(normal) / d;
                    let weights = [1. - (v + w), v, w];
                    if weights.iter().all(|&x| x.is_finite() && x >= -margin) {
                        let [x, y, z] = tri.map(|k| &self.values[k]);
                        return Some(
                            (0..x.len())
                                .map(|i| weights[0] * x[i] + v * y[i] + w * z[i])
                                .collect(),
                        );
                    }
                }
                None
            })
            .collect()
    }

    /// Select the closest compatible chart for the entire target loop.
    /// Equidistant sources remain ambiguous even when their values agree.
    ///
    /// ```
    /// use sculta_core::{boundary::{CornerField,FieldMatch},math::Vec3};
    /// let tri=vec![Vec3::ZERO,Vec3::X,Vec3::Y];
    /// let field=|| CornerField::new(tri.clone(),vec![vec![0.],vec![1.],vec![0.]],vec![[0,1,2]]).unwrap();
    /// let target=[Vec3::ZERO,Vec3::X*0.25,Vec3::Y];
    /// assert_eq!(field().sample(&target,1e-8,0.).unwrap()[1],[0.25]);
    /// assert_eq!(CornerField::resolve(&[field(),field()],&target,1e-8,0.,0.999,0.).unwrap(),FieldMatch::Ambiguous);
    /// ```
    pub fn resolve(
        sources: &[Self],
        target: &[crate::math::Vec3],
        eps: f64,
        margin: f64,
        cos_min: f64,
        radius_sq_slack: f64,
    ) -> Result<FieldMatch, String> {
        if ![eps, margin, cos_min, radius_sq_slack]
            .iter()
            .all(|x| x.is_finite())
            || eps < 0.
            || margin < 0.
            || !(-1.0..=1.0).contains(&cos_min)
            || radius_sq_slack < 0.
        {
            return Err("invalid projection tolerances".into());
        }
        let (center, normal, area) = Self::geometry(target)?;
        if area < 5e-15 {
            return Ok(FieldMatch::Missing);
        }
        let mut nearby = Vec::new();
        for (i, s) in sources.iter().enumerate() {
            let delta = center - s.center;
            let dist = delta.dot(s.normal).abs();
            if normal.dot(s.normal) > cos_min
                && dist <= s.radius + eps
                && delta.len_sq() <= s.radius * s.radius + dist * dist + radius_sq_slack
            {
                nearby.push((dist, i));
            }
        }
        nearby.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut result = FieldMatch::Missing;
        let mut limit = f64::INFINITY;
        for (dist, i) in nearby {
            if dist > limit {
                break;
            }
            let s = &sources[i];
            if let Some(values) = s.sample(target, eps, margin) {
                if result != FieldMatch::Missing {
                    return Ok(FieldMatch::Ambiguous);
                }
                let coplanar = target
                    .iter()
                    .all(|&p| (p - s.center).dot(s.normal).abs() <= eps);
                result = FieldMatch::Unique {
                    source: i,
                    coplanar,
                    values,
                };
                limit = dist + eps;
            }
        }
        Ok(result)
    }
}

/// A partial one-to-one map between the dense indices of two revisions.
/// Only explicit survivors carry persistent IDs. Selection mappings and
/// survivor mappings may differ (e.g. selecting a newly extruded cap).
pub struct ComponentRemap {
    sources: Vec<Option<usize>>,
    targets: std::collections::HashMap<usize, usize>,
    before: usize,
}

impl ComponentRemap {
    /// Each pair is (target index, source index).
    pub fn new(before: usize, after: usize, retained: &[(usize, usize)]) -> Result<Self, String> {
        let mut sources = vec![None; after];
        let mut targets = std::collections::HashMap::new();
        for &(j, i) in retained {
            if sources
                .get_mut(j)
                .ok_or("invalid target index")?
                .replace(i)
                .is_some()
                || i >= before
                || targets.insert(i, j).is_some()
            {
                return Err("ambiguous component mapping".into());
            }
        }
        Ok(Self {
            sources,
            targets,
            before,
        })
    }

    /// Keep surviving picks in input order. Unknown input IDs are errors,
    /// while deleted components are omitted.
    pub fn picks(&self, ids: &[usize]) -> Result<Vec<usize>, String> {
        let mut out = Vec::new();
        for &i in ids {
            if i >= self.before {
                return Err("invalid source selection".into());
            }
            if let Some(&j) = self.targets.get(&i) {
                out.push(j);
            }
        }
        Ok(out)
    }

    /// Given a vertex map, keep a selected edge only if its endpoints
    /// survive and still share a side. Return canonical endpoint pairs.
    pub fn edges(
        &self,
        before: &[Vec<usize>],
        after: &[Vec<usize>],
        ids: &[[usize; 2]],
    ) -> Result<Vec<[usize; 2]>, String> {
        Ok(self.remap_edges(before, after, ids, None)?.0)
    }

    /// Retain surviving edges in pick order. When a degree-two vertex is
    /// dissolved, append its replacement only for a complete pair. The
    /// supplied span uses target indices and may have either orientation.
    pub fn joined_edges(
        &self,
        before: &[Vec<usize>],
        after: &[Vec<usize>],
        ids: &[[usize; 2]],
        retired: usize,
        span: [usize; 2],
    ) -> Result<(Vec<[usize; 2]>, bool), String> {
        self.remap_edges(before, after, ids, Some((retired, span)))
    }

    fn remap_edges(
        &self,
        before: &[Vec<usize>],
        after: &[Vec<usize>],
        ids: &[[usize; 2]],
        station: Option<(usize, [usize; 2])>,
    ) -> Result<(Vec<[usize; 2]>, bool), String> {
        if ids.is_empty() && station.is_none() {
            return Ok((vec![], false));
        }
        let edges = |rows: &[Vec<usize>]| -> Result<std::collections::HashSet<_>, String> {
            Ok(ordered_pairs(rows.iter().map(Vec::as_slice), |_, _, _| {})?
                .into_iter()
                .collect())
        };
        let (old, new) = (edges(before)?, edges(after)?);
        let mut out = Vec::new();
        for &[a, b] in ids {
            if !old.contains(&[a.min(b), a.max(b)]) || a >= self.before || b >= self.before {
                return Err("missing original edge".into());
            }
            if let (Some(&u), Some(&v)) = (self.targets.get(&a), self.targets.get(&b)) {
                let pair = [u.min(v), u.max(v)];
                if new.contains(&pair) {
                    out.push(pair);
                }
            }
        }
        let mut joined = false;
        if let Some((mid, mut expected)) = station {
            if mid >= self.before || self.targets.contains_key(&mid) {
                return Err("expected a retired vertex".into());
            }
            let mut neighbors = Vec::new();
            for pair in old {
                if pair.contains(&mid) {
                    let i = if pair[0] == mid { pair[1] } else { pair[0] };
                    neighbors.push(*self.targets.get(&i).ok_or("missing endpoint")?);
                }
            }
            neighbors.sort_unstable();
            let span: [usize; 2] = neighbors
                .try_into()
                .map_err(|_| "expected a degree-two vertex")?;
            expected.sort_unstable();
            if expected != span || !new.contains(&span) {
                return Err("missing replacement edge".into());
            }
            let mut seen = std::collections::HashSet::new();
            let mut count = 0;
            for &[a, b] in ids {
                if !seen.insert([a.min(b), a.max(b)]) {
                    return Err("duplicate selected edge".into());
                }
                count += usize::from(a == mid || b == mid);
            }
            if count == 1 {
                return Err("select both edge halves or neither".into());
            }
            if count == 2 {
                out.push(span);
                joined = true;
            }
        }
        Ok((out, joined))
    }

    /// Map directed picks through four children per quad. Each child starts
    /// at a retained vertex, followed by its outgoing midpoint, the common
    /// center and the incoming midpoint. Indices may be relabeled. Emit the
    /// first child of each selected face first, then its three appended siblings
    /// in input order. This leaves storage and vertex labels unchanged.
    ///
    /// ```
    /// use sculta_core::boundary::ComponentRemap;
    /// let map = ComponentRemap::new(4, 9, &[(0,0),(1,1),(2,2),(3,3)]).unwrap();
    /// let before = [[0,1,2,3]];
    /// let mut after = [[0,4,8,7],[1,5,8,4],[2,6,8,5],[3,7,8,6]];
    /// let (edges, faces) = map.refined_picks(&before,&after,&[[1,0]],&[0]).unwrap();
    /// assert_eq!(edges, [[1,4],[0,4]]);
    /// assert_eq!(faces, [0,1,2,3]);
    /// after[0][1] = 5;
    /// assert!(map.refined_picks(&before,&after,&[],&[]).is_err());
    /// ```
    pub fn refined_picks(
        &self,
        before: &[[usize; 4]],
        after: &[[usize; 4]],
        edges: &[[usize; 2]],
        faces: &[usize],
    ) -> Result<(Vec<[usize; 2]>, Vec<usize>), String> {
        use std::collections::{HashMap, HashSet};
        if before.len().checked_mul(4) != Some(after.len()) || self.targets.len() != self.before {
            return Err("incomplete refinement".into());
        }
        let mut used: HashSet<_> = self.targets.values().copied().collect();
        let mut midpoints = HashMap::new();
        let pair = |u: usize, v: usize| [u.min(v), u.max(v)];
        for (face, rows) in before.iter().zip(after.chunks_exact(4)) {
            let center = rows[0][2];
            if center >= self.sources.len() || !used.insert(center) {
                return Err("invalid or reused center".into());
            }
            for i in 0..4 {
                let j = (i + 1) % 4;
                let [anchor, mid, c, _] = rows[i];
                let key = pair(face[i], face[j]);
                if self.targets.get(&face[i]) != Some(&anchor)
                    || face[..i].contains(&face[i])
                    || c != center
                    || mid >= self.sources.len()
                    || rows[j][3] != mid
                    || match midpoints.insert(key, mid) {
                        Some(old) => old != mid,
                        None => !used.insert(mid),
                    }
                {
                    return Err("inconsistent child ordering or shared midpoint".into());
                }
            }
        }
        if used.len() != self.sources.len() {
            return Err("unexpected refinement vertices".into());
        }
        let mut split = Vec::new();
        for &[a, b] in edges {
            let &mid = midpoints.get(&pair(a, b)).ok_or("missing source edge")?;
            split.extend([a, b].map(|v| pair(self.targets[&v], mid)));
        }
        let mut children = Vec::new();
        for &face in faces {
            if face >= before.len() {
                return Err("invalid source face".into());
            }
            children.push(face * 4);
        }
        for &face in faces {
            children.extend(face * 4 + 1..face * 4 + 4);
        }
        if split.iter().collect::<HashSet<_>>().len() != split.len()
            || children.iter().collect::<HashSet<_>>().len() != children.len()
        {
            return Err("duplicate refinement selection".into());
        }
        Ok((split, children))
    }

    /// Recover a revision from a sparse set of retained labels when dense
    /// source positions are unavailable. Supply the original counter so
    /// retired labels cannot be reused.
    pub fn from_labels(
        after: usize,
        retained: &[(usize, usize)],
        next: u64,
    ) -> Result<(Vec<u64>, u64), String> {
        let before = usize::try_from(next).map_err(|_| "counter outside index range")?;
        Self::new(before, after, retained)?.labels(None, Some(next))
    }

    /// Retain the supplied labels or use original indices on the first
    /// revision. The returned counter is the next unused label, even if a
    /// high-numbered component has disappeared.
    ///
    /// ```
    /// use sculta_core::boundary::ComponentRemap;
    /// let map=ComponentRemap::new(4,4,&[(2,0),(0,1),(3,3)]).unwrap();
    /// assert_eq!(map.picks(&[3,2,1]).unwrap(),[3,0]);
    /// assert_eq!(map.labels(Some(&[3,1,7,5]),Some(8)).unwrap(),(vec![1,8,3,5],9));
    /// assert_eq!(map.edges(&[vec![0,1,2,3]],&[vec![2,0,1,3]],&[[3,0],[1,2]]).unwrap(),[[2,3]]);
    /// assert_eq!(ComponentRemap::from_labels(2,&[(1,70)],82).unwrap(),(vec![82,70],83));
    /// assert!(ComponentRemap::new(4,4,&[(0,1),(2,1)]).is_err());
    /// ```
    pub fn labels(
        &self,
        previous: Option<&[u64]>,
        next: Option<u64>,
    ) -> Result<(Vec<u64>, u64), String> {
        let mut next = next.unwrap_or(self.before as u64);
        if let Some(old) = previous {
            if old.len() != self.before
                || old.iter().any(|&v| v >= next)
                || old
                    .iter()
                    .copied()
                    .collect::<std::collections::HashSet<_>>()
                    .len()
                    != old.len()
            {
                return Err("invalid previous labels or counter".into());
            }
        } else if next < self.before as u64 {
            return Err("invalid initial counter".into());
        }
        let mut ids = Vec::with_capacity(self.sources.len());
        for &src in &self.sources {
            if let Some(i) = src {
                ids.push(previous.map_or(i as u64, |row| row[i]));
            } else {
                ids.push(next);
                next = next.checked_add(1).ok_or("label overflow")?;
            }
        }
        Ok((ids, next))
    }
}

/// Ordered component IDs, retaining the supplied direction of each edge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ComponentIds {
    Vertices(Vec<usize>),
    Edges(Vec<[usize; 2]>),
    Faces(Vec<usize>),
}

impl ComponentIds {
    /// Resolve explicit IDs to their vertex footprint. An optional neighbor
    /// ordinal applies only to the first vertex of a vertex selection.
    pub fn footprint(
        &self,
        mesh: &crate::mesh::PolyMesh,
        neighbor: Option<usize>,
    ) -> Result<std::collections::HashSet<usize>, String> {
        use std::collections::HashSet;
        if neighbor.is_some() && !matches!(self, Self::Vertices(_)) {
            return Err("neighbor ordinal requires a vertex".into());
        }
        let mut selected = HashSet::new();
        match self {
            Self::Vertices(ids) => {
                selected.extend(ids);
                if let Some(k) = neighbor {
                    let v = ids.first().ok_or("missing vertex")?;
                    let table = polygon_edges(mesh.faces.iter().map(|f| f.verts.as_slice()))?;
                    if table.neighbors.get(v).and_then(|r| r.get(k)).is_none() {
                        return Err("missing neighbor".into());
                    }
                }
            }
            Self::Edges(edges) => {
                let sides = polygon_edges(mesh.faces.iter().map(|f| f.verts.as_slice()))?
                    .edges
                    .into_iter()
                    .collect::<HashSet<_>>();
                for &[a, b] in edges {
                    if !sides.contains(&[a.min(b), a.max(b)]) {
                        return Err("missing edge".into());
                    }
                    selected.extend([a, b]);
                }
            }
            Self::Faces(ids) => {
                for &id in ids {
                    let face = mesh.faces.get(id).ok_or("missing face")?;
                    if face.verts.len() < 3 {
                        return Err("invalid face".into());
                    }
                    selected.extend(face.verts.iter().copied());
                }
            }
        }
        if selected.is_empty() || selected.iter().any(|&v| v >= mesh.verts.len()) {
            return Err("empty or invalid component selection".into());
        }
        Ok(selected)
    }

    /// Keep a selection across renumbering only when every incident polygon
    /// still matches, in the same winding and with unique points in both
    /// directions. A neighbor ordinal also requires identical index loops.
    ///
    /// ```
    /// use sculta_core::{primitives::make_box,boundary::ComponentIds};
    /// let source=make_box(2.,2.,2.,1);
    /// let mut target=source.clone();
    /// target.faces.swap(0,1);
    /// target.faces[1].verts.rotate_left(1);
    /// let pick=ComponentIds::Faces(vec![0]);
    /// assert_eq!(pick.rebind(&source,&target,1e-6,8,None).unwrap(), ComponentIds::Faces(vec![1]));
    /// target.faces[1].verts.reverse();
    /// assert!(pick.rebind(&source,&target,1e-6,8,None).is_err());
    /// ```
    pub fn rebind(
        &self,
        source: &crate::mesh::PolyMesh,
        target: &crate::mesh::PolyMesh,
        radius: f64,
        limit: usize,
        neighbor: Option<usize>,
    ) -> Result<Self, String> {
        use crate::mesh::{DirectedFaceIndex, PointTolerance, unique_point_matches};
        use std::collections::{HashMap, HashSet};
        let selected = self.footprint(source, neighbor)?;
        if neighbor.is_some()
            && source
                .faces
                .iter()
                .map(|f| &f.verts)
                .ne(target.faces.iter().map(|f| &f.verts))
        {
            return Err("neighbor order may have changed".into());
        }
        let ring: Vec<_> = source
            .faces
            .iter()
            .enumerate()
            .filter(|(_, f)| f.verts.iter().any(|v| selected.contains(v)))
            .collect();
        let mut required = selected.clone();
        for (_, f) in &ring {
            required.extend(f.verts.iter().copied());
        }
        if required.len() > limit {
            return Err("neighborhood exceeds the limit".into());
        }
        let positions =
            |m: &crate::mesh::PolyMesh| m.verts.iter().map(|p| p.to_array()).collect::<Vec<_>>();
        let (a, b) = (positions(source), positions(target));
        let eps = PointTolerance::Radius(radius);
        let forward = unique_point_matches(&b, &a, eps)?;
        let back = unique_point_matches(&a, &b, eps)?;
        let mut points = HashMap::new();
        for i in required {
            let j = forward
                .get(i)
                .copied()
                .flatten()
                .ok_or("moved or ambiguous vertex")?;
            if back[j] != Some(i) {
                return Err("ambiguous correspondence".into());
            }
            points.insert(i, j);
        }
        let mapped: HashSet<_> = selected.iter().map(|v| points[v]).collect();
        let actual: Vec<_> = target
            .faces
            .iter()
            .enumerate()
            .filter(|(_, f)| f.verts.iter().any(|v| mapped.contains(v)))
            .collect();
        if ring.len() != actual.len() {
            return Err("changed incident faces".into());
        }
        let mut donors = DirectedFaceIndex::new(actual.iter().map(|(_, f)| f.verts.as_slice()));
        let mut faces = HashMap::new();
        for (i, f) in ring {
            let ids = f.verts.iter().map(|v| points[v]).collect::<Vec<_>>();
            let (j, _) = donors
                .take(&ids)
                .ok_or("changed or ambiguous incident faces")?;
            faces.insert(i, actual[j].0);
        }
        Ok(match self {
            Self::Vertices(ids) => Self::Vertices(ids.iter().map(|v| points[v]).collect()),
            Self::Edges(ids) => {
                Self::Edges(ids.iter().map(|&pair| pair.map(|v| points[&v])).collect())
            }
            Self::Faces(ids) => Self::Faces(ids.iter().map(|v| faces[v]).collect()),
        })
    }
}

/// Match a cap to its directed side quads in arbitrary face order.
/// The base and cap use corresponding vertex order. Each quad starts
/// with a forward base edge and ends with the reversed cap edge.
/// Returns input face offsets in cap order, without testing planarity.
///
/// ```
/// use sculta_core::boundary::band_order;
/// let walls = [[7,9,19,17],[9,4,14,19],[4,7,17,14]];
/// let order = |w: &[[usize;4]]| band_order(&[4,7,9], &[14,17,19], w.iter().map(|q| &q[..]));
/// assert_eq!(order(&walls), Some(vec![2,0,1]));
/// assert_eq!(order(&[walls[0],walls[1],walls[0]]), None);
/// ```
pub fn band_order<'a>(
    base: &[usize],
    cap: &[usize],
    walls: impl IntoIterator<Item = &'a [usize]>,
) -> Option<Vec<usize>> {
    let n = cap.len();
    if n < 3 || base.len() != n {
        return None;
    }
    let mut at = BTreeMap::new();
    for (i, &id) in cap.iter().chain(base).enumerate() {
        if at.insert(id, i).is_some() {
            return None;
        }
    }
    let mut order = vec![None; n];
    for (slot, wall) in walls.into_iter().enumerate() {
        let &[a, b, d, c] = wall else { return None };
        let i = *at.get(&c)?;
        let j = (i + 1) % n;
        if i >= n || base[i] != a || base[j] != b || cap[j] != d || order[i].replace(slot).is_some()
        {
            return None;
        }
    }
    order.into_iter().collect()
}

/// Extrapolate a polygon chart across one edge using the widest support triangle.
/// For a point attachment, supply the target corner index: its outgoing edge
/// aligns with the donor tangent, in the same half-plane as the donor.
/// Otherwise the target is unfolded into the opposite half-plane.
/// This does not pack, clamp or blend charts.
///
/// ```
/// use sculta_core::{boundary::unfold_uvs, math::Vec3};
/// let tri=[Vec3::ZERO, Vec3::X, Vec3::Y];
/// let chart=[[0.,0.],[1.,0.],[0.,1.]];
/// let wall=[Vec3::Z, Vec3::X, Vec3::ZERO];
/// assert_eq!(unfold_uvs(&tri,&chart,[0,1],&wall,None).unwrap()[0],[0.,-1.]);
/// assert_eq!(unfold_uvs(&tri,&chart,[0,1],&tri,Some(0)).unwrap(),chart);
/// ```
pub fn unfold_uvs(
    donor: &[crate::math::Vec3],
    chart: &[[f64; 2]],
    [i, j]: [usize; 2],
    target: &[crate::math::Vec3],
    anchor: Option<usize>,
) -> Option<Vec<[f64; 2]>> {
    if donor.len() < 3
        || chart.len() != donor.len()
        || target.is_empty()
        || donor.iter().chain(target).any(|p| !p.is_finite())
        || chart.iter().flatten().any(|a| !a.is_finite())
    {
        return None;
    }
    let p = *donor.get(i)?;
    let edge = *donor.get(j)? - p;
    let length = edge.len();
    if !length.is_finite() || length <= 0. {
        return None;
    }
    let tangent = edge / length;
    let mut height = 0.;
    let mut support = None;
    for (k, &point) in donor.iter().enumerate() {
        if k == i || k == j {
            continue;
        }
        let r = point - p;
        let h = r.cross(tangent).len();
        if h > height {
            height = h;
            support = Some((k, r.dot(tangent) / length));
        }
    }
    let (k, t) = support?;
    let [u, v] = chart[i];
    let du = chart[j][0] - u;
    let dv = chart[j][1] - v;
    let su = chart[k][0] - u - t * du;
    let sv = chart[k][1] - v - t * dv;
    if !height.is_finite()
        || !t.is_finite()
        || (du * sv == dv * su && chart.iter().any(|q| *q != chart[i]))
    {
        return None;
    }
    let (origin, axis, sign) = if let Some(a) = anchor {
        let at = *target.get(a)?;
        let edge = target[(a + 1) % target.len()] - at;
        let size = edge.len();
        if size <= 0. || !size.is_finite() {
            return None;
        }
        (at, edge / size, 1.)
    } else {
        (p, tangent, -1.)
    };
    target
        .iter()
        .map(|&q| {
            let r = q - origin;
            let x = r.dot(axis) / length;
            let y = r.cross(axis).len() / height;
            let uv = [u + x * du + sign * y * su, v + x * dv + sign * y * sv];
            uv.iter().all(|z| z.is_finite()).then_some(uv)
        })
        .collect()
}

/// Oriented incidence of a triangular closure on a four-face vertex fan.
pub struct RetainedTerminal {
    pub corner: usize,
    pub rail: [usize; 2],
    pub supports: [usize; 2],
}

/// Match the cap to a directed strip edge. The two remaining edges must
/// come from the complementary pair of faces in the same source fan.
pub fn retained_terminal(
    vertex: usize,
    triangle: [usize; 3],
    quad: [usize; 4],
    flanks: [usize; 2],
    fan: [usize; 4],
    owner: impl Fn((usize, usize)) -> Option<usize>,
) -> Result<RetainedTerminal, String> {
    let mut cycle = triangle;
    let corner = cycle
        .iter()
        .position(|&v| v == vertex)
        .ok_or("Missing retained endpoint")?;
    cycle.rotate_left(corner);
    let rail = [cycle[2], cycle[1]];
    let mut edges = quad
        .iter()
        .copied()
        .zip(quad.iter().copied().cycle().skip(1));
    if quad.contains(&vertex) || !edges.any(|(a, b)| [a, b] == rail) {
        return Err("Unpaired bevel terminal".into());
    }
    let (_, border) = crate::spatial::terminal_border(4, &rail, &[&cycle], owner)?;
    let supports: [usize; 2] = border.try_into().map_err(|_| "Missing terminal support")?;
    let mut parents = [flanks[0], flanks[1], supports[0], supports[1]];
    parents.sort_unstable();
    let mut source = fan;
    source.sort_unstable();
    if parents != source || parents.windows(2).any(|p| p[0] == p[1]) {
        return Err("Terminal faces disagree with the inspected fan".into());
    }
    Ok(RetainedTerminal {
        corner,
        rail,
        supports,
    })
}

/// Extend a strip across its triangular end without welding a split UV fan.
/// Source and output indices are independent. Compare the two original
/// corners of each uncut spoke in storage precision, never by position.
pub fn retained_chart(
    center: usize,
    fan: &[(usize, &[usize], &[[f32; 2]])],
    supports: &[usize],
    root: usize,
    ring: &[usize],
    uv: &[[f32; 2]],
    triangle: &[usize],
    position: impl Fn(usize) -> Option<crate::math::Vec3>,
) -> Option<Vec<[f32; 2]>> {
    if fan.len() != 4
        || supports.len() != 2
        || supports[0] == supports[1]
        || ring.len() != 4
        || uv.len() != 4
        || triangle.len() != 3
        || ring.iter().enumerate().any(|(i, v)| ring[..i].contains(v))
        || ring.contains(&root)
    {
        return None;
    }
    struct Arm {
        support: bool,
        value: [f32; 2],
        prev: (usize, [f32; 2]),
        next: (usize, [f32; 2]),
    }
    let mut arms = Vec::with_capacity(4);
    for (i, &(id, vertices, values)) in fan.iter().enumerate() {
        if vertices.len() < 3
            || vertices.len() != values.len()
            || fan[..i].iter().any(|f| f.0 == id)
        {
            return None;
        }
        let mut hits = vertices.iter().enumerate().filter(|(_, v)| **v == center);
        let (k, _) = hits.next()?;
        if hits.next().is_some() || !values.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        let prev = (k + vertices.len() - 1) % vertices.len();
        let next = (k + 1) % vertices.len();
        arms.push(Arm {
            support: supports.contains(&id),
            value: values[k],
            prev: (vertices[prev], values[prev]),
            next: (vertices[next], values[next]),
        });
    }
    let mut seams = Vec::new();
    for arm in &arms {
        let v = arm.next.0;
        if v == arm.prev.0 || v == center || arms.iter().filter(|a| a.next.0 == v).count() != 1 {
            return None;
        }
        let neighbor = arms.iter().find(|a| a.prev.0 == v)?;
        if neighbor.support == arm.support {
            if neighbor.value == arm.value {
                return None;
            }
            seams.push(arm.support);
        } else if neighbor.value != arm.value || neighbor.prev.1 != arm.next.1 {
            return None;
        }
    }
    if seams.len() != 2 || seams[0] == seams[1] {
        return None;
    }
    let at = triangle.iter().position(|&id| id == root)?;
    let first = (at + 2) % 3;
    let last = (at + 1) % 3;
    let i = ring.iter().position(|&id| id == triangle[first])?;
    let j = (i + 1) % 4;
    if ring[j] != triangle[last] {
        return None;
    }
    let gather = |ids: &[usize]| {
        ids.iter()
            .copied()
            .map(&position)
            .collect::<Option<Vec<_>>>()
    };
    let chart: Vec<_> = uv.iter().map(|p| p.map(f64::from)).collect();
    let mut out: Vec<_> = unfold_uvs(&gather(ring)?, &chart, [i, j], &gather(triangle)?, None)?
        .into_iter()
        .map(|p| p.map(|x| x as f32))
        .collect();
    out[first] = uv[i];
    out[last] = uv[j];
    out.iter().flatten().all(|v| v.is_finite()).then_some(out)
}

/// Provenance and per-corner values for one seeded or newly reached polygon.
#[derive(Clone, Debug)]
pub struct ChartSeed {
    /// Caller-defined source label. Several faces may share it.
    pub source: usize,
    /// Prefer extensions of an existing projection over crossing an old seam.
    pub projected: bool,
    pub uv: Vec<[f32; 2]>,
}

impl crate::mesh::PolyMesh {
    /// Extend charts layer by layer through shared edges, optionally crossing
    /// a point contact only when all edge paths have been exhausted.
    /// No averaging, welding or mutation. Disconnected faces remain unassigned.
    /// Rank usable edges by unit-square fit, source votes, projection status,
    /// length, then lower donor index. For a point-only link, prefer the
    /// smallest shared index. Reject conflicting UVs at that corner and
    /// non-manifold edges with competing donors.
    ///
    /// ```
    /// use sculta_core::{boundary::ChartSeed, mesh::PolyMesh, math::Vec3};
    /// let mut m=PolyMesh::new();
    /// m.verts=vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z, Vec3::X+Vec3::Z];
    /// for row in [[0,1,2],[1,0,3],[1,3,4]] { m.add_face(row.to_vec(),0,None); }
    /// let seed=ChartSeed{source:7,projected:false,uv:vec![[0.,0.],[1.,0.],[0.,1.]]};
    /// let out=m.extend_charts(&[Some(seed),None,None],false).unwrap();
    /// assert_eq!(out[2].as_ref().unwrap().source,7);
    /// assert_eq!(out[1].as_ref().unwrap().uv[2],[0.,-1.]);
    /// ```
    pub fn extend_charts(
        &self,
        seeds: &[Option<ChartSeed>],
        point_contacts: bool,
    ) -> Result<Vec<Option<ChartSeed>>, String> {
        use std::collections::{BTreeSet, HashMap};
        if self.faces.len() != seeds.len() {
            return Err("expected one chart slot per polygon".into());
        }
        let mut incident = HashMap::<usize, Vec<usize>>::new();
        let mut starts = Vec::new();
        let mut count = 0;
        let mut frontier = Vec::new();
        for (i, (face, slot)) in self.faces.iter().zip(seeds).enumerate() {
            starts.push(count);
            count += face.verts.len();
            for &v in &face.verts {
                if !self.verts.get(v).is_some_and(|p| p.is_finite()) {
                    return Err("invalid chart point".into());
                }
                let rows = incident.entry(v).or_default();
                if rows.last() == Some(&i) {
                    return Err("repeated chart vertex".into());
                }
                rows.push(i);
            }
            if let Some(seed) = slot {
                if seed.uv.len() != face.verts.len()
                    || seed.uv.iter().flatten().any(|a| !a.is_finite())
                {
                    return Err("invalid corner chart".into());
                }
                frontier.push(i);
            }
        }
        let edges = polygon_edges(self.faces.iter().map(|f| f.verts.as_slice()))?;
        let points = |i: usize| {
            self.faces[i]
                .verts
                .iter()
                .map(|&v| self.verts[v])
                .collect::<Vec<_>>()
        };
        let mut out = seeds.to_vec();
        let mut deferred = BTreeSet::new();
        while !frontier.is_empty() {
            let mut candidates = BTreeSet::new();
            for i in frontier.drain(..) {
                for v in &self.faces[i].verts {
                    candidates.extend(incident[v].iter().copied().filter(|&j| out[j].is_none()));
                }
            }
            let mut layer = Vec::new();
            for j in candidates {
                let target = &self.faces[j].verts;
                let mut links = Vec::new();
                let mut votes = HashMap::new();
                for (k, (a, b)) in sides(target).enumerate() {
                    let owners = &edges.owners[edges.corner_edges[starts[j] + k]];
                    let mut parents = owners
                        .iter()
                        .filter_map(|&i| out[i].as_ref().map(|seed| (i, seed)));
                    if let Some((i, seed)) = parents.next() {
                        if parents.next().is_some() {
                            return Err("competing charts on a non-manifold edge".into());
                        }
                        *votes.entry(seed.source).or_insert(0usize) += 1;
                        links.push((i, seed, a, b));
                    }
                }
                if links.is_empty() {
                    deferred.insert(j);
                    continue;
                }
                let dst = points(j);
                let mut best = None;
                for (i, seed, a, b) in links {
                    let row = &self.faces[i].verts;
                    let locate = |id| row.iter().position(|&v| v == id).unwrap();
                    let edge = [locate(a), locate(b)];
                    let uv = seed.extend(&points(i), edge, &dst, None);
                    let inside = uv
                        .as_ref()
                        .is_some_and(|p| p.uv.iter().flatten().all(|v| (0.0..=1.0).contains(v)));
                    let rank = (
                        inside,
                        votes[&seed.source],
                        seed.projected,
                        (self.verts[a] - self.verts[b]).len_sq().to_bits(),
                        std::cmp::Reverse(i),
                    );
                    if let Some(chart) = uv {
                        if best.as_ref().is_none_or(|(prev, _)| rank > *prev) {
                            best = Some((rank, chart));
                        }
                    }
                }
                let (_, chart) = best.ok_or("cannot extend singular chart")?;
                layer.push((j, chart));
            }
            if layer.is_empty() && point_contacts {
                for &j in &deferred {
                    let row = &self.faces[j].verts;
                    let mut contact = None;
                    for (anchor, &v) in row.iter().enumerate() {
                        for &i in &incident[&v] {
                            if out[i].is_some() && contact.is_none_or(|old| (v, i, anchor) < old) {
                                contact = Some((v, i, anchor));
                            }
                        }
                    }
                    let (v, i, anchor) = contact.ok_or("lost point contact")?;
                    let donor = &self.faces[i].verts;
                    let start = donor.iter().position(|&id| id == v).unwrap();
                    let seed = out[i].as_ref().unwrap();
                    for &other in &incident[&v] {
                        if let Some(chart) = &out[other] {
                            let row = &self.faces[other].verts;
                            let k = row.iter().position(|&id| id == v).unwrap();
                            if chart.uv[k] != seed.uv[start] {
                                return Err("point contact crosses a chart seam".into());
                            }
                        }
                    }
                    let edge = [start, (start + 1) % donor.len()];
                    let chart = seed
                        .extend(&points(i), edge, &points(j), Some(anchor))
                        .ok_or("cannot extend singular point chart")?;
                    layer.push((j, chart));
                }
            }
            for (j, chart) in layer {
                deferred.remove(&j);
                out[j] = Some(chart);
                frontier.push(j);
            }
        }
        Ok(out)
    }
}

impl ChartSeed {
    fn extend(
        &self,
        donor: &[crate::math::Vec3],
        edge: [usize; 2],
        target: &[crate::math::Vec3],
        anchor: Option<usize>,
    ) -> Option<Self> {
        let chart = self.uv.iter().map(|q| q.map(f64::from)).collect::<Vec<_>>();
        let uv = unfold_uvs(donor, &chart, edge, target, anchor)?
            .into_iter()
            .map(|q| q.map(|v| v as f32))
            .collect::<Vec<_>>();
        uv.iter().flatten().all(|v| v.is_finite()).then_some(Self {
            source: self.source,
            projected: true,
            uv,
        })
    }
}

/// A cap and a complete band of quads, in cap order.
#[derive(Debug, PartialEq, Eq)]
pub struct FaceBand {
    pub cap: usize,
    /// Source corner corresponding to the first cap corner.
    pub start: usize,
    pub walls: Vec<usize>,
}

impl ComponentRemap {
    /// Locate the one all-new cap and align its sides to an original polygon.
    /// Input face indices refer to the supplied subset. The sides determine
    /// the rotation, even on a symmetric cap. No geometric guess is made.
    ///
    /// ```
    /// use sculta_core::boundary::{ComponentRemap,FaceBand};
    /// let map=ComponentRemap::new(3,6,&[(1,0),(2,1),(0,2)]).unwrap();
    /// let rows=[&[1,2,4,3][..],&[4,5,3],&[0,1,3,5],&[2,0,5,4]];
    /// let band=map.face_band(&[0,1,2], &rows).unwrap();
    /// assert_eq!(band,FaceBand{cap:1,start:1,walls:vec![3,2,0]});
    /// ```
    pub fn face_band(&self, base: &[usize], rows: &[&[usize]]) -> Option<FaceBand> {
        if base.len() < 3
            || rows.len() != base.len() + 1
            || rows
                .iter()
                .any(|r| r.iter().any(|&v| v >= self.sources.len()))
        {
            return None;
        }
        let mut candidates = rows
            .iter()
            .enumerate()
            .filter(|(_, r)| r.len() == base.len() && r.iter().all(|&v| self.sources[v].is_none()));
        let (cap, top) = candidates.next()?;
        if candidates.next().is_some() {
            return None;
        }
        let mut bottom = self.picks(base).ok()?;
        let slots = (0..rows.len()).filter(|&j| j != cap).collect::<Vec<_>>();
        let first = slots
            .iter()
            .map(|&j| rows[j])
            .find(|r| r.len() == 4 && r[3] == top[0])?;
        let start = bottom.iter().position(|&id| id == first[0])?;
        bottom.rotate_left(start);
        let order = band_order(&bottom, top, slots.iter().map(|&j| rows[j]))?;
        Some(FaceBand {
            cap,
            start,
            walls: order.into_iter().map(|i| slots[i]).collect(),
        })
    }
}

/// Return the cap followed by its walls, each in directed corner order.
/// The input chart starts on the source ring. A wall shares the reversed
/// cap edge exactly, including the original floating point sign bits.
///
/// ```
/// use sculta_core::{boundary::band_charts,math::Vec3};
/// let cap=[Vec3::ZERO,Vec3::X,Vec3::Y];
/// let walls:Vec<_>=(0..3).map(|i|{
///     let a=cap[i];let b=cap[(i+1)%3];vec![a-Vec3::Z,b-Vec3::Z,b,a]
/// }).collect();
/// let uv=[[0.,0.],[1.,0.],[0.,1.]];
/// let out=band_charts(&cap,&walls,&uv,1).unwrap();
/// assert_eq!(out[0],[uv[1],uv[2],uv[0]]);
/// assert_eq!(out[1][2..],[uv[2],uv[1]]);
/// ```
pub fn band_charts(
    cap: &[BoundaryPoint],
    walls: &[Vec<BoundaryPoint>],
    source: &[[f32; 2]],
    start: usize,
) -> Result<Vec<Vec<[f32; 2]>>, String> {
    let n = cap.len();
    if n < 3 || start >= n || walls.len() != n || source.len() != n {
        return Err("invalid band chart size".into());
    }
    let mut chart = source.to_vec();
    chart.rotate_left(start);
    let mut rows = Vec::with_capacity(n + 1);
    rows.push(chart);
    for (i, wall) in walls.iter().enumerate() {
        if wall.len() != 4 || wall[3] != cap[i] || wall[2] != cap[(i + 1) % n] {
            return Err("unexpected shared cap edge".into());
        }
        let uv = wall_chart(cap, &rows[0], i, [wall[0], wall[1]])?;
        rows.push(uv.to_vec());
    }
    Ok(rows)
}

pub(crate) fn wall_chart(
    cap: &[BoundaryPoint],
    chart: &[[f32; 2]],
    i: usize,
    base: [BoundaryPoint; 2],
) -> Result<[[f32; 2]; 4], String> {
    if i >= cap.len() || chart.len() != cap.len() {
        return Err("missing cap edge".into());
    }
    let j = (i + 1) % cap.len();
    let uv: Vec<_> = chart.iter().map(|pair| pair.map(f64::from)).collect();
    let axis = cap[j] - cap[i];
    let projected =
        unfold_uvs(cap, &uv, [i, j], &base, None).ok_or("invalid cap chart or shared edge")?;
    let pair = |k: usize| -> Result<[f32; 2], String> {
        let value = projected[k].map(|x| x as f32);
        if (base[k] - cap[i]).cross(axis / axis.len()).len() <= 0.
            || value.iter().any(|a| !a.is_finite())
        {
            return Err("invalid wall projection".into());
        }
        Ok(value)
    };
    Ok([pair(0)?, pair(1)?, chart[j], chart[i]])
}

impl ComponentRemap {
    /// A replacement may either keep the first corner during an inset
    /// or match the recovered cyclic start under a translation.
    pub fn aligned_band(
        &self,
        base: &[usize],
        source: &[BoundaryPoint],
        rows: &[&[usize]],
        positions: &[Vec<BoundaryPoint>],
        inset: bool,
        epsilon: f64,
    ) -> Option<FaceBand> {
        if base.len() != source.len()
            || rows.len() != positions.len()
            || rows.iter().zip(positions).any(|(r, p)| r.len() != p.len())
        {
            return None;
        }
        let band = self.face_band(base, rows)?;
        let first = if inset {
            0
        } else {
            CornerField::translated_start(source, &positions[band.cap], epsilon)?
        };
        (band.start == first).then_some(band)
    }
}

impl FaceBand {
    /// Validate the directed band against one whole mesh replacement.
    /// Ok(None) denotes an unrelated edit. A plausible band with incomplete
    /// or ambiguous evidence is an error. Coincident points are not welded.
    /// This test checks unchanged base positions and surviving face cycles,
    /// not the depth or planarity of the new cap.
    ///
    /// ```
    /// use sculta_core::{boundary::{FaceBand, ComponentRemap},mesh::PolyMesh,math::Vec3};
    /// let mut src=PolyMesh::new();
    /// src.verts=vec![Vec3::ZERO,Vec3::X,Vec3::Y];
    /// src.add_face(vec![0,1,2],0,None);
    /// let mut dst=src.clone();
    /// dst.verts.extend(src.verts.iter().map(|&v|v+Vec3::Z));
    /// dst.faces[0].verts=vec![3,4,5].into();
    /// for row in [[0,1,4,3],[1,2,5,4],[2,0,3,5]] {dst.add_face(row.to_vec(),0,None);}
    /// let points=ComponentRemap::new(3,6,&[(0,0),(1,1),(2,2)]).unwrap();
    /// let faces=ComponentRemap::new(1,4,&[]).unwrap();
    /// let (id,band)=FaceBand::replacement(&src,&dst,&points,&faces).unwrap().unwrap();
    /// assert_eq!(band.wall_normals(&src,id,&dst,false,1e-8,0.).unwrap().len(),3);
    /// dst.faces[2].verts.reverse();
    /// assert!(FaceBand::replacement(&src,&dst,&points,&faces).is_err());
    /// ```
    pub fn replacement(
        before: &crate::mesh::PolyMesh,
        after: &crate::mesh::PolyMesh,
        points: &ComponentRemap,
        faces: &ComponentRemap,
    ) -> Result<Option<(usize, Self)>, String> {
        if points.before != before.verts.len()
            || points.sources.len() != after.verts.len()
            || faces.before != before.faces.len()
            || faces.sources.len() != after.faces.len()
        {
            return Err("unrelated remap sizes".into());
        }
        let n = after.faces.len().saturating_sub(before.faces.len());
        if n < 3 || after.verts.len() != before.verts.len() + n {
            return Ok(None);
        }
        let mut missing = (0..before.faces.len()).filter(|i| !faces.targets.contains_key(i));
        let pending: Vec<_> = faces
            .sources
            .iter()
            .enumerate()
            .filter_map(|(j, id)| id.is_none().then_some(j))
            .collect();
        if missing.clone().any(|i| before.faces[i].verts.len() != n)
            || pending.iter().any(|&j| {
                let size = after.faces[j].verts.len();
                size != 4 && size != n
            })
            || (n != 4
                && pending
                    .iter()
                    .filter(|&&j| after.faces[j].verts.len() == 4)
                    .count()
                    != n)
        {
            return Ok(None);
        }
        let Some(donor) = missing.next() else {
            return Ok(None);
        };
        if missing.next().is_some() {
            if pending.iter().any(|&j| {
                after.faces[j]
                    .verts
                    .iter()
                    .all(|&v| points.sources.get(v) == Some(&None))
            }) {
                return Err("multiple possible cap sources".into());
            }
            return Ok(None);
        }
        let mut seen = std::collections::HashSet::new();
        if points.targets.len() != before.verts.len()
            || after.verts.iter().enumerate().any(|(j, p)| {
                !p.is_finite()
                    || !seen.insert(p.to_array().map(|x| if x == 0. { 0 } else { x.to_bits() }))
                    || points.sources[j].is_some_and(|i| before.verts[i].to_array() != p.to_array())
            })
        {
            return Err("unverified band positions".into());
        }
        for (&i, &j) in &faces.targets {
            let original = &before.faces[i].verts;
            let current = &after.faces[j].verts;
            let start = current
                .first()
                .and_then(|&id| points.sources.get(id))
                .copied()
                .flatten()
                .and_then(|v| original.iter().position(|&p| p == v))
                .ok_or("lost first corner")?;
            if original.len() != current.len()
                || current.iter().enumerate().any(|(k, &v)| {
                    points.sources.get(v) != Some(&Some(original[(start + k) % original.len()]))
                })
            {
                return Err("surviving cycle changed".into());
            }
        }
        let rows = pending
            .iter()
            .map(|&i| after.faces[i].verts.as_slice())
            .collect::<Vec<_>>();
        let mut band = points
            .face_band(&before.faces[donor].verts, &rows)
            .ok_or("incomplete directed band")?;
        band.cap = pending[band.cap];
        for id in &mut band.walls {
            *id = pending[*id];
        }
        Ok(Some((donor, band)))
    }
    /// Verify a translated cap or a parallel inward recess. Return one
    /// outward geometric normal per directed wall. The two tolerances are
    /// respectively a distance and a minimum (twice) donor area.
    pub fn wall_normals(
        &self,
        before: &crate::mesh::PolyMesh,
        donor: usize,
        after: &crate::mesh::PolyMesh,
        recessed: bool,
        distance: f64,
        min_area: f64,
    ) -> Option<Vec<crate::math::Vec3>> {
        let bottom = &before.faces.get(donor)?.verts;
        let top = &after.faces.get(self.cap)?.verts;
        let n = bottom.len();
        if n < 3
            || self.start >= n
            || top.len() != n
            || self.walls.len() != n
            || !distance.is_finite()
            || distance < 0.
            || !min_area.is_finite()
            || min_area < 0.
        {
            return None;
        }
        let mut delta = Vec::with_capacity(n);
        for (i, &id) in top.iter().enumerate() {
            let a = *before.verts.get(bottom[(i + self.start) % n])?;
            let b = *after.verts.get(id)?;
            if !(b - a).is_finite() {
                return None;
            }
            delta.push(b - a);
        }
        let range = |values: &[f64]| {
            let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            values.iter().all(|v| v.is_finite()) && hi - lo <= distance
        };
        if recessed {
            let axis = before.face_normal(donor);
            if 2. * before.face_area(donor) <= min_area
                || after.face_normal(self.cap).dot(axis) <= 0.
            {
                return None;
            }
            let depth = delta.iter().map(|d| d.dot(axis)).collect::<Vec<_>>();
            let plane = bottom
                .iter()
                .map(|&v| before.verts[v].dot(axis))
                .collect::<Vec<_>>();
            if depth.iter().any(|&v| v >= 0.) || !range(&depth) || !range(&plane) {
                return None;
            }
        } else if (0..3).any(|k| !range(&delta.iter().map(|d| d.to_array()[k]).collect::<Vec<_>>()))
        {
            return None;
        }
        self.walls
            .iter()
            .enumerate()
            .map(|(i, &wall)| {
                let row = &after.faces.get(wall)?.verts;
                if row.len() != 4
                    || row[3] != top[i]
                    || row[2] != top[(i + 1) % n]
                    || row.iter().any(|&v| v >= after.verts.len())
                {
                    return None;
                }
                let normal = after.face_normal(wall);
                (normal.is_finite() && normal.len_sq() > 0.).then_some(normal)
            })
            .collect()
    }
}

/// For each outgoing target edge, return its unique directed source side.
/// Both endpoints must lie within the per-axis tolerance of the closed
/// segment, and advance along it. Ignore short, reversed and ambiguous
/// segments. A diagonal created inside a polygon gets no edge data.
///
/// ```
/// use sculta_core::{boundary::directed_subedges,math::Vec3};
/// let tri=[Vec3::ZERO,Vec3::X,Vec3::Y];
/// let cut=[Vec3::ZERO,Vec3::X*0.25,Vec3::Y];
/// let map=directed_subedges(&tri,&cut,1e-8,0.).unwrap();
/// assert_eq!(map,vec![Some(0),None,Some(2)]);
/// let overlap=[Vec3::ZERO,Vec3::X,Vec3::X*0.5,Vec3::X*2.];
/// let child=[Vec3::X*0.6,Vec3::X*0.8,Vec3::Y];
/// assert_eq!(directed_subedges(&overlap,&child,1e-8,0.).unwrap()[0],None);
/// ```
pub fn directed_subedges(
    source: &[crate::math::Vec3],
    target: &[crate::math::Vec3],
    tolerance: f64,
    min_length: f64,
) -> Result<Vec<Option<usize>>, String> {
    use crate::quad_ring::edge_parameter;
    if source.len() < 3
        || target.len() < 3
        || !tolerance.is_finite()
        || tolerance < 0.
        || !min_length.is_finite()
        || min_length < 0.
        || source.iter().chain(target).any(|p| !p.is_finite())
    {
        return Err("invalid subedge input".into());
    }
    let mut result = vec![None; target.len()];
    let mut matched = vec![false; target.len()];
    for (i, &a) in source.iter().enumerate() {
        let b = source[(i + 1) % source.len()];
        let delta = b - a;
        if delta.len_sq() <= min_length * min_length {
            continue;
        }
        let parameter = |p| {
            let t = edge_parameter([a, b], p)?;
            CornerField::close((p - a) - delta * t.clamp(0., 1.), tolerance).then_some(t)
        };
        let mut start = parameter(target[0]);
        for (k, &p) in target.iter().cycle().skip(1).take(target.len()).enumerate() {
            let end = parameter(p);
            if matches!((start,end),(Some(u),Some(v)) if v>u) {
                result[k] = (!matched[k]).then_some(i);
                matched[k] = true;
            }
            start = end;
        }
    }
    Ok(result)
}

impl PolygonEdges {
    /// Transfer nonnegative edge weights using outgoing corner correspondence.
    /// Split sides may reference the same donor repeatedly. Interior cuts
    /// without a donor start at zero. Refuse missing weighted corners,
    /// mismatched values on opposite sides and mixed weighted origins.
    ///
    /// ```
    /// use sculta_core::boundary::polygon_edges;
    /// let src=polygon_edges([&[0,1,2][..]]).unwrap();
    /// let dst=polygon_edges([&[0,3,2][..], &[3,1,2]]).unwrap();
    /// let ids=[Some(0),None,Some(2),Some(0),Some(1),None];
    /// let out=src.carry_weights(&[2.5,0.,0.],&dst,&ids).unwrap();
    /// assert_eq!(out,[2.5,0.,0.,2.5,0.,0.]);
    /// ```
    pub fn carry_weights(
        &self,
        weights: &[f32],
        target: &Self,
        donors: &[Option<usize>],
    ) -> Result<Vec<f32>, String> {
        if self.corner_edges.len() != weights.len() || target.corner_edges.len() != donors.len() {
            return Err("expected one weight or donor per outgoing corner".into());
        }
        let mut source = vec![None; self.edges.len()];
        for (&edge, &value) in self.corner_edges.iter().zip(weights) {
            if value < 0. || !value.is_finite() {
                return Err("invalid edge weight".into());
            }
            let slot = source.get_mut(edge).ok_or("invalid source edge")?;
            if slot.replace(value).is_some_and(|v| v != value) {
                return Err("inconsistent edge weights".into());
            }
        }
        let mut used = vec![false; weights.len()];
        let mut origins = vec![None; target.edges.len()];
        let mut out = Vec::with_capacity(donors.len());
        for (&edge, &donor) in target.corner_edges.iter().zip(donors) {
            let mut weighted = None;
            let mut value = 0.;
            if let Some(i) = donor {
                value = *weights.get(i).ok_or("unknown weight donor")?;
                used[i] = true;
                if value > 0. {
                    weighted = Some(self.corner_edges[i]);
                }
            }
            let slot = origins.get_mut(edge).ok_or("invalid target edge")?;
            if slot.replace(weighted).is_some_and(|old| old != weighted) {
                return Err("conflicting weight donors".into());
            }
            out.push(value);
        }
        if weights.iter().zip(used).any(|(&w, seen)| w > 0. && !seen) {
            return Err("lost weighted side".into());
        }
        Ok(out)
    }
}

/// Return the outgoing corners on both sides of the interface between
/// marked and unmarked faces. Marked faces require manifold neighbors.
/// Ignore free borders of unmarked faces. Winding must be consistent.
///
/// ```
/// use sculta_core::boundary::interface_corners;
/// let rows=[&[0,1,2][..], &[1,0,3], &[2,1,3], &[0,2,3]];
/// assert_eq!(interface_corners(&rows,&[true,false,false,false]).unwrap(),[0,1,2,3,6,9]);
/// ```
pub fn interface_corners(rows: &[&[usize]], marked: &[bool]) -> Result<Vec<usize>, String> {
    if rows.len() != marked.len() {
        return Err("missing face marks".into());
    }
    let mut at = std::collections::HashMap::new();
    let mut index = 0;
    for (row, &mark) in rows.iter().zip(marked) {
        if row.len() < 3 {
            return Err("incomplete interface polygon".into());
        }
        for (u, v) in sides(row) {
            if u == v || at.insert((u, v), (index, mark)).is_some() {
                return Err("ambiguous directed edge".into());
            }
            index += 1;
        }
    }
    let mut result = Vec::new();
    for (&(u, v), &(i, inside)) in &at {
        if inside {
            let &(j, other) = at.get(&(v, u)).ok_or("missing interface neighbor")?;
            if !other {
                result.extend([i, j]);
            }
        }
    }
    result.sort_unstable();
    Ok(result)
}

/// Surviving original endpoints, in (source, output) order. A retained
/// triangular end is distinct from a point on a square profile.
pub struct BevelAncestry {
    pub centers: Vec<[usize; 2]>,
    pub retained: Option<[usize; 2]>,
    pub connected: bool,
}

/// Prove point coverage before sampling directed strip and terminal UVs.
/// Parent links are supplied in (output, source) order. A positional
/// coincidence alone cannot create a link.
pub fn bevel_ancestry(
    source: &[crate::math::Vec3],
    output: &[crate::math::Vec3],
    parents: &[[usize; 2]],
    edges: &[[usize; 2]],
    generated: &[(usize, Vec<usize>)],
    mapped_faces: &[usize],
    segments: usize,
    square: bool,
) -> Result<BevelAncestry, String> {
    use crate::spatial::{ContactScale, PointAgreement};
    use std::collections::HashSet;
    const INVALID: &str = "Unexpected bevel point ancestry";
    let count = edges.len().checked_mul(segments).ok_or(INVALID)?;
    if count == 0 || count > generated.len() || parents.len() > source.len().min(output.len()) {
        return Err(INVALID.into());
    }
    let (strips, patches) = generated.split_at(count);
    let triangle = strips.len() == 1 && patches.len() == 1 && patches[0].1.len() == 3;
    let mapped: HashSet<_> = mapped_faces.iter().copied().collect();
    if strips.iter().any(|(face, _)| mapped.contains(face)) {
        return Err(INVALID.into());
    }
    let endpoints: HashSet<_> = edges.iter().flatten().copied().collect();
    let fresh: HashSet<_> = (if segments > 1 { generated } else { strips })
        .iter()
        .flat_map(|(_, ring)| ring.iter().copied())
        .collect();
    if endpoints.iter().any(|&i| i >= source.len())
        || generated
            .iter()
            .any(|(_, ring)| ring.iter().any(|&j| j >= output.len()))
    {
        return Err(INVALID.into());
    }
    let mut seen = HashSet::new();
    let mut linked = HashSet::new();
    let mut candidates = Vec::new();
    for &[j, i] in parents {
        if i >= source.len() || j >= output.len() || !seen.insert(i) || !linked.insert(j) {
            return Err(INVALID.into());
        }
        if endpoints.contains(&i) {
            if (square && segments % 2 == 0 && fresh.contains(&j))
                || (triangle && !fresh.contains(&j) && patches[0].1.contains(&j))
            {
                candidates.push([i, j]);
            } else {
                return Err(INVALID.into());
            }
        } else if fresh.contains(&j) {
            return Err(INVALID.into());
        }
    }
    if triangle && (candidates.len() != 1 || mapped.contains(&patches[0].0)) {
        return Err("Unverified retained bevel endpoint".into());
    }
    if seen.union(&endpoints).count() != source.len()
        || linked.union(&fresh).count() != output.len()
    {
        return Err(INVALID.into());
    }
    if !candidates.is_empty()
        && ContactScale::point_agreement(source, output, &candidates, 0.)?
            .iter()
            .any(|v| *v != PointAgreement::Exact)
    {
        return Err(if triangle {
            "Unverified retained bevel endpoint"
        } else {
            INVALID
        }
        .into());
    }
    Ok(BevelAncestry {
        retained: if triangle { candidates.pop() } else { None },
        centers: candidates,
        connected: endpoints.len() != 2 * edges.len(),
    })
}

/// Collect [face, local corner, original vertex] for UV averaging.
/// Consecutive segments can repeat the same directed rail. Count that
/// rail once at each end, but keep every sample in the supplied strip
/// order. Junctions and trimmed polygons follow in mesh order.
pub fn weld_uv_samples(
    faces: &[Vec<usize>],
    rails: &[(usize, [usize; 2])],
    junctions: &mut [(usize, usize)],
    projected: &mut [usize],
) -> Result<Vec<[usize; 3]>, String> {
    use std::collections::{HashMap, HashSet};

    let mut distinct = HashSet::new();
    let mut endpoints = HashSet::new();
    let mut shared = HashSet::new();
    for &(_, edge) in rails {
        if distinct.insert(edge) {
            for vertex in edge {
                if !endpoints.insert(vertex) {
                    shared.insert(vertex);
                }
            }
        }
    }
    if shared.is_empty() {
        return Ok(Vec::new());
    }

    let mut visited = HashSet::new();
    let mut ring = |i: usize| {
        if !visited.insert(i) {
            return Err("duplicate UV contributor face");
        }
        faces.get(i).ok_or("missing UV contributor face")
    };
    let mut rows = Vec::new();
    let mut origins = HashMap::new();
    let mut add = |face, corner, point, origin| {
        if origins.insert(point, origin).is_some_and(|p| p != origin) {
            return Err("Conflicting bevel seam origins");
        }
        rows.push([face, corner, origin]);
        Ok(())
    };
    for &(face, [a, b]) in rails {
        let points = ring(face)?;
        if points.len() != 4 {
            return Err("expected a quadrilateral strip".into());
        }
        for (k, origin) in [a, a, b, b].into_iter().enumerate() {
            if shared.contains(&origin) {
                add(face, k, points[k], origin)?;
            }
        }
    }
    junctions.sort_unstable_by_key(|row| row.0);
    for &(face, origin) in junctions.iter() {
        for (k, &point) in ring(face)?.iter().enumerate() {
            add(face, k, point, origin)?;
        }
    }
    projected.sort_unstable();
    for &face in projected.iter() {
        for (k, point) in ring(face)?.iter().enumerate() {
            if let Some(&origin) = origins.get(point) {
                rows.push([face, k, origin]);
            }
        }
    }
    Ok(rows)
}

/// Check a complete ordered triangulation of quads. Each pair of consecutive
/// triangles must preserve all four outgoing edges of its parent exactly once.
/// The inserted diagonal is represented by two empty slots. The input labels
/// address the original flat corner array, not mesh vertices.
///
/// ```
/// use sculta_core::boundary::quad_split_sides;
/// let map=quad_split_sides(&[0,1,3,3,1,2]).unwrap();
/// assert_eq!(map,[Some(0),None,Some(3),None,Some(1),Some(2)]);
/// assert!(quad_split_sides(&[0,1,3,3,2,1]).is_err());
/// ```
pub fn quad_split_sides(corners: &[usize]) -> Result<Vec<Option<usize>>, String> {
    if corners.len() % 6 != 0 {
        return Err("missing triangle pair".into());
    }
    let mut out = Vec::with_capacity(corners.len());
    for (i, pair) in corners.chunks_exact(6).enumerate() {
        let mut used = [false; 4];
        if pair.iter().any(|k| k / 4 != i) {
            return Err("corner outside its quad".into());
        }
        for tri in pair.chunks_exact(3) {
            let mut diagonal = false;
            for (a, b) in sides(tri) {
                match (b % 4 + 4 - a % 4) % 4 {
                    1 if !used[a % 4] => {
                        used[a % 4] = true;
                        out.push(Some(a));
                    }
                    2 if !diagonal => {
                        diagonal = true;
                        out.push(None);
                    }
                    _ => return Err("inconsistent quad triangulation".into()),
                }
            }
            if !diagonal {
                return Err("missing diagonal".into());
            }
        }
    }
    Ok(out)
}

impl ComponentRemap {
    /// Verify the supplied corner labels against both meshes and the
    /// unchanged vertex correspondence before transferring edge values.
    pub fn split_side_sources(
        &self,
        before: &crate::mesh::PolyMesh,
        after: &crate::mesh::PolyMesh,
        corners: &[usize],
    ) -> Result<Vec<Option<usize>>, String> {
        if self.before != before.verts.len()
            || self.sources.len() != after.verts.len()
            || self.targets.len() != self.before
            || self.before != self.sources.len()
            || before.faces.len() * 2 != after.faces.len()
            || corners.len() != after.faces.len() * 3
            || before.faces.iter().any(|q| q.verts.len() != 4)
            || after.faces.iter().any(|q| q.verts.len() != 3)
        {
            return Err("expected a complete quad split".into());
        }
        for (&src, &dst) in &self.targets {
            let p = before.verts[src];
            if !p.is_finite() || p.to_array() != after.verts[dst].to_array() {
                return Err("split moved a vertex".into());
            }
        }
        let sides = quad_split_sides(corners)?;
        for (&id, &v) in corners
            .iter()
            .zip(after.faces.iter().flat_map(|f| f.verts.iter()))
        {
            let original = before.faces[id / 4].verts[id % 4];
            if self.sources.get(v) != Some(&Some(original)) {
                return Err("changed corner source".into());
            }
        }
        Ok(sides)
    }
}

/// A simple open border in cap winding, without a repeated closing vertex.
#[derive(Debug, PartialEq, Eq)]
pub struct CapLoop {
    /// Starts at the smallest vertex index.
    pub vertices: Vec<usize>,
    /// Face on the opposite side of each edge from i to (i + 1) % len.
    pub walls: Vec<usize>,
}

impl EdgeAdjacency {
    /// Trace all disjoint open borders in increasing order of first vertex.
    ///
    /// Call on the result of PolyMesh::build_adjacency. A closed surface
    /// returns an empty list. Rejects edges shared by more than two faces,
    /// inconsistent winding and borders meeting at a vertex. This is a
    /// topology query, not a planarity or self-intersection check.
    pub fn cap_loops(&self) -> Result<Vec<CapLoop>, String> {
        let mut next = BTreeMap::new();
        for (&(a, b), faces) in &self.edge_faces {
            let forward = self.directed_counts.get(&(a, b)).copied().unwrap_or(0);
            let reverse = self.directed_counts.get(&(b, a)).copied().unwrap_or(0);
            let (start, end) = match (faces.len(), forward, reverse) {
                (2, 1, 1) if faces[0] != faces[1] => continue,
                (1, 1, 0) => (b, a),
                (1, 0, 1) => (a, b),
                _ => return Err("cap loops: expected consistently oriented manifold edges".into()),
            };
            if next.insert(start, (end, faces[0])).is_some() {
                return Err("cap loops: borders share a vertex".into());
            }
        }
        let mut loops = Vec::new();
        while let Some((&start, _)) = next.first_key_value() {
            let mut vertices = Vec::new();
            let mut walls = Vec::new();
            let mut at = start;
            loop {
                let (to, wall) = next.remove(&at).ok_or("cap loops: incomplete border")?;
                vertices.push(at);
                walls.push(wall);
                at = to;
                if at == start {
                    break;
                }
            }
            loops.push(CapLoop { vertices, walls });
        }
        Ok(loops)
    }
}

/// Directed face and corner origins after disjoint triangle joins.
pub struct PlanarReduction {
    pub faces: Vec<Vec<usize>>,
    pub parents: Vec<Vec<usize>>,
    pub corners: Vec<usize>,
}

impl crate::mesh::PolyMesh {
    /// Preserve the candidate ranking of planar_triangle_joins. A seam in
    /// supplemental shading data vetoes that pair without selecting a new one.
    pub fn planar_reduction(
        &self,
        selection: &[usize],
        angle: f64,
        normals: &[[f32; 3]],
        colors: Option<&[[f32; 4]]>,
    ) -> Result<PlanarReduction, String> {
        let mut offsets = vec![0usize];
        for face in &self.faces {
            offsets.push(offsets.last().unwrap() + face.verts.len());
        }
        let count = offsets[self.faces.len()];
        if normals.len() != count || normals.iter().flatten().any(|v| !v.is_finite())
            || colors.is_some_and(|c| c.len() != count || c.iter().flatten().any(|v| !v.is_finite()))
        {
            return Err("invalid planar corner attributes".into());
        }
        let mut joins = vec![None; self.faces.len()];
        let mut removed = vec![false; self.faces.len()];
        for join in self.planar_triangle_joins(selection, angle)? {
            let [a, b] = join.faces;
            let seam = self.faces[a].verts.iter().enumerate().any(|(i, v)| {
                self.faces[b].verts.iter().position(|w| v == w).is_some_and(|j| {
                    let (l, r) = (offsets[a] + i, offsets[b] + j);
                    normals[l] != normals[r] || colors.is_some_and(|c| c[l] != c[r])
                })
            });
            if !seam {
                joins[a] = Some(join);
                removed[b] = true;
            }
        }
        let mut result = PlanarReduction {
            faces: Vec::new(),
            parents: Vec::new(),
            corners: Vec::with_capacity(count),
        };
        for (i, face) in self.faces.iter().enumerate() {
            if removed[i] {
                continue;
            }
            if let Some(join) = joins[i] {
                for ((f, k), v) in join.corners.into_iter().zip(join.verts) {
                    if self.faces[f].verts.get(k) != Some(&v) {
                        return Err("invalid planar corner ancestry".into());
                    }
                    result.corners.push(offsets[f] + k);
                }
                result.faces.push(join.verts.to_vec());
                result.parents.push(join.faces.to_vec());
            } else {
                result.corners.extend(offsets[i]..offsets[i + 1]);
                result.faces.push(face.verts.to_vec());
                result.parents.push(vec![i]);
            }
        }
        Ok(result)
    }
}

/// Join plan for a coplanar quad pair. Corners are (face, local corner)
/// pairs in input order, including both donors at each end of the seam.
#[derive(Debug, PartialEq, Eq)]
pub struct QuadJoin {
    pub vertices: [usize; 6],
    pub corners: [Vec<(usize, usize)>; 6],
}

impl crate::mesh::PolyMesh {
    /// Plan dissolution of one shared edge without dropping collinear rim
    /// vertices. Only convex, coplanar unions with matching face attributes
    /// and continuous corner data qualify. The angle limit is exclusive,
    /// in radians. Does not mutate the mesh or assign new lineage.
    ///
    /// Selection semantics reference Blender Authors, bmo_dissolve.cc,
    /// bmo_dissolve_faces_exec (fbe6228777e7, GPL-2.0-or-later).
    pub fn planar_quad_join(
        &self,
        faces: [usize; 2],
        angle_limit: f64,
    ) -> Result<QuadJoin, String> {
        if faces[0] == faces[1] || !(angle_limit > 0. && angle_limit <= std::f64::consts::PI) {
            return Err("select two different quads and a positive angle up to pi".into());
        }
        let mut patch = Self::new();
        for id in faces {
            let f = self.faces.get(id).ok_or("invalid quad index")?;
            if f.verts.len() != 4
                || f.verts.iter().enumerate().any(|(i, v)| {
                    f.verts[..i].contains(v) || !self.verts.get(*v).is_some_and(|p| p.is_finite())
                })
                || !matches!(f.uvs.len(), 0 | 4)
                || !matches!(f.colors.len(), 0 | 4)
                || !f.uvs.iter().flatten().all(|v| v.is_finite())
                || !f.colors.iter().flatten().all(|v| v.is_finite())
            {
                return Err("invalid quad positions or corner data".into());
            }
            patch.faces.push(f.clone());
        }
        let (a, b) = (&patch.faces[0], &patch.faces[1]);
        if a.mat_id != b.mat_id || a.tags != b.tags || a.surface != b.surface {
            return Err("incompatible quad attributes".into());
        }
        let shared: Vec<_> = a
            .verts
            .iter()
            .copied()
            .filter(|v| b.verts.contains(v))
            .collect();
        if shared.len() != 2 {
            return Err("select quads sharing exactly one edge".into());
        }
        let edge = crate::mesh::edge_key(shared[0], shared[1]);
        let adj = self.build_adjacency();
        let owners = adj.edge_faces.get(&edge).ok_or("missing shared edge")?;
        if owners.len() != 2 || !faces.iter().all(|id| owners.contains(id)) {
            return Err("expected a manifold shared edge".into());
        }
        let [mut border] = <[_; 1]>::try_from(patch.build_adjacency().cap_loops()?)
            .map_err(|_| "expected a single quad pair boundary")?;
        border.vertices[1..].reverse();
        let vertices: [usize; 6] = border
            .vertices
            .try_into()
            .map_err(|_| "invalid quad pair perimeter")?;
        let corners = vertices.map(|v| {
            faces
                .iter()
                .filter_map(|&id| {
                    self.faces[id]
                        .verts
                        .iter()
                        .position(|&p| p == v)
                        .map(|k| (id, k))
                })
                .collect::<Vec<_>>()
        });
        for donors in &corners {
            if let &[(_, i), (_, j)] = donors.as_slice() {
                if a.uvs.get(i) != b.uvs.get(j) || a.colors.get(i) != b.colors.get(j) {
                    return Err("cannot dissolve a corner seam".into());
                }
            }
        }
        let normal = self.face_normal(faces[0]);
        let other = self.face_normal(faces[1]);
        let angle = normal.cross(other).len().atan2(normal.dot(other));
        if !angle.is_finite()
            || angle >= angle_limit
            || normal.len_sq() < 0.99
            || other.len_sq() < 0.99
        {
            return Err("invalid quad normals or angle limit exceeded".into());
        }
        let p = vertices.map(|v| self.verts[v] - self.verts[vertices[0]]);
        let extent = p.iter().map(|d| d.len()).fold(0., f64::max);
        let eps = 1e-10 * extent;
        if !extent.is_finite() || p.iter().any(|d| d.dot(normal).abs() > eps) {
            return Err("expected coplanar quads".into());
        }
        for i in 0..6 {
            let edge = p[(i + 1) % 6] - p[i];
            let length = edge.len();
            if length <= eps
                || p.iter()
                    .any(|&v| edge.cross(v - p[i]).dot(normal) < -eps * length)
            {
                return Err("expected a convex quad pair perimeter".into());
            }
        }
        Ok(QuadJoin { vertices, corners })
    }
}

/// Relative face orientation for one edge-connected component.
#[derive(Debug, PartialEq, Eq)]
pub struct WindingComponent {
    /// Input face indices in ascending order.
    pub faces: Vec<usize>,
    /// True when every edge in this component has two incident faces.
    pub closed: bool,
}

/// A topology-only plan. No point, face or corner data is rewritten.
#[derive(Debug, PartialEq, Eq)]
pub struct WindingPlan {
    pub components: Vec<WindingComponent>,
    /// Indexed by input face. The lowest face in each component stays fixed.
    pub flip: Vec<bool>,
}

/// Plan consistent polygon winding without welding, filling or changing indices.
///
/// Pass each polygon once, without a repeated closing vertex. The caller chooses
/// the final polarity of each component (e.g. by signed volume for closed solids).
/// Rejects repeated vertices, edges with more than two owners and contradictory
/// orientations. Does not check geometry or vertex fan connectivity.
pub fn winding_plan(rings: &[&[usize]]) -> Result<WindingPlan, String> {
    let mut seen = std::collections::HashSet::new();
    for ring in rings {
        seen.clear();
        if ring.len() < 3 || ring.iter().any(|&v| !seen.insert(v)) {
            return Err("winding requires simple polygons".into());
        }
    }
    let (mut plan, conflict) = propagate_winding(rings);
    if let Some(message) = conflict {
        return Err(message.into());
    }
    for component in &mut plan.components {
        component.faces.sort_unstable();
    }
    Ok(plan)
}

// Shared with repair_mesh stage 5, which keeps its best-effort traversal
// even when a strict topology query would reject the input.
pub(crate) fn propagate_winding(rings: &[&[usize]]) -> (WindingPlan, Option<&'static str>) {
    use crate::mesh::edge_key;
    use std::collections::{HashMap, VecDeque};

    let mut edges = HashMap::<_, Vec<_>>::new();
    for (fi, &ring) in rings.iter().enumerate() {
        for (i, &u) in ring.iter().enumerate() {
            let v = ring[(i + 1) % ring.len()];
            edges.entry(edge_key(u, v)).or_default().push((fi, u < v));
        }
    }
    let mut neighbors = vec![Vec::new(); rings.len()];
    let mut border = vec![false; rings.len()];
    let mut conflict = None;
    for owners in edges.values() {
        if let &[(a, da), (b, db)] = owners.as_slice() {
            // Adjacent faces must traverse their common edge in opposite directions.
            neighbors[a].push((b, da == db));
            neighbors[b].push((a, da == db));
        } else {
            if owners.len() > 2 {
                conflict = Some("winding requires at most two faces per edge");
            }
            for &(i, _) in owners {
                border[i] = true;
            }
        }
    }

    let mut components = Vec::new();
    let mut visited = vec![false; rings.len()];
    let mut flip = vec![false; rings.len()];
    for start in 0..rings.len() {
        if visited[start] {
            continue;
        }
        let mut faces = Vec::new();
        let mut closed = true;
        let mut queue = VecDeque::from([start]);
        visited[start] = true;
        while let Some(u) = queue.pop_front() {
            faces.push(u);
            closed &= !border[u];
            for &(v, same) in &neighbors[u] {
                let required = flip[u] ^ same;
                if !visited[v] {
                    visited[v] = true;
                    flip[v] = required;
                    queue.push_back(v);
                } else if flip[v] != required {
                    conflict = Some("contradictory winding around a face cycle");
                }
            }
        }
        components.push(WindingComponent { faces, closed });
    }
    (WindingPlan { components, flip }, conflict)
}

/// Connected sets of faces sharing at least one vertex label. Unlike
/// edge-connected shells, two fans touching at one point belong to the
/// same group. Equal coordinates with different labels are irrelevant.
/// Groups are largest first, breaking ties by first face.
///
/// ```
/// use sculta_core::boundary::vertex_face_groups;
/// let rows = [[0,1,2], [4,5,6], [7,8,4]];
/// let groups = vertex_face_groups(9, rows.iter().map(|q| q.as_slice())).unwrap();
/// assert_eq!(groups, [vec![1,2], vec![0]]);
/// ```
pub fn vertex_face_groups<'a>(
    vertex_count: usize,
    faces: impl IntoIterator<Item = &'a [usize]>,
) -> Result<Vec<Vec<usize>>, String> {
    let mut neighbors: Vec<Vec<usize>> = Vec::new();
    let mut last = std::collections::HashMap::<usize, usize>::new();
    for row in faces {
        if row.len() < 3 {
            return Err("expected polygon faces".into());
        }
        let current = neighbors.len();
        neighbors.push(Vec::new());
        for &v in row {
            if v >= vertex_count {
                return Err("unknown vertex label".into());
            }
            // A chain per vertex suffices, even at a high-valence pole.
            if let Some(previous) = last.insert(v, current) {
                if previous != current {
                    neighbors[previous].push(current);
                    neighbors[current].push(previous);
                }
            }
        }
    }
    let ids: Vec<_> = (0..neighbors.len()).collect();
    let mut groups = crate::uv::split_connected_components(&ids, &neighbors);
    for group in &mut groups {
        group.sort_unstable();
    }
    groups.sort_by_key(|g| std::cmp::Reverse(g.len()));
    Ok(groups)
}

/// Reusable scratch space for triangulating independent ordered rings.
/// Triangles index input corners. Quads prefer diagonal 1-3 on equal
/// lengths. The original polygon and its corner data remain unchanged.
///
/// ```
/// use sculta_core::boundary::CornerTriangulator;
/// let mut t = CornerTriangulator::default();
/// let face = [[0.,0.,0.], [4.,0.,0.], [4.,2.,0.], [2.,2.,0.]];
/// assert_eq!(t.triangles(&face).unwrap().as_slice(), &[[0,1,3],[3,1,2]]);
/// assert!(t.triangles(&[face[0],face[2],face[1],face[3]]).is_err());
/// ```
pub struct CornerTriangulator {
    mesh: crate::mesh::PolyMesh,
}

impl Default for CornerTriangulator {
    fn default() -> Self {
        let mut mesh = crate::mesh::PolyMesh::new();
        mesh.add_face([0, 1, 2, 3], 0, None);
        Self { mesh }
    }
}

impl CornerTriangulator {
    /// Use the mesh triangulator for diagonal choice and ear clipping.
    /// Reject a collapsed or reversed triangle instead of emitting it.
    pub fn triangles(
        &mut self,
        points: &[[f64; 3]],
    ) -> Result<smallvec::SmallVec<[[usize; 3]; 2]>, String> {
        self.ordered_triangles(points, true)
    }

    /// Keep a folded face on the original mesh diagonal, including ties.
    /// A rotated first corner is only suitable for a new polygon.
    pub(crate) fn ordered_triangles(
        &mut self,
        points: &[[f64; 3]],
        rotate_quad: bool,
    ) -> Result<smallvec::SmallVec<[[usize; 3]; 2]>, String> {
        use crate::math::Vec3;
        let n = points.len();
        if n < 3 || points.iter().flatten().any(|v| !v.is_finite()) {
            return Err("invalid polygon samples".into());
        }
        let mesh = &mut self.mesh;
        mesh.verts.clear();
        mesh.verts
            .extend(points.iter().copied().map(Vec3::from_array));
        let ring = &mut mesh.faces[0].verts;
        ring.clear();
        ring.extend(0..n);
        if n == 4 && rotate_quad {
            // Present the preferred diagonal first to the existing tie rule.
            ring.rotate_left(1);
        }
        let mut out = mesh.triangulate_face_corners(0);
        if out.len() != n - 2 {
            return Err("incomplete polygon fill".into());
        }
        if n == 4 {
            let pair = if (out[0] == [0, 1, 2]) == rotate_quad {
                [[0, 1, 3], [3, 1, 2]]
            } else {
                [[1, 2, 0], [0, 2, 3]]
            };
            out.copy_from_slice(&pair);
        } else if n > 4 {
            for ear in &mut out[..n - 3] {
                ear.rotate_left(1);
            }
        }
        let normal = mesh.face_normal(0);
        for &[a, b, c] in &out {
            let area = (mesh.verts[b] - mesh.verts[a])
                .cross(mesh.verts[c] - mesh.verts[a])
                .dot(normal);
            if !area.is_finite() || area <= 0. {
                return Err("invalid triangle orientation".into());
            }
        }
        Ok(out)
    }
}

/// Resolve draw triangles expressed in a flattened array of polygon
/// corners. Triangle order is independent of polygon order. Each polygon
/// must contribute exactly n-2 rows and own all three corners of each.
pub fn triangle_owners(
    sizes: &[u32],
    corner_count: usize,
    triangles: &[[u32; 3]],
) -> Result<Vec<usize>, String> {
    let count = sizes.iter().try_fold(0usize, |sum, &n| {
        if n >= 3 {
            sum.checked_add(n as usize)
        } else {
            None
        }
    });
    if corner_count > u32::MAX as usize
        || count != Some(corner_count)
        || corner_count.checked_sub(sizes.len() * 2) != Some(triangles.len())
    {
        return Err("invalid polygon corner layout".into());
    }
    let owners: Vec<_> = sizes
        .iter()
        .enumerate()
        .flat_map(|(i, &n)| std::iter::repeat_n(i, n as usize))
        .collect();
    let mut remaining: Vec<_> = sizes.iter().map(|n| n - 2).collect();
    let mut result = Vec::with_capacity(triangles.len());
    for &[a, b, c] in triangles {
        let Some(&face) = owners.get(a as usize) else {
            return Err("unknown triangle corner".into());
        };
        if a == b
            || b == c
            || c == a
            || owners.get(b as usize) != Some(&face)
            || owners.get(c as usize) != Some(&face)
            || remaining[face] == 0
        {
            return Err("invalid triangle ownership".into());
        }
        remaining[face] -= 1;
        result.push(face);
    }
    Ok(result)
}

/// Validate a replacement corner index stream without changing the polygon mesh.
/// A different diagonal is allowed only on a planar, strictly convex quad.
pub fn verify_draw_replacement(
    mesh: &crate::mesh::PolyMesh,
    before: &[[u32; 3]],
    after: &[[u32; 3]],
) -> Result<(), String> {
    let points: Vec<_> = mesh.verts.iter().map(|p| p.to_f32_array()).collect();
    let mut sizes = Vec::with_capacity(mesh.faces.len());
    let mut labels = Vec::new();
    let mut positions = Vec::new();
    for face in &mesh.faces {
        sizes.push(face.verts.len() as u32);
        for &v in &face.verts {
            let p = points.get(v).ok_or("Unknown polygon vertex")?;
            labels.push(v as u32);
            positions.push(*p);
        }
    }
    let read = |indices| draw_corner_order(&points, &sizes, &labels, &positions, indices);
    let initial = read(before)?;
    let saved = read(after)?;
    let directed = |row: &[u32]| {
        let mut order: Vec<_> = row
            .chunks_exact(3)
            .map(|t| {
                let [a, b, c] = [t[0], t[1], t[2]];
                [a, b, c].min([b, c, a]).min([c, a, b])
            })
            .collect();
        order.sort_unstable();
        order
    };
    for (i, (a, b)) in initial.iter().zip(&saved).enumerate() {
        if directed(a) == directed(b) {
            continue;
        }
        let forward = |row: &[u32]| {
            row.chunks_exact(3)
                .any(|t| (0..3).any(|j| t[j] == 0 && t[(j + 1) % 3] == 1))
        };
        if sizes[i] != 4
            || forward(a) != forward(b)
            || !crate::quad_ring::planar_convex_quad(mesh, i)
        {
            return Err("Incompatible triangle winding or diagonal".into());
        }
    }
    Ok(())
}

/// Bind interleaved draw triangles to the original polygon corners.
/// Return local indices per face in draw order without retriangulating.
/// The input uses one position per corner, in polygon order.
///
/// ```
/// use sculta_core::boundary::draw_corner_order;
/// let p = [[0.,0.,0.], [1.,0.,0.], [1.,1.,0.], [0.,1.,0.]];
/// let read = |t: &[[u32;3]]| draw_corner_order(&p, &[4], &[0,1,2,3], &p, t);
/// assert_eq!(read(&[[2,1,0],[0,3,2]]).unwrap()[0], [2,1,0,0,3,2]);
/// assert!(read(&[[2,1,0],[2,1,0]]).is_err());
/// ```
pub fn draw_corner_order(
    points: &[[f32; 3]],
    sizes: &[u32],
    labels: &[u32],
    positions: &[[f32; 3]],
    triangles: &[[u32; 3]],
) -> Result<Vec<Vec<u32>>, String> {
    use std::collections::HashSet;
    if labels.len() != positions.len()
        || sizes.iter().map(|&s| s as u64).sum::<u64>() != labels.len() as u64
        || labels
            .iter()
            .zip(positions)
            .any(|(&i, p)| points.get(i as usize) != Some(p) || p.iter().any(|v| !v.is_finite()))
    {
        return Err("draw vertex does not match polygon corner".into());
    }
    let rows = triangle_owners(sizes, labels.len(), triangles)?;
    let mut offsets = Vec::with_capacity(sizes.len());
    let mut count = 0;
    for &n in sizes {
        offsets.push(count);
        count += n;
    }
    let mut out: Vec<Vec<u32>> = sizes
        .iter()
        .map(|&n| Vec::with_capacity(3 * (n as usize - 2)))
        .collect();
    for (tri, i) in triangles.iter().zip(rows) {
        for &v in tri {
            out[i].push(v - offsets[i]);
        }
    }
    let mut sides = HashSet::new();
    for (&n, row) in sizes.iter().zip(&out) {
        sides.clear();
        for t in row.chunks_exact(3) {
            for j in 0..3 {
                let (u, v) = (t[j], t[(j + 1) % 3]);
                if u == v || !sides.insert((u, v)) {
                    return Err("invalid directed triangle sides".into());
                }
            }
        }
        let forward = sides.contains(&(0, 1));
        for i in 0..n {
            let j = (i + 1) % n;
            if !sides.remove(&if forward { (i, j) } else { (j, i) }) {
                return Err("missing polygon side".into());
            }
        }
        if sides.iter().any(|&(u, v)| !sides.contains(&(v, u))) {
            return Err("unpaired interior side".into());
        }
    }
    Ok(out)
}

/// Group polygon soup by shared edges on a caller-specified XYZ and UV grid.
/// Use uv::indexed_islands instead when vertex IDs and seam flags are known.
/// This infers connectivity from samples alone, so overlapping copies with
/// the same charts will join. The grid scale is cells per unit on each axis.
/// Both endpoints must match, in either direction. No samples are modified.
///
/// ```
/// use sculta_core::boundary::soup_charts;
/// let xyz = [[0.,0.,0.], [1.,0.,0.], [0.,1.,0.],
///            [0.,1.,0.], [1.,0.,0.], [1.,1.,0.]];
/// let mut uv = xyz.map(|[x,y,_]| [x,y]);
/// assert_eq!(soup_charts(&[3,3], &xyz, &uv, 100.).unwrap(), [vec![0,1]]);
/// uv[3][0] = 0.02;
/// assert_eq!(soup_charts(&[3,3], &xyz, &uv, 100.).unwrap().len(), 2);
/// ```
pub fn soup_charts(
    sizes: &[u32],
    positions: &[[f64; 3]],
    uv: &[[f64; 2]],
    scale: f64,
) -> Result<Vec<Vec<usize>>, String> {
    use std::collections::HashMap;
    if positions.len() != uv.len() || !scale.is_finite() || scale <= 0.0 {
        return Err("invalid corner streams or grid scale".into());
    }
    let cell = |x: f64| -> Result<i64, String> {
        let product = scale * x;
        if !product.is_finite() || product.abs() >= (1u64 << 52) as f64 {
            return Err("sample outside grid".into());
        }
        // Compare the exact product to the midpoint, including a possible
        // rounding error in the first multiplication.
        let lower = product.floor();
        let delta = scale.mul_add(x, -(lower + 0.5));
        let base = lower as i64;
        Ok(base + i64::from(delta > 0.0 || (delta == 0.0 && base & 1 != 0)))
    };
    let mut samples = HashMap::new();
    let mut sides = HashMap::new();
    let mut labels = Vec::with_capacity(uv.len());
    for &size in sizes {
        let width = size as usize;
        let first = labels.len();
        if width < 3 || width > uv.len() - first {
            return Err("invalid face size".into());
        }
        for i in first..first + width {
            let [x, y, z] = positions[i];
            let [u, v] = uv[i];
            let key = [cell(x)?, cell(y)?, cell(z)?, cell(u)?, cell(v)?];
            let next = samples.len();
            labels.push(*samples.entry(key).or_insert(next));
        }
        let mut previous = labels[first + width - 1];
        for id in &mut labels[first..] {
            let current = *id;
            let pair = (previous.min(current), previous.max(current));
            let next = sides.len();
            *id = *sides.entry(pair).or_insert(next);
            previous = current;
        }
    }
    if labels.len() != uv.len() {
        return Err("unassigned samples".into());
    }
    drop(samples);
    let edge_count = sides.len();
    drop(sides);
    let mut rest = labels.as_slice();
    vertex_face_groups(edge_count, sizes.iter().map(|&n| {
        let (row, tail) = rest.split_at(n as usize);
        rest = tail;
        row
    }))
}

/// Compute a flat normal per polygon for a packed draw stream. Check each
/// constituent triangle against both the full and packed face normal.
/// The area floor is measured in squared length units on the cross product.
/// Supply triangle indices into contiguous face corners, in polygon winding.
///
/// ```
/// use sculta_core::boundary::checked_flat_normals;
/// let mut p = [[0.,0.,0.], [2.,0.,0.], [2.,1.,0.], [0.,1.,0.]];
/// let t = [[0,1,2], [0,2,3]];
/// let run = |p: &[[f32;3]]| checked_flat_normals(p, &[4], &[0,1,2,3], &t, 1e-12);
/// assert_eq!(run(&p).unwrap(), [[0.,0.,1.]]);
/// p[3] = [1.,0.5,0.]; // only the second triangle collapses
/// assert!(run(&p).is_err());
/// p[3] = [1.,0.25,0.]; // positive total area, second triangle reversed
/// assert!(run(&p).is_err());
/// ```
pub fn checked_flat_normals(
    points: &[[f32; 3]],
    sizes: &[u32],
    labels: &[u32],
    triangles: &[[u32; 3]],
    min_cross: f64,
) -> Result<Vec<[f32; 3]>, String> {
    use crate::{PolyMesh, math::Vec3};
    if sizes.is_empty() || !min_cross.is_finite() || min_cross < 0. {
        return Err("expected faces and a nonnegative area threshold".into());
    }
    let corners = labels.iter().map(|&id| {
        points.get(id as usize).copied().ok_or("invalid point index")
    }).collect::<Result<Vec<_>, _>>()?;
    let rows = draw_corner_order(points, sizes, labels, &corners, triangles)?;
    let mut mesh = PolyMesh::new();
    mesh.verts = points.iter().map(|p| Vec3::from_array(p.map(f64::from))).collect();
    let mut normals = Vec::with_capacity(rows.len());
    let mut start = 0;
    for (row, &n) in rows.iter().zip(sizes) {
        let end = start + n as usize;
        let ring: smallvec::SmallVec<[usize; 4]> =
            labels[start..end].iter().map(|&id| id as usize).collect();
        let face = mesh.add_face(ring, 0, None);
        let unit = mesh.face_normal(face);
        let packed = unit.to_array().map(|x| x as f32);
        let rounded = Vec3::from_array(packed.map(f64::from));
        let position = |i: u32| mesh.verts[labels[start + i as usize] as usize];
        for t in row.chunks_exact(3) {
            let a = position(t[0]);
            let cross = (position(t[1]) - a).cross(position(t[2]) - a);
            if cross.len() < min_cross || cross.dot(unit) <= 0. || cross.dot(rounded) <= 0. {
                return Err("degenerate or reversed triangle in flat face".into());
            }
        }
        normals.push(packed);
        start = end;
    }
    Ok(normals)
}

/// Twice the oriented area of a polygon, in the input precision. Use
/// the first vertex as origin to reduce cancellation, or keep the input
/// frame to match previously sampled coordinates. The magnitude gives
/// twice the projected area even when the ring is not flat.
///
/// ```
/// use sculta_core::boundary::polygon_vector;
/// let p = [[1f32,1.,2.], [3.,1.,2.], [3.,2.,2.], [1.,2.,2.]];
/// assert_eq!(polygon_vector(p, true), [0.,0.,4.]);
/// assert_eq!(sculta_core::boundary::quad_vector(p), [0.,0.,4.]);
/// assert_eq!(polygon_vector(p.into_iter().rev(), false), [0.,0.,-4.]);
/// ```
pub fn polygon_vector<T>(ring: impl IntoIterator<Item = [T; 3]>, local: bool) -> [T; 3]
where
    T: Copy + Default + std::ops::Sub<Output = T> + std::ops::Mul<Output = T> + std::ops::AddAssign,
{
    let mut points = ring.into_iter();
    let mut sum = [T::default(); 3];
    let Some(origin) = points.next() else { return sum };
    let translate = |p: [T; 3]| if local { difference(p, origin) } else { p };
    let mut prev = if local {
        let Some(p) = points.next() else { return sum };
        translate(p)
    } else {
        origin
    };
    for next in points.map(translate).chain((!local).then_some(origin)) {
        for (total, x) in sum.iter_mut().zip(vector_product(prev, next)) {
            *total += x;
        }
        prev = next;
    }
    sum
}

/// Oriented double area of a quad using its two diagonals. This can
/// differ in the last bits from a sum of triangle area vectors.
pub fn quad_vector<T>([a, b, c, d]: [[T; 3]; 4]) -> [T; 3]
where
    T: Copy + std::ops::Sub<Output = T> + std::ops::Mul<Output = T>,
{
    vector_product(difference(c, a), difference(d, b))
}

fn difference<T: Copy + std::ops::Sub<Output = T>, const N:usize>(a: [T; N], b: [T; N]) -> [T; N] {
    std::array::from_fn(|i| a[i] - b[i])
}

fn vector_product<T>([x, y, z]: [T; 3], [u, v, w]: [T; 3]) -> [T; 3]
where
    T: Copy + std::ops::Sub<Output = T> + std::ops::Mul<Output = T>,
{
    [y * w - z * v, z * u - x * w, x * v - y * u]
}

/// All directed uses of a polygon edge, in face order. Each boolean is true
/// when the face follows the ascending endpoint labels.
#[derive(Debug)]
pub struct DirectedEdge {
    pub ends: [usize; 2],
    pub uses: Vec<(usize, bool)>,
}

/// Read face directions without welding points or choosing a triangulation.
/// The second result maps every outgoing corner to an edge in first-use order.
pub fn directed_edges(rows: &[&[usize]]) -> Result<(Vec<DirectedEdge>, Vec<usize>), String> {
    let mut edges = Vec::<DirectedEdge>::new();
    let mut corners = Vec::new();
    let mut start = rows.iter().flat_map(|row| row.iter());
    ordered_pairs(rows.iter().copied(), |face, id, ends| {
        if edges.len() == id {
            edges.push(DirectedEdge { ends, uses: Vec::new() });
        }
        edges[id].uses.push((face, start.next() == Some(&ends[0])));
        corners.push(id);
    })?;
    Ok((edges, corners))
}

impl DirectedEdge {
    /// Edge length and optional signed fold in radians. The magnitude is
    /// the angle between the two supplied face normals. Only the sign uses
    /// the edge direction, even on warped faces. Requires opposite traversals
    /// and a defined bend direction for a nonzero fold.
    ///
    /// ```
    /// use sculta_core::{boundary::directed_edges, math::Vec3};
    /// let (e, _) = directed_edges(&[&[0,1,2], &[1,0,3]]).unwrap();
    /// let normals = [Vec3::Z, Vec3::new(1.,-1.,1.)];
    /// let (length, fold) = e[0].measure(&[Vec3::ZERO, Vec3::X], &normals).unwrap();
    /// assert_eq!(length, 1.);
    /// let expected = 2_f64.sqrt().atan();
    /// assert!((fold.unwrap() - expected).abs() < 1e-14);
    /// let (_, reversed) = e[0].measure(&[Vec3::X, Vec3::ZERO], &normals).unwrap();
    /// assert!((reversed.unwrap() + expected).abs() < 1e-14);
    /// ```
    pub fn measure(&self, points: &[crate::math::Vec3], normals: &[crate::math::Vec3])
        -> Result<(f64, Option<f64>), String> {
        let [u,v] = self.ends;
        let edge = *points.get(v).ok_or("missing endpoint")? - *points.get(u).ok_or("missing endpoint")?;
        let length = edge.len();
        if !length.is_finite() {
            return Err("invalid edge length".into());
        }
        let &[(i, forward), (j, other)] = self.uses.as_slice() else {
            return Ok((length, None));
        };
        if i == j || forward == other || length == 0. {
            return Ok((length, None));
        }
        let a = *normals.get(i).ok_or("missing first normal")?;
        let b = *normals.get(j).ok_or("missing second normal")?;
        if !a.is_finite() || !b.is_finite() {
            return Err("invalid orientation".into());
        }
        let (a,b) = (a.normalized(), b.normalized());
        if a.len_sq() == 0. || b.len_sq() == 0. {
            return Ok((length, None));
        }
        let cross = a.cross(b);
        let direction = cross.dot(edge) * if forward { 1. } else { -1. };
        let angle = cross.len().atan2(a.dot(b));
        if direction == 0. && angle != 0. {
            return Ok((length, None));
        }
        Ok((length, Some(angle.copysign(direction))))
    }
}

use crate::math::Vec3 as BoundaryPoint;

/// Compare packed scalar channels in storage precision. For channels with
/// a zero sentinel, an entirely blank reconstruction cannot attest nonzero data.
pub fn packed_samples_agree(
    actual: &[f32],
    expected: &[f32],
    absolute: f32,
    relative: f32,
    reject_blank: bool,
) -> bool {
    if actual.len() != expected.len()
        || ![absolute, relative].iter().all(|v| v.is_finite() && *v >= 0.)
    {
        return false;
    }
    let mut present = false;
    let mut required = false;
    for (&a, &b) in actual.iter().zip(expected) {
        if !a.is_finite() || !b.is_finite() || (a - b).abs() > absolute + relative * b.abs() {
            return false;
        }
        present |= a != 0.;
        required |= b != 0.;
    }
    !reject_blank || present || !required
}

/// Compare each quad's corner samples against its first directed triangle.
/// Relative tolerance applies to the reference component, including its sign.
pub fn flat_panel_samples(
    panels: &[[[f64; 3]; 4]],
    normals: &[[f64; 3]],
    absolute: f64,
    relative: f64,
) -> Result<bool, String> {
    if panels.is_empty()
        || panels.len().checked_mul(4) != Some(normals.len())
        || ![absolute, relative].iter().all(|t| t.is_finite() && *t >= 0.)
    {
        return Err("invalid panel normal samples".into());
    }
    for (panel, rows) in panels.iter().zip(normals.chunks_exact(4)) {
        let axis = PolygonFrame::measure(&panel[..3], true, 1e-14)?.normal.to_array();
        for row in rows {
            for (&sample, expected) in row.iter().zip(axis) {
                if !sample.is_finite() || (sample - expected).abs() > absolute + relative * expected.abs() {
                    return Ok(false);
                }
            }
        }
    }
    Ok(true)
}

/// Polygon frame before any display split. The center is the arithmetic
/// vertex mean, not the area centroid. Magnitude is twice projected area.
#[derive(Clone, Copy, Debug)]
pub struct PolygonFrame {
    pub center: BoundaryPoint,
    pub normal: BoundaryPoint,
    pub magnitude: f64,
}

impl PolygonFrame {
    /// Use local coordinates for small loops far from the origin. A zero
    /// area loop keeps a zero normal so inspection can diagnose it.
    pub fn measure(points: &[[f64; 3]], local: bool, floor: f64) -> Result<Self, String> {
        if points.len() < 3 || !floor.is_finite() || floor <= 0. {
            return Err("invalid polygon frame".into());
        }
        let sum = points.iter().fold(BoundaryPoint::ZERO, |s, &p| {
            s + BoundaryPoint::from_array(p)
        });
        let vector = BoundaryPoint::from_array(polygon_vector(points.iter().copied(), local));
        let magnitude = vector.len();
        if !sum.is_finite() || !magnitude.is_finite() {
            return Err("nonfinite polygon frame".into());
        }
        Ok(Self {
            center: sum / points.len() as f64,
            normal: vector / magnitude.max(floor),
            magnitude,
        })
    }

    /// Orientation relative to a ray, including perpendicular and degenerate cases.
    pub fn facing(&self, ray: BoundaryPoint) -> i8 {
        if self.normal.dot(ray) > 0. { -1 } else { 1 }
    }

    /// Maximum absolute distance to the plane through the vertex mean.
    pub fn deviation(&self, points: &[[f64; 3]]) -> f64 {
        points
            .iter()
            .map(|&p| {
                (BoundaryPoint::from_array(p) - self.center)
                    .dot(self.normal)
                    .abs()
            })
            .fold(0., f64::max)
    }

    /// Minimum signed turn relative to this frame, including the closing
    /// corner. Returns zero for edges shorter than the supplied threshold.
    pub fn minimum_turn(&self, points: &[[f64; 3]], min_edge: f64) -> f64 {
        let n = points.len();
        if n < 3 {
            return 0.;
        }
        let edge = |i| BoundaryPoint::from_array(difference(points[(i + 1) % n], points[i]));
        let last = edge(n - 1);
        if last.len() == 0. {
            return 0.;
        }
        let mut previous = last / last.len();
        let mut minimum = 1_f64;
        for i in 0..n {
            let next = edge(i);
            let length = next.len();
            if length < min_edge || length == 0. {
                return 0.;
            }
            let direction = next / length;
            minimum = minimum.min(previous.cross(direction).dot(self.normal));
            previous = direction;
        }
        minimum
    }
}

/// Angle in radians between the two displayed triangles. Keep the supplied
/// split, including its traversal. A reversed triangle must remain visible
/// to the caller as a fold. The index pair is local to the original quad.
///
/// ```
/// use sculta_core::boundary::{PolygonFrame, quad_fold};
/// let q = [[0.,0.,0.],[2.,0.,0.],[2.,1.,1.],[0.,1.,0.]];
/// let f = PolygonFrame::measure(&q, true, 1e-14).unwrap();
/// assert!(f.deviation(&q) > 0. && f.minimum_turn(&q, 0.) > 0.);
/// let (edge, a) = quad_fold(&q, [[0,1,2],[2,3,0]]).unwrap();
/// assert_eq!(edge, [0,2]);
/// let (_, b) = quad_fold(&q, [[0,1,3],[3,1,2]]).unwrap();
/// assert!((a-b).abs() > 0.01);
/// assert!(quad_fold(&q, [[0,1,2],[0,2,1]]).is_err());
/// ```
pub fn quad_fold(
    points: &[[f64; 3]; 4],
    pair: [[usize; 3]; 2],
) -> Result<([usize; 2], f64), String> {
    let mut counts = [0; 4];
    let mut normals = [BoundaryPoint::ZERO; 2];
    for (tri, normal) in pair.into_iter().zip(&mut normals) {
        for i in tri {
            *counts.get_mut(i).ok_or("invalid quad corner")? += 1;
        }
        let [a, b, c] = tri;
        if a == b || b == c || c == a {
            return Err("repeated triangle corner".into());
        }
        *normal = PolygonFrame::measure(&tri.map(|i| points[i]), true, 1e-14)?.normal;
    }
    let diagonal = match counts {
        [2, 1, 2, 1] => [0, 2],
        [1, 2, 1, 2] => [1, 3],
        _ => return Err("invalid quad split".into()),
    };
    Ok((diagonal, normals[0].dot(normals[1]).clamp(-1., 1.).acos()))
}

/// Error box for two independently rounded single precision samples.
/// Separate coordinate bounds prevent distant geometry along one axis
/// from hiding a mismatch on another.
#[derive(Clone, Copy)]
pub struct PackingError(BoundaryPoint);

/// Blend ordered trim samples only at a unique shared vertex with exact
/// UV agreement. A second common vertex is ambiguous even across a seam.
pub fn shared_trim_uv(
    mesh: &crate::mesh::PolyMesh,
    samples: impl ExactSizeIterator<Item = (usize, Option<[f32; 2]>)> + Clone,
) -> Option<[f32; 2]> {
    let count = samples.len();
    if count < 3 {
        return None;
    }
    let first = mesh.faces.get(samples.clone().next()?.0)?;
    let vertex = shared_vertex(samples.clone().map(|(id, _)| {
        mesh.faces
            .get(id)
            .map_or(&[][..], |face| face.verts.as_slice())
    }))?;
    let at = |face: &crate::mesh::Face| {
        let index = face.verts.iter().position(|&v| v == vertex)?;
        face.uvs.get(index).copied()
    };
    let reference = at(first)?;
    let mut total = [0.; 2];
    for (id, sample) in samples {
        let [u, v] = sample?;
        let face = mesh.faces.get(id)?;
        if at(face)? != reference || !u.is_finite() || !v.is_finite() {
            return None;
        }
        total[0] += f64::from(u);
        total[1] += f64::from(v);
    }
    Some(total.map(|x| (x / count as f64) as f32))
}

fn exceeds_height(displacement: BoundaryPoint, normal: BoundaryPoint, limit: f64) -> bool {
    displacement.dot(normal).abs() > limit
}

/// Return the corner index only when one sample lies outside the closed
/// slab about the supplied plane. The normal must be unit length.
pub fn unique_plane_outlier(
    points: &[BoundaryPoint],
    origin: BoundaryPoint,
    normal: BoundaryPoint,
    tolerance: f64,
) -> Option<usize> {
    if !origin.is_finite() || !normal.is_finite() || !tolerance.is_finite() || tolerance < 0. {
        return None;
    }
    let mut corner = None;
    for (index, &p) in points.iter().enumerate() {
        if !p.is_finite() {
            return None;
        }
        if exceeds_height(p - origin, normal, tolerance) {
            if corner.is_some() {
                return None;
            }
            corner = Some(index);
        }
    }
    corner
}

/// Verify that a single extra station slides strictly within a straight
/// axis-aligned side. The caller has matched the ordered polygon corners.
pub fn sliding_station(
    plane: &crate::AnalyticSurface,
    normal: BoundaryPoint,
    pair: impl Fn(usize) -> [BoundaryPoint; 2],
    tolerance: f64,
) -> bool {
    let mut moved = None;
    for i in 0..5 {
        let [a, b] = pair(i);
        if a.to_f32_array() != b.to_f32_array() && moved.replace(i).is_some() {
            return false;
        }
    }
    let Some(i) = moved else {
        return false;
    };
    let p = pair((i + 4) % 5)[0].to_f32_array();
    let q = pair((i + 1) % 5)[0].to_f32_array();
    let Some(axis) = (0..3).find(|&j| p[j] != q[j]) else {
        return false;
    };
    for point in pair(i) {
        let v = point.to_f32_array();
        if !(p[axis].min(q[axis]) < v[axis] && v[axis] < p[axis].max(q[axis]))
            || (0..3).any(|j| j != axis && (p[j] != q[j] || v[j] != p[j]))
        {
            return false;
        }
    }
    planar_revision(plane, normal, 5, pair, None, tolerance)
}

/// Validate two corresponding, equally wound loops against one analytic
/// plane. With a sliding side the result must be strictly convex and its
/// endpoints stay on their original rays. Otherwise allow simple concavity.
/// The caller supplies aligned corners and checks identities of fixed points.
pub fn planar_revision(
    plane: &crate::AnalyticSurface,
    normal: BoundaryPoint,
    count: usize,
    pair: impl Fn(usize) -> [BoundaryPoint; 2],
    sliding: Option<usize>,
    tolerance: f64,
) -> bool {
    if !matches!(plane, crate::AnalyticSurface::Plane { .. })
        || !(3..=256).contains(&count)
        || sliding.is_some_and(|k| k >= count)
        || !normal.is_finite()
        || !tolerance.is_finite()
        || tolerance < 0.
    {
        return false;
    }
    let [base, anchor] = pair(0);
    let at = |i: usize| pair(i % count)[1];
    let mut radius = 0_f64;
    for i in 0..count {
        let [a, b] = pair(i);
        if ![a, b]
            .iter()
            .all(|&p| p.is_finite() && plane.signed_distance(p).abs() <= tolerance)
        {
            return false;
        }
        radius = radius.max((a - base).len());
        let slack = tolerance.min(2. * f64::from(f32::EPSILON) * a.len().max(b.len()));
        if exceeds_height(b - a, normal, slack) {
            return false;
        }
        if let Some(first) = sliding {
            let neighbor = if i == first {
                (i + count - 1) % count
            } else if i == (first + 1) % count {
                (i + 1) % count
            } else {
                continue;
            };
            let origin = pair(neighbor)[0];
            let (u, v) = (a - origin, b - origin);
            if u.dot(v) <= 0. || u.cross(v).len() > slack * (u.len() + v.len()) {
                return false;
            }
        }
    }
    let floor = radius * radius * 1e-12;
    let turn = |u: BoundaryPoint, v: BoundaryPoint| u.cross(v).dot(normal);
    if sliding.is_some() {
        return (0..count).all(|i| {
            let side = at(i + 1) - at(i);
            (2..count).all(|j| turn(side, at(i + j) - at(i)) > floor)
        });
    }
    let area: f64 = (1..count - 1)
        .map(|i| turn(at(i) - anchor, at(i + 1) - anchor))
        .sum();
    if area <= floor {
        return false;
    }
    // Either edge can supply a separating axis. Include the longitudinal
    // projections to distinguish disjoint collinear edges from overlap.
    let apart = |i, j| {
        let (p, q) = (at(i), at(i + 1));
        let axis = q - p;
        let other = [at(j), at(j + 1)];
        let distances = other.map(|r| turn(axis, r - p));
        distances.iter().all(|&d| d > floor)
            || distances.iter().all(|&d| d < -floor)
            || other.iter().all(|&r| axis.dot(r - p) < -floor)
            || other.iter().all(|&r| axis.dot(r - q) > floor)
    };
    (0..count).all(|i| {
        let incoming = at(i) - at(i + count - 1);
        let outgoing = at(i + 1) - at(i);
        outgoing.len_sq() > floor
            && (turn(incoming, outgoing).abs() > floor || incoming.dot(outgoing) > 0.)
            && (i + 2..count).all(|j| i == 0 && j == count - 1 || apart(i, j) || apart(j, i))
    })
}

impl PackingError {
    pub fn between(a: BoundaryPoint, b: BoundaryPoint) -> Self {
        let scale = a.to_array().map(f64::abs);
        let other = b.to_array().map(f64::abs);
        Self(BoundaryPoint::from_array(std::array::from_fn(|i| {
            scale[i].max(other[i]).max(1e-6) * (2. * f64::from(f32::EPSILON))
        })))
    }

    pub fn union(self, other: Self) -> Self {
        Self(self.0.max(other.0))
    }

    pub fn along(self, axis: BoundaryPoint) -> f64 {
        self.0
            .dot(BoundaryPoint::from_array(axis.to_array().map(f64::abs)))
    }

    pub fn contains(self, residual: BoundaryPoint) -> bool {
        residual
            .to_array()
            .into_iter()
            .zip(self.0.to_array())
            .all(|(x, bound)| x.abs() <= bound)
    }

    /// Test the supporting plane, preserving constant coordinates exactly.
    ///
    /// ```
    /// use sculta_core::{boundary::PackingError, math::Vec3};
    /// let tri=[Vec3::ZERO, Vec3::X, Vec3::Y];
    /// assert!(PackingError::on_plane(Vec3::X*0.25, &tri));
    /// assert!(!PackingError::on_plane(Vec3::X*1e6 + Vec3::Z*1e-14, &tri));
    /// assert!(!PackingError::on_plane(Vec3::ZERO, &[Vec3::ZERO;3]));
    /// ```
    pub fn on_plane(p: BoundaryPoint, tri: &[BoundaryPoint; 3]) -> bool {
        let [a, b, c] = *tri;
        let axis = (b - a).cross(c - a);
        if !p.is_finite() || !axis.is_finite() || axis.len_sq() == 0. {
            return false;
        }
        let constant =
            |u: BoundaryPoint| (p - a).dot(u) != 0. && (b - a).dot(u) == 0. && (c - a).dot(u) == 0.;
        if [BoundaryPoint::X, BoundaryPoint::Y, BoundaryPoint::Z]
            .into_iter()
            .any(constant)
        {
            return false;
        }
        let envelope = Self::between(p, a)
            .union(Self::between(p, b))
            .union(Self::between(p, c));
        (p - a).dot(axis).abs() <= envelope.along(axis)
    }
}

/// A displacement recovered from directed base and cap rings. The maximum
/// plane error is useful for subsequent donor validation.
pub struct PackedShift {
    pub displacement: BoundaryPoint,
    pub plane_error: f64,
}

impl PackedShift {
    /// Recover a positive normal extrusion or a negative constant-width
    /// inset from corresponding samples. The original and rounded base
    /// must already have been paired. No search for a different winding.
    ///
    /// ```
    /// use sculta_core::{boundary::PackedShift, math::Vec3};
    /// let q=[Vec3::ZERO,Vec3::X,Vec3::X+Vec3::Y,Vec3::Y];
    /// let mut top=q.map(|p|p*0.8+Vec3::new(0.1,0.1,-0.2));
    /// let r=PackedShift::recover(&q,&q,&top,true).unwrap();
    /// assert_eq!(r.displacement,Vec3::Z*(-0.2));
    /// top[2].x+=0.01;
    /// assert!(PackedShift::recover(&q,&q,&top,true).is_none());
    /// ```
    pub fn recover(
        original: &[BoundaryPoint],
        base: &[BoundaryPoint],
        cap: &[BoundaryPoint],
        inset: bool,
    ) -> Option<Self> {
        let n = base.len();
        if n < 3
            || (inset && n != 4)
            || original.len() != n
            || cap.len() != n
            || original
                .iter()
                .chain(base)
                .chain(cap)
                .any(|p| !p.is_finite())
        {
            return None;
        }
        let axis = |ring: &[BoundaryPoint]| {
            let mut mesh = crate::mesh::PolyMesh::new();
            mesh.verts = ring.to_vec();
            mesh.add_face((0..n).collect::<Vec<_>>(), 0, None);
            mesh.face_normal(0)
        };
        let normal = axis(original);
        if !normal.is_finite()
            || normal.len_sq() < 0.5
            || original.iter().any(|&p| {
                (p - original[0]).dot(normal).abs()
                    > PackingError::between(p, original[0]).along(normal)
            })
        {
            return None;
        }
        let direction = if inset { normal } else { axis(base) };
        let top_axis = axis(cap);
        if !direction.is_finite()
            || direction.dot(normal) < 1. - 1e-6
            || !top_axis.is_finite()
            || top_axis.dot(direction) <= 0.
        {
            return None;
        }
        let step = |i: usize| cap[i] - base[i];
        let error = |i: usize| PackingError::between(base[i], cap[i]);
        let depth = step(0).dot(direction);
        let displacement = direction * depth;
        if !displacement.is_finite() {
            return None;
        }
        let plane_error = (0..n).map(|i| error(i).along(normal)).fold(0., f64::max);
        if !inset {
            if depth <= error(0).along(direction)
                || (0..n).any(|i| !error(i).contains(step(i) - displacement))
            {
                return None;
            }
        } else {
            let envelope = (1..n).fold(error(0), |e, i| e.union(error(i)));
            let height = envelope.along(normal);
            let width = step(0).dot(normal.cross((base[1] - base[0]).normalized()));
            if depth >= -height || !width.is_finite() || width <= 0. {
                return None;
            }
            for i in 0..n {
                let j = (i + 1) % n;
                let edge = (base[j] - base[i]).normalized();
                let side = normal.cross(edge);
                let eps = envelope.along(side);
                if !edge.is_finite()
                    || edge.len_sq() < 0.5
                    || width <= eps
                    || (base[i] - base[0]).dot(normal).abs() > height
                    || (step(i).dot(normal) - depth).abs() > height
                    || [i, j]
                        .into_iter()
                        .any(|v| (step(v).dot(side) - width).abs() > eps)
                    || (cap[j] - cap[i]).dot(edge) <= envelope.along(edge)
                    || [base, cap]
                        .into_iter()
                        .any(|ring| (2..n).any(|k| (ring[(i + k) % n] - ring[i]).dot(side) <= eps))
                {
                    return None;
                }
            }
        }
        Some(Self {
            displacement,
            plane_error,
        })
    }
}

impl PackingError {
    /// A convex chart domain allowing at most a single precision
    /// displacement from the supporting plane for quadrilaterals.
    pub fn convex_domain(points: &[BoundaryPoint], normal: BoundaryPoint, limit: f64) -> bool {
        let n = points.len();
        if n < 3 || !normal.is_finite() || normal.len_sq() == 0. || !limit.is_finite() || limit < 0.
        {
            return false;
        }
        let size = points
            .iter()
            .map(|&p| (p - points[0]).len())
            .fold(0., f64::max);
        if !size.is_finite() || size == 0. {
            return false;
        }
        let slack = if n == 4 {
            (size * f64::from(f32::EPSILON)).min(limit)
        } else {
            0.
        };
        points.iter().enumerate().all(|(i, &a)| {
            let edge = points[(i + 1) % n] - a;
            (a - points[0]).dot(normal).abs() <= (size * 1e-10).max(slack)
                && points
                    .iter()
                    .all(|&b| edge.cross(b - a).dot(normal) >= -size * size * 1e-12)
        })
    }

    /// Check the translated analytic support of a paired ring. A band
    /// changes shape in its plane, a rigid translation must keep every
    /// component of the displacement.
    pub fn support(
        surface: &crate::AnalyticSurface,
        normal: BoundaryPoint,
        base: &[BoundaryPoint],
        cap: &[BoundaryPoint],
        band: Option<&PackedShift>,
        precision: f64,
    ) -> Option<crate::AnalyticSurface> {
        if base.len() < 3
            || base.len() != cap.len()
            || !precision.is_finite()
            || precision < 0.
            || !normal.is_finite()
            || normal.len_sq() < 0.5
        {
            return None;
        }
        let shift = band.map_or_else(
            || normal * (cap[0] - base[0]).dot(normal),
            |s| s.displacement,
        );
        if !shift.is_finite() {
            return None;
        }
        let moved = surface.translated(shift);
        for (&a, &b) in base.iter().zip(cap) {
            if !a.is_finite() || !b.is_finite() {
                return None;
            }
            let bounds = Self::between(a, b);
            let eps = if band.is_some() {
                bounds.along(normal) + precision
            } else {
                let full = Self(bounds.0 + BoundaryPoint::splat(precision));
                if !full.contains(b - a - shift) {
                    return None;
                }
                full.along(normal)
            };
            let distance = moved.signed_distance(b).abs();
            if !distance.is_finite() || distance > eps {
                return None;
            }
        }
        Some(moved)
    }
}

/// Recovery for the two native orderings: a lifted face stays in its
/// old slot with sides appended, a recess inserts sides before its cap.
/// Retained faces must still start at the same corner.
pub struct PackedBand {
    pub band: FaceBand,
    pub base: Vec<usize>,
    pub shift: PackedShift,
    pub inset: bool,
}

impl ComponentRemap {
    /// The caller verifies the retained point positions at its storage
    /// precision. Require complete point coverage and one replaced face.
    pub fn packed_band(
        &self,
        before: &crate::mesh::PolyMesh,
        after: &crate::mesh::PolyMesh,
        donor: usize,
        added: &[usize],
    ) -> Option<PackedBand> {
        let source = &before.faces.get(donor)?.verts;
        let n = source.len();
        if n < 3
            || self.before != before.verts.len()
            || self.targets.len() != self.before
            || self.sources.len() != after.verts.len()
            || self.before.checked_add(n)? != after.verts.len()
            || before.faces.len().checked_add(n)? != after.faces.len()
            || added.len() != n + 1
            || added[0] != donor
        {
            return None;
        }
        let rows = added
            .iter()
            .map(|&id| Some(after.faces.get(id)?.verts.as_slice()))
            .collect::<Option<Vec<_>>>()?;
        let mut band = self.face_band(source, &rows)?;
        if band.start != 0 {
            return None;
        }
        let inset = band.cap != 0;
        if inset {
            if n != 4
                || band.cap != n
                || !added.iter().copied().eq(donor..=donor + n)
                || !band.walls.iter().copied().eq(0..n)
            {
                return None;
            }
        } else if !added[1..]
            .iter()
            .copied()
            .eq(before.faces.len()..after.faces.len())
        {
            return None;
        }
        for (i, face) in before.faces.iter().enumerate() {
            if i == donor {
                continue;
            }
            let j = if inset && i > donor { i + n } else { i };
            let row = &after.faces[j].verts;
            if face.verts.len() != row.len()
                || face
                    .verts
                    .iter()
                    .zip(row.iter())
                    .any(|(a, b)| self.targets.get(a) != Some(b))
            {
                return None;
            }
        }
        band.cap = added[band.cap];
        for id in &mut band.walls {
            *id = added[*id];
        }
        let base = self.picks(source).ok()?;
        let positions = |ids: &[usize], pts: &[BoundaryPoint]| {
            ids.iter()
                .map(|&v| pts.get(v).copied())
                .collect::<Option<Vec<_>>>()
        };
        let original = positions(source, &before.verts)?;
        let rounded = positions(&base, &after.verts)?;
        let corners = positions(&after.faces[band.cap].verts, &after.verts)?;
        let shift = PackedShift::recover(&original, &rounded, &corners, inset)?;
        if inset
            && band.walls.iter().any(|&id| {
                let axis = after.face_normal(id);
                !axis.is_finite() || axis.dot(shift.displacement) >= 0.
            })
        {
            return None;
        }
        Some(PackedBand {
            band,
            base,
            shift,
            inset,
        })
    }
}

/// A simply connected quad patch without internal points. Keep the
/// selected face order separately from the winding of the perimeter.
pub struct QuadPatch {
    border: Vec<usize>,
    rows: Vec<[usize; 4]>,
    ids: Vec<usize>,
    count: usize,
}

impl QuadPatch {
    /// Use the open border of the selected faces, reversing the winding
    /// of the missing cap so it agrees with the selected faces.
    ///
    /// ```
    /// use sculta_core::boundary::{QuadPatch,ComponentRemap};
    /// let input=vec![vec![0,1,2,3],vec![3,4,5,0]];
    /// let patch=QuadPatch::from_rows(&input,&[1,0]).unwrap();
    /// let v=ComponentRemap::new(6,12,&(0..6).map(|i|(i,i)).collect::<Vec<_>>()).unwrap();
    /// let f=ComponentRemap::new(2,8,&[]).unwrap();
    /// let mut out:Vec<_>=(0..6).map(|i|{let j=(i+1)%6;vec![i,j,j+6,i+6]}).collect();
    /// out.extend([vec![9,10,11,6],vec![6,7,8,9]]);
    /// let (caps,edges)=patch.carry(&input,&out,&v,&f,&[[3,0],[1,2]]).unwrap();
    /// assert_eq!(edges,[[6,9],[1,2]]);
    /// assert_eq!(caps.picks(&[1,0]).unwrap(),[6,7]);
    /// out[0].reverse();
    /// assert!(patch.carry(&input,&out,&v,&f,&[]).is_err());
    /// ```
    pub fn from_rows(faces: &[Vec<usize>], ids: &[usize]) -> Result<Self, String> {
        let mut mesh = crate::mesh::PolyMesh::new();
        let mut rows = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        let mut points = std::collections::BTreeSet::new();
        if ids.len() < 2 {
            return Err("select adjacent quads".into());
        }
        for &i in ids {
            let face = faces.get(i).ok_or("missing patch face")?;
            if !seen.insert(i)
                || face.len() != 4
                || face
                    .iter()
                    .enumerate()
                    .any(|(j, id)| face[..j].contains(id))
            {
                return Err("select distinct quads".into());
            }
            mesh.add_face(face.clone(), 0, None);
            points.extend(face.iter().copied());
            rows.push(face.as_slice().try_into().unwrap());
        }
        let mut loops = mesh.build_adjacency().cap_loops()?;
        if loops.len() != 1 {
            return Err("select one patch without holes".into());
        }
        let mut border = loops.remove(0).vertices;
        if border.len() != 2 * ids.len() + 2 || border.len() != points.len() {
            return Err("patch requires a single rim without internal points".into());
        }
        border[1..].reverse();
        Ok(Self {
            border,
            ids: ids.to_vec(),
            rows,
            count: faces.len(),
        })
    }
    fn direction(ids: &[usize], points: &[BoundaryPoint]) -> Result<BoundaryPoint, String> {
        let ring = ids
            .iter()
            .map(|&i| points.get(i).copied().ok_or("missing rim vertex"))
            .collect::<Result<Vec<_>, _>>()?;
        let axis = PolygonFrame::measure(
            &ring.iter().map(|v| v.to_array()).collect::<Vec<_>>(),
            true,
            1e-12,
        )?;
        if axis.magnitude < 1e-12 {
            return Err("degenerate patch".into());
        }
        for (i, &p) in ring.iter().enumerate() {
            let j = (i + 1) % ring.len();
            if (p - ring[0]).dot(axis.normal).abs() > 1e-6 {
                return Err("patch must be planar".into());
            }
            let side = axis.normal.cross(ring[j] - p);
            if ring
                .iter()
                .enumerate()
                .any(|(k, &q)| k != i && k != j && side.dot(q - p) <= 1e-12)
            {
                return Err("patch requires a strictly convex boundary".into());
            }
        }
        Ok(axis.normal)
    }

    /// Build a position-only input for inset_faces. Existing corner
    /// attributes require a separate transfer using the returned lineage.
    pub fn joined(&self, mesh: &crate::mesh::PolyMesh) -> Result<crate::mesh::PolyMesh, String> {
        Self::direction(&self.border, &mesh.verts)?;
        if mesh.faces.len() != self.count
            || self
                .ids
                .iter()
                .zip(&self.rows)
                .any(|(&i, q)| mesh.faces[i].verts.as_slice() != q)
        {
            return Err("patch belongs to different faces".into());
        }
        let mut joined = crate::mesh::PolyMesh::new();
        joined.verts.clone_from(&mesh.verts);
        joined.add_face(self.border.clone(), 0, None);
        for (i, f) in mesh.faces.iter().enumerate() {
            if !self.ids.contains(&i) {
                joined.add_face(f.verts.to_vec(), 0, None);
            }
        }
        Ok(joined)
    }

    /// Validate every directed side of a single inset, then put the
    /// original internal edges back on its cap. Return geometry, selected
    /// caps, and one output face index per input face in source order.
    pub fn subdivide_cap(
        &self,
        joined: &crate::mesh::PolyMesh,
        result: &crate::mesh::PolyMesh,
        cap: usize,
    ) -> Result<(crate::mesh::PolyMesh, Vec<usize>, Vec<usize>), String> {
        let n = self.border.len();
        let top = &result.faces.get(cap).ok_or("missing inset cap")?.verts;
        if cap != n
            || result.faces.len() != self.count - self.ids.len() + n + 1
            || joined.faces.len() + n != result.faces.len()
            || joined.faces[0].verts.as_slice() != self.border
            || result.verts.len() != joined.verts.len() + n
            || !result.verts.starts_with(&joined.verts)
            || top.iter().any(|&v| v < joined.verts.len())
            || joined.faces[1..]
                .iter()
                .zip(&result.faces[cap + 1..])
                .any(|(a, b)| a.verts != b.verts)
        {
            return Err("inset changed an exterior face or point".into());
        }
        let order = band_order(
            &self.border,
            top,
            result.faces[..cap].iter().map(|f| f.verts.as_slice()),
        )
        .ok_or("incomplete patch rim")?;
        if !order.into_iter().eq(0..n) {
            return Err("unexpected side order".into());
        }
        let axis = Self::direction(&self.border, &joined.verts)?;
        if Self::direction(top, &result.verts)?.dot(axis) <= 0. {
            return Err("inside-out patch".into());
        }
        let inner: BTreeMap<_, _> = self
            .border
            .iter()
            .copied()
            .zip(top.iter().copied())
            .collect();
        let mut out = crate::mesh::PolyMesh::new();
        out.verts.clone_from(&result.verts);
        let mut source = vec![usize::MAX; self.count];
        for f in &result.faces[..cap] {
            out.add_face(f.verts.to_vec(), 0, None);
        }
        for (&id, q) in self.ids.iter().zip(&self.rows) {
            let face = q.map(|v| inner[&v]);
            let area = BoundaryPoint::from_array(polygon_vector(
                face.iter().map(|&v| out.verts[v].to_array()),
                true,
            ));
            if area.dot(axis) <= 1e-12 {
                return Err("collapsed or inverted patch face".into());
            }
            source[id] = out.add_face(face.to_vec(), 0, None);
        }
        for (slot, f) in source
            .iter_mut()
            .filter(|x| **x == usize::MAX)
            .zip(&result.faces[cap + 1..])
        {
            *slot = out.add_face(f.verts.to_vec(), 0, None);
        }
        Ok((out, (cap..cap + self.rows.len()).collect(), source))
    }
}

impl QuadPatch {
    /// Continue a selection across an inset with its sides first, followed
    /// by the split cap and surviving faces. Boundary edges stay on the
    /// outside and removed internal edges follow the corresponding caps.
    pub fn carry(
        &self,
        before: &[Vec<usize>],
        after: &[Vec<usize>],
        points: &ComponentRemap,
        faces: &ComponentRemap,
        picked: &[[usize; 2]],
    ) -> Result<(ComponentRemap, Vec<[usize; 2]>), String> {
        let n = self.border.len();
        let k = self.rows.len();
        if self.count != before.len()
            || before.len() != faces.before
            || after.len() != faces.sources.len()
            || after.len() != before.len() + n
            || points.targets.len() != points.before
            || points.sources.len() != points.before + n
            || self
                .ids
                .iter()
                .zip(&self.rows)
                .any(|(&i, q)| before[i].as_slice() != q || faces.targets.contains_key(&i))
            || faces.targets.len() != before.len() - k
            || faces.sources[..n + k].iter().any(Option::is_some)
        {
            return Err("unrelated inset remap".into());
        }
        let mut inner = BTreeMap::new();
        let mut labels = faces
            .targets
            .iter()
            .map(|(&i, &j)| (j, i))
            .collect::<Vec<_>>();
        for (&i, &j) in &faces.targets {
            let exterior = points.picks(&before[i])?;
            let row = &after[j];
            if row.len() != exterior.len()
                || row.is_empty()
                || !row.iter().enumerate().any(|(start, &first)| {
                    first == exterior[0]
                        && row
                            .iter()
                            .cycle()
                            .skip(start)
                            .take(row.len())
                            .eq(exterior.iter())
                })
            {
                return Err("unexpected exterior change".into());
            }
        }
        let mut uses = BTreeMap::new();
        for (i, q) in self.rows.iter().enumerate() {
            let cap = &after[n + i];
            if cap.len() != 4 {
                return Err("expected inner quad".into());
            }
            labels.push((n + i, self.ids[i]));
            for (j, &v) in q.iter().enumerate() {
                let next = q[(j + 1) % 4];
                let key = [v.min(next), v.max(next)];
                *uses.entry(key).or_insert(0usize) += 1;
                if points.sources.get(cap[j]) != Some(&None)
                    || inner.insert(v, cap[j]).is_some_and(|prev| prev != cap[j])
                {
                    return Err("ambiguous inner point".into());
                }
            }
        }
        let base = points.picks(&self.border)?;
        let top = self.border.iter().map(|v| inner[v]).collect::<Vec<_>>();
        band_order(&base, &top, after[..n].iter().map(Vec::as_slice))
            .ok_or("inconsistent inset sides")?;
        let mut edges = points.edges(before, after, picked)?.into_iter().peekable();
        let mut carried = Vec::new();
        for &[a, b] in picked {
            let key = [a.min(b), a.max(b)];
            let u = points.targets[&a];
            let v = points.targets[&b];
            let mapped = [u.min(v), u.max(v)];
            if edges.peek() == Some(&mapped) {
                carried.push(edges.next().unwrap());
            } else if uses.get(&key) == Some(&2) {
                let x = inner[&a];
                let y = inner[&b];
                carried.push([x.min(y), x.max(y)]);
            } else {
                return Err("unexpected lost edge".into());
            }
        }
        Ok((
            ComponentRemap::new(before.len(), after.len(), &labels)?,
            carried,
        ))
    }
}

/// Recover a convex polygon only if its normal triangulation reproduces
/// both ordered triangles exactly. Prefer the start at the shared side
/// of the second triangle when two cyclic starts give the same split.
pub fn recover_split_quad(
    points: &[[f64; 3]],
    pair: [[usize; 3]; 2],
    minimum: f64,
    cosine: f64,
) -> Result<[usize; 4], String> {
    use crate::math::Vec3;
    if !minimum.is_finite()
        || minimum < 0.
        || !(0.0..1.).contains(&cosine)
        || pair.iter().flatten().any(|&i| i >= points.len())
    {
        return Err("invalid split coordinates or limits".into());
    }
    let ring = crate::spatial::patch_rim(&[&pair[0], &pair[1]], false)?;
    let mut ids: [usize; 4] = ring.try_into().map_err(|_| "expected a quad perimeter")?;
    let (a, _) = sides(&pair[1])
        .find(|&(a, b)| sides(&pair[0]).any(|e| e == (b, a)))
        .ok_or("missing shared diagonal")?;
    let start = ids
        .iter()
        .position(|&i| i == a)
        .ok_or("missing perimeter vertex")?;
    ids.rotate_left(start);
    let p = ids.map(|i| Vec3::from_array(points[i]));
    quad_quality(p, minimum, cosine).ok_or("expected a planar convex quad")?;
    let mut triangulator = CornerTriangulator::default();
    for _ in 0..4 {
        let result = triangulator.triangles(&ids.map(|i| points[i]))?;
        if result
            .iter()
            .zip(pair)
            .all(|(q, expected)| q.map(|i| ids[i]) == expected)
        {
            return Ok(ids);
        }
        ids.rotate_left(1);
    }
    Err("triangles do not reproduce the directed split".into())
}

/// Point and face correspondence for a change of diagonals. Input and
/// output polygons refer to the same points. Only the stored output uses
/// first-occurrence numbering. A merged or split face has no retained ID.
pub struct PanelLineage<'a> {
    before: &'a [Vec<usize>],
    originals: Vec<usize>,
    stored: Vec<Vec<usize>>,
    retained: Vec<(usize, usize)>,
    corners: Vec<Vec<usize>>,
    children: Vec<Vec<usize>>,
    shared: Vec<[usize; 2]>,
    rotation: Option<([usize; 2], [usize; 2])>,
}

impl<'a> PanelLineage<'a> {
    pub fn originals(&self) -> &[usize] {
        &self.originals
    }
    pub fn stored(&self) -> &[Vec<usize>] {
        &self.stored
    }
    pub fn retained(&self) -> &[(usize, usize)] {
        &self.retained
    }
    pub fn corners(&self) -> &[Vec<usize>] {
        &self.corners
    }

    /// Each output polygon names one source or both sides of a removed
    /// diagonal. Splits and merges must leave the directed rim intact.
    pub fn trace(
        count: usize,
        before: &'a [Vec<usize>],
        after: &[Vec<usize>],
        donors: &[Vec<usize>],
    ) -> Result<Self, String> {
        use std::collections::{BTreeMap, HashMap};
        if before.is_empty()
            || after.len() != donors.len()
            || before
                .iter()
                .chain(after)
                .any(|q| q.len() < 3 || q.iter().any(|&i| i >= count))
        {
            return Err("invalid panel addresses".into());
        }
        let mut lookup = HashMap::new();
        let mut at = 0;
        for (f, row) in before.iter().enumerate() {
            for &v in row {
                if lookup.insert((f, v), at).is_some() {
                    return Err("repeated source corner".into());
                }
                at += 1;
            }
        }
        if count > at {
            return Err("missing source points".into());
        }
        let mut children = vec![Vec::new(); before.len()];
        let mut regions = BTreeMap::new();
        let mut corners = Vec::new();
        for (j, (group, row)) in donors.iter().zip(after).enumerate() {
            if !(1..=2).contains(&group.len()) || group.windows(2).any(|p| p[0] >= p[1]) {
                return Err("expected one panel or an ordered pair".into());
            }
            for &f in group {
                children.get_mut(f).ok_or("missing source panel")?.push(j);
            }
            regions
                .entry(group.as_slice())
                .or_insert_with(Vec::new)
                .push(j);
            let mut used = std::collections::HashSet::new();
            for &v in row {
                let hits: Vec<_> = group
                    .iter()
                    .filter_map(|&f| lookup.get(&(f, v)).copied())
                    .collect();
                if hits.is_empty() || !used.insert(v) {
                    return Err("invalid new corner".into());
                }
                corners.push(hits);
            }
        }
        if children.iter().any(Vec::is_empty) {
            return Err("lost source panel".into());
        }
        let labels = crate::spatial::first_labels(after.iter().flatten().copied().map(Ok))?;
        let mut originals = Vec::new();
        let mut stored = Vec::new();
        let mut start = 0;
        for row in after {
            let ids = &labels[start..start + row.len()];
            for (&j, &i) in ids.iter().zip(row) {
                if j == originals.len() {
                    originals.push(i)
                }
            }
            stored.push(ids.to_vec());
            start += row.len();
        }
        if originals.len() != count {
            return Err("point coverage changed".into());
        }
        let mut retained = Vec::new();
        let mut shared = Vec::new();
        let mut rotation = None;
        for (group, output) in regions {
            if group.iter().any(|&i| children[i] != output) || output.len() > 2 {
                return Err("ambiguous panel ownership".into());
            }
            if group.len() == 1 && output.len() == 1 {
                let row = &before[group[0]];
                let other = &after[output[0]];
                let start = row
                    .iter()
                    .position(|v| *v == other[0])
                    .ok_or("missing retained corner")?;
                if row.len() != other.len()
                    || !row.iter().cycle().skip(start).take(row.len()).eq(other)
                {
                    return Err("unchanged panel was reordered".into());
                }
                retained.push((output[0], group[0]));
                continue;
            }
            let rim = |rows: &[Vec<usize>], ids: &[usize]| -> Result<Vec<usize>, String> {
                let patch = ids.iter().map(|&i| rows[i].as_slice()).collect::<Vec<_>>();
                let mut ring = crate::spatial::patch_rim(&patch, false)?;
                if patch.iter().map(|q| q.len()).sum::<usize>() != ring.len() + 2 * (ids.len() - 1)
                {
                    return Err("expected one internal diagonal".into());
                }
                let index = ring.iter().enumerate().min_by_key(|(_, v)| **v).unwrap().0;
                ring.rotate_left(index);
                Ok(ring)
            };
            if rim(before, group)? != rim(after, &output)? {
                return Err("directed panel boundary changed".into());
            }
            if let &[a, b] = group {
                shared.push([a, b]);
                if output.len() == 2 {
                    let diag =
                        |rows: &[Vec<usize>], pair: &[usize]| -> Result<[usize; 2], String> {
                            let one = &rows[pair[0]];
                            let two = &rows[pair[1]];
                            if one.len() != 3 || two.len() != 3 {
                                return Err("expected two triangles".into());
                            }
                            let mut ids = one
                                .iter()
                                .copied()
                                .filter(|v| two.contains(v))
                                .collect::<Vec<_>>();
                            ids.sort_unstable();
                            ids.try_into().map_err(|_| "missing shared side".into())
                        };
                    let old = diag(before, group)?;
                    let new = diag(&stored, &output)?;
                    if new.iter().any(|&i| old.contains(&originals[i]))
                        || rotation.replace((old, new)).is_some()
                    {
                        return Err("expected one opposite diagonal".into());
                    }
                }
            }
        }
        Ok(Self {
            before,
            originals,
            stored,
            retained,
            corners,
            children,
            shared,
            rotation,
        })
    }

    /// Match outgoing halfedges across the edit and reject a lost mark,
    /// discontinuous corner values, or a folded pair of UV triangles.
    pub fn chart(
        &self,
        samples: &[[f64; 2]],
        flags: Option<&[u32]>,
    ) -> Result<(Vec<Option<usize>>, Vec<usize>), String> {
        use std::collections::HashMap;
        let before = self.before;
        let mut edges = HashMap::new();
        let mut offsets = Vec::new();
        for row in before {
            offsets.push(edges.len());
            for edge in sides(row) {
                if edges.insert(edge, edges.len()).is_some() {
                    return Err("duplicate directed side".into());
                }
            }
        }
        if before.len() != self.children.len()
            || edges.len() != samples.len()
            || flags.is_some_and(|f| f.len() != samples.len())
            || samples.iter().flatten().any(|s| !s.is_finite())
        {
            return Err("invalid corner sample layout".into());
        }
        let mut next = Vec::new();
        for row in &self.corners {
            let uv = *samples.get(row[0]).ok_or("missing source UV")?;
            if row.iter().any(|&i| samples.get(i) != Some(&uv)) {
                return Err("cannot join across a UV discontinuity".into());
            }
            next.push(uv);
        }
        let mut links = Vec::new();
        let mut starts = Vec::new();
        for row in &self.stored {
            starts.push(links.len());
            for (a, b) in sides(row) {
                links.push(edges.remove(&(self.originals[a], self.originals[b])));
            }
        }
        let mut removed = edges.into_values().collect::<Vec<_>>();
        removed.sort_unstable();
        let split = self.children.iter().filter(|q| q.len() == 2).count()
            - usize::from(self.rotation.is_some());
        if removed.len() != 2 * self.shared.len()
            || links.iter().filter(|i| i.is_none()).count() != 2 * split
            || flags.is_some_and(|f| removed.iter().any(|&i| f[i] != 0))
        {
            return Err("marked or unmatched perimeter edge".into());
        }
        let sign = |p: &[[f64; 2]], i: usize| {
            let [x, y] = p[i];
            let [a, b] = p[i + 1];
            let [c, d] = p[i + 2];
            (a - x) * (d - y) - (b - y) * (c - x)
        };
        let mut orientation = 0.;
        let mut accept = |value: f64| -> Result<(), String> {
            if !value.is_finite()
                || value == 0.
                || (orientation != 0. && (orientation > 0.) != (value > 0.))
            {
                return Err("ambiguous diagonal in UV chart".into());
            }
            orientation = value;
            Ok(())
        };
        for &[a, b] in &self.shared {
            for i in [a, b] {
                if before[i].len() == 3 {
                    accept(sign(samples, offsets[i]))?
                }
            }
        }
        for ids in &self.children {
            if ids.len() == 2 {
                for &j in ids {
                    if self.stored[j].len() == 3 {
                        accept(sign(&next, starts[j]))?
                    }
                }
            }
        }
        Ok((links, removed))
    }

    /// Check that both directions of the edit preserve island membership and area.
    pub fn check_islands(
        &self,
        before: &[(usize, f64)],
        after: &[(usize, f64)],
        relative: f64,
    ) -> Result<(), String> {
        use std::collections::HashMap;
        if before.len() != self.children.len()
            || after.len() != self.stored.len()
            || !(0.0..1.).contains(&relative)
        {
            return Err("invalid island layout".into());
        }
        let mut forward = HashMap::new();
        let mut reverse = HashMap::new();
        for (&(a, x), group) in before.iter().zip(&self.children) {
            for &j in group {
                let (b, y) = after[j];
                if *forward.entry(a).or_insert(b) != b
                    || *reverse.entry(b).or_insert(a) != a
                    || !x.is_finite()
                    || !y.is_finite()
                    || (x - y).abs() > relative * x.abs().max(y.abs())
                {
                    return Err("island partition or area changed".into());
                }
            }
        }
        Ok(())
    }

    /// Keep surviving edges in pick order and append a selected replacement
    /// diagonal. A merged panel requires both source faces or neither.
    pub fn picks(
        &self,
        points: &[usize],
        edges: &[[usize; 2]],
        faces: &[usize],
        child_order: Option<&[Vec<usize>]>,
    ) -> Result<(Vec<usize>, Vec<[usize; 2]>, Vec<usize>), String> {
        let before = self.before;
        let count = self.originals.len();
        let map = ComponentRemap::new(
            count,
            count,
            &self
                .originals
                .iter()
                .copied()
                .enumerate()
                .collect::<Vec<_>>(),
        )?;
        let mut sides = map.edges(before, &self.stored, edges)?;
        if let Some((old, new)) = self.rotation {
            if edges.iter().any(|&[a, b]| [a.min(b), a.max(b)] == old) {
                sides.push(new)
            }
        }
        if sides.len() != edges.len() {
            return Err("cannot preserve a removed side".into());
        }
        if let Some(order) = child_order {
            if order.len() != self.children.len()
                || order.iter().zip(&self.children).any(|(ids, stored)| {
                    let mut actual = ids.clone();
                    actual.sort_unstable();
                    actual != *stored
                })
            {
                return Err("inconsistent child list".into());
            }
        }
        let mut selected = Vec::new();
        let mut changed = Vec::new();
        let mut paired = std::collections::HashSet::new();
        let chosen = faces
            .iter()
            .copied()
            .collect::<std::collections::HashSet<_>>();
        for &[a, b] in &self.shared {
            if chosen.contains(&a) != chosen.contains(&b) {
                return Err("cannot preserve a partial face pair".into());
            }
            paired.insert(b);
        }
        let retained = self
            .retained
            .iter()
            .map(|&(_, i)| i)
            .collect::<std::collections::HashSet<_>>();
        for &face in faces {
            if paired.contains(&face) {
                continue;
            }
            let out = self.children.get(face).ok_or("missing selected panel")?;
            if let Some(order) = child_order {
                selected.extend_from_slice(&order[face])
            } else if retained.contains(&face) {
                selected.extend_from_slice(out)
            } else {
                changed.extend_from_slice(out)
            }
        }
        selected.extend(changed);
        Ok((map.picks(points)?, sides, selected))
    }
}

/// A directed boundary with a corresponding loop on the reverse surface.
/// Offsets move existing samples before the two rings are connected.
pub struct BackingLoop {
    pub perimeter: Vec<usize>,
    pub offsets: Option<Vec<crate::math::Vec3>>,
    pub inner: Vec<[f64; 3]>,
    pub reverse: bool,
}

fn quad_quality(p: [crate::math::Vec3; 4], minimum: f64, cosine: f64) -> Option<f64> {
    let rays = std::array::from_fn::<_, 4, _>(|i| p[(i + 1) % 4] - p[i]);
    let first = rays[0].cross(rays[1]);
    let mut smallest = f64::INFINITY;
    let mut largest = 0.0f64;
    for i in 0..4 {
        let n = rays[i].cross(rays[(i + 1) % 4]);
        let length = n.len();
        if !length.is_finite() || length <= minimum || n.dot(first) <= cosine * length * first.len()
        {
            return None;
        }
        smallest = smallest.min(length);
        largest = largest.max(length);
    }
    Some(smallest / largest)
}

/// Pair compatible neighboring ears by the ratio of minimum to maximum
/// corner area. Resolve ties by descending triangle indices, keeping
/// unmatched triangles in source order. The returned polygons are local
/// indices in the winding of the input loop.
pub fn cap_polygons(
    points: &[[f64; 3]],
    minimum: f64,
    cosine: f64,
) -> Result<Vec<Vec<usize>>, String> {
    use crate::math::Vec3;
    if !minimum.is_finite() || minimum < 0. || !(0.0..1.).contains(&cosine) {
        return Err("invalid cap quality limits".into());
    }
    let triangles = CornerTriangulator::default().triangles(points)?;
    let mut earlier = std::collections::HashMap::new();
    let mut choices = Vec::new();
    for (i, t) in triangles.iter().enumerate() {
        for j in 0..3 {
            let [a, b, c] = [t[j], t[(j + 1) % 3], t[(j + 2) % 3]];
            if let Some(&(k, d)) = earlier.get(&(b, a)) {
                let ids = [a, d, b, c];
                if let Some(score) =
                    quad_quality(ids.map(|v| Vec3::from_array(points[v])), minimum, cosine)
                {
                    choices.push((score, (i, k, ids)));
                }
            }
            if earlier.insert((a, b), (i, c)).is_some() {
                return Err("duplicate directed cap side".into());
            }
        }
    }
    choices.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    let mut taken = vec![false; triangles.len()];
    let mut result = Vec::new();
    for (_, (a, b, ids)) in choices {
        if !taken[a] && !taken[b] {
            taken[a] = true;
            taken[b] = true;
            result.push(ids.to_vec());
        }
    }
    for (i, t) in triangles.iter().enumerate() {
        if !taken[i] {
            result.push(t.to_vec());
        }
    }
    Ok(result)
}

/// Extend a partial mesh along oriented loops, then discard unused points
/// in ascending source order. Caller checks final solid intersections.
/// The input mesh is consumed so no partial edit escapes on failure.
pub fn back_loops(
    mut mesh: crate::mesh::PolyMesh,
    loops: Vec<BackingLoop>,
    minimum: f64,
    cosine: f64,
) -> Result<crate::mesh::PolyMesh, String> {
    use crate::math::Vec3;
    let n = mesh.verts.len();
    if mesh.faces.is_empty()
        || mesh.verts.iter().any(|p| !p.is_finite())
        || mesh
            .faces
            .iter()
            .any(|f| f.verts.len() < 3 || f.verts.iter().any(|&v| v >= n))
    {
        return Err("invalid input patch".into());
    }
    let mut offsets = std::collections::HashSet::new();
    for item in loops {
        let mut rim = item.perimeter;
        let m = rim.len();
        if m < 3
            || m != item.inner.len()
            || rim.iter().any(|&v| v >= n)
            || rim.iter().collect::<std::collections::HashSet<_>>().len() != m
        {
            return Err("expected two matching simple loops".into());
        }
        if item.reverse {
            rim.reverse()
        }
        if let Some(shifts) = item.offsets {
            if shifts.len() != m {
                return Err("missing boundary displacements".into());
            }
            for (&id, shift) in rim.iter().zip(shifts) {
                mesh.verts[id] += shift;
                if !offsets.insert(id) || !mesh.verts[id].is_finite() {
                    return Err("invalid or repeated displacement".into());
                }
            }
        }
        let cap = cap_polygons(&item.inner, minimum, cosine)?;
        let base = mesh.verts.len();
        mesh.verts
            .extend(item.inner.into_iter().map(Vec3::from_array));
        for i in 0..m {
            let prev = (i + m - 1) % m;
            mesh.add_face(vec![rim[i], rim[prev], base + prev, base + i], 0, None);
        }
        for poly in cap {
            mesh.add_face(
                poly.into_iter().rev().map(|j| j + base).collect::<Vec<_>>(),
                0,
                None,
            );
        }
    }
    mesh.compact_unused_verts();
    Ok(mesh)
}

/// Keep the first child at the selected face and append its sibling.
/// The given triples are directed local corner indices of a quad. All
/// corners of unaffected polygons keep their original provenance.
pub struct QuadChildren {
    pub polygons: Vec<Vec<usize>>,
    pub faces: Vec<usize>,
    pub corners: Vec<usize>,
}

pub fn split_panel(
    count: usize,
    before: &[Vec<usize>],
    face: usize,
    pair: [[usize; 3]; 2],
) -> Result<QuadChildren, String> {
    let row = before.get(face).ok_or("missing panel")?;
    if row.len() != 4 || pair.iter().flatten().any(|&i| i >= 4) {
        return Err("invalid panel corners".into());
    }
    let [first, second] = pair.map(|ids| ids.map(|i| row[i]).to_vec());
    let mut polygons = before.to_vec();
    polygons[face] = first;
    polygons.push(second);
    let faces: Vec<_> = (0..before.len()).chain([face]).collect();
    let regions: Vec<_> = faces.iter().map(|&i| vec![i]).collect();
    let proof = PanelLineage::trace(count, before, &polygons, &regions)?;
    let corners = proof
        .corners()
        .iter()
        .map(|group| match group.as_slice() {
            [id] => Ok(*id),
            _ => Err("ambiguous split corner"),
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(QuadChildren {
        polygons,
        faces,
        corners,
    })
}

impl CapLoop {
    /// Switch from cap to wall winding while preserving the first point and
    /// the owner of every outgoing edge.
    pub fn wall_order(mut self) -> Result<Self, String> {
        if self.vertices.len() < 3 || self.vertices.len() != self.walls.len() {
            return Err("invalid cap correspondence".into());
        }
        self.vertices[1..].reverse();
        self.walls.reverse();
        Ok(self)
    }
}

/// One edge-connected patch with a single oriented perimeter.
/// Vertex labels may be sparse; no positions or triangulation are required.
pub fn patch_outline(rows: &[Vec<usize>]) -> Result<CapLoop, String> {
    let mut patch = crate::mesh::PolyMesh::new();
    for row in rows {
        if row.len() < 3
            || row.iter().any(|&v| v > u32::MAX as usize)
            || row.iter().collect::<std::collections::HashSet<_>>().len() != row.len()
        {
            return Err("expected simple polygon rows".into());
        }
        patch.add_face(row.clone(), 0, None);
    }
    if crate::boolean::connected_face_groups(&patch).len() != 1 {
        return Err("expected one connected patch".into());
    }
    let [border] = <[_; 1]>::try_from(patch.build_adjacency().cap_loops()?)
        .map_err(|_| "expected one perimeter")?;
    border.wall_order()
}

/// Verify one closed oriented surface. Evaluate the signed fan integral
/// about a nearby vertex and bound cancellation by its absolute terms.
/// This does not certify geometric self-intersection freedom.
pub fn closed_fan_volume(mesh: &crate::mesh::PolyMesh, relative: f64) -> Result<f64, String> {
    if mesh.verts.len() > u32::MAX as usize
        || mesh.verts.is_empty()
        || mesh.verts.iter().any(|p| !p.is_finite())
        || !(0.0..1.0).contains(&relative)
    {
        return Err("invalid surface or volume tolerance".into());
    }
    let origin = mesh.verts[0];
    let mut used = vec![false; mesh.verts.len()];
    let (mut total, mut magnitude) = (0., 0.);
    let mut seen = std::collections::HashSet::new();
    for face in &mesh.faces {
        let row = &face.verts;
        seen.clear();
        if row.len() < 3 || row.iter().any(|&v| v >= used.len() || !seen.insert(v)) {
            return Err("invalid face in surface integral".into());
        }
        for &v in row {
            used[v] = true;
        }
        let a = mesh.verts[row[0]] - origin;
        for pair in row[1..].windows(2) {
            let b = mesh.verts[pair[0]] - origin;
            let c = mesh.verts[pair[1]] - origin;
            let term = a.dot(b.cross(c));
            total += term;
            magnitude += term.abs();
        }
    }
    let stats = mesh.build_adjacency().surface_report()?;
    if stats.boundary_edges != 0
        || stats.overused_edges != 0
        || stats.inconsistent_edges != 0
        || !stats.disconnected_fans.is_empty()
        || used.contains(&false)
        || crate::boolean::connected_face_groups(mesh).len() != 1
    {
        return Err("expected a single closed manifold".into());
    }
    if !total.is_finite() || !magnitude.is_finite() || total <= relative * magnitude {
        return Err("expected positive oriented volume above cancellation error".into());
    }
    Ok(total / 6.)
}
/// Nominal count when a split panel is tiled with quads and the
/// two stepped profiles (5 and 10 corners) retain their triangular ends.
pub fn panel_tile_count(size: usize) -> Option<usize> {
    match size {
        5 => Some(2),
        10 => Some(5),
        n @ 4..=32 if n % 2 == 0 => Some((n - 2) / 2),
        _ => None,
    }
}
impl CapLoop {
    /// Number of faces for the quad layout with two triangular ends on
    /// a ten-corner stepped opening. Other rings use quads only.
    pub fn tile_count(&self) -> Result<usize, String> {
        Self::opening_count(self.vertices.len())
    }
    pub fn opening_count(size: usize) -> Result<usize, String> {
        match size {
            4 | 10..=32 => {
                panel_tile_count(size).ok_or_else(|| "unsupported opening size".to_string())
            }
            _ => Err("unsupported opening size".into()),
        }
    }
    /// Reconcile generated faces against the directed opening after a fill.
    pub fn check_tiles(&self, tiles: &[Vec<usize>]) -> Result<(), String> {
        self.tile_count()?;
        verify_panel_tiles(&self.vertices, tiles)
    }
}
/// Select all complete openings and keep their deterministic order.
pub fn selected_openings(
    graph: &EdgeAdjacency,
    edges: &[[usize; 2]],
) -> Result<Vec<CapLoop>, String> {
    let mut selected = std::collections::BTreeSet::new();
    for &[a, b] in edges {
        if !selected.insert(crate::mesh::edge_key(a, b)) {
            return Err("duplicate edge".into());
        }
    }
    let loops = graph.cap_loops()?;
    for cap in &loops {
        cap.tile_count()?;
        for (i, &v) in cap.vertices.iter().enumerate() {
            let w = cap.vertices[(i + 1) % cap.vertices.len()];
            if !selected.remove(&crate::mesh::edge_key(v, w)) {
                return Err("select every boundary edge".into());
            }
        }
    }
    if !selected.is_empty() || loops.is_empty() {
        return Err("expected only complete openings".into());
    }
    Ok(loops)
}
pub fn opening_sources(
    rows: &[Vec<usize>],
    edges: &[[usize; 2]],
    tiles: &[Vec<usize>],
) -> Result<Vec<usize>, String> {
    polygon_edges(rows.iter().map(Vec::as_slice))?;
    let graph = EdgeAdjacency::from_loops(rows.iter().map(Vec::as_slice));
    let mut sources = Vec::new();
    for cap in selected_openings(&graph, edges)? {
        let end = sources.len() + cap.tile_count()?;
        cap.check_tiles(tiles.get(sources.len()..end).ok_or("missing tiles")?)?;
        sources.resize(end, cap.walls[0]);
    }
    if sources.len() != tiles.len() {
        return Err("unexpected additional tiles".into());
    }
    Ok(sources)
}

/// Connected sets of panels for a replacement which keeps all outer
/// stations. Components are ordered by the lowest original polygon index.
pub struct PanelRegion {
    pub faces: Vec<usize>,
    pub perimeter: Vec<usize>,
    pub tiles: usize,
}
pub fn panel_regions(
    mesh: &crate::mesh::PolyMesh,
    selection: &[usize],
) -> Result<Vec<PanelRegion>, String> {
    let mut keys = selection.to_vec();
    keys.sort_unstable();
    if keys.is_empty()
        || keys.last().is_some_and(|&i| i >= mesh.faces.len())
        || keys.windows(2).any(|p| p[0] == p[1])
    {
        return Err("select distinct polygons".into());
    }
    let mut subset = crate::mesh::PolyMesh::new();
    subset.faces = keys.iter().map(|&i| mesh.faces[i].clone()).collect();
    let sheets = subset.faces[0].verts.len() == 5;
    let mut reserved = std::collections::BTreeSet::new();
    let mut out = Vec::new();
    let graph = mesh.build_adjacency();
    for component in crate::boolean::connected_face_groups(&subset) {
        let faces: Vec<_> = component.iter().map(|&i| keys[i]).collect();
        let rows: Vec<_> = faces
            .iter()
            .map(|&i| mesh.faces[i].verts.to_vec())
            .collect();
        let perimeter = patch_outline(&rows)?.vertices;
        let size = perimeter.len();
        if perimeter
            .iter()
            .any(|&v| v >= mesh.verts.len() || !reserved.insert(v))
        {
            return Err("invalid or shared panel station".into());
        }
        let tiles = panel_tile_count(size).ok_or("unsupported patch size")?;
        if sheets {
            if faces.len() != 1 || size != 5 {
                return Err("expected independent five-sided sheets".into());
            }
        } else if mesh.faces.len() == 1 {
            if !matches!(size, 4 | 6 | 8) || size != mesh.verts.len() {
                return Err("expected a single polygon profile".into());
            }
        } else {
            if !matches!((faces.len(), size), (1, 4) | (3, 8)) {
                return Err("expected a quad or a three-quad patch".into());
            }
            for row in rows {
                if row.len() != 4 {
                    return Err("expected quad panels".into());
                }
                let mut span = 0;
                for (u, v) in sides(&row) {
                    if graph
                        .edge_faces
                        .get(&crate::mesh::edge_key(u, v))
                        .is_none_or(|owners| owners.len() != 2)
                    {
                        return Err("panel has an unsupported edge".into());
                    }
                    let station = |x| {
                        perimeter
                            .iter()
                            .position(|&id| id == x)
                            .ok_or("interior station")
                    };
                    span += (station(v)? + size - station(u)?) % size;
                }
                if span != size {
                    return Err("panel reverses or crosses the outer cycle".into());
                }
            }
        }
        out.push(PanelRegion {
            faces,
            perimeter,
            tiles,
        });
    }
    Ok(out)
}

/// Compare authored perimeter order with a tiling, including directed
/// interior cancellation. The ring starts at its lowest source label.
pub fn verify_panel_tiles(ring: &[usize], tiles: &[Vec<usize>]) -> Result<(), String> {
    let n = ring.len();
    let count = panel_tile_count(n).ok_or("invalid panel size")?;
    if tiles.len() != count
        || (count == 1 && tiles[0] != ring)
        || (n == 5 && tiles.iter().filter(|row| row.len() == 3).count() != 1)
        || tiles.iter().any(|row| {
            !(row.len() == 4 || (matches!(n, 5 | 10) && row.len() == 3))
                || row.iter().any(|p| !ring.contains(p))
        })
    {
        return Err("unexpected panel tiles".into());
    }
    if patch_outline(tiles)?.vertices != ring {
        return Err("changed directed panel outline".into());
    }
    Ok(())
}

/// Newell vector before normalization. The repair path uses world positions,
/// while a local face normal can shift the origin before calling this routine.
/// The sum/difference form keeps the same arithmetic for single precision.
pub fn newell_vector<T>(vertices: impl IntoIterator<Item = [T; 3]>) -> [T; 3]
where
    T: Copy
        + Default
        + std::ops::Add<Output = T>
        + std::ops::Sub<Output = T>
        + std::ops::Mul<Output = T>
        + std::ops::AddAssign,
{
    let mut it = vertices.into_iter();
    let mut total = [T::default(); 3];
    let Some(first) = it.next() else { return total };
    let mut prev = first;
    for next in it.chain([first]) {
        for (sum, (j, k)) in total.iter_mut().zip([(1, 2), (2, 0), (0, 1)]) {
            *sum += (prev[j] - next[j]) * (prev[k] + next[k]);
        }
        prev = next;
    }
    total
}

/// Projection of a packed ring. Keep world coordinates for coverage
/// and a second chart relative to the arithmetic vertex center for sampling.
pub struct RingProjection {
    pub normal: [f32; 3],
    pub area: f32,
    pub world: Vec<[f32; 2]>,
    pub local: Vec<[f32; 2]>,
}
impl RingProjection {
    fn inner([x, y, z]: [f32; 3], rhs: [f32; 3]) -> f32 {
        x * rhs[0] + y * rhs[1] + z * rhs[2]
    }
    fn normalized(v: [f32; 3]) -> Result<[f32; 3], String> {
        let q = Self::inner(v, v);
        if !q.is_finite() || q < 1e-20 {
            return Err("unstable ring direction".into());
        }
        Ok(v.map(|c| c / q.sqrt()))
    }
    fn outer(lhs: [f32; 3], rhs: [f32; 3]) -> [f32; 3] {
        [(1, 2), (2, 0), (0, 1)].map(|(i, j)| (-lhs[j]).mul_add(rhs[i], lhs[i] * rhs[j]))
    }
    pub fn from_ring(ring: &[[f32; 3]]) -> Result<Self, String> {
        if ring.len() < 3 || ring.iter().flatten().any(|c| !c.is_finite()) {
            return Err("invalid ring".into());
        }
        let vector = newell_vector(ring.iter().copied());
        let normal = Self::normalized(vector)?;
        let axis = Self::normalized(if normal[2].abs() >= 0.9 {
            Self::outer(normal, [1., 0., 0.])
        } else {
            Self::outer([0., 0., 1.], normal)
        })?;
        let other = Self::outer(normal, axis);
        let map = |v| [Self::inner(v, axis), Self::inner(v, other)];
        let mean =
            std::array::from_fn(|k| ring.iter().map(|p| p[k]).sum::<f32>() / ring.len() as f32);
        let world: Vec<_> = ring.iter().copied().map(map).collect();
        let local: Vec<_> = ring.iter().map(|&v| map(difference(v, mean))).collect();
        if world.iter().chain(&local).flatten().any(|c| !c.is_finite()) {
            return Err("projection overflow".into());
        }
        Ok(Self {
            normal,
            area: Self::inner(vector, normal) * 0.5,
            world,
            local,
        })
    }
    pub fn signed_area(&self, points: impl IntoIterator<Item = [f32; 3]>) -> f32 {
        0.5 * Self::inner(newell_vector(points), self.normal)
    }
}

/// Conditions for a sparse polygon partition which introduces no vertices.
pub struct SparseLimits {
    pub max_edge: f32,
    pub min_opening_radians: f32,
    pub min_sine: f32,
    pub min_separation: f32,
    pub half_plane_fraction: f32,
    pub area_tolerance: f32,
}
impl RingProjection {
    fn accepts_corner(
        &self,
        at: [f32; 3],
        next: [f32; 3],
        prev: [f32; 3],
        strict: bool,
        limits: &SparseLimits,
    ) -> Result<bool, String> {
        let forward = difference(next, at);
        let u = Self::normalized(forward)?;
        let v = Self::normalized(difference(prev, at))?;
        let limit = limits.min_opening_radians.cos();
        let oriented = Self::inner(Self::outer(u, v), self.normal);
        Ok(Self::inner(forward, forward).sqrt() <= limits.max_edge
            && Self::inner(u, v) < limit
            && (!strict || oriented > limits.min_sine))
    }

    /// Check a convex tile in directed order against the original normal.
    pub fn tile_area(&self, row: &[[f32; 3]], limits: &SparseLimits) -> Result<f32, String> {
        if row.len() < 3 {
            return Err("missing tile corners".into());
        }
        for (i, &v) in row.iter().enumerate() {
            if !self.accepts_corner(
                v,
                row[(i + 1) % row.len()],
                row[(i + row.len() - 1) % row.len()],
                true,
                limits,
            )? {
                return Err("unsupported tile corner".into());
            }
        }
        let area = self.signed_area(row.iter().copied());
        if !area.is_finite() || area <= 0. {
            return Err("inverted tile".into());
        }
        Ok(area)
    }

    /// Project and check the input prior to searching for tiles. A five
    /// station rectangle may have one extra sample along a straight side.
    pub fn sparse(ring: &[[f32; 3]], limits: &SparseLimits) -> Result<Self, String> {
        let n = ring.len();
        if panel_tile_count(n).is_none()
            || ![
                limits.max_edge,
                limits.min_opening_radians,
                limits.min_sine,
                limits.min_separation,
                limits.half_plane_fraction,
                limits.area_tolerance,
            ]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.)
            || limits.min_opening_radians >= std::f32::consts::PI
            || limits.min_sine >= 1.
        {
            return Err("invalid sparse profile or limits".into());
        }
        let view = Self::from_ring(ring)?;
        let sheet = n == 5;
        let convex = !sheet && n < 10;
        if n >= 10 && (view.normal[0].abs() != 1. || ring.iter().any(|a| a[0] != ring[0][0])) {
            return Err("profile must lie in a constant X plane".into());
        }
        let radius2 = view
            .local
            .iter()
            .map(|&q| {
                let [x, y] = [q[0] - view.local[0][0], q[1] - view.local[0][1]];
                x * x + y * y
            })
            .fold(0., f32::max);
        let min_turn = limits.half_plane_fraction * radius2;
        let mut bends = 0;
        let mut twice = 0.;
        for (i, &point) in ring.iter().enumerate() {
            let j = (i + 1) % n;
            if !view.accepts_corner(point, ring[j], ring[(i + n - 1) % n], convex, limits)? {
                return Err("unsupported profile corner".into());
            }
            if sheet {
                let step = difference(ring[j], point);
                let onward = difference(ring[(j + 1) % n], ring[j]);
                if view.normal[2] < 0.99999
                    || step[2].abs() > 1e-6
                    || (step[0] == 0.) == (step[1] == 0.)
                {
                    return Err("expected an axis aligned sheet".into());
                }
                if Self::outer(step, onward)[2] > 0. {
                    bends += 1
                } else if step[0] * onward[0] + step[1] * onward[1] <= 0. {
                    return Err("sheet turns backward".into());
                }
            }
            let [x, y] = view.local[i];
            let [qx, qy] = view.local[j];
            for (k, &[u, v]) in view.local.iter().enumerate() {
                if k < i && (x - u).hypot(y - v) <= limits.min_separation {
                    return Err("indistinct stations".into());
                }
                if convex && k != i && k != j && (qx - x) * (v - y) - (qy - y) * (u - x) <= min_turn
                {
                    return Err("non-convex profile".into());
                }
            }
            let [a, b] = view.world[i];
            let [c, d] = view.world[j];
            twice += a * d - b * c;
        }
        if sheet && bends != 4 {
            return Err("expected four turns".into());
        }
        let local = chart_area(&view.local) as f32;
        let global = twice * 0.5;
        if !global.is_finite()
            || !local.is_finite()
            || local <= 0.
            || (global - local).abs() > limits.area_tolerance * local
            || 2. * (global.max(local) / std::f32::consts::PI).sqrt() > limits.max_edge
        {
            return Err("unstable or oversized chart".into());
        }
        Ok(view)
    }
}

/// Signed area in chart space, accumulated about the first sample.
pub fn chart_area(points: &[[f32; 2]]) -> f64 {
    let vectors = points
        .iter()
        .map(|&[u, v]| [f64::from(u), f64::from(v), 0.]);
    polygon_vector(vectors, true)[2] * 0.5
}

/// Boundary exposure required by a local replacement.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PanelSpace {
    /// Check contact in the sheet plane without inferring solid volume.
    SheetXY,
    /// Require nearby nonincident points behind the support plane.
    Exterior,
}

fn panel_bounds(
    mesh: &crate::mesh::PolyMesh,
    ids: &[usize],
    space: PanelSpace,
) -> Result<crate::math::Aabb, String> {
    let mut bounds = crate::math::Aabb::empty();
    for &id in ids {
        let mut p = *mesh.verts.get(id).ok_or("invalid panel index")?;
        if !p.is_finite() {
            return Err("nonfinite panel vertex".into());
        }
        if space == PanelSpace::SheetXY {
            p.z = 0.
        }
        bounds.include(p);
    }
    if !bounds.is_valid() {
        return Err("empty panel bounds".into());
    }
    Ok(bounds)
}

/// Check the actual directed tiles and conservatively certify their support
/// against the rest of the mesh. This is a sufficient local condition, not
/// a general intersection solver. Tiles start at first in polygon order.
pub fn verify_exposure(
    mesh: &crate::mesh::PolyMesh,
    ring: &[usize],
    first: usize,
    space: PanelSpace,
    epsilon: f64,
) -> Result<(), String> {
    use crate::math::{Aabb, Vec3};
    if !epsilon.is_finite() || epsilon < 0. {
        return Err("invalid support tolerance".into());
    }
    let count = panel_tile_count(ring.len()).ok_or("unsupported perimeter")?;
    let range = first..first.checked_add(count).ok_or("invalid tile range")?;
    let patch = mesh.faces.get(range.clone()).ok_or("missing tiles")?;
    verify_panel_tiles(
        ring,
        &patch.iter().map(|f| f.verts.to_vec()).collect::<Vec<_>>(),
    )?;
    let base = panel_bounds(mesh, ring, space)?;
    let normal = mesh.face_normal(first);
    if !normal.is_finite() || normal.len_sq() == 0. {
        return Err("degenerate support".into());
    }
    let reference = mesh.verts[ring[0]];
    let height = |i: usize| (mesh.verts[i] - reference).dot(normal);
    if ring.iter().any(|&v| height(v).abs() > epsilon) {
        return Err("nonplanar support".into());
    }
    let axial = ring.len() == 4
        && normal.to_array().into_iter().filter(|x| *x != 0.).count() == 1
        && ring.iter().all(|&id| height(id) == 0.);
    let pad = Vec3::new(epsilon, epsilon, epsilon);
    let search = Aabb {
        min: base.min - pad,
        max: base.max + pad,
    };
    let position = |id: usize| {
        let mut p = mesh.verts[id];
        if space == PanelSpace::SheetXY {
            p.z = 0.
        }
        p
    };
    for (i, panel) in mesh.faces.iter().enumerate() {
        if range.contains(&i) {
            continue;
        }
        let row = panel.verts.as_slice();
        let other = panel_bounds(mesh, row, space)?;
        if !search.overlaps(&other, 0.) {
            continue;
        }
        let common = ring.iter().filter(|v| row.contains(v)).count();
        let adjacent = sides(ring).any(|(a, b)| row.contains(&a) && row.contains(&b));
        if space == PanelSpace::Exterior {
            if (common < 2 || (common == 2 && adjacent))
                && row
                    .iter()
                    .all(|&v| ring.contains(&v) || height(v) < -epsilon)
            {
                continue;
            }
            if !axial
                || row.len() != 4
                || !(1..=2).contains(&common)
                || row.iter().any(|&v| height(v) > 0.)
            {
                return Err("unverified exterior clearance".into());
            }
        }
        let overlap = Aabb {
            min: base.min.max(other.min),
            max: base.max.min(other.max),
        };
        if !overlap.is_valid() {
            continue;
        }
        let low = overlap.min;
        let high = overlap.max;
        if low
            .to_array()
            .into_iter()
            .zip(high.to_array())
            .filter(|(u, v)| u != v)
            .count()
            > 1
        {
            return Err("unverified area of panel contact".into());
        }
        let supported = if low == high {
            ring.iter().any(|&v| row.contains(&v) && position(v) == low)
        } else {
            sides(ring).any(|(a, b)| {
                let segment = [position(a), position(b)];
                (segment == [low, high] || segment == [high, low])
                    && sides(row).any(|s| s == (b, a))
            })
        };
        if !supported {
            return Err("intersection extends beyond shared panel feature".into());
        }
    }
    Ok(())
}

/// Polygon rows in the input ring's address space and the chart that generated them.
pub struct SparseCells {
    pub chart: RingProjection,
    pub rows: Vec<Vec<usize>>,
}

impl SparseCells {
    /// Resolve a candidate in centered coordinates without welding close stations.
    /// Input polygons stay intact. The fan below only measures interior overlap.
    pub fn from_candidate(
        ring: &[[f32; 3]],
        limits: &SparseLimits,
        candidate: impl FnOnce(&RingProjection) -> Result<Vec<Vec<[f32; 2]>>, String>,
    ) -> Result<Self, String> {
        let chart = RingProjection::sparse(ring, limits)?;
        let polygons = candidate(&chart)?;
        if Some(polygons.len()) != panel_tile_count(ring.len())
            || (ring.len() == 4 && polygons[0] != chart.local)
        {
            return Err("unsupported sparse cell layout".into());
        }
        let mut rows = Vec::with_capacity(polygons.len());
        let mut occupied = Vec::new();
        let tolerance = chart.area.sqrt() * 1e-5;
        let mut area = 0.;
        for polygon in polygons {
            match (ring.len(), polygon.len()) {
                (_, 4) | (5 | 10, 3) => {}
                _ => return Err("unexpected sparse cell arity".into()),
            }
            let corners = polygon
                .iter()
                .map(|p| {
                    chart
                        .local
                        .iter()
                        .position(|v| p == v)
                        .ok_or("cell adds a new station")
                })
                .collect::<Result<Vec<_>, _>>()?;
            let points = corners.iter().map(|&id| ring[id]).collect::<Vec<_>>();
            area += chart.tile_area(&points, limits)?;
            let previous = occupied.len();
            for pair in corners[1..].windows(2) {
                let tri = [corners[0], pair[0], pair[1]].map(|i| chart.world[i]);
                if occupied[..previous]
                    .iter()
                    .any(|other| !apart_on_chart(tri, *other, tolerance))
                {
                    return Err("projected cell interiors intersect".into());
                }
                occupied.push(tri);
            }
            rows.push(corners);
        }
        if !area.is_finite() || (area - chart.area).abs() > limits.area_tolerance * chart.area {
            return Err("projected area mismatch".into());
        }
        Ok(Self { chart, rows })
    }
}

// Use the normal of each candidate edge. The overlap allowance is a
// distance in projected units, independent of edge length.
fn apart_on_chart(a: [[f32; 2]; 3], b: [[f32; 2]; 3], allowance: f32) -> bool {
    [a, b].into_iter().any(|vertices| {
        (0..3).any(|i| {
            let [x, y] = vertices[i];
            let [u, v] = vertices[(i + 1) % 3];
            let dx = y - v;
            let dy = u - x;
            let norm = dx.hypot(dy);
            if norm < 1e-12 {
                return false;
            }
            let project = |[s, t]: [f32; 2]| s * (dx / norm) + t * (dy / norm);
            let separated = |left: [[f32; 2]; 3], right: [[f32; 2]; 3]| {
                left.into_iter()
                    .map(project)
                    .fold(f32::NEG_INFINITY, f32::max)
                    <= right.into_iter().map(project).fold(f32::INFINITY, f32::min) + allowance
            };
            separated(a, b) || separated(b, a)
        })
    })
}

/// Choose a polygon tiling with a caller-provided distortion measure.
/// The first objective is the number of triangular cells, across the entire
/// polygon. Cells are emitted from the closing edge in boundary order.
/// The caller enforces convexity and visibility. A None score forbids a cell. Costs must be nonnegative and finite.
pub fn minimum_triangle_layout(
    count: usize,
    usable: impl Fn(usize, usize) -> bool,
    score: impl Fn(&[usize]) -> Option<f32>,
    tie: f32,
) -> Result<Vec<Vec<usize>>, String> {
    if !(3..=64).contains(&count) || !tie.is_finite() || tie < 0. {
        return Err("invalid tiling domain".into());
    }
    #[derive(Copy, Clone)]
    struct Choice {
        count: u8,
        penalty: f32,
        /// Interior stations of the cell incident on the closing chord.
        /// Equal indices indicate a triangle.
        stations: [usize; 2],
    }
    let mut plans = vec![None; count * count];
    let slot = |i: usize, j: usize| i * count + j;
    for hi in 1..count {
        plans[slot(hi - 1, hi)] = Some(Choice {
            count: 0,
            penalty: 0.,
            stations: [hi, hi],
        });
        for lo in (0..hi - 1).rev() {
            if !usable(lo, hi) {
                continue;
            }
            let mut selected: Option<Choice> = None;
            let mut offer = |cell: &[usize], children: &[Choice]| {
                let triangles =
                    u8::from(cell.len() == 3) + children.iter().map(|p| p.count).sum::<u8>();
                if selected.is_some_and(|s| triangles > s.count) {
                    return;
                }
                let Some(local) = score(cell) else { return };
                if !local.is_finite() || local < 0. {
                    return;
                }
                let penalty = children.iter().fold(local, |sum, q| sum + q.penalty);
                if penalty.is_finite()
                    && selected.is_none_or(|s| triangles < s.count || penalty < s.penalty - tie)
                {
                    selected = Some(Choice {
                        count: triangles,
                        penalty,
                        stations: [cell[1], cell[cell.len() - 2]],
                    });
                }
            };
            for a in lo + 1..hi {
                if let (Some(left), Some(right)) = (plans[slot(lo, a)], plans[slot(a, hi)]) {
                    offer(&[lo, a, hi], &[left, right]);
                }
            }
            for a in lo + 1..hi {
                let Some(left) = plans[slot(lo, a)] else {
                    continue;
                };
                for b in a + 1..hi {
                    if let (Some(mid), Some(right)) = (plans[slot(a, b)], plans[slot(b, hi)]) {
                        offer(&[lo, a, b, hi], &[left, mid, right]);
                    }
                }
            }
            plans[slot(lo, hi)] = selected;
        }
    }
    let mut rows = Vec::new();
    let mut todo = vec![(0, count - 1)];
    while let Some((lo, hi)) = todo.pop() {
        let [a, b] = plans[slot(lo, hi)].ok_or("no admissible tiling")?.stations;
        let row = if a == b {
            vec![lo, a, hi]
        } else {
            vec![lo, a, b, hi]
        };
        todo.extend(
            row.windows(2)
                .rev()
                .filter(|w| w[1] - w[0] > 1)
                .map(|w| (w[0], w[1])),
        );
        rows.push(row);
    }
    Ok(rows)
}

/// Require every directed use of an edge on a protected outline to be
/// clear. Flags belong to the outgoing edge of each polygon corner.
/// An empty row denotes a polygon with no edge channel.
pub fn unmarked_perimeters<'a>(
    mesh: &crate::mesh::PolyMesh,
    outlines: impl IntoIterator<Item = &'a [usize]>,
    flags: &[&[u8]],
) -> Result<(), String> {
    use crate::mesh::edge_key;
    if flags.len() != mesh.faces.len() {
        return Err("missing polygon mark rows".into());
    }
    let mut keys = std::collections::BTreeSet::new();
    for row in outlines {
        if row.len() < 3 || row.iter().any(|&v| v >= mesh.verts.len()) {
            return Err("invalid panel outline".into());
        }
        keys.extend(sides(row).map(|(u, v)| edge_key(u, v)));
    }
    for (f, &mask) in mesh.faces.iter().zip(flags) {
        if mask.is_empty() {
            continue;
        }
        if mask.len() != f.verts.len() {
            return Err("incomplete directed marks".into());
        }
        if sides(&f.verts)
            .zip(mask)
            .any(|((u, v), &bits)| bits != 0 && keys.contains(&edge_key(u, v)))
        {
            return Err("marked panel boundary".into());
        }
    }
    Ok(())
}

/// Diagnostics for pairing opposite boundary chains on a rectilinear profile.
/// The values describe candidate strips. They do not prove simplicity or
/// authorize a new edge by themselves.
pub struct StripCompetition {
    pub reflexes: Vec<usize>,
    pub least_folds: usize,
    pub shared_levels: bool,
    pub paired_advances: bool,
}
impl StripCompetition {
    pub fn measure(
        points: &[[f32; 2]],
        min_step: f32,
        chord_tolerance: f32,
        advance_tolerance: f32,
        fraction: f32,
    ) -> Result<Self, String> {
        let n = points.len();
        if !(4..=64).contains(&n)
            || n % 2 != 0
            || points.iter().flatten().any(|u| !u.is_finite())
            || [min_step, chord_tolerance, advance_tolerance, fraction]
                .iter()
                .any(|t| !t.is_finite() || *t < 0.)
        {
            return Err("invalid dimensions for opposite chains".into());
        }
        let vertex = |i: usize| points[i % n];
        let bend = |i: usize, j: usize, k: usize| {
            let [u, v] = difference(vertex(j), vertex(i));
            let [s, t] = difference(vertex(k), vertex(i));
            u * t - v * s
        };
        let mut reflexes = Vec::new();
        for i in 0..n {
            let [x, y] = difference(vertex(i + 1), vertex(i));
            let determinant = bend(i, i + 1, i + 2);
            if (x == 0.) == (y == 0.) || determinant == 0. || !determinant.is_finite() {
                return Err("expected alternating axial sides".into());
            }
            if determinant < 0. {
                reflexes.push((i + 1) % n)
            }
        }
        reflexes.sort_unstable();
        let mut shared_levels = false;
        for axis in 0..2 {
            let mut levels: Vec<_> = points.iter().map(|p| p[axis]).collect();
            levels.sort_by(f32::total_cmp);
            if levels.chunks_exact(2).any(|p| p[0] != p[1])
                || (2..n)
                    .step_by(2)
                    .any(|j| levels[j] - levels[j - 1] < min_step)
            {
                return Err("ambiguous steps".into());
            }
            shared_levels |= reflexes.iter().enumerate().any(|(i, &a)| {
                reflexes[..i]
                    .iter()
                    .any(|&b| points[b][axis] == points[a][axis])
            });
        }
        let least_folds = (0..n / 2)
            .map(|origin| {
                (0..n / 2 - 1)
                    .filter(|&j| {
                        let a = origin + j;
                        let b = origin + n - 1 - j;
                        let quad = [a, a + 1, b - 1, b];
                        (0..4).any(|k| {
                            bend(quad[k], quad[(k + 1) % 4], quad[(k + 2) % 4]) < -chord_tolerance
                        })
                    })
                    .count()
            })
            .min()
            .ok_or("no strips")?;
        let [cx, cy] = [0, 1].map(|i| points.iter().map(|p| p[i]).sum::<f32>() / (n as f32));
        let mut moment = [0.; 3];
        for &p in points {
            let [u, v] = difference(p, [cx, cy]).map(f64::from);
            for (m, t) in moment.iter_mut().zip([u * u, u * v, v * v]) {
                *m += t;
            }
        }
        let heading = (2. * moment[1]).atan2(moment[0] - moment[2]) * 0.5;
        let mut cuts: Vec<_> = points
            .iter()
            .enumerate()
            .map(|(i, &[x, y])| (x * heading.cos() as f32 + y * heading.sin() as f32, i))
            .collect();
        cuts.sort_by(|a, b| a.0.total_cmp(&b.0));
        if !cuts.iter().all(|q| q.0.is_finite())
            || cuts[1].0 - cuts[0].0 < advance_tolerance
            || cuts[n - 1].0 - cuts[n - 2].0 < advance_tolerance
        {
            return Err("ambiguous strip ends".into());
        }
        let arc = |stride: usize| {
            let mut marks = vec![0.];
            let mut length = 0.;
            let mut prev = cuts[0].1;
            for k in 1..n {
                let next = (cuts[0].1 + k * stride) % n;
                let [x, y] = difference(points[next], points[prev]);
                length += (x * x + y * y).sqrt();
                marks.push(length);
                if next == cuts[n - 1].1 {
                    break;
                }
                prev = next;
            }
            for m in &mut marks {
                *m /= length
            }
            marks
        };
        let right = arc(n - 1);
        let paired_advances = arc(1).windows(2).any(|a| {
            right.windows(2).any(|b| {
                (a[1] != 1. || b[1] != 1.)
                    && (a[1] - b[1]).abs()
                        <= advance_tolerance + fraction * (a[1] - a[0]).min(b[1] - b[0])
            })
        });
        Ok(Self {
            reflexes,
            least_folds,
            shared_levels,
            paired_advances,
        })
    }
}

/// Dimensionless distortion weights for convex cells. Angles are in degrees.
#[derive(Clone, Copy)]
pub struct CellMetric {
    pub minimum_angle: f32,
    pub mean_weight: f32,
    pub worst_quad_weight: f32,
    pub parallel_weight: f32,
    pub aspect_weight: f32,
    pub relative_turn: f32,
}

impl CellMetric {
    fn validate(&self) -> Result<(), String> {
        if self.minimum_angle > 180.
            || ![
                self.minimum_angle,
                self.mean_weight,
                self.worst_quad_weight,
                self.parallel_weight,
                self.aspect_weight,
                self.relative_turn,
            ]
            .into_iter()
            .all(|v| v.is_finite() && v >= 0.)
        {
            return Err("invalid cell metric".into());
        }
        Ok(())
    }
    fn evaluate(&self, xy: &[[f32; 2]], row: &[usize], minimum: f32) -> Option<f32> {
        let n = row.len();
        let delta = |a: usize, b: usize| difference(xy[row[a % n]], xy[row[b % n]]);
        let inner = |[x, y]: [f32; 2], [u, v]: [f32; 2]| x * u + y * v;
        let square = |v| inner(v, v);
        let degrees = |x: f32| x.clamp(-1., 1.).acos() * 180. / std::f32::consts::PI;
        let target = if n == 4 { 90. } else { 60. };
        let radius = (0..n).map(|k| square(delta(k, 0))).fold(0., f32::max);
        let mut range = [f32::INFINITY, 0.];
        let mut sum = 0.;
        let mut peak = 0f32;
        for i in 0..n {
            let incoming = delta(i, i + n - 1);
            let outgoing = delta(i + 1, i);
            let length = square(outgoing).sqrt();
            if length <= 1e-9
                || incoming[0] * outgoing[1] - incoming[1] * outgoing[0]
                    <= radius * self.relative_turn
            {
                return None;
            }
            range = [range[0].min(length), range[1].max(length)];
            let scale = (square(incoming) * square(outgoing)).sqrt();
            if !scale.is_finite() || scale == 0. {
                return None;
            }
            let angle = degrees(-inner(incoming, outgoing) / scale);
            if !angle.is_finite() || angle < minimum {
                return None;
            }
            let deviation = (target - angle).abs() / target;
            sum += deviation;
            peak = peak.max(deviation);
        }
        let mean = self.mean_weight * sum / n as f32;
        let skew = self.aspect_weight * (range[1] / range[0]).max(1.).ln();
        if n == 3 {
            return Some(mean + skew);
        }
        let axis = |k| {
            let side = delta(k + 1, k);
            side.map(|c| c / square(side).sqrt())
        };
        let misalignment = |i| degrees(inner(axis(i), axis(i + 2)).abs()) / 90.;
        Some(
            self.worst_quad_weight * peak
                + mean
                + self.parallel_weight * misalignment(0).min(misalignment(1))
                + skew,
        )
    }
}

type ChartPoint = [f64; 2];
fn determinant(a: ChartPoint, b: ChartPoint, c: ChartPoint) -> f64 {
    crate::curves::cross2d(a.into(), b.into(), c.into())
}
fn chord_contact([a, b]: [ChartPoint; 2], [c, d]: [ChartPoint; 2]) -> bool {
    let norm2 = |[u, v]: ChartPoint| u * u + v * v;
    let band = norm2(difference(b, a)).max(norm2(difference(d, c))).max(1.) * 1e-12;
    let crosses = |p, q, r, s| {
        let side = |v| determinant(p, q, v);
        let inside = |v: ChartPoint| {
            side(v).abs() <= band
                && (0..2).all(|k| v[k] >= p[k].min(q[k]) - 1e-9 && v[k] <= p[k].max(q[k]) + 1e-9)
        };
        let left = side(r);
        let right = side(s);
        (
            inside(r) || inside(s),
            left.min(right) < 0. && left.max(right) > 0.,
        )
    };
    let (ends, across) = crosses(a, b, c, d);
    let (other, back) = crosses(c, d, a, b);
    ends || other || (across && back)
}
fn checked_area_twice(vertices: &[ChartPoint]) -> Result<f64, String> {
    let n = vertices.len();
    if !(3..=64).contains(&n) || vertices.iter().flatten().any(|q| !q.is_finite()) {
        return Err("expected a finite simple ring".into());
    }
    let segment = |i: usize| [vertices[i], vertices[(i + 1) % n]];
    let mut total = 0.;
    for i in 0..n {
        let [a, b] = segment(i);
        let [x, y] = difference(a, b);
        if x.hypot(y) <= 1e-9
            || (i + 2..n).any(|j| (i != 0 || j + 1 != n) && chord_contact([a, b], segment(j)))
        {
            return Err("self contact or collapsed side".into());
        }
        total += determinant(vertices[0], a, b);
    }
    if !total.is_finite() || total == 0. {
        return Err("undefined area".into());
    }
    Ok(total)
}

/// Partition a finite simple ring without adding stations. Keep input indices
/// and winding, even on ties. Try the preferred angular floor first and allow
/// smaller convex cells only if that constraint has no solution. Scores use
/// single precision, but every accepted cell is checked in input precision.
pub fn planar_cells(
    vertices: &[ChartPoint],
    metric: CellMetric,
) -> Result<Vec<Vec<usize>>, String> {
    metric.validate()?;
    let signed = checked_area_twice(vertices)?;
    let n = vertices.len();
    let xy: Vec<_> = vertices
        .iter()
        .map(|&[u, v]| [u as f32, (v * signed.signum()) as f32])
        .collect();
    let exact: Vec<_> = xy.iter().map(|p| p.map(f64::from)).collect();
    if checked_area_twice(&exact)? <= 0. {
        return Err("unstable winding".into());
    }
    let accepts = |start: usize, end: usize| {
        if end == start + 1 || end - start == n - 1 {
            return true;
        }
        let [x, y] = [0, 1].map(|i| (xy[start][i] + xy[end][i]) * 0.5);
        let mut odd = false;
        for i in 0..n {
            let j = (i + 1) % n;
            if ![start, end].iter().any(|&v| v == i || v == j)
                && chord_contact([exact[start], exact[end]], [exact[i], exact[j]])
            {
                return false;
            }
            let [u, v] = xy[j];
            let [s, t] = xy[i];
            if (v > y) != (t > y) && x < u + (s - u) * (y - v) / (t - v) {
                odd = !odd
            }
        }
        odd
    };
    let ring: Vec<_> = (0..n).collect();
    let rows = if n <= 4 && metric.evaluate(&xy, &ring, 0.).is_some() {
        vec![ring]
    } else {
        let solve =
            |min| minimum_triangle_layout(n, accepts, |row| metric.evaluate(&xy, row, min), 1e-6);
        solve(metric.minimum_angle).or_else(|_| solve(0.))?
    };
    let mut total = 0.;
    for row in &rows {
        let point = |k: usize| vertices[row[k % row.len()]];
        for k in 0..row.len() {
            let turn = determinant(point(k), point(k + 1), point(k + 2));
            if turn * signed.signum() <= 0. {
                return Err("cell changes winding".into());
            }
            total += determinant(point(0), point(k), point(k + 1));
        }
    }
    if !total.is_finite() || (signed - total).abs() > signed.abs() * 1e-9 {
        return Err("cell area mismatch".into());
    }
    Ok(rows)
}
impl RingProjection {
    /// Compare a coarse lattice against the requested spacing. If the grid
    /// leaves the profile intact, subdivide in its centered frame. A rejected
    /// four-quad decagon is evaluated in the original plane to keep tie order.
    pub fn sparse_layout(
        &self,
        spacing: f32,
        coarse: f32,
        metric: CellMetric,
        mut lattice: impl FnMut(&[[f32; 2]], f32) -> Result<Vec<Vec<[f32; 2]>>, String>,
    ) -> Result<Vec<Vec<[f32; 2]>>, String> {
        let points = &self.local;
        let n = points.len();
        if self.world.len() != n || ![spacing, coarse].iter().all(|v| v.is_finite() && *v > 0.) {
            return Err("invalid sparse lattice inputs".into());
        }
        let unsupported = || "no unique sparse layout".to_string();
        if n == 10 {
            if self.world.iter().flatten().any(|v| v.abs() > 64.) {
                return Err(unsupported());
            }
            let audit = StripCompetition::measure(&self.world, 0.001, 1e-7, 1e-5, 0.25)?;
            if audit.shared_levels
                || audit.paired_advances
                || audit.least_folds < 2
                || audit.reflexes.len() != 3
            {
                return Err(unsupported());
            }
        }
        let grid = lattice(points, coarse)?;
        if n < 10 {
            return Ok(grid);
        }
        if n == 10 && coarse != spacing && grid != lattice(points, spacing)? {
            return Err(unsupported());
        }
        let drawing = if grid.len() == 1 && grid[0] == *points {
            points
        } else {
            if n != 10 || grid.len() != 4 {
                return Err(unsupported());
            }
            let mut acute = false;
            let threshold = metric.minimum_angle.to_radians().cos();
            for cell in grid {
                if cell.len() != 4 {
                    return Err(unsupported());
                }
                for k in 0..4 {
                    let p = cell[k];
                    let [u, v] = difference(cell[(k + 3) % 4], p);
                    let [x, y] = difference(cell[(k + 1) % 4], p);
                    let [r, s] = difference(cell[(k + 1) % 4], cell[(k + 3) % 4]);
                    if !points.contains(&p) || v * r - u * s <= 1e-6 {
                        return Err(unsupported());
                    }
                    acute |=
                        u * x + v * y > threshold * (u * u + v * v).sqrt() * (x * x + y * y).sqrt();
                }
            }
            if !acute {
                return Err(unsupported());
            }
            &self.world
        };
        let plane = drawing
            .iter()
            .map(|&[x, y]| [-f64::from(y), f64::from(x)])
            .collect::<Vec<_>>();
        let selection = planar_cells(&plane, metric)?;
        Ok(selection
            .into_iter()
            .map(|row| row.into_iter().map(|id| points[id]).collect())
            .collect())
    }
}

/// Limits shared by two-axis cuts in planar charts. Budgets count intervals,
/// so both endpoints of a span fit in a one-interval budget.
#[derive(Clone, Copy)]
pub struct ChartBudget {
    pub intervals: usize,
    pub cells: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChartGridError {
    Invalid,
    Limit,
    TooClose,
    Corners,
    Collapsed,
    Straight,
    Contact,
    ZeroArea,
}

fn closest_level<T>(query: T, band: T, levels: impl IntoIterator<Item = T>) -> T
where
    T: Copy + PartialOrd + std::ops::Sub<Output = T>,
{
    levels
        .into_iter()
        .fold((query, band), |(best, radius), item| {
            let d = if query > item {
                query - item
            } else {
                item - query
            };
            if d < radius {
                (item, d)
            } else {
                (best, radius)
            }
        })
        .0
}

impl ChartBudget {
    fn dimensions(&self, w: usize, h: usize) -> Result<(), ChartGridError> {
        if w == 0 || h == 0 || w > self.intervals || h > self.intervals || w > self.cells / h {
            return Err(ChartGridError::Limit);
        }
        Ok(())
    }
    fn bounds(&self, points: &[[f32; 2]], step: f64) -> Result<[[f32; 2]; 2], ChartGridError> {
        if points.len() < 3
            || !step.is_finite()
            || step <= 0.
            || self.intervals > 1_000_000
            || points.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(ChartGridError::Invalid);
        }
        let spans = [0, 1].map(|i| {
            points
                .iter()
                .fold([f32::INFINITY, f32::NEG_INFINITY], |[a, b], p| {
                    [a.min(p[i]), b.max(p[i])]
                })
        });
        if spans.iter().any(|[a, b]| a >= b) {
            return Err(ChartGridError::TooClose);
        }
        Ok(spans)
    }

    /// Keep guide positions exact, or snap near regularly spaced cuts to
    /// axis-parallel sides and subdivide any resulting oversized intervals.
    pub fn lines(
        &self,
        ring: &[[f32; 2]],
        step: f64,
        guides: Option<&[Vec<f32>; 2]>,
        precision: f32,
    ) -> Result<[Vec<f32>; 2], ChartGridError> {
        let extents = self.bounds(ring, step)?;
        if !precision.is_finite()
            || precision < 0.
            || !(step as f32).is_finite()
            || step as f32 == 0.
        {
            return Err(ChartGridError::Invalid);
        }
        let count = |span: f32| ((f64::from(span) / step - 1e-6).ceil() as usize).max(1);
        let at =
            |lo: f32, hi: f32, i: usize, total: usize| lo + (hi - lo) * i as f32 / total as f32;
        let axis = |k: usize| -> Result<Vec<f32>, ChartGridError> {
            let [lo, hi] = extents[k];
            if let Some(g) = guides {
                if g[k].iter().any(|t| !t.is_finite()) {
                    return Err(ChartGridError::Invalid);
                }
                let mut row = vec![lo, hi];
                row.extend(
                    g[k].iter()
                        .copied()
                        .filter(|v| lo + precision < *v && *v < hi - precision),
                );
                row.sort_by(f32::total_cmp);
                row.dedup();
                if row.windows(2).any(|p| p[1] - p[0] <= precision) {
                    return Err(ChartGridError::TooClose);
                }
                return Ok(row);
            }
            let n = count(hi - lo);
            self.dimensions(n, 1)?;
            let side = 1 - k;
            let mut candidates = Vec::new();
            for (p, q) in sides(ring) {
                let delta = difference(p, q);
                if lo < p[k] && p[k] < hi && delta[k].abs() < 1e-5 && delta[side].abs() > 1e-5 {
                    candidates.push(p[k]);
                }
            }
            candidates.sort_by(f32::total_cmp);
            candidates.dedup();
            let radius = step as f32 / 4.;
            let mut row = vec![lo];
            for i in 1..=n {
                let base = *row.last().unwrap();
                let end = if i == n {
                    hi
                } else {
                    let t = closest_level(at(lo, hi, i, n), radius, candidates.iter().copied());
                    if t - base < radius || hi - t < radius {
                        continue;
                    }
                    t
                };
                let m = count(end - base);
                if m > self.intervals - (row.len() - 1) {
                    return Err(ChartGridError::Limit);
                }
                row.extend((1..m).map(|j| at(base, end, j, m)));
                row.push(end);
            }
            Ok(row)
        };
        let grid = [axis(0)?, axis(1)?];
        self.dimensions(grid[0].len() - 1, grid[1].len() - 1)?;
        Ok(grid)
    }
}
/// Subdivide a monotone ring, maximizing the smallest angle across the
/// supplied sweep directions. Return source indices without rotating cells.
/// None means the input should remain a single polygon.
pub fn monotone_strip(points: &[[f32; 2]], directions: &[[f32; 2]]) -> Option<Vec<Vec<usize>>> {
    let n = points.len();
    if n <= 4
        || points
            .iter()
            .chain(directions)
            .flatten()
            .any(|v| !v.is_finite())
    {
        return None;
    }
    let delta = |a: usize, b: usize| difference(points[a], points[b]);
    let dot = |[x, y]: [f32; 2], [u, v]: [f32; 2]| x * u + y * v;
    let length = |u| f32::sqrt(dot(u, u));
    let cross = |[x, y]: [f32; 2], [u, v]: [f32; 2]| x * v - y * u;
    let turns = |a, b, c| cross(delta(b, a), delta(c, a));
    let assess = |tri: [usize; 3]| -> Option<f32> {
        let [a, b, c] = tri;
        if turns(a, b, c) <= 1e-9 {
            return None;
        }
        let mut worst = f32::MAX;
        for i in 0..3 {
            let u = delta(tri[(i + 1) % 3], tri[i]);
            let v = delta(tri[(i + 2) % 3], tri[i]);
            worst = worst.min((dot(u, v) / (length(u) * length(v))).clamp(-1., 1.).acos());
        }
        for j in 0..n {
            if tri.iter().any(|&i| points[i] == points[j]) {
                continue;
            }
            let mut inside = true;
            for k in 0..3 {
                let p = tri[k];
                let q = tri[(k + 1) % 3];
                inside &= turns(p, q, j) > 1e-7;
                let x = length(delta(j, p));
                let y = length(delta(j, q));
                if x > 1e-5 && y > 1e-5 && (x + y - length(delta(q, p))).abs() < 1e-5 {
                    return None;
                }
            }
            if inside {
                return None;
            }
        }
        Some(worst)
    };
    let sweep = |axis: [f32; 2]| -> Option<(f32, Vec<[usize; 3]>)> {
        let level = |i: usize| dot(points[i], axis);
        let mut start = 0;
        let mut stop = 0;
        for i in 1..n {
            if level(i) < level(start) {
                start = i
            }
            if level(i) > level(stop) {
                stop = i
            }
        }
        if start == stop {
            return None;
        }
        let mut front = [start; 2];
        let mut output = Vec::with_capacity(n - 2);
        let mut sum = 0.;
        let mut score = f32::MAX;
        while front != [stop; 2] {
            let [p, q] = front;
            let next = [(p + 1) % n, (q + n - 1) % n];
            let mut take = None;
            let mut skip = None;
            for side in 0..2 {
                if front[side] == stop {
                    continue;
                }
                let tip = next[side];
                if level(tip) < level(front[side]) {
                    return None;
                }
                if let Some(quality) = assess([p, tip, q]) {
                    if !take.is_some_and(|(_, prior)| prior >= quality) {
                        take = Some((side, quality))
                    }
                } else if skip.is_none()
                    && (points[p] == points[q] || points[tip] == points[front[1 - side]])
                {
                    skip = Some(side);
                }
            }
            let side = if let Some((side, quality)) = take {
                let k = next[side];
                sum += 0.5 * f64::from(turns(p, k, q));
                score = score.min(quality);
                output.push([p, k, q]);
                side
            } else {
                skip?
            };
            front[side] = next[side];
        }
        (!output.is_empty() && (sum - chart_area(points)).abs() <= 1e-4 * sum.max(1.))
            .then_some((score, output))
    };
    let mut best = None;
    for &d in directions {
        if let Some((score, rows)) = sweep(d) {
            if best.as_ref().is_none_or(|(prior, _)| score > *prior) {
                best = Some((score, rows))
            }
        }
    }
    let (_, rows) = best?;
    let combine = |a: [usize; 3], b: [usize; 3]| -> Option<Vec<usize>> {
        for i in 0..3 {
            let x = a[i];
            let y = a[(i + 1) % 3];
            if let Some(j) =
                (0..3).find(|j| points[b[*j]] == points[y] && points[b[(*j + 1) % 3]] == points[x])
            {
                let face = vec![x, b[(j + 2) % 3], y, a[(i + 2) % 3]];
                for t in 0..4 {
                    let u = delta(face[(t + 1) % 4], face[t]);
                    let v = delta(face[(t + 2) % 4], face[(t + 1) % 4]);
                    if cross(u, v) <= 1e-4 * length(u) * length(v) {
                        return None;
                    }
                }
                return Some(face);
            }
        }
        None
    };
    let mut result = Vec::new();
    let mut iter = rows.into_iter().peekable();
    while let Some(row) = iter.next() {
        if let Some(merged) = iter.peek().and_then(|b| combine(row, *b)) {
            result.push(merged);
            iter.next();
        } else {
            result.push(row.to_vec())
        }
    }
    Some(result)
}

/// Directed side subdivision for a group of clipped polygons. Equal-distance
/// points follow first use across the polygon stream, including at a T junction.
struct SideIndex {
    positions: Vec<[f32; 2]>,
    by_x: Vec<usize>,
}
fn chart_norm([x, y]: [f32; 2]) -> f32 {
    (x * x + y * y).sqrt()
}
fn chart_distance(a: [f32; 2], b: [f32; 2]) -> f32 {
    chart_norm(difference(a, b))
}
fn chart_det([x, y]: [f32; 2], [u, v]: [f32; 2]) -> f32 {
    x * v - y * u
}
fn chart_inner([x, y]: [f32; 2], [u, v]: [f32; 2]) -> f32 {
    x * u + y * v
}
impl SideIndex {
    fn build(positions: Vec<[f32; 2]>) -> Self {
        let mut by_x = (0..positions.len()).collect::<Vec<_>>();
        by_x.sort_unstable_by(|&a, &b| positions[a][0].total_cmp(&positions[b][0]));
        Self { positions, by_x }
    }
    fn collect(polygons: &[Vec<[f32; 2]>], separation: f32) -> Self {
        use std::collections::HashMap;
        let mut accepted = Vec::new();
        let mut index: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
        let width = (2. * f64::from(separation)).max(1e-4);
        for &p in polygons.iter().flatten() {
            let [u, v] = p.map(|x| (f64::from(x) / width).floor() as i64);
            let redundant = (-1..=1).any(|x| {
                (-1..=1).any(|y| {
                    index
                        .get(&(u.saturating_add(x), v.saturating_add(y)))
                        .is_some_and(|ids| {
                            ids.iter().any(|&i| {
                                if separation == 0. {
                                    p == accepted[i]
                                } else {
                                    chart_distance(p, accepted[i]) <= separation
                                }
                            })
                        })
                })
            });
            if !redundant {
                index.entry((u, v)).or_default().push(accepted.len());
                accepted.push(p);
            }
        }
        Self::build(accepted)
    }
    fn subdivide(
        &self,
        ring: &[[f32; 2]],
        margin: f32,
        remaining: &mut usize,
    ) -> Result<Vec<[f32; 2]>, ChartGridError> {
        let mut output = Vec::new();
        let mut spans = Vec::new();
        for (start, end) in sides(ring) {
            let span = chart_distance(start, end);
            let pad = span * 1.00001 + 0.0001;
            let right = start[0].max(end[0]);
            let left = start[0].min(end[0]);
            let begin = self
                .by_x
                .partition_point(|&key| right - self.positions[key][0] > pad);
            let stop = self
                .by_x
                .partition_point(|&key| self.positions[key][0] - left <= pad);
            spans.clear();
            for &key in &self.by_x[begin..stop] {
                let p = self.positions[key];
                let along = chart_distance(start, p);
                let rest = chart_distance(end, p);
                if along > margin && rest > margin && (along + rest - span).abs() < 1e-5 {
                    spans.push((along, key));
                }
            }
            spans.sort_unstable_by(|(x, i), (y, j)| x.total_cmp(y).then(i.cmp(j)));
            *remaining = remaining
                .checked_sub(spans.len() + 1)
                .ok_or(ChartGridError::Corners)?;
            output.push(start);
            output.extend(spans.iter().map(|&(_, key)| self.positions[key]));
        }
        Ok(output)
    }
}

fn compact_chart(ring: &[[f32; 2]], margin: f32) -> Vec<[f32; 2]> {
    let mut row = Vec::new();
    for &p in ring {
        if row.last().is_none_or(|&q| chart_distance(q, p) > margin) {
            row.push(p)
        }
    }
    if row.len() > 1 && chart_distance(row[0], row[row.len() - 1]) <= margin {
        row.pop();
    }
    row
}
/// Clip in the input precision. Preserve authored side stations even when
/// collinear, while removing synthetic points from the same clipping plane.
fn chart_window(ring: &[[f32; 2]], bounds: [[f32; 2]; 2], snap: f32) -> Vec<[f32; 2]> {
    let mut output = ring.to_vec();
    let mut scratch = Vec::new();
    let boundary = |p: [f32; 2], eps: f32| {
        (0..2).any(|axis| bounds[axis].iter().any(|&v| (p[axis] - v).abs() < eps))
    };
    for (axis, range) in bounds.iter().enumerate() {
        for (i, &value) in range.iter().enumerate() {
            let contains = |p: [f32; 2]| {
                if i == 0 {
                    p[axis] - value >= -1e-6
                } else {
                    p[axis] - value <= 1e-6
                }
            };
            let Some(mut before) = output.last().copied() else {
                return output;
            };
            scratch.clear();
            for &p in &output {
                if contains(before) != contains(p) {
                    let offset = difference(p, before);
                    let u = (value - before[axis]) / offset[axis];
                    scratch.push(std::array::from_fn(|j| before[j] + offset[j] * u));
                }
                if contains(p) {
                    scratch.push(p)
                }
                before = p;
            }
            std::mem::swap(&mut scratch, &mut output);
        }
    }
    let mut row = compact_chart(&output, snap);
    let tangent = |row: &[[f32; 2]], k: usize| {
        let n = row.len();
        (
            difference(row[k], row[(k + n - 1) % n]),
            difference(row[(k + 1) % n], row[k]),
        )
    };
    while row.len() > 3 {
        let spike = (0..row.len()).find(|&k| {
            let (a, b) = tangent(&row, k);
            chart_norm(a) <= snap
                || (chart_inner(a, b) < 0.
                    && chart_det(a, b).abs() < 1e-5 * chart_norm(a) * chart_norm(b))
        });
        if let Some(k) = spike {
            row.remove(k);
        } else {
            break;
        }
    }
    for k in (0..row.len()).rev() {
        if row.len() <= 3 {
            break;
        }
        let (a, b) = tangent(&row, k);
        if boundary(row[k], 1e-6) && !ring.contains(&row[k]) && chart_det(a, b).abs() < 1e-9 {
            row.remove(k);
        }
    }
    if row.len() >= 3 && row.iter().all(|&p| boundary(p, 1e-5)) {
        let [x, y] =
            [0, 1].map(|i| row.iter().map(|p| f64::from(p[i])).sum::<f64>() / row.len() as f64);
        let count = sides(ring)
            .filter(|&(p, q)| {
                let [u, v] = p.map(f64::from);
                let [s, t] = q.map(f64::from);
                (v > y) != (t > y) && x < u + (y - v) * (s - u) / (t - v)
            })
            .count();
        if count % 2 == 0 {
            row.clear()
        }
    }
    row
}
type ChartRows = Vec<Vec<[f32; 2]>>;

/// Clip a simple planar ring to a bounded grid. Coordinates are single
/// precision. Area checks use double precision.
pub struct ChartLayout {
    pub budget: ChartBudget,
    pub max_corners: usize,
    pub snap: f32,
}
impl ChartLayout {
    fn polygons(ring: Vec<[f32; 2]>) -> ChartRows {
        let axes = [[1., 0.001], [1., -0.001], [0.001, 1.], [-0.001, 1.]];
        if let Some(rows) = monotone_strip(&ring, &axes) {
            rows.iter()
                .map(|ids| ids.iter().map(|&i| ring[i]).collect())
                .collect()
        } else {
            vec![ring]
        }
    }
    fn windows(
        &self,
        points: &[[f32; 2]],
        step: f64,
        markers: Option<&[Vec<f32>; 2]>,
    ) -> Result<ChartRows, ChartGridError> {
        let mut ring = compact_chart(points, 1e-5);
        if ring.len() < 3 {
            return Err(ChartGridError::Collapsed);
        }
        let expected = chart_area(&ring);
        if expected < 0. {
            ring.reverse()
        }
        let [xs, ys] = self.budget.lines(&ring, step, markers, self.snap)?;
        let mut left = self.max_corners;
        let mut area = 0.;
        let mut cells = Vec::new();
        for col in xs.windows(2) {
            for row in ys.windows(2) {
                let piece = chart_window(&ring, [[col[0], col[1]], [row[0], row[1]]], self.snap);
                if piece.len() < 3 {
                    continue;
                }
                let amount = chart_area(&piece);
                if amount.abs() <= 1e-6 {
                    continue;
                }
                if !amount.is_finite() {
                    return Err(ChartGridError::Invalid);
                }
                if piece.iter().enumerate().any(|(i, &a)| {
                    piece[..i]
                        .iter()
                        .any(|&b| chart_distance(a, b) <= self.snap)
                }) {
                    return Ok(Self::polygons(ring));
                }
                left = left
                    .checked_sub(piece.len())
                    .ok_or(ChartGridError::Corners)?;
                area += amount;
                cells.push(piece);
            }
        }
        if cells.len() < 2 || (area - expected.abs()).abs() >= 1e-4 * area.abs().max(1.) {
            return Ok(Self::polygons(ring));
        }
        let edge = SideIndex::collect(&cells, self.snap);
        let mut free = self.max_corners;
        let mut result = Vec::new();
        for part in cells {
            let refined = edge.subdivide(&part, self.snap, &mut free)?;
            result.extend(Self::polygons(refined));
        }
        Ok(result)
    }
}
fn corner_orientation(p: [f32; 2], q: [f32; 2]) -> f64 {
    let [a, b] = p.map(f64::from);
    let [c, d] = q.map(f64::from);
    a * d - b * c
}
fn chart_conflict(x: [f32; 2], y: [f32; 2], u: [f32; 2], v: [f32; 2]) -> bool {
    let classify = |a, b, c, d| {
        let direction = difference(b, a);
        let side = |p| corner_orientation(direction, difference(p, a));
        let on = |p: [f32; 2]| {
            side(p).abs() <= 1e-12
                && (0..2).all(|i| (a[i].min(b[i])..=a[i].max(b[i])).contains(&p[i]))
        };
        let across = side(c).min(side(d)) < 0. && side(c).max(side(d)) > 0.;
        (across, on(c) || on(d))
    };
    let (a, t) = classify(x, y, u, v);
    let (b, s) = classify(u, v, x, y);
    s || t || (a && b)
}

impl ChartLayout {
    /// Keep collinear stations as constraints, independently of winding.
    pub fn partition(
        &self,
        points: &[[f32; 2]],
        step: f64,
        guides: Option<&[Vec<f32>; 2]>,
    ) -> Result<ChartRows, ChartGridError> {
        use ChartGridError as Error;
        if points.len() < 3
            || !self.snap.is_finite()
            || self.snap < 1e-5
            || points.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(Error::Invalid);
        }
        let mut polygon = points.to_vec();

        loop {
            let count = polygon.len();
            let mut k = 0;
            while polygon.len() > 3 && k < polygon.len() {
                let n = polygon.len();
                let start = polygon[(k + n - 1) % n];
                let end = polygon[(k + 1) % n];
                let p = polygon[k];
                let along = difference(p, start);
                let full = difference(end, start);
                let span = chart_norm(full);
                if span > 1e-5
                    && chart_det(along, full).abs() / span < 1e-6
                    && chart_inner(along, difference(end, p)) > 0.
                {
                    polygon.remove(k);
                } else {
                    k += 1
                }
            }
            if count == polygon.len() {
                break;
            }
        }
        let n = polygon.len();
        let mut winding = 0.;
        for (i, (a, b)) in sides(&polygon).enumerate() {
            let ray = difference(b, a);
            let onward = difference(polygon[(i + 2) % n], b);
            if chart_inner(ray, ray) <= 1e-12 || corner_orientation(ray, onward).abs() <= 1e-12 {
                return Err(Error::Straight);
            }
            for j in i + 2..n {
                let next = (j + 1) % n;
                if next != i && chart_conflict(a, b, polygon[j], polygon[next]) {
                    return Err(Error::Contact);
                }
            }
            winding += corner_orientation(a, b);
        }
        if winding.abs() <= 1e-12 {
            return Err(Error::ZeroArea);
        }
        self.windows(points, step, guides)
    }
}

/// Source of perimeters for in-place retessellation or closure.
/// Both variants use original, zero-based indices.
pub enum PatchSource<'a> {
    Regions(&'a [usize]),
    Borders(&'a [[usize; 2]]),
}
/// A disjoint replacement with an explicit data donor.
pub struct PatchRun {
    pub perimeter: Vec<usize>,
    pub donor: usize,
    pub output: std::ops::Range<usize>,
}
/// Maximum output size and separation work, checked before tessellation.
pub struct PatchCapacity {
    pub polygons: usize,
    pub corners: usize,
    pub comparisons: usize,
    pub payload_bytes: usize,
}
/// Ordered source spans for surviving faces, followed by new polygon runs.
/// New faces have a polygon donor but no inherited corner samples.
pub struct PatchPlan {
    pub kept: Vec<(usize, std::ops::Range<usize>)>,
    pub runs: Vec<PatchRun>,
    pub generated: std::ops::Range<usize>,
}
impl PatchPlan {
    /// Build against a validated mesh. The label function returns an equality
    /// key and the number of bytes replicated per output polygon.
    pub fn build<K: Eq>(
        mesh: &crate::mesh::PolyMesh,
        source: PatchSource<'_>,
        marks: &[&[u8]],
        label: impl Fn(usize) -> (K, usize),
        limit: PatchCapacity,
    ) -> Result<Self, String> {
        if marks.len() != mesh.faces.len() {
            return Err("missing polygon mark rows".into());
        }
        let mut replaced = vec![false; mesh.faces.len()];
        let mut runs = Vec::new();
        match source {
            PatchSource::Borders(edges) => {
                for path in selected_openings(&mesh.build_adjacency(), edges)? {
                    let size = path.tile_count()?;
                    let donor = *path.walls.first().ok_or("missing adjacent face")?;
                    runs.push(PatchRun {
                        perimeter: path.vertices,
                        donor,
                        output: 0..size,
                    });
                }
            }
            PatchSource::Regions(ids) => {
                for patch in panel_regions(mesh, ids)? {
                    let donor = patch.faces[0];
                    let key = label(donor).0;
                    for face in patch.faces {
                        if label(face).0 != key
                            || (patch.perimeter.len() != 5 && marks[face].iter().any(|&x| x != 0))
                        {
                            return Err("incompatible region labels or marks".into());
                        }
                        replaced[face] = true;
                    }
                    runs.push(PatchRun {
                        perimeter: patch.perimeter,
                        donor,
                        output: 0..patch.tiles,
                    });
                }
            }
        }
        if runs.is_empty() {
            return Err("empty patch request".into());
        }
        unmarked_perimeters(mesh, runs.iter().map(|r| r.perimeter.as_slice()), marks)?;
        let mut kept = Vec::new();
        let mut cursor = 0;
        let mut corners = 0usize;
        let err = "replacement exceeds capacity";
        for (id, face) in mesh.faces.iter().enumerate() {
            let start = cursor;
            cursor += face.verts.len();
            if !replaced[id] {
                kept.push((id, start..cursor));
                corners += cursor - start;
            }
        }
        let mut end = kept.len();
        let mut bytes = limit.payload_bytes;
        for r in &mut runs {
            let count = r.output.len();
            let start = end;
            end = end.checked_add(count).ok_or(err)?;
            r.output = start..end;
            bytes = bytes
                .checked_sub(count.checked_mul(label(r.donor).1).ok_or(err)?)
                .ok_or(err)?;
            corners = corners
                .checked_add(count.checked_mul(4).ok_or(err)?)
                .ok_or(err)?;
        }
        if end > limit.polygons
            || corners > limit.corners
            || corners > limit.comparisons / runs.len()
        {
            return Err(err.into());
        }
        Ok(Self {
            generated: kept.len()..end,
            kept,
            runs,
        })
    }
    /// Verify ranges and each oriented cap against the final assembled mesh.
    pub fn check(&self, mesh: &crate::mesh::PolyMesh, epsilon: f64) -> Result<(), String> {
        if mesh.faces.len() != self.generated.end {
            return Err("unexpected patch count".into());
        }
        for run in &self.runs {
            let space = if run.perimeter.len() == 5 {
                PanelSpace::SheetXY
            } else {
                PanelSpace::Exterior
            };
            verify_exposure(mesh, &run.perimeter, run.output.start, space, epsilon)?;
        }
        Ok(())
    }
}
impl PatchRun {
    /// Map local chart rows back to point labels and projected coordinates.
    pub fn materialize(&self, cells: &SparseCells) -> Result<Vec<Vec<(usize, [f32; 2])>>, String> {
        if cells.rows.len() != self.output.len() || cells.chart.local.len() != self.perimeter.len()
        {
            return Err("chart does not fit replacement".into());
        }
        cells
            .rows
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&i| {
                        self.perimeter
                            .get(i)
                            .map(|&id| (id, cells.chart.local[i]))
                            .ok_or_else(|| "unknown chart station".into())
                    })
                    .collect()
            })
            .collect()
    }
}

/// Structural faults are separate from shading and caller metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceFault {
    Size,
    Arity(usize),
    Index(usize),
    Area(usize),
    Unused,
    Marks,
    Opposite,
    Contact,
    Coincident,
}
/// Limits in mesh units. The area threshold is inclusive.
pub struct SurfaceLimits {
    pub elements: usize,
    pub arity: usize,
    pub min_area: f64,
}
impl SurfaceLimits {
    /// Check the index stream before invoking area or incidence queries.
    pub fn check(&self, mesh: &crate::mesh::PolyMesh) -> Result<(), SurfaceFault> {
        use SurfaceFault as E;
        let n = mesh.verts.len();
        if self.min_area < 0.
            || !self.min_area.is_finite()
            || n == 0
            || n > self.elements
            || mesh.faces.is_empty()
            || mesh.faces.len() > self.elements
            || mesh.verts.iter().any(|v| !v.is_finite())
        {
            return Err(E::Size);
        }
        let mut visited = vec![None; n];
        for (id, face) in mesh.faces.iter().enumerate() {
            if !(3..=self.arity).contains(&face.verts.len()) {
                return Err(E::Arity(id));
            }
            for &point in &face.verts {
                if visited.get_mut(point).ok_or(E::Index(id))?.replace(id) == Some(id) {
                    return Err(E::Index(id));
                }
            }
            let area = mesh.face_area(id);
            if !area.is_finite() || area < self.min_area {
                return Err(E::Area(id));
            }
        }
        if visited.iter().any(Option::is_none) {
            return Err(E::Unused);
        }
        Ok(())
    }
}
/// Use after SurfaceLimits::check. Closed sets must also pass the solid checks.
pub fn manifold_or_open(mesh: &crate::mesh::PolyMesh) -> bool {
    let report = crate::MeshInvariants::compute(mesh);
    report.consistent_winding
        && (
            report.non_manifold_edges,
            report.non_manifold_verts,
            report.degenerate_faces,
        ) == (0, 0, 0)
        && (report.boundary_edges != 0 || report.is_valid_solid())
}
/// Validate directed edge data and point uniqueness at single precision.
/// No welding or coordinate edits. With a cut mask, duplicate positions
/// across components may occur only on marked borders. Marking every
/// edge permits arbitrary contact between independent sheets.
pub fn check_sheet_positions(
    mesh: &crate::mesh::PolyMesh,
    marks: &[&[u8]],
    cut_mask: Option<u8>,
    max_abs: f32,
) -> Result<(), SurfaceFault> {
    use crate::invariants::{dsu_find, dsu_union};
    use SurfaceFault as E;
    use std::collections::{BTreeMap, BTreeSet};
    let n = mesh.verts.len();
    if n > u32::MAX as usize || !max_abs.is_finite() || max_abs < 0. {
        return Err(E::Size);
    }
    if marks.len() != mesh.faces.len() {
        return Err(E::Marks);
    }
    let mask = cut_mask.unwrap_or(0);
    let mut components: Vec<_> = (0..n as u32).collect();
    let mut edges = BTreeMap::new();
    let mut split_all = mask != 0 && !mesh.faces.is_empty();
    let mut mismatch = false;
    for (id, (face, &row)) in mesh.faces.iter().zip(marks).enumerate() {
        let vertices = &face.verts;
        if !row.is_empty() && row.len() != vertices.len() {
            return Err(E::Marks);
        }
        split_all &= !row.is_empty() && row.iter().all(|v| v & mask != 0);
        for (i, (a, b)) in sides(vertices).enumerate() {
            if a >= n || b >= n {
                return Err(E::Index(id));
            }
            if mask != 0 {
                dsu_union(&mut components, a as u32, b as u32)
            }
            if let Some(&bits) = row.get(i) {
                let (uses, first) = edges
                    .entry(crate::mesh::edge_key(a, b))
                    .or_insert((0usize, bits));
                *uses += 1;
                mismatch |= *first != bits;
            }
        }
    }
    let mut eligible = vec![split_all; n];
    if !split_all && mask != 0 && marks.iter().all(|r| !r.is_empty()) {
        for ((u, v), (uses, bits)) in edges {
            if uses == 1 && bits & mask != 0 {
                eligible[u] = true;
                eligible[v] = true;
            }
        }
    }
    let separated = eligible.iter().any(|&v| v);
    let mut occupied = BTreeMap::new();
    let mut locations = BTreeSet::new();
    for (i, &p) in mesh.verts.iter().enumerate() {
        let xyz = p.to_array().map(|x| x as f32);
        if !p.is_finite() || xyz.iter().any(|x| x.abs() > max_abs) {
            return Err(E::Coincident);
        }
        let key = xyz.map(|x| if x == 0. { 0 } else { x.to_bits() });
        if separated
            && occupied
                .insert(key, eligible[i])
                .is_some_and(|prior| !(prior && eligible[i]))
        {
            return Err(E::Contact);
        }
        let owner = if separated {
            dsu_find(&mut components, i as u32)
        } else {
            0
        };
        if !locations.insert((key, owner)) {
            return Err(E::Coincident);
        }
    }
    if mismatch {
        return Err(E::Opposite);
    }
    Ok(())
}

/// Failures from strict polygon supports and conservative contact checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PanelFault {
    Work,
    Shape(usize),
    Fold,
    Unresolved,
    Crossing,
    Bounds,
    PairBudget,
    Duplicate,
    Pair {
        first: usize,
        second: usize,
        common: usize,
    },
}
/// Check strict convexity in directed order. Unlike a chart domain with
/// quantization slack, a straight corner is not a valid convex support.
fn strict_panel(poly: &[BoundaryPoint], axis: BoundaryPoint) -> bool {
    if poly.len() < 3 || !axis.is_finite() {
        return false;
    }
    let base = poly[0];
    let size = poly.iter().map(|p| (*p - base).len()).fold(0., f64::max);
    if !size.is_finite() || size == 0. {
        return false;
    }
    let side = size * size * 1e-12;
    sides(poly).enumerate().all(|(i, (a, b))| {
        let left = axis.cross(b - a);
        (a - base).dot(axis).abs() <= size * 1e-10
            && poly
                .iter()
                .enumerate()
                .all(|(j, &p)| i == j || j == (i + 1) % poly.len() || (p - a).dot(left) > side)
    })
}
/// Verify on a checked index stream. A positive overlap report from
/// detached components can optionally require an independent witness on
/// the original surface. An inconclusive overlap query always fails.
pub fn strict_supports(
    mesh: &crate::mesh::PolyMesh,
    extra: Option<ContactCheck>,
) -> Result<(), PanelFault> {
    use crate::boolean::{OverlapCheck, SELF_INTERSECTION_BUDGET, check_overlapping_components};
    let mut credit = SELF_INTERSECTION_BUDGET;
    let mut axes = Vec::with_capacity(mesh.faces.len());
    let mut sheets = crate::mesh::PolyMesh::new();
    for (index, f) in mesh.faces.iter().enumerate() {
        let count = f.verts.len() as u64;
        credit = credit
            .checked_sub(count.checked_mul(count).ok_or(PanelFault::Work)?)
            .ok_or(PanelFault::Work)?;
        let row: Vec<_> = f
            .verts
            .iter()
            .map(|&v| mesh.verts.get(v).copied().ok_or(PanelFault::Shape(index)))
            .collect::<Result<_, _>>()?;
        if row.len() < 3 {
            return Err(PanelFault::Shape(index));
        }
        let n = mesh.face_normal(index);
        if !strict_panel(&row, n) {
            return Err(PanelFault::Shape(index));
        }
        axes.push(n);
        let start = sheets.verts.len();
        sheets.verts.extend(row);
        sheets.add_face((start..sheets.verts.len()).collect::<Vec<_>>(), 0, None);
    }
    for owners in mesh.build_adjacency().edge_faces.values() {
        if let &[i, j] = owners.as_slice() {
            if axes[i].dot(axes[j]) <= 1e-10 - 1. {
                return Err(PanelFault::Fold);
            }
        }
    }
    match (check_overlapping_components(&sheets), extra) {
        (OverlapCheck::Clear, _) => Ok(()),
        (OverlapCheck::Overlap, Some(check)) => {
            certify_contacts(mesh, &axes, check.work, check.corner)
        }
        _ => Err(PanelFault::Unresolved),
    }
}

/// Optional stronger certificate for the rays of two polygons incident to
/// one vertex. With no solver, triangular cones use their signed generators.
pub type RayCertificate = fn(&[BoundaryPoint], &[BoundaryPoint], f64) -> Option<BoundaryPoint>;
/// Bound the extra pair work when detached faces report an overlap.
pub struct ContactCheck {
    pub work: u64,
    pub corner: Option<RayCertificate>,
}
struct SupportPair<'a> {
    a: &'a [usize],
    b: &'a [usize],
    vertices: &'a [BoundaryPoint],
    na: BoundaryPoint,
    nb: BoundaryPoint,
    shared: Vec<usize>,
}
impl SupportPair<'_> {
    fn disjoint(&self, certificate: Option<RayCertificate>) -> bool {
        use crate::math::Vec3;
        let pivot = self.vertices[self.shared.first().copied().unwrap_or(self.a[0])];
        let translated = |indices: &[usize]| {
            indices
                .iter()
                .map(|&v| self.vertices[v] - pivot)
                .collect::<Vec<_>>()
        };
        let x = translated(self.a);
        let y = translated(self.b);
        let gap = x.iter().chain(&y).fold(0., |m: f64, v| m.max(v.len())) * 1e-10;
        let strict = |direction: Vec3| {
            if direction.len_sq() < 1e-24 || !direction.is_finite() {
                return false;
            }
            let axis = direction.normalized();
            let dot = |v: &Vec3| v.dot(axis);
            if self.shared.is_empty() {
                let extent = |row: &[Vec3]| {
                    row.iter()
                        .map(dot)
                        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), s| {
                            (lo.min(s), hi.max(s))
                        })
                };
                let (lx, hx) = extent(&x);
                let (ly, hy) = extent(&y);
                return lx > hy + gap || ly > hx + gap;
            }
            if self
                .shared
                .iter()
                .any(|&v| dot(&(self.vertices[v] - pivot)).abs() > gap * 0.01)
            {
                return false;
            }
            let beyond = |row: &[Vec3], labels: &[usize], sign: f64| {
                row.iter()
                    .zip(labels)
                    .all(|(p, id)| self.shared.contains(id) || sign * dot(p) > gap)
            };
            (beyond(&x, self.a, 1.) && beyond(&y, self.b, -1.))
                || (beyond(&x, self.a, -1.) && beyond(&y, self.b, 1.))
        };
        let mean = |row: &[Vec3]| row.iter().fold(Vec3::ZERO, |m, &p| m + p) / row.len() as f64;
        if [
            Vec3::X,
            Vec3::Y,
            Vec3::Z,
            self.na,
            self.nb,
            mean(&x) - mean(&y),
        ]
        .into_iter()
        .any(strict)
        {
            return true;
        }
        for (axis, row) in [(self.na, self.a), (self.nb, self.b)] {
            if sides(row).any(|(a, b)| strict(axis.cross(self.vertices[b] - self.vertices[a]))) {
                return true;
            }
        }
        match self.shared.as_slice() {
            [] if x.len() == 3 && y.len() == 3 => sides(self.a).any(|(a, b)| {
                sides(self.b).any(|(u, v)| {
                    strict(
                        (self.vertices[b] - self.vertices[a])
                            .cross(self.vertices[v] - self.vertices[u]),
                    )
                })
            }),
            &[a, b] => strict((self.na + self.nb).cross(self.vertices[b] - self.vertices[a])),
            &[only] => {
                let inward = |row: &[usize]| {
                    let v = row.iter().position(|&i| i == only).unwrap();
                    let ray = |k: usize| (self.vertices[row[k % row.len()]] - pivot).normalized();
                    ray(v + 1) + ray(v + row.len() - 1)
                };
                if strict(inward(self.a) - inward(self.b)) {
                    return true;
                }
                let rays = |ids: &[usize]| {
                    ids.iter()
                        .copied()
                        .filter(|&v| v != only)
                        .map(|v| self.vertices[v] - pivot)
                        .collect::<Vec<_>>()
                };
                let first = rays(self.a);
                let second = rays(self.b);
                if let Some(prove) = certificate {
                    return prove(&first, &second, gap).is_some_and(|axis| {
                        axis.len_sq() <= 1. + 8. * f64::EPSILON
                            && first.iter().all(|p| p.dot(axis) > gap)
                            && second.iter().all(|p| p.dot(axis) < -gap)
                    });
                }
                if first.len() != 2 || second.len() != 2 {
                    return false;
                }
                let signed = [first[0], first[1], -second[0], -second[1]].map(|v| v.normalized());
                (0..4).any(|i| {
                    let [a, b, c] = [i, i + 1, i + 2].map(|j| signed[j % 4]);
                    (b - a).cross(c - a).len_sq() > 1e-24
                        && strict(crate::spatial::closest_pt_on_tri(Vec3::ZERO, a, b, c))
                })
            }
            _ => false,
        }
    }
}

/// Require a strict supporting plane for every nearby pair of convex
/// polygons except at their actual shared labels. Input is an indexed
/// surface with verified planar faces and their oriented unit normals.
pub fn certify_contacts(
    mesh: &crate::mesh::PolyMesh,
    axes: &[BoundaryPoint],
    mut work: u64,
    corner: Option<RayCertificate>,
) -> Result<(), PanelFault> {
    use crate::boolean::{OverlapCheck, SELF_INTERSECTION_BUDGET, check_self_intersections};
    use crate::bvh4::Bvh4;
    use crate::math::Aabb;
    if axes.len() != mesh.faces.len()
        || mesh.faces.is_empty()
        || axes.iter().any(|a| !a.is_finite())
    {
        return Err(PanelFault::Bounds);
    }
    let mut boxes = Vec::with_capacity(mesh.faces.len());
    for face in &mesh.faces {
        let mut b = Aabb::empty();
        if face.verts.len() < 3 {
            return Err(PanelFault::Bounds);
        }
        for &id in &face.verts {
            b.include(*mesh.verts.get(id).ok_or(PanelFault::Bounds)?)
        }
        if !b.is_valid() {
            return Err(PanelFault::Bounds);
        }
        boxes.push(b)
    }
    if check_self_intersections(mesh, SELF_INTERSECTION_BUDGET) != OverlapCheck::Clear {
        return Err(PanelFault::Crossing);
    }
    let epsilon = mesh.aabb().size().len() * 1e-10;
    if !epsilon.is_finite() {
        return Err(PanelFault::Bounds);
    }
    let index = Bvh4::build(boxes.len(), |id| boxes[id], |id| boxes[id].center());
    let mut neighbors = Vec::new();
    for (i, bounds) in boxes.iter().enumerate() {
        index.query_aabb(bounds, epsilon, &mut neighbors);
        for j in neighbors
            .iter()
            .map(|&id| id as usize)
            .filter(|&j| j < i && bounds.overlaps(&boxes[j], epsilon))
        {
            let a = &mesh.faces[i].verts;
            let b = &mesh.faces[j].verts;
            let total = (a.len() + b.len()) as u64;
            work = work
                .checked_sub(total.checked_mul(total).ok_or(PanelFault::PairBudget)?)
                .ok_or(PanelFault::PairBudget)?;
            let shared: Vec<_> = a.iter().filter(|v| b.contains(v)).copied().collect();
            if shared.len() > 2 {
                return Err(PanelFault::Duplicate);
            }
            let pair = SupportPair {
                a,
                b,
                vertices: &mesh.verts,
                na: axes[i],
                nb: axes[j],
                shared,
            };
            if !pair.disjoint(corner) {
                return Err(PanelFault::Pair {
                    first: i,
                    second: j,
                    common: pair.shared.len(),
                });
            }
        }
    }
    Ok(())
}

/// Compress the vertex labels of selected loops while keeping source
/// vertex order, face order and each directed corner. No welding.
pub struct LocalRings {
    pub vertices: Vec<usize>,
    pub rings: Vec<Vec<usize>>,
}
impl LocalRings {
    pub fn from_selection(vertex_count: usize, rings: &[Vec<usize>]) -> Result<Self, String> {
        Self::with_remap(vertex_count, rings).map(|(local, _)| local)
    }

    fn with_remap(vertex_count: usize, rings: &[Vec<usize>]) -> Result<(Self, ComponentRemap), String> {
        let mut vertices: Vec<_> = rings.iter().flatten().copied().collect();
        vertices.sort_unstable();
        vertices.dedup();
        let pairs = vertices.iter().copied().enumerate().collect::<Vec<_>>();
        let map = ComponentRemap::new(vertex_count, vertices.len(), &pairs)?;
        let rings = rings
            .iter()
            .map(|ring| {
                if ring.len() < 3
                    || ring.iter().collect::<std::collections::HashSet<_>>().len() != ring.len()
                {
                    return Err("invalid selected polygon".into());
                }
                map.picks(ring)
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok((Self { vertices, rings }, map))
    }

    /// Flattened original corner indices in selection order. A selected
    /// face may follow unrelated polygons of a different arity.
    pub fn original_corners(&self, sizes: &[usize], faces: &[usize]) -> Result<Vec<usize>, String> {
        if self.rings.len() != faces.len() {
            return Err("selection size mismatch".into());
        }
        let mut starts = Vec::with_capacity(sizes.len());
        let mut cursor = 0usize;
        for &n in sizes {
            starts.push(cursor);
            cursor = cursor.checked_add(n).ok_or("corner offset overflow")?;
        }
        let mut seen = std::collections::HashSet::new();
        let mut indices = Vec::new();
        for (ring, &id) in self.rings.iter().zip(faces) {
            if sizes.get(id) != Some(&ring.len()) || !seen.insert(id) {
                return Err("invalid selected face or arity".into());
            }
            indices.extend(starts[id]..starts[id] + ring.len());
        }
        Ok(indices)
    }
}

/// First-occurrence representatives of an exact-position weld.
/// Unlike proximity clustering, any missing member invalidates the selection.
/// See Blender Authors, GPL-2.0-or-later, bmo_removedoubles.cc and MOD_weld.cc
/// (fbe6228777e7) for the distinction between selection and distance criteria.
pub struct ExactSeams {
    pub labels: Vec<usize>,
    retained: Vec<usize>,
    pub retired: Vec<[usize; 2]>,
}

impl ExactSeams {
    /// Supply either one unordered selection or explicitly partitioned groups.
    /// Both must cover every non-singleton class exactly once.
    pub fn from_selection(
        points: &[[f64; 3]],
        groups: &[Vec<usize>],
        flat: bool,
        max_abs: f64,
    ) -> Result<Self, String> {
        if !max_abs.is_finite()
            || max_abs <= 0.
            || points.iter().flatten().any(|v| v.abs() > max_abs)
        {
            return Err("Invalid station coordinates".into());
        }
        let labels = crate::spatial::exact_labels(points)?;
        let mut classes: Vec<Vec<usize>> = Vec::new();
        for (i, &label) in labels.iter().enumerate() {
            if label == classes.len() {
                classes.push(Vec::new());
            }
            classes[label].push(i);
        }
        if groups.is_empty() || (flat && groups.len() != 1) {
            return Err("Expected coincident point groups".into());
        }
        let mut claimed = vec![false; points.len()];
        for group in groups {
            if group.len() < 2 {
                return Err("Select complete coincident seams only".into());
            }
            for &i in group {
                let &id = labels.get(i).ok_or("Unknown seam vertex")?;
                if classes[id].len() < 2
                    || std::mem::replace(&mut claimed[i], true)
                    || (!flat && (labels[group[0]] != id || classes[id].len() != group.len()))
                {
                    return Err("Station groups must be disjoint, exact and complete".into());
                }
            }
        }
        let mut retired = Vec::new();
        let mut retained = Vec::with_capacity(classes.len());
        for class in classes {
            if class.len() > 1 && class.iter().any(|&v| !claimed[v]) {
                return Err("Unclaimed coincident profile station".into());
            }
            retained.push(class[0]);
            retired.extend(class[1..].iter().map(|&v| [v, class[0]]));
        }
        Ok(Self {
            labels,
            retained,
            retired,
        })
    }
}
/// Check independent edge components after validating the combined mesh.
/// A point contact between otherwise separate components is ambiguous.
pub fn check_components(
    mesh: &crate::mesh::PolyMesh,
    mut inspect: impl FnMut(&crate::mesh::PolyMesh) -> Result<(), String>,
) -> Result<usize, String> {
    let parts = crate::boolean::connected_face_groups(mesh);
    let count = parts.len();
    if count < 2 {
        return Ok(count);
    }
    let mut occupied = std::collections::HashSet::new();
    for indices in parts {
        let mut piece = crate::mesh::PolyMesh::new();
        let mut map = std::collections::HashMap::new();
        for fi in indices {
            let mut poly = mesh.faces[fi].clone();
            for label in &mut poly.verts {
                let next = piece.verts.len();
                let local = *map.entry(*label).or_insert(next);
                if local == next {
                    let p = *mesh.verts.get(*label).ok_or("Unknown component vertex")?;
                    if !occupied.insert(*label) {
                        return Err("Separate shells cannot share a vertex".into());
                    }
                    piece.verts.push(p);
                }
                *label = local;
            }
            piece.faces.push(poly);
        }
        inspect(&piece)?;
    }
    Ok(count)
}

/// Distance welding with strict corner preservation. The input may contain
/// a boundary, but neither a face collapse nor a displaced corner is valid.
pub fn weld_preserving_corners(
    mesh: &crate::mesh::PolyMesh,
    tolerance: f64,
    limits: SurfaceLimits,
    contact: Option<ContactCheck>,
) -> Result<crate::mesh::PolyMesh, String> {
    if !tolerance.is_finite() || tolerance < 0. {
        return Err("Invalid weld distance".into());
    }
    limits.check(mesh).map_err(|_| "Invalid weld input")?;
    let mut out = mesh.clone();
    out.weld_and_clean(tolerance);
    limits.check(&out).map_err(|_| "Invalid welded surface")?;
    if out.faces.len() != mesh.faces.len() {
        return Err("Weld would remove source polygons".into());
    }
    for (a, b) in mesh.faces.iter().zip(&out.faces) {
        if a.lineage != b.lineage || a.verts.len() != b.verts.len() {
            return Err("Weld would collapse or reorder polygon corners".into());
        }
        if !a
            .verts
            .iter()
            .map(|&v| mesh.verts[v])
            .eq(b.verts.iter().map(|&v| out.verts[v]))
        {
            return Err(
                "Weld would move a corner. Only coincident seam points are supported".into(),
            );
        }
    }
    let valid = |part: &crate::mesh::PolyMesh| -> Result<(), String> {
        manifold_or_open(part).then_some(()).ok_or_else(|| {
            "Weld requires a consistently wound manifold, with or without boundary".into()
        })
    };
    valid(&out)?;
    let single = check_components(&out, valid)? == 1;
    let same = mesh.verts.len() == out.verts.len();
    let closed = single && same && crate::MeshInvariants::compute(&out).is_valid_solid();
    strict_supports(&out, if closed { contact } else { None })
        .map_err(|e| format!("Invalid weld support: {e:?}"))?;
    if same {
        Ok(mesh.clone())
    } else {
        Ok(out)
    }
}
/// Match an independently ordered weld to the original point classes.
/// All positions are compared before any rounding for storage. Return the
/// packed points and directed faces in order of first source vertex.
impl ExactSeams {
    pub fn reconcile(
        &self,
        source: &crate::mesh::PolyMesh,
        output: &crate::mesh::PolyMesh,
        flags: &[Vec<u8>],
        normals: &[[f64; 3]],
        normal_tolerance: f64,
    ) -> Result<crate::mesh::PolyMesh, String> {
        let n = self.retained.len();
        if self.labels.len() != source.verts.len()
            || output.verts.len() != n
            || source.faces.len() != output.faces.len()
            || flags.len() != source.faces.len()
        {
            return Err("Weld changed the requested station map".into());
        }
        let mut positions = Vec::with_capacity(n * 2);
        for &id in &self.retained {
            positions.push(
                source
                    .verts
                    .get(id)
                    .ok_or("Missing seam representative")?
                    .to_array(),
            );
        }
        positions.extend(output.verts.iter().map(|p| p.to_array()));
        let classes = crate::spatial::exact_labels(&positions)?;
        let mut permutation = vec![false; n];
        for &label in &classes[n..] {
            if label >= n || std::mem::replace(&mut permutation[label], true) {
                return Err("Weld moved or collapsed an unselected station".into());
            }
        }
        let mut restored = source.clone();
        restored.verts = self.retained.iter().map(|&v| source.verts[v]).collect();
        let mut corners = 0;
        for (face, after) in restored.faces.iter_mut().zip(&output.faces) {
            if face.verts.len() != after.verts.len() {
                return Err("Lost weld corner".into());
            }
            corners += face.verts.len();
            for (v, &j) in face.verts.iter_mut().zip(&after.verts) {
                *v = *self.labels.get(*v).ok_or("Missing seam vertex")?;
                if j >= n || *v != classes[n + j] {
                    return Err("Weld changed a directed station corner".into());
                }
            }
        }
        if !normals.is_empty()
            && (normals.len() != corners
                || !normal_tolerance.is_finite()
                || normal_tolerance < 0.
                || normals.iter().any(|&v| {
                    let len = crate::math::Vec3::from_array(v).len();
                    !len.is_finite() || (len - 1.).abs() > normal_tolerance
                }))
        {
            return Err("Expected unit corner normals".into());
        }
        let marks: Vec<_> = flags.iter().map(Vec::as_slice).collect();
        check_sheet_positions(&restored, &marks, None, f32::MAX).map_err(|why| match why {
            SurfaceFault::Opposite => "Mismatched seam or sharp flags",
            _ => "Invalid welded positions or marks at stored precision",
        })?;
        for p in &mut restored.verts {
            *p = crate::math::Vec3::from_array(p.to_f32_array().map(f64::from));
        }
        Ok(restored)
    }
}

/// Local indexing for detaching a polygon from one component in a larger mesh.
/// Component points retain increasing parent order. Edges retain direction.
pub struct PerimeterScope {
    pub faces: Vec<usize>,
    pub local: LocalRings,
    pub slot: usize,
    pub border: Vec<[usize; 2]>,
    pub selected: Vec<[usize; 2]>,
    pub corners: Vec<usize>,
    pub copies: Vec<usize>,
    pub origins: Vec<usize>,
    pub seam: Vec<usize>,
}
impl PerimeterScope {
    pub fn collect(
        count: usize,
        rings: &[Vec<usize>],
        face: usize,
        border: &[[usize; 2]],
        selected: &[[usize; 2]],
    ) -> Result<Self, String> {
        let ring = rings.get(face).ok_or("Missing source polygon")?;
        let faces = vertex_face_groups(count, rings.iter().map(Vec::as_slice))?
            .into_iter()
            .find(|f| f.contains(&face))
            .ok_or("No component for polygon")?;
        let slot = faces
            .iter()
            .position(|&i| i == face)
            .ok_or("Missing face slot")?;
        let rows = faces.iter().map(|&i| rings[i].clone()).collect::<Vec<_>>();
        let (local, remap) = LocalRings::with_remap(count, &rows)?;
        let sizes = rings.iter().map(Vec::len).collect::<Vec<_>>();
        let corners = local.original_corners(&sizes, &faces)?;
        let project = |edges: &[[usize; 2]]| -> Result<Vec<[usize; 2]>, String> {
            edges
                .iter()
                .map(|e| {
                    remap
                        .picks(e)?
                        .try_into()
                        .map_err(|_| "Selected edge outside polygon component".into())
                })
                .collect()
        };
        let copies: Vec<_> =
            (count..count.checked_add(ring.len()).ok_or("Label overflow")?).collect();
        let origins = (0..count).chain(ring.iter().copied()).collect();
        let seam = ring.iter().chain(&copies).copied().collect();
        Ok(Self {
            faces,
            local,
            slot,
            border: project(border)?,
            selected: project(selected)?,
            corners,
            copies,
            origins,
            seam,
        })
    }
}

/// One result of a bevel on a fixed polygon operand. Pass selected edges only
/// for single-segment strips. Other modes keep just the original face prefix.
pub struct StripResult<'a> {
    pub points: &'a [[f64; 3]],
    pub faces: &'a [Vec<usize>],
    pub edges: &'a [[usize; 2]],
}
/// Correspondence from the newer result to the earlier one.
pub struct StripOrigins {
    pub points: Vec<[usize; 2]>,
    pub faces: Vec<[usize; 2]>,
}
impl StripOrigins {
    pub fn between(
        base: &[Vec<usize>],
        old: StripResult<'_>,
        new: StripResult<'_>,
    ) -> Result<Self, String> {
        use std::collections::{BTreeMap, HashMap, HashSet};
        let prefix = base.len();
        if prefix == 0
            || [&old, &new].iter().any(|r| {
                r.faces.len() < prefix
                    || r.faces
                        .iter()
                        .any(|f| f.len() < 3 || f.iter().any(|&v| v >= r.points.len()))
            })
        {
            return Err("Invalid result topology".into());
        }
        let coords: Vec<_> = old.points.iter().chain(new.points).copied().collect();
        let labels = crate::spatial::exact_labels(&coords)?;
        let (a, b) = labels.split_at(old.points.len());
        let unique = |ids: &[usize]| ids.iter().collect::<HashSet<_>>().len() == ids.len();
        if !unique(a) || !unique(b) {
            return Err("Ambiguous coincident modifier points".into());
        }
        let points = b
            .iter()
            .enumerate()
            .filter_map(|(i, &j)| (j < a.len()).then_some([i, j]))
            .collect();
        let base_rows = base.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let owners = directed_edges(&base_rows)?
            .0
            .into_iter()
            .map(|edge| (edge.ends, edge.uses))
            .collect::<HashMap<_, _>>();
        let generated =
            |result: &StripResult<'_>| -> Result<BTreeMap<Vec<[usize; 2]>, usize>, String> {
                let mut ids = BTreeMap::new();
                if result.edges.is_empty() {
                    return Ok(ids);
                }
                let mut rails = HashMap::new();
                for &edge in result.edges {
                    let mut key = edge;
                    key.sort_unstable();
                    let Some(&[(l, u), (r, v)]) = owners.get(&key).map(Vec::as_slice) else {
                        return Err("Expected two strip supports".into());
                    };
                    if u == v || l == r || rails.insert(crate::mesh::edge_key(l, r), edge).is_some()
                    {
                        return Err("Ambiguous modifier strip donors".into());
                    }
                }
                let rows = result.faces.iter().map(Vec::as_slice).collect::<Vec<_>>();
                let (edges, indices) = directed_edges(&rows)?;
                let mut corners = indices
                    .into_iter()
                    .skip(rows[..prefix].iter().map(|r| r.len()).sum());
                let mut strips = HashMap::new();
                let mut ends = Vec::new();
                for (i, row) in rows.iter().enumerate().skip(prefix) {
                    let mut around = Vec::with_capacity(row.len());
                    for index in corners.by_ref().take(row.len()) {
                        let [(a, u), (b, v)] = edges[index].uses[..] else {
                            return Err("Incomplete strip adjacency".into());
                        };
                        if u == v || a == b {
                            return Err("Invalid strip winding".into());
                        }
                        around.push(if a == i { b } else { a });
                    }
                    if let [a, b, c, d] = around[..] {
                        let pair = |a, b| rails.get(&crate::mesh::edge_key(a, b)).copied();
                        if let (Some(key), None) | (None, Some(key)) = (pair(a, c), pair(b, d)) {
                            if ids.insert(vec![key], i).is_some() {
                                return Err("Repeated modifier strip".into());
                            }
                            strips.insert(i, key);
                            continue;
                        }
                    }
                    ends.push((i, around));
                }
                if strips.len() != rails.len() {
                    return Err("Cannot prove modifier strip correspondence".into());
                }
                for (i, around) in ends {
                    let mut legs = around
                        .iter()
                        .map(|id| strips.get(id).copied().ok_or("Missing strip at corner"))
                        .collect::<Result<Vec<_>, _>>()?;
                    legs.sort_unstable();
                    if legs.windows(2).any(|p| p[0] == p[1])
                        || legs[0]
                            .iter()
                            .filter(|v| legs.iter().all(|edge| edge.contains(v)))
                            .count()
                            != 1
                    {
                        return Err("Cannot prove modifier corner correspondence".into());
                    }
                    if ids.insert(legs, i).is_some() {
                        return Err("Repeated modifier corner".into());
                    }
                }
                Ok(ids)
            };
        let prior = generated(&old)?;
        let mut faces = (0..prefix).map(|i| [i, i]).collect::<Vec<_>>();
        faces.extend(
            generated(&new)?
                .into_iter()
                .filter_map(|(key, j)| prior.get(&key).map(|&i| [j, i])),
        );
        Ok(Self { points, faces })
    }
}

/// Directed support boundaries for the changed faces of a chamfer.
/// Keys on the new boundary run opposite to the trimmed faces, so a strip
/// can query them in its own winding. The old corner index belongs to the
/// complete source including any faces that were not trimmed.
pub struct TrimmedSides {
    pub ordered: Vec<[usize; 3]>,
    pub rim: std::collections::BTreeMap<(usize, usize), usize>,
    pub shared: std::collections::HashMap<(usize, usize), (usize, usize)>,
    corners: std::collections::HashMap<(usize, usize), usize>,
    source: std::collections::HashMap<(usize, usize), (usize, usize, usize)>,
}
/// Directed corner references for a triangular terminal. Source and
/// destination indices refer to different flattened polygon streams.
pub struct RetainedSource {
    pub incident: [usize; 4],
    pub corners: [usize; 4],
    pub children: [usize; 3],
    pub terminal: RetainedTerminal,
}

impl RetainedSource {
    /// Marked endpoints cannot be copied. A chart discontinuity requires
    /// separate sampling, even at a single representable step.
    pub fn direct(
        &self,
        flags: Option<&[u32]>,
        layers: &[Vec<Vec<f32>>],
    ) -> Result<bool, String> {
        if let Some(mask) = flags {
            if self.corners.iter().any(|&i| mask.get(i) != Some(&0)) {
                return Err("Discontinuous retained bevel endpoint".into());
            }
        }
        Ok(same_corner_values(&self.corners, layers))
    }
}

/// Both boundaries follow the wall winding. The second runs backwards.
pub struct StripRails {
    pub source: [usize; 4],
    pub outer: [usize; 4],
    pub lines: [Vec<usize>; 2],
    pub caps: [Option<usize>; 2],
}

impl StripRails {
    /// Traverse both ends from the first profile sample to the last.
    pub fn forward(&self) -> [Vec<usize>; 2] {
        [self.lines[0].clone(), self.lines[1].iter().rev().copied().collect()]
    }
}

/// Selected edge incidence and ordered source corners of one profile end.
pub struct ProfileEnd {
    pub vertex: usize,
    pub degree: usize,
    pub faces: Vec<usize>,
    pub corners: Vec<usize>,
}

impl ProfileEnd {
    pub fn continuous(&self, layers: &[Vec<Vec<f32>>]) -> bool {
        same_corner_values(&self.corners, layers)
    }

    pub fn marked(&self, flags: &[u32]) -> bool {
        self.corners.iter().any(|&i| flags.get(i) != Some(&0))
    }
}

fn same_corner_values(corners: &[usize], layers: &[Vec<Vec<f32>>]) -> bool {
    let Some(&head) = corners.first() else { return false };
    layers.iter().all(|layer| {
        let Some(first) = layer.get(head) else { return false };
        corners.iter().all(|&i| layer.get(i) == Some(first))
    })
}

/// Map a local retiling proof back to the original, possibly disjoint
/// corner ranges. Mixed face assignments cannot use a single region.
pub fn retiled_donors<const N: usize>(
    source: &[crate::math::Vec3],
    target: &[crate::math::Vec3],
    before: &[&[usize]],
    after: &[&[usize]],
    labels: &[(usize, usize)],
    samples: &[[f32; N]],
    spans: &[[usize; 2]],
    assignments: &[Vec<u32>],
) -> Result<Option<Vec<usize>>, String> {
    if !(2..=64).contains(&before.len()) || !(1..=64).contains(&after.len()) {
        return Ok(None);
    }
    if spans.len() != before.len()
        || assignments.len() > 2
        || assignments.iter().any(|row| row.len() != before.len())
        || spans.windows(2).any(|p| p[0][1] > p[1][0])
        || spans
            .iter()
            .zip(before)
            .any(|(&[a, b], ring)| b.checked_sub(a) != Some(ring.len()))
    {
        return Err("Invalid retiled source ranges".into());
    }
    if assignments
        .iter()
        .any(|row| row.iter().any(|v| *v != row[0]))
    {
        return Ok(None);
    }
    let Some(mut offsets) =
        crate::spatial::retiled_corners(source, target, before, after, labels, samples)?
    else {
        return Ok(None);
    };
    let absolute: Vec<_> = spans.iter().flat_map(|&[a, b]| a..b).collect();
    for index in &mut offsets {
        *index = *absolute.get(*index).ok_or("Unknown retiled donor")?;
    }
    Ok(Some(offsets))
}

/// Verify contiguous patch lineage and return [output face, source face,
/// absolute source corner] in the grid's original traversal order.
pub fn vertex_patch_sources(
    faces: &[&[usize]],
    selected: &[usize],
    patches: &[(usize, usize, Vec<usize>)],
    count: usize,
) -> Result<Vec<[usize; 3]>, String> {
    const INVALID: &str = "Invalid vertex patch ancestry";
    if patches.len() != selected.len() || selected.is_empty() || count < faces.len() {
        return Err(INVALID.into());
    }
    let mut incident = BTreeMap::new();
    for &vertex in selected {
        if incident.insert(vertex, BTreeMap::new()).is_some() {
            return Err(INVALID.into());
        }
    }
    let mut base = 0;
    for (i, face) in faces.iter().enumerate() {
        for (k, vertex) in face.iter().enumerate() {
            if let Some(fan) = incident.get_mut(vertex) {
                if fan.insert(i, base + k).is_some() {
                    return Err(INVALID.into());
                }
            }
        }
        base += face.len();
    }
    let mut sources = Vec::new();
    for ((vertex, first, donors), source) in patches.iter().zip(selected) {
        if vertex != source
            || *first != faces.len() + sources.len()
            || donors.is_empty()
            || *first > count
            || donors.len() > count - *first
        {
            return Err(INVALID.into());
        }
        let fan = &incident[source];
        for (k, &donor) in donors.iter().enumerate() {
            let corner = *fan.get(&donor).ok_or(INVALID)?;
            sources.push([first + k, donor, corner]);
        }
    }
    if faces.len() + sources.len() != count {
        return Err("Incomplete vertex patch coverage".into());
    }
    Ok(sources)
}

/// Validate saved grid positions against the replay's ordered corners.
/// Output-to-parent links describe surviving input vertices only; the
/// replay permutation also includes every newly sampled grid vertex.
pub fn vertex_grid_proof(
    original_count: usize,
    faces: &[&[usize]],
    selected: &[usize],
    parents: &[[usize; 2]],
    flags: Option<&[u32]>,
    replay: &crate::mesh::PolyMesh,
    output: &crate::mesh::PolyMesh,
) -> Result<(), String> {
    use crate::spatial::{ordered_sources, ContactScale, PointAgreement};
    use std::collections::HashSet;
    const ANCESTRY: &str = "Vertex grid lost part or point ancestry";
    let chosen: HashSet<_> = selected.iter().copied().collect();
    if chosen.is_empty()
        || chosen.len() != selected.len()
        || chosen.iter().any(|&v| v >= original_count)
    {
        return Err(ANCESTRY.into());
    }
    let mut covered = chosen.clone();
    let mut linked = HashSet::new();
    for &[j, i] in parents {
        if i >= original_count || j >= output.verts.len() || !linked.insert(j) || !covered.insert(i)
        {
            return Err(ANCESTRY.into());
        }
    }
    if covered.len() != original_count
        || faces
            .iter()
            .any(|f| f.len() < 3 || f.iter().any(|&v| v >= original_count))
    {
        return Err(ANCESTRY.into());
    }
    if let Some(flags) = flags {
        let mut incident = Vec::new();
        let mut starts = vec![0];
        for (row, face) in faces.iter().enumerate() {
            starts.push(starts[row] + face.len());
            for (k, &v) in face.iter().enumerate() {
                if chosen.contains(&v) {
                    incident.push([v, row, k]);
                }
            }
        }
        let rows: Vec<_> = (0..faces.len()).collect();
        vertex_trim_donors(faces, selected, &incident, &rows, &starts, Some(flags), &[])?;
    }
    let order = ordered_sources(replay, output).ok_or("Vertex grid changed ordered topology")?;
    let pairs: Vec<_> = order.into_iter().enumerate().map(|(j, i)| [i, j]).collect();
    if ContactScale::point_agreement(&replay.verts, &output.verts, &pairs, 0.)?
        .iter()
        .any(|v| *v != PointAgreement::Exact)
    {
        return Err("Vertex grid differs from saved authoring geometry".into());
    }
    Ok(())
}

/// Absolute source corners for single-segment vertex trims, in selection order.
/// A discontinuous fan needs a separately projected cap. Marked sides cannot
/// be transferred by that projection, including the side entering the vertex.
pub fn vertex_trim_donors(
    faces: &[&[usize]],
    selected: &[usize],
    incident: &[[usize; 3]],
    rows: &[usize],
    starts: &[usize],
    flags: Option<&[u32]>,
    layers: &[Vec<Vec<f32>>],
) -> Result<Vec<Option<usize>>, String> {
    const INVALID: &str = "Invalid vertex trim channels";
    let count = *starts.last().ok_or(INVALID)?;
    if starts.first() != Some(&0)
        || starts.windows(2).any(|p| p[0] >= p[1])
        || rows.len() != faces.len()
        || flags.is_some_and(|f| f.len() != count)
        || layers.len() > 2
        || layers.iter().any(|layer| {
            let width = layer.first().map_or(0, Vec::len);
            layer.len() != count
                || !matches!(width, 2 | 4)
                || layer
                    .iter()
                    .any(|v| v.len() != width || v.iter().any(|x| !x.is_finite()))
        })
    {
        return Err(INVALID.into());
    }
    let mut fans = BTreeMap::<usize, Vec<usize>>::new();
    for &[vertex, row, k] in incident {
        let face = faces.get(row).ok_or(INVALID)?;
        let index = rows[row];
        if face.get(k) != Some(&vertex)
            || index >= starts.len() - 1
            || starts[index + 1] - starts[index] != face.len()
        {
            return Err(INVALID.into());
        }
        let outgoing = starts[index] + k;
        let incoming = if k == 0 {
            starts[index + 1] - 1
        } else {
            outgoing - 1
        };
        if flags.is_some_and(|f| f[outgoing] != 0 || f[incoming] != 0) {
            return Err("Vertex bevel needs unmarked incident edges".into());
        }
        fans.entry(vertex).or_default().push(outgoing);
    }
    let mut donors = Vec::with_capacity(selected.len());
    for vertex in selected {
        let corners = fans.remove(vertex).ok_or(INVALID)?;
        donors.push(same_corner_values(&corners, layers).then_some(corners[0]));
    }
    if !fans.is_empty() {
        return Err(INVALID.into());
    }
    Ok(donors)
}

/// Resolve a proven trim rim in its original traversal order. Each record is
/// (assignment origin, incident source faces, absolute output corners).
pub fn vertex_trim_links(
    caps: &[Vec<[usize; 3]>],
    donors: &[Option<usize>],
    charts: &[Option<usize>],
    rows: &[usize],
    starts: &[usize],
    after: &[usize],
    offsets: &[usize],
    output: &[&[usize]],
) -> Result<Vec<(usize, Vec<usize>, Vec<usize>)>, String> {
    const INVALID: &str = "Invalid vertex trim corner layout";
    let unique =
        |ids: &[usize]| ids.iter().collect::<std::collections::BTreeSet<_>>().len() == ids.len();
    if donors.len() != caps.len()
        || charts.len() != caps.len()
        || rows.len().checked_add(caps.len()) != Some(after.len())
        || after.len() != output.len()
        || !unique(rows)
        || !unique(after)
        || offsets.first() != Some(&0)
        || offsets.windows(2).any(|p| p[0] >= p[1])
        || after.iter().zip(output).any(|(&id, face)| {
            id >= offsets.len() - 1 || offsets[id + 1] - offsets[id] != face.len()
        })
    {
        return Err(INVALID.into());
    }
    let mut links = Vec::with_capacity(caps.len());
    for (i, rim) in caps.iter().enumerate() {
        let mut faces = Vec::with_capacity(rim.len());
        let mut corners = Vec::with_capacity(rim.len());
        let mut origin = None;
        for &[row, local, slot] in rim {
            let face = *rows.get(row).ok_or(INVALID)?;
            let start = *starts.get(face).ok_or(INVALID)?;
            let end = *starts.get(face + 1).ok_or(INVALID)?;
            if local >= end.checked_sub(start).ok_or(INVALID)? || slot >= output[row].len() {
                return Err(INVALID.into());
            }
            if charts[i] == Some(face) {
                origin = Some(start + local);
            }
            faces.push(face);
            corners.push(offsets[after[row]] + slot);
        }
        if !unique(&faces) || corners.len() != output[rows.len() + i].len() {
            return Err(INVALID.into());
        }
        let source = if charts[i].is_some() {
            origin.ok_or("Cap chart lies outside the inspected fan")?
        } else {
            donors[i].ok_or("Vertex bevel crosses a chart seam")?
        };
        links.push((source, faces, corners));
    }
    Ok(links)
}

impl TrimmedSides {
    pub fn inspect(
        old: &[&[usize]],
        new: &[&[usize]],
        changed: &[(usize, usize)],
    ) -> Result<Self, String> {
        use std::collections::{BTreeMap, HashMap, HashSet};
        let mut source = HashMap::new();
        let mut rim = BTreeMap::new();
        let mut ordered = Vec::new();
        let mut seen = HashSet::new();
        let mut used = HashSet::new();
        let mut cursor = 0usize;
        let mut offsets = Vec::with_capacity(old.len());
        for row in old {
            offsets.push(cursor);
            cursor = cursor
                .checked_add(row.len())
                .ok_or("Corner index overflow")?;
        }
        let mut corners = HashMap::new();
        let mut child_offsets = Vec::with_capacity(new.len());
        let mut total = 0usize;
        for row in new {
            child_offsets.push(total);
            total = total.checked_add(row.len()).ok_or("Corner index overflow")?;
        }
        for &(i, j) in changed {
            let face = old.get(i).ok_or("Missing source support")?;
            let child = new.get(j).ok_or("Missing trimmed support")?;
            if face.len() < 3 || child.len() < 3 || !seen.insert(i) || !used.insert(j) {
                return Err("Invalid trimmed support".into());
            }
            for (k, (a, b)) in sides(face).enumerate() {
                if a == b
                    || source
                        .insert(
                            (a, b),
                            (i, offsets[i] + k, offsets[i] + (k + 1) % face.len()),
                        )
                        .is_some()
                {
                    return Err("Repeated directed source edge".into());
                }
            }
            for (k, &v) in child.iter().enumerate() {
                if corners.insert((i, v), child_offsets[j] + k).is_some() {
                    return Err("Repeated trimmed corner".into());
                }
            }
            for (a, b) in child
                .iter()
                .copied()
                .cycle()
                .skip(child.len() - 1)
                .zip(child.iter().copied())
            {
                ordered.push([b, a, i]);
                if a == b || rim.insert((b, a), i).is_some() {
                    return Err("Repeated directed rim".into());
                }
            }
        }
        let mut shared = HashMap::new();
        for (&(a, b), &(i, _, _)) in &source {
            if let Some(&(j, _, _)) = source.get(&(b, a)) {
                if i == j || shared.insert((i, j), (a, b)).is_some() {
                    return Err("Ambiguous shared bevel sides".into());
                }
            }
        }
        Ok(Self {
            ordered,
            corners,
            rim,
            shared,
            source,
        })
    }
    /// [from, to, face, opposite face, outgoing source corner].
    pub fn selected(
        &self,
        edges: &[[usize; 2]],
        flags: Option<&[u32]>,
    ) -> Result<Vec<[usize; 5]>, String> {
        let mut seen = std::collections::HashSet::new();
        edges
            .iter()
            .map(|&[a, b]| {
                let (&(i, p, _), &(j, q, _)) = self
                    .source
                    .get(&(a, b))
                    .zip(self.source.get(&(b, a)))
                    .ok_or("Bevel requires two directed face donors per edge")?;
                if flags.is_some_and(|mask| mask.get(p) != Some(&0) || mask.get(q) != Some(&0)) {
                    return Err("Marked bevel edges need explicit channel transfer".into());
                }
                if !seen.insert(crate::mesh::edge_key(i, j)) {
                    return Err("Ambiguous shared bevel sides".into());
                }
                Ok([a, b, i, j, p])
            })
            .collect()
    }
    /// Exact continuity of both directed endpoints in the input layers.
    /// This comparison is independent of interpolation tolerances.
    pub fn continuous(
        &self,
        edge: [usize; 2],
        same: impl Fn(usize, usize) -> bool,
    ) -> Option<bool> {
        let [a, b] = edge;
        let &(_, p, t) = self.source.get(&(a, b))?;
        let &(_, q, u) = self.source.get(&(b, a))?;
        Some(same(p, u) && same(q, t))
    }
    /// Describe which runs need sampling, in caller order. A run without
    /// a matching pair may be a rotated wall handled by a separate verifier.
    pub fn chart_routes(
        &self,
        rows: &[&[usize]],
        strips: &[usize],
        segments: usize,
        selected: &[[usize; 5]],
        all: bool,
        slots: &[u32],
        layers: &[Vec<Vec<f32>>],
    ) -> Result<Vec<Option<[usize; 4]>>, String> {
        if segments == 0 || strips.len() % segments != 0 {
            return Err("Invalid bevel strip boundaries".into());
        }
        let continuous = |[a, b, i, j]: [usize; 4]| {
            slots.get(i).is_some_and(|slot| Some(slot) == slots.get(j))
                && self.continuous([a, b], |u, v| {
                    layers
                        .iter()
                        .all(|layer| layer.get(u).is_some_and(|x| Some(x) == layer.get(v)))
                }) == Some(true)
        };
        let active = selected
            .iter()
            .map(|&[a, b, ..]| crate::mesh::edge_key(a, b))
            .collect::<std::collections::HashSet<_>>();
        strips
            .chunks(segments)
            .map(|run| {
                if run
                    .iter()
                    .any(|&i| rows.get(i).map(|row| row.len()) != Some(4))
                {
                    return Err("Invalid bevel strip boundaries".into());
                }
                Ok(self
                    .across(rows[run[0]], rows[run[segments - 1]])
                    .filter(|&route| {
                        active.contains(&crate::mesh::edge_key(route[0], route[1]))
                            && (all || !continuous(route))
                    }))
            })
            .collect()
    }
    /// Match a surviving endpoint to four changed faces in the caller's
    /// part order. Never bind a vertex from another part by position.
    pub fn retained_source(
        &self,
        old: &[&[usize]],
        before: &[usize],
        [center, root]: [usize; 2],
        cap: [usize; 3],
        wall: [usize; 4],
        [a, b, i, j, _]: [usize; 5],
    ) -> Result<RetainedSource, String> {
        if ![a, b].contains(&center) || self.shared.get(&(i, j)) != Some(&(a, b)) {
            return Err("Unbound retained endpoint".into());
        }
        let mut incident = [0; 4];
        let mut corners = [0; 4];
        let mut count = 0;
        for &face in before {
            let row = *old.get(face).ok_or("Missing source face")?;
            let Some(k) = row.iter().position(|&v| v == center) else {
                continue;
            };
            let next = row[(k + 1) % row.len()];
            let &(owner, corner, _) = self.source.get(&(center, next))
                .ok_or("Missing trimmed face at retained endpoint")?;
            if owner != face || count == 4 || row[k + 1..].contains(&center) {
                return Err("Invalid retained fan".into());
            }
            incident[count] = face;
            corners[count] = corner;
            count += 1;
        }
        if count != 4 {
            return Err("Expected four trimmed faces at the retained endpoint".into());
        }
        let terminal = retained_terminal(root, cap, wall, [i, j], incident, |edge| {
            self.rim.get(&edge).copied()
        })?;
        let mut children = [0; 3];
        for (corner, v) in children.iter_mut().zip(cap) {
            *corner = terminal.supports.iter()
                .find_map(|&f| self.corners.get(&(f, v)).copied())
                .ok_or("Missing bevel cap corner")?;
        }
        Ok(RetainedSource { incident, corners, children, terminal })
    }

    /// Preserve first-use selection order and the caller's trimmed-face order.
    /// Full mesh corner offsets come from the inspected source, never the child.
    pub fn profile_endpoints(
        &self,
        old: &[&[usize]],
        changed: &[(usize, usize)],
        selected: &[[usize; 5]],
    ) -> Result<Vec<ProfileEnd>, String> {
        let edges = selected.iter().map(|p| [p[0], p[1]]).collect::<Vec<_>>();
        let degree = crate::spatial::BevelRuns::selected_degrees(&edges)?;
        let mut ends = Vec::with_capacity(degree.len());
        let mut index = std::collections::HashMap::with_capacity(degree.len());
        for v in edges.into_iter().flatten() {
            index.entry(v).or_insert_with(|| {
                ends.push(ProfileEnd {
                    vertex: v, degree: degree[&v], faces: Vec::new(), corners: Vec::new(),
                });
                ends.len() - 1
            });
        }
        let mut seen = std::collections::HashSet::new();
        for &(i, _) in changed {
            if !seen.insert(i) { return Err("Repeated trimmed face".into()); }
            for (v, next) in sides(*old.get(i).ok_or("Missing source support")?) {
                let Some(&slot) = index.get(&v) else { continue };
                let end = &mut ends[slot];
                let &(face, corner, _) = self.source.get(&(v, next)).ok_or("Unknown source corner")?;
                if face != i || end.faces.last() == Some(&i) {
                    return Err("Invalid profile fan".into());
                }
                end.faces.push(i);
                end.corners.push(corner);
            }
        }
        if ends.iter().any(|end| end.faces.len() < 2) {
            return Err("Incomplete profile fan".into());
        }
        Ok(ends)
    }

    /// Find a complete sequence of multi-step strips before any vertex patches.
    pub fn profile_prefix(&self, rows: &[&[usize]], limit: usize) -> Result<(usize, Vec<StripRails>), String> {
        let Some(end) = rows.iter().position(|q| {
            q.len() == 4 && self.rim.contains_key(&(q[1], q[2]))
        }) else { return Ok((0, Vec::new())) };
        let segments = end + 1;
        if !(2..=limit).contains(&segments) {
            return Ok((0, Vec::new()));
        }
        let profiles = rows.chunks_exact(segments)
            .take_while(|run| self.connected_run(run))
            .map(|run| self.connected_profile(run))
            .collect::<Result<Vec<_>, _>>()?;
        Ok((segments, profiles))
    }

    fn connected_run(&self, run: &[&[usize]]) -> bool {
        let (Some(first), Some(last)) = (run.first(), run.last()) else { return false };
        first.len() == 4 && last.len() == 4
            && self.rim.contains_key(&(first[3], first[0]))
            && self.rim.contains_key(&(last[1], last[2]))
            && run.windows(2).all(|p| crate::spatial::follows_strip(p[0], p[1]))
    }

    fn connected_profile(&self, run: &[&[usize]]) -> Result<StripRails, String> {
        let (first, last) = (run[0], run[run.len() - 1]);
        let source = self.across(first, last).ok_or("Unbound bevel profile")?;
        let outer = [first[0], first[3], last[1], last[2]];
        let mut lines = [Vec::with_capacity(run.len()+1), Vec::with_capacity(run.len()+1)];
        lines[0].push(first[0]);
        lines[0].extend(run.iter().map(|q| q[1]));
        lines[1].push(last[2]);
        lines[1].extend(run.iter().rev().map(|q| q[3]));
        let mut caps = [None; 2];
        for (line, cap) in lines.iter().zip(&mut caps) {
            let at = |p: &[usize]| self.rim.get(&(p[0], p[1])).copied();
            *cap = at(line);
            if line.windows(2).any(|p| at(p) != *cap)
                || line.iter().collect::<std::collections::HashSet<_>>().len() != line.len()
            {
                return Err("Ambiguous bevel profile border".into());
            }
        }
        Ok(StripRails { source, outer, lines, caps })
    }

    /// Keep the original selection index even when its endpoints run in reverse.
    pub fn selected_profiles(
        &self,
        faces: &[&[usize]],
        strips: &[usize],
        segments: usize,
        selected: &[[usize; 5]],
    ) -> Result<Vec<(usize, StripRails)>, String> {
        if segments < 2 || segments.checked_mul(selected.len()) != Some(strips.len()) {
            return Err("Missing or incomplete bevel profiles".into());
        }
        let mut pending = self.pending(selected)?;
        strips.chunks_exact(segments).map(|indices| {
            let run = indices.iter()
                .map(|&i| faces.get(i).copied().ok_or("Missing strip face"))
                .collect::<Result<Vec<_>, _>>()?;
            if !self.connected_run(&run) {
                return Err("Discontinuous bevel profile".into());
            }
            let profile = self.connected_profile(&run)?;
            let [_,_,i,j] = profile.source;
            let index = pending.remove(&crate::mesh::edge_key(i,j)).ok_or("Unbound or duplicated bevel profile")?;
            Ok((index,profile))
        }).collect()
    }

    /// Identify a quad's unique pair of opposite support edges. The returned
    /// start indexes the first outgoing edge, even when the quad was rotated.
    /// The filter takes directed parent face indices, not vertex indices.
    pub fn wall_pair(
        &self,
        row: &[usize],
        accept: impl Fn(usize, usize) -> bool,
    ) -> Option<[usize; 5]> {
        let q: &[usize; 4] = row.try_into().ok()?;
        let parent = |k: usize| self.rim.get(&(q[k], q[(k + 1) % 4])).copied();
        let mut pairs = (0..2).filter_map(|start| {
            let (i, j) = (parent(start)?, parent(start + 2)?);
            let &(a, b) = self.shared.get(&(i, j))?;
            accept(i, j).then_some([i, j, a, b, start])
        });
        let pair = pairs.next()?;
        pairs.next().is_none().then_some(pair)
    }

    /// Resolve flattened child corners on the two supporting faces.
    /// A sampled chart can remain valid without a direct corner copy.
    pub fn wall_corners(
        &self,
        row: &[usize],
        [i, j]: [usize; 2],
        sides: [Option<usize>; 4],
    ) -> Option<[usize; 4]> {
        let q: &[usize; 4] = row.try_into().ok()?;
        let mut corners = [0; 4];
        for (k, &v) in q.iter().enumerate() {
            let donor = |f: &usize| *f == i || *f == j;
            let source = match (sides[k].filter(donor), sides[(k + 1) % 4].filter(donor)) {
                (Some(a), Some(b)) if a != b => return None,
                (Some(a), _) | (_, Some(a)) => a,
                _ => return None,
            };
            corners[k] = *self.corners.get(&(source, v))?;
        }
        Some(corners)
    }

    /// Consume each selected support pair once. Report the selection row
    /// and incoming parent at each corner in the wall's original order.
    pub fn selected_walls(
        &self,
        rows: &[&[usize]],
        strips: &[usize],
        selected: &[[usize; 5]],
    ) -> Result<Vec<(usize, [Option<usize>; 4])>, String> {
        self.wall_rows(rows, strips, selected, |_, _, _, _| Ok(()))
    }

    /// Build the directed patch index while assigning support pairs.
    pub fn indexed_walls(
        &self,
        rows: &[&[usize]],
        strips: &[usize],
        selected: &[[usize; 5]],
    ) -> Result<(WallFans, Vec<(usize, [Option<usize>; 4])>), String> {
        let mut fans = WallFans::default();
        let walls = self.wall_rows(rows, strips, selected, |face, q, ends, start| {
            fans.add(face, q, ends, start)
        })?;
        Ok((fans, walls))
    }

    fn pending(&self, selected: &[[usize; 5]]) -> Result<std::collections::HashMap<(usize, usize), usize>, String> {
        use crate::mesh::edge_key;
        let mut remaining = std::collections::HashMap::new();
        for (index, &[a, b, i, j, _]) in selected.iter().enumerate() {
            if self.shared.get(&(i, j)) != Some(&(a, b))
                || remaining.insert(edge_key(i, j), index).is_some()
            {
                return Err("Invalid bevel wall selection".into());
            }
        }
        Ok(remaining)
    }

    fn wall_rows(
        &self,
        rows: &[&[usize]],
        strips: &[usize],
        selected: &[[usize; 5]],
        mut visit: impl FnMut(usize, &[usize], [usize; 2], usize) -> Result<(), String>,
    ) -> Result<Vec<(usize, [Option<usize>; 4])>, String> {
        use crate::mesh::edge_key;
        let mut remaining = self.pending(selected)?;
        let mut result = Vec::with_capacity(strips.len());
        for &face in strips {
            let q = *rows.get(face).ok_or("Missing bevel wall")?;
            let [i, j, a, b, start] = self
                .wall_pair(q, |u, v| remaining.contains_key(&edge_key(u, v)))
                .ok_or("Cannot identify bevel strip parents")?;
            let index = remaining.remove(&edge_key(i, j)).ok_or("Repeated bevel wall")?;
            let sides = std::array::from_fn(|k| self.rim.get(&(q[(k + 3) % 4], q[k])).copied());
            visit(face, q, [a, b], start)?;
            result.push((index, sides));
        }
        if !remaining.is_empty() {
            return Err("Missing selected bevel wall".into());
        }
        Ok(result)
    }

    /// Return the oriented source endpoints followed by the two source faces.
    pub fn across(&self, first: &[usize], last: &[usize]) -> Option<[usize; 4]> {
        let &[p, _, _, q] = first else { return None };
        let &[_, r, s, _] = last else { return None };
        let i = *self.rim.get(&(q, p))?;
        let j = *self.rim.get(&(r, s))?;
        let &(a, b) = self.shared.get(&(i, j))?;
        Some([a, b, i, j])
    }
}

/// Find a single vertex common to all incident rings or edge pairs.
/// Ambiguity is determined by topology, independently of chart values.
pub fn shared_vertex<'a>(mut rings: impl Iterator<Item = &'a [usize]> + Clone) -> Option<usize> {
    let first = rings.next()?;
    let mut candidates = first
        .iter()
        .filter(|v| rings.clone().all(|ring| ring.contains(v)));
    let id = *candidates.next()?;
    candidates.next().is_none().then_some(id)
}

/// Directed ends of one-step bevel walls, indexed in the order a corner
/// polygon must visit them. Source vertex numbers and wall face numbers
/// are distinct namespaces.
#[derive(Default)]
pub struct WallFans {
    ends: std::collections::HashMap<(usize, usize), (usize, [usize; 2])>,
    degrees: std::collections::HashMap<usize, usize>,
    edges: std::collections::HashSet<(usize, usize)>,
    centers: std::collections::HashSet<usize>,
}

pub struct WallJunction {
    pub center: usize,
    /// Wall and opposite source vertex for each outgoing polygon side.
    pub walls: Vec<usize>,
    pub spokes: Vec<usize>,
    ring: Vec<usize>,
}

impl WallJunction {
    /// Resolve corner indices only when both incident walls have the
    /// same directed donor. A split chart needs separate sampling.
    pub fn direct(&self, source: impl Fn(usize, usize) -> Option<usize>) -> Option<Vec<usize>> {
        let n = self.ring.len();
        if self.walls.len() != n {
            return None;
        }
        self.ring
            .iter()
            .enumerate()
            .map(|(k, &v)| {
                let left = source(self.walls[(k + n - 1) % n], v)?;
                let right = source(self.walls[k], v)?;
                (left == right).then_some(left)
            })
            .collect()
    }
}

impl WallFans {
    /// Index the two edges transverse to the supported side at `start`.
    pub fn add(
        &mut self,
        wall: usize,
        row: &[usize],
        [a, b]: [usize; 2],
        start: usize,
    ) -> Result<(), String> {
        let &[p, q, r, s] = row else {
            return Err("Expected a quad strip".into());
        };
        if a == b || start >= 4 || p == r || q == s || sides(row).any(|(x, y)| x == y) {
            return Err("Invalid bevel wall".into());
        }
        let ends = [start + 1, start + 3].map(|k| (row[(k + 1) % 4], row[k % 4]));
        if ends.iter().any(|e| self.ends.contains_key(e))
            || !self.edges.insert(crate::mesh::edge_key(a, b))
        {
            return Err("Repeated bevel strip boundary".into());
        }
        for e in ends {
            self.ends.insert(e, (wall, [a, b]));
        }
        for v in [a, b] {
            *self.degrees.entry(v).or_default() += 1;
        }
        Ok(())
    }

    pub fn at(&self, from: usize, to: usize) -> Option<(usize, [usize; 2])> {
        self.ends.get(&(from, to)).copied()
    }

    /// A valid patch consumes the entire selected fan of one vertex.
    /// A rejected query does not consume any part of that fan.
    pub fn junction(&mut self, row: &[usize]) -> Result<WallJunction, String> {
        if row.len() < 3 {
            return Err("Incomplete bevel corner boundary".into());
        }
        let links = sides(row)
            .map(|(x, y)| self.at(x, y).ok_or("Incomplete bevel corner boundary"))
            .collect::<Result<Vec<_>, _>>()?;
        let center = shared_vertex(links.iter().map(|(_, pair)| pair.as_slice()))
            .ok_or("Ambiguous bevel corner vertex")?;
        if self.degrees.get(&center) != Some(&row.len()) {
            return Err("Corner does not cover the inspected fan".into());
        }
        let mut neighbors = std::collections::HashSet::new();
        let mut walls = Vec::with_capacity(row.len());
        let mut spokes = Vec::with_capacity(row.len());
        for (face, [a, b]) in links {
            let neighbor = if a == center { b } else { a };
            if !neighbors.insert(neighbor) {
                return Err("Repeated bevel corner spoke".into());
            }
            walls.push(face);
            spokes.push(neighbor);
        }
        if !self.centers.insert(center) {
            return Err("Repeated bevel corner vertex".into());
        }
        Ok(WallJunction {
            center,
            walls,
            spokes,
            ring: row.to_vec(),
        })
    }
}
