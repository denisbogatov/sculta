//! Ordered diagonals between existing vertices. The input stays immutable,
//! including when a later segment fails.

use super::Vec3;
use std::collections::HashSet;

/// Polygon replacement and correspondence, suitable for a corner-domain gather.
#[derive(Debug)]
pub struct PolygonCut {
    /// Zero-based path segment indices of new diagonals.
    pub segments: Vec<usize>,
    /// Original donor face of each new diagonal.
    pub donors: Vec<usize>,
    /// Uncut polygons, then two children per diagonal in stroke order.
    /// Indices refer to the output vertices in first-use order.
    pub faces: Vec<Vec<usize>>,
    /// For each output face, its input face.
    pub parents: Vec<usize>,
    /// For each output corner, its flattened input corner.
    pub corners: Vec<usize>,
    /// Output corners starting a new directed edge, without inherited edge flags.
    pub diagonals: Vec<usize>,
    /// Input vertex to output vertex, including vertices outside the cut.
    pub vertices: Vec<usize>,
    /// Output vertices in first-use order.
    pub points: Vec<Vec3>,
    /// Input face to output faces.
    pub outputs: Vec<Vec<usize>>,
    /// New face indices in stroke order.
    pub children: Vec<usize>,
    /// Updated ordered selection.
    pub path: Vec<usize>,
}

/// Split convex planar polygons along a simple vertex path.
/// A straight boundary vertex is allowed at a diagonal endpoint only.
/// Both children must be strictly convex.
/// Each segment must have one unique incident polygon and produce triangles
/// or quads. Each donor must be visited once, with its vertices anchored
/// in neighbouring polygons. Loose vertices are rejected. Lengths are in
/// input units. This local operation does not certify global watertightness.
///
/// ```
/// use sculta_core::{math::Vec3, mesh::cut_polygon_path};
/// let points = (0..8).map(|i| Vec3::new((i&1) as f64, ((i>>1)&1) as f64, (i>>2) as f64)).collect::<Vec<_>>();
/// let faces = vec![vec![0,2,3,1], vec![1,3,7,5], vec![4,5,7,6],
///                  vec![0,4,6,2], vec![0,1,5,4], vec![2,6,7,3]];
/// let cut = cut_polygon_path(&points, &faces, &[0,3,5], 1e-8, 1e-6).unwrap();
/// assert_eq!(cut.parents, [2,3,4,5,0,0,1,1]);
/// assert_eq!(&cut.corners[16..], &[0,1,2,2,3,0,5,6,7,7,4,5]);
/// assert_eq!(cut.path, [4,7,1]);
/// assert!(cut_polygon_path(&points, &faces, &[0,3,7], 1e-8, 1e-6).is_err());
/// // Divide edge 0–2 on both incident faces. Only cutting from the new
/// // vertex removes the straight angle from both children of the first face.
/// let mut split = faces.clone();
/// split[0].insert(1, 8);
/// split[3].push(8);
/// let mut p = points.clone();
/// p.push(Vec3::new(0., 0.5, 0.));
/// let children = cut_polygon_path(&p, &split, &[8, 3], 1e-8, 1e-6).unwrap();
/// assert_eq!(&children.corners[21..], &[1, 2, 3, 3, 4, 0, 1]);
/// assert!(cut_polygon_path(&p, &split, &[0, 3], 1e-8, 1e-6).is_err());
/// assert!(cut_polygon_path(&p, &split, &[0, 2], 1e-8, 1e-6).is_err());
/// let paths = sculta_core::mesh::PolygonPaths::new(points, faces, 1e-8, 1e-6).unwrap();
/// let mixed = paths.cut(&[0,3,7]).unwrap();
/// assert_eq!(mixed.segments, [0]);
/// assert_eq!(mixed.faces.len(), 7);
/// assert!(paths.cut(&[0,3,4]).is_err());
/// ```
pub fn cut_polygon_path(
    points: &[Vec3],
    faces: &[Vec<usize>],
    path: &[usize],
    planarity: f64,
    min_edge: f64,
) -> Result<PolygonCut, String> {
    let index = PolygonPaths::new(points.to_vec(), faces.to_vec(), planarity, min_edge)?;
    let cut = index.cut(path)?;
    if cut.segments.len() != path.len() - 1 {
        return Err("A diagonal must have exactly one shared polygon".into());
    }
    Ok(cut)
}

/// Immutable geometry and incident polygons for repeated path queries.
pub struct PolygonPaths {
    points: Vec<Vec3>,
    faces: Vec<Vec<usize>>,
    incident: Vec<Vec<usize>>,
    offsets: Vec<usize>,
    planarity: f64,
    min_edge: f64,
}

struct Diagonal {
    donor: usize,
    ring: Vec<usize>,
    mid: usize,
    normal: Vec3,
}

impl PolygonPaths {
    /// Index a polygon soup once. Rejects loose vertices, invalid indices
    /// and repeated corners. Both distances are in the input units.
    pub fn new(
        points: Vec<Vec3>,
        faces: Vec<Vec<usize>>,
        planarity: f64,
        min_edge: f64,
    ) -> Result<Self, String> {
        if !planarity.is_finite()
            || planarity < 0.
            || !min_edge.is_finite()
            || min_edge < 0.
            || points.iter().any(|v| !v.is_finite())
        {
            return Err("Invalid coordinates or tolerances".into());
        }
        let mut incident = vec![vec![]; points.len()];
        let mut offsets = Vec::with_capacity(faces.len());
        let mut count = 0;
        for (i, face) in faces.iter().enumerate() {
            offsets.push(count);
            count += face.len();
            if face.len() < 3 {
                return Err("Incomplete polygon".into());
            }
            for &v in face {
                let rows = incident.get_mut(v).ok_or("Invalid polygon index")?;
                if rows.last() == Some(&i) {
                    return Err("Repeated polygon corner".into());
                }
                rows.push(i);
            }
        }
        if incident.iter().any(Vec::is_empty) {
            return Err("Loose vertex in polygon mesh".into());
        }
        Ok(Self {
            points,
            faces,
            incident,
            offsets,
            planarity,
            min_edge,
        })
    }

    fn segment(&self, a: usize, b: usize) -> Result<Option<Diagonal>, String> {
        if a == b || b >= self.points.len() {
            return Err("Invalid segment".into());
        }
        let mut shared = None;
        let mut edge = false;
        for &i in self.incident.get(a).ok_or("Invalid path vertex")? {
            let face = &self.faces[i];
            let Some(end) = face.iter().position(|&id| id == b) else {
                continue;
            };
            let start = face.iter().position(|&v| v == a).unwrap();
            let mid = (end + face.len() - start) % face.len();
            if mid == 1 || mid + 1 == face.len() {
                edge = true;
            } else if shared.replace((i, start, mid)).is_some() {
                return Err("Ambiguous diagonal".into());
            }
        }
        if edge && shared.is_none() {
            return Ok(None);
        }
        let (i, start, mid) = shared
            .filter(|_| !edge)
            .ok_or("Expected one shared polygon")?;
        let face = &self.faces[i];
        let m = face.len();
        let Self {
            points,
            planarity,
            min_edge,
            ..
        } = self;
        let (planarity, min_edge) = (*planarity, *min_edge);
        if !(2..=3).contains(&mid)
            || !(2..=3).contains(&(m - mid))
            || face.iter().any(|&v| self.incident[v].len() < 2)
        {
            return Err("Choose an anchored diagonal producing only triangles and quads".into());
        }
        let ring: Vec<_> = (0..m).map(|j| (start + j) % m).collect();
        let p: Vec<_> = ring.iter().map(|&j| points[face[j]] - points[a]).collect();
        let normal = (0..m).fold(Vec3::ZERO, |a, j| a + p[j].cross(p[(j + 1) % m]));
        let area = normal.len();
        if !area.is_finite()
            || area <= 1e-12
            || p.iter().any(|v| v.dot(normal).abs() > area * planarity)
        {
            return Err("The cap must be planar and nondegenerate".into());
        }
        for j in 0..m {
            let edge = p[(j + 1) % m] - p[j];
            if edge.len() < min_edge || p[mid].len() < min_edge {
                return Err("A cut edge is too short".into());
            }
            // Testing every other corner also rejects self-crossing stars.
            for k in 2..m {
                let side = edge.cross(p[(j + k) % m] - p[j]).dot(normal);
                // A straight run touches two supporting lines. Only accept
                // consecutive triples whose middle vertex is split by this
                // diagonal. A longer run or a collinear child still fails.
                let endpoint = |v| v == 0 || v == mid;
                let split_turn = k == 2 && endpoint((j + 1) % m) || k == m - 1 && endpoint(j);
                if !side.is_finite() || side < 0. || (side == 0. && !split_turn) {
                    return Err("The cut must produce strictly convex children".into());
                }
            }
        }

        Ok(Some(Diagonal {
            donor: i,
            ring,
            mid,
            normal: normal / area,
        }))
    }

    fn trace(&self, path: &[usize]) -> Result<Vec<(usize, Diagonal)>, String> {
        if path.len() < 2
            || path.len() > self.points.len()
            || path.iter().collect::<HashSet<_>>().len() != path.len()
        {
            return Err("Choose distinct path vertices".into());
        }
        let mut used = HashSet::new();
        let mut trace = Vec::new();
        for (k, w) in path.windows(2).enumerate() {
            if let Some(diagonal) = self.segment(w[0], w[1])? {
                if !used.insert(diagonal.donor) {
                    return Err("Cross each panel only once".into());
                }
                trace.push((k, diagonal));
            }
        }
        Ok(trace)
    }

    /// Indices of segments that require a split. An empty result means
    /// every segment already follows a polygon boundary.
    pub fn splits(&self, path: &[usize]) -> Result<Vec<usize>, String> {
        Ok(self.trace(path)?.into_iter().map(|(i, _)| i).collect())
    }

    /// Distance between two indexed positions in the original input units.
    pub fn distance(&self, from: usize, to: usize) -> Option<f64> {
        let distance = (*self.points.get(from)? - *self.points.get(to)?).len();
        distance.is_finite().then_some(distance)
    }

    /// Build a separate closed-ring index on demand from this snapshot.
    pub fn quad_rings(&self) -> Result<crate::quad_ring::QuadRingIndex, String> {
        let mut mesh = super::PolyMesh::new();
        mesh.verts = self.points.clone();
        for row in &self.faces {
            mesh.add_face(row.clone(), 0, None);
        }
        crate::quad_ring::QuadRingIndex::new(mesh)
    }

    /// Smallest angle in radians between a ray and incident edges.
    pub fn nearest_edge(&self, from: usize, to: usize) -> Option<(usize, f64)> {
        let center = *self.points.get(from)?;
        let ray = *self.points.get(to)? - center;
        if ray.len_sq() == 0. {
            return None;
        }
        let mut best: Option<(usize, f64)> = None;
        for &i in &self.incident[from] {
            let f = &self.faces[i];
            let j = f.iter().position(|&v| v == from)?;
            for id in [f[(j + 1) % f.len()], f[(j + f.len() - 1) % f.len()]] {
                let side = self.points[id] - center;
                let angle = ray.cross(side).len().atan2(ray.dot(side));
                if side.len_sq() > 0.
                    && angle.is_finite()
                    && best.is_none_or(|(v, a)| angle < a || (angle == a && id < v))
                {
                    best = Some((id, angle));
                }
            }
        }
        best
    }

    /// Unsigned turn in radians after projecting the incoming segment
    /// into the donor plane of the outgoing diagonal.
    pub fn turn(&self, prev: usize, at: usize, next: usize) -> Option<f64> {
        let n = self.segment(at, next).ok()??.normal;
        let incoming = self.points[at] - *self.points.get(prev)?;
        let out = self.points[next] - self.points[at];
        let forward = incoming - n * incoming.dot(n);
        let angle = forward.cross(out).len().atan2(forward.dot(out));
        (angle.is_finite() && forward.len_sq() > 1e-12 && out.len_sq() > 1e-12).then_some(angle)
    }

    /// Plan the entire stroke atomically. Existing boundary segments
    /// keep their endpoints and do not split a donor. At least one new
    /// diagonal is required.
    pub fn cut(&self, path: &[usize]) -> Result<PolygonCut, String> {
        let Self {
            points,
            faces,
            offsets,
            ..
        } = self;
        let n = points.len();
        let trace = self.trace(path)?;
        if trace.is_empty() {
            return Err("Path follows existing edges".into());
        }
        let mut children = Vec::new();
        let mut donors = Vec::new();
        let mut segments = Vec::new();
        for (
            k,
            Diagonal {
                donor: i,
                ring,
                mid,
                ..
            },
        ) in trace
        {
            donors.push(i);
            segments.push(k);
            let start = ring[0];
            children.push((i, ring[..=mid].to_vec()));
            children.push((i, ring[mid..].iter().copied().chain([start]).collect()));
        }
        let removed: HashSet<_> = donors.iter().copied().collect();
        let mut out = PolygonCut {
            segments,
            donors,
            faces: vec![],
            parents: vec![],
            corners: vec![],
            diagonals: vec![],
            vertices: vec![usize::MAX; n],
            points: Vec::with_capacity(n),
            outputs: vec![Vec::new(); faces.len()],
            children: vec![],
            path: vec![],
        };
        let kept = faces
            .iter()
            .enumerate()
            .filter(|(i, _)| !removed.contains(i))
            .map(|(i, f)| (i, (0..f.len()).collect::<Vec<_>>()));
        for (i, row) in kept.chain(children) {
            out.parents.push(i);
            let mut polygon = Vec::with_capacity(row.len());
            for j in row {
                let v = faces[i][j];
                polygon.push(crate::quad_ring::first_use(
                    v,
                    points,
                    &mut out.vertices,
                    &mut out.points,
                )?);
                out.corners.push(offsets[i] + j);
            }
            if removed.contains(&i) {
                out.children.push(out.faces.len());
                out.diagonals.push(out.corners.len() - 1);
            }
            out.outputs[i].push(out.faces.len());
            out.faces.push(polygon);
        }
        out.path = path.iter().map(|&v| out.vertices[v]).collect();
        Ok(out)
    }
}
