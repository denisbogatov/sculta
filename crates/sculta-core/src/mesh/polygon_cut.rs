//! Ordered diagonals between existing vertices. The input stays immutable,
//! including when a later segment fails.

use super::Vec3;
use std::collections::{HashMap, HashSet};

/// Polygon replacement and correspondence, suitable for a corner-domain gather.
#[derive(Debug)]
pub struct PolygonCut {
    /// Input face indices in stroke order.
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

/// Split strictly convex planar polygons along a simple vertex path.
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
/// ```
pub fn cut_polygon_path(
    points: &[Vec3],
    faces: &[Vec<usize>],
    path: &[usize],
    planarity: f64,
    min_edge: f64,
) -> Result<PolygonCut, String> {
    let n = points.len();
    if path.len() < 2
        || path.len() > n
        || path.iter().any(|&v| v >= n)
        || path.iter().collect::<HashSet<_>>().len() != path.len()
        || !planarity.is_finite()
        || planarity < 0.
        || !min_edge.is_finite()
        || min_edge < 0.
        || points.iter().any(|v| !v.is_finite())
    {
        return Err("Invalid diagonal path, coordinates or tolerances".into());
    }
    let next: HashMap<_, _> = path
        .windows(2)
        .enumerate()
        .map(|(i, w)| (w[0], (w[1], i)))
        .collect();
    let mut donors = vec![usize::MAX; path.len() - 1];
    let mut usage = vec![0usize; n];
    let mut offsets = Vec::with_capacity(faces.len());
    let mut count = 0;
    for (i, face) in faces.iter().enumerate() {
        offsets.push(count);
        count += face.len();
        let unique: HashSet<_> = face.iter().copied().collect();
        if face.len() < 3 || unique.len() != face.len() || face.iter().any(|&v| v >= n) {
            return Err("Invalid polygon indices".into());
        }
        for &v in face {
            usage[v] += 1;
            if let Some(&(b, k)) = next.get(&v) {
                if unique.contains(&b) {
                    if donors[k] != usize::MAX {
                        return Err("A diagonal must have exactly one shared polygon".into());
                    }
                    donors[k] = i;
                }
            }
        }
    }
    let removed: HashSet<_> = donors.iter().copied().collect();
    if removed.contains(&usize::MAX) || removed.len() != donors.len() || usage.contains(&0) {
        return Err(
            "Cross each panel once along a diagonal on a mesh without loose vertices".into(),
        );
    }
    let mut children = Vec::new();
    for (&i, w) in donors.iter().zip(path.windows(2)) {
        let face = &faces[i];
        let m = face.len();
        let start = face.iter().position(|&v| v == w[0]).unwrap();
        let mid = (face.iter().position(|&v| v == w[1]).unwrap() + m - start) % m;
        if !(2..=3).contains(&mid)
            || !(2..=3).contains(&(m - mid))
            || face.iter().any(|&v| usage[v] < 2)
        {
            return Err("Choose an anchored diagonal producing only triangles and quads".into());
        }
        let ring: Vec<_> = (0..m).map(|j| (start + j) % m).collect();
        let p: Vec<_> = ring
            .iter()
            .map(|&j| points[face[j]] - points[w[0]])
            .collect();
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
                if !side.is_finite() || side <= 0. {
                    return Err("The cap must be strictly convex".into());
                }
            }
        }
        children.push((i, ring[..=mid].to_vec()));
        children.push((i, ring[mid..].iter().copied().chain([start]).collect()));
    }
    let mut out = PolygonCut {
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
            if out.vertices[v] == usize::MAX {
                out.vertices[v] = out.points.len();
                out.points.push(points[v]);
            }
            polygon.push(out.vertices[v]);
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
