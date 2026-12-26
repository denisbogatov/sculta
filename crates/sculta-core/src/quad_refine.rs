//! Linear refinement without smoothing. Simple subdivision semantics reference:
//! Blender Authors, node_geo_mesh_subdivide.cc, simple_subdivide_mesh
//! (fbe6228777e7, GPL-2.0-or-later).

use crate::MeshInvariants;
use crate::mesh::PolyMesh;
use crate::quad_ring::interpolate;

/// Four child charts in parent corner order. Interpolate each face separately
/// so a boundary between two UV islands never samples across the seam.
pub fn quad_charts<const N: usize>(values: [[f32; N]; 4]) -> [[[f32; N]; 4]; 4] {
    weighted_charts(values, [0.25; 4])
}

/// Subdivide corner samples using the same boundary centroid as
/// [PolyMesh::subdivide_quad_sheet]. Each edge contributes its midpoint
/// weighted by length. Evaluate each side of a seam independently.
pub fn sheet_charts<const N: usize>(
    points: [crate::math::Vec3; 4],
    values: [[f32; N]; 4],
) -> Result<[[[f32; N]; 4]; 4], String> {
    Ok(weighted_charts(values, perimeter_weights(points)?))
}

fn perimeter_weights(points: [crate::math::Vec3; 4]) -> Result<[f64; 4], String> {
    let lengths: [f64; 4] = std::array::from_fn(|i| (points[(i + 1) % 4] - points[i]).len());
    let total = lengths.iter().sum::<f64>();
    if !total.is_finite() || lengths.contains(&0.) {
        return Err("invalid sheet perimeter".into());
    }
    Ok(std::array::from_fn(|i| {
        (lengths[i] + lengths[(i + 3) % 4]) / (2. * total)
    }))
}

fn center_of(points: [crate::math::Vec3; 4], weights: [f64; 4]) -> crate::math::Vec3 {
    points
        .into_iter()
        .zip(weights)
        .fold(crate::math::Vec3::ZERO, |s, (p, w)| s + p * w)
}

/// Copy a single directed donor exactly or sample an edge or quad split.
/// Repeated labels carry weight. Labels address face corners, not vertices:
/// both sides of a seam may refer to different samples at the same point.
///
/// ```
/// use sculta_core::quad_refine::sample_rows;
/// let chart = [[0.,0.], [1.,0.], [1.,1.], [0.,1.]];
/// let rows = vec![vec![0,1], vec![0,1,2,3], vec![3,2]];
/// assert_eq!(sample_rows(&chart, &rows).unwrap(), [[0.5,0.], [0.5,0.5], [0.5,1.]]);
/// assert_eq!(sample_rows(&chart, &[vec![3]]).unwrap(), [chart[3]]);
/// assert!(sample_rows(&chart, &[vec![0,4]]).is_err());
/// ```
pub fn sample_rows<const N: usize>(
    values: &[[f32; N]],
    rows: &[Vec<usize>],
) -> Result<Vec<[f32; N]>, String> {
    if N == 0 || !values.iter().flatten().all(|v| v.is_finite()) {
        return Err("invalid corner sample".into());
    }
    rows.iter()
        .map(|row| {
            if row.iter().any(|&i| i >= values.len()) {
                return Err("missing corner sample".into());
            }
            match row.as_slice() {
                &[a] => Ok(values[a]),
                &[a, b] => Ok(interpolate(values, a, b, 0.5)),
                &[a, b, c, d] => Ok(chart_center(
                    &[values[a], values[b], values[c], values[d]],
                    [0.25; 4],
                )),
                _ => Err("expected one, two or four corner labels".into()),
            }
        })
        .collect()
}

/// Check that a linear split retained unit normals and the directed donor
/// samples. Do not normalize the result: doing so can hide a changed normal.
///
/// ```
/// use sculta_core::quad_refine::check_split_normals;
/// let n = [0.,1.,0.];
/// let rows = [vec![0,1]];
/// assert!(check_split_normals(&[n,n], &[n], &rows, 1e-6).is_ok());
/// assert!(check_split_normals(&[n,n], &[[1.,0.,0.]], &rows, 1e-6).is_err());
/// ```
pub fn check_split_normals(
    before: &[[f32; 3]],
    after: &[[f32; 3]],
    rows: &[Vec<usize>],
    tolerance: f64,
) -> Result<(), String> {
    if after.len() != rows.len() || !tolerance.is_finite() || !(0.0..1.0).contains(&tolerance) {
        return Err("invalid split normal request".into());
    }
    for n in before.iter().chain(after) {
        let length = crate::math::Vec3::from_array(n.map(f64::from)).len();
        if !length.is_finite() || (length - 1.).abs() > tolerance {
            return Err("expected unit corner normals".into());
        }
    }
    let expected = sample_rows(before, rows)?;
    if after
        .iter()
        .flatten()
        .zip(expected.iter().flatten())
        .any(|(&a, &b)| (f64::from(a) - f64::from(b)).abs() > tolerance)
    {
        return Err("split changed ordered normals".into());
    }
    Ok(())
}

fn chart_center<const N: usize>(values: &[[f32; N]; 4], weights: [f64; 4]) -> [f32; N] {
    std::array::from_fn(|k| {
        values
            .iter()
            .zip(weights)
            .map(|(p, w)| f64::from(p[k]) * w)
            .sum::<f64>() as f32
    })
}

fn weighted_charts<const N: usize>(values: [[f32; N]; 4], weights: [f64; 4]) -> [[[f32; N]; 4]; 4] {
    let center = chart_center(&values, weights);
    let mid: [[f32; N]; 4] = std::array::from_fn(|i| interpolate(&values, i, (i + 1) % 4, 0.5));
    std::array::from_fn(|i| [values[i], mid[i], center, mid[(i + 3) % 4]])
}

/// Outgoing sides of the four children of a linearly refined quad, in
/// [`PolyMesh::subdivide_quads`] order. The caller supplies the value for
/// new interior sides. Opposite faces keep separate boundary samples.
///
/// ```
/// use sculta_core::quad_refine::{quad_sides, recover_quad_sides};
/// let parent = [7, 2, 0, 3];
/// let mut rows = quad_sides(parent, 1);
/// assert_eq!(rows[0], [7, 1, 1, 3]);
/// assert_eq!(rows[1], [2, 1, 1, 7]);
/// assert_eq!(recover_quad_sides(rows, 1), Some(parent));
/// rows[1][3] = 0;
/// assert_eq!(recover_quad_sides(rows, 1), None);
/// ```
pub fn quad_sides<T: Copy>(parent: [T; 4], interior: T) -> [[T; 4]; 4] {
    std::array::from_fn(|i| [parent[i], interior, interior, parent[(i + 3) % 4]])
}

/// Recover a parent only if no half-side or interior value would be lost.
pub fn recover_quad_sides<T: Copy + PartialEq>(
    children: [[T; 4]; 4],
    interior: T,
) -> Option<[T; 4]> {
    let parent = children.map(|row| row[0]);
    (quad_sides(parent, interior) == children).then_some(parent)
}

/// Largest displacement from a parent plane after packing four child quads.
#[derive(Debug, Clone, Copy)]
pub struct QuadPacking {
    pub max_distance: f64,
    pub bound_at_max: f64,
    pub max_normal_delta: f64,
}

/// Check a parent and its four children in face-corner order. Distances
/// use the input length unit. Samples are evaluated at nearest f32 precision.
/// The caller checks that the stored samples correspond to these positions.
/// Only a connected patch may retain donor normals after rounding.
///
/// ```
/// use sculta_core::{math::Vec3, quad_refine::check_quad_packing};
/// let q = [Vec3::ZERO, Vec3::X, Vec3::X + Vec3::Y, Vec3::Y];
/// let points = [Vec3::new(0.5, 0.5, 0.0); 16];
/// let mut generated = [Vec3::Z; 16];
/// let check = |n: &[Vec3; 16]| check_quad_packing(q, &points, n, &[Vec3::Z; 4], false);
/// assert!(check(&generated).unwrap().is_none());
/// generated[3] = Vec3::X;
/// assert!(check(&generated).is_err());
/// ```
pub fn check_quad_packing(
    parent: [crate::math::Vec3; 4],
    exact: &[crate::math::Vec3; 16],
    generated: &[crate::math::Vec3; 16],
    donors: &[crate::math::Vec3; 4],
    independent: bool,
) -> Result<Option<QuadPacking>, String> {
    use crate::bvh4::{f64_to_f32_down, f64_to_f32_up};
    use crate::math::Vec3;
    let [a, b, c, d] = parent;
    let axis = (b - a).cross(c - a) + (c - a).cross(d - a);
    let len = axis.len();
    let unit = axis.normalized();
    if !len.is_finite()
        || len <= 1e-12
        || (0..4).any(|i| {
            let v = parent[i];
            let w = parent[(i + 1) % 4];
            let t = parent[(i + 2) % 4];
            (v - a).dot(unit).abs() > 1e-9 || (w - v).cross(t - w).dot(unit) <= 1e-12
        })
    {
        return Err("expected a nondegenerate planar convex quad".into());
    }
    let mut report = QuadPacking {
        max_distance: 0.,
        bound_at_max: 0.,
        max_normal_delta: 0.,
    };
    let mut excess = false;
    for (i, p) in exact.iter().enumerate() {
        let stored = Vec3::from_array(p.to_f32_array().map(f64::from));
        let normal = donors[i / 4];
        if !normal.is_finite() || normal.dot(unit) <= 0. {
            return Err("donor normal opposes quad winding".into());
        }
        let error = (generated[i] - normal).len();
        if !stored.is_finite()
            || stored.to_array().iter().any(|v| v.abs() >= f32::MAX as f64)
            || !error.is_finite()
            || (stored - *p).len() > 5e-7
        {
            return Err("invalid packed quad sample".into());
        }
        let distance = (stored - a).dot(unit).abs();
        let mut bound = 0.;
        for ((x, y), n) in p
            .to_array()
            .into_iter()
            .zip(stored.to_array())
            .zip(unit.to_array())
        {
            let neighbor = if x < y {
                f64_to_f32_down(x)
            } else {
                // Reach the next f32 even at an exactly represented anchor.
                f64_to_f32_up(if x == y {
                    y + f64::EPSILON * y.abs().max(f32::MIN_POSITIVE as f64)
                } else {
                    x
                })
            };
            bound += 0.5 * (f64::from(neighbor) - y).abs() * n.abs();
        }
        bound = bound.min(5e-9);
        excess |= distance > bound || error > 1e-7;
        if i == 0 || distance > report.max_distance {
            report.max_distance = distance;
            report.bound_at_max = bound;
        }
        report.max_normal_delta = report.max_normal_delta.max(error);
    }
    if report.max_distance <= 1e-9 && report.max_normal_delta == 0. {
        Ok(None)
    } else if independent || excess {
        Err("rounded quad departed from its donor plane or normal".into())
    } else {
        Ok(Some(report))
    }
}

/// Check the sign of each triangle against all three outgoing corner
/// normals. Indices address face corners, not shared position labels.
///
/// ```
/// use sculta_core::quad_refine::check_corner_winding;
/// let p = [[0.,0.,0.], [1.,0.,0.], [0.,1.,0.]];
/// let n = [[0.,0.,1.]; 3];
/// assert!(check_corner_winding(&p, &n, &[[0,2,1]], true).is_ok());
/// assert!(check_corner_winding(&p, &n, &[[0,1,2]], true).is_err());
/// ```
pub fn check_corner_winding(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    triangles: &[[usize; 3]],
    reverse: bool,
) -> Result<(), String> {
    if inspect_triangles(positions, Some(normals), triangles, reverse, 0.)?.1 {
        return Err("corner normal conflicts with triangle winding".into());
    }
    Ok(())
}

/// Measure degeneracy and corner orientation independently, without
/// averaging adjacent normals. The minimum refers to twice the triangle
/// area. Coordinates are promoted before subtraction to retain narrow faces.
///
/// ```
/// use sculta_core::quad_refine::inspect_triangles;
/// let p=[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]];
/// let mut n=[[0.,0.,1.];3];
/// let indices=[[0u32,1,2]];
/// assert_eq!(inspect_triangles(&p,Some(&n),&indices,false,1e-12).unwrap(),(false,false));
/// n[2][2]=-1.;
/// assert_eq!(inspect_triangles(&p,Some(&n),&indices,false,1e-12).unwrap(),(false,true));
/// assert_eq!(inspect_triangles(&p,None,&[[0u32,1,1]],false,1e-12).unwrap(),(true,false));
/// ```
pub fn inspect_triangles<I: Copy + TryInto<usize>>(
    positions: &[[f32; 3]],
    normals: Option<&[[f32; 3]]>,
    triangles: &[[I; 3]],
    reverse: bool,
    minimum: f64,
) -> Result<(bool, bool), String> {
    use crate::math::Vec3;
    if normals.is_some_and(|n| n.len() != positions.len())
        || triangles.is_empty()
        || !minimum.is_finite()
        || minimum < 0.
    {
        return Err("invalid triangle samples".into());
    }
    let mut collapsed = false;
    let mut conflict = false;
    let index = |i: I| i.try_into().map_err(|_| "invalid corner index");
    let read = |i: usize| {
        positions
            .get(i)
            .map(|p| Vec3::from_array(p.map(f64::from)))
            .ok_or("invalid corner index")
    };
    for &[a, b, c] in triangles {
        let (i, j, k) = (index(a)?, index(b)?, index(c)?);
        let origin = read(i)?;
        let area = (read(j)? - origin).cross(read(k)? - origin);
        if !area.is_finite() {
            return Err("nonfinite triangle".into());
        }
        collapsed |= area.len() < minimum;
        if let Some(samples) = normals {
            for id in [i, j, k] {
                let dot = area.dot(Vec3::from_array(samples[id].map(f64::from)));
                conflict |= !dot.is_finite() || dot == 0. || (dot < 0.) != reverse;
            }
        }
    }
    Ok((collapsed, conflict))
}

/// Check actual f32 readback for contiguous sheets. Original coincident
/// points on separate sheets are allowed. A new collision anywhere fails.
///
/// ```
/// use sculta_core::quad_refine::check_packed_positions;
/// let mut p = [[1., 0., 0.]; 2];
/// let stored = [[1., -0., 0.]; 2];
/// assert!(check_packed_positions(&p, &stored, &[1,1]).is_ok());
/// assert!(check_packed_positions(&p, &stored, &[2]).is_err());
/// p[1][0] += 1e-9;
/// assert!(check_packed_positions(&p, &stored, &[1,1]).is_err());
/// ```
pub fn check_packed_positions(
    exact: &[[f64; 3]],
    actual: &[[f32; 3]],
    sizes: &[usize],
) -> Result<(), String> {
    use std::collections::{HashMap, HashSet};
    if exact.is_empty() || exact.len() != actual.len() {
        return Err("missing position readback".into());
    }
    let mut donors = HashMap::new();
    let mut local = HashSet::new();
    let mut start = 0;
    for &count in sizes {
        if count == 0 || count > exact.len() - start {
            return Err("invalid sheet size".into());
        }
        local.clear();
        for i in start..start + count {
            let p = exact[i];
            let q = actual[i];
            if !q.iter().all(|v| v.is_finite()) || p.map(|x| x as f32) != q {
                return Err("packed position differs from readback".into());
            }
            let key = q.map(|v| if v == 0. { 0 } else { v.to_bits() });
            if !local.insert(key) || *donors.entry(key).or_insert(p) != p {
                return Err("positions merged at stored precision".into());
            }
        }
        start += count;
    }
    if start != exact.len() {
        return Err("incomplete position readback".into());
    }
    Ok(())
}

/// Check flat shading on a nonplanar sheet after refinement. Planar
/// parents retain the stricter donor and packing policy. For a warped
/// patch all sixteen child normals must be derived from the packed
/// children, and the source must have had only derived flat normals.
/// The caller separately verifies position readback and triangle winding.
pub fn sheet_corner_normals(
    parent: [crate::math::Vec3; 4],
    exact: &[crate::math::Vec3; 16],
    generated: &[crate::math::Vec3; 16],
    donors: &[crate::math::Vec3; 4],
    independent: bool,
) -> Result<([[f32; 3]; 16], Option<QuadPacking>), String> {
    use crate::math::Vec3;
    let mut face = PolyMesh::new();
    face.verts = parent.to_vec();
    face.add_face([0, 1, 2, 3], 0, None);
    if crate::quad_ring::planar_convex_quad(&face, 0) {
        let report = check_quad_packing(parent, exact, generated, donors, independent)?;
        return Ok((
            std::array::from_fn(|i| donors[i / 4].to_f32_array()),
            report,
        ));
    }
    let n = face.face_normal(0);
    if !projected_turns(&face, 0, n) || donors.iter().any(|d| d.to_f32_array() != n.to_f32_array())
    {
        return Err("expected a convex projection and derived flat normals".into());
    }
    let center = center_of(parent, perimeter_weights(parent)?);
    let mut result = [[0.; 3]; 16];
    for i in 0..4 {
        let a = parent[i];
        let expected = [
            a,
            (a + parent[(i + 1) % 4]) * 0.5,
            center,
            (a + parent[(i + 3) % 4]) * 0.5,
        ];
        for (k, p) in expected.iter().enumerate() {
            let q = exact[4 * i + k];
            let stored = Vec3::from_array(q.to_f32_array().map(f64::from));
            if !q.is_finite()
                || !stored.is_finite()
                || q.to_array() != p.to_array()
                || (stored - q).len() > 5e-7
            {
                return Err("invalid sheet child sample".into());
            }
            face.verts[k] = stored;
        }
        let child = face.face_normal(0);
        if child.dot(n) <= 0. || !projected_turns(&face, 0, n) {
            return Err("folded sheet child".into());
        }
        for k in 4 * i..4 * i + 4 {
            result[k] = child.to_f32_array();
            if generated[k].to_f32_array() != result[k] {
                return Err("unexpected sheet shading".into());
            }
        }
    }
    Ok((result, None))
}

fn projected_turns(mesh: &PolyMesh, id: usize, n: crate::math::Vec3) -> bool {
    let point = |k: usize| mesh.verts[mesh.faces[id].verts[k % 4]];
    (0..4).all(|k| {
        let a = point(k);
        let turn = (point(k + 1) - a).cross(point(k + 2) - a).dot(n);
        turn.is_finite() && turn > 1e-12
    })
}

impl PolyMesh {
    /// Split each convex planar quad into four, including on oriented open sheets.
    /// Input vertices keep their indices. Shared edge midpoints follow first use,
    /// then face centers follow input face order. Child 4*f+i starts at corner i
    /// of face f and retains its lineage, tags, material and surface.
    /// Does not check input self-intersections.
    pub fn subdivide_quads(&self, op_id: u32) -> Result<Self, String> {
        self.refine_quad_faces(op_id, false)
    }

    /// Divide open quad sheets at midpoints and perimeter centroids. Allow
    /// nonplanar corners only for untrimmed polygons whose four turns have
    /// the same orientation in the parent normal projection. A warped
    /// patch conserves projected area, not the sum of child area magnitudes.
    ///
    /// ```
    /// use sculta_core::{PolyMesh, math::Vec3};
    /// let mut m = PolyMesh::new();
    /// m.verts = vec![Vec3::ZERO, Vec3::X, Vec3::new(1.,1.,0.25), Vec3::Y];
    /// m.add_face([0,1,2,3], 0, None);
    /// assert!(m.subdivide_quads(1).is_err());
    /// let out = m.subdivide_quad_sheet(1).unwrap();
    /// assert_eq!(out.faces.len(), 4);
    /// let r = 1.0625_f64.sqrt();
    /// assert!((out.verts[8].z - 0.125*r/(1.+r)).abs() < 1e-14);
    /// let charts = sculta_core::quad_refine::sheet_charts(
    ///     std::array::from_fn(|i| m.verts[i]), [[0.], [0.], [0.25], [0.]]).unwrap();
    /// assert_eq!(charts[0][2][0], out.verts[8].z as f32);
    /// let points = std::array::from_fn(|i| out.verts[out.faces[i/4].verts[i%4]]);
    /// let mut packed = out.clone();
    /// for p in &mut packed.verts {
    ///     *p = Vec3::from_array(p.to_f32_array().map(f64::from));
    /// }
    /// let normals = std::array::from_fn(|i| packed.face_normal(i/4));
    /// let verify = |d| sculta_core::quad_refine::sheet_corner_normals(
    ///     std::array::from_fn(|i| m.verts[i]), &points, &normals, &[d;4], true);
    /// assert!(verify(m.face_normal(0)).is_ok());
    /// assert!(verify(Vec3::Z).is_err());
    /// ```
    pub fn subdivide_quad_sheet(&self, op_id: u32) -> Result<Self, String> {
        let groups = crate::boundary::vertex_face_groups(
            self.verts.len(),
            self.faces.iter().map(|f| f.verts.as_slice()),
        )?;
        if groups.len() != 1 || self.build_adjacency().surface_report()?.boundary_edges == 0 {
            return Err("expected an open sheet".into());
        }
        self.refine_quad_faces(op_id, true)
    }

    fn refine_quad_faces(&self, op_id: u32, sheet: bool) -> Result<Self, String> {
        if self.faces.iter().any(|f| f.verts.len() != 4) {
            return Err("Expected quad faces".into());
        }
        let edges = crate::boundary::ordered_pairs(
            self.faces.iter().map(|f| f.verts.as_slice()),
            |_, _, _| {},
        )?;
        let mut out = self.bisect_edges(&edges)?;
        let rings = std::mem::take(&mut out.faces);
        for (fi, ring) in rings.iter().enumerate() {
            let warped = !crate::quad_ring::planar_convex_quad(self, fi);
            if warped
                && (!sheet
                    || self.faces[fi].surface.is_some()
                    || !projected_turns(self, fi, self.face_normal(fi)))
            {
                return Err("Expected planar convex quads".into());
            }
            let face = &self.faces[fi];
            let corners = std::array::from_fn(|i| self.verts[face.verts[i]]);
            let weights = if sheet {
                perimeter_weights(corners)?
            } else {
                [0.25; 4]
            };
            let pivot = if sheet {
                center_of(corners, weights)
            } else {
                self.face_centroid(fi)
            };
            let area = self.face_area(fi);
            let normal = self.face_normal(fi);
            if !pivot.is_finite() || !area.is_finite() || area <= 0.0 {
                return Err("Invalid face center or area".into());
            }
            if let Some(reference) = face.surface {
                let distance = self.surfaces[reference.id as usize].signed_distance(pivot);
                if !distance.is_finite() || distance.abs() > area.sqrt() * 1e-9 {
                    return Err("Face center off analytic surface".into());
                }
            }
            let center = out.add_vert(pivot);
            let uv = (!face.uvs.is_empty())
                .then(|| weighted_charts(std::array::from_fn(|i| face.uvs[i]), weights));
            let colors = (!face.colors.is_empty())
                .then(|| weighted_charts(std::array::from_fn(|i| face.colors[i]), weights));
            let mut total = 0.0;
            for i in 0..4 {
                let mut child = face.clone();
                let j = 2 * i;
                let v = &ring.verts;
                child
                    .verts
                    .copy_from_slice(&[v[j], v[j + 1], center, v[(j + 7) % 8]]);
                child.op_id = op_id;
                if let Some(layer) = &uv {
                    child.uvs.copy_from_slice(&layer[i]);
                }
                if let Some(layer) = &colors {
                    child.colors.copy_from_slice(&layer[i]);
                }
                let index = out.faces.len();
                out.faces.push(child);
                let alignment = out.face_normal(index).dot(normal);
                if !alignment.is_finite()
                    || (warped && !projected_turns(&out, index, normal))
                    || (if warped {
                        alignment <= 0.
                    } else {
                        alignment < 1.0 - 1e-9
                    })
                {
                    return Err("Child changed orientation".into());
                }
                total += out.face_area(index) * if warped { alignment } else { 1.0 };
            }
            if !total.is_finite() || (area - total).abs() > 1e-9 * area {
                return Err("Inconsistent child areas".into());
            }
        }
        let check = MeshInvariants::compute(&out);
        if !check.consistent_winding
            || check.non_manifold_verts != 0
            || check.non_manifold_edges != 0
            || check.degenerate_faces != 0
        {
            return Err("Invalid refined surface".into());
        }
        Ok(out)
    }
}

/// Express a refined quad in incoming half-edge order. Its parent corner
/// is then second, and the face center is last. Use the same permutation
/// for vertex labels, outgoing edge attributes and all corner samples.
/// Cyclic order matters even on a square when diagonal ties use local indices.
///
/// ```
/// use sculta_core::quad_refine::{incoming_first, anchor_first, quad_sides};
/// use sculta_core::{PolyMesh, math::Vec3};
/// let mut m = PolyMesh::new();
/// m.verts = vec![Vec3::ZERO, Vec3::X, Vec3::X + Vec3::Y, Vec3::Y];
/// m.add_face([0,1,2,3], 0, None);
/// m.faces[0].uvs = vec![[0.,0.],[1.,0.],[1.,1.],[0.,1.]];
/// let result = m.subdivide_sheet_incoming(1).unwrap();
/// assert_eq!(result.faces[0].verts[1], 0);
/// assert_eq!(result.faces[0].uvs, [[0.,0.5],[0.,0.],[0.5,0.],[0.5,0.5]]);
/// let labels = [5, 6, 9, 8];
/// assert_eq!(incoming_first(labels), [8, 5, 6, 9]);
/// assert_eq!(anchor_first(incoming_first(labels)), labels);
/// let sides = quad_sides([7, 2, 0, 3], 1).map(incoming_first);
/// assert_eq!(sides[0], [3, 7, 1, 1]);
/// assert_eq!(sides[1], [7, 2, 1, 1]);
/// ```
pub fn incoming_first<T>([anchor, outgoing, center, incoming]: [T; 4]) -> [T; 4] {
    [incoming, anchor, outgoing, center]
}

/// Restore the child order used by [PolyMesh::subdivide_quad_sheet] and
/// [crate::boundary::ComponentRemap::refined_picks].
pub fn anchor_first<T>([incoming, anchor, outgoing, center]: [T; 4]) -> [T; 4] {
    [anchor, outgoing, center, incoming]
}

impl PolyMesh {
    /// Like [PolyMesh::subdivide_quad_sheet], but with the incoming midpoint
    /// first in each child loop. Does not change point or face numbering.
    pub fn subdivide_sheet_incoming(&self, op_id: u32) -> Result<Self, String> {
        let mut mesh = self.subdivide_quad_sheet(op_id)?;
        mesh.shift_quads(true)?;
        Ok(mesh)
    }

    fn shift_quads(&mut self, incoming: bool) -> Result<(), String> {
        fn shift<T: Copy>(values: &mut [T], incoming: bool) -> Result<(), String> {
            let row: &mut [T; 4] = values
                .try_into()
                .map_err(|_| "invalid child corner count")?;
            *row = if incoming {
                incoming_first(*row)
            } else {
                anchor_first(*row)
            };
            Ok(())
        }
        for face in &mut self.faces {
            shift(&mut face.verts, incoming)?;
            if !face.uvs.is_empty() {
                shift(&mut face.uvs, incoming)?;
            }
            if !face.colors.is_empty() {
                shift(&mut face.colors, incoming)?;
            }
        }
        Ok(())
    }
}

/// Convert the four consecutive child loops of one parent back to
/// anchor-first order for [sheet_corner_normals].
pub fn anchor_samples<T: Copy>(samples: [T; 16]) -> [T; 16] {
    let order = anchor_first([0, 1, 2, 3]);
    std::array::from_fn(|i| samples[i / 4 * 4 + order[i % 4]])
}

/// Positions and corner lineage of a linear quad refinement after a
/// decimal round trip. Indices in `retained` are (placed, source).
pub struct RefinedLayout {
    pub stored: Vec<[f64; 3]>,
    pub retained: Vec<(usize, usize)>,
    pub faces: Vec<[usize; 4]>,
    pub parents: Vec<usize>,
    pub donors: Vec<[usize; 4]>,
}

/// Preserve the original point prefix, then renumber by first corner use.
/// Each donor row has four equally weighted source corners. With oriented
/// donors the first entry also supplies the normal, cycling around the parent.
/// This checks the complete child topology, not the shape of the parent.
///
/// ```
/// use sculta_core::{primitives::make_box, quad_refine::refined_layout};
/// let b = make_box(2., 4., 6., 1);
/// let m = b.subdivide_quads(2).unwrap();
/// let layout = refined_layout(&b, &m, 6, true).unwrap();
/// assert_eq!((layout.faces.len(), layout.retained.len()), (24, 8));
/// assert_eq!(layout.donors[1], [1, 0, 1, 0]);
/// assert_eq!(layout.donors[2], [2, 3, 0, 1]);
/// let mut broken = m.clone();
/// broken.faces[0].verts.rotate_left(1);
/// assert!(refined_layout(&b, &broken, 6, true).is_err());
/// ```
pub fn refined_layout(
    source: &PolyMesh,
    refined: &PolyMesh,
    decimals: usize,
    oriented: bool,
) -> Result<RefinedLayout, String> {
    layout_order(source, refined, decimals, oriented, false)
}

fn layout_order(
    source: &PolyMesh,
    refined: &PolyMesh,
    decimals: usize,
    oriented: bool,
    incoming: bool,
) -> Result<RefinedLayout, String> {
    use crate::{
        boundary::ComponentRemap,
        quad_ring::{first_use, stored_position},
    };
    let quads = |mesh: &PolyMesh| -> Result<Vec<[usize; 4]>, String> {
        mesh.faces
            .iter()
            .map(|f| {
                f.verts
                    .as_slice()
                    .try_into()
                    .map_err(|_| "expected four corners".to_owned())
            })
            .collect()
    };
    let before = quads(source)?;
    let mut faces = quads(refined)?;
    if before.is_empty()
        || before.len().checked_mul(4) != Some(faces.len())
        || source.verts.len() > refined.verts.len()
    {
        return Err("invalid child count".into());
    }
    let stored = refined
        .verts
        .iter()
        .map(|&v| stored_position(v, decimals))
        .collect::<Result<Vec<_>, _>>()?;
    let packed = stored
        .iter()
        .map(|p| p.map(|x| x as f32))
        .collect::<Vec<_>>();
    check_packed_positions(&stored, &packed, &[stored.len()])?;
    if source
        .verts
        .iter()
        .zip(&stored)
        .any(|(a, b)| a.to_array() != *b)
    {
        return Err("source vertices moved at stored precision".into());
    }
    let mut labels = vec![usize::MAX; stored.len()];
    let mut points = Vec::new();
    let mut donors = Vec::with_capacity(faces.len() * 4);
    let mut parents = Vec::with_capacity(faces.len());
    for (i, face) in faces.iter_mut().enumerate() {
        for v in face {
            *v = first_use(*v, &refined.verts, &mut labels, &mut points)?;
        }
        let base = i / 4 * 4;
        let [a, b, c, d] = std::array::from_fn(|j| base + (i + j) % 4);
        parents.push(i / 4);
        let row = if oriented {
            [[a; 4], [b, a, b, a], [c, d, a, b], [d, a, d, a]]
        } else {
            [
                [a; 4],
                [a, b, a, b],
                [base, base + 1, base + 2, base + 3],
                [a, d, a, d],
            ]
        };
        donors.extend(if incoming { incoming_first(row) } else { row });
    }
    let retained = labels
        .iter()
        .take(source.verts.len())
        .enumerate()
        .map(|(i, &j)| (j, i))
        .collect::<Vec<_>>();
    let map = ComponentRemap::new(source.verts.len(), stored.len(), &retained)?;
    if incoming {
        let anchors = faces.iter().copied().map(anchor_first).collect::<Vec<_>>();
        map.refined_picks(&before, &anchors, &[], &[])?;
    } else {
        map.refined_picks(&before, &faces, &[], &[])?;
    }
    let mut placed = vec![[0.; 3]; stored.len()];
    for (id, p) in labels.into_iter().zip(stored) {
        *placed.get_mut(id).ok_or("unreferenced vertex")? = p;
    }
    Ok(RefinedLayout {
        stored: placed,
        retained,
        faces,
        parents,
        donors,
    })
}

impl RefinedLayout {
    /// Verify that the reader preserved every position and directed corner.
    pub fn check_readback(&self, mesh: &PolyMesh) -> Result<(), String> {
        if self.stored.len() != mesh.verts.len()
            || self.faces.len() != mesh.faces.len()
            || self
                .stored
                .iter()
                .zip(&mesh.verts)
                .any(|(p, v)| *p != v.to_array())
            || self
                .faces
                .iter()
                .zip(&mesh.faces)
                .any(|(q, f)| q != f.verts.as_slice())
        {
            return Err("changed refinement positions or ordered corners".into());
        }
        Ok(())
    }
}

/// Verify a creased subdivision through the original anchor-first layout.
/// Unlike incoming loops this order nests each level under the first
/// vertex of its parent. Require exact first-use numbering in the output.
///
/// ```
/// use sculta_core::{primitives::make_box, quad_refine::{check_creased_levels,refined_layout}, math::Vec3};
/// let b = make_box(2.,4.,6.,1);
/// let mut m = b.subdivide_quads(2).unwrap();
/// let layout = refined_layout(&b, &m, 6, false).unwrap();
/// m.verts = layout.stored.into_iter().map(Vec3::from_array).collect();
/// for (face,row) in m.faces.iter_mut().zip(layout.faces) { face.verts.copy_from_slice(&row); }
/// check_creased_levels(&b, &m, 1, 6).unwrap();
/// m.verts[0].x += 0.01;
/// assert!(check_creased_levels(&b, &m, 1, 6).is_err());
/// ```
pub fn check_creased_levels(
    source: &PolyMesh,
    output: &PolyMesh,
    levels: u8,
    decimals: usize,
) -> Result<(), String> {
    if !(1..=2).contains(&levels) {
        return Err("expected one or two refinement levels".into());
    }
    crate::box_grid::box_panels(source)?;
    let mut previous = source.clone();
    for level in 1..=levels {
        let next = previous.subdivide_quads(0)?;
        if level == levels {
            // Derive the first-use ordering without rounding the intermediate level.
            let ids: Vec<_> = (0..next.faces.len()).collect();
            let recovered = crate::quad_ring::group_positions(&next, output, &ids, decimals)?;
            if next.faces.len() != output.faces.len()
                || recovered.len() != output.verts.len()
                || recovered.iter().enumerate().any(|(i, (j, _))| i != *j)
            {
                return Err("unexpected creased vertex or face order".into());
            }
        }
        previous = next;
    }
    Ok(())
}

/// Subdivide with incoming half-edge order and the matching first-use
/// vertex permutation. Face labels stay grouped by parent.
///
/// ```
/// use sculta_core::{primitives::make_box, quad_refine::incoming_layout};
/// let b = make_box(2.,4.,6.,1);
/// let (mesh, plan) = incoming_layout(&b, 6, true).unwrap();
/// assert_eq!(mesh.faces[0].verts[1], b.faces[0].verts[0]);
/// assert_eq!(plan.donors[1], [0;4]);
/// assert_eq!(plan.donors[0], [3,0,3,0]);
/// assert_eq!(mesh.anchor_loops().unwrap().faces[0].verts, b.subdivide_quads(1).unwrap().faces[0].verts);
/// ```
pub fn incoming_layout(
    source: &PolyMesh,
    decimals: usize,
    oriented: bool,
) -> Result<(PolyMesh, RefinedLayout), String> {
    let mut refined = source.subdivide_quads(1)?;
    refined.shift_quads(true)?;
    let layout = layout_order(source, &refined, decimals, oriented, true)?;
    Ok((refined, layout))
}

impl PolyMesh {
    /// Restore the anchor-first order of incoming loops with their corner layers.
    pub fn anchor_loops(&self) -> Result<Self, String> {
        let mut mesh = self.clone();
        mesh.shift_quads(false)?;
        Ok(mesh)
    }
}

/// Recover only complete sibling selections from validated anchor-first loops.
/// Points retain selection order. Edges and faces follow parent traversal.
/// Unpaired half-edges, interior picks and partial quartets fail.
///
/// ```
/// use sculta_core::quad_refine::parent_picks;
/// let before = [[0,1,2,3]];
/// let after = [[0,4,8,7],[1,5,8,4],[2,6,8,5],[3,7,8,6]];
/// let map = [(0,0),(1,1),(2,2),(3,3)];
/// let picks = |e:&[[usize;2]]| parent_picks(&before,&after,9,&map,&[2,0],e,&[3,2,1,0]);
/// assert!(picks(&[[0,4]]).is_err());
/// assert_eq!(picks(&[[0,4],[4,1]]).unwrap(), (vec![2,0],vec![[0,1]],vec![0]));
/// ```
pub fn parent_picks(
    before: &[[usize; 4]],
    after: &[[usize; 4]],
    count: usize,
    retained: &[(usize, usize)],
    points: &[usize],
    edges: &[[usize; 2]],
    faces: &[usize],
) -> Result<(Vec<usize>, Vec<[usize; 2]>, Vec<usize>), String> {
    use crate::boundary::{ComponentRemap, directed_edges};
    use std::collections::{HashMap, HashSet};
    let map = ComponentRemap::new(retained.len(), count, retained)?;
    let (all, _) = directed_edges(&before.iter().map(|q| q.as_slice()).collect::<Vec<_>>())?;
    let ends = all.into_iter().map(|edge| edge.ends).collect::<Vec<_>>();
    let (pairs, _) = map.refined_picks(before, after, &ends, &[])?;
    let sources = retained.iter().copied().collect::<HashMap<_, _>>();
    let points = points
        .iter()
        .map(|k| sources.get(k).copied().ok_or("expected original point"))
        .collect::<Result<Vec<_>, _>>()?;
    let selected = edges
        .iter()
        .map(|&[a, b]| [a.min(b), a.max(b)])
        .collect::<HashSet<_>>();
    let whole = ends
        .into_iter()
        .zip(pairs.chunks_exact(2))
        .filter_map(|(e, p)| p.iter().all(|half| selected.contains(half)).then_some(e))
        .collect::<Vec<_>>();
    let panels = faces.iter().copied().collect::<HashSet<_>>();
    let parents = (0..before.len())
        .filter(|&i| (4 * i..4 * i + 4).all(|k| panels.contains(&k)))
        .collect::<Vec<_>>();
    if points.iter().collect::<HashSet<_>>().len() != points.len()
        || selected.len() != edges.len()
        || whole.len() * 2 != edges.len()
        || panels.len() != faces.len()
        || parents.len() * 4 != faces.len()
    {
        return Err("expected distinct anchors, paired halves and complete sibling groups".into());
    }
    Ok((points, whole, parents))
}
