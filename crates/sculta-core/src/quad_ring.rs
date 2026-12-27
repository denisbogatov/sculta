//! Linear cuts across a closed ring of planar quads.
//!
//! Reference for opposite-edge selection: Blender Authors (GPL-2.0-or-later),
//! editmesh_loopcut.cc, edgering_select and loopcut_exec (fbe6228777e7).
//! The fractions here are linear edge parameters, not a screen-space slide.

use crate::MeshInvariants;
use crate::mesh::{PolyMesh, edge_key};
use crate::{math::Vec3, mesh::EdgeAdjacency};
use std::collections::{HashMap, HashSet};

/// Original vertices keep their indices. Face order follows the input.
pub struct RingCut {
    pub mesh: PolyMesh,
    /// Input face index for each output face, including unchanged faces.
    pub source_faces: Vec<usize>,
    /// Cross edges ordered by input face, then increasing cut fraction.
    pub edges: Vec<[usize; 2]>,
}

pub(crate) fn interpolate<const N: usize>(
    data: &[[f32; N]],
    i: usize,
    j: usize,
    t: f64,
) -> [f32; N] {
    std::array::from_fn(|k| (f64::from(data[i][k]) * (1.0 - t) + f64::from(data[j][k]) * t) as f32)
}

// Sample both sides from this face's own chart, even at a UV seam.
fn strip<const N: usize>(layer: &[[f32; N]], start: usize, lo: f64, hi: f64) -> Vec<[f32; N]> {
    if layer.is_empty() {
        return Vec::new();
    }
    let at = |i: usize, j: usize, t| interpolate(layer, (start + i) % 4, (start + j) % 4, t);
    vec![at(0, 1, lo), at(0, 1, hi), at(3, 2, hi), at(3, 2, lo)]
}

pub(crate) fn planar_convex_quad(input: &PolyMesh, id: usize) -> bool {
    let q = &input.faces[id].verts;
    let normal = input.face_normal(id);
    let point = |k: usize| input.verts[q[k % 4]];
    q.len() == 4
        && (0..4).all(|k| {
            let side = point(k + 1) - point(k);
            let across = point(k + 2) - point(k);
            side.cross(across).dot(normal) > 0.0 && side.dot(normal).abs() <= 1e-10 * side.len()
        })
}

/// Index of directed face corners for closed loops through regular quad fans.
/// Vertex labels need not be dense. Boundaries away from the loop are allowed.
///
/// ```
/// use sculta_core::quad_ring::QuadLoops;
/// let mut rows = vec![];
/// for base in [0,4] {
///     for a in 0..4 {
///         let b = (a+1)%4;
///         rows.push([base+a, base+b, base+b+4, base+a+4]);
///     }
/// }
/// let index = QuadLoops::new(rows.iter().map(|r| r.as_slice())).unwrap();
/// let path = index.trace([4,7],4).unwrap();
/// assert_eq!(path.vertices,[4,7,6,5]);
/// assert_eq!(path.rails, [0,8]);
/// assert_eq!(index.support(&[4,6,7,5]).unwrap().vertices,path.vertices);
/// assert!(index.trace([4,0],4).is_err());
/// assert!(index.trace([4,7],3).is_err());
/// ```
pub struct QuadLoops {
    fans: HashMap<usize, Vec<[usize; 2]>>,
}

/// A directed cycle without the repeated start, and the two neighbors off
/// the loop at the start vertex, sorted by index.
pub struct SupportLoop {
    pub vertices: Vec<usize>,
    pub rails: [usize; 2],
}

impl QuadLoops {
    pub fn new<'a>(faces: impl IntoIterator<Item = &'a [usize]>) -> Result<Self, String> {
        let mut fans = HashMap::<usize, Vec<[usize; 2]>>::new();
        for row in faces {
            let n = row.len();
            let repeated = if n <= 8 {
                row.iter().enumerate().any(|(i, id)| row[..i].contains(id))
            } else {
                row.iter().copied().collect::<HashSet<_>>().len() != n
            };
            if n < 3 || repeated {
                return Err("loop: invalid polygon".into());
            }
            for (i, &v) in row.iter().enumerate() {
                let fan = fans.entry(v).or_default();
                if n != 4 || fan.len() >= 4 {
                    // Mark a pole without retaining an unbounded star.
                    fan.resize(5, [v, v]);
                } else {
                    fan.push([row[(i + 3) % 4], row[(i + 1) % 4]]);
                }
            }
        }
        Ok(Self { fans })
    }

    fn fan(&self, v: usize) -> Result<&[[usize; 2]], String> {
        self.fans
            .get(&v)
            .filter(|r| r.len() == 4)
            .map(Vec::as_slice)
            .ok_or_else(|| "loop: expected four incident quads".into())
    }

    fn around(&self, v: usize, prev: usize) -> Result<[usize; 4], String> {
        let fan = self.fan(v)?;
        let mut ring = [prev; 4];
        for i in 0..4 {
            let next = fan
                .iter()
                .find(|p| p[0] == ring[i])
                .ok_or("loop: open or inconsistent fan")?[1];
            if i == 3 {
                if next != prev {
                    return Err("loop: fan does not close".into());
                }
            } else {
                if ring[..=i].contains(&next) {
                    return Err("loop: ambiguous fan".into());
                }
                ring[i + 1] = next;
            }
        }
        Ok(ring)
    }

    /// Follow the opposite edge at each vertex and verify the closing turn.
    pub fn trace(&self, seed: [usize; 2], limit: usize) -> Result<SupportLoop, String> {
        let [start, second] = seed;
        let mut vertices = vec![start];
        let mut seen = HashSet::from([start]);
        let (mut prev, mut at) = (start, second);
        while at != start {
            if vertices.len() >= limit || !seen.insert(at) {
                return Err("loop: repeated vertex or selection limit".into());
            }
            vertices.push(at);
            (prev, at) = (at, self.around(at, prev)?[2]);
        }
        let [_, left, next, right] = self.around(start, prev)?;
        if vertices.len() < 3 || next != second {
            return Err("loop: inconsistent closure".into());
        }
        let mut rails = [left, right];
        rails.sort_unstable();
        Ok(SupportLoop { vertices, rails })
    }

    /// Recover a single unbranched support from a possibly unordered mask.
    /// The first vertex stays first. The first adjacent pick sets direction.
    pub fn support(&self, ids: &[usize]) -> Result<SupportLoop, String> {
        let &start = ids.first().ok_or("loop: empty selection")?;
        let fan = self.fan(start)?;
        let &second = ids
            .iter()
            .find(|&&id| fan.iter().any(|e| e[0] == id))
            .ok_or("loop: missing neighbor")?;
        let path = self.trace([start, second], ids.len())?;
        let mask: HashSet<_> = ids.iter().copied().collect();
        if path.vertices.len() != ids.len()
            || mask.len() != ids.len()
            || path.vertices.iter().any(|v| {
                !mask.contains(v)
                    || self.fans[v].iter().filter(|e| mask.contains(&e[0])).count() != 2
            })
        {
            return Err("loop: expected exactly one support without branches".into());
        }
        Ok(path)
    }
}

/// Immutable adjacency for local previews on a closed polygon mesh.
/// A guide checks the same ring as the final cut. Analytic surface and
/// generated mesh checks still run at commit.
///
/// ```
/// use sculta_core::{primitives::make_box, quad_ring::{QuadRingIndex, cut_quad_ring, ring_fractions}};
/// let mesh = make_box(2.,2.,2.,1);
/// let index = QuadRingIndex::new(mesh.clone()).unwrap();
/// let guide = index.guide([0,1], 32).unwrap();
/// let fractions = ring_fractions(2, 0.).unwrap();
/// let samples = sculta_core::quad_ring::ring_samples(&guide,2,0.).unwrap();
/// let cut = cut_quad_ring(&mesh,[0,1],&fractions,2).unwrap();
/// for (i,pair) in guide.iter().enumerate() {
///     for (j,&t) in fractions.iter().enumerate() {
///         assert_eq!(samples[j][i], cut.mesh.verts[8+2*i+j]);
///         assert_eq!(pair[0].lerp(pair[1],t), cut.mesh.verts[8+2*i+j]);
///     }
/// }
/// assert_eq!(sculta_core::quad_ring::ring_cycles(&cut.edges, 2).unwrap().len(),2);
/// let mut children = vec![vec![]; mesh.faces.len()];
/// for (i,&parent) in cut.source_faces.iter().enumerate(){children[parent].push(i);}
/// let selected = children.iter().filter(|r| r.len()>1).flatten().copied().collect::<Vec<_>>();
/// let layout = sculta_core::quad_ring::band_layout(&mesh,&cut.mesh,&children,&selected,&cut.edges,Some(2)).unwrap();
/// assert_eq!(layout.cycles.len(),2);
/// assert!(index.guide([0,1],3).is_err());
/// ```
pub struct QuadRingIndex {
    mesh: PolyMesh,
    adjacency: EdgeAdjacency,
}

impl QuadRingIndex {
    /// Validate the complete source once, before any cursor queries.
    pub fn new(mesh: PolyMesh) -> Result<Self, String> {
        validate_ring_input(&mesh)?;
        let adjacency = mesh.build_adjacency();
        Ok(Self { mesh, adjacency })
    }

    /// Unoriented sides of a closed ring in deterministic strip order. Start
    /// at the supplied edge and cross its higher-numbered face first. The
    /// endpoints of each side are sorted by vertex index. When a selection
    /// is supplied it must cover the entire ring exactly once, in any order.
    /// Position-addressed strips require unique coordinates.
    ///
    /// ```
    /// use sculta_core::{primitives::make_box,quad_ring::QuadRingIndex};
    /// let index = QuadRingIndex::new(make_box(2.,4.,6.,1)).unwrap();
    /// let edges = [[4,5],[6,7],[0,1],[2,3]];
    /// let rows = index.strip([5,4], 4, Some(&edges)).unwrap();
    /// assert_eq!(rows, [[4,5],[0,1],[2,3],[6,7]]);
    /// assert!(index.strip([4,5], 4, Some(&edges[..3])).is_err());
    /// ```
    pub fn strip(
        &self,
        seed: [usize; 2],
        limit: usize,
        selected: Option<&[[usize; 2]]>,
    ) -> Result<Vec<[usize; 2]>, String> {
        let [a, b] = seed;
        let owners = self
            .adjacency
            .edge_faces
            .get(&edge_key(a, b))
            .ok_or("missing ring seed")?;
        let &[i, j] = owners.as_slice() else {
            return Err("expected two faces at ring seed".into());
        };
        let q = &self.mesh.faces[i.max(j)].verts;
        let first = if q
            .iter()
            .zip(q.iter().cycle().skip(1))
            .any(|(&u, &v)| [u, v] == seed)
        {
            seed
        } else {
            [b, a]
        };
        let mut lanes = trace_ring(&self.mesh, &self.adjacency, first, limit)?.lanes;
        for lane in &mut lanes {
            lane.sort_unstable();
        }
        if let Some(edges) = selected {
            let set: HashSet<_> = edges.iter().map(|&[u, v]| edge_key(u, v)).collect();
            if edges.len() != lanes.len()
                || set.len() != edges.len()
                || lanes.iter().any(|&[u, v]| !set.contains(&(u, v)))
            {
                return Err("select exactly one complete ring".into());
            }
        }
        let mut distinct = HashSet::new();
        if self
            .mesh
            .verts
            .iter()
            .any(|p| !distinct.insert(p.to_array().map(|x| (x + 0.).to_bits())))
        {
            return Err("ring strip requires unique positions".into());
        }
        Ok(lanes)
    }

    /// Ordered directed sides, with the seed first. Stop at the sample budget.
    pub fn guide(&self, seed: [usize; 2], limit: usize) -> Result<Vec<[Vec3; 2]>, String> {
        let trace = trace_ring(&self.mesh, &self.adjacency, seed, limit)?;
        Ok(trace
            .lanes
            .into_iter()
            .map(|edge| edge.map(|i| self.mesh.verts[i]))
            .collect())
    }
}

/// Continuous displacement from the normalized location of the middle of
/// a band. At 0.5 the cuts divide the sides into equal intervals.
pub fn ring_slide(center: f64) -> Result<f64, String> {
    if !center.is_finite() || !(0. < center && center < 1.) {
        return Err("Expected an interior band center".into());
    }
    Ok(2. * center - 1.)
}

/// Quantize a point projected onto the first rail. Explicit increments
/// that would land outside the allowed interval are rejected.
pub fn ring_station(
    pair: [Vec3; 2],
    point: Vec3,
    intervals: u32,
    range: std::ops::RangeInclusive<u32>,
    step: Option<u32>,
) -> Option<u32> {
    if range.is_empty() || *range.end() >= intervals || *range.start() == 0 || step == Some(0) {
        return None;
    }
    let scaled = edge_parameter(pair, point)? * f64::from(intervals);
    if let Some(step) = step {
        let at = (scaled / f64::from(step)).round() * f64::from(step);
        if at < f64::from(*range.start()) || at > f64::from(*range.end()) {
            return None;
        }
        Some(at as u32)
    } else {
        Some((scaled.round() as u32).clamp(*range.start(), *range.end()))
    }
}

/// Positions in increasing fraction order, then directed rail order.
pub fn ring_samples(
    band: &[[Vec3; 2]],
    count: usize,
    slide: f64,
) -> Result<Vec<Vec<Vec3>>, String> {
    if band.len() < 3
        || band.len().saturating_mul(count) > 1_000_000
        || band.iter().flatten().any(|p| !p.is_finite())
    {
        return Err("Invalid ring or sample budget".into());
    }
    Ok(ring_fractions(count, slide)?
        .into_iter()
        .map(|t| band.iter().map(|&[a, b]| a.lerp(b, t)).collect())
        .collect())
}

/// Resolve interleaved directed cross edges after vertex renumbering.
/// The first edge encountered in each cycle determines its start.
pub fn ring_cycles(edges: &[[usize; 2]], count: usize) -> Result<Vec<Vec<usize>>, String> {
    if count == 0 || edges.len() % count != 0 || edges.len() / count < 3 {
        return Err("Expected equally sized closed rings".into());
    }
    let mut next: HashMap<_, _> = edges.iter().map(|&[a, b]| (a, b)).collect();
    if next.len() != edges.len() {
        return Err("Branch in ring edges".into());
    }
    let mut rings = Vec::new();
    for &[start, _] in edges {
        if !next.contains_key(&start) {
            continue;
        }
        let mut v = start;
        let mut row = Vec::new();
        for _ in 0..edges.len() / count {
            row.push(v);
            v = next.remove(&v).ok_or("Incomplete ring")?;
        }
        if v != start {
            return Err("Unexpected ring length".into());
        }
        rings.push(row);
    }
    Ok(rings)
}

pub(crate) fn first_use(
    v: usize,
    source: &[Vec3],
    index: &mut [usize],
    points: &mut Vec<Vec3>,
) -> Result<usize, String> {
    let target = index.get_mut(v).ok_or("Unknown vertex in polygon")?;
    if *target == usize::MAX {
        *target = points.len();
        points.push(*source.get(v).ok_or("Missing source position")?);
    }
    Ok(*target)
}

/// Round a point as single precision text with a fixed number of decimal
/// places, read back into a single precision buffer.
pub fn stored_position(point: Vec3, decimals: usize) -> Result<[f64; 3], String> {
    decimal_position(
        Vec3::from_array(point.to_f32_array().map(f64::from)),
        decimals,
    )
}

fn fixed_coordinates(point: Vec3, decimals: usize) -> [f64; 3] {
    point.to_array().map(|x| {
        format!("{x:.decimals$}")
            .parse::<f64>()
            .expect("fixed f64 output is valid f64 input")
    })
}

/// Read back the fixed six-place position emitted by the OBJ writer.
/// Retain double precision until the consumer selects its storage type.
///
/// ```
/// use sculta_core::{math::Vec3, quad_ring::obj_position};
/// let p = obj_position(Vec3::new(-0.0, 0.1234567, 1.0));
/// assert_eq!(p[0].to_bits(), (-0.0f64).to_bits());
/// assert_eq!(p[1], 0.123457);
/// ```
pub fn obj_position(point: Vec3) -> [f64; 3] {
    fixed_coordinates(point, 6)
}

/// Round a double-precision position to fixed decimal places before the
/// first conversion to a single-precision buffer.
pub fn decimal_position(point: Vec3, decimals: usize) -> Result<[f64; 3], String> {
    if decimals > 16 {
        return Err("unsupported decimal precision".into());
    }
    let row = fixed_coordinates(point, decimals).map(|v| f64::from(v as f32));
    if row.iter().any(|x| !x.is_finite()) {
        return Err("nonfinite stored position".into());
    }
    Ok(row)
}

/// Recover pre-rounding positions for a polygon subset after storage with
/// fixed decimal precision. Each reference coordinate is first cast to f32,
/// then rounded to `decimals` fractional digits and stored as f32. Vertices
/// can be renumbered, but the complete ordered corner relation must survive.
/// Returns (placed vertex, original f32 position) pairs for the group only.
///
/// ```
/// use sculta_core::{primitives::make_box,quad_ring::group_positions};
/// let a=make_box(2.,2.,2.,1);
/// let mut b=a.clone();
/// let ids=(0..a.faces.len()).collect::<Vec<_>>();
/// assert_eq!(group_positions(&a,&b,&ids,6).unwrap().len(),a.verts.len());
/// b.faces[0].verts.reverse();
/// assert!(group_positions(&a,&b,&ids,6).is_err());
/// ```
pub fn group_positions(
    original: &PolyMesh,
    placed: &PolyMesh,
    group: &[usize],
    decimals: usize,
) -> Result<Vec<(usize, Vec3)>, String> {
    if decimals > 16 || group.is_empty() || group.len() != original.faces.len() {
        return Err("invalid group size or precision".into());
    }
    let mut ids = HashSet::new();
    let mut vertices = Vec::new();
    let mut points = Vec::new();
    let mut source = vec![usize::MAX; original.verts.len()];
    let mut target = vec![usize::MAX; placed.verts.len()];
    for (face, &id) in original.faces.iter().zip(group) {
        let Some(row) = placed.faces.get(id) else {
            return Err("missing target polygon".into());
        };
        if !ids.insert(id) || face.verts.len() < 3 || face.verts.len() != row.verts.len() {
            return Err("invalid polygon correspondence".into());
        }
        for (&v, &w) in face.verts.iter().zip(&row.verts) {
            let j = first_use(v, &original.verts, &mut source, &mut points)?;
            let index = target.get_mut(w).ok_or("missing target vertex")?;
            if *index == usize::MAX {
                *index = vertices.len();
                vertices.push(w);
            }
            if *index != j {
                return Err("changed corner correspondence".into());
            }
        }
    }
    if vertices.len() != points.len() {
        return Err("incomplete vertex correspondence".into());
    }
    let mut recovered = Vec::with_capacity(vertices.len());
    for (id, pos) in vertices.into_iter().zip(points) {
        let values = pos.to_array().map(|x| x as f32);
        if stored_position(pos, decimals)? != placed.verts[id].to_array() {
            return Err("group position differs from rounded source".into());
        }
        recovered.push((id, Vec3::from_array(values.map(f64::from))));
    }
    Ok(recovered)
}

fn valid_cut_row(len: usize, count: usize) -> bool {
    len == 1 || count.checked_add(1) == Some(len)
}

/// Gather the corners of a cut strip embedded in a larger mesh.
/// Each pair is (output face, source face). Retained faces are one-to-one,
/// children replace an input face as a consecutive run. Offsets include the
/// terminal corner count (up to 2^24 corners). Refuse missing, duplicated or unrelated donors.
///
/// ```
/// use sculta_core::quad_ring::cut_corner_indices;
/// let get=|rows:&[(usize,usize)]| cut_corner_indices(&[4,5], &[1,2,3], &[(0,3),(3,5)], rows, &[0,3,7,11,15], 1);
/// assert_eq!(get(&[(1,4),(2,4)]).unwrap(), (3..15).collect::<Vec<_>>());
/// assert!(get(&[(1,4),(2,5)]).is_err());
/// ```
pub fn cut_corner_indices(
    before: &[usize],
    after: &[usize],
    retained: &[(usize, usize)],
    children: &[(usize, usize)],
    offsets: &[usize],
    cuts: usize,
) -> Result<Vec<usize>, String> {
    if cuts == 0
        || cuts >= after.len()
        || before.is_empty()
        || after.len() <= before.len()
        || offsets.last().is_some_and(|&n| n > 16_777_216)
        || offsets.first() != Some(&0)
        || offsets
            .windows(2)
            .any(|s| !matches!(s[1].checked_sub(s[0]), Some(3..)))
        || retained.len().checked_add(children.len()) != Some(offsets.len() - 1)
    {
        return Err("invalid cut dimensions".into());
    }
    let mut rows = vec![None; offsets.len() - 1];
    let mut intact = HashSet::new();
    for (&(j, i), fixed) in retained
        .iter()
        .map(|e| (e, true))
        .chain(children.iter().map(|e| (e, false)))
    {
        if rows
            .get_mut(j)
            .ok_or("missing output polygon")?
            .replace(i)
            .is_some()
            || (fixed && !intact.insert(i))
        {
            return Err("duplicate polygon assignment".into());
        }
    }
    let mut seen = HashSet::new();
    let mut used = HashSet::new();
    let mut corners = Vec::new();
    let mut index = 0;
    for &i in before {
        if !seen.insert(i) {
            return Err("duplicate source polygon".into());
        }
        let start = index;
        while let Some(&j) = after.get(index) {
            if rows.get(j) != Some(&Some(i)) {
                break;
            }
            if !used.insert(j) {
                return Err("duplicate output polygon".into());
            }
            corners.extend(offsets[j]..offsets[j + 1]);
            index += 1;
        }
        let len = index - start;
        if !valid_cut_row(len, cuts) || (len == 1) != intact.contains(&i) {
            return Err("cut children do not match source order".into());
        }
    }
    if index != after.len()
        || children
            .iter()
            .any(|(j, i)| !used.contains(j) || intact.contains(i))
    {
        return Err("unexpected cut children".into());
    }
    Ok(corners)
}

/// First-use polygon buffers for a cut or a strip joining two rims.
/// The geometry remains in the coordinate system of the original mesh.
pub struct BandLayout {
    pub points: Vec<Vec3>,
    pub faces: Vec<Vec<usize>>,
    pub edges: Vec<[usize; 2]>,
    /// Ordered point cycles for cuts. A bridge has no such selection.
    pub cycles: Vec<Vec<usize>>,
}

/// Validate and gather a band in first-corner order. A positive number of
/// cuts selects a subdivided ring. None selects an equal-count bridge.
/// The input vertex buffer must remain an unchanged prefix before packing.
pub fn band_layout(
    input: &PolyMesh,
    output: &PolyMesh,
    children: &[Vec<usize>],
    selected: &[usize],
    edges: &[[usize; 2]],
    cuts: Option<usize>,
) -> Result<BandLayout, String> {
    Ok(indexed_layout(input, output, children, selected, edges, cuts)?.0)
}

fn indexed_layout(
    input: &PolyMesh,
    output: &PolyMesh,
    children: &[Vec<usize>],
    selected: &[usize],
    edges: &[[usize; 2]],
    cuts: Option<usize>,
) -> Result<(BandLayout, Vec<usize>), String> {
    if children.len() != input.faces.len()
        || edges.is_empty()
        || selected.is_empty()
        || input
            .faces
            .iter()
            .chain(&output.faces)
            .any(|f| f.verts.len() < 3)
        || !output.verts.starts_with(&input.verts)
        || selected
            .iter()
            .any(|&i| output.faces.get(i).is_none_or(|f| f.verts.len() != 4))
    {
        return Err("Invalid band correspondence".into());
    }
    let mut mapped = children.iter().flatten().copied().collect::<Vec<_>>();
    if let Some(count) = cuts {
        if count == 0
            || count > edges.len()
            || children.iter().any(|row| !valid_cut_row(row.len(), count))
            || !children
                .iter()
                .filter(|row| row.len() > 1)
                .flatten()
                .eq(selected)
            || output.verts.len() != input.verts.len() + edges.len()
            || edges
                .len()
                .checked_mul(count + 1)
                .is_none_or(|n| Some(n) != selected.len().checked_mul(count))
        {
            return Err("Missing or unexpected loop cuts".into());
        }
    } else {
        if output.verts.len() != input.verts.len()
            || !matches!(children.iter().filter(|r| r.is_empty()).count(), 0 | 2)
            || children.iter().any(|r| r.len() > 1)
            || edges.len() != selected.len()
        {
            return Err("Missing or unexpected bridge faces".into());
        }
        mapped.extend_from_slice(selected);
    }
    if !mapped.into_iter().eq(0..output.faces.len())
        || children
            .iter()
            .zip(&input.faces)
            .any(|(r, f)| r.len() == 1 && output.faces[r[0]].verts != f.verts)
    {
        return Err("Band changed surviving face order".into());
    }
    let old = input.build_adjacency();
    let new = output.build_adjacency();
    let mut used = HashSet::new();
    for &[a, b] in edges {
        let edge = edge_key(a, b);
        if a == b
            || !used.insert(edge)
            || old.edge_faces.contains_key(&edge)
            || new.edge_faces.get(&edge).is_none_or(|r| r.len() != 2)
        {
            return Err("Expected distinct new manifold edges".into());
        }
    }
    let mut points = Vec::new();
    let mut faces = Vec::new();
    let mut index = vec![usize::MAX; output.verts.len()];
    for f in &output.faces {
        let mut row = Vec::new();
        for &v in &f.verts {
            row.push(first_use(v, &output.verts, &mut index, &mut points)?);
        }
        faces.push(row);
    }
    if points.len() != output.verts.len() {
        return Err("Loose vertex after band operation".into());
    }
    let edges: Vec<_> = edges.iter().map(|e| e.map(|i| index[i])).collect();
    let cycles = match cuts {
        Some(n) => ring_cycles(&edges, n)?,
        None => vec![],
    };
    Ok((
        BandLayout {
            points,
            faces,
            edges,
            cycles,
        },
        index,
    ))
}

/// Even spacing with an optional common displacement in units of one interval.
/// A single sample with zero displacement is the exact midpoint.
pub fn ring_fractions(count: usize, slide: f64) -> Result<Vec<f64>, String> {
    if !(1..=1_000_000).contains(&count) || !slide.is_finite() || slide.abs() >= 1. {
        return Err("Expected interior samples with a finite sub-interval displacement".into());
    }
    Ok((1..=count)
        .map(|k| (k as f64 + slide) / (count + 1) as f64)
        .collect())
}

/// Return a parameter along a nonzero directed edge, projected onto its line.
pub fn edge_parameter([a, b]: [Vec3; 2], point: Vec3) -> Option<f64> {
    let ray = b - a;
    let t = (point - a).dot(ray) / ray.len_sq();
    t.is_finite().then_some(t)
}

/// Resolve the closest quantized ring meeting the seed at right angles
/// on both sides. Only a linear interpolation of corresponding rails is used.
pub fn perpendicular_station(
    band: &[[Vec3; 2]],
    requested: u32,
    range: std::ops::RangeInclusive<u32>,
    intervals: u32,
) -> Option<u32> {
    if band.len() < 3
        || !range.contains(&requested)
        || *range.end() >= intervals
        || *range.start() == 0
    {
        return None;
    }
    let [a, b] = band[0];
    let len = (b - a).len();
    if !len.is_finite() || len <= 1e-8 {
        return None;
    }
    let axis = (b - a) / len;
    let sides = [band[1], band[band.len() - 1]];
    let mut candidates = vec![requested];
    for [left, right] in sides {
        let lo = (left - a).dot(axis);
        let slope = (right - b).dot(axis) - lo;
        if slope.abs() > 1e-7 {
            let at = (-lo / slope * f64::from(intervals)).round() as u32;
            candidates.push(at.clamp(*range.start(), *range.end()));
        }
    }
    candidates.sort_by_key(|v| v.abs_diff(requested));
    candidates.into_iter().find(|&at| {
        let t = f64::from(at) / f64::from(intervals);
        let center = a.lerp(b, t);
        sides.iter().all(|&[left, right]| {
            let d = left.lerp(right, t) - center;
            let span = d.len();
            span > 1e-8 && d.dot(axis).abs() <= 1e-5 * span
        })
    })
}

struct RingTrace {
    lanes: Vec<[usize; 2]>,
    placement: HashMap<usize, (usize, usize)>,
}

fn validate_ring_input(input: &PolyMesh) -> Result<MeshInvariants, String> {
    if input.verts.iter().any(|p| !p.is_finite())
        || input
            .faces
            .iter()
            .any(|f| f.verts.len() < 3 || f.verts.iter().any(|&v| v >= input.verts.len()))
    {
        return Err("ring cut: invalid vertex or face".into());
    }
    let before = MeshInvariants::compute(input);
    if !before.is_valid_solid() || before.degenerate_faces != 0 {
        return Err("ring cut: expected a closed oriented solid".into());
    }

    Ok(before)
}

fn trace_ring(
    input: &PolyMesh,
    adjacency: &EdgeAdjacency,
    seed: [usize; 2],
    limit: usize,
) -> Result<RingTrace, String> {
    let mut visited = HashSet::new();
    let mut lanes = Vec::new();
    let mut placement = HashMap::new();
    let mut edge = seed;
    loop {
        if lanes.len() >= limit {
            return Err("Ring exceeds the sample budget".into());
        }
        let [a, b] = edge;
        if !visited.insert(a) || !visited.insert(b) {
            return Err("ring cut: repeated endpoint before closure".into());
        }
        let (id, start) = adjacency
            .edge_faces
            .get(&edge_key(a, b))
            .and_then(|owners| {
                owners.iter().find_map(|&id| {
                    let q = &input.faces[id].verts;
                    let start = q.iter().position(|&v| v == a)?;
                    (q[(start + 1) % q.len()] == b).then_some((id, start))
                })
            })
            .ok_or("ring cut: missing directed edge")?;
        let face = &input.faces[id];
        let q = &face.verts;
        if q.len() != 4 || placement.contains_key(&id) {
            return Err("ring cut: expected distinct quadrilaterals".into());
        }
        if (!face.uvs.is_empty() && face.uvs.len() != 4)
            || (!face.colors.is_empty() && face.colors.len() != 4)
            || face
                .uvs
                .iter()
                .flatten()
                .chain(face.colors.iter().flatten())
                .any(|x| !x.is_finite())
        {
            return Err("ring cut: incomplete or non-finite corner data".into());
        }
        if !planar_convex_quad(input, id) {
            return Err("ring cut: expected a planar convex quad".into());
        }
        placement.insert(id, (lanes.len(), start));
        lanes.push(edge);
        edge = [q[(start + 3) % 4], q[(start + 2) % 4]];
        if edge == seed {
            break;
        }
    }
    if lanes.len() < 3 {
        return Err("ring cut: invalid ring length or too many generated vertices".into());
    }

    Ok(RingTrace { lanes, placement })
}

/// Subdivide a simple quad ring on a closed oriented solid. Each fraction
/// runs from the first seed vertex toward the second, carried consistently
/// across opposite edges. The fractions must increase strictly inside (0,1).
/// Children inherit face lineage, material, tags and surface references.
/// Rejects open, twisted, self-touching, nonconvex and nonplanar rings.
/// Rejects samples off a referenced analytic surface and more than one
/// million generated vertices. Does not check input self-intersections.
pub fn cut_quad_ring(
    input: &PolyMesh,
    seed: [usize; 2],
    fractions: &[f64],
    op_id: u32,
) -> Result<RingCut, String> {
    Ok(cut_with_lanes(input, seed, fractions, op_id)?.0)
}

fn cut_with_lanes(
    input: &PolyMesh,
    seed: [usize; 2],
    fractions: &[f64],
    op_id: u32,
) -> Result<(RingCut, Vec<[usize; 2]>), String> {
    if fractions.is_empty()
        || !fractions.iter().all(|&t| 0.0 < t && t < 1.0)
        || fractions.windows(2).any(|p| p[0] >= p[1])
    {
        return Err("ring cut: expected increasing interior fractions".into());
    }
    let before = validate_ring_input(input)?;
    let RingTrace { lanes, placement } = trace_ring(
        input,
        &input.build_adjacency(),
        seed,
        1_000_000 / fractions.len(),
    )?;
    let mut mesh = input.clone();
    mesh.faces.clear();
    let mut samples = Vec::with_capacity(lanes.len());
    for &[a, b] in &lanes {
        let mut row = vec![a];
        for &t in fractions {
            row.push(mesh.add_vert(input.verts[a].lerp(input.verts[b], t)));
        }
        row.push(b);
        samples.push(row);
    }
    let mut bounds = vec![0.0];
    bounds.extend_from_slice(fractions);
    bounds.push(1.0);
    let mut source_faces = Vec::new();
    let mut edges = Vec::new();
    for (id, face) in input.faces.iter().enumerate() {
        let Some(&(lane, start)) = placement.get(&id) else {
            mesh.faces.push(face.clone());
            source_faces.push(id);
            continue;
        };
        let a = &samples[lane];
        let b = &samples[(lane + 1) % samples.len()];
        let area = input.face_area(id);
        let normal = input.face_normal(id);
        if let Some(reference) = face.surface {
            let surface = input
                .surfaces
                .get(reference.id as usize)
                .ok_or("ring cut: invalid surface reference")?;
            for &v in a.iter().chain(b) {
                let distance = surface.signed_distance(mesh.verts[v]);
                if !distance.is_finite() || distance.abs() > 1e-9 * area.sqrt() {
                    return Err("ring cut: sample off analytic surface".into());
                }
            }
        }
        let mut total = 0.0;
        for (i, ts) in bounds.windows(2).enumerate() {
            let mut child = face.clone();
            child
                .verts
                .copy_from_slice(&[a[i], a[i + 1], b[i + 1], b[i]]);
            child.op_id = op_id;
            child.uvs = strip(&face.uvs, start, ts[0], ts[1]);
            child.colors = strip(&face.colors, start, ts[0], ts[1]);
            let index = mesh.faces.len();
            mesh.faces.push(child);
            source_faces.push(id);
            if i != 0 {
                edges.push([a[i], b[i]]);
            }
            if mesh.face_normal(index).dot(normal) < 1.0 - 1e-9 {
                return Err("ring cut: child changed orientation".into());
            }
            total += mesh.face_area(index);
        }
        if !total.is_finite() || (area - total).abs() > area * 1e-9 {
            return Err("ring cut: inconsistent child areas".into());
        }
    }
    let after = MeshInvariants::compute(&mesh);
    if !after.is_valid_solid()
        || after.degenerate_faces != 0
        || before.euler != after.euler
        || before.components != after.components
    {
        return Err("ring cut: invalid result topology".into());
    }
    Ok((
        RingCut {
            mesh,
            source_faces,
            edges,
        },
        lanes,
    ))
}

/// First-use correspondence and directed chart samples of a centered loop.
pub struct CenteredRing {
    /// Output index by original vertex.
    pub retained: Vec<usize>,
    /// (Output face, input face) for unchanged polygons.
    pub intact: Vec<(usize, usize)>,
    pub points: Vec<usize>,
    pub edges: Vec<[usize; 2]>,
    pub faces: Vec<usize>,
    pub uvs: Vec<[f32; 2]>,
    /// Number of input edges and faces replaced by two selected children.
    pub expanded: usize,
}

/// Verify a centered cut on a single-precision mesh with first-use numbering.
/// A complete edge-only selection of the ring becomes the new loop. Other
/// selections retain their descendants, in input selection order. Requires
/// exact midpoint coordinates and no reordering of polygon corners.
///
/// ```
/// use sculta_core::{primitives::make_box,quad_ring::*};
/// let b = make_box(2.,4.,6.,1);
/// let q = &b.faces[0].verts;
/// let seed = [q[0], q[1]];
/// let mut m = cut_quad_ring(&b, seed, &[0.5], 1).unwrap().mesh;
/// let mut p = Vec::new();
/// let mut map = std::collections::HashMap::new();
/// for f in &mut m.faces {
///     for v in &mut f.verts {
///         let i = *v;
///         *v = *map.entry(i).or_insert_with(|| {p.push(m.verts[i]); p.len()-1});
///     }
/// }
/// m.verts = p;
/// let proof = centered_ring(&b, &m, seed, &[], &[seed], &[]).unwrap();
/// assert_eq!(proof.edges.len(), 2);
/// let ring = [[4,5],[6,7],[0,1],[2,3]];
/// let full = centered_ring(&b, &m, seed, &[], &ring, &[]).unwrap();
/// assert_eq!((full.edges.len(), full.expanded), (4,0));
/// let mixed = centered_ring(&b, &m, seed, &[1], &ring, &[0]).unwrap();
/// assert_eq!((mixed.edges.len(),mixed.faces.len(),mixed.expanded), (8,2,5));
/// m.faces[0].verts.rotate_left(1);
/// assert!(centered_ring(&b, &m, seed, &[], &[seed], &[]).is_err());
/// ```
pub fn centered_ring(
    input: &PolyMesh,
    target: &PolyMesh,
    seed: [usize; 2],
    points: &[usize],
    selected: &[[usize; 2]],
    faces: &[usize],
) -> Result<CenteredRing, String> {
    let (cut, lanes) = cut_with_lanes(input, seed, &[0.5], 1)?;
    let mut groups = vec![Vec::new(); input.faces.len()];
    for (j, &i) in cut.source_faces.iter().enumerate() {
        groups[i].push(j);
    }
    let affected: Vec<_> = groups
        .iter()
        .filter(|g| g.len() == 2)
        .flatten()
        .copied()
        .collect();
    let (layout, mut index) =
        indexed_layout(input, &cut.mesh, &groups, &affected, &cut.edges, Some(1))?;
    let mut distinct = HashSet::new();
    if target.verts != layout.points
        || !target
            .faces
            .iter()
            .map(|f| f.verts.as_slice())
            .eq(layout.faces.iter().map(Vec::as_slice))
        || target.verts.iter().any(|p| {
            let v = p.to_f32_array();
            v.map(f64::from) != p.to_array() || !distinct.insert(v.map(|x| (x + 0.).to_bits()))
        })
    {
        return Err("changed centered ring positions or corners".into());
    }
    let mids = index.split_off(input.verts.len());
    let by_edge: HashMap<_, _> = lanes
        .iter()
        .map(|&[a, b]| edge_key(a, b))
        .zip(mids)
        .collect();
    let adjacency = input.build_adjacency();
    let mut seen = HashSet::new();
    let mut edges = Vec::new();
    let pair = |a: usize, b: usize| [a.min(b), a.max(b)];
    let mut splits = 0;
    for &[a, b] in selected {
        let key = edge_key(a, b);
        if !seen.insert(key) || !adjacency.edge_faces.contains_key(&key) {
            return Err("missing or repeated selected ring edge".into());
        }
        let (u, v) = (index[key.0], index[key.1]);
        if let Some(&mid) = by_edge.get(&key) {
            edges.extend([pair(u, mid), pair(mid, v)]);
            splits += 1;
        } else {
            edges.push(pair(u, v));
        }
    }
    if points.is_empty() && faces.is_empty() && splits == lanes.len() && splits == selected.len() {
        edges = layout.edges.into_iter().map(|[a, b]| pair(a, b)).collect();
        splits = 0;
    }
    let mut polygons = Vec::new();
    let mut picked = HashSet::new();
    for &id in faces {
        if !picked.insert(id) {
            return Err("repeated selected ring face".into());
        }
        polygons.extend_from_slice(groups.get(id).ok_or("missing selected ring face")?);
    }
    let retained: Vec<_> = index.iter().enumerate().map(|(i, &j)| (j, i)).collect();
    let map = crate::boundary::ComponentRemap::new(index.len(), target.verts.len(), &retained)?;
    Ok(CenteredRing {
        points: map.picks(points)?,
        retained: index,
        intact: groups
            .iter()
            .enumerate()
            .filter(|(_, g)| g.len() == 1)
            .map(|(i, g)| (g[0], i))
            .collect(),
        edges,
        expanded: splits + polygons.len() - faces.len(),
        faces: polygons,
        uvs: cut.mesh.faces.into_iter().flat_map(|f| f.uvs).collect(),
    })
}

/// Motion of one closed cross section along straight, parallel rails.
#[derive(Clone, Copy, Debug)]
pub enum LoopMotion {
    /// Signed fraction toward the lower (negative) or upper (positive) station.
    Slide(f64),
    /// Fraction toward the midpoint of the two neighbouring sections.
    Even(f64),
}

/// Resolve an unordered selection of edges to a sorted vertex mask and a
/// common displacement. No vertex or corner data is mutated. Callers must
/// check storage precision and any analytic constraints before committing.
///
/// The selected edges must form one simple, regular loop between two rings
/// of quads. All three cross sections must agree exactly on the two axes
/// transverse to `axis` (0 = X, 1 = Y, 2 = Z). Returns an error on no motion.
///
/// Reference semantics for the straight two-span case: Blender Authors,
/// GPL-2.0-or-later, fbe6228777e7, applyEdgeSlide and
/// bmo_space_edge_loops_evenly_exec. Direction here is axis-relative.
pub fn axial_loop_move(
    mesh: &PolyMesh,
    edges: &[[usize; 2]],
    axis: usize,
    motion: LoopMotion,
) -> Result<(Vec<usize>, crate::math::Vec3), String> {
    use std::collections::BTreeMap;

    let factor = match motion {
        LoopMotion::Slide(t) if t.abs() < 1.0 => t.abs(),
        LoopMotion::Even(t) if t <= 1.0 => t,
        _ => return Err("loop move: invalid fraction".into()),
    };
    if axis > 2 || factor <= 0.0 || edges.len() < 3 {
        return Err("loop move: expected an axis, nonzero fraction and closed loop".into());
    }
    let mut links = BTreeMap::<usize, Vec<usize>>::new();
    let adjacency = mesh.build_adjacency();
    for &[a, b] in edges {
        let owners = adjacency
            .edge_faces
            .get(&edge_key(a, b))
            .ok_or("loop move: missing edge")?;
        if a >= mesh.verts.len()
            || b >= mesh.verts.len()
            || owners.len() != 2
            || adjacency.directed_counts.get(&(a, b)) != Some(&1)
            || adjacency.directed_counts.get(&(b, a)) != Some(&1)
            || owners.iter().any(|&i| mesh.faces[i].verts.len() != 4)
        {
            return Err("loop move: expected interior quad edges".into());
        }
        for (u, v) in [(a, b), (b, a)] {
            let at = links.entry(u).or_default();
            if at.len() >= 2 || at.contains(&v) {
                return Err("loop move: branched or repeated edge".into());
            }
            at.push(v);
        }
    }
    if links.len() != edges.len() {
        return Err("loop move: open selection".into());
    }
    // Degree two everywhere. Walk one cycle to exclude disjoint loops.
    let [mut prev, mut cur] = edges[0];
    for _ in 1..edges.len() {
        if cur == edges[0][0] {
            return Err("loop move: multiple loops".into());
        }
        let pair = &links[&cur];
        let next = if pair[0] == prev { pair[1] } else { pair[0] };
        prev = cur;
        cur = next;
    }
    let mut rails = BTreeMap::<usize, Vec<usize>>::new();
    for (&(a, b), owners) in &adjacency.edge_faces {
        for (u, v) in [(a, b), (b, a)] {
            if let Some(pair) = links.get(&u) {
                if pair.contains(&v) {
                    continue;
                }
                if links.contains_key(&v)
                    || v >= mesh.verts.len()
                    || owners.len() != 2
                    || adjacency.directed_counts.get(&(u, v)) != Some(&1)
                    || adjacency.directed_counts.get(&(v, u)) != Some(&1)
                {
                    return Err("loop move: invalid rail".into());
                }
                rails.entry(u).or_default().push(v);
            }
        }
    }
    let mut stations = None;
    for (&v, pair) in &links {
        let [a, b] = rails.get(&v).map(Vec::as_slice).unwrap_or_default() else {
            return Err("loop move: expected two rails per vertex".into());
        };
        let owners = &adjacency.edge_faces[&edge_key(v, pair[0])];
        if owners
            .iter()
            .any(|&i| mesh.faces[i].verts.contains(&pair[1]))
        {
            return Err("loop move: selection turns across a face".into());
        }
        let point = mesh.verts[v].to_array();
        let mut ends = [0.; 2];
        for (end, &id) in ends.iter_mut().zip([a, b]) {
            let p = mesh.verts[id].to_array();
            if !p.iter().all(|x| x.is_finite()) || (0..3).any(|k| k != axis && p[k] != point[k]) {
                return Err("loop move: expected axis-aligned rails".into());
            }
            *end = p[axis];
        }
        ends.sort_by(f64::total_cmp);
        let row = [ends[0], point[axis], ends[1]];
        if !(row[0] < row[1] && row[1] < row[2]) || stations.is_some_and(|s| s != row) {
            return Err("loop move: inconsistent stations".into());
        }
        stations = Some(row);
    }
    let [lo, at, hi] = stations.ok_or("loop move: empty loop")?;
    let goal = match motion {
        LoopMotion::Slide(t) if t < 0. => lo,
        LoopMotion::Slide(_) => hi,
        LoopMotion::Even(_) => lo * 0.5 + hi * 0.5,
    };
    let mut delta = [0.; 3];
    delta[axis] = (goal - at) * factor;
    let moved = at + delta[axis];
    if !(lo < moved && moved < hi) || moved == at {
        return Err("loop move: collapsed rail or no displacement".into());
    }
    Ok((
        links.into_keys().collect(),
        crate::math::Vec3::from_array(delta),
    ))
}

/// Slide a loop and verify its displacement after writing single-precision
/// coordinates through a fixed-decimal channel. Returns the pre-decimal
/// point buffer as well as the ordered mask and uniform shift. Rejects
/// motion lost to rounding and new overlaps at the destination.
///
/// ```
/// use sculta_core::{primitives::make_box,quad_ring::*};
/// let b=make_box(2.,4.,6.,1);
/// let m=cut_quad_ring(&b,[4,5],&[0.5],1).unwrap();
/// let slide=LoopMotion::Slide(0.25);
/// let (ids,delta,packed)=packed_loop_move(&m.mesh,&m.edges,0,slide,6).unwrap();
/// assert_eq!(ids.len(),4);
/// assert_eq!(delta.x,0.25);
/// assert_eq!(packed[ids[0]][0],0.25);
/// assert!(packed_loop_move(&m.mesh,&m.edges,0,slide,0).is_err());
/// ```
pub fn packed_loop_move(
    mesh: &PolyMesh,
    edges: &[[usize; 2]],
    axis: usize,
    motion: LoopMotion,
    decimals: usize,
) -> Result<(Vec<usize>, Vec3, Vec<[f32; 3]>), String> {
    let (ids, delta) = axial_loop_move(mesh, edges, axis, motion)?;
    let mut packed: Vec<_> = mesh.verts.iter().map(|p| p.to_f32_array()).collect();
    let mut fixed = HashSet::new();
    let mut moved = HashSet::new();
    let key = |v: Vec3| stored_position(v, decimals).map(|p| p.map(|x| (x + 0.).to_bits()));
    for (i, &p) in mesh.verts.iter().enumerate() {
        if ids.binary_search(&i).is_err() {
            fixed.insert(key(p)?);
        }
    }
    for &i in &ids {
        let p = mesh.verts[i];
        let q = p + delta;
        let target = key(q)?;
        if target == key(p)? || fixed.contains(&target) || !moved.insert(target) {
            return Err("loop displacement lost or coincident at storage precision".into());
        }
        packed[i] = q.to_f32_array();
    }
    Ok((ids, delta, packed))
}

/// Relative coordinate on the open segment. Use the same relative
/// off-line tolerance for a removed geometric sample and its corner chart.
pub fn interior_fraction(start: Vec3, end: Vec3, sample: Vec3) -> Option<f64> {
    rail_fraction([start, end], sample, (end - start).len() * 1e-10)
}

/// Require a strictly interior projection and bound its perpendicular
/// residual in the same units as the edge coordinates.
pub fn rail_fraction([a, b]: [Vec3; 2], sample: Vec3, tolerance: f64) -> Option<f64> {
    let t = edge_parameter([a, b], sample)?;
    (t > 0. && t < 1. && ((sample - a) - (b - a) * t).len() <= tolerance).then_some(t)
}

/// Check a sliding cross-cut through a convex quad in two coordinate
/// representations. The last two samples lie on edges 01 and 32. Both
/// representations must preserve the winding, including near a flat turn.
pub fn same_quad_partition(source: [Vec3; 6], stored: [Vec3; 6]) -> bool {
    fn orientation([a, b, c, d, first, last]: [Vec3; 6]) -> Option<Vec3> {
        interior_fraction(a, b, first)?;
        interior_fraction(d, c, last)?;
        let axis = (b - a).cross(d - a).normalized();
        let size = (b - a).len().max((c - a).len()).max((d - a).len());
        let sides = [b - a, c - b, d - c, a - d];
        let mut turns = sides.iter().zip(sides.iter().cycle().skip(1));
        let floor = size * size * 1e-12;
        let convex = turns.all(|(&u, &v)| u.cross(v).dot(axis) > floor);
        (convex && (c - a).dot(axis).abs() <= 1e-10 * size).then_some(axis)
    }

    matches!((orientation(source), orientation(stored)), (Some(a), Some(b)) if a.dot(b) > 0.)
}

/// Recover the four UV corners after removing a straight cut through a planar
/// quad. Positions are [a,b,c,d,m,n], with m on ab and n on dc. The two
/// input charts follow [a,m,n,d] and [m,b,c,n]. The output follows [a,b,c,d].
///
/// Both copies of the shared edge must agree, the removed samples must equal
/// the rail interpolation at f32 precision, and the outer chart must be affine
/// so retriangulation does not change it. The caller checks topology, winding
/// and other layers. See also Blender bmo_dissolve_edges_exec, bmo_dissolve.cc
/// (Blender Authors, GPL-2.0-or-later, fbe6228777e7).
pub fn dissolved_quad_uvs(
    [a, b, c, d, m, n]: [crate::math::Vec3; 6],
    left: [[f32; 2]; 4],
    right: [[f32; 2]; 4],
) -> Option<[[f32; 2]; 4]> {
    if left[1] != right[0]
        || left[2] != right[3]
        || !left.iter().chain(&right).flatten().all(|v| v.is_finite())
        || ![a, b, c, d, m, n].iter().all(|p| p.is_finite())
    {
        return None;
    }
    let chart = [left[0], right[1], right[2], left[3]];
    for (start, end, p, i, j, sample) in [(a, b, m, 0, 1, left[1]), (d, c, n, 3, 2, left[2])] {
        let t = interior_fraction(start, end, p)?;
        if interpolate(&chart, i, j, t) != sample {
            return None;
        }
    }
    let (u, v, w) = (b - a, d - a, c - a);
    let normal = u.cross(v);
    let area_sq = normal.len_sq();
    if !area_sq.is_finite() || area_sq <= 0.0 {
        return None;
    }
    let s = w.cross(v).dot(normal) / area_sq;
    let t = u.cross(w).dot(normal) / area_sq;
    if !(s > 0.0 && t > 0.0 && s + t > 1.0 && (w - u * s - v * t).len() <= w.len() * 1e-10) {
        return None;
    }
    for k in 0..2 {
        let [a, b, c, d] = chart.map(|uv| f64::from(uv[k]));
        if (a + s * (b - a) + t * (d - a)) as f32 != c as f32 {
            return None;
        }
    }
    Some(chart)
}

/// Coordinate-addressed vertex shifts and midpoint cuts, in input units.
/// The result is a polygon draft. Attribute propagation, manifold checks
/// and application to the authoritative mesh belong to the caller.
pub struct StripGeometry {
    pub points: Vec<Vec3>,
    pub faces: Vec<Vec<usize>>,
    pub moved: Vec<usize>,
}

/// Resolve all shifts and cut endpoints against the unmodified mesh. Optional
/// bounds rebase the input landmarks and displacements to the current box.
/// Strength scales shifts and midpoint offsets respectively, after rebasing.
/// A single cut can terminate on a triangle or quad. Two cuts on a face
/// must be opposite sides of a quad. New indices follow request order.
///
/// ```
/// use sculta_core::{primitives::make_box,quad_ring::landmark_strip,math::Vec3};
/// let b=make_box(2.,4.,6.,1);
/// let d=Vec3::new(0.,0.,0.25);
/// let step=[[b.verts[4],d]];
/// let edges=[[4,5],[0,1],[2,3],[6,7]];
/// let cuts=edges.map(|[a,c]| [b.verts[a],b.verts[c],Vec3::new(0.,0.,0.)]);
/// let out=landmark_strip(&b,&step,&cuts,None,[1.,1.],1e-6).unwrap();
/// assert_eq!((out.points.len(),out.faces.len()),(12,10));
/// assert_eq!(out.points[8].z,3.125);
/// assert!(landmark_strip(&b,&[step[0],step[0]],&cuts,None,[1.,1.],1e-6).is_err());
/// ```
pub fn landmark_strip(
    input: &PolyMesh,
    moves: &[[Vec3; 2]],
    cuts: &[[Vec3; 3]],
    reference: Option<[Vec3; 2]>,
    strength: [f64; 2],
    radius: f64,
) -> Result<StripGeometry, String> {
    use crate::boundary::polygon_vector;
    use crate::mesh::{PointTolerance, unique_point_matches};
    if !radius.is_finite() || strength.iter().any(|x| !x.is_finite()) {
        return Err("invalid strip tolerance or strength".into());
    }
    if input.verts.is_empty()
        || input
            .faces
            .iter()
            .any(|f| f.verts.len() < 3 || f.verts.iter().any(|&v| v >= input.verts.len()))
    {
        return Err("invalid strip mesh".into());
    }
    let bounds = input.aabb();
    let mut factor = [1.; 3];
    if let Some([a, b]) = reference {
        let span = (b - a).to_array();
        if span.iter().any(|&s| !s.is_finite() || s < 1e-8) {
            return Err("insufficient reference extent".into());
        }
        let extent = (bounds.max - bounds.min).to_array();
        factor = std::array::from_fn(|i| extent[i] / span[i]);
    }
    let scale = |v: Vec3| Vec3::from_array(std::array::from_fn(|i| v.to_array()[i] * factor[i]));
    let place = |p: Vec3| match reference {
        Some([lo, _]) => bounds.min + scale(p - lo),
        None => p,
    };
    let mut locations = Vec::new();
    let mut labels = HashMap::new();
    let mut label = |p: Vec3| {
        let target = place(p).to_array();
        *labels
            .entry(target.map(|x| (x + 0.).to_bits()))
            .or_insert_with(|| {
                locations.push(target);
                locations.len() - 1
            })
    };
    let shifts: Vec<_> = moves.iter().map(|&[p, d]| (label(p), scale(d))).collect();
    let spans: Vec<_> = cuts
        .iter()
        .map(|&[a, b, d]| (label(a), label(b), scale(d)))
        .collect();
    let source: Vec<_> = input.verts.iter().map(|v| v.to_array()).collect();
    let ids = unique_point_matches(
        &source,
        &locations,
        PointTolerance::Radius(radius.next_down()),
    )?;
    let resolve = |i: usize| {
        ids[i].ok_or_else(|| {
            let point = Vec3::from_array(locations[i]);
            let mut nearest: Vec<_> = input.verts.iter().enumerate()
                .map(|(i, &p)| ((p - point).len_sq(), i)).collect();
            nearest.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let candidates: Vec<_> = nearest.iter().take(3).map(|p| p.1).collect();
            format!(
                "missing, repeated or ambiguous strip landmark {:?}, nearest indices {candidates:?}",
                locations[i]
            )
        })
    };
    let mut points = input.verts.clone();
    let mut moved = Vec::new();
    let mut seen = HashSet::new();
    for (p, d) in shifts {
        let v = resolve(p)?;
        if !seen.insert(v) {
            return Err("repeated strip landmark".into());
        }
        moved.push(v);
        points[v] = points[v] + d * strength[0];
    }
    let mut split = HashMap::new();
    for (a, b, d) in spans {
        let (u, v) = (resolve(a)?, resolve(b)?);
        if u == v
            || split
                .insert(edge_key(u, v), (points.len(), 0usize))
                .is_some()
        {
            return Err("repeated strip edge".into());
        }
        points.push((points[u] + points[v]) * 0.5 + d * strength[1]);
    }
    if points.iter().any(|p| !p.is_finite()) {
        return Err("nonfinite strip position".into());
    }
    let mut faces = Vec::new();
    let turned = split.is_empty() && seen.len() == 8
        && crate::box_grid::congruent_cuboid(input, &points);
    for face in &input.faces {
        let mut q = face.verts.to_vec();
        if q.iter().any(|i| seen.contains(i)) {
            let normal = |verts: &[Vec3]| {
                Vec3::from_array(polygon_vector(q.iter().map(|&i| verts[i].to_array()), true))
            };
            let dot = normal(&input.verts).dot(normal(&points));
            if !dot.is_finite() || (!turned && dot <= 0.) {
                return Err("strip flipped or collapsed a face".into());
            }
        }
        let mut hits = Vec::new();
        for (i, &a) in q.iter().enumerate() {
            if let Some((id, n)) = split.get_mut(&edge_key(a, q[(i + 1) % q.len()])) {
                *n += 1;
                hits.push((i, *id));
            }
        }
        if hits.is_empty() {
            faces.push(q);
            continue;
        }
        q.rotate_left(hits[0].0);
        match hits.as_slice() {
            &[(i, m), (j, n)] if q.len() == 4 && j == i + 2 => {
                faces.extend([vec![q[0], m, n, q[3]], vec![m, q[1], q[2], n]])
            }
            &[(_, m)] if matches!(q.len(), 3 | 4) => {
                faces.push(vec![m, q[1], q[2]]);
                q[1] = m;
                faces.push(q);
            }
            _ => return Err("expected opposite strip edges on a quad".into()),
        }
    }
    if split.values().any(|&(_, n)| n != 2) {
        return Err("strip crosses an open or missing edge".into());
    }
    Ok(StripGeometry {
        points,
        faces,
        moved,
    })
}

/// Orthonormal placement with local axes stored as columns. Translations
/// apply to points only. Reflected frames are also supported.
pub struct PointFrame {
    origin: Vec3,
    axes: [[f64; 3]; 3],
    inverse: [[f64; 3]; 3],
}

impl PointFrame {
    pub fn new(origin: Vec3, axes: [[f64; 3]; 3]) -> Result<Self, String> {
        Self::checked(origin, axes, 1e-6)
    }

    fn checked(origin: Vec3, axes: [[f64; 3]; 3], tolerance: f64) -> Result<Self, String> {
        if !origin.is_finite() {
            return Err("invalid placement origin".into());
        }
        let inverse: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| axes[j][i]));
        for (i, &axis) in inverse.iter().enumerate() {
            for (j, &other) in inverse.iter().enumerate() {
                let dot = Vec3::from_array(axis).dot(Vec3::from_array(other));
                if !dot.is_finite() || (dot - if i == j { 1. } else { 0. }).abs() > tolerance {
                    return Err("expected orthonormal placement axes".into());
                }
            }
        }
        Ok(Self {
            origin,
            axes,
            inverse,
        })
    }

    pub fn local_vector(&self, v: Vec3) -> Vec3 {
        v.mul_mat3(&self.inverse)
    }

    pub fn local_point(&self, p: Vec3) -> Vec3 {
        self.local_vector(p - self.origin)
    }

    pub fn placed_point(&self, p: Vec3) -> Vec3 {
        p.mul_mat3(&self.axes) + self.origin
    }
}

/// A signed axis from a directed polygon edge and its row-major turn.
pub struct EdgeTurn {
    pub axis: Vec3,
    pub basis: [[f64; 3]; 3],
}

/// Find the single opposing quadrilateral seated strictly inside a host
/// quad. Both meshes must already be in the same coordinate system. This
/// only verifies support on one side of the plane, not solid interference.
///
/// ```
/// use sculta_core::{primitives::make_box,quad_ring::seated_quad,math::Vec3};
/// let panel=make_box(6.,6.,2.,1);
/// let mut fitting=make_box(2.,2.,2.,1);
/// let top=panel.faces.iter().position(|f| f.verts.iter().all(|&i| panel.verts[i].z>0.)).unwrap();
/// for v in &mut fitting.verts {*v=*v+Vec3::Z*2.;}
/// assert!(seated_quad(&panel,top,&fitting,1e-6).is_ok());
/// for v in &mut fitting.verts {*v=*v+Vec3::X*2.;}
/// assert!(seated_quad(&panel,top,&fitting,1e-6).is_err());
/// ```
pub fn seated_quad(
    panel: &PolyMesh,
    face: usize,
    fitting: &PolyMesh,
    tolerance: f64,
) -> Result<usize, String> {
    let anchor = crate::spatial::FaceAnchor::measure(panel, face, 1e-10)?;
    let normal = Vec3::from_array(anchor.basis.map(|row| row[2]));
    let ids = &panel.faces[face].verts;
    if ids.len() != 4 || !tolerance.is_finite() || tolerance < 0. {
        return Err("expected quad support and finite tolerance".into());
    }
    let rim: [Vec3; 4] = std::array::from_fn(|i| panel.verts[ids[i]]);
    let depth = |v: Vec3| (v - rim[0]).dot(normal);
    if rim.iter().any(|&v| depth(v).abs() > tolerance) {
        return Err("nonplanar support".into());
    }
    let mut raised = false;
    let mut flush = Vec::with_capacity(fitting.verts.len());
    for &v in &fitting.verts {
        let d = depth(v);
        if !d.is_finite() || d < -tolerance {
            return Err("fitting crosses support plane".into());
        }
        raised |= d > tolerance;
        flush.push(d.abs() <= tolerance);
    }
    if !raised {
        return Err("fitting has no height".into());
    }
    let mut seat = None;
    for (i, f) in fitting.faces.iter().enumerate() {
        if f.verts.len() < 3 || f.verts.iter().any(|&j| j >= flush.len()) {
            return Err("invalid fitting polygon".into());
        }
        if f.verts.iter().all(|&j| flush[j]) && (f.verts.len() != 4 || seat.replace(i).is_some()) {
            return Err("expected a single seated quad".into());
        }
    }
    let index = seat.ok_or("no flush face")?;
    let bottom: [Vec3; 4] = std::array::from_fn(|i| fitting.verts[fitting.faces[index].verts[i]]);
    let contains = |ring: &[Vec3; 4], axis: Vec3, samples: &[Vec3]| {
        (0..4).all(|i| {
            let inward = axis.cross(ring[(i + 1) % 4] - ring[i]);
            let margin = tolerance * inward.len();
            let inside = |&p: &Vec3| (p - ring[i]).dot(inward) > margin;
            inside(&ring[(i + 2) % 4]) && inside(&ring[(i + 3) % 4]) && samples.iter().all(inside)
        })
    };
    if !contains(&rim, normal, &bottom)
        || !contains(&bottom, -normal, &[fitting.face_centroid(index)])
    {
        return Err("expected a convex opposing seat strictly inside the support".into());
    }
    Ok(index)
}

impl EdgeTurn {
    /// Verify a packed transform against a second endpoint buffer.
    /// Recheck the incident polygons with the ordered edge used for the turn.
    pub fn verify(
        &self,
        mesh: &PolyMesh,
        ids: [usize; 2],
        pivot_id: usize,
        reported: Vec3,
        degrees: f64,
        world: bool,
    ) -> Result<(), String> {
        let reference = Self::measure(mesh, ids, world, degrees)?;
        if !ids.contains(&pivot_id) {
            return Err("pivot must be an endpoint".into());
        }
        let pivot = mesh.verts[pivot_id];
        if !PointFrame::accepts_sample(pivot - reported, 2e-6)
            || (self.axis.len() - 1.).abs() > 1e-6
            || !PointFrame::accepts_sample(
                self.axis - reference.axis,
                if world { 0. } else { 1e-6 },
            )
        {
            return Err("invalid signed axis or pivot".into());
        }
        let expected = reference.basis;
        for (row, want) in self.basis.iter().zip(expected) {
            if !PointFrame::accepts_sample(Vec3::from_array(*row) - Vec3::from_array(want), 1e-6) {
                return Err("signed turn changed".into());
            }
        }
        if !world {
            let pivot = pivot.to_array().map(|n| n as f32);
            for p in ids.map(|id| mesh.verts[id].to_array().map(|n| n as f32)) {
                let target = packed_turn(p, self.basis.map(|r| r.map(|n| n as f32)), pivot);
                let drift = Vec3::from_array(std::array::from_fn(|i| f64::from(target[i] - p[i])));
                if !drift.is_finite() || drift.len() > 2e-6 {
                    return Err("turn moves an endpoint".into());
                }
            }
        }
        Ok(())
    }

    /// Signed channel values for a coordinate-axis rotation.
    pub fn world_controls(&self, degrees: f64) -> Result<[f64; 3], String> {
        if self.axis.len() != 1.
            || self
                .axis
                .to_array()
                .into_iter()
                .filter(|&n| n != 0.)
                .count()
                != 1
            || !degrees.is_finite()
        {
            return Err("expected world axis".into());
        }
        Ok((self.axis * degrees).to_array())
    }

    /// Express this turn as XYZ channels applied in XZY order. Validate
    /// every point after rounding the channels for storage.
    pub fn controls(
        &self,
        points: &[Vec3],
        pivot: Vec3,
    ) -> Result<([f64; 3], [[f64; 3]; 3]), String> {
        PointFrame::new(pivot, self.basis)?.turn_controls(points)
    }
    /// Correct the offset of a centroid rotation in units of its new bounds.
    /// For an evaluated intermediate, use the actual endpoint instead.
    pub fn relative_shift(
        points: &[Vec3],
        id: usize,
        basis: [[f64; 3]; 3],
        rebuilt: Option<&[Vec3]>,
    ) -> Result<Vec3, String> {
        let &pivot = points.get(id).ok_or("missing pivot")?;
        let (shift, bounds) = if let Some(rotated) = rebuilt {
            if rotated.len() != points.len() {
                return Err("inconsistent point count".into());
            }
            (
                pivot - rotated[id],
                crate::spatial::Envelope::measure(rotated.iter().copied())?,
            )
        } else {
            let center = points.iter().fold(Vec3::ZERO, |a, &p| a + p) / (points.len() as f64);
            let arm = pivot - center;
            (
                arm - arm.mul_mat3(&basis),
                crate::spatial::Envelope::measure(
                    points.iter().map(|&p| (p - pivot).mul_mat3(&basis)),
                )?,
            )
        };
        if bounds.shortest <= 1e-8 || !shift.is_finite() {
            return Err("insufficient rotated extent".into());
        }
        let delta = shift.to_array();
        let size = bounds.size.to_array();
        Ok(Vec3::from_array(std::array::from_fn(|i| {
            delta[i] / size[i]
        })))
    }
    /// World mode admits a boundary but requires an exact coordinate axis.
    /// Local mode uses the first three forward corners and needs an opposite side.
    ///
    /// ```
    /// use sculta_core::{primitives::make_box,quad_ring::EdgeTurn};
    /// let m=make_box(2.,2.,2.,1);
    /// let f=&m.faces[0].verts;
    /// let a=EdgeTurn::measure(&m,[f[0],f[1]],false,20.).unwrap();
    /// let b=EdgeTurn::measure(&m,[f[1],f[0]],false,-20.).unwrap();
    /// assert_eq!(a.basis,b.basis);
    /// ```
    pub fn measure(
        mesh: &PolyMesh,
        [a, b]: [usize; 2],
        world: bool,
        degrees: f64,
    ) -> Result<Self, String> {
        use crate::mesh::edge_key;
        if a == b || a >= mesh.verts.len() || b >= mesh.verts.len() {
            return Err("invalid edge endpoints".into());
        }
        let adjacency = mesh.build_adjacency();
        let sides = adjacency
            .edge_faces
            .get(&edge_key(a, b))
            .ok_or("missing polygon edge")?;
        let edge = mesh.verts[b] - mesh.verts[a];
        let length = edge.len();
        if !length.is_finite() || length == 0. {
            return Err("invalid edge length".into());
        }
        let axis = if world {
            if edge.to_array().into_iter().filter(|&v| v != 0.).count() != 1 {
                return Err("expected one world axis".into());
            }
            Vec3::from_array(
                edge.to_array()
                    .map(|n| if n == 0. { 0. } else { n.signum() }),
            )
        } else {
            if length < 1e-10
                || sides.len() != 2
                || sides[0] == sides[1]
                || adjacency.directed_counts.get(&(a, b)) != Some(&1)
                || adjacency.directed_counts.get(&(b, a)) != Some(&1)
            {
                return Err("expected two opposite directed sides".into());
            }
            let mut third = None;
            for &i in sides {
                let face = &mesh.faces[i].verts;
                if face.len() < 3
                    || face.iter().copied().collect::<HashSet<_>>().len() != face.len()
                    || face.iter().any(|&v| v >= mesh.verts.len())
                {
                    return Err("invalid incident polygon".into());
                }
                let start = face
                    .iter()
                    .position(|&id| id == a)
                    .ok_or("missing endpoint")?;
                if face[(start + 1) % face.len()] == b {
                    third = Some(face[(start + 2) % face.len()])
                }
            }
            let mut support = PolyMesh::new();
            support.verts = vec![
                mesh.verts[a],
                mesh.verts[b],
                mesh.verts[third.ok_or("missing tangent")?],
            ];
            support.add_face(vec![0, 1, 2], 0, None);
            let tangent = crate::spatial::FaceAnchor::measure(&support, 0, 1e-10)?
                .basis
                .map(|r| r[0]);
            let axis = edge / length;
            if !PointFrame::accepts_sample(axis - Vec3::from_array(tangent), 1e-12) {
                return Err("unstable tangent".into());
            }
            axis
        };
        let (basis, _) = PointFrame::axis_turn(axis, degrees)?;
        if !PointFrame::accepts_sample(axis.mul_mat3(&basis) - axis, 1e-12) {
            return Err("unstable edge rotation".into());
        }
        Ok(Self { axis, basis })
    }
}

fn packed_turn(p: [f32; 3], basis: [[f32; 3]; 3], pivot: [f32; 3]) -> [f32; 3] {
    let [x, y, z] = std::array::from_fn(|k| p[k] - pivot[k]);
    std::array::from_fn(|k| {
        let [a, b, c] = basis[k];
        pivot[k] + (a * x + b * y + c * z)
    })
}

/// A world-space change for ordered, pivot-relative single-precision positions.
/// Translation weights can differ by axis, e.g. for a reflected move.
pub enum PackedMotion<'a> {
    Fixed,
    Shift {
        delta: [f32; 3],
        units_per_point: f32,
        samples: &'a [(usize, [f32; 3])],
    },
    Linear {
        basis: [[f64; 3]; 3],
        pivot: Option<Vec3>,
        ids: &'a [usize],
    },
    Whole {
        basis: [[f32; 3]; 3],
        pivot: [f32; 3],
    },
}

/// Reverse a proven point permutation for forward verification on undo.
pub fn inverse_permutation(mapping: &[u32]) -> Result<Vec<u32>, String> {
    let mut inverse = vec![u32::MAX; mapping.len()];
    for (i, &j) in mapping.iter().enumerate() {
        let at = inverse
            .get_mut(j as usize)
            .ok_or("point index out of bounds")?;
        if *at != u32::MAX || i >= u32::MAX as usize {
            return Err("not a point permutation".into());
        }
        *at = i as u32;
    }
    Ok(inverse)
}

/// Check all positions, including unselected points, across a reindexing.
/// The absolute budget covers origin separation and the relative budget
/// covers four single-precision rounding steps. Inputs use the same units.
///
/// ```
/// use sculta_core::quad_ring::{PackedMotion, verify_packed_motion};
/// let a = [[0.,0.,0.], [1.,0.,0.]];
/// let b = [[1.,0.,0.], [0.,1.,0.]];
/// let edit = PackedMotion::Shift {delta:[0.,1.,0.], units_per_point:1., samples:&[(0,[1.;3])]};
/// verify_packed_motion(&a,&b,&[1,0],edit,1e-6).unwrap();
/// assert!(verify_packed_motion(&a,&b,&[1,0],PackedMotion::Fixed,1e-6).is_err());
/// ```
pub fn verify_packed_motion(
    before: &[[f32; 3]],
    after: &[[f32; 3]],
    mapping: &[u32],
    motion: PackedMotion<'_>,
    absolute: f32,
) -> Result<(), String> {
    let n = before.len();
    if n == 0 || after.len() != n || mapping.len() != n || !absolute.is_finite() || absolute < 0. {
        return Err("invalid position buffer".into());
    }
    let mut seen = vec![false; n];
    let mut target = before.to_vec();
    let mut claim = |id: usize| -> Result<(), String> {
        if id >= n || std::mem::replace(&mut seen[id], true) {
            return Err("invalid or duplicate point index".into());
        }
        Ok(())
    };
    let wide = |p: [f32; 3]| Vec3::from_array(p.map(f64::from));
    match motion {
        PackedMotion::Fixed => {}
        PackedMotion::Shift {
            delta,
            units_per_point,
            samples,
        } => {
            if !units_per_point.is_finite() || units_per_point <= 0. {
                return Err("invalid unit conversion".into());
            }
            if samples.is_empty() {
                return Err("empty displacement".into());
            }
            for &(i, w) in samples {
                claim(i)?;
                target[i] =
                    std::array::from_fn(|k| before[i][k] + w[k] * delta[k] / units_per_point);
            }
        }
        PackedMotion::Linear { basis, pivot, ids } => {
            if ids.is_empty() {
                return Err("empty transform".into());
            }
            for &i in ids {
                claim(i)?
            }
            let center = match pivot {
                Some(p) => p,
                None => {
                    crate::spatial::Envelope::measure(ids.iter().map(|&i| wide(before[i])))?.center
                }
            };
            for &i in ids {
                target[i] = (center + (wide(before[i]) - center).mul_mat3(&basis))
                    .to_array()
                    .map(|v| v as f32);
            }
        }
        PackedMotion::Whole { basis, pivot } => {
            for p in &mut target {
                *p = packed_turn(*p, basis, pivot);
            }
        }
    }
    seen.fill(false);
    for (p, &j) in target.iter().zip(mapping) {
        let j = j as usize;
        if j >= n || std::mem::replace(&mut seen[j], true) {
            return Err("not a point permutation".into());
        }
        for (&a, b) in p.iter().zip(after[j]) {
            if !a.is_finite()
                || !b.is_finite()
                || (a - b).abs() > absolute + 4. * f32::EPSILON * a.abs()
            {
                return Err("packed point outside requested motion".into());
            }
        }
    }
    Ok(())
}

/// Linear part of an oriented scale, in row-major order. Uses the same
/// displacements as a point edit so planar and full-rank inputs agree.
pub fn scale_matrix(axes: [Vec3; 3], factors: Vec3) -> Result<[[f64; 3]; 3], String> {
    let basis = [Vec3::X, Vec3::Y, Vec3::Z];
    let shifts = scale_displacements(&basis, Some(Vec3::ZERO), axes, factors)?;
    let columns: [_; 3] = std::array::from_fn(|i| (basis[i] + shifts[i]).to_array());
    Ok(std::array::from_fn(|i| {
        std::array::from_fn(|j| columns[j][i])
    }))
}

impl PointFrame {
    /// Right-handed turn and equivalent XYZ degrees for replay.
    /// At a pole choose zero X and put the coupled angle in Z.
    ///
    /// ```
    /// use sculta_core::{math::Vec3,quad_ring::PointFrame};
    /// let (turn, [x,y,z])=PointFrame::axis_turn(Vec3::Y,90.).unwrap();
    /// assert_eq!([x,y,z],[0.,90.,0.]);
    /// assert!((Vec3::X.mul_mat3(&turn)+Vec3::Z).len()<1e-12);
    /// ```
    pub fn axis_turn(axis: Vec3, degrees: f64) -> Result<([[f64; 3]; 3], [f64; 3]), String> {
        let len = axis.len();
        if !len.is_finite() || len <= 1e-12 || !degrees.is_finite() {
            return Err("invalid axis or turn".into());
        }
        let unit = axis / len;
        let columns = [Vec3::X, Vec3::Y, Vec3::Z]
            .map(|v| crate::primitives::rodrigues(v, unit, degrees.to_radians()).to_array());
        let m: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| columns[j][i]));
        Ok((m, Self::xyz_angles(m)))
    }

    fn xyz_angles(m: [[f64; 3]; 3]) -> [f64; 3] {
        let cy = m[0][0].hypot(m[1][0]);
        let (x, z) = if cy > 1e-10 {
            (m[2][1].atan2(m[2][2]), m[1][0].atan2(m[0][0]))
        } else {
            (0., (-m[0][1]).atan2(m[1][1]))
        };
        [x, (-m[2][0]).atan2(cy), z].map(f64::to_degrees)
    }
}

impl PointFrame {
    /// Apply the linear frame about its origin without translating the pivot.
    pub fn turn_offsets(&self, points: &[Vec3]) -> Result<Vec<Vec3>, String> {
        points
            .iter()
            .map(|&v| {
                let relative = v - self.origin;
                let delta = relative.mul_mat3(&self.axes) - relative;
                if !delta.is_finite() {
                    return Err("nonfinite point displacement".into());
                }
                Ok(delta)
            })
            .collect()
    }
}

/// Check the entire result of a sparse edit, including unselected points.
/// One offset applies to every selected point, or supply one per index.
pub fn verify_displacements(
    before: &[Vec3],
    after: &[Vec3],
    ids: &[usize],
    offsets: &[Vec3],
    epsilon: f64,
) -> Result<(), String> {
    if ids.is_empty()
        || before.len() != after.len()
        || (offsets.len() != 1 && offsets.len() != ids.len())
        || !epsilon.is_finite()
        || epsilon < 0.
    {
        return Err("invalid displacement samples".into());
    }
    let mut expected = before.to_vec();
    let mut seen = vec![false; before.len()];
    for (i, &id) in ids.iter().enumerate() {
        if id >= before.len() || seen[id] {
            return Err("invalid or duplicate point index".into());
        }
        seen[id] = true;
        expected[id] = before[id] + offsets[if offsets.len() == 1 { 0 } else { i }];
    }
    if expected
        .iter()
        .zip(after)
        .any(|(&p, &q)| !PointFrame::accepts_sample(p - q, epsilon))
    {
        return Err("point outside requested displacement".into());
    }
    Ok(())
}

/// Compare transformed samples in their original order. A normal uses only
/// the linear part of a frame, regardless of the location of the pivot.
impl PointFrame {
    /// Fit reflected XZY channel values, checking their packed replay
    /// on the actual point set about this origin.
    pub fn turn_controls(&self, points: &[Vec3]) -> Result<([f64; 3], [[f64; 3]; 3]), String> {
        let m = PointFrame::swap_yz(self.axes);
        let [x, z, y] = PointFrame::xyz_angles(m).map(|d| {
            if d.to_radians().abs() <= 1e-6 {
                0.
            } else {
                -(d * 1e8).round_ties_even() / 1e8
            }
        });
        let restored = PointFrame::reflected_xzy([x, y, z])?;
        if points.is_empty()
            || [x, y, z] == [0.; 3]
            || self.axes.iter().zip(restored).any(|(a, b)| {
                !PointFrame::accepts_sample(Vec3::from_array(*a) - Vec3::from_array(b), 1e-7)
            })
        {
            return Err("unrepresentable turn".into());
        }
        let frame = PointFrame::new(self.origin, restored)?;
        for &p in points {
            let arm = p - self.origin;
            if !PointFrame::accepts_sample(
                arm.mul_mat3(&frame.axes) - arm.mul_mat3(&self.axes),
                1e-6,
            ) {
                return Err("rotation channels change target".into());
            }
        }
        Ok(([x, y, z], restored))
    }
    fn swap_yz(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
        [0, 2, 1].map(|i| [0, 2, 1].map(|j| m[i][j]))
    }

    /// Convert XYZ channel values (degrees) from a reflected XZY coordinate system.
    pub fn reflected_xzy([x, y, z]: [f64; 3]) -> Result<[[f64; 3]; 3], String> {
        if ![x, y, z].iter().all(|n| n.is_finite()) {
            return Err("nonfinite rotation".into());
        }
        Ok(Self::swap_yz(Vec3::euler_xyz_deg_matrix(-x, -z, -y)))
    }

    /// Compare flat normals with their ordered polygon loops after f32 storage.
    /// Use zero tolerance to require the exact generated channel.
    pub fn check_flat_samples(
        rings: &[[[f64; 3]; 4]],
        normals: &[[f32; 3]],
        tolerance: f64,
    ) -> Result<(), String> {
        if rings.is_empty()
            || normals.len() != 4 * rings.len()
            || !tolerance.is_finite()
            || tolerance < 0.
        {
            return Err("invalid flat sample count or tolerance".into());
        }
        for (ring, group) in rings.iter().zip(normals.chunks_exact(4)) {
            let vector = Vec3::from_array(crate::boundary::polygon_vector(*ring, true));
            let length = vector.len();
            if !length.is_finite() || length <= 1e-12 {
                return Err("degenerate face".into());
            }
            let flat = Vec3::from_array((vector / length).to_array().map(|n| f64::from(n as f32)));
            if group.iter().any(|row| {
                !Self::accepts_sample(Vec3::from_array(row.map(f64::from)) - flat, tolerance)
            }) {
                return Err("corner differs from flat direction".into());
            }
        }
        Ok(())
    }

    /// Return rotated directions and the largest component discrepancy from
    /// independently reconstructed directions in the target buffer.
    pub fn direction_delta(
        &self,
        before: &[Vec3],
        after: &[Vec3],
    ) -> Result<(Vec<Vec3>, f64), String> {
        if before.len() != after.len() || before.is_empty() {
            return Err("expected matching directions".into());
        }
        let mut peak = 0f64;
        let mut result = Vec::with_capacity(before.len());
        for (&v, &expected) in before.iter().zip(after) {
            let turned = v.mul_mat3(&self.axes);
            let error = turned - expected;
            if !error.is_finite() {
                return Err("nonfinite direction".into());
            }
            peak = error
                .to_array()
                .into_iter()
                .map(f64::abs)
                .fold(peak, f64::max);
            result.push(turned);
        }
        Ok((result, peak))
    }

    fn turn_error(&self, before: Vec3, after: Vec3, epsilon: f64) -> Result<f64, String> {
        let err = self.placed_point(before - self.origin) - after;
        if !Self::accepts_sample(err, epsilon) {
            return Err("position differs from requested pivot or rotation".into());
        }
        Ok(err.to_array().into_iter().map(f64::abs).fold(0., f64::max))
    }

    /// Return peak absolute component errors per moving group, requiring
    /// exact retention of all stationary positions in the same index space.
    ///
    /// ```
    /// use sculta_core::{quad_ring::PointFrame,math::Vec3};
    /// let basis=PointFrame::reflected_xzy([0.,0.,90.]).unwrap();
    /// let frame=PointFrame::new(Vec3::ZERO,basis).unwrap();
    /// let p=[Vec3::X,Vec3::Y];
    /// let q=[Vec3::Y,Vec3::Y];
    /// assert!(frame.check_turn_groups(&p,&q,&[vec![0]],1e-6).is_ok());
    /// assert!(frame.check_turn_groups(&p,&[Vec3::Y,Vec3::X],&[vec![0]],1e-6).is_err());
    /// ```
    pub fn check_turn_groups(
        &self,
        before: &[Vec3],
        after: &[Vec3],
        groups: &[Vec<usize>],
        epsilon: f64,
    ) -> Result<Vec<f64>, String> {
        if groups.is_empty() || before.len() != after.len() || !epsilon.is_finite() || epsilon < 0.
        {
            return Err("invalid turn samples".into());
        }
        let mut moving = vec![false; before.len()];
        let mut errors = Vec::with_capacity(groups.len());
        for group in groups {
            if group.is_empty() {
                return Err("missing moving points".into());
            }
            let mut peak = 0f64;
            for &i in group {
                if i >= before.len() || moving[i] {
                    return Err("duplicate or invalid turn sample".into());
                }
                moving[i] = true;
                peak = peak.max(self.turn_error(before[i], after[i], epsilon)?);
            }
            errors.push(peak);
        }
        if moving
            .iter()
            .enumerate()
            .any(|(i, &m)| !m && (!before[i].is_finite() || before[i] != after[i]))
        {
            return Err("turn moved a stationary point".into());
        }
        Ok(errors)
    }

    fn accepts_sample(error: Vec3, epsilon: f64) -> bool {
        error.is_finite() && error.to_array().iter().all(|v| v.abs() <= epsilon)
    }
    pub fn check_directions(
        &self,
        before: &[Vec3],
        after: &[Vec3],
        epsilon: f64,
    ) -> Result<(), String> {
        if before.len() != after.len() || !epsilon.is_finite() || epsilon < 0. {
            return Err("invalid direction comparison".into());
        }
        for (&v, &expected) in before.iter().zip(after) {
            let err = v.mul_mat3(&self.axes) - expected;
            if !Self::accepts_sample(err, epsilon) {
                return Err("direction differs from rotation".into());
            }
        }
        Ok(())
    }

    /// Check a complete rigid turn before carrying explicitly assigned normals.
    ///
    /// ```
    /// use sculta_core::{quad_ring::PointFrame,math::Vec3};
    /// let r=PointFrame::new(Vec3::Y,Vec3::euler_xyz_deg_matrix(0.,0.,90.)).unwrap();
    /// let normals=r.rigid_normals(&[Vec3::X+Vec3::Y],&[Vec3::Y*2.],&[Vec3::X],1e-6).unwrap();
    /// assert!((normals[0]-Vec3::Y).len()<1e-6);
    /// ```
    pub fn rigid_normals(
        &self,
        before: &[Vec3],
        after: &[Vec3],
        normals: &[Vec3],
        epsilon: f64,
    ) -> Result<Vec<Vec3>, String> {
        if before.is_empty() || before.len() != after.len() || !epsilon.is_finite() || epsilon < 0.
        {
            return Err("invalid rigid samples".into());
        }
        for (&v, &expected) in before.iter().zip(after) {
            self.turn_error(v, expected, epsilon)?;
        }
        normals
            .iter()
            .map(|&v| {
                if !v.is_finite() || (v.len() - 1.).abs() > epsilon {
                    return Err("expected unit corner normals".into());
                }
                Ok(v.mul_mat3(&self.axes))
            })
            .collect()
    }
}

/// Displacements for a positive scale about a placed pivot. Axis vectors are
/// expressed in world space. A missing pivot uses the selected box center.
/// The input can be flat or entirely on one side of the pivot.
///
/// ```
/// use sculta_core::{quad_ring::scale_displacements,math::Vec3};
/// let axes=[Vec3::Y,-Vec3::X,Vec3::Z];
/// let points=[Vec3::X,Vec3::Y];
/// let moves=scale_displacements(&points,Some(Vec3::ZERO),axes,Vec3::new(2.,1.,1.)).unwrap();
/// assert_eq!(moves,[Vec3::ZERO,Vec3::Y]);
/// ```
pub fn scale_displacements(
    points: &[Vec3],
    pivot: Option<Vec3>,
    axes: [Vec3; 3],
    factors: Vec3,
) -> Result<Vec<Vec3>, String> {
    let center = crate::spatial::Envelope::measure(points.iter().copied())?.center;
    if axes[0].cross(axes[1]).dot(axes[2]) <= 0. {
        return Err("expected right-handed scale axes".into());
    }
    let columns = std::array::from_fn(|i| std::array::from_fn(|j| axes[j].to_array()[i]));
    let frame = PointFrame::checked(pivot.unwrap_or(center), columns, 2e-6)?;
    let mut local = PolyMesh::new();
    local.verts = points.iter().map(|&p| frame.local_point(p)).collect();
    if !factors.is_finite() || factors.to_array().iter().any(|&v| v <= 0.) {
        return Err("expected positive finite scale factors".into());
    }
    local.scale(factors);
    points
        .iter()
        .zip(&local.verts)
        .map(|(&p, &v)| Ok(frame.placed_path(Vec3::ZERO, v - frame.local_point(p))?[1]))
        .collect()
}

/// Preview indexed translations in a placed mesh, returning the corresponding
/// unplaced landmarks for replay. The columns of the orthonormal placement
/// matrix are the local axes in mesh space. Only positions use the origin.
/// The minimum distance applies to the strongest input before scaling.
///
/// ```
/// use sculta_core::{primitives::make_box, quad_ring::placed_landmarks, math::Vec3};
/// let b = make_box(2., 4., 6., 1);
/// let axes = [[0.,-1.,0.], [1.,0.,0.], [0.,0.,1.]];
/// let shifts = [(4, Vec3::X * -0.5)];
/// let (out, local) = placed_landmarks(&b, &shifts, b.verts[4], axes, 0.5, 0.01, 1e-6).unwrap();
/// assert_eq!(out.points[4], b.verts[4] - Vec3::X * 0.25);
/// assert_eq!(local, vec![[Vec3::ZERO, Vec3::Y * 0.25]]);
/// ```
pub fn placed_landmarks(
    input: &PolyMesh,
    shifts: &[(usize, Vec3)],
    origin: Vec3,
    placement: [[f64; 3]; 3],
    strength: f64,
    minimum: f64,
    radius: f64,
) -> Result<(StripGeometry, Vec<[Vec3; 2]>), String> {
    let frame = PointFrame::new(origin, placement)?;
    if shifts.is_empty()
        || !minimum.is_finite()
        || minimum < 0.
        || !shifts.iter().any(|(_, d)| d.len() >= minimum)
    {
        return Err("no displacement reaches the minimum distance".into());
    }
    let mut placed = Vec::with_capacity(shifts.len());
    let mut local = Vec::with_capacity(shifts.len());
    for &(id, delta) in shifts {
        let &p = input.verts.get(id).ok_or("missing point index")?;
        let anchor = frame.local_point(p);
        let offset = frame.local_vector(delta * strength);
        if !anchor.is_finite() || !offset.is_finite() {
            return Err("nonfinite local landmark".into());
        }
        placed.push([p, delta]);
        local.push([anchor, offset]);
    }
    let draft = landmark_strip(input, &placed, &[], None, [strength, 1.], radius)?;
    if !draft.moved.iter().copied().eq(shifts.iter().map(|s| s.0)) {
        return Err("placed landmark changed point index".into());
    }
    Ok((draft, local))
}

/// Resolve a fractional box and displacement against the same immutable
/// extents. Margin is an absolute distance. A flat axis has no displacement.
///
/// ```
/// use sculta_core::{primitives::make_box, quad_ring::bounds_mask, math::Vec3};
/// let b = make_box(2., 4., 6., 1);
/// let upper = [Vec3::Y * 0.5, Vec3::new(1.,1.,1.)];
/// let (mask, shift) = bounds_mask(&b, upper, Vec3::Y * 0.1, 1e-6).unwrap();
/// assert_eq!(mask.iter().filter(|&&v| v).count(), 4);
/// assert_eq!(shift, Vec3::Y * 0.4);
/// ```
pub fn bounds_mask(
    mesh: &PolyMesh,
    region: [Vec3; 2],
    offset: Vec3,
    margin: f64,
) -> Result<(Vec<bool>, Vec3), String> {
    let bounds = mesh.aabb();
    if !bounds.is_valid() || !margin.is_finite() || margin < 0. {
        return Err("invalid mask bounds or margin".into());
    }
    let size = bounds.size().to_array();
    let relative = |v: Vec3| Vec3::from_array(std::array::from_fn(|i| v.to_array()[i] * size[i]));
    let [lo, hi] = region.map(|v| bounds.min + relative(v));
    let shift = relative(offset);
    if !lo.is_finite()
        || !hi.is_finite()
        || !shift.is_finite()
        || mesh.verts.iter().any(|p| !p.is_finite())
    {
        return Err("nonfinite mask or movement".into());
    }
    let mask = mesh
        .verts
        .iter()
        .map(|p| {
            (0..3).all(|i| {
                let v = p.to_array()[i];
                v >= lo.to_array()[i] - margin && v <= hi.to_array()[i] + margin
            })
        })
        .collect();
    Ok((mask, shift))
}

/// Displacements a decimal round trip will actually store. Reject any drift
/// of a locked coordinate (one whose requested value equals its source).
pub fn stored_displacement(
    point: Vec3,
    target: Vec3,
    decimals: usize,
    tolerance: f64,
) -> Result<Vec3, String> {
    let saved = decimal_position(target, decimals)?;
    if !point.is_finite()
        || !tolerance.is_finite()
        || tolerance < 0.
        || saved.iter().enumerate().any(|(i, &v)| {
            let t = target.to_array()[i];
            (point.to_array()[i] == t && v != t) || (v - t).abs() > tolerance
        })
    {
        return Err("displacement loses precision on storage".into());
    }
    Ok(Vec3::from_array(saved) - point)
}

/// Keep visible edits in request order. Return each measured displacement
/// after conversion to and from a fraction of the original bounding box.
/// A measured edit on a flat axis cannot be represented as a fraction.
pub fn measured_offsets(
    mesh: &PolyMesh,
    shifts: &[(usize, Vec3)],
    decimals: u32,
) -> Result<Vec<(usize, Vec3)>, String> {
    let bounds = mesh.aabb();
    if decimals > 16 || !bounds.is_valid() || mesh.verts.iter().any(|p| !p.is_finite()) {
        return Err("invalid offset bounds or precision".into());
    }
    let size = bounds.size().to_array();
    let scale = 10_f64.powi(decimals as i32);
    let rounded = |p: Vec3| p.to_array().map(|x| (x * scale).round_ties_even() / scale);
    let mut seen = HashSet::new();
    let mut result = Vec::new();
    for &(id, delta) in shifts {
        let &p = mesh.verts.get(id).ok_or("missing point index")?;
        if !seen.insert(id) || !(p + delta).is_finite() {
            return Err("repeated or invalid point offset".into());
        }
        if rounded(p) == rounded(p + delta) {
            continue;
        }
        let mut row = delta.to_array();
        for (v, span) in row.iter_mut().zip(size) {
            if span != 0. {
                *v = (*v / span) * span;
            } else if *v != 0. {
                return Err("cannot offset a collapsed local axis".into());
            }
        }
        let local = Vec3::from_array(row);
        if !local.is_finite() {
            return Err("unrepresentable local offset".into());
        }
        result.push((id, local));
    }
    Ok(result)
}

impl PointFrame {
    /// Transform a starting point and displacement into mesh space.
    pub fn placed_path(&self, p: Vec3, delta: Vec3) -> Result<[Vec3; 2], String> {
        let start = self.placed_point(p);
        let shift = delta.mul_mat3(&self.axes);
        if !start.is_finite() || !shift.is_finite() {
            return Err("nonfinite movement path".into());
        }
        Ok([start, shift])
    }

    /// Probe landmarks and edge midpoints on the original input, in request order.
    pub fn landmark_paths(
        &self,
        moves: &[[Vec3; 2]],
        cuts: &[[Vec3; 3]],
    ) -> Result<Vec<[Vec3; 2]>, String> {
        moves
            .iter()
            .map(|&[p, d]| self.placed_path(p, d))
            .chain(
                cuts.iter()
                    .map(|&[a, b, d]| self.placed_path((a + b) * 0.5, d)),
            )
            .collect()
    }
}

/// Sample displacement segments from the same bounds transform as the
/// resulting mesh. Sample indices refer to the unchanged local vertex order.
///
/// ```
/// use sculta_core::{primitives::make_box, math::Vec3, quad_ring::{PointFrame,resize_paths}};
/// let b = make_box(2.,4.,6.,1);
/// let frame = PointFrame::new(Vec3::Y, [[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]).unwrap();
/// let paths = resize_paths(&b, &frame, Vec3::X * -0.5,
///     Vec3::new(1.5,1.,1.), Vec3::Y * 0.25, 1).unwrap();
/// assert_eq!(paths.len(),8);
/// for (&p, [start,delta]) in b.verts.iter().zip(paths) {
///     assert_eq!(start,frame.placed_point(p));
///     assert_eq!(delta,Vec3::new(-1.,(p.x+1.)*0.5,0.));
/// }
/// ```
pub fn resize_paths(
    mesh: &PolyMesh,
    frame: &PointFrame,
    anchor: Vec3,
    scale: Vec3,
    offset: Vec3,
    stride: usize,
) -> Result<Vec<[Vec3; 2]>, String> {
    if stride == 0 {
        return Err("invalid sample stride".into());
    }
    let transformed = mesh.bounds_positions(anchor, scale, offset)?;
    mesh.verts
        .iter()
        .zip(transformed)
        .step_by(stride)
        .map(|(&p, q)| frame.placed_path(p, q - p))
        .collect()
}

/// Convert an inspection box to clipped fractions of a mesh's bounds.
/// The minimum span only controls reporting on thin axes. Actual membership
/// uses the expanded input box, without enlarging the mesh.
pub fn inspection_region(
    mesh: &PolyMesh,
    region: [Vec3; 2],
    margin: f64,
    minimum_span: f64,
) -> Result<Option<[[f64; 3]; 2]>, String> {
    let bounds = mesh.aabb();
    if !bounds.is_valid()
        || mesh.verts.iter().any(|p| !p.is_finite())
        || !margin.is_finite()
        || margin < 0.
        || !minimum_span.is_finite()
        || minimum_span <= 0.
        || region.iter().any(|p| !p.is_finite())
    {
        return Err("invalid inspection bounds".into());
    }
    let pad = Vec3::new(margin, margin, margin);
    let lo = region[0] - pad;
    let hi = region[1] + pad;
    if !lo.is_finite()
        || !hi.is_finite()
        || !bounds.size().is_finite()
        || region[0].min(region[1]) != region[0]
    {
        return Err("invalid inspection interval".into());
    }
    if !mesh
        .verts
        .iter()
        .any(|&p| p.min(lo) == lo && p.max(hi) == hi)
    {
        return Ok(None);
    }
    let size = bounds.size().to_array();
    Ok(Some([lo, hi].map(|p| {
        let v = (p - bounds.min).to_array();
        std::array::from_fn(|i| (v[i] / size[i].max(minimum_span)).clamp(0., 1.))
    })))
}

/// One isolated edge per cap corner. The support vertices are removed and
/// the cap vertices move to their corresponding midpoints.
pub struct CapCollapse {
    pub cap: Vec<usize>,
    pub support: Vec<usize>,
    pub midpoints: Vec<Vec3>,
    pub displacement: Vec3,
}

impl QuadRingIndex {
    /// Plan equal parallel rails in the directed order of the surviving cap.
    /// The midpoint convention follows Blender's bmo_collapse_exec for
    /// disconnected edges (Blender Authors, GPL-2.0-or-later, fbe6228777e7).
    ///
    /// ```
    /// use sculta_core::{primitives::make_box,quad_ring::{cut_quad_ring,QuadRingIndex}};
    /// let b=make_box(2.,2.,2.,1);
    /// let m=cut_quad_ring(&b,[4,5],&[0.4],1).unwrap().mesh;
    /// let edge=m.build_adjacency().edge_faces.keys().copied().find(|&(a,b)|a==4 && b>=8).unwrap();
    /// let ring=QuadRingIndex::new(m).unwrap();
    /// let plan=ring.cap_collapse([edge.1,4],12,1e-6).unwrap();
    /// assert_eq!(plan.cap.len(),4);
    /// assert_eq!(plan.midpoints,ring.cap_collapse([4,edge.1],12,1e-6).unwrap().midpoints);
    /// assert!(ring.cap_collapse([4,edge.1],3,1e-6).is_err());
    /// ```
    pub fn cap_collapse(
        &self,
        seed: [usize; 2],
        limit: usize,
        tolerance: f64,
    ) -> Result<CapCollapse, String> {
        if !tolerance.is_finite() || tolerance < 0. {
            return Err("invalid collapse tolerance".into());
        }
        let rails = self.strip(seed, limit, None)?;
        if rails.len() < 3 {
            return Err("expected a closed band".into());
        }
        let mut degree = vec![0usize; self.mesh.verts.len()];
        for &(a, b) in self.adjacency.edge_faces.keys() {
            degree[a] += 1;
            degree[b] += 1;
        }
        let mut mates = HashMap::new();
        let mut removed = HashSet::new();
        for [a, b] in rails {
            let (u, v) = match (degree[a], degree[b]) {
                (3, 4) => (a, b),
                (4, 3) => (b, a),
                _ => return Err("expected a cap and regular support loop".into()),
            };
            if mates.insert(u, v).is_some() || !removed.insert(v) {
                return Err("repeated rail endpoint".into());
            }
        }
        let mut caps = self.mesh.faces.iter().filter(|f| {
            f.verts.len() == mates.len() && f.verts.iter().all(|i| mates.contains_key(i))
        });
        let cap = caps.next().ok_or("missing end cap")?.verts.to_vec();
        if caps.next().is_some() || cap.iter().collect::<HashSet<_>>().len() != cap.len() {
            return Err("ambiguous end cap".into());
        }
        let support: Vec<_> = cap.iter().map(|i| mates[i]).collect();
        let points = &self.mesh.verts;
        let delta = points[support[0]] - points[cap[0]];
        let mut midpoints = Vec::new();
        for (&a, &b) in cap.iter().zip(&support) {
            let d = points[b] - points[a];
            if !d.is_finite() || (d - delta).to_array().iter().any(|x| x.abs() > tolerance) {
                return Err("expected equal parallel rails".into());
            }
            midpoints.push(points[a] + d * 0.5);
        }
        Ok(CapCollapse {
            cap,
            support,
            midpoints,
            displacement: delta * 0.5,
        })
    }
}

impl QuadRingIndex {
    /// Check the cap and every stationary point against the supplied
    /// original-to-output correspondence. Removed vertices must have no image.
    pub fn check_cap_collapse(
        &self,
        seed: [usize; 2],
        limit: usize,
        tolerance: f64,
        result: &PolyMesh,
        retained: &[Option<usize>],
        epsilon: f64,
    ) -> Result<(), String> {
        let plan = self.cap_collapse(seed, limit, tolerance)?;
        validate_ring_input(result)?;
        if !epsilon.is_finite()
            || epsilon < 0.
            || retained.len() != self.mesh.verts.len()
            || result.verts.len() + plan.support.len() != retained.len()
        {
            return Err("invalid collapse mapping".into());
        }
        let mut seen = vec![false; result.verts.len()];
        for (i, &j) in retained.iter().enumerate() {
            if plan.support.contains(&i) {
                if j.is_some() {
                    return Err("support vertex survived collapse".into());
                }
                continue;
            }
            let j = j.ok_or("lost retained vertex")?;
            if j >= seen.len() || std::mem::replace(&mut seen[j], true) {
                return Err("invalid retained vertex index".into());
            }
            if let Some(k) = plan.cap.iter().position(|&id| i == id) {
                if (result.verts[j] - plan.midpoints[k])
                    .to_array()
                    .iter()
                    .any(|v| v.abs() > epsilon)
                {
                    return Err("cap missed rail midpoint".into());
                }
            } else if result.verts[j] != self.mesh.verts[i] {
                return Err("stationary vertex moved".into());
            }
        }
        let cap: Vec<_> = plan.cap.iter().map(|&i| retained[i].unwrap()).collect();
        if !result.faces.iter().any(|f| {
            f.verts.len() == cap.len()
                && f.verts
                    .iter()
                    .position(|&i| i == cap[0])
                    .is_some_and(|k| f.verts.iter().cycle().skip(k).take(cap.len()).eq(&cap))
        }) {
            return Err("retained cap lost its directed boundary".into());
        }
        Ok(())
    }
}

/// A concentric lip with a returning wall on each side. All measurements
/// use the input coordinate system, and IDs follow the traced outer ring.
pub struct AnnularLip {
    pub center: Vec3,
    pub normal: Vec3,
    pub radius: f64,
    pub vertices: Vec<usize>,
}

impl AnnularLip {
    fn measure(
        points: &[Vec3],
        neighbours: &HashMap<usize, Vec<usize>>,
        vertices: Vec<usize>,
    ) -> Option<Self> {
        let n = vertices.len();
        if n < 6 { return None; }
        let center = vertices.iter().fold(Vec3::ZERO, |p, &id| p + points[id]) / n as f64;
        let offsets: Vec<_> = vertices.iter().map(|&id| points[id] - center).collect();
        let radii: Vec<_> = offsets.iter().map(|p| p.len()).collect();
        let radius = radii.iter().sum::<f64>() / n as f64;
        let low = radii.iter().copied().fold(f64::INFINITY, f64::min);
        let high = radii.iter().copied().fold(0., f64::max);
        if !radius.is_finite() || radius < 1e-5 || high - low > 0.15 * radius { return None; }
        let area = Vec3::from_array(crate::boundary::polygon_vector(
            offsets.iter().map(|p| p.to_array()), false,
        ));
        let length = area.len();
        if !length.is_finite() || length < 4. * radius * radius { return None; }
        let mut normal = area / length;
        if offsets.iter().any(|p| p.dot(normal).abs() > 0.08 * radius) { return None; }
        let mut inner = Vec::with_capacity(n);
        let mut outer = Vec::with_capacity(n);
        for id in &vertices {
            let mut sides = neighbours.get(id)?.iter().copied().filter(|v| !vertices.contains(v));
            let (mut a, mut b) = (sides.next()?, sides.next()?);
            if sides.next().is_some() { return None; }
            if (points[b] - center).len() < (points[a] - center).len() {
                std::mem::swap(&mut a, &mut b);
            }
            if inner.contains(&a) { return None; }
            inner.push(a);
            outer.push(points[b] - center);
        }
        let ratio = inner.iter().map(|&v| (points[v] - center).len()).sum::<f64>() / n as f64 / radius;
        if !(0.48 < ratio && ratio < 0.97) { return None; }
        if outer.iter().map(|p| p.dot(normal)).sum::<f64>() > 0. { normal = -normal; }
        let depth = -0.32 * radius;
        if outer.iter().any(|p| p.dot(normal) > depth) { return None; }
        for (i, &id) in inner.iter().enumerate() {
            let fan = neighbours.get(&id)?;
            if !fan.contains(&inner[(i + 1) % n])
                || (points[id] - center - offsets[i] * ratio).len() > 0.10 * radius
                || !fan.iter().any(|&v| (points[v] - center).dot(normal) <= depth)
            {
                return None;
            }
        }
        Some(Self { center, normal, radius, vertices })
    }
}

/// Read-only recognition follows regular rings up to 64 points, including
/// those on a connected host. A disc or a flat through-hole lacks a return.
pub fn annular_lips(points: &[Vec3], faces: &[Vec<usize>]) -> Result<Vec<AnnularLip>, String> {
    if points.iter().any(|p| !p.is_finite()) || faces.iter().flatten().any(|&v| v >= points.len()) {
        return Err("invalid annular inspection geometry".into());
    }
    let topology = crate::boundary::polygon_edges(faces.iter().map(Vec::as_slice))?;
    let loops = QuadLoops::new(faces.iter().map(Vec::as_slice))?;
    let mut visited = HashSet::new();
    let mut result = Vec::new();
    for edge in topology.edges {
        if visited.contains(&edge) || edge.iter().any(|v| topology.neighbors[v].len() != 4) {
            continue;
        }
        let Ok(path) = loops.trace(edge, 64) else { continue; };
        let ids = path.vertices;
        for (i, &a) in ids.iter().enumerate() {
            let b = ids[(i + 1) % ids.len()];
            visited.insert([a.min(b), a.max(b)]);
        }
        if let Some(lip) = AnnularLip::measure(points, &topology.neighbors, ids) {
            result.push(lip);
        }
    }
    Ok(result)
}
