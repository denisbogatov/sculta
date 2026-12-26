//! Sharp surface grid for a single axis-aligned box (no volume allocation).

use crate::math::Vec3;
use crate::mesh::PolyMesh;
use std::collections::HashMap;

/// Geometry and ancestry only. Use `source_faces` to transfer face attributes
/// and evaluate corner layers in each source rectangle's own parameterization.
pub struct BoxGrid {
    pub mesh: PolyMesh,
    /// Input face index for each output quad, in output face order.
    pub source_faces: Vec<usize>,
}

/// Remesh six outward-facing rectangular panels on a centred cubic lattice.
///
/// The longest dimension occupies `fill` of the lattice width (2^depth cells).
/// A surface cell has a single dual point. Constrained coordinates lie on
/// the exact box planes, and unconstrained ones lie halfway between samples.
/// Vertices are shared across faces, including at ridges and corners.
///
/// Accepts depths 1 through 7 and 0 < fill < 1. Rejects ambiguous signs
/// within 0.0001 cells of a sample plane. Input layers are never modified.
/// Unlike voxel remeshing, this does not round edges or reconstruct other shapes.
pub fn sharp_box_grid(
    input: &PolyMesh,
    depth: u8,
    fill: f64,
    op_id: u32,
) -> Result<BoxGrid, String> {
    if !(1..=7).contains(&depth) || !(0.0 < fill && fill < 1.0) {
        return Err("box grid: expected depth 1..=7 and fill strictly between zero and one".into());
    }
    let panels = box_panels(input)?;
    let bounds = input.aabb();
    let lower = bounds.min.to_array();
    let upper = bounds.max.to_array();
    let lengths = bounds.size().to_array();
    let cell = lengths.into_iter().fold(0.0, f64::max) / (fill * f64::from(1u32 << depth));
    if !(cell > 0.0 && cell.is_finite()) {
        return Err("box grid: invalid cell width".into());
    }

    let mid = bounds.center().to_array();
    let mut ticks = Vec::with_capacity(3);
    for axis in 0..3 {
        let radius = lengths[axis] / (2.0 * cell);
        if (radius - radius.round()).abs() < 1e-4 {
            return Err("box grid: boundary too close to a lattice sample".into());
        }
        let count = radius.floor() as i32;
        let mut line = vec![lower[axis]];
        line.extend((-count..count).map(|k| mid[axis] + (k as f64 + 0.5) * cell));
        line.push(upper[axis]);
        if !line.windows(2).all(|pair| pair[0] < pair[1]) {
            return Err("box grid: coordinates cannot resolve the requested spacing".into());
        }
        ticks.push(line);
    }

    let mut mesh = PolyMesh::new();
    let mut source_faces = Vec::new();
    let mut shared = HashMap::new();
    for (index, (axis, side)) in panels.into_iter().enumerate() {
        let mut key = [0usize; 3];
        key[axis] = if side == 0 { 0 } else { ticks[axis].len() - 1 };
        let mut axes = [(axis + 1) % 3, (axis + 2) % 3];
        if side == 0 {
            axes.reverse();
        }
        let [u, v] = axes;
        for i in 1..ticks[u].len() {
            for j in 1..ticks[v].len() {
                let mut corners = [0; 4];
                for (id, (x, y)) in
                    corners
                        .iter_mut()
                        .zip([(i - 1, j - 1), (i, j - 1), (i, j), (i - 1, j)])
                {
                    key[u] = x;
                    key[v] = y;
                    *id = *shared.entry(key).or_insert_with(|| {
                        let [x, y, z] = key;
                        mesh.add_vert(Vec3::new(ticks[0][x], ticks[1][y], ticks[2][z]))
                    });
                }
                mesh.add_face(corners, op_id, None);
                source_faces.push(index);
            }
        }
    }
    Ok(BoxGrid { mesh, source_faces })
}

/// Validate six outward axis-aligned rectangles. Return (axis, side) per face.
pub fn box_panels(input: &PolyMesh) -> Result<Vec<(usize, usize)>, String> {
    if input.verts.len() != 8
        || input.faces.len() != 6
        || input.verts.iter().any(|p| !p.is_finite())
    {
        return Err("box grid: expected eight finite corners and six faces".into());
    }
    let bounds = input.aabb();
    let lower = bounds.min.to_array();
    let upper = bounds.max.to_array();
    // Encode the input corners as three bits, independent of vertex numbering.
    let mut codes = [0usize; 8];
    let mut occupied = [false; 8];
    for (code, vertex) in codes.iter_mut().zip(&input.verts) {
        for (axis, x) in vertex.to_array().into_iter().enumerate() {
            if x == upper[axis] {
                *code |= 1 << axis;
            } else if x != lower[axis] {
                return Err("box grid: vertex is not a box corner".into());
            }
        }
        if std::mem::replace(&mut occupied[*code], true) {
            return Err("box grid: repeated corner".into());
        }
    }

    let mut result = Vec::with_capacity(6);
    let mut planes = [false; 6];
    for face in &input.faces {
        let [a, b, c, d]: [usize; 4] = face
            .verts
            .as_slice()
            .try_into()
            .map_err(|_| "box grid: expected quads")?;
        if [a, b, c, d].iter().any(|&v| v >= 8) {
            return Err("box grid: invalid corner index".into());
        }
        let [p, q, r, s] = [a, b, c, d].map(|i| codes[i]);
        let du = p ^ q;
        let dv = p ^ s;
        if !du.is_power_of_two() || !dv.is_power_of_two() || du == dv || (r ^ s) != du {
            return Err("box grid: invalid rectangle".into());
        }
        let axis = (7 ^ du ^ dv).trailing_zeros() as usize;
        let side = (p >> axis) & 1;
        // A cyclic pair of positive basis directions has positive normal.
        // Each descending edge reverses its sign.
        let cyclic = (du.trailing_zeros() + 1) % 3 == dv.trailing_zeros();
        let positive = cyclic ^ (p & du != 0) ^ (p & dv != 0);
        if positive != (side == 1) || std::mem::replace(&mut planes[2 * axis + side], true) {
            return Err("box grid: duplicate or inward panel".into());
        }

        result.push((axis, side));
    }
    Ok(result)
}

/// Build a closed frame along all twelve edges of an axis-aligned box.
///
/// `width` is the full inset span across a shared edge when the adjacent
/// panels are unfolded. The two ridge points at each box corner are also
/// `width` apart, along the unit body diagonal. Each directed panel edge
/// creates two quads, inner then outer, in input face and corner order.
/// Use `source_faces` to assign materials. No corner layers are synthesized.
///
/// Requires six outward quads and a positive width below every side length.
/// Input vertex labels and cyclic face starts are arbitrary.
pub fn box_frame(input: &PolyMesh, width: f64, op_id: u32) -> Result<BoxGrid, String> {
    let panels = box_panels(input)?;
    let bounds = input.aabb();
    let spans = bounds.size().to_array();
    if !(width > 0.0 && spans.iter().all(|&s| s.is_finite() && width < s)) {
        return Err("box frame: width must be positive and smaller than each dimension".into());
    }
    let half = width * 0.5;
    let outward = |v: usize| {
        let p = input.verts[v];
        let sign = |x, lo| if x == lo { -1.0 } else { 1.0 };
        Vec3::new(
            sign(p.x, bounds.min.x),
            sign(p.y, bounds.min.y),
            sign(p.z, bounds.min.z),
        )
    };
    let mut mesh = PolyMesh::new();
    for (panel, &(axis, _)) in input.faces.iter().zip(&panels) {
        for &v in &panel.verts {
            let mut delta = outward(v).to_array();
            delta[axis] = 0.0;
            let [x, y, z] = delta;
            mesh.add_vert(input.verts[v] - Vec3::new(x, y, z) * half);
        }
    }
    let inner = mesh.verts.len();
    let outer = inner + input.verts.len();
    for offset in [-half, half] {
        for (v, &corner) in input.verts.iter().enumerate() {
            let ridge = corner + outward(v).normalized() * offset;
            if !ridge.is_finite()
                || ridge.x == corner.x
                || ridge.y == corner.y
                || ridge.z == corner.z
            {
                return Err("box frame: cannot resolve ridge at this scale".into());
            }
            mesh.add_vert(ridge);
        }
    }
    let mut source_faces = Vec::with_capacity(48);
    for (index, panel) in input.faces.iter().enumerate() {
        for edge in 0..4 {
            let next = (edge + 1) % 4;
            let (a, b) = (4 * index + edge, 4 * index + next);
            let (u, v) = (panel.verts[edge], panel.verts[next]);
            if mesh.verts[a] == mesh.verts[b] {
                return Err("box frame: inset collapses at this scale".into());
            }
            mesh.add_face([a, b, inner + v, inner + u], op_id, None);
            mesh.add_face([b, a, outer + u, outer + v], op_id, None);
            source_faces.extend([index; 2]);
        }
    }
    Ok(BoxGrid { mesh, source_faces })
}

/// Return (scale, translation) for one volume-preserving implicit smoothing
/// step on all eight corners of an axis-aligned box. Apply scale first.
/// The operation is independent of units and preserves the vertex centroid.
///
/// Reference: Blender Authors, GPL-2.0-or-later, Blender fbe6228777e7,
/// MOD_laplaciansmooth.cc (normalized cotangent weights, all axes).
/// Closed form for six rectangles only, with no sparse solver or mesh mutation.
pub fn laplacian_box_transform(input: &PolyMesh, strength: f64) -> Result<(Vec3, Vec3), String> {
    box_panels(input)?;
    if !(0.0..=1.0).contains(&strength) {
        return Err("box smoothing: expected strength in [0, 1]".into());
    }
    let bounds = input.aabb();
    let [x, y, z] = bounds.size().to_array();
    // Two adjacent rectangles contribute to each axis edge. The diagonals
    // have zero cotangent weight because the opposite angle is right.
    let weights = [(y + z) / x, (z + x) / y, (x + y) / z];
    let sum = weights.iter().sum::<f64>();
    if !sum.is_finite() || weights.iter().any(|&w| w <= 0.0) {
        return Err("box smoothing: invalid aspect ratio".into());
    }
    // A centered coordinate flips sign only across its own axis edge.
    // Invert its eigenvalue, then restore the determinant to one.
    let shrink = weights.map(|w| (1.0 + 2.0 * strength * (w / sum)).recip());
    let uniform = shrink.iter().product::<f64>().cbrt();
    let scale = shrink.map(|s| s / uniform);
    let center = bounds.center().to_array();
    let offset = std::array::from_fn(|i| center[i] * (1.0 - scale[i]));
    let translation = Vec3::from_array(offset);
    if !translation.is_finite() {
        return Err("box smoothing: non-finite translation".into());
    }
    Ok((Vec3::from_array(scale), translation))
}

/// Check an outward cuboid after a rigid transform and f32 storage.
/// Allows four steps of the largest packed magnitude along each world
/// axis for rectangle and support-plane tests. Does not alter coordinates
/// or enable axis-aligned grid operations on a rotated mesh.
///
/// ```
/// use sculta_core::{primitives::make_box, box_grid::check_packed_cuboid};
/// let mut m = make_box(2., 3., 1., 0);
/// for p in &mut m.verts {
///     (p.x, p.y) = ((0.8*p.x-0.6*p.y) as f32 as f64, (0.6*p.x+0.8*p.y) as f32 as f64);
/// }
/// assert!(check_packed_cuboid(&m).is_ok());
/// m.verts[0].z += 0.01;
/// assert!(check_packed_cuboid(&m).is_err());
/// ```
pub fn check_packed_cuboid(mesh: &PolyMesh) -> Result<(), String> {
    if mesh.verts.len() != 8 || mesh.faces.len() != 6 {
        return Err("expected eight corners and six panels".into());
    }
    let mut peak = [0f32; 3];
    for point in &mesh.verts {
        for (limit, x) in peak.iter_mut().zip(point.to_array()) {
            let value = x.abs() as f32;
            if value >= f32::MAX || f64::from(value) != x.abs() {
                return Err("expected finite packed corners".into());
            }
            *limit = limit.max(value);
        }
    }
    let envelope = peak.map(|x| 4.0 * f64::from(f32::from_bits(x.to_bits() + 1) - x));
    let bound = |v: Vec3| v.to_array().into_iter().zip(envelope)
        .map(|(x, e)| x.abs() * e).sum::<f64>();
    let mut uses = [0; 8];
    for (i, face) in mesh.faces.iter().enumerate() {
        let ids: [usize; 4] = face.verts.as_slice().try_into().map_err(|_| "expected quads")?;
        for (j, &v) in ids.iter().enumerate() {
            if v >= 8 || ids[..j].contains(&v) {
                return Err("invalid panel index".into());
            }
            uses[v] += 1;
        }
        let [a,b,c,d] = ids.map(|id| mesh.verts[id]);
        let (u, v) = (b-a, d-a);
        if (u+v-(c-a)).to_array().into_iter().zip(envelope).any(|(x,e)| x.abs() > e)
            || u.dot(v).abs() > bound(u) + bound(v) {
            return Err("nonrectangular panel".into());
        }
        let n = mesh.face_normal(i);
        let tolerance = bound(n);
        for (id, p) in mesh.verts.iter().enumerate() {
            let height = (*p-a).dot(n);
            let outside = if ids.contains(&id) { height.abs() > tolerance } else { height >= -tolerance };
            if outside {
                return Err("expected an outward supporting rectangle".into());
            }
        }
        if !mesh.faces.iter().any(|other| other.verts.iter().all(|id| !ids.contains(id))) {
            return Err("missing opposite panel".into());
        }
    }
    let topology = mesh.build_adjacency().surface_report()?;
    if uses != [3; 8] || topology.boundary_edges != 0 || topology.overused_edges != 0
        || topology.inconsistent_edges != 0 || !topology.disconnected_fans.is_empty() {
        return Err("invalid cuboid connectivity".into());
    }
    Ok(())
}

/// Check stored box stations independently of the Pipe scale/rotation sequence.
/// Coordinates are in metres with Z up. Input points are the eight corners of
/// a previously validated, axis-aligned box, in the same order as both samples.
pub enum BoxMotion {
    Segment {
        start: Vec3,
        end: Vec3,
    },
    Smooth {
        scale: Vec3,
        shift: Vec3,
        centered: bool,
    },
}

impl BoxMotion {
    pub fn check_smoothing_area(size: Vec3) -> Result<(), String> {
        let [x, y, z] = size.to_array();
        if !size.is_finite() || x.min(y).min(z) <= 0.0 || (x * y).min(y * z).min(z * x) < 2e-5 {
            return Err("the corner triangles are below the smoothing area threshold".into());
        }
        Ok(())
    }

    pub fn check(
        self,
        original: [Vec3; 8],
        previous: [Vec3; 8],
        stored: [Vec3; 8],
    ) -> Result<(), String> {
        use crate::spatial::Envelope;
        let bounds = Envelope::measure(original)?;
        let result = Envelope::measure(stored)?;
        if bounds.shortest <= 0.0 || previous.iter().any(|v| !v.is_finite()) {
            return Err("invalid box stations".into());
        }
        let (expected, span) = match self {
            Self::Segment { start, end } => {
                let delta = end - start;
                let length = delta.len();
                if !delta.is_finite()
                    || delta.x <= 0.0
                    || start.z != 0.0
                    || end.z != 0.0
                    || !(0.1..=10.0).contains(&(length / bounds.size.x))
                {
                    return Err(
                        "expected a horizontal +X path within the box stretch limits".into(),
                    );
                }
                let side = Vec3::Z.cross(delta / length);
                let samples = original.map(|p| {
                    let station = if p.x == bounds.bounds.min.x {
                        start
                    } else {
                        end
                    };
                    station + side * p.y + Vec3::Z * p.z
                });
                (samples, length)
            }
            Self::Smooth {
                scale,
                shift,
                centered,
            } => {
                Self::check_smoothing_area(bounds.size)?;
                if bounds.volume <= 0.0 || (result.volume / bounds.volume - 1.0).abs() > 1e-5 {
                    return Err("the stored micrometre grid would lose too much volume".into());
                }
                if centered {
                    let mean =
                        |rows: [Vec3; 8]| rows.into_iter().fold(Vec3::ZERO, |a, b| a + b) / 8.0;
                    let old = mean(original);
                    let drift = mean(stored) - old;
                    if drift
                        .to_array()
                        .into_iter()
                        .zip(old.to_array())
                        .any(|(d, c)| d.abs() > 5e-7 + 2e-7 * c.abs())
                    {
                        return Err("the stored Laplacian result moved the vertex centroid".into());
                    }
                }
                let samples = original
                    .map(|p| Vec3::new(p.x * scale.x, p.y * scale.y, p.z * scale.z) + shift);
                (samples, bounds.longest)
            }
        };
        if !span.is_finite() || expected.iter().any(|p| !p.is_finite()) {
            return Err("invalid transformed box".into());
        }
        // SPM1 rounds to micrometres before float32 storage.
        let peak = original
            .iter()
            .chain(&expected)
            .flat_map(|p| p.to_array())
            .fold(span, |v, x| v.max(x.abs()));
        let tolerance = 5e-7 + f64::from(f32::EPSILON) * peak;
        let matches = |rows: [Vec3; 8]| {
            rows.into_iter()
                .zip(expected)
                .all(|(p, q)| (p - q).to_array().iter().all(|d| d.abs() <= tolerance))
        };
        if !matches(stored) || matches(previous) {
            return Err(
                "the modifier must move the box while keeping all original corner stations".into(),
            );
        }
        Ok(())
    }
}
