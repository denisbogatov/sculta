//! ABI adapters for the shared Sculta point matcher.
//! Keep the legacy precomputed cell buffers in v1 for existing callers.
//! The shared implementation computes both sides in double precision.

#[path = "studio_faces.rs"]
mod mesh;
pub(crate) use mesh::field_triangles;

use std::{panic::catch_unwind, slice};

type Cell = [i64; 3];
type Point = [f64; 3];

const INVALID: i32 = -1;
const MISMATCH: i32 = 0;
const MATCH: i32 = 1;

fn correspond(
    source: &[Point],
    target: &[Point],
    tolerance: crate::mesh::PointTolerance,
    output: &mut [u32],
    partial: bool,
) -> i32 {
    let Ok(matches) = crate::mesh::unique_point_matches(source, target, tolerance) else {
        return INVALID;
    };
    for (slot, id) in output.iter_mut().zip(matches) {
        *slot = match id {
            Some(i) => i as u32,
            None if partial => u32::MAX,
            None => return MISMATCH,
        };
    }
    MATCH
}

/// Return 1 for a unique match per point, 0 for mismatch, -1 for invalid inputs.
/// The caller still checks bijection and oriented polygon cycles.
///
/// # Safety
/// The first four buffers must each contain count initialized triples of the
/// indicated types, immutable for this call. ids must contain count initialized
/// u32s with exclusive access. No pointers are retained.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_weld_v1(
    count: usize,
    source: *const Point,
    target: *const Point,
    src_cells: *const Cell,
    dst_cells: *const Cell,
    eps: f64,
    ids: *mut u32,
) -> i32 {
    if src_cells.is_null() || dst_cells.is_null() || !src_cells.is_aligned() || !dst_cells.is_aligned() {
        return INVALID;
    }
    unsafe { propc_sculta_weld_v2(count, source, target, eps, ids) }
}

/// # Safety
/// Caller supplies count source and target triples, immutable during the call,
/// and count disjoint, initialized output indices.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_weld_v2(
    count: usize, source: *const Point, target: *const Point, eps: f64, ids: *mut u32,
) -> i32 {
    if !(1..=1_000_000).contains(&count)
        || !eps.is_finite()
        || eps <= 0.0
        || source.is_null()
        || target.is_null()
        || ids.is_null()
        || !source.is_aligned()
        || !target.is_aligned()
        || !ids.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        // SAFETY: private contiguous NumPy buffers with the lifetime and lengths above.
        let source = unsafe { slice::from_raw_parts(source, count) };
        let target = unsafe { slice::from_raw_parts(target, count) };
        // SAFETY: ids is a separate, initialized output array of count elements.
        let output = unsafe { slice::from_raw_parts_mut(ids, count) };
        correspond(source, target, crate::mesh::PointTolerance::Radius(eps), output, false)
    })
    .unwrap_or(INVALID)
}

/// Partial one-to-one OBJ matching. Unlike weld verification, unmatched corners
/// are expected, and the coordinate tolerance is per axis.
/// # Safety
/// Caller owns ns source points, nt target points and a disjoint initialized
/// output of nt indices. Input arrays stay immutable until this returns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_partial_v1(
    ns: usize,
    nt: usize,
    source: *const Point,
    target: *const Point,
    eps: f64,
    ids: *mut u32,
) -> i32 {
    if !(1..=1_000_000).contains(&ns)
        || !(1..=1_000_000).contains(&nt)
        || !eps.is_finite()
        || eps <= 0.0
        || source.is_null()
        || target.is_null()
        || ids.is_null()
        || !source.is_aligned()
        || !target.is_aligned()
        || !ids.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let source = unsafe { slice::from_raw_parts(source, ns) };
        let target = unsafe { slice::from_raw_parts(target, nt) };
        let ids = unsafe { slice::from_raw_parts_mut(ids, nt) };
        correspond(source, target, crate::mesh::PointTolerance::PerAxis(eps), ids, true)
    })
    .unwrap_or(INVALID)
}

/// Match packet vertices to authored points by their directed corner occurrences.
/// Coincident positions on different sides of a seam remain distinct.
///
/// # Safety
/// Caller provides two nf-size arrays, two nc-index arrays and four np-row
/// position arrays, immutable for this call. The np-slot output is disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_packet_binding_v1(
    np: usize, nf: usize, nc: usize,
    sizes: *const u32, shown_sizes: *const u32,
    authored: *const u32, displayed: *const u32,
    source: *const [f32; 3], target: *const [f32; 3],
    placed: *const [f32; 3], projected: *const [f32; 3],
    output: *mut u32,
) -> i32 {
    if np == 0 || nf == 0 || nf > nc / 3 || np > nc || nc > 4_000_000
        || [sizes, shown_sizes, authored, displayed, output.cast_const()]
            .iter().any(|&p| p.is_null() || !p.is_aligned())
        || [source, target, placed, projected].iter().any(|&p| p.is_null() || !p.is_aligned())
    { return INVALID; }
    catch_unwind(|| {
        let sizes = unsafe { slice::from_raw_parts(sizes, nf) };
        if sizes != unsafe { slice::from_raw_parts(shown_sizes, nf) }
            || sizes.iter().any(|&n| n < 3)
            || sizes.iter().map(|&n| u64::from(n)).sum::<u64>() != nc as u64
        { return MISMATCH; }
        let authored = unsafe { slice::from_raw_parts(authored, nc) };
        let displayed = unsafe { slice::from_raw_parts(displayed, nc) };
        let mut mapping = vec![u32::MAX; np];
        for (&point, &local) in authored.iter().zip(displayed) {
            let Some(slot) = mapping.get_mut(local as usize) else { return INVALID };
            if point as usize >= np || (*slot != u32::MAX && *slot != point) {
                return MISMATCH;
            }
            *slot = point;
        }
        // Reject unreferenced points and many-to-one aliases before indexing.
        if crate::quad_ring::inverse_permutation(&mapping).is_err() { return MISMATCH; }
        let source = unsafe { slice::from_raw_parts(source, np) };
        let target = unsafe { slice::from_raw_parts(target, np) };
        let placed = unsafe { slice::from_raw_parts(placed, np) };
        let projected = unsafe { slice::from_raw_parts(projected, np) };
        if projected != target || placed.iter().chain(projected).flatten().any(|v| !v.is_finite())
            || mapping.iter().zip(placed).any(|(&i, p)| source[i as usize] != *p)
        { return MISMATCH; }
        unsafe { slice::from_raw_parts_mut(output, np) }.copy_from_slice(&mapping);
        MATCH
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides n source keys (node, local index) and n disjoint output labels.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_first_labels_v1(
    n: usize, keys: *const [u64; 2], labels: *mut u32,
) -> i32 {
    if n == 0 || n > 4_000_000 || keys.is_null() || labels.is_null()
        || !keys.is_aligned() || !labels.is_aligned() { return INVALID; }
    catch_unwind(|| {
        let input = unsafe { slice::from_raw_parts(keys, n) };
        let Ok(ids) = crate::spatial::first_labels(input.iter().copied().map(Ok)) else { return INVALID; };
        let out = unsafe { slice::from_raw_parts_mut(labels, n) };
        for (slot, &id) in out.iter_mut().zip(&ids) { *slot = id as u32; }
        (ids.into_iter().max().unwrap() + 1) as i32
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller owns n positions, two bounds and disjoint outputs for n triples and n ids.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_placed_corners_v1(
    n: usize, source: *const Point, bounds: *const [Point; 2], absolute: f64, relative: f64,
    placed: *mut Point, labels: *mut u32,
) -> i32 {
    use crate::math::Vec3;
    if n == 0 || n > 4_000_000 || source.is_null() || bounds.is_null() || placed.is_null() || labels.is_null()
        || !source.is_aligned() || !bounds.is_aligned() || !placed.is_aligned() || !labels.is_aligned() {
        return INVALID;
    }
    catch_unwind(|| {
        let input = unsafe { slice::from_raw_parts(source, n) };
        let rows: Vec<_> = input.iter().copied().map(Vec3::from_array).collect();
        let [lo, hi] = unsafe { *bounds }.map(Vec3::from_array);
        let Ok((points, ids)) = crate::spatial::placed_corners(&rows, lo, hi, absolute, relative)
            else { return MISMATCH; };
        for (slot, p) in unsafe { slice::from_raw_parts_mut(placed, n) }.iter_mut().zip(points) {
            *slot = p.to_array();
        }
        for (slot, id) in unsafe { slice::from_raw_parts_mut(labels, n) }.iter_mut().zip(ids) {
            *slot = id as u32;
        }
        MATCH
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides np positions, nf sizes and nc point references, with disjoint
/// storage for at most min(np,nc) positions and nc local references.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_compact_points_v1(
    np: usize, nc: usize, nf: usize, sizes: *const u32, points: *const Point, references: *const u32,
    output: *mut Point, local: *mut u32,
) -> i32 {
    unsafe { propc_sculta_compact_points_v2(np, nc, nf, sizes, points, references, output, local, std::ptr::null_mut()) }
}

/// Return the original point IDs in the exact order chosen during compaction.
/// # Safety
/// Same buffers as v1. A non-null sources buffer must hold min(np,nc) disjoint u32s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_compact_points_v2(
    np: usize, nc: usize, nf: usize, sizes: *const u32, points: *const Point, references: *const u32,
    output: *mut Point, local: *mut u32, sources: *mut u32,
) -> i32 {
    if !sources.is_null() && !sources.is_aligned() { return INVALID; }
    use crate::{math::Vec3, PolyMesh};
    if nf == 0 || nf > nc / 3 || sizes.is_null() || !sizes.is_aligned() || np.min(nc) == 0 || np.max(nc) > 4_000_000
        || points.is_null() || references.is_null() || output.is_null() || local.is_null()
        || !points.is_aligned() || !references.is_aligned() || !output.is_aligned() || !local.is_aligned()
    { return INVALID; }
    catch_unwind(|| {
        let input = unsafe { slice::from_raw_parts(points, np) };
        let ids = unsafe { slice::from_raw_parts(references, nc) };
        if ids.iter().any(|&v| v as usize >= np) { return INVALID; }
        let mut mesh = PolyMesh::new();
        mesh.verts = input.iter().copied().map(Vec3::from_array).collect();
        let mut start = 0;
        for &size in unsafe { slice::from_raw_parts(sizes, nf) } {
            let end = start + size as usize;
            if size < 3 || end > nc { return INVALID; }
            mesh.add_face(ids[start..end].iter().map(|&v| v as usize).collect::<Vec<_>>(), 0, None);
            start = end;
        }
        if start != nc { return INVALID; }
        mesh.compact_unused_verts();
        if mesh.verts.len() > np.min(nc) || mesh.faces.len() != nf {
            return INVALID;
        }
        for (dst, p) in unsafe { slice::from_raw_parts_mut(output, mesh.verts.len()) }.iter_mut().zip(&mesh.verts) {
            *dst = p.to_array();
        }
        for (dst, &id) in unsafe { slice::from_raw_parts_mut(local, nc) }.iter_mut().zip(mesh.faces.iter().flat_map(|f| &f.verts)) {
            *dst = id as u32;
        }
        if !sources.is_null() {
            let original = unsafe { slice::from_raw_parts_mut(sources, mesh.verts.len()) };
            for (&source, &index) in ids.iter().zip(unsafe { slice::from_raw_parts(local, nc) }) {
                original[index as usize] = source;
            }
        }
        mesh.verts.len() as i32
    }).unwrap_or(INVALID)
}

/// Map target corners to source IDs and require a bijection of directed faces.
/// # Safety
/// The caller supplies 2*nf face sizes, nc concatenated corner IDs, nv mapped
/// point IDs and a separate initialized output of nf (donor, rotation) pairs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_replay_cycles_v1(
    nf: usize, nc: usize, nv: usize, sizes: *const u32, corners: *const u32,
    point_map: *const u32, output: *mut [u32; 2],
) -> i32 {
    if nf == 0 || nf > nc / 6 || nc > 1_000_000 || !(1..=1_000_000).contains(&nv)
        || [sizes, corners, point_map].iter().any(|p| p.is_null() || !p.is_aligned())
        || output.is_null() || !output.is_aligned()
    { return INVALID; }
    catch_unwind(|| {
        let counts = unsafe { slice::from_raw_parts(sizes, 2 * nf) };
        let source_len = counts[..nf].iter().map(|&n| u64::from(n)).sum::<u64>();
        if source_len > nc as u64 { return INVALID; }
        let mut ids = unsafe { slice::from_raw_parts(corners, nc) }.to_vec();
        let mapping = unsafe { slice::from_raw_parts(point_map, nv) };
        for id in &mut ids[source_len as usize..] {
            let Some(&source) = mapping.get(*id as usize) else { return MISMATCH };
            *id = source;
        }
        // DirectedFaceIndex excludes repeated vertices and ambiguous boundaries.
        // Taking each donor once makes a complete match bijective.
        let status = unsafe { mesh::propc_sculta_cycles_v1(nf, nf, nc, sizes, ids.as_ptr(), output) };
        if status != MATCH { return INVALID; }
        if unsafe { slice::from_raw_parts(output, nf) }.iter().any(|row| row[0] == u32::MAX) {
            return MISMATCH;
        }
        MATCH
    }).unwrap_or(INVALID)
}
