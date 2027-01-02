//! Read-only probes in Studio XYZ metres. Primitive IDs refer to the supplied
//! rows, including duplicates. A malformed batch fails before writing results.
use super::{Clearance, RayRange, SurfaceRays};
use crate::bvh4::Bvh4;
use crate::math::{Aabb, Vec3};
use crate::spatial::closest_pts_seg_seg;
use std::mem::MaybeUninit;

type Output = MaybeUninit<[f64; 5]>;

fn xyz(row: &[f64]) -> Vec3 {
    Vec3::new(row[0], row[1], row[2])
}

fn surfaces(geometry: &[f64]) -> Result<SurfaceRays, String> {
    SurfaceRays::new(geometry.chunks_exact(9).map(|row| [xyz(row), xyz(&row[3..]), xyz(&row[6..])]))
}

fn rays(queries: &[f64], geometry: &[f64], out: &mut [Output]) -> bool {
    let Ok(index) = surfaces(geometry) else { return false };
    for (row, result) in queries.chunks_exact(7).zip(out) {
        let range = RayRange::Inclusive { far: row[6] };
        let Ok(hit) = index.first(xyz(row), xyz(&row[3..]), range) else { return false };
        result.write(hit.map_or([-1., 0., 0., 0., 0.], |h| {
            [h.triangle as f64, h.point.x, h.point.y, h.point.z, h.distance]
        }));
    }
    true
}

/// Return thresholds (capacity zero) or a page of directed witnesses.
/// # Safety
/// Left and right contain n and m aligned XYZ triples respectively. Output
/// is disjoint and holds two doubles or capacity rows of six doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_crossings_v1(
    n: usize, left: *const f64, m: usize, right: *const f64,
    depth: f64, skip: usize, capacity: usize, out: *mut f64,
) -> i32 {
    use crate::spatial::{ContactScale, CrossingFilter};
    if n > 3_000_000 || m > 3_000_000 || capacity > 8192
        || left.is_null() || right.is_null() || out.is_null()
        || (capacity > 0 && (n % 3 != 0 || m % 3 != 0))
    {
        return -1;
    }
    let run = || -> Result<i32, String> {
        // SAFETY: lengths and disjointness guaranteed by caller.
        let a = unsafe { std::slice::from_raw_parts(left, n * 3) };
        let b = unsafe { std::slice::from_raw_parts(right, m * 3) };
        let scale = ContactScale::from_points(a.chunks_exact(3).map(xyz), b.chunks_exact(3).map(xyz))?;
        if capacity == 0 {
            unsafe { out.cast::<[f64; 2]>().write([scale.gap, scale.flush]) };
            return Ok(0);
        }
        let filter = CrossingFilter::metres(scale, (depth != -1.).then_some(depth));
        let mut count = 0usize;
        filter.visit(&triangle_rows(a), &triangle_rows(b), 128, 32768, |hit| {
            if count >= skip {
                let row = crossing_row(&hit);
                unsafe { out.cast::<[f64; 6]>().add(count - skip).write(row) };
            }
            count += 1;
            count.saturating_sub(skip) < capacity
        })?;
        Ok(count.saturating_sub(skip) as i32)
    };
    std::panic::catch_unwind(run).ok().and_then(Result::ok).unwrap_or(-1)
}

/// Match crossing rows from two snapshots. Each row packs two triangle
/// indices, the witness XYZ and depth, then six directed corner positions.
/// # Safety
/// Both input buffers hold n and m aligned rows of 24 doubles respectively.
/// The disjoint output holds m signed 32-bit indices (-1 for new crossings).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_match_crossings_v1(
    n: usize, old: *const f64, m: usize, current: *const f64,
    gap: f64, replay: f64, out: *mut i32,
) -> i32 {
    use crate::spatial::CrossingSample;
    if !(1..=4096).contains(&n) || !(1..=4096).contains(&m)
        || old.is_null() || current.is_null() || out.is_null()
        || !gap.is_finite() || !replay.is_finite()
    {
        return 1;
    }
    let run = || -> Result<(), String> {
        let unpack = |src: &[f64]| -> Result<Vec<CrossingSample>, String> {
            src.chunks_exact(24).map(|row| {
                if row[..2].iter().any(|&v| v < 0. || v > u32::MAX as f64 || v.fract() != 0.) {
                    return Err("invalid crossing index".into());
                }
                Ok(CrossingSample {
                    rows: [row[0] as usize, row[1] as usize],
                    point: xyz(&row[2..]),
                    depth: row[5],
                    triangles: std::array::from_fn(|i| std::array::from_fn(|j| xyz(&row[6 + i*9 + j*3..]))),
                })
            }).collect()
        };
        // SAFETY: disjoint buffers as documented above.
        let prior = unpack(unsafe { std::slice::from_raw_parts(old, n*24) })?;
        let next = unpack(unsafe { std::slice::from_raw_parts(current, m*24) })?;
        let matched = CrossingSample::within_gap(&prior, &next, gap, replay)?;
        for (i, index) in matched.into_iter().enumerate() {
            unsafe { out.add(i).write(index.map_or(-1, |j| j as i32)) };
        }
        Ok(())
    };
    if matches!(std::panic::catch_unwind(run), Ok(Ok(()))) { 0 } else { 1 }
}

/// Compare surface snapshots against candidate boxes and report signed overlaps.
/// # Safety
/// Supply n and m triangle rows (9 doubles), one source box and k candidate
/// boxes (6 doubles each), plus disjoint space for k rows of four doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_contact_bounds_v1(
    n: usize, old: *const f64, m: usize, current: *const f64,
    source: *const f64, k: usize, candidates: *const f64, out: *mut f64,
) -> i32 {
    use crate::spatial::ContactBounds;
    if n > 1_000_000 || m > 1_000_000 || !(1..=100_000).contains(&k)
        || old.is_null() || current.is_null() || source.is_null() || candidates.is_null() || out.is_null()
    {
        return 1;
    }
    let run = || -> Result<(), String> {
        let bounds = |r: &[f64]| Aabb { min: xyz(r), max: xyz(&r[3..]) };
        let a = triangle_rows(unsafe { std::slice::from_raw_parts(old, n*9) });
        let b = triangle_rows(unsafe { std::slice::from_raw_parts(current, m*9) });
        let reference = bounds(unsafe { std::slice::from_raw_parts(source, 6) });
        let boxes: Vec<_> = unsafe { std::slice::from_raw_parts(candidates, k*6) }
            .chunks_exact(6).map(bounds).collect();
        let touched = ContactBounds::reached(&a, &b, &boxes)?;
        for (i, candidate) in boxes.into_iter().enumerate() {
            let contact = ContactBounds::between(reference, candidate)?;
            let row = [touched[i] as u8 as f64, contact.overlap, contact.separated as u8 as f64,
                       contact.shallow as u8 as f64];
            unsafe { out.cast::<[f64; 4]>().add(i).write(row) };
        }
        Ok(())
    };
    if matches!(std::panic::catch_unwind(run), Ok(Ok(()))) { 0 } else { 1 }
}

/// # Safety
/// Supply n aligned face sizes, m triangle triples and a disjoint buffer
/// of m owner indices, all u32. Corner addresses refer to one flat stream.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_triangle_owners_v1(
    n: usize, sizes: *const u32, corners: usize, m: usize, triangles: *const u32, out: *mut u32,
) -> i32 {
    if n > 1_000_000 || corners > 6_000_000 || m > 3_000_000
        || sizes.is_null() || triangles.is_null() || out.is_null()
    {
        return 1;
    }
    let run = || -> Result<(), String> {
        let sizes = unsafe { std::slice::from_raw_parts(sizes, n) };
        let triangles = unsafe { std::slice::from_raw_parts(triangles.cast::<[u32; 3]>(), m) };
        for (i, face) in crate::boundary::triangle_owners(sizes, corners, triangles)?.into_iter().enumerate() {
            unsafe { out.add(i).write(face as u32) };
        }
        Ok(())
    };
    if matches!(std::panic::catch_unwind(run), Ok(Ok(()))) { 0 } else { 1 }
}

/// Compare established point correspondences on two complete coordinate sets.
/// # Safety
/// Supply n and m aligned XYZ triples, k pairs of u32 indices and k disjoint output bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_point_agreement_v1(
    n: usize, left: *const f64, m: usize, right: *const f64,
    k: usize, pairs: *const u32, ceiling: f64, out: *mut u8,
) -> i32 {
    use crate::spatial::{ContactScale, PointAgreement};
    if n > 3_000_000 || m > 3_000_000 || k > 3_000_000
        || left.is_null() || right.is_null() || pairs.is_null() || out.is_null()
    {
        return 1;
    }
    let run = || -> Result<(), String> {
        let a: Vec<_> = unsafe { std::slice::from_raw_parts(left, n * 3) }.chunks_exact(3).map(xyz).collect();
        let b: Vec<_> = unsafe { std::slice::from_raw_parts(right, m * 3) }.chunks_exact(3).map(xyz).collect();
        let ids: Vec<_> = unsafe { std::slice::from_raw_parts(pairs, k * 2) }
            .chunks_exact(2).map(|p| [p[0] as usize, p[1] as usize]).collect();
        let result = ContactScale::point_agreement(&a, &b, &ids, ceiling)?;
        for (i, state) in result.into_iter().enumerate() {
            let code = match state {
                PointAgreement::Exact => 0,
                PointAgreement::WithinTolerance => 1,
                PointAgreement::Different => 2,
            };
            unsafe { out.add(i).write(code) };
        }
        Ok(())
    };
    if matches!(std::panic::catch_unwind(run), Ok(Ok(()))) { 0 } else { 1 }
}

/// Refine a bounded approach with cancellation between contact queries.
/// # Safety
/// Provide n and m triangle triples (9 doubles each), a unit outward vector,
/// a live synchronous callback, one output double and capacity x 6 witness doubles.
/// All writable buffers are disjoint from each other and the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_approach_v1(
    n: usize, fixed: *const f64, m: usize, moving: *const f64, outward: *const f64,
    limit: f64, tolerance: f64, cancelled: Option<extern "C" fn() -> i32>,
    travel: *mut f64, capacity: usize, out: *mut f64,
) -> i32 {
    use crate::spatial::{ContactScale, CrossingFilter};
    let Some(cancelled) = cancelled else { return -1 };
    if n > 1_000_000 || m > 1_000_000 || !(1..=4096).contains(&capacity)
        || fixed.is_null() || moving.is_null() || outward.is_null() || travel.is_null() || out.is_null()
    {
        return -1;
    }
    let run = || -> Result<i32, String> {
        let a = unsafe { std::slice::from_raw_parts(fixed, n*9) };
        let b = unsafe { std::slice::from_raw_parts(moving, m*9) };
        let direction = -xyz(unsafe { std::slice::from_raw_parts(outward, 3) });
        let scale = ContactScale::from_points(a.chunks_exact(3).map(xyz), b.chunks_exact(3).map(xyz))?;
        let filter = CrossingFilter::metres(scale, Some(1e-8));
        let Some(result) = filter.approach(&triangle_rows(a), &triangle_rows(b), direction, limit,
                                           tolerance, capacity, || cancelled() != 0)?
        else { return Ok(0) };
        let Some(offset) = result.travel else { return Ok(0) };
        unsafe { travel.write(offset) };
        for (i, hit) in result.witnesses.iter().enumerate() {
            unsafe { out.cast::<[f64; 6]>().add(i).write(crossing_row(hit)) };
        }
        Ok(result.witnesses.len() as i32)
    };
    std::panic::catch_unwind(run).ok().and_then(Result::ok).unwrap_or(-1)
}

fn triangle_rows(src: &[f64]) -> Vec<[Vec3; 3]> {
    src.chunks_exact(9).map(|r| [xyz(r), xyz(&r[3..]), xyz(&r[6..])]).collect()
}

fn crossing_row(hit: &crate::spatial::SurfaceCrossing) -> [f64; 6] {
    let [i, j] = hit.pair;
    let p = hit.point;
    [i as f64, j as f64, p.x, p.y, p.z, hit.depth]
}

/// Fit one mount patch. The synchronous callback checks the same packed
/// triangles the client would store, including any recomputed diagonals.
/// # Safety
/// Supply n aligned XYZ triples, f sizes, k corners, t touched face IDs,
/// 19 doubles (axis, origin, placement rows, approach, travel, tolerance,
/// replay ceiling) and disjoint output for a distance, offset and 64 moves.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_patch_fit_v1(
    n: usize, points: *const f64, f: usize, sizes: *const u32,
    k: usize, corners: *const u32, t: usize, touched: *const u32,
    params: *const f64, test: Option<extern "C" fn(*const f64) -> i32>, out: *mut f64,
) -> i32 {
    use crate::spatial::{FitResult, PatchFit};
    use crate::quad_ring::PointFrame;
    let Some(test) = test else { return -1 };
    if n > 1_000_000 || f > 1_000_000 || k > 6_000_000 || t > 4096
        || points.is_null() || sizes.is_null() || corners.is_null() || touched.is_null()
        || params.is_null() || out.is_null()
    {
        return -1;
    }
    let run = || -> Result<i32, String> {
        let v: Vec<_> = unsafe { std::slice::from_raw_parts(points, n*3) }.chunks_exact(3).map(xyz).collect();
        let sizes = unsafe { std::slice::from_raw_parts(sizes, f) };
        let corners = unsafe { std::slice::from_raw_parts(corners, k) };
        let ids = unsafe { std::slice::from_raw_parts(touched, t) };
        let p = unsafe { std::slice::from_raw_parts(params, 19) };
        let axes = std::array::from_fn(|i| xyz(&p[6+i*3..]).to_array());
        let frame = PointFrame::new(xyz(&p[3..]), axes)?;
        let inward = (p[15] != -1.).then_some(p[15]);
        let result = PatchFit::solve(&v, sizes, corners, ids, xyz(p), inward, p[16], p[17], p[18], 64, |draft| {
            let buffer: Vec<_> = draft.iter().map(|q| q.to_array()).collect();
            match test(buffer.as_ptr().cast()) {
                0 => Ok(false),
                1 => Ok(true),
                _ => Err("trial surface query failed".into()),
            }
        })?;
        match result {
            FitResult::Unavailable => Ok(0),
            FitResult::Blocked(limit) => {
                unsafe { out.write(limit) };
                Ok(-2)
            }
            FitResult::Ready(fit) => {
                unsafe {
                    out.write(fit.distance);
                    out.add(1).cast::<[f64;3]>().write(fit.offset.to_array());
                }
                let delta = frame.local_vector(fit.offset).to_array();
                for (i,&id) in fit.vertices.iter().enumerate() {
                    let row = [frame.local_point(v[id]).to_array(),delta];
                    unsafe { out.add(4).cast::<[[f64;3];2]>().add(i).write(row) };
                }
                Ok(fit.vertices.len() as i32)
            }
        }
    };
    std::panic::catch_unwind(run).ok().and_then(Result::ok).unwrap_or(-1)
}

/// Open clearance rays (0) or placed movements (1). Inputs in metres.
/// # Safety
/// Supply disjoint contiguous buffers of n x 7 and m x 9 readable doubles
/// and n x 6 writable doubles, aligned for f64.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_clearance_v1(
    mode: u32, n: usize, queries: *const f64, m: usize, geometry: *const f64, out: *mut f64,
) -> i32 {
    if mode > 1 || !(1..=100_000).contains(&n) || !(1..=1_000_000).contains(&m)
        || queries.is_null() || geometry.is_null() || out.is_null()
        || !queries.is_aligned() || !geometry.is_aligned() || !out.is_aligned()
    {
        return 1;
    }
    let run = || -> Result<(), String> {
        // SAFETY: The caller guarantees buffer lengths and disjointness.
        let queries = unsafe { std::slice::from_raw_parts(queries, n * 7) };
        let geometry = unsafe { std::slice::from_raw_parts(geometry, m * 9) };
        let out = unsafe { std::slice::from_raw_parts_mut(out.cast::<MaybeUninit<[f64; 6]>>(), n) };
        let index = surfaces(geometry)?;
        for (row, result) in queries.chunks_exact(7).zip(out) {
            let start = xyz(row);
            let d = xyz(&row[3..]);
            let (hit, length) = if mode == 1 {
                (Clearance::METRES.path(&index, start, d)?, d.len())
            } else {
                let far = row[6];
                (Clearance::METRES.ahead(&index, start, d, far)?, far)
            };
            result.write(hit.map_or([-1., 0., 0., 0., length, length], |h| {
                [h.triangle as f64, h.point.x, h.point.y, h.point.z, h.distance, length]
            }));
        }
        Ok(())
    };
    if matches!(std::panic::catch_unwind(run), Ok(Ok(()))) { 0 } else { 1 }
}

/// # Safety
/// Supply n x 3 source coordinates, m x 9 triangle coordinates and a
/// disjoint 6 x 3 output of source row, triangle row and distance in metres.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_axis_limits_v1(
    n: usize, points: *const f64, m: usize, geometry: *const f64, out: *mut f64,
) -> i32 {
    if !(1..=100_000).contains(&n) || !(1..=1_000_000).contains(&m)
        || points.is_null() || geometry.is_null() || out.is_null()
        || !points.is_aligned() || !geometry.is_aligned() || !out.is_aligned()
    {
        return 1;
    }
    let run = || -> Result<(), String> {
        // SAFETY: Caller supplies the sizes and disjoint regions above.
        let points = unsafe { std::slice::from_raw_parts(points, n * 3) };
        let geometry = unsafe { std::slice::from_raw_parts(geometry, m * 9) };
        let sources: Vec<_> = points.chunks_exact(3).map(xyz).collect();
        let hits = Clearance::METRES.axis_limits(&surfaces(geometry)?, &sources, 0.25)?;
        let rows = hits.map(|hit| hit.map_or([-1., -1., 0.], |(i,h)| {
            [i as f64, h.triangle as f64, h.distance]
        }));
        // SAFETY: The caller guarantees space and alignment for 18 doubles.
        unsafe { out.cast::<[[f64; 3]; 6]>().write(rows) };
        Ok(())
    };
    if matches!(std::panic::catch_unwind(run), Ok(Ok(()))) { 0 } else { 1 }
}

fn edges(queries: &[f64], geometry: &[f64], out: &mut [Output]) -> bool {
    let mut segments = Vec::with_capacity(geometry.len() / 6);
    for row in geometry.chunks_exact(6) {
        let (a, b) = (xyz(row), xyz(&row[3..]));
        // closest_pts_seg_seg treats segments this short as their first endpoint.
        if (b - a).len_sq() <= 1e-14 {
            return false;
        }
        segments.push((a, b));
    }
    let tree = Bvh4::build(
        segments.len(),
        |i| {
            let (a, b) = segments[i];
            Aabb {
                min: a.min(b),
                max: a.max(b),
            }
        },
        |i| segments[i].0 + segments[i].1,
    );
    for (row, result) in queries.chunks_exact(3).zip(out) {
        let p = xyz(row);
        let query = Aabb { min: p, max: p };
        let mut best = f64::INFINITY;
        let mut id = u32::MAX;
        let mut point = p;
        tree.traverse_closest(&query, &mut best, true, |ids, limit| {
            for &i in ids {
                let (a, b) = segments[i as usize];
                let (_, q) = closest_pts_seg_seg(p, p, a, b);
                let d2 = (p - q).len_sq();
                if d2 < *limit || (d2 == *limit && i < id) {
                    *limit = d2;
                    id = i;
                    point = q;
                }
            }
            false // Even at zero, another leaf may contain a lower ID.
        });
        result.write([id as f64, point.x, point.y, point.z, best.sqrt()]);
    }
    true
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_analysis_v1() -> u32 {
    1
}

// Random Value uses one vector per repeat iteration, ID zero, shared by all
// corners. The three-word lookup3 finalizer preserves the source sample order.
fn random_component(iteration: u32, axis: u32) -> f32 {
    let seed = 0xdeadbeef_u32 + 25;
    final_mix(seed + iteration, seed, seed + axis) as f32 / u32::MAX as f32
}

fn final_mix(mut a: u32, mut b: u32, mut c: u32) -> u32 {
    let mix = |x: u32, y: u32, r| (x ^ y).wrapping_sub(y.rotate_left(r));
    c = mix(c, b, 14);
    a = mix(a, c, 11);
    b = mix(b, a, 25);
    c = mix(c, b, 16);
    a = mix(a, c, 4);
    b = mix(b, a, 14);
    mix(c, b, 24)
}

// The reviewed layout.scatter grid has two half-unit triangles, density
// 9000, full selection and factor 1. Its seed and survivor order feed SampleIndex.
fn scatter_unit(seed: u32, spacing: f32) -> Vec<[f32; 2]> {
    use std::collections::BTreeMap;

    let mut points = Vec::with_capacity(9000);
    let mut removed = Vec::with_capacity(9000);
    let mut cells: BTreeMap<(i32, i32), Vec<[f32; 2]>> = BTreeMap::new();
    let cell = |v: f32| (v / (spacing * 2.)).floor() as i32;
    for triangle in 0..2 {
        let base = 0xdeadbeef_u32 + 21;
        let key = final_mix(
            base + triangle,
            base.wrapping_add(seed.wrapping_mul(5383843)),
            base,
        );
        let mut state = (u64::from(key) << 16) | 0x330e;
        let mut draw = || {
            state = state.wrapping_mul(0x5deece66d).wrapping_add(11) & 0xffffffffffff;
            (state >> 17) as f32 / 2147483648.
        };
        draw(); // One count draw is consumed even for integral density.
        for _ in 0..4500 {
            let (mut a, mut b) = (draw(), draw());
            if a + b > 1. {
                a = 1. - a;
                b = 1. - b;
            }
            let c = 1. - a - b;
            // Triangles (0,1,2), (0,2,3) in CCW order from (-.5,-.5).
            let p = if triangle == 0 {
                [-0.5 * a + 0.5 * b + 0.5 * c, -0.5 * a - 0.5 * b + 0.5 * c]
            } else {
                [-0.5 * a + 0.5 * b - 0.5 * c, -0.5 * a + 0.5 * b + 0.5 * c]
            };
            let (x, y) = (cell(p[0]), cell(p[1]));
            let near = (x - 1..=x + 1).any(|i| {
                (y - 1..=y + 1).any(|j| {
                    cells.get(&(i, j)).is_some_and(|group| {
                        group.iter().any(|q| {
                            let dx = p[0] - q[0];
                            let dy = p[1] - q[1];
                            dx * dx + dy * dy <= spacing * spacing
                        })
                    })
                })
            });
            // Density rejection happens after spatial elimination.
            if !near {
                cells.entry((x, y)).or_default().push(p);
            }
            let h = 0xdeadbeef_u32 + 25;
            let density = final_mix(
                h.wrapping_add(a.to_bits()),
                h.wrapping_add(b.to_bits()),
                h.wrapping_add(c.to_bits()),
            ) as f32
                / u32::MAX as f32;
            removed.push(near || density > a + b + c);
            points.push(p);
        }
    }
    for i in (0..points.len()).rev() {
        if removed[i] {
            points.swap_remove(i);
        }
    }
    points
}

/// # Safety
/// Output must hold capacity writable XY pairs. Returns zero on invalid input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_scatter_unit_v1(
    seed: u32,
    spacing: f32,
    out: *mut f32,
    capacity: usize,
) -> usize {
    if seed > 9999
        || !(0.00001..=1000000.).contains(&spacing)
        || out.is_null()
        || !out.is_aligned()
        || capacity != 9000
    {
        return 0;
    }
    let Ok(points) = std::panic::catch_unwind(|| scatter_unit(seed, spacing)) else {
        return 0;
    };
    // SAFETY: The caller guarantees space for all 9000 candidates.
    unsafe { std::ptr::copy_nonoverlapping(points.as_ptr(), out.cast(), points.len()) };
    points.len()
}

fn hemisphere(iteration: u32) -> [f32; 3] {
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};
    let a = random_component(iteration, 0) * 2. - 1.;
    let b = random_component(iteration, 1) * 2. - 1.;
    let (r, phi) = if a * a > b * b {
        (a, FRAC_PI_4 * (b / a))
    } else if b != 0. {
        (b, FRAC_PI_2 - FRAC_PI_4 * (a / b))
    } else {
        return [0., 0., 1.];
    };
    let (x, y) = (r * phi.cos(), r * phi.sin());
    [x, y, (1. - (x * x + y * y)).max(0.).sqrt()]
}

fn corner_ao(queries: &[f64], geometry: &[f64], out: &mut [Output]) -> bool {
    let samples = queries[7] as usize;
    let distance = queries[6];
    if !(1..=64).contains(&samples)
        || !(0.0..=10.).contains(&distance)
        || out.len() * samples > 100_000
        || out.len() * samples > 16_000_000 / (geometry.len() / 9)
    {
        return false;
    }
    let disk: Vec<_> = (0..samples as u32).map(hemisphere).collect();
    let mut batch = Vec::with_capacity(7 * out.len() * samples);
    for row in queries.chunks_exact(8) {
        if row[6] != distance || row[7] != samples as f64 {
            return false;
        }
        let n = xyz(&row[3..]);
        if (n.len() - 1.).abs() > 1e-5 {
            return false;
        }
        let tangent = if n.x == n.y && n.x == n.z {
            Vec3::new(n.z - n.y, n.x + n.z, -n.y - n.x)
        } else {
            Vec3::new(n.z - n.y, n.x - n.z, n.y - n.x)
        }
        .normalized();
        let bitangent = n.cross(tangent);
        let lift = |p: f64, v: f64| f64::from(p as f32 + v as f32 * 1e-4);
        let origin = [lift(row[0], n.x), lift(row[1], n.y), lift(row[2], n.z)];
        for &[x, y, z] in &disk {
            let dir =
                |u: f64, v: f64, w: f64| f64::from(x * u as f32 + y * v as f32 + z * w as f32);
            batch.extend(origin);
            batch.extend([
                dir(tangent.x, bitangent.x, n.x),
                dir(tangent.y, bitangent.y, n.y),
                dir(tangent.z, bitangent.z, n.z),
                distance,
            ]);
        }
    }
    let mut hits = vec![Output::uninit(); batch.len() / 7];
    if !rays(&batch, geometry, &mut hits) {
        return false;
    }
    for (group, result) in hits.chunks_exact(samples).zip(out) {
        // SAFETY: rays writes every result before returning true.
        let open = group
            .iter()
            .filter(|hit| unsafe { hit.assume_init_ref()[0] < 0. })
            .count();
        result.write([
            f64::from(open as f32 / samples as f32),
            open as f64,
            0.,
            0.,
            0.,
        ]);
    }
    true
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_corner_ao_v1() -> u32 {
    1
}

/// Mode 0 casts [origin, direction, max distance] against triangles. Mode 1
/// projects points onto finite edges. Mode 2 takes Layout [point, face normal,
/// distance, samples] and returns [visibility, unoccluded count, 0, 0, 0].
/// Coordinates must fit the BVH's f32 bounds.
/// Returns zero on success, nonzero for invalid input or degenerate primitives.
///
/// # Safety
/// Supply contiguous f64 buffers of n×7 and m×9 values (mode 0) or n×3 and
/// m×6 (mode 1) or n×8 and m×9 (mode 2), and a disjoint writable n×5 buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_probe_v1(
    mode: u32,
    n: usize,
    queries: *const f64,
    m: usize,
    geometry: *const f64,
    out: *mut f64,
) -> i32 {
    if mode > 2
        || !(1..=100_000).contains(&n)
        || !(1..=100_000).contains(&m)
        || n > 16_000_000 / m
        || queries.is_null()
        || geometry.is_null()
        || out.is_null()
        || !queries.is_aligned()
        || !geometry.is_aligned()
        || !out.is_aligned()
    {
        return 1;
    }
    let (width, stride) = match mode {
        0 => (7, 9),
        1 => (3, 6),
        _ => (8, 9),
    };
    let ok = std::panic::catch_unwind(|| {
        // SAFETY: The caller guarantees the corresponding lengths and lifetimes.
        let queries = unsafe { std::slice::from_raw_parts(queries, n * width) };
        // SAFETY: The geometry buffer is readable for this mode and count.
        let geometry = unsafe { std::slice::from_raw_parts(geometry, m * stride) };
        let bounded = |v: &f64| v.abs() <= f32::MAX as f64;
        if !geometry.iter().all(bounded)
            || !queries.chunks_exact(width).all(|row| {
                row[..3].iter().all(bounded)
                    && (mode == 1
                        || (row[3..].iter().all(|v| v.is_finite())
                            && row[3..6].iter().any(|&v| v != 0.0)
                            && (0.0..=f32::MAX as f64).contains(&row[6])))
            })
        {
            return false;
        }
        // SAFETY: Exclusive output rows, permitted to be uninitialized on entry.
        let out = unsafe { std::slice::from_raw_parts_mut(out.cast::<Output>(), n) };
        match mode {
            0 => rays(queries, geometry, out),
            1 => edges(queries, geometry, out),
            _ => corner_ao(queries, geometry, out),
        }
    });
    if matches!(ok, Ok(true)) {
        0
    } else {
        1
    }
}

/// # Safety
/// Supply n x 3 ordered face corners and m x 9 obstacle coordinates in metres.
/// Output is a separate array of nine doubles. Pass n,n for no picked edge.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_face_view_v1(
    n: usize,
    ring: *const f64,
    a: usize,
    b: usize,
    m: usize,
    geometry: *const f64,
    out: *mut f64,
) -> i32 {
    if !(3..=100_000).contains(&n)
        || !(1..=1_000_000).contains(&m)
        || ring.is_null()
        || geometry.is_null()
        || out.is_null()
        || !ring.is_aligned()
        || !geometry.is_aligned()
        || !out.is_aligned()
    {
        return 1;
    }
    let run = || -> Result<(), String> {
        // SAFETY: Sizes, alignment and separation are the caller's contract.
        let points = unsafe { std::slice::from_raw_parts(ring, n * 3) }
            .chunks_exact(3)
            .map(xyz)
            .collect::<Vec<_>>();
        let scene = surfaces(unsafe { std::slice::from_raw_parts(geometry, m * 9) })?;
        let edge = ([a, b] != [n, n]).then_some([a, b]);
        let view = crate::spatial::FaceView::plan(&points, edge, &scene)?;
        let [x, y, z] = (view.target * 1000.).to_array();
        let [u, v, w] = (view.eye * 1000.).to_array();
        // SAFETY: Caller provides nine writable doubles.
        unsafe {
            out.cast::<[f64; 9]>().write([
                x,
                y,
                z,
                u,
                v,
                w,
                view.fov.to_degrees(),
                view.near * 1000.,
                u8::from(view.isolate) as f64,
            ])
        };
        Ok(())
    };
    if matches!(std::panic::catch_unwind(run), Ok(Ok(()))) {
        0
    } else {
        1
    }
}
