//! Narrow ABI over Sculta's existing triangle BVH. All distances are surface
//! distances, even for nested solids. Sculta owns the surface and contact predicates.
use super::{Aabb, FastTri, IndexChange, TriangleQuery as Target, Vec3};

type Point = [f64; 3];

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

static TARGETS: Mutex<VecDeque<Arc<Target>>> = Mutex::new(VecDeque::new());
static BUILDS: AtomicU64 = AtomicU64::new(0);
static HITS: AtomicU64 = AtomicU64::new(0);
static REFITS: AtomicU64 = AtomicU64::new(0);

static PARTIAL: AtomicU64 = AtomicU64::new(0);
static REUSED_TRIANGLES: AtomicU64 = AtomicU64::new(0);

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_bvh_count(kind: u32) -> u64 {
    match kind {
        0 => BUILDS.load(Relaxed),
        1 => HITS.load(Relaxed),
        2 => REFITS.load(Relaxed),
        3 => PARTIAL.load(Relaxed),
        4 => REUSED_TRIANGLES.load(Relaxed),
        _ => 0,
    }
}

fn target_index(rows: &[[Point; 3]]) -> Option<Arc<Target>> {
    const LIMIT: usize = 65_536;
    let candidates: Vec<_> = TARGETS
        .lock()
        .ok()?
        .iter()
        .filter(|t| t.tris.len() == rows.len())
        .cloned()
        .collect();
    let identical = |(tri, row): (&FastTri, &[Point; 3])| {
        tri.v
            .iter()
            .zip(row)
            .all(|(v, p)| v.to_array().map(f64::to_bits) == p.map(f64::to_bits))
    };
    for target in &candidates {
        let mut pairs = target.tris.iter().zip(rows);
        if pairs.next_back().is_some_and(identical) && pairs.all(identical) {
            HITS.fetch_add(1, Relaxed);
            return Some(target.clone());
        }
    }
    let previous: Vec<_> = candidates.iter().map(Arc::as_ref).collect();
    let (index, change) = Target::build(rows.iter().map(|r| r.map(Vec3::from_array)), &previous)?;
    match change {
        IndexChange::Rebuilt => BUILDS.fetch_add(1, Relaxed),
        IndexChange::Refit => REFITS.fetch_add(1, Relaxed),
        IndexChange::Partial(count) => {
            REUSED_TRIANGLES.fetch_add(count as u64, Relaxed);
            PARTIAL.fetch_add(1, Relaxed)
        }
    };
    let result = Arc::new(index);
    // A single large target may occupy the cache alone, so successive
    // source chunks can reuse its tree up to the existing ABI limit.
    let mut cache = TARGETS.lock().ok()?;
    cache.push_front(result.clone());
    while cache.len() > 8
        || (cache.len() > 1 && cache.iter().map(|t| t.tris.len()).sum::<usize>() > LIMIT)
    {
        cache.pop_back();
    }
    Some(result)
}

/// # Safety
/// Caller supplies contiguous, aligned finite f64 XYZ arrays. For mode 0
/// input is n triangles and output is two points. For mode 1 input and
/// output each contain n points. Target is m triangles. Output is exclusive.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_spatial_v1(
    mode: u32,
    n: usize,
    input: *const Point,
    m: usize,
    target: *const [Point; 3],
    output: *mut Point,
) -> i32 {
    unsafe { spatial(mode, n, input, m, target, output, std::ptr::null_mut()) }
}

/// # Safety
/// Same buffers as spatial_v1 mode 1 and n exclusive source row indices.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_project_rows_v1(
    n: usize, input: *const Point, m: usize, target: *const [Point; 3],
    output: *mut Point, rows: *mut u32,
) -> i32 {
    if rows.is_null() { return 0; }
    unsafe { spatial(1, n, input, m, target, output, rows) }
}

unsafe fn spatial(
    mode: u32, n: usize, input: *const Point, m: usize, target: *const [Point; 3],
    output: *mut Point, rows: *mut u32,
) -> i32 {
    if mode > 1
        || n == 0
        || m == 0
        || n > 100_000
        || m > 100_000
        || n * m > 16_000_000
        || input.is_null()
        || target.is_null()
        || output.is_null()
    {
        return 0;
    }
    std::panic::catch_unwind(|| {
        let target = target_index(unsafe { std::slice::from_raw_parts(target, m) })?;
        if mode == 1 {
            let points = unsafe { std::slice::from_raw_parts(input, n) };
            let result = unsafe { std::slice::from_raw_parts_mut(output, n) };
            for (i, (&point, out)) in points.iter().zip(result).enumerate() {
                let (id, hit) = target.project(Vec3::from_array(point))?;
                *out = hit.to_array();
                if !rows.is_null() {
                    unsafe { rows.add(i).write(id as u32) };
                }
            }
        } else {
            let a: &[[Point; 3]] = unsafe { std::slice::from_raw_parts(input.cast(), n) };
            let [p, q] = target.witnesses(a.iter().map(|r| r.map(Vec3::from_array)))?;
            unsafe {
                output.write(p.to_array());
                output.add(1).write(q.to_array());
            }
        }
        Some(1)
    })
    .ok()
    .flatten()
    .unwrap_or(0)
}

/// Nearest vertex indices and squared distances. Keep the first equal target.
/// Safety: caller owns contiguous, non-overlapping arrays of the declared lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_vertices_v1(
    n: usize,
    input: *const Point,
    m: usize,
    targets: *const Point,
    indices: *mut usize,
    squared: *mut f64,
) -> i32 {
    if n == 0
        || m == 0
        || n > 100_000
        || m > 100_000
        || n > 16_000_000 / m
        || input.is_null()
        || targets.is_null()
        || indices.is_null()
        || squared.is_null()
    {
        return 0;
    }
    std::panic::catch_unwind(|| {
        let xyz = |rows: &[Point]| rows.iter().copied().map(Vec3::from_array).collect::<Vec<_>>();
        let source = xyz(unsafe { std::slice::from_raw_parts(input, n) });
        let other = xyz(unsafe { std::slice::from_raw_parts(targets, m) });
        let Ok(rows) = super::nearest_points(&source, &other) else { return 0 };
        for (i,(id,d)) in rows.into_iter().enumerate() {
            unsafe {
                indices.add(i).write(id);
                squared.add(i).write(d);
            }
        }
        1
    }).unwrap_or(0)
}

/// # Safety
/// Caller provides n contiguous pairs of XYZ triples, plus n x 5 writable
/// doubles (mode 0) or one row (1 nearest, 2 farthest). Return the selected pair or -1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_witness_gap_v1(
    mode: u32, n: usize, input: *const [Point; 2], tolerance: f64, out: *mut [f64; 5],
) -> i32 {
    use super::WitnessGap;
    if mode > 2 || !(1..=100_000).contains(&n) || input.is_null() || out.is_null() {
        return -1;
    }
    let run = || -> Result<i32, String> {
        let input = unsafe { std::slice::from_raw_parts(input,n) };
        let row = |g: WitnessGap| [g.distance, g.delta.x, g.delta.y, g.delta.z, g.within as u8 as f64];
        if mode != 0 {
            let pairs: Vec<_> = input.iter().map(|r| r.map(Vec3::from_array)).collect();
            let (id, gap) = if mode == 1 {
                WitnessGap::closest(&pairs, tolerance)?
            } else {
                WitnessGap::farthest(&pairs, tolerance)?
            };
            unsafe { out.write(row(gap)) };
            return Ok(id as i32);
        }
        for (i, pair) in input.iter().enumerate() {
            let [a,b] = pair.map(Vec3::from_array);
            let gap = WitnessGap::measure(a,b,tolerance)?;
            unsafe { out.add(i).write(row(gap)) };
        }
        Ok(0)
    };
    std::panic::catch_unwind(run).ok().and_then(Result::ok).unwrap_or(-1)
}

/// # Safety
/// For bounds (mode 0), each input row holds two min/max triples and
/// output holds the squared and linear gaps. For descriptors (mode 1),
/// the inputs are two centre/extent pairs followed by uncertainty and
/// scale floor. Output contains eight doubles per row.
/// Mode 2 takes a radius and n+1 min/max boxes (first is the reference).
/// Output is n triples of source index, squared gap, and radius membership.
/// Mode 3 uses mode 1 inputs. Its ten outputs round gap and midpoint and
/// append near and contact flags derived from the unrounded measurements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_box_gaps_v1(
    mode: u32, n: usize, input: *const f64, out: *mut f64,
) -> i32 {
    if mode > 3 || !(1..=100_000).contains(&n) || input.is_null() || out.is_null() {
        return 0;
    }
    let run = || -> Result<(), String> {
        if mode == 2 {
            let input = unsafe { std::slice::from_raw_parts(input, 7 + 6*n) };
            let mut boxes = input[1..].chunks_exact(6).map(|p| Aabb {
                min: Vec3::new(p[0],p[1],p[2]),
                max: Vec3::new(p[3],p[4],p[5]),
            });
            let source = boxes.next().ok_or("missing source box")?;
            let rows = super::rank_box_gaps(source, boxes, input[0])?;
            for (i,(index,gap,near)) in rows.into_iter().enumerate() {
                unsafe { out.cast::<[f64;3]>().add(i).write([index as f64, gap, u8::from(near) as f64]) };
            }
            return Ok(());
        }
        let width = if mode == 0 { 12 } else { 14 };
        let values = unsafe { std::slice::from_raw_parts(input, n*width) };
        let point = |p:&[f64]| Vec3::new(p[0],p[1],p[2]);
        for (i,p) in values.chunks_exact(width).enumerate() {
            let (a,b,c,d) = (point(p),point(&p[3..]),point(&p[6..]),point(&p[9..]));
            if mode == 0 {
                let gaps = super::box_gap(Aabb{min:a,max:b}, Aabb{min:c,max:d})?;
                unsafe { out.cast::<[f64;2]>().add(i).write(gaps) };
            } else {
                let r = super::BoxAlignment::measure([a,c],[b,d],p[12],p[13])?;
                let [first, second] = r.slender_pair(0.35,0.25,0.4);
                let row = [r.gap,r.relative_gap,r.relative_distance,r.axis as f64,r.midpoint,
                           r.aligned(0.18,0.12,0.05) as u8 as f64,
                           first as u8 as f64,second as u8 as f64];
                if mode == 3 {
                    let (near, contact, gap, midpoint) = r.proximity_report(0.35, 3)?;
                    let mut report = [0.; 10];
                    report[..8].copy_from_slice(&row);
                    report[0] = gap;
                    report[4] = midpoint;
                    report[8] = u8::from(near) as f64;
                    report[9] = u8::from(contact) as f64;
                    unsafe { out.cast::<[f64;10]>().add(i).write(report) };
                } else {
                    unsafe { out.cast::<[f64;8]>().add(i).write(row) };
                }
            }
        }
        Ok(())
    };
    if matches!(std::panic::catch_unwind(run), Ok(Ok(()))) { 1 } else { 0 }
}

/// # Safety
/// Both pointers refer to the declared nonempty contiguous XYZ triangle arrays.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_inside_v1(
    n: usize, inner: *const [Point; 3], m: usize, outer: *const [Point; 3], margin: f64,
) -> i32 {
    if n == 0 || m == 0 || n > 100_000 || m > 100_000 || inner.is_null() || outer.is_null() {
        return -1;
    }
    std::panic::catch_unwind(|| {
        let surface = target_index(unsafe { std::slice::from_raw_parts(outer, m) })?;
        let rows = unsafe { std::slice::from_raw_parts(inner, n) };
        let hit = surface.containment_candidate(rows.iter().map(|r| r.map(Vec3::from_array)), margin)?;
        Some(i32::from(hit))
    }).ok().flatten().unwrap_or(-1)
}

/// # Safety
/// Caller provides n input XYZ rows and 16 exclusive output doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_envelope_v1(
    n: usize, points: *const Point, out: *mut f64,
) -> i32 {
    if n == 0 || n > isize::MAX as usize / std::mem::size_of::<Point>() || points.is_null() || out.is_null() {
        return 0;
    }
    std::panic::catch_unwind(|| {
        let rows = unsafe { std::slice::from_raw_parts(points, n) };
        let row = super::Envelope::measure(rows.iter().copied().map(Vec3::from_array)).ok()?;
        let result = unsafe { std::slice::from_raw_parts_mut(out, 16) };
        for (buf, v) in result.chunks_exact_mut(3).zip([row.bounds.min, row.bounds.max, row.center, row.size]) {
            buf.copy_from_slice(&v.to_array());
        }
        result[12..].copy_from_slice(&[row.longest, row.shortest, row.volume, row.is_point as u8 as f64]);
        Some(1)
    }).ok().flatten().unwrap_or(0)
}

/// # Safety
/// Caller provides n XYZ positions, m triangles, a reference center and
/// a distinct writable row of 12 doubles. Return 0 for a non-panel, 1 for
/// incomplete coverage and 2 for a full, continuous central section.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_panel_section_v1(
    n: usize, points: *const Point, m: usize, triangles: *const [Point; 3],
    reference: *const Point, out: *mut [f64; 12],
) -> i32 {
    if !(3..=1_000_000).contains(&n) || m > 4_000_000
        || points.is_null() || triangles.is_null() || reference.is_null() || out.is_null()
        || !points.is_aligned() || !triangles.is_aligned() || !reference.is_aligned() || !out.is_aligned()
    {
        return -1;
    }
    let run = || -> Result<i32, String> {
        let vertices = unsafe { std::slice::from_raw_parts(points, n) };
        let reference = Vec3::from_array(unsafe { *reference });
        let limits = crate::face_fit::SectionLimits {
            min_width: 1e-8, max_thickness_ratio: 0.35, min_aspect: 0.22,
            coverage: 0.8, max_step_ratio: 0.18,
        };
        let surface = unsafe { std::slice::from_raw_parts(triangles, m) };
        let facets = surface.iter().map(|t| t.map(Vec3::from_array));
        let Some(section) = limits.axis_section(vertices, facets, reference, 9)? else {
            return Ok(0);
        };
        let mut row = [0.; 12];
        row[..3].copy_from_slice(&section.normal.to_array());
        row[3..8].copy_from_slice(&[section.depth as f64, section.outward[section.depth] as u8 as f64,
            section.along as f64, section.outward[section.along] as u8 as f64, section.span]);
        let status = if let Some((values, peak)) = section.relief {
            row[8..].copy_from_slice(&[values[4], values[2], values[6], peak]);
            2
        } else { 1 };
        unsafe { out.write(row) };
        Ok(status)
    };
    std::panic::catch_unwind(run).ok().and_then(Result::ok).unwrap_or(-1)
}

/// # Safety
/// Caller supplies n positions, m ordered triangles, one reference and a
/// disjoint output row for direction, span and seven chord offsets.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_principal_section_v1(
    n: usize, points: *const Point, m: usize, triangles: *const [Point; 3],
    reference: *const Point, out: *mut [f64; 11],
) -> i32 {
    if !(3..=1_000_000).contains(&n) || m > 4_000_000
        || points.is_null() || triangles.is_null() || reference.is_null() || out.is_null()
        || !points.is_aligned() || !triangles.is_aligned() || !reference.is_aligned() || !out.is_aligned()
    {
        return -1;
    }
    let run = || -> Result<i32, String> {
        let vertices = unsafe { std::slice::from_raw_parts(points, n) };
        let surface = unsafe { std::slice::from_raw_parts(triangles, m) };
        let origin = Vec3::from_array(unsafe { *reference });
        let result = crate::face_fit::PrincipalSection::measure(
            vertices, surface.iter().map(|t| t.map(Vec3::from_array)), origin, 0.82, 1e-6, 7,
        )?;
        let Some(section) = result else { return Ok(0) };
        let mut row = [0.; 11];
        row[..3].copy_from_slice(&section.direction.to_array());
        row[3] = section.span;
        row[4..].copy_from_slice(&section.heights);
        unsafe { out.write(row) };
        Ok(1)
    };
    std::panic::catch_unwind(run).ok().and_then(Result::ok).unwrap_or(-1)
}

/// # Safety
/// Caller provides n triangles, a center and two transverse unit tangents
/// in frame[0..3], and two disjoint rows of count + 1 writable doubles.
/// Each row starts with the center distance. NaN marks a missing ray.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_section_profiles_v1(
    n: usize, triangles: *const [Point; 3], axis: u32, positive: u32,
    frame: *const [Point; 3], span: f64, count: usize, out: *mut f64,
) -> i32 {
    if n > isize::MAX as usize / std::mem::size_of::<[Point; 3]>()
        || axis > 2 || positive > 1 || !(3..=65535).contains(&count)
        || triangles.is_null() || frame.is_null() || out.is_null()
        || !triangles.is_aligned() || !frame.is_aligned() || !out.is_aligned()
    {
        return -1;
    }
    let run = || -> Result<i32, String> {
        let surface = unsafe { std::slice::from_raw_parts(triangles, n) };
        let index = crate::features::SurfaceRays::sections(surface.iter().map(|t| t.map(Vec3::from_array)))?;
        let [center, u, v] = unsafe { *frame }.map(Vec3::from_array);
        let trace = |basis| index.section_profile(axis as usize, positive != 0, center, basis, span, count);
        let (Some(a), Some(b)) = (trace(u)?, trace(v)?) else { return Ok(0) };
        let rows = unsafe { std::slice::from_raw_parts_mut(out, 2 * (count + 1)) };
        for (row, profile) in rows.chunks_exact_mut(count + 1).zip([a, b]) {
            row[0] = profile.distance;
            for (slot, offset) in row[1..].iter_mut().zip(profile.offsets) {
                *slot = offset.unwrap_or(f64::NAN);
            }
        }
        Ok(1)
    };
    std::panic::catch_unwind(run).ok().and_then(Result::ok).unwrap_or(-1)
}

/// # Safety
/// Caller supplies n triangle rows, m transverse pairs, optional m starts
/// and disjoint output storage for m heights and m triangle row IDs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_sections_v1(
    n: usize, triangles: *const [Point; 3], axis: u32, positive: u32,
    m: usize, probes: *const [f64; 2], starts: *const f64, clearance: f64,
    heights: *mut f64, owners: *mut i64,
) -> i32 {
    if n > isize::MAX as usize / std::mem::size_of::<[Point;3]>()
        || m > isize::MAX as usize / std::mem::size_of::<[f64;2]>()
        || axis > 2 || positive > 1 || triangles.is_null() || probes.is_null()
        || heights.is_null() || owners.is_null()
    {
        return 0;
    }
    let run = || -> Result<(), String> {
        let surface = unsafe { std::slice::from_raw_parts(triangles, n) };
        let index = crate::features::SurfaceRays::sections(surface.iter().map(|t| t.map(Vec3::from_array)))?;
        for i in 0..m {
            let xy = unsafe { *probes.add(i) };
            let start = (!starts.is_null()).then(|| unsafe { *starts.add(i) });
            let hit = if start.is_some_and(f64::is_nan) {
                None
            } else {
                index.section(axis as usize, xy, positive != 0, start, clearance)?
            };
            let (z, id) = hit.map_or((f64::NAN, -1), |h| (h.point.to_array()[axis as usize], h.triangle as i64));
            unsafe {
                heights.add(i).write(z);
                owners.add(i).write(id);
            }
        }
        Ok(())
    };
    i32::from(matches!(std::panic::catch_unwind(run), Ok(Ok(()))))
}

/// # Safety
/// Caller provides n and m triangle rows, separate space for four summary
/// doubles and 36 sample rows of ten doubles each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_panel_gaps_v1(
    n: usize, panel: *const [Point; 3], m: usize, rim: *const [Point; 3],
    summary: *mut f64, samples: *mut [f64; 10],
) -> i32 {
    if n.max(m) > isize::MAX as usize / std::mem::size_of::<[Point;3]>()
        || panel.is_null() || rim.is_null() || summary.is_null() || samples.is_null()
    {
        return 0;
    }
    let run = || -> Result<(), String> {
        let index = |rows: &[[Point; 3]]| {
            crate::features::SurfaceRays::sections(rows.iter().map(|t| t.map(Vec3::from_array)))
        };
        let face = index(unsafe { std::slice::from_raw_parts(panel, n) })?;
        let surround = index(unsafe { std::slice::from_raw_parts(rim, m) })?;
        let gaps = face.panel_gaps(&surround, 9, 0.1, 0.45)?;
        let out = unsafe { std::slice::from_raw_parts_mut(summary, 4) };
        out.copy_from_slice(&[gaps.min, gaps.max, gaps.spread, gaps.widest as f64]);
        let rows = unsafe { std::slice::from_raw_parts_mut(samples, 36) };
        for (row, s) in rows.iter_mut().zip(gaps.samples) {
            let [x,y,z] = s.midpoint.to_array();
            *row = [s.axis as f64, s.positive as u8 as f64, s.edge.triangle as f64, s.lip.triangle as f64,
                    s.edge.point.to_array()[s.axis], s.lip.point.to_array()[s.axis], s.gap, x,y,z];
        }
        Ok(())
    };
    match std::panic::catch_unwind(run) {
        Ok(Ok(())) => 1,
        Ok(Err(reason)) if reason == "no clear panel plane" => -1,
        Ok(Err(reason)) if reason == "incomplete panel surround" => -2,
        Ok(Err(reason)) if reason == "missing panel section" => -3,
        _ => 0,
    }
}

/// # Safety
/// Caller provides n XYZ ring vertices or n XYZ triangles in outline mode,
/// m target triangles, four summary doubles and capacity rows of five doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_boundary_distances_v1(
    outline: u32, n: usize, source: *const Point, m: usize, target: *const [Point; 3],
    capacity: usize, summary: *mut f64, samples: *mut [f64;5],
) -> i32 {
    if n.max(m) > isize::MAX as usize / std::mem::size_of::<[Point;3]>()
        || source.is_null() || target.is_null() || summary.is_null() || samples.is_null()
        || outline > 1 || capacity > 1024
    {
        return 0;
    }
    let run = || -> Result<i32, String> {
        let q = target_index(unsafe { std::slice::from_raw_parts(target, m) })
            .ok_or("invalid target")?;
        let measure = if outline == 1 {
            let triangles = unsafe { std::slice::from_raw_parts(source.cast::<[Point;3]>(), n) };
            let rows: Vec<_> = triangles.iter().map(|t| t.map(Vec3::from_array)).collect();
            let Some(result) = q.outline_clearance(&rows, 9, 1e-10)? else {return Ok(2)};
            result
        } else {
            let ring = unsafe { std::slice::from_raw_parts(source, n) };
            let points: Vec<_> = ring.iter().copied().map(Vec3::from_array).collect();
            q.ring_clearance(&points, 0.025, capacity)?
        };
        let count = measure.samples.len();
        if count > capacity {return Ok(-1);}
        let out = unsafe { std::slice::from_raw_parts_mut(summary, 4) };
        out.copy_from_slice(&[measure.min, measure.max, measure.spread, count as f64]);
        let rows = unsafe { std::slice::from_raw_parts_mut(samples, count) };
        for (row, s) in rows.iter_mut().zip(measure.samples) {
            let [x,y,z] = s.point.to_array();
            *row = [x,y,z,s.target as f64,s.distance];
        }
        Ok(1)
    };
    match std::panic::catch_unwind(run) {
        Ok(Ok(status)) => status,
        Ok(Err(reason)) if reason == "boundary sample limit exceeded" => -1,
        _ => 0,
    }
}

/// # Safety
/// Caller provides n and m XYZ rows, n+m index and distance slots, and one maximum.
/// The optional cancellation function remains valid throughout the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_mirror_distance_v1(
    n: usize, left: *const Point, m: usize, right: *const Point, axis: u32, plane: f64,
    stop: Option<extern "C" fn() -> i32>, ids: *mut usize, distances: *mut f64, maximum: *mut f64,
) -> i32 {
    if n == 0 || m == 0 || n.max(m) > 100_000 || left.is_null() || right.is_null()
        || ids.is_null() || distances.is_null() || maximum.is_null() { return 0; }
    let run = || -> Result<(), String> {
        let vectors = |r: &[Point]| r.iter().copied().map(Vec3::from_array).collect::<Vec<_>>();
        let a = vectors(unsafe { std::slice::from_raw_parts(left, n) });
        let b = vectors(unsafe { std::slice::from_raw_parts(right, m) });
        let result = super::MirrorDistance::measure(&a, &b, axis as usize, plane, || stop.is_some_and(|f| f()!=0))?;
        for (i,(id,d)) in result.left.into_iter().chain(result.right).enumerate() {
            unsafe { ids.add(i).write(id); distances.add(i).write(d); }
        }
        unsafe { maximum.write(result.maximum); }
        Ok(())
    };
    i32::from(matches!(std::panic::catch_unwind(run), Ok(Ok(()))))
}

/// # Safety
/// Caller provides n pairs of bounding points, n output positions and one deviation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_support_v1(
    n: usize, input: *const [Point; 2], axis: u32, heights: *mut f64, deviation: *mut f64,
) -> i32 {
    if n > isize::MAX as usize / std::mem::size_of::<[Point;2]>() || input.is_null()
        || heights.is_null() || deviation.is_null() {return 0;}
    std::panic::catch_unwind(|| {
        let boxes = unsafe { std::slice::from_raw_parts(input, n) }.iter().map(|&[a,b]| Aabb {
            min: Vec3::from_array(a), max: Vec3::from_array(b),
        }).collect::<Vec<_>>();
        let (values, delta) = super::support_plane(&boxes, axis as usize).ok()?;
        unsafe { heights.copy_from_nonoverlapping(values.as_ptr(), n); deviation.write(delta); }
        Some(1)
    }).ok().flatten().unwrap_or(0)
}
