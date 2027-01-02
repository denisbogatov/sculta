//! Native batches for Studio's authoring loops. Keep corner order, parity with
//! study_data.triangulate and insertion order of seam_report's fan examples.

use super::{INVALID, Point};
use std::{panic::catch_unwind, slice};

/// # Safety
/// Caller provides n XYZ and projected triples, nf sizes and owners, nc corner
/// indices, width*height labels, and exclusive room for nc pairs and triples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_incident_vertices_v1(
    n: usize, xyz: *const Point, projected: *const Point,
    nf: usize, sizes: *const u32, owners: *const u32, nc: usize, corners: *const u32,
    width: usize, height: usize, labels: *const i32, pairs: *mut [u32; 2], mm: *mut Point,
) -> i32 {
    if !(1..=4_000_000).contains(&n) || !(1..=4_000_000).contains(&nc)
        || nf == 0 || nf > nc / 3 || !(1..=16384).contains(&width) || !(1..=16384).contains(&height)
        || xyz.is_null() || projected.is_null() || sizes.is_null() || owners.is_null()
        || corners.is_null() || labels.is_null() || pairs.is_null() || mm.is_null()
        || !xyz.is_aligned() || !projected.is_aligned() || !sizes.is_aligned() || !owners.is_aligned()
        || !corners.is_aligned() || !labels.is_aligned() || !pairs.is_aligned() || !mm.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let grid = crate::spatial::FaceSamples {
            width, height, samples_per_pixel: 2,
            labels: unsafe { slice::from_raw_parts(labels, width * height) },
        };
        let result = unsafe {
            grid.incident_vertices(
                slice::from_raw_parts(xyz, n), slice::from_raw_parts(projected, n),
                slice::from_raw_parts(sizes, nf), slice::from_raw_parts(corners, nc),
                slice::from_raw_parts(owners, nf),
            )
        };
        let Ok(rows) = result else { return INVALID };
        for (i, (pair, at)) in rows.iter().enumerate() {
            unsafe {
                pairs.add(i).write(*pair);
                mm.add(i).write(*at);
            }
        }
        rows.len() as i32
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides two packed rasters of width * height * channels bytes
/// and exclusive space for two output counts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_review_coherence_v1(
    width: usize, height: usize, channels: usize,
    left: *const u8, right: *const u8, out: *mut [u32; 2],
) -> i32 {
    if !(1..=8192).contains(&width) || !(1..=8192).contains(&height)
        || !matches!(channels, 3 | 4) || left.is_null() || right.is_null()
        || out.is_null() || !out.is_aligned()
    {
        return INVALID;
    }
    let bytes = width * height * channels;
    let result = unsafe {
        crate::spatial::review_coherence(
            slice::from_raw_parts(left, bytes), slice::from_raw_parts(right, bytes), width, channels,
        )
    };
    let Ok(values) = result else { return INVALID };
    unsafe { out.write(values) };
    1
}

/// # Safety
/// Caller provides width*height labels and exclusive room for one i32 per 2x2 block.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_unanimous_faces_v1(
    width: usize, height: usize, labels: *const i32, pixels: *mut i32,
) -> i32 {
    if !(1..=16384).contains(&width) || !(1..=16384).contains(&height)
        || labels.is_null() || !labels.is_aligned() || pixels.is_null() || !pixels.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let grid = crate::spatial::FaceSamples {
            width, height, samples_per_pixel: 2,
            labels: unsafe { slice::from_raw_parts(labels, width * height) },
        };
        let Ok(rows) = grid.unanimous() else { return INVALID };
        unsafe { pixels.copy_from_nonoverlapping(rows.as_ptr(), rows.len()) };
        1
    }).unwrap_or(INVALID)
}

/// # Safety
/// Mode 0 reads n and m XYZ triples, origin/step/shape/tolerance as ten
/// doubles and writes n i64 cells. Mode 1 reads n weights and m=n match
/// bytes, ignores config and writes n doubles. Mode 2 takes two pairs of
/// low/high f64 triples and writes 14 doubles (config, high, scale).
/// Mode 3 reads n polygons of m packed f32 triples from first and writes n
/// i64 cells using the same config as mode 0. Mode 2 config and mode 3 second
/// point to [input scalar count, output capacity] as two usize values.
/// Mode 4 takes n and m position/tangent pairs of f64 triples and writes
/// n+m flag bytes. Config holds low/high triples, tolerance, input scalar
/// counts and output capacity. Mode 5 uses the mode 0 grid, n cells and
/// m pairs of XYZ bounds in mm. Its second input is two usize lengths
/// (6m, 1 + 11n + 6m). Writes tolerance in mm, cell rows (indices, bands,
/// bounds) and expanded windows in metres. Mode 6 takes two arrays of
/// i64 [cell, arity] and config points to four usize values (cell count,
/// both input scalar counts, output capacity). Writes i64 cost triples
/// per cell followed by one total triple. Outputs are exclusive.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_region_bins_v1(
    mode: u32, n: usize, first: *const f64, m: usize, second: *const u8,
    config: *const [f64; 10], output: *mut f64,
) -> i32 {
    if first.is_null() || output.is_null() || !output.is_aligned()
        || (!matches!(mode, 3 | 6) && (!first.is_aligned() || second.is_null()
            || !(1..=400_000).contains(&n) || m > 400_000 || (m == 0 && mode != 5)))
    {
        return INVALID;
    }
    catch_unwind(|| {
        if mode == 6 {
            let lengths = config.cast::<[usize; 4]>();
            let a = first.cast::<[i64; 2]>();
            let b = second.cast::<[i64; 2]>();
            if lengths.is_null() || !lengths.is_aligned() || !a.is_aligned()
                || b.is_null() || !b.is_aligned() || n.max(m) > isize::MAX as usize / 16
            {
                return INVALID;
            }
            let [cells, left, right, capacity] = unsafe { *lengths };
            if !(1..=343).contains(&cells) || left != 2 * n || right != 2 * m || capacity != 3 * (cells + 1) {
                return INVALID;
            }
            // SAFETY: both face counts and the output triple capacity were checked above.
            let (reference, candidate) = unsafe {
                (slice::from_raw_parts(a, n), slice::from_raw_parts(b, m))
            };
            let Ok(rows) = crate::spatial::ComparisonGrid::triangle_costs(cells, reference, candidate) else {
                return INVALID;
            };
            unsafe { output.cast::<[i64; 3]>().copy_from_nonoverlapping(rows.as_ptr(), rows.len()) };
            return 1;
        }
        if mode == 4 {
            let other = second.cast::<[[f64; 3]; 2]>();
            if !other.is_aligned() || config.is_null() || !config.is_aligned() {
                return INVALID;
            }
            let cfg = unsafe { &*config };
            if cfg[7..] != [(6 * n) as f64, (6 * m) as f64, (n + m) as f64] {
                return INVALID;
            }
            // SAFETY: two triples per sample, both counts bounded above.
            let (left, right) = unsafe {
                (slice::from_raw_parts(first.cast::<[[f64; 3]; 2]>(), n), slice::from_raw_parts(other, m))
            };
            let bounds = std::array::from_fn(|i| std::array::from_fn(|j| cfg[i * 3 + j] as f32));
            let Ok(hits) = crate::spatial::edge_sample_matches(left, right, bounds, cfg[6]) else {
                return INVALID;
            };
            unsafe { output.cast::<u8>().copy_from_nonoverlapping(hits.as_ptr(), hits.len()) };
            return 1;
        }
        if mode == 2 {
            let other = second.cast::<[[f64; 3]; 2]>();
            let lengths = config.cast::<[usize; 2]>();
            if n != 2 || m != 2 || !other.is_aligned()
                || lengths.is_null() || !lengths.is_aligned() || unsafe { *lengths } != [12, 14]
            {
                return INVALID;
            }
            // SAFETY: two envelopes of two triples each.
            let (a, b) = unsafe { (*first.cast::<[[f64; 3]; 2]>(), *other) };
            let pack = |bounds: [[f64; 3]; 2]| bounds.map(|row| row.map(|v| v as f32));
            let (grid, high, scale) = match crate::spatial::ComparisonGrid::from_packed_bounds(pack(a), pack(b)) {
                Ok(data) => data,
                Err(reason) if reason == "No reference extent" => return -3,
                Err(_) => return INVALID,
            };
            let row = unsafe { slice::from_raw_parts_mut(output, 14) };
            row[..3].copy_from_slice(&grid.origin);
            row[3..6].copy_from_slice(&grid.step);
            row[6..9].copy_from_slice(&grid.shape.map(|v| v as f64));
            row[9] = grid.tolerance;
            row[10..13].copy_from_slice(&high.map(f64::from));
            row[13] = scale;
            return 1;
        }
        if mode == 1 && n == m {
            // SAFETY: the two count-sized arrays follow the mode 1 contract.
            let (weights, matched) = unsafe {
                (slice::from_raw_parts(first, n), slice::from_raw_parts(second, n))
            };
            let Ok(rows) = crate::spatial::unmatched_weights(weights, matched) else { return INVALID };
            unsafe { output.copy_from_nonoverlapping(rows.as_ptr(), n) };
            return 1;
        }
        let other = second.cast::<[f64; 3]>();
        let target = output.cast::<i64>();
        if !matches!(mode, 0 | 3 | 5) || !target.is_aligned() || config.is_null() || !config.is_aligned() {
            return INVALID;
        }
        let cfg = unsafe { &*config };
        if cfg[6..9].iter().any(|&v| !(1.0..=7.0).contains(&v) || v.fract() != 0.0) {
            return INVALID;
        }
        let grid = crate::spatial::ComparisonGrid {
            origin: [cfg[0], cfg[1], cfg[2]],
            step: [cfg[3], cfg[4], cfg[5]],
            shape: [cfg[6] as usize, cfg[7] as usize, cfg[8] as usize],
            tolerance: cfg[9],
        };
        if mode == 5 {
            let lengths = second.cast::<[usize; 2]>();
            let count = 1 + 11 * n + 6 * m;
            if n != grid.shape.iter().product::<usize>() || !lengths.is_aligned()
                || unsafe { *lengths } != [6 * m, count]
            {
                return INVALID;
            }
            let windows = unsafe { slice::from_raw_parts(first.cast::<[[f64; 3]; 2]>(), m) };
            let Ok(result) = grid.regions(windows) else { return INVALID };
            let dst = unsafe { slice::from_raw_parts_mut(output, count) };
            dst[0] = result.tolerance_mm;
            let (cells, details) = dst[1..].split_at_mut(11 * n);
            for (row, cell) in cells.chunks_exact_mut(11).zip(result.cells) {
                row[..3].copy_from_slice(&cell.index.map(|i| i as f64));
                row[3..5].copy_from_slice(&cell.bands.map(f64::from));
                row[5..].copy_from_slice(cell.bounds.as_flattened());
            }
            details.copy_from_slice(result.windows.as_flattened().as_flattened());
            return 1;
        }
        if mode == 3 {
            let points = first.cast::<[f32; 3]>();
            let Some(count) = n.checked_mul(m) else { return INVALID };
            let lengths = second.cast::<[usize; 2]>();
            if !points.is_aligned() || n == 0 || m < 3 || count > isize::MAX as usize / 12
                || lengths.is_null() || !lengths.is_aligned() || unsafe { *lengths } != [count * 3, n]
            {
                return INVALID;
            }
            // SAFETY: mode 3 supplies n contiguous polygons with m corners each.
            let corners = unsafe { slice::from_raw_parts(points, count) };
            let Ok(rows) = grid.packed_face_cells(corners, m) else { return INVALID };
            unsafe { target.copy_from_nonoverlapping(rows.as_ptr(), n) };
            return 1;
        }
        if !other.is_aligned() {
            return INVALID;
        }
        // SAFETY: mode 0 provides two contiguous arrays of triples.
        let (a, b) = unsafe {
            (slice::from_raw_parts(first.cast::<[f64; 3]>(), n), slice::from_raw_parts(other, m))
        };
        let rows = match grid.classify(a, b, 500_000_000) {
            Ok(Some(rows)) => rows,
            Ok(None) => return -2,
            Err(_) => return INVALID,
        };
        unsafe { target.copy_from_nonoverlapping(rows.as_ptr(), n) };
        1
    }).unwrap_or(INVALID)
}

#[repr(C)]
pub struct WireOutput {
    capacity: usize,
    edge_count: usize,
    positions: *mut [f64; 3],
    directions: *mut [f64; 3],
    mass: *mut f64,
    edges: *mut i64,
    sharp: *mut u8,
}

/// # Safety
/// Caller provides np packed triples, nf sizes, nc vertex labels and
/// disjoint capacity-sized output buffers. Returns sample count or error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_edge_samples_v1(
    np: usize, points: *const [f32; 3], nf: usize, sizes: *const u32,
    nc: usize, labels: *const u32, tolerance: f64, output: *mut WireOutput,
) -> i32 {
    if !(1..=4_000_000).contains(&np) || !(3..=4_000_000).contains(&nc)
        || nf == 0 || nf > nc / 3 || points.is_null() || !points.is_aligned()
        || sizes.is_null() || !sizes.is_aligned() || labels.is_null() || !labels.is_aligned()
        || output.is_null() || !output.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let out = unsafe { &mut *output };
        if !(1..=400_000).contains(&out.capacity)
            || out.positions.is_null() || !out.positions.is_aligned()
            || out.directions.is_null() || !out.directions.is_aligned()
            || out.mass.is_null() || !out.mass.is_aligned()
            || out.edges.is_null() || !out.edges.is_aligned() || out.sharp.is_null()
        {
            return INVALID;
        }
        let sizes = unsafe { slice::from_raw_parts(sizes, nf) };
        if sizes.iter().map(|&n| u64::from(n)).sum::<u64>() != nc as u64 {
            return INVALID;
        }
        let points = unsafe { slice::from_raw_parts(points, np) };
        let indices: Vec<_> = unsafe { slice::from_raw_parts(labels, nc) }
            .iter().map(|&v| v as usize).collect();
        let mut rest = indices.as_slice();
        let faces: Vec<_> = sizes.iter().map(|&n| {
            let (face, next) = rest.split_at(n as usize);
            rest = next;
            face
        }).collect();
        let rows = match crate::spatial::WireSamples::from_polygons(points, &faces, tolerance, out.capacity) {
            Ok(Some(data)) => data,
            Ok(None) => return -2,
            Err(_) => return INVALID,
        };
        let n = rows.positions.len();
        // One or more samples per edge. No output is touched on failure.
        unsafe {
            out.positions.copy_from_nonoverlapping(rows.positions.as_ptr(), n);
            out.directions.copy_from_nonoverlapping(rows.directions.as_ptr(), n);
            out.edges.copy_from_nonoverlapping(rows.edges.as_ptr(), n);
            out.mass.copy_from_nonoverlapping(rows.mass.as_ptr(), n);
            out.sharp.copy_from_nonoverlapping(rows.sharp.as_ptr(), rows.sharp.len());
        }
        out.edge_count = rows.sharp.len();
        n as i32
    }).unwrap_or(INVALID)
}

#[repr(C)]
pub struct RegionSamples {
    count: usize,
    positions: *const [f64; 3],
    directions: *const [f64; 3],
    cells: *const i64,
    edges: *const i64,
    mass: *const f64,
    residual: *const f64,
}

impl RegionSamples {
    unsafe fn view(&self) -> Option<crate::spatial::EdgeSamples<'_>> {
        let n = self.count;
        if !(1..=400_000).contains(&n)
            || [self.positions.cast::<f64>(), self.directions.cast(), self.cells.cast(),
                self.edges.cast(), self.mass, self.residual].iter().any(|p| p.is_null() || !p.is_aligned())
        {
            return None;
        }
        // SAFETY: the caller keeps the six declared arrays alive for the call.
        unsafe {
            Some(crate::spatial::EdgeSamples {
                positions: slice::from_raw_parts(self.positions, n),
                directions: slice::from_raw_parts(self.directions, n),
                cells: slice::from_raw_parts(self.cells, n),
                edges: slice::from_raw_parts(self.edges, n),
                mass: slice::from_raw_parts(self.mass, n),
                residual: slice::from_raw_parts(self.residual, n),
            })
        }
    }
}

/// # Safety
/// Caller supplies two sample descriptors and their count-sized contiguous
/// arrays, a pair of XYZ bounds and exclusive room for 24 output doubles.
/// Cell -1 denotes a window. An absent edge marker has source index -1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_region_score_v1(
    samples: *const [RegionSamples; 2], bounds: *const [[f64; 3]; 2],
    cell: i64, extent: f64, landmarks: u32, output: *mut [f64; 24],
) -> i32 {
    if samples.is_null() || bounds.is_null() || output.is_null() || !samples.is_aligned()
        || !bounds.is_aligned() || !output.is_aligned() || cell < -1 || landmarks > 1
    {
        return INVALID;
    }
    let inputs = unsafe { &*samples };
    let Some(left) = (unsafe { inputs[0].view() }) else { return INVALID };
    let Some(right) = (unsafe { inputs[1].view() }) else { return INVALID };
    let Ok(result) = crate::spatial::RegionComparison::measure(
        [left, right], unsafe { bounds.read() }, (cell != -1).then_some(cell), extent, landmarks != 0,
    ) else { return INVALID };
    let mut row = [0.; 24];
    row[..6].copy_from_slice(result.bounds_mm.as_flattened());
    row[6] = result.discrepancy;
    row[7] = result.importance;
    row[8..10].copy_from_slice(&result.fractions);
    for (fields, marker) in row[10..].chunks_exact_mut(7).zip(result.markers) {
        fields[0] = -1.;
        if let Some(marker) = marker {
            fields[0] = marker.edge as f64;
            fields[1..4].copy_from_slice(&marker.center_mm);
            fields[4..7].copy_from_slice(&marker.direction);
        }
    }
    unsafe { output.write(row) };
    1
}

/// # Safety
/// Caller provides nine section or ten clearance measurements and an
/// exclusive output of nine or thirteen doubles, respectively.
/// Mode 2 takes raw metres and minimum millimetres, returning one flag.
/// Mode 3 reads and writes target and eye (mm), field of view (degrees), near (mm).
/// Mode 4 reads and writes signed movement (mm) and three angles (degrees).
/// Mode 5 reads and writes distance, tolerance, two witnesses and delta in mm.
/// Mode 6 reduces n scores to an index and score. Mode 7 takes n relative
/// errors and returns n eligibility flags. Buffers must not overlap.
/// Mode 8 takes three extents in metres and returns a single comparison scale.
/// Mode 9 reads XYZ, span, depth and two 33-station profiles (mm). Output:
/// XYZ, span, depth, step and two rows of 33 offsets, relief and amplitude.
/// Mode 10 reads and writes n scalar components of packed XYZ triples in mm.
/// Mode 11 reads up to seven rows of two XYZ triples and a score. Each
/// output row holds the source index and its seven reported components.
/// Mode 12 reads and writes target, span, three homogeneous rows and
/// optional perspective eye, angle and clipping distance (16, 20 or 21 doubles).
/// Mode 13 reads a span in metres and writes a scalar millimetre measurement
/// rounded to two decimal places without intermediate decimal scaling.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_metric_report_v1(
    mode: u32, n: usize, input: *const f64, capacity: usize, output: *mut f64,
) -> i32 {
    if input.is_null() || output.is_null() || !input.is_aligned() || !output.is_aligned() {
        return INVALID;
    }
    match (mode, n, capacity) {
        (0, 9, 9) => {
            let row = unsafe { input.cast::<[f64; 9]>().read() };
            let Ok(report) = crate::spatial::metric_section(row, 6) else { return INVALID };
            unsafe { output.cast::<[f64; 9]>().write(report) };
        }
        (1, 10, 13) => {
            let row = unsafe { input.cast::<[f64; 10]>().read() };
            let Ok(report) = crate::spatial::metric_clearance(row, 6) else { return INVALID };
            unsafe { output.cast::<[f64; 13]>().write(report) };
        }
        (2, 2, 1) => {
            let [distance, limit] = unsafe { input.cast::<[f64; 2]>().read() };
            let Ok(clear) = crate::spatial::meets_gap(distance, limit) else { return INVALID };
            unsafe { output.write(f64::from(u8::from(clear))) };
        }
        (3, 8, 8) => {
            use crate::spatial::{decimal_measurements, quantized_landmarks};
            let [x, y, z, u, v, w, angle, near] = unsafe { input.cast::<[f64; 8]>().read() };
            let Ok(points) = quantized_landmarks(&[[x, y, z], [u, v, w]], 1., 1000.) else {
                return INVALID;
            };
            let Ok(fov) = decimal_measurements(&[angle], 1) else { return INVALID };
            let Ok(clip) = decimal_measurements(&[near], 3) else { return INVALID };
            let [a, b, c] = points[0];
            let [d, e, f] = points[1];
            unsafe { output.cast::<[f64; 8]>().write([a, b, c, d, e, f, fov[0], clip[0]]) };
        }
        (4, 4, 4) => {
            use crate::spatial::decimal_measurements;
            let [distance, increase, before, after] = unsafe { input.cast::<[f64; 4]>().read() };
            let Ok(delta) = decimal_measurements(&[distance], 3) else { return INVALID };
            let Ok(angles) = decimal_measurements(&[increase, before, after], 2) else {
                return INVALID;
            };
            unsafe { output.cast::<[f64; 4]>().write([delta[0], angles[0], angles[1], angles[2]]) };
        }
        (5, 11, 11) => {
            use crate::spatial::{decimal_measurements, quantized_landmarks};
            let row = unsafe { input.cast::<[f64; 11]>().read() };
            let Ok(gap) = decimal_measurements(&row[..1], 6) else { return INVALID };
            let Ok(tol) = decimal_measurements(&row[1..2], 7) else { return INVALID };
            let [_, _, x, y, z, u, v, w, dx, dy, dz] = row;
            let xyz = [[x, y, z], [u, v, w], [dx, dy, dz]];
            let Ok(points) = quantized_landmarks(&xyz, 1., 1_000_000.) else { return INVALID };
            let mut result = row;
            result[0] = gap[0];
            result[1] = tol[0];
            result[2..].copy_from_slice(points.as_flattened());
            unsafe { output.cast::<[f64; 11]>().write(result) };
        }
        (6, 1..=4097, 2) => {
            let scores = unsafe { slice::from_raw_parts(input, n) };
            let Ok((index, score)) = crate::spatial::reported_peak(scores, 3) else { return INVALID };
            unsafe { output.cast::<[f64; 2]>().write([index as f64, score]) };
        }
        (7, 1..=4_000_000, count) if count == n => {
            let errors = unsafe { slice::from_raw_parts(input, n) };
            let Ok(flags) = crate::spatial::bounded_errors(errors, 0.08) else { return INVALID };
            for (i, flag) in flags.into_iter().enumerate() {
                unsafe { output.add(i).write(f64::from(u8::from(flag))) };
            }
        }
        (13, 1, 1) => {
            use crate::spatial::{decimal_measurements, MetricConversion};
            let metres = unsafe { input.read() };
            let mut mm = [0.];
            if metres < 0. || MetricConversion::MetresToMillimetres.convert(&[metres], &mut mm).is_err() {
                return INVALID;
            }
            let Ok(value) = decimal_measurements(&mm, 2) else { return INVALID };
            unsafe { output.write(value[0]) };
        }
        (8, 3, 1) => {
            let xyz = unsafe { input.cast::<[f64; 3]>().read() };
            let size = crate::math::Vec3::from_array(xyz);
            let Ok(scale) = crate::spatial::Envelope::span_scale(size, 1e-6) else { return INVALID };
            unsafe { output.write(scale) };
        }
        (9, 71, 76) => {
            use crate::spatial::{decimal_measurements, quantized_landmarks, SectionReadout};
            let row = unsafe { input.cast::<[f64; 71]>().read() };
            let at = [[row[0], row[1], row[2]]];
            let Ok(center) = quantized_landmarks(&at, 1., 1000.) else { return INVALID };
            let Ok(depth) = decimal_measurements(&row[4..5], 3) else { return INVALID };
            let mut result = [0.; 76];
            result[..3].copy_from_slice(&center[0]);
            result[3] = row[3];
            result[4] = depth[0];
            for (i, samples) in row[5..].chunks_exact(33).enumerate() {
                let Ok(samples) = samples.try_into() else { return INVALID };
                let Ok(trace) = SectionReadout::<33>::measure(
                    samples, row[3], 0.1, [2, 3, 4],
                ) else { return INVALID };
                result[5] = trace.step;
                let start = 6 + i * 35;
                result[start..start + 33].copy_from_slice(&trace.offsets);
                result[start + 33] = trace.relief.unwrap_or(f64::NAN);
                result[start + 34] = trace.amplitude;
            }
            unsafe { output.cast::<[f64; 76]>().write(result) };
        }
        (10, 3..=12_000_000, count) if count == n && n % 3 == 0 => {
            let xyz = unsafe { slice::from_raw_parts(input.cast::<[f64; 3]>(), n / 3) };
            let Ok(points) = crate::spatial::quantized_landmarks(xyz, 1., 1000.) else {
                return INVALID;
            };
            unsafe { output.copy_from_nonoverlapping(points.as_ptr().cast::<f64>(), n) };
        }
        (11, 7..=49, count) if n % 7 == 0 && count == n / 7 * 8 => {
            use crate::spatial::{quantized_landmarks, rank_measurements};
            let rows = unsafe { slice::from_raw_parts(input.cast::<[f64; 7]>(), n / 7) };
            let scores: Vec<_> = rows.iter().map(|r| r[6]).collect();
            let Ok(ranked) = rank_measurements(&scores, 3) else { return INVALID };
            for (i, (source, score)) in ranked.into_iter().enumerate() {
                let [x, y, z, u, v, w, _] = rows[source];
                let Ok(points) = quantized_landmarks(&[[x, y, z], [u, v, w]], 1., 1.) else {
                    return INVALID;
                };
                let [a, b, c] = points[0];
                let [d, e, f] = points[1];
                let row = [source as f64, a, b, c, d, e, f, score];
                unsafe { output.cast::<[f64; 8]>().add(i).write(row) };
            }
        }
        (12, 16 | 20 | 21, count) if n == count => {
            let data = unsafe { slice::from_raw_parts(input, n) };
            let view = crate::spatial::WitnessMap {
                target_mm: [data[0], data[1], data[2]],
                span_mm: data[3],
                rows: std::array::from_fn(|i| std::array::from_fn(|j| data[4 + 4*i + j])),
                eye_mm: (n >= 20).then(|| [data[16], data[17], data[18]]),
                fov_degrees: data.get(19).copied(),
                near_mm: data.get(20).copied(),
            };
            let Ok(report) = view.reported() else { return INVALID };
            let mut row = [0.; 21];
            row[..3].copy_from_slice(&report.target_mm);
            row[3] = report.span_mm;
            row[4..16].copy_from_slice(report.rows.as_flattened());
            if let Some(eye) = report.eye_mm {
                row[16..19].copy_from_slice(&eye);
            }
            row[19] = report.fov_degrees.unwrap_or_default();
            row[20] = report.near_mm.unwrap_or_default();
            unsafe { output.copy_from_nonoverlapping(row.as_ptr(), n) };
        }
        _ => return INVALID,
    }
    1
}

/// # Safety
/// Caller provides total XYZs (first n are source points), k cloud sizes,
/// nf polygon sizes, nc corners, and exclusive room for nf and n flags.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_focus_region_v1(
    total: usize, n: usize, k: usize, nf: usize, nc: usize, required: i32,
    positions: *const Point, clouds: *const u32, sizes: *const u32, corners: *const u32,
    region: *mut u8, support: *mut u8,
) -> i32 {
    if total > 4_000_000 || n > total || required < -1
        || [n, k, nf, nc].iter().any(|&v| v > MAX_CORNERS)
        || [clouds, sizes, corners].iter().any(|p| p.is_null() || !p.is_aligned())
        || positions.is_null() || !positions.is_aligned() || region.is_null() || support.is_null()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let xyz: Vec<_> = unsafe { slice::from_raw_parts(positions, total) }
            .iter().copied().map(crate::math::Vec3::from_array).collect();
        let result = unsafe {
            crate::spatial::covered_region(
                &xyz, n, slice::from_raw_parts(clouds, k), slice::from_raw_parts(sizes, nf),
                slice::from_raw_parts(corners, nc), usize::try_from(required).ok(), 1e6,
            )
        };
        match result {
            Ok(Some((faces, points))) => {
                unsafe {
                    region.copy_from_nonoverlapping(faces.as_ptr(), nf);
                    support.copy_from_nonoverlapping(points.as_ptr(), n);
                }
                1
            }
            Ok(None) => 0,
            Err(_) => INVALID,
        }
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides nf polygon sizes, nc indices, nv matched points and
/// agreement codes, k matched faces, and exclusive n, n, nf byte outputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_focus_changes_v1(
    n: usize, nf: usize, nc: usize, nv: usize, k: usize,
    sizes: *const u32, corners: *const u32, points: *const u32,
    agreement: *const u8, faces: *const u32,
    moved: *mut u8, unmatched: *mut u8, changed: *mut u8,
) -> i32 {
    if [n, nf, nc, nv, k].iter().any(|&v| v > MAX_CORNERS)
        || [sizes, corners, points, faces].iter().any(|p| p.is_null() || !p.is_aligned())
        || agreement.is_null() || moved.is_null() || unmatched.is_null() || changed.is_null()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let result = unsafe {
            crate::spatial::ChangeFootprint::from_matches(
                n, slice::from_raw_parts(sizes, nf), slice::from_raw_parts(corners, nc),
                slice::from_raw_parts(points, nv), slice::from_raw_parts(agreement, nv),
                slice::from_raw_parts(faces, k),
            )
        };
        let Ok(rows) = result else { return INVALID };
        unsafe {
            moved.copy_from_nonoverlapping(rows.moved.as_ptr(), n);
            unmatched.copy_from_nonoverlapping(rows.unmatched.as_ptr(), n);
            changed.copy_from_nonoverlapping(rows.changed_faces.as_ptr(), nf);
        }
        1
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides n metre samples, m micrometre landmarks and exclusive
/// room for the hit count, raw distance and rounded millimetre distance.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_landmark_matches_v1(
    n: usize, samples: *const Point, m: usize, landmarks: *const Point, out: *mut [f64; 3],
) -> i32 {
    if n == 0 || n > MAX_CORNERS || m == 0 || m > 100_000
        || samples.is_null() || landmarks.is_null() || out.is_null()
        || !samples.is_aligned() || !landmarks.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let points = unsafe { slice::from_raw_parts(samples, n) };
        let anchors = unsafe { slice::from_raw_parts(landmarks, m) };
        match crate::spatial::WitnessGap::landmark_matches(points, anchors, 0.002, 0.015, 2) {
            Ok(Some((count, gap, mm))) => {
                unsafe { out.write([count as f64, gap, mm]) };
                1
            }
            Ok(None) => 0,
            Err(_) => INVALID,
        }
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides n owner labels (mode 0) or hit counts (1, 2). Exclusive
/// output is n ordinals (0), n class/count pairs (1), or n report rows (2).
/// Mode 2 also requires n triples of plane distance, corner sine and fold.
/// Mode 3 reads n owner/class pairs and writes n rows of four u32.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_owner_screen_v1(
    mode: u32, n: usize, data: *const u32, metrics: *const [f64; 3],
    indices: *mut u32, reports: *mut [f64; 4],
) -> i32 {
    if n > MAX_CORNERS || mode > 3 || data.is_null() || !data.is_aligned()
        || (mode != 2 && (indices.is_null() || !indices.is_aligned()))
        || (mode == 2 && (metrics.is_null() || !metrics.is_aligned()
            || reports.is_null() || !reports.is_aligned()))
    {
        return INVALID;
    }
    if mode == 3 {
        let pairs = unsafe { slice::from_raw_parts(data.cast::<[u32; 2]>(), n) };
        let Ok(rows) = crate::spatial::coverage_words(pairs) else { return INVALID };
        unsafe { slice::from_raw_parts_mut(indices.cast::<[u32; 4]>(), n) }.copy_from_slice(&rows);
        return 1;
    }
    let input = unsafe { slice::from_raw_parts(data, n) };
    if mode == 0 {
        let Ok(rows) = crate::spatial::local_ordinals(input, n) else { return INVALID };
        unsafe { slice::from_raw_parts_mut(indices, n) }.copy_from_slice(&rows);
        return 1;
    }
    let screen = crate::spatial::FaceScreen {
        samples_per_pixel: 4, detail_samples: 256, screen_fold: 11.99,
        min_fold: 12., min_sine: 0.05, narrow_weight: 18.,
    };
    for (i, &hits) in input.iter().enumerate() {
        if mode == 1 {
            let Ok(pair) = screen.coverage(hits) else { return INVALID };
            unsafe { indices.cast::<[u32; 2]>().add(i).write(pair) };
        } else {
            let Ok(row) = screen.finding(hits, unsafe { *metrics.add(i) }, 1000.) else {
                return INVALID;
            };
            unsafe { reports.add(i).write(row.unwrap_or([0., 0., 0., -1.])) };
        }
    }
    1
}

/// # Safety
/// Caller provides np XYZ rows, n sorted crease pairs, 2*n exclusive
/// vertex IDs and n exclusive [end, stop, stop] rows.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_feature_chains_v1(
    np: usize, points: *const [f64; 3], n: usize, edges: *const [u32; 2],
    ids: *mut u32, rows: *mut [u32; 3],
) -> i32 {
    if np == 0 || np > 4_000_000 || n == 0 || n > 4_000_000
        || points.is_null() || edges.is_null() || ids.is_null() || rows.is_null()
        || !points.is_aligned() || !edges.is_aligned() || !ids.is_aligned() || !rows.is_aligned()
    {
        return INVALID;
    }
    crate::spatial::feature_chains(
        unsafe { slice::from_raw_parts(points, np) }, unsafe { slice::from_raw_parts(edges, n) },
        unsafe { slice::from_raw_parts_mut(ids, n * 2) }, unsafe { slice::from_raw_parts_mut(rows, n) },
    ).map_or(INVALID, |n| n as i32)
}

/// # Safety
/// Caller provides np XYZ rows, n quads, n measurement rows and n exclusive pairs of results.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_feature_bevels_v1(
    np: usize, points: *const [f64; 3], n: usize, quads: *const [u32; 4],
    measured: *const [f64; 9], out: *mut [[f64; 3]; 2],
) -> i32 {
    if np == 0 || np > 4_000_000 || n == 0 || n > 4_000_000
        || points.is_null() || quads.is_null() || measured.is_null() || out.is_null()
        || !points.is_aligned() || !quads.is_aligned() || !measured.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    crate::spatial::feature_bevels(
        unsafe { slice::from_raw_parts(points, np) }, unsafe { slice::from_raw_parts(quads, n) },
        unsafe { slice::from_raw_parts(measured, n) }, unsafe { slice::from_raw_parts_mut(out, n) },
    ).map_or(INVALID, |()| 1)
}

/// # Safety
/// Caller provides a seven-value arc, n hub rows and offsets and m station radii.
/// Return one-based part-list position, zero for no match, negative on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_feature_hub_v1(
    arc: *const [f64; 7], n: usize, hubs: *const [f64; 7], ends: *const u32,
    m: usize, radii: *const f64,
) -> i32 {
    if n == 0 || n > m || m > 4_000_000
        || arc.is_null() || hubs.is_null() || ends.is_null() || radii.is_null()
        || !arc.is_aligned() || !hubs.is_aligned() || !ends.is_aligned() || !radii.is_aligned()
    {
        return INVALID;
    }
    crate::spatial::feature_hub(
        unsafe { &*arc }, unsafe { slice::from_raw_parts(hubs, n) },
        unsafe { slice::from_raw_parts(ends, n) }, unsafe { slice::from_raw_parts(radii, m) },
    ).map_or(INVALID, |i| i.map_or(0, |v| v as i32 + 1))
}

/// # Safety
/// Caller provides n projected points, three frame rows and six writable values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_feature_arc_v1(
    n: usize, local: *const [f64; 3], frame: *const [[f64; 3]; 3], out: *mut [f64; 6],
) -> i32 {
    if !(6..=4_000_001).contains(&n) || local.is_null() || frame.is_null() || out.is_null()
        || !local.is_aligned() || !frame.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    match crate::spatial::feature_arc(
        unsafe { slice::from_raw_parts(local, n) }, unsafe { &*frame },
    ) {
        Ok(Some(row)) => {
            unsafe { out.write(row) };
            1
        }
        Ok(None) => 0,
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides n directed edge records and measurements, nf face areas
/// and n writable classification bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_feature_folds_v1(
    n: usize, edges: *const [u32; 4], measured: *const [f64; 2],
    nf: usize, areas: *const f64, classes: *mut u8,
) -> i32 {
    if n == 0 || n > 4_000_000 || nf == 0 || nf > 4_000_000
        || edges.is_null() || measured.is_null() || areas.is_null() || classes.is_null()
        || !edges.is_aligned() || !measured.is_aligned() || !areas.is_aligned()
    {
        return INVALID;
    }
    crate::spatial::feature_folds(
        unsafe { slice::from_raw_parts(edges, n) }, unsafe { slice::from_raw_parts(measured, n) },
        unsafe { slice::from_raw_parts(areas, nf) }, unsafe { slice::from_raw_parts_mut(classes, n) },
    ).map_or(INVALID, |()| 1)
}

/// # Safety
/// Caller provides m ordered length/turn samples, n exclusive offsets
/// and n writable summary rows.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_chain_summary_v1(
    m: usize, samples: *const [f64; 2], n: usize, ends: *const u32, out: *mut [f64; 4],
) -> i32 {
    if n == 0 || n > m || m > 4_000_000
        || samples.is_null() || ends.is_null() || out.is_null()
        || !samples.is_aligned() || !ends.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    crate::spatial::chain_summary(
        unsafe { slice::from_raw_parts(samples, m) }, unsafe { slice::from_raw_parts(ends, n) },
        unsafe { slice::from_raw_parts_mut(out, n) },
    ).map_or(INVALID, |()| 1)
}

/// # Safety
/// Caller provides n immutable rows of width 2 (UV) or 4 (linear RGBA) per stream.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_channel_agreement_v1(
    n: usize, width: usize, saved: *const f64, native: *const f64,
) -> i32 {
    if !matches!(width, 2 | 4) || n == 0 || n > u32::MAX as usize
        || n > isize::MAX as usize / std::mem::size_of::<f64>() / width
        || saved.is_null() || native.is_null() || !saved.is_aligned() || !native.is_aligned()
    {
        return INVALID;
    }
    crate::spatial::channel_agreement(
        unsafe { slice::from_raw_parts(saved, n * width) },
        unsafe { slice::from_raw_parts(native, n * width) }, width,
    ) as i32
}

/// # Safety
/// Caller provides np grouped XYZ samples, n exclusive offsets and n writable result rows.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_feature_bounds_v1(
    np: usize, points: *const [f64; 3], n: usize, ends: *const u32,
    axis: usize, metres: f64, out: *mut [f64; 7],
) -> i32 {
    if n == 0 || n > np || np > u32::MAX as usize
        || np > isize::MAX as usize / std::mem::size_of::<[f64; 3]>()
        || n > isize::MAX as usize / std::mem::size_of::<[f64; 7]>()
        || points.is_null() || ends.is_null() || out.is_null()
        || !points.is_aligned() || !ends.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    crate::spatial::feature_bounds(
        unsafe { slice::from_raw_parts(points, np) }, unsafe { slice::from_raw_parts(ends, n) },
        axis, metres, unsafe { slice::from_raw_parts_mut(out, n) },
    ).map_or(INVALID, |()| 1)
}

/// # Safety
/// Caller provides six counts (point, face, corner per component), their
/// respective immutable buffers, and seven exclusive report scalars.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_feature_correspondence_v1(
    counts: *const [u32; 6], left: *const Point, sizes: *const u32, corners: *const u32,
    right: *const Point, arities: *const u32, indices: *const u32, out: *mut [f64; 7],
) -> i32 {
    if counts.is_null() || out.is_null() || !counts.is_aligned() || !out.is_aligned()
        || [left, right].into_iter().any(|p| p.is_null() || !p.is_aligned())
        || [sizes, corners, arities, indices].into_iter().any(|p| p.is_null() || !p.is_aligned())
    {
        return INVALID;
    }
    let [a, b, c, d, e, f] = unsafe { *counts }.map(|v| v as usize);
    if [a, b, c, d, e, f].iter().any(|n| !(1..=4_000_000).contains(n)) || b > c / 3 || e > f / 3 {
        return INVALID;
    }
    let result = unsafe {
        crate::spatial::feature_correspondence(
            slice::from_raw_parts(left, a), slice::from_raw_parts(sizes, b),
            slice::from_raw_parts(corners, c), slice::from_raw_parts(right, d),
            slice::from_raw_parts(arities, e), slice::from_raw_parts(indices, f),
        )
    };
    let Ok(values) = result else { return INVALID };
    unsafe { *out = values };
    1
}

/// # Safety
/// Caller provides a and b immutable XYZ rows and signature labels, and
/// an exclusive output pair per source for the selected index (-1 if absent) and distance.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_feature_centers_v1(
    a: usize, left: *const Point, source: *const u32,
    b: usize, right: *const Point, target: *const u32, out: *mut [f64; 2],
) -> i32 {
    if !(1..=4_000_000).contains(&a) || !(1..=4_000_000).contains(&b)
        || [left, right].into_iter().any(|p| p.is_null() || !p.is_aligned())
        || [source, target].into_iter().any(|p| p.is_null() || !p.is_aligned())
        || out.is_null() || !out.is_aligned()
    {
        return INVALID;
    }
    let result = unsafe {
        crate::spatial::feature_centers(
            slice::from_raw_parts(left, a), slice::from_raw_parts(source, a),
            slice::from_raw_parts(right, b), slice::from_raw_parts(target, b),
            slice::from_raw_parts_mut(out, a),
        )
    };
    if result.is_ok() { 1 } else { INVALID }
}

/// # Safety
/// Caller provides np positions, nf sizes, nc indices and nc writable rows.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_study_edges_v1(
    np: usize, points: *const Point, nf: usize, sizes: *const u32, nc: usize, ids: *const u32,
    degrees: f64, out: *mut [f64; 8],
) -> i32 {
    if np == 0 || np > 4_000_000 || nf == 0 || nf > nc / 3 || nc > 4_000_000
        || points.is_null() || sizes.is_null() || ids.is_null() || out.is_null()
        || !points.is_aligned() || !sizes.is_aligned() || !ids.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    let sizes = unsafe { slice::from_raw_parts(sizes, nf) };
    if sizes.iter().map(|&s| u64::from(s)).sum::<u64>() != nc as u64 {
        return INVALID;
    }
    let indices: Vec<_> = unsafe { slice::from_raw_parts(ids, nc) }.iter().map(|&i| i as usize).collect();
    let mut rest = indices.as_slice();
    let faces: Vec<_> = sizes.iter().map(|&n| {
        let (face, tail) = rest.split_at(n as usize);
        rest = tail;
        face
    }).collect();
    let points = unsafe { slice::from_raw_parts(points, np) };
    let rows = unsafe { slice::from_raw_parts_mut(out, nc) };
    crate::spatial::study_edges(points, &faces, degrees, rows).map_or(INVALID, |n| n as i32)
}

/// # Safety
/// Caller provides n immutable edges, one box, n writable segments and a summary.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_study_clip_v1(
    n: usize, edges: *const [f64; 8], bounds: *const [Point; 2],
    out: *mut [f64; 6], summary: *mut [f64; 4],
) -> i32 {
    if n == 0 || n > 4_000_000
        || edges.is_null() || bounds.is_null() || out.is_null() || summary.is_null()
        || !edges.is_aligned() || !bounds.is_aligned() || !out.is_aligned() || !summary.is_aligned()
    {
        return INVALID;
    }
    let result = unsafe {
        crate::spatial::study_clip(slice::from_raw_parts(edges, n), *bounds, slice::from_raw_parts_mut(out, n))
    };
    let Ok((count, values)) = result else { return INVALID };
    unsafe { *summary = values };
    count as i32
}

/// # Safety
/// Caller provides a and b start/delta pairs and six writable report values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_study_coverage_v1(
    a: usize, source: *const [Point; 2], b: usize, target: *const [Point; 2],
    tolerance: f64, out: *mut [f64; 6],
) -> i32 {
    if a > 4_000_000 || b > 4_000_000 || out.is_null() || !out.is_aligned()
        || [source, target].into_iter().any(|p| p.is_null() || !p.is_aligned())
    {
        return INVALID;
    }
    let result = unsafe {
        crate::spatial::study_coverage(slice::from_raw_parts(source, a), slice::from_raw_parts(target, b), tolerance)
    };
    let Ok(values) = result else { return INVALID };
    unsafe { *out = values };
    1
}

/// # Safety
/// Caller provides n area vectors and n exclusive probability values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_study_probabilities_v1(
    n: usize, input: *const [f32; 3], out: *mut f32,
) -> i32 {
    if !(1..=100_000).contains(&n) || input.is_null() || out.is_null()
        || !input.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    let result = unsafe {
        crate::spatial::study_probabilities(slice::from_raw_parts(input, n), slice::from_raw_parts_mut(out, n))
    };
    if result.is_ok() { 1 } else { INVALID }
}

/// # Safety
/// Caller provides n triangle rows and space for 3072 disjoint XYZ samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_pipe_samples_v1(
    n: usize, triangles: *const [Point; 3], target: usize, common: usize, out: *mut Point,
) -> i32 {
    if !(1..=100_000).contains(&n) || triangles.is_null() || out.is_null()
        || !triangles.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    let result = unsafe {
        crate::spatial::pipe_samples(
            slice::from_raw_parts(triangles, n), target, common, slice::from_raw_parts_mut(out, 3072),
        )
    };
    result.map_or(INVALID, |count| count as i32)
}

/// # Safety
/// Caller provides n distances in metres and two disjoint writable f64 values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_pipe_metrics_v1(
    n: usize, distances: *const f64, out: *mut [f64; 2],
) -> i32 {
    if !(2..=6144).contains(&n) || distances.is_null() || out.is_null()
        || !distances.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    let Ok(values) = crate::spatial::pipe_metrics(unsafe { slice::from_raw_parts(distances, n) })
    else { return INVALID };
    unsafe { *out = values };
    1
}

/// # Safety
/// Caller provides m triangles and n indices, weight rows and writable samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_study_samples_v1(
    m: usize, triangles: *const [[f32; 3]; 3], n: usize, ids: *const u32,
    weights: *const Point, out: *mut Point,
) -> i32 {
    if !(1..=100_000).contains(&m) || !(1..=100_000).contains(&n)
        || triangles.is_null() || ids.is_null() || weights.is_null() || out.is_null()
        || !triangles.is_aligned() || !ids.is_aligned() || !weights.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    let result = unsafe {
        crate::spatial::study_samples(
            slice::from_raw_parts(triangles, m), slice::from_raw_parts(ids, n),
            slice::from_raw_parts(weights, n), slice::from_raw_parts_mut(out, n),
        )
    };
    if result.is_ok() { 1 } else { INVALID }
}

/// # Safety
/// Caller provides n stored positions, distances and ranks, m sample
/// distances, eight writable landmark IDs and five writable report values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_study_landmarks_v1(
    n: usize, points: *const [f32; 3], distances: *const f64, order: *const u32,
    m: usize, samples: *const f64, ids: *mut [u32; 8], out: *mut [f64; 5],
) -> i32 {
    if !(1..=100_000).contains(&n) || !(1..=100_000).contains(&m)
        || points.is_null() || distances.is_null() || order.is_null() || samples.is_null()
        || ids.is_null() || out.is_null() || !points.is_aligned() || !distances.is_aligned()
        || !order.is_aligned() || !samples.is_aligned() || !ids.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    let result = unsafe {
        crate::spatial::study_landmarks(
            slice::from_raw_parts(points, n), slice::from_raw_parts(distances, n),
            slice::from_raw_parts(order, n), slice::from_raw_parts(samples, m), &mut *ids,
        )
    };
    let Ok((count, values)) = result else { return INVALID };
    unsafe { *out = values };
    count as i32
}

/// # Safety
/// Caller provides n exclusive RGBA rows in the selected source space.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_exchange_colors_v1(
    n: usize, rows: *mut [f64; 4], to_linear: u32,
) -> i32 {
    if !(1..=4_000_000).contains(&n) || rows.is_null() || !rows.is_aligned() || to_linear > 1 {
        return INVALID;
    }
    let colors = unsafe { slice::from_raw_parts_mut(rows, n) };
    if crate::spatial::exchange_colors(colors, to_linear == 1).is_ok() { 1 } else { INVALID }
}

/// # Safety
/// Caller provides two immutable groups of a and b features, plus a writable result rows.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_feature_matches_v1(
    a: usize, b: usize, rows: *const [f64; 16], policy: usize, out: *mut [f64; 3],
) -> i32 {
    if a == 0 || a > 256 || b == 0 || b > 256 || rows.is_null() || out.is_null()
        || !rows.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    crate::spatial::feature_matches(
        unsafe { slice::from_raw_parts(rows, a + b) }, a, policy,
        unsafe { slice::from_raw_parts_mut(out, a) },
    ).map_or(INVALID, |n| n as i32)
}

/// # Safety
/// Caller provides np immutable points, ne index pairs and two exclusive XYZ rows.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_feature_section_v1(
    np: usize, points: *const [f64; 3], ne: usize, edges: *const [u32; 2],
    axis: usize, offset: f64, bounds: *mut [[f64; 3]; 2],
) -> i32 {
    if np > 4_000_000 || ne > 4_000_000 || points.is_null() || edges.is_null() || bounds.is_null()
        || !points.is_aligned() || !edges.is_aligned() || !bounds.is_aligned()
    {
        return INVALID;
    }
    unsafe {
        crate::spatial::feature_section(
            slice::from_raw_parts(points, np), slice::from_raw_parts(edges, ne),
            axis, offset, &mut *bounds,
        ).map_or(INVALID, |n| n as i32)
    }
}

/// # Safety
/// Caller provides nf arities, ne edge records, nc uses and disjoint
/// outputs of ne pairs, min(nv,nc) pairs, ne neighbor pairs (zero if
/// selected == nv), nf face sizes and four counts respectively.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_feature_incidence_v1(
    nv: usize, selected: usize, nf: usize, ne: usize, nc: usize,
    sizes: *const u32, edges: *const [u32; 4], uses: *const [u32; 2],
    local: *mut [u32; 2], points: *mut [u32; 2], neighbors: *mut [u32; 2],
    incident: *mut u32, counts: *mut [u32; 4],
) -> i32 {
    if nv == 0 || selected > nv || !(1..=4_000_000).contains(&nc)
        || !(1..=nc / 3).contains(&nf) || !(1..=nc).contains(&ne)
        || sizes.is_null() || edges.is_null() || uses.is_null() || local.is_null()
        || points.is_null() || neighbors.is_null() || incident.is_null() || counts.is_null()
        || !sizes.is_aligned() || !edges.is_aligned() || !uses.is_aligned() || !local.is_aligned()
        || !points.is_aligned() || !neighbors.is_aligned() || !incident.is_aligned() || !counts.is_aligned()
    {
        return INVALID;
    }
    let result = unsafe {
        crate::spatial::feature_incidence(
            nv, selected, slice::from_raw_parts(sizes, nf), slice::from_raw_parts(edges, ne),
            slice::from_raw_parts(uses, nc), slice::from_raw_parts_mut(local, ne),
            slice::from_raw_parts_mut(points, nv.min(nc)),
            slice::from_raw_parts_mut(neighbors, if selected == nv { 0 } else { ne }),
            slice::from_raw_parts_mut(incident, nf),
        )
    };
    let Ok(values) = result else { return INVALID };
    unsafe { *counts = values };
    1
}

/// # Safety
/// Caller provides np immutable points, ne index pairs, ne exclusive lengths
/// and three exclusive output triples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_feature_lengths_v1(
    np: usize, points: *const [f64; 3], ne: usize, edges: *const [u32; 2],
    lengths: *mut f64, summary: *mut [[f64; 3]; 3],
) -> i32 {
    if !(1..=4_000_000).contains(&np) || !(1..=4_000_000).contains(&ne)
        || points.is_null() || edges.is_null() || lengths.is_null() || summary.is_null()
        || !points.is_aligned() || !edges.is_aligned() || !lengths.is_aligned() || !summary.is_aligned()
    {
        return INVALID;
    }
    unsafe {
        crate::spatial::feature_lengths(
            slice::from_raw_parts(points, np), slice::from_raw_parts(edges, ne),
            slice::from_raw_parts_mut(lengths, ne), &mut *summary,
        ).map_or(INVALID, |()| 1)
    }
}

/// # Safety
/// Caller provides np immutable points and ne edge rows, exclusive buffers
/// for np/6 station triples and ne band pairs, two counts and two center values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_feature_rings_v1(
    np: usize, points: *const [f64; 3], ne: usize, edges: *const [u32; 2],
    stations: *mut [f64; 3], bands: *mut [u32; 2], counts: *mut [u32; 2], center: *mut [f64; 2],
) -> i32 {
    if !(12..=4_000_000).contains(&np) || !(1..=4_000_000).contains(&ne)
        || points.is_null() || edges.is_null() || stations.is_null() || bands.is_null()
        || counts.is_null() || center.is_null() || !points.is_aligned() || !edges.is_aligned()
        || !stations.is_aligned() || !bands.is_aligned() || !counts.is_aligned() || !center.is_aligned()
    {
        return INVALID;
    }
    let report = unsafe {
        crate::spatial::feature_rings(slice::from_raw_parts(points, np), slice::from_raw_parts(edges, ne))
    };
    match report {
        Ok(Some(r)) if r.stations.len() <= np / 6 && r.bands.len() <= ne => {
            unsafe {
                slice::from_raw_parts_mut(stations, r.stations.len()).copy_from_slice(&r.stations);
                slice::from_raw_parts_mut(bands, r.bands.len()).copy_from_slice(&r.bands);
                *counts = [r.stations.len() as u32, r.bands.len() as u32];
                *center = r.center;
            }
            1 + r.axis as i32
        }
        Ok(None) => 0,
        _ => INVALID,
    }
}

/// # Safety
/// Caller provides nv points, nf face frames and ne directed endpoint pairs
/// plus exclusive output for eight triples. Coordinates are in metres.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_feature_panel_v1(
    nv: usize, nf: usize, ne: usize, points: *const [f64; 3], frames: *const [f64; 4],
    rim: *const [[f64; 3]; 2], area: f64, total: f64, out: *mut [[f64; 3]; 8],
) -> i32 {
    if [nv, nf, ne].iter().any(|n| !(1..=4_000_000).contains(n))
        || points.is_null() || frames.is_null() || rim.is_null() || out.is_null()
        || !points.is_aligned() || !frames.is_aligned() || !rim.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    let panel = unsafe {
        crate::spatial::feature_panel(
            slice::from_raw_parts(points, nv), slice::from_raw_parts(frames, nf),
            slice::from_raw_parts(rim, ne), area, total,
        )
    };
    match panel {
        Ok(Some(rows)) => {
            unsafe { *out = rows };
            1
        }
        Ok(None) => 0,
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides n immutable positions, n exclusive centered positions and
/// a disjoint triple for the component diagonal and both report scores.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_flow_detail_v1(
    n: usize, nf: usize, scene: f64, points: *const [f64; 3],
    centered: *mut [f64; 3], out: *mut [f64; 3],
) -> i32 {
    if !(1..=4_000_000).contains(&n) || !(1..=4_000_000).contains(&nf)
        || points.is_null() || centered.is_null() || out.is_null()
        || !points.is_aligned() || !centered.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    let result = unsafe {
        crate::spatial::flow_detail(
            slice::from_raw_parts(points, n), nf, scene, slice::from_raw_parts_mut(centered, n),
        )
    };
    match result {
        Ok(Some((small, row))) => {
            unsafe { *out = row };
            1 + i32::from(small)
        }
        Ok(None) => 0,
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides n immutable neighbor IDs and length/turn rows in metres
/// and degrees, plus ten exclusive result triples (neighbor, bend, mm).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_feature_rim_v1(
    n: usize, neighbors: *const u32, measures: *const [f64; 2], out: *mut [[f64; 3]; 10],
) -> i32 {
    if !(1..=4_000_000).contains(&n) || neighbors.is_null() || measures.is_null() || out.is_null()
        || !neighbors.is_aligned() || !measures.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    unsafe {
        crate::spatial::feature_rim(
            slice::from_raw_parts(neighbors, n), slice::from_raw_parts(measures, n), &mut *out,
        ).map_or(INVALID, |count| count as i32)
    }
}

/// # Safety
/// Caller provides nf immutable face frames and members, nr region ends,
/// and disjoint outputs for nr areas, nr sorted IDs, nf labels and one total.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_feature_region_areas_v1(
    nf: usize, nr: usize, frames: *const [f64; 4], members: *const u32, ends: *const u32,
    areas: *mut f64, order: *mut u32, assigned: *mut u32, total: *mut f64,
) -> i32 {
    if !(1..=4_000_000).contains(&nf) || !(1..=nf).contains(&nr)
        || frames.is_null() || members.is_null() || ends.is_null() || areas.is_null()
        || order.is_null() || assigned.is_null() || total.is_null()
        || !frames.is_aligned() || !members.is_aligned() || !ends.is_aligned() || !areas.is_aligned()
        || !order.is_aligned() || !assigned.is_aligned() || !total.is_aligned()
    {
        return INVALID;
    }
    let result = unsafe {
        crate::spatial::feature_region_areas(
            slice::from_raw_parts(frames, nf), slice::from_raw_parts(members, nf),
            slice::from_raw_parts(ends, nr), slice::from_raw_parts_mut(areas, nr),
            slice::from_raw_parts_mut(order, nr), slice::from_raw_parts_mut(assigned, nf),
        )
    };
    match result {
        Ok(value) => {
            unsafe { *total = value };
            1
        }
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides nf arities and region IDs, nc directed uses and
/// disjoint output storage for nr triangle counts and nc border triples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_feature_borders_v1(
    nf: usize, nr: usize, ne: usize, nc: usize, sizes: *const u32, regions: *const u32,
    uses: *const [u32; 2], triangles: *mut u32, rows: *mut [u32; 3],
) -> i32 {
    if !(1..=4_000_000).contains(&nc) || nf > nc / 3 || !(1..=nf).contains(&nr)
        || !(1..=nc).contains(&ne) || sizes.is_null() || regions.is_null() || uses.is_null()
        || triangles.is_null() || rows.is_null() || !sizes.is_aligned() || !regions.is_aligned()
        || !uses.is_aligned() || !triangles.is_aligned() || !rows.is_aligned()
    {
        return INVALID;
    }
    let result = unsafe {
        crate::spatial::feature_borders(
            slice::from_raw_parts(sizes, nf), slice::from_raw_parts(regions, nf),
            slice::from_raw_parts(uses, nc), ne, slice::from_raw_parts_mut(triangles, nr),
            slice::from_raw_parts_mut(rows, nc),
        )
    };
    result.map_or(INVALID, |n| n as i32)
}

/// # Safety
/// Caller provides ne edge rows and classes, nf parts and frames, and
/// exclusive writable buffers of nf member IDs and nf region ends.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_feature_regions_v1(
    nf: usize, ne: usize, edges: *const [u32; 4], classes: *const u8,
    parts: *const u32, frames: *const [f64; 4], members: *mut u32, ends: *mut u32,
) -> i32 {
    if !(1..=4_000_000).contains(&nf) || !(1..=4_000_000).contains(&ne)
        || edges.is_null() || classes.is_null() || parts.is_null() || frames.is_null()
        || members.is_null() || ends.is_null() || !edges.is_aligned() || !parts.is_aligned()
        || !frames.is_aligned() || !members.is_aligned() || !ends.is_aligned()
    {
        return INVALID;
    }
    unsafe {
        crate::spatial::feature_regions(
            slice::from_raw_parts(edges, ne), slice::from_raw_parts(classes, ne),
            slice::from_raw_parts(parts, nf), slice::from_raw_parts(frames, nf),
            slice::from_raw_parts_mut(members, nf), slice::from_raw_parts_mut(ends, nf),
        ).map_or(INVALID, |n| n as i32)
    }
}

/// # Safety
/// Caller provides ne edge rows and classes, ns ordered seed rows,
/// nf exclusive member slots and ns exclusive end slots.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_feature_patches_v1(
    nf: usize, ne: usize, ns: usize, edges: *const [u32; 4], classes: *const u8,
    seeds: *const [u32; 2], members: *mut u32, ends: *mut u32,
) -> i32 {
    if !(1..=4_000_000).contains(&nf) || !(1..=4_000_000).contains(&ne)
        || !(1..=nf).contains(&ns) || edges.is_null() || classes.is_null() || seeds.is_null()
        || members.is_null() || ends.is_null() || !edges.is_aligned() || !seeds.is_aligned()
        || !members.is_aligned() || !ends.is_aligned()
    {
        return INVALID;
    }
    unsafe {
        crate::spatial::feature_patches(
            slice::from_raw_parts(edges, ne), slice::from_raw_parts(classes, ne),
            slice::from_raw_parts(seeds, ns), slice::from_raw_parts_mut(members, nf),
            slice::from_raw_parts_mut(ends, ns),
        ).map_or(INVALID, |n| n as i32)
    }
}

/// # Safety
/// Caller provides np positions, nf face frames and sizes, nc ordered uses,
/// ne edge records, measurements and classes, nm patch members, n descriptors
/// and n writable result rows. All inputs are immutable through the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_feature_steps_v1(
    np: usize, nf: usize, nc: usize, ne: usize, nm: usize, n: usize,
    points: *const [f64; 3], frames: *const [f64; 4], sizes: *const u32, uses: *const [u32; 2],
    edges: *const [u32; 4], measured: *const [f64; 2], classes: *const u8,
    members: *const u32, patches: *const [u32; 2], out: *mut [f64; 4],
) -> i32 {
    if np == 0 || np > 4_000_000 || nc > 4_000_000 || nf > nc / 3 || ne == 0 || ne > nc
        || n == 0 || n > nm || nm > nf
        || points.is_null() || frames.is_null() || sizes.is_null() || uses.is_null()
        || edges.is_null() || measured.is_null() || classes.is_null()
        || members.is_null() || patches.is_null() || out.is_null()
        || !points.is_aligned() || !frames.is_aligned() || !sizes.is_aligned() || !uses.is_aligned()
        || !edges.is_aligned() || !measured.is_aligned()
        || !members.is_aligned() || !patches.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    let study = unsafe {
        crate::spatial::FeatureSteps {
            points: slice::from_raw_parts(points, np),
            frames: slice::from_raw_parts(frames, nf),
            sizes: slice::from_raw_parts(sizes, nf),
            uses: slice::from_raw_parts(uses, nc),
            edges: slice::from_raw_parts(edges, ne),
            measured: slice::from_raw_parts(measured, ne),
            classes: slice::from_raw_parts(classes, ne),
        }
    };
    study.classify(
        unsafe { slice::from_raw_parts(members, nm) }, unsafe { slice::from_raw_parts(patches, n) },
        unsafe { slice::from_raw_parts_mut(out, n) },
    ).map_or(INVALID, |()| 1)
}

/// # Safety
/// Caller provides n immutable samples, n exclusive centered rows and one origin.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_feature_center_v1(
    n: usize, points: *const [f64; 3], centered: *mut [f64; 3], origin: *mut [f64; 3],
) -> i32 {
    if !(1..=4_000_001).contains(&n) || points.is_null() || centered.is_null() || origin.is_null()
        || !points.is_aligned() || !centered.is_aligned() || !origin.is_aligned()
    {
        return INVALID;
    }
    match crate::spatial::feature_center(
        unsafe { slice::from_raw_parts(points, n) }, unsafe { slice::from_raw_parts_mut(centered, n) },
    ) {
        Ok(value) => {
            unsafe { origin.write(value) };
            1
        }
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides nr rail keys, nf incident face sizes, nc ordered edge keys
/// and lengths, and two exclusive metre measurements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_flow_support_v1(
    nr: usize, run: *const [u32; 2], nf: usize, sizes: *const u32,
    nc: usize, edges: *const [u32; 2], lengths: *const f64, out: *mut [f64; 2],
) -> i32 {
    if nr < 3 || nr > nc || nf == 0 || nf > nc / 3 || nc > 4_000_000
        || run.is_null() || sizes.is_null() || edges.is_null() || lengths.is_null() || out.is_null()
        || !run.is_aligned() || !sizes.is_aligned() || !edges.is_aligned()
        || !lengths.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    match crate::spatial::flow_support(
        unsafe { slice::from_raw_parts(run, nr) }, unsafe { slice::from_raw_parts(sizes, nf) },
        unsafe { slice::from_raw_parts(edges, nc) }, unsafe { slice::from_raw_parts(lengths, nc) },
    ) {
        Ok(Some(pair)) => {
            unsafe { out.write(pair) };
            1
        }
        Ok(None) => 0,
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides n immutable counts, m ordered lengths in metres
/// and n disjoint output totals in metres.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_edge_totals_v1(
    n: usize, sizes: *const u32, m: usize, lengths: *const f64, totals: *mut f64,
) -> i32 {
    if n == 0 || n > m || m > 4_000_000 || sizes.is_null() || lengths.is_null() || totals.is_null()
        || !sizes.is_aligned() || !lengths.is_aligned() || !totals.is_aligned()
    {
        return INVALID;
    }
    let result = unsafe {
        crate::spatial::edge_totals(
            slice::from_raw_parts(sizes, n), slice::from_raw_parts(lengths, m),
            slice::from_raw_parts_mut(totals, n),
        )
    };
    result.map_or(INVALID, |_| 1)
}

/// # Safety
/// Caller provides n pairs of endpoints and segment counts, m ordered metre
/// lengths and n exclusive [axis X, Y, Z, median pitch in mm] rows.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_flow_measures_v1(
    n: usize, ends: *const [[f64; 3]; 2], sizes: *const u32,
    m: usize, lengths: *const f64, out: *mut [f64; 4],
) -> i32 {
    if n == 0 || m > 4_000_000 || n > m / 2
        || ends.is_null() || sizes.is_null() || lengths.is_null() || out.is_null()
        || !ends.is_aligned() || !sizes.is_aligned() || !lengths.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    match crate::spatial::flow_measures(
        unsafe { slice::from_raw_parts(ends, n) },
        unsafe { slice::from_raw_parts(sizes, n) },
        unsafe { slice::from_raw_parts(lengths, m) },
        unsafe { slice::from_raw_parts_mut(out, n) },
    ) {
        Ok(()) => 1,
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides n XYZ points, three principal axes, n exclusive counts
/// and two exclusive doubles for axial span (m) and station pitch (mm).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_flow_sections_v1(
    n: usize, points: *const [f64; 3], axes: *const [[f64; 3]; 3],
    counts: *mut u32, out: *mut [f64; 2],
) -> i32 {
    if n == 0 || n > 4_000_000 || points.is_null() || axes.is_null() || counts.is_null()
        || out.is_null() || !points.is_aligned() || !axes.is_aligned()
        || !counts.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    match crate::spatial::flow_sections(
        unsafe { slice::from_raw_parts(points, n) }, unsafe { axes.read() },
        unsafe { slice::from_raw_parts_mut(counts, n) },
    ) {
        Ok((span, slender, bands)) => {
            let (code, pitch) = bands.unwrap_or((usize::from(slender), 0.));
            unsafe { out.write([span, pitch]) };
            code as i32
        }
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides n selected IDs, m incident edge keys and metre lengths,
/// and two exclusive doubles for pitch in mm and optional support ratio.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_flow_spacing_v1(
    n: usize, selected: *const u32, m: usize, edges: *const [u32; 2],
    lengths: *const f64, out: *mut f64,
) -> i32 {
    if n == 0 || n > 4_000_000 || m > 4_000_000
        || selected.is_null() || edges.is_null() || lengths.is_null() || out.is_null()
        || !selected.is_aligned() || !edges.is_aligned() || !lengths.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    match crate::spatial::flow_spacing(
        unsafe { slice::from_raw_parts(selected, n) },
        unsafe { slice::from_raw_parts(edges, m) },
        unsafe { slice::from_raw_parts(lengths, m) },
    ) {
        Ok((pitch, ratio)) => {
            unsafe { out.cast::<[f64; 2]>().write([pitch, ratio.unwrap_or(0.)]) };
            if ratio.is_some() { 2 } else { 1 }
        }
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides width*height luma and depth planes, twice-resolution
/// face grids, one owner per face, and exclusive output counts and lead.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_owner_trace_v1(
    width: usize, height: usize, target: *const i32, scene: *const i32,
    faces: usize, owners: *const u32, subject: u32,
    solo: *const u8, full: *const u8, back: *const f64, front: *const f64,
    out: *mut [u32; 14], lead: *mut f64,
) -> i32 {
    if !(1..=4096).contains(&width) || !(1..=4096).contains(&height)
        || faces > MAX_CORNERS || subject as usize >= faces
        || target.is_null() || !target.is_aligned() || scene.is_null() || !scene.is_aligned()
        || owners.is_null() || !owners.is_aligned() || solo.is_null() || full.is_null()
        || back.is_null() || !back.is_aligned() || front.is_null() || !front.is_aligned()
        || out.is_null() || !out.is_aligned() || lead.is_null() || !lead.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let n = width * height;
        let grid = crate::spatial::FaceSamples {
            width: width * 2, height: height * 2, samples_per_pixel: 2,
            labels: unsafe { slice::from_raw_parts(scene, n * 4) },
        };
        let limits = crate::spatial::TraceLimits {
            min_rows: 18, min_gain: 5, min_signal: 4, score_cap: 32, cover_bonus: 16, probe_steps: 5,
        };
        let result = unsafe {
            grid.owner_trace(
                slice::from_raw_parts(target, n * 4), slice::from_raw_parts(owners, faces), subject,
                [slice::from_raw_parts(solo, n), slice::from_raw_parts(full, n)], &limits,
            )
        };
        let Ok(value) = result else { return INVALID };
        let Some(hit) = value else { return 0 };
        let [x, y] = hit.opposite;
        let i = y * width + x;
        let Ok(distance) = hit.projected_lead(
            unsafe { *back.add(i) }, unsafe { *front.add(i) }, 1000., 2,
        ) else { return INVALID };
        let (neighbor, local) = hit.neighbor.unwrap_or((usize::MAX, usize::MAX));
        let [px, py] = hit.probe.unwrap_or([usize::MAX; 2]);
        unsafe {
            out.write([
                hit.pixel[0] as u32, hit.pixel[1] as u32, hit.face as u32,
                hit.length as u32, hit.covered as u32, hit.luma[0].into(), hit.luma[1].into(),
                hit.contrast[0].into(), hit.contrast[1].into(), neighbor as u32, local as u32,
                px as u32, py as u32, u32::from(distance.is_some()),
            ]);
            lead.write(distance.unwrap_or_default());
        }
        1
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides two equal signed label rasters, one owner per scene face,
/// one flag per owner, and optionally a near distance and exclusive hidden mask.
/// Output buffers hold five owner indices and seven doubles (visible, blocked, near).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_owner_exposure_v1(
    width: usize, height: usize, target: *const i32, scene: *const i32,
    faces: usize, owners: *const u32, count: usize, active: *const u8, near: *const f64,
    hidden: *mut u8, samples: *mut u32, ids: *mut u32, report: *mut f64,
) -> i32 {
    if !(1..=8192).contains(&width) || !(1..=8192).contains(&height)
        || faces > MAX_CORNERS || count > faces || owners.is_null() || !owners.is_aligned()
        || target.is_null() || !target.is_aligned() || scene.is_null() || !scene.is_aligned()
        || active.is_null() || !near.is_aligned() || samples.is_null() || !samples.is_aligned()
        || ids.is_null() || !ids.is_aligned() || report.is_null() || !report.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let n = width * height;
        let grid = crate::spatial::FaceSamples {
            width, height, samples_per_pixel: 1,
            labels: unsafe { slice::from_raw_parts(scene, n) },
        };
        let mask = if hidden.is_null() { None } else {
            Some(unsafe { slice::from_raw_parts_mut(hidden, n) })
        };
        let result = unsafe {
            grid.owner_exposure(
                slice::from_raw_parts(target, n), slice::from_raw_parts(owners, faces),
                slice::from_raw_parts(active, count), mask, 5, 1,
            )
        };
        let Ok(value) = result else { return INVALID };
        if !near.is_null() && value.samples > 0 {
            let Ok(Some(depth)) = crate::spatial::measured_step(unsafe { *near }, 1000., 0., 3, None)
                else { return INVALID };
            unsafe { report.add(6).write(depth) };
        }
        unsafe {
            samples.write(value.samples as u32);
            report.write(value.visible);
            for (i, &(id, pct)) in value.blocked.iter().enumerate() {
                ids.add(i).write(id as u32);
                report.add(i + 1).write(pct);
            }
        }
        value.blocked.len() as i32
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides width*height signed labels, one owner per face,
/// one proximity rank per owner, three alpha bytes, three exclusive
/// output indices and three disjoint width*height output planes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_focus_owners_v1(
    width: usize, height: usize, labels: *const i32, faces: usize, owners: *const u32,
    count: usize, priority: *const u32, subject: usize, support: usize, alpha: *const u8,
    selected: *mut u32, masks: *mut u8,
) -> i32 {
    if !(1..=8192).contains(&width) || !(1..=8192).contains(&height)
        || faces > MAX_CORNERS || count > faces || subject >= count || support > count
        || labels.is_null() || !labels.is_aligned() || owners.is_null() || !owners.is_aligned()
        || priority.is_null() || !priority.is_aligned() || alpha.is_null()
        || selected.is_null() || !selected.is_aligned() || masks.is_null()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let grid = crate::spatial::FaceSamples {
            width, height, samples_per_pixel: 1,
            labels: unsafe { slice::from_raw_parts(labels, width * height) },
        };
        let result = unsafe {
            grid.focus_owners(
                slice::from_raw_parts(owners, faces), slice::from_raw_parts(priority, count),
                subject, (support < count).then_some(support), 3, 16,
                slice::from_raw_parts(alpha, 3), slice::from_raw_parts_mut(masks, width * height * 3),
            )
        };
        let Ok(indices) = result else { return INVALID };
        for (i, &id) in indices.iter().enumerate() {
            unsafe { selected.add(i).write(id as u32) };
        }
        indices.len() as i32
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides m pairs of rail IDs, n signed angles and n exclusive triples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_flow_runs_v1(
    m: usize, links: *const [u32; 2], n: usize, folds: *const f64, out: *mut [u32; 3],
) -> i32 {
    if m == 0 || m > 2_000_000 || n == 0 || n > 2 * m || n > 4_000_000
        || links.is_null() || folds.is_null() || out.is_null()
        || !links.is_aligned() || !folds.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    match crate::spatial::flow_runs(
        unsafe { slice::from_raw_parts(links, m) },
        unsafe { slice::from_raw_parts(folds, n) },
        unsafe { slice::from_raw_parts_mut(out, n) },
    ) {
        Ok(()) => 1,
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides np XYZ rows, n quads of edge pairs and lengths, and n exclusive bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_flow_rails_v1(
    np: usize, points: *const [f64; 3], n: usize, edges: *const [[u32; 2]; 4],
    lengths: *const [f64; 4], extent: f64, out: *mut u8,
) -> i32 {
    if np == 0 || np > 4_000_000 || n == 0 || n > 1_000_000
        || points.is_null() || edges.is_null() || lengths.is_null() || out.is_null()
        || !points.is_aligned() || !edges.is_aligned() || !lengths.is_aligned()
    {
        return INVALID;
    }
    match crate::spatial::flow_rails(
        unsafe { slice::from_raw_parts(points, np) },
        unsafe { slice::from_raw_parts(edges, n) },
        unsafe { slice::from_raw_parts(lengths, n) }, extent,
        unsafe { slice::from_raw_parts_mut(out, n) },
    ) {
        Ok(()) => 1,
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides nf polygon sizes, nc vertex IDs, optionally nc ordered
/// [low, high, face, forward] uses, 2*nc disjoint IDs and nc result triples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_flow_paths_v1(
    nf: usize, sizes: *const u32, nc: usize, labels: *const u32,
    owners: *const [u32; 4], out: *mut u32, rows: *mut [u32; 3],
) -> i32 {
    if nf == 0 || nf > nc / 3 || nc > 4_000_000
        || sizes.is_null() || labels.is_null() || out.is_null() || rows.is_null()
        || !sizes.is_aligned() || !labels.is_aligned() || (!owners.is_null() && !owners.is_aligned())
        || !out.is_aligned() || !rows.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let sizes = unsafe { slice::from_raw_parts(sizes, nf) };
        if sizes.iter().map(|&s| u64::from(s)).sum::<u64>() != nc as u64 {
            return INVALID;
        }
        let labels: Vec<_> = unsafe { slice::from_raw_parts(labels, nc) }
            .iter().map(|&v| v as usize).collect();
        let mut rest = labels.as_slice();
        let faces: Vec<_> = sizes.iter().map(|&n| {
            let (face, tail) = rest.split_at(n as usize);
            rest = tail;
            face
        }).collect();
        let uses = (!owners.is_null()).then(|| unsafe { slice::from_raw_parts(owners, nc) });
        crate::spatial::flow_paths(
            &faces, uses, unsafe { slice::from_raw_parts_mut(out, 2 * nc) },
            unsafe { slice::from_raw_parts_mut(rows, nc) },
        ).map_or(INVALID, |n| n as i32)
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides np XYZ rows, nr path sizes, nc vertex IDs and nr exclusive bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_flow_axes_v1(
    np: usize, points: *const [f64; 3], nr: usize, sizes: *const u32,
    nc: usize, ids: *const u32, out: *mut u8,
) -> i32 {
    if np == 0 || np > 4_000_000 || nc > 8_000_000 || nr == 0 || nr > nc / 3
        || points.is_null() || sizes.is_null() || ids.is_null() || out.is_null()
        || !points.is_aligned() || !sizes.is_aligned() || !ids.is_aligned()
    {
        return INVALID;
    }
    match crate::spatial::flow_axes(
        unsafe { slice::from_raw_parts(points, np) },
        unsafe { slice::from_raw_parts(sizes, nr) },
        unsafe { slice::from_raw_parts(ids, nc) },
        unsafe { slice::from_raw_parts_mut(out, nr) },
    ) {
        Ok(()) => 1,
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides nc projected XYZ, nf polygon sizes and nf exclusive bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_study_outside_v1(
    nc: usize, points: *const [f64; 3], nf: usize, sizes: *const u32, side: usize, out: *mut u8,
) -> i32 {
    if nc > 6_000_000 || nf == 0 || nf > 1_000_000 || nf > nc / 3
        || points.is_null() || sizes.is_null() || out.is_null()
        || !points.is_aligned() || !sizes.is_aligned()
    {
        return INVALID;
    }
    match crate::spatial::study_outside(
        unsafe { slice::from_raw_parts(points, nc) },
        unsafe { slice::from_raw_parts(sizes, nf) }, side,
        unsafe { slice::from_raw_parts_mut(out, nf) },
    ) {
        Ok(()) => 1,
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides width*height labels, n adjacent faces and one exclusive XY pair.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_target_sample_v1(
    width: usize, height: usize, labels: *const i32, face: i32,
    n: usize, adjacent: *const i32, required: u32, xy: *mut [usize; 2],
) -> i32 {
    if !(1..=8192).contains(&width) || !(1..=8192).contains(&height)
        || n > MAX_CORNERS || required > 1 || labels.is_null() || !labels.is_aligned()
        || adjacent.is_null() || !adjacent.is_aligned() || xy.is_null() || !xy.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let grid = crate::spatial::FaceSamples {
            width, height, samples_per_pixel: 1,
            labels: unsafe { slice::from_raw_parts(labels, width * height) },
        };
        let neighbors = unsafe { slice::from_raw_parts(adjacent, n) };
        match grid.target_sample(face, neighbors, 4, required != 0) {
            Ok(Some(point)) => { unsafe { xy.write(point) }; 1 }
            Ok(None) => 0,
            Err(_) => INVALID,
        }
    }).unwrap_or(INVALID)
}

/// # Safety
/// Both input buffers must contain count aligned f32 values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_packed_samples_v1(
    count: usize, actual: *const f32, expected: *const f32, mode: u32,
) -> i32 {
    if count > 16_000_000 || mode > 2 || actual.is_null() || expected.is_null()
        || !actual.is_aligned() || !expected.is_aligned()
    {
        return -1;
    }
    let (a, b) = unsafe {
        (std::slice::from_raw_parts(actual, count), std::slice::from_raw_parts(expected, count))
    };
    let (absolute, relative) = if mode == 2 { (2e-6, 2e-7) } else { (1e-6, 0.) };
    crate::boundary::packed_samples_agree(a, b, absolute, relative, mode == 1) as i32
}

/// # Safety
/// Caller provides ns+1 and nt+1 offsets, nl labels and nm matches.
/// The disjoint output holds nc pairs of corner indices.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_corner_sources_v1(
    ns: usize, source: *const u32, nl: usize, labels: *const u32,
    nt: usize, target: *const u32, nm: usize, matches: *const [u32; 4],
    nc: usize, output: *mut [u32; 2],
) -> i32 {
    if nl > 4_000_000 || nc > 4_000_000 || ns == 0 || ns > nl / 3 || nt > nc / 3
        || nm == 0 || nm > nt || source.is_null() || labels.is_null() || target.is_null()
        || matches.is_null() || output.is_null() || !source.is_aligned() || !labels.is_aligned()
        || !target.is_aligned() || !matches.is_aligned() || !output.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let result = unsafe {
            crate::spatial::corner_sources(
                slice::from_raw_parts(source, ns + 1), slice::from_raw_parts(labels, nl),
                slice::from_raw_parts(target, nt + 1), nc, slice::from_raw_parts(matches, nm),
            )
        };
        let Ok(rows) = result else { return INVALID };
        if rows.len() > nc {
            return INVALID;
        }
        unsafe { slice::from_raw_parts_mut(output, rows.len()).copy_from_slice(&rows) };
        rows.len() as i32
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides nf polygon sizes and slots and nt triangles. The disjoint
/// outputs have capacity nt triangle IDs and nf (slot, start, count) rows.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_draw_ranges_v1(
    nf: usize, sizes: *const u32, slots: *const u32, nc: usize,
    nt: usize, triangles: *const [u32; 3], order: *mut u32, ranges: *mut [u32; 3],
) -> i32 {
    if !(1..=4_000_000).contains(&nc) || nf == 0 || nf > nc / 3 || nt == 0 || nt > nc
        || sizes.is_null() || slots.is_null() || triangles.is_null() || order.is_null() || ranges.is_null()
        || !sizes.is_aligned() || !slots.is_aligned() || !triangles.is_aligned()
        || !order.is_aligned() || !ranges.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let result = unsafe {
            crate::spatial::DrawRanges::from_polygons(
                slice::from_raw_parts(sizes, nf), nc, slice::from_raw_parts(triangles, nt),
                slice::from_raw_parts(slots, nf),
            )
        };
        let Ok(draw) = result else { return INVALID };
        if draw.order.len() != nt || draw.ranges.len() > nf {
            return INVALID;
        }
        unsafe {
            slice::from_raw_parts_mut(order, nt).copy_from_slice(&draw.order);
            slice::from_raw_parts_mut(ranges, draw.ranges.len()).copy_from_slice(&draw.ranges);
        }
        draw.ranges.len() as i32
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller supplies n oriented area vectors, one direction hint and a separate
/// writable result triple. Inputs and output use contiguous f64 coordinates.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_principal_normal_v1(
    n: usize, areas: *const Point, hint: *const Point, cutoff: f64, out: *mut Point,
) -> i32 {
    use crate::math::Vec3;
    if !(1..=MAX_CORNERS).contains(&n) || areas.is_null() || hint.is_null() || out.is_null()
        || !areas.is_aligned() || !hint.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let vectors: Vec<_> = unsafe { slice::from_raw_parts(areas, n) }
            .iter().copied().map(Vec3::from_array).collect();
        let cue = Vec3::from_array(unsafe { *hint });
        let Ok(axis) = crate::face_fit::principal_normal(&vectors, cue, cutoff) else {
            return INVALID;
        };
        unsafe { out.write(axis.to_array()) };
        1
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller owns np positions, nf sizes, nc vertex labels and nc UV samples.
/// When present, flags contains nc outgoing edge masks. Inputs remain immutable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_indexed_charts_v1(
    np: usize, nf: usize, nc: usize,
    points: *const Point, sizes: *const u32, ids: *const u32,
    uv: *const [f32; 2], flags: *const u32,
) -> i32 {
    if np == 0 || np > MAX_CORNERS || nf == 0 || nf > nc / 3 || nc > MAX_CORNERS
        || points.is_null() || sizes.is_null() || ids.is_null() || uv.is_null()
        || !points.is_aligned() || !sizes.is_aligned() || !ids.is_aligned()
        || !uv.is_aligned() || !flags.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let sizes = unsafe { slice::from_raw_parts(sizes, nf) };
        if !valid_sizes(sizes, nc) {
            return INVALID;
        }
        let points = unsafe { slice::from_raw_parts(points, np) };
        let ids = unsafe { slice::from_raw_parts(ids, nc) };
        let uv = unsafe { slice::from_raw_parts(uv, nc) };
        let seams = if flags.is_null() {
            vec![false; nc]
        } else {
            unsafe { slice::from_raw_parts(flags, nc) }.iter().map(|&f| f & 2 != 0).collect()
        };
        let mut mesh = crate::PolyMesh::new();
        mesh.verts = points.iter().copied().map(crate::math::Vec3::from_array).collect();
        let mut rest = ids;
        for &n in sizes {
            let (face, tail) = rest.split_at(n as usize);
            rest = tail;
            let row: smallvec::SmallVec<[usize; 4]> = face.iter().map(|&v| v as usize).collect();
            mesh.add_face(row, 0, None);
        }
        crate::uv::indexed_islands(&mesh, uv, &seams).map_or(INVALID, |groups| groups.len() as i32)
    }).unwrap_or(INVALID)
}

pub(crate) fn field_triangles(points: &[Point]) -> Vec<[usize; 3]> {
    if !(3..=256).contains(&points.len()) || !points.iter().flatten().all(|v| v.abs() < 1e9) {
        return Vec::new();
    }
    crate::boundary::CornerTriangulator::default().triangles(points)
        .map(|rows| rows.into_vec()).unwrap_or_default()
}

/// # Safety
/// Caller provides np XYZ positions, nr widths, nc vertex IDs, optionally
/// four filter values, and nr disjoint output rows of seven doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_relative_features_v1(
    mode: u32, np: usize, nr: usize, nc: usize,
    points: *const Point, sizes: *const u32, ids: *const u32,
    filter: *const [f64; 4], out: *mut [f64; 7],
) -> i32 {
    if !(1..=3).contains(&mode) || !(1..=MAX_CORNERS).contains(&np)
        || nr == 0 || nr > nc || nc > MAX_CORNERS
        || points.is_null() || sizes.is_null() || ids.is_null() || out.is_null()
        || !points.is_aligned() || !sizes.is_aligned() || !ids.is_aligned()
        || !filter.is_aligned() || !out.is_aligned() || (!filter.is_null() && mode != 3)
    {
        return INVALID;
    }
    catch_unwind(|| {
        let points = unsafe { slice::from_raw_parts(points, np) };
        let sizes = unsafe { slice::from_raw_parts(sizes, nr) };
        let ids = unsafe { slice::from_raw_parts(ids, nc) };
        let window = unsafe { filter.as_ref() }.map(|&[x, y, z, radius]| ([x, y, z], radius));
        let basis = match crate::spatial::RelativeBasis::from_points(points) {
            Ok(basis) => basis,
            Err(_) => return INVALID,
        };
        let mut start = 0;
        let mut row = Vec::new();
        for (i, &size) in sizes.iter().enumerate() {
            if size.min(3) != mode || size as usize > nc - start {
                return INVALID;
            }
            let end = start + size as usize;
            row.clear();
            for &id in &ids[start..end] {
                let Some(&point) = points.get(id as usize) else { return INVALID; };
                row.push(point);
            }
            let Ok(feature) = basis.describe(&row, window) else { return INVALID; };
            unsafe { out.add(i).write(feature.unwrap_or([-1.; 7])); }
            start = end;
        }
        if start != nc { return INVALID; }
        1
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides 15 frame doubles, four sample doubles and four disjoint output doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_line_witness_v1(
    frame: *const [f64; 15], sample: *const [f64; 4], out: *mut [f64; 4],
) -> i32 {
    use crate::{math::Vec3, spatial::WitnessSampling};
    if frame.is_null() || sample.is_null() || out.is_null()
        || !frame.is_aligned() || !sample.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    let p = unsafe { &*frame };
    let axes = [[p[0], p[1], p[2]], [p[3], p[4], p[5]], [p[6], p[7], p[8]]];
    let center = Vec3::new(p[9], p[10], p[11]);
    match WitnessSampling::line_witness(axes, center, p[12], p[13], p[14], unsafe { *sample }) {
        Ok(value) => {
            unsafe { *out = value };
            1
        }
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides n XYZ triples, three camera axes and four disjoint output doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_study_frame_v1(
    n: usize, points: *const [f64; 3], axes: *const [[f64; 3]; 3], out: *mut [f64; 4],
) -> i32 {
    if n == 0 || n > isize::MAX as usize / std::mem::size_of::<[f64; 3]>()
        || points.is_null() || axes.is_null() || out.is_null()
        || !points.is_aligned() || !axes.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    let rows = unsafe { slice::from_raw_parts(points, n) };
    match crate::spatial::WitnessFit::study_frame(rows, unsafe { *axes }) {
        Ok(value) => {
            unsafe { *out = value };
            1
        }
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides n dense labels (vertices then edits), nf polygon sizes,
/// nc indices, nf exclusive flags and an exclusive array of 128 witnesses.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_review_patch_v1(
    nv: usize, n: usize, labels: *const u32, nf: usize, sizes: *const u32,
    nc: usize, corners: *const u32, adjacent: *mut u8, witnesses: *mut [u32; 128],
) -> i32 {
    if n > 1_000_000 || nc > MAX_CORNERS || nf > nc / 3
        || labels.is_null() || sizes.is_null() || corners.is_null()
        || adjacent.is_null() || witnesses.is_null() || !labels.is_aligned()
        || !sizes.is_aligned() || !corners.is_aligned() || !witnesses.is_aligned()
    {
        return INVALID;
    }
    let result = unsafe {
        crate::spatial::WitnessSampling::review_patch(
            slice::from_raw_parts(labels, n), nv, slice::from_raw_parts(sizes, nf),
            slice::from_raw_parts(corners, nc), slice::from_raw_parts_mut(adjacent, nf),
            &mut *witnesses,
        )
    };
    result.map_or(INVALID, |count| count as i32)
}

/// # Safety
/// Caller provides width*height labels, n face indices, n exclusive counts
/// and an exclusive byte mask of length m (zero, raw or resolved).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_review_coverage_v1(
    width: usize, height: usize, step: usize, labels: *const i32,
    n: usize, faces: *const i32, counts: *mut u32, m: usize, mask: *mut u8,
) -> i32 {
    let Some(area) = width.checked_mul(height) else { return INVALID };
    if area > 8192 * 8192 || m > area || n > MAX_CORNERS
        || labels.is_null() || faces.is_null() || counts.is_null() || mask.is_null()
        || !labels.is_aligned() || !faces.is_aligned() || !counts.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let grid = crate::spatial::FaceSamples {
            width, height, samples_per_pixel: step,
            labels: unsafe { slice::from_raw_parts(labels, area) },
        };
        let result = unsafe {
            grid.review_coverage(
                slice::from_raw_parts(faces, n), slice::from_raw_parts_mut(counts, n),
                slice::from_raw_parts_mut(mask, m),
            )
        };
        result.map_or(INVALID, |hits| hits as i32)
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides two square byte masks, optional exclusive side² codes,
/// one f64 score and four aligned exclusive usize crop edges.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_review_overlap_v1(
    side: usize, first: *const u8, second: *const u8, classes: *mut u8,
    score: *mut f64, crop: *mut usize,
) -> i32 {
    if side == 0 || side > 8192 || first.is_null() || second.is_null()
        || score.is_null() || crop.is_null() || !score.is_aligned() || !crop.is_aligned()
    {
        return INVALID;
    }
    let area = side * side;
    let classes = if classes.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts_mut(classes, area) })
    };
    match crate::spatial::review_overlap(
        side, unsafe { slice::from_raw_parts(first, area) },
        unsafe { slice::from_raw_parts(second, area) }, classes,
    ) {
        Ok(Some((iou, bounds))) => {
            unsafe {
                score.write(iou);
                crop.copy_from_nonoverlapping(bounds.as_ptr(), 4);
            }
            1
        }
        Ok(None) => 0,
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides a square winner plane, n projected pairs, n support
/// counts (one for edit), m face IDs and n disjoint output triples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_review_hits_v1(
    mode: u32, width: usize, ids: *const i32, n: usize, xy: *const [f64; 2],
    counts: *const u32, m: usize, support: *const i32, output: *mut [i32; 3],
) -> i32 {
    use crate::spatial::ReviewProbe;
    let probe = match mode {
        0 => ReviewProbe::Locator,
        1 => ReviewProbe::Edit,
        2 => ReviewProbe::Photo,
        _ => return INVALID,
    };
    let Some(area) = width.checked_mul(width) else { return INVALID };
    if area > isize::MAX as usize / std::mem::size_of::<i32>()
        || n > 4_000_000 || m > isize::MAX as usize / std::mem::size_of::<i32>()
        || ids.is_null() || xy.is_null() || counts.is_null() || support.is_null() || output.is_null()
        || !ids.is_aligned() || !xy.is_aligned() || !counts.is_aligned()
        || !support.is_aligned() || !output.is_aligned()
    {
        return INVALID;
    }
    let result = unsafe {
        crate::spatial::WitnessSampling::review_hits(
            width, slice::from_raw_parts(ids, area), slice::from_raw_parts(xy, n),
            slice::from_raw_parts(counts, if probe == ReviewProbe::Edit { 1 } else { n }),
            slice::from_raw_parts(support, m), probe, slice::from_raw_parts_mut(output, n),
        )
    };
    result.map_or(INVALID, |count| count as i32)
}

/// # Safety
/// Caller provides width * height i32 labels, optionally as many hidden
/// bytes, and three disjoint output words. Zero means no stable pixel.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_pick_anchor_v1(
    width: usize, height: usize, ids: *const i32, hidden: *const u8,
    x: usize, y: usize, out: *mut [usize; 3],
) -> i32 {
    let Some(n) = width.checked_mul(height) else { return INVALID };
    if n == 0 || n > isize::MAX as usize / std::mem::size_of::<i32>()
        || ids.is_null() || !ids.is_aligned() || out.is_null() || !out.is_aligned()
    {
        return INVALID;
    }
    let labels = unsafe { slice::from_raw_parts(ids, n) };
    let mask = (!hidden.is_null()).then(|| unsafe { slice::from_raw_parts(hidden, n) });
    match crate::spatial::WitnessSampling::pick_anchor(labels, width, height, [x, y], mask) {
        Ok(Some(([col, row], covered))) => {
            unsafe { out.write([col, row, usize::from(covered)]) };
            1
        }
        Ok(None) => 0,
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides nf polygon sizes and owners, and disjoint output
/// buffers of np owner pairs, nf face pairs and nc corner indices.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_assembly_order_v1(
    nf: usize, sizes: *const u32, owners: *const u32, np: usize, nc: usize,
    ends: *mut [u32; 2], faces: *mut [u32; 2], corners: *mut u32,
) -> i32 {
    if np == 0 || np > nf || nf > nc / 3 || nc > u32::MAX as usize
        || nc > isize::MAX as usize / std::mem::size_of::<u32>()
        || sizes.is_null() || owners.is_null() || ends.is_null() || faces.is_null() || corners.is_null()
        || !sizes.is_aligned() || !owners.is_aligned() || !ends.is_aligned()
        || !faces.is_aligned() || !corners.is_aligned()
    {
        return INVALID;
    }
    let ordered = unsafe {
        crate::spatial::AssemblyOrder::write(
            slice::from_raw_parts(sizes, nf),
            slice::from_raw_parts(owners, nf),
            slice::from_raw_parts_mut(ends, np),
            slice::from_raw_parts_mut(faces, nf),
            slice::from_raw_parts_mut(corners, nc),
        )
    };
    if ordered.is_ok() { 1 } else { INVALID }
}

/// # Safety
/// Caller provides width * height signed labels and exclusive code-strength
/// output pairs, n owners, m sorted face-pair keys and m signed angles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_review_curvature_v1(
    width: usize, height: usize, labels: *const i32, n: usize, owners: *const i32,
    m: usize, keys: *const i64, angles: *const f64, out: *mut [u8; 2],
) -> i32 {
    let Some(area) = width.checked_mul(height) else { return INVALID };
    if area > 8192 * 8192 || n > 4_000_000 / 3 || m > 4_000_000
        || labels.is_null() || owners.is_null() || keys.is_null() || angles.is_null()
        || out.is_null() || !labels.is_aligned() || !owners.is_aligned()
        || !keys.is_aligned() || !angles.is_aligned()
    {
        return INVALID;
    }
    let grid = crate::spatial::FaceSamples {
        width, height, samples_per_pixel: 1,
        labels: unsafe { slice::from_raw_parts(labels, area) },
    };
    let result = unsafe {
        grid.review_curvature(
            slice::from_raw_parts(owners, n), slice::from_raw_parts(keys, m),
            slice::from_raw_parts(angles, m), slice::from_raw_parts_mut(out, area),
        )
    };
    result.map_or(INVALID, |_| 1)
}

/// # Safety
/// Caller provides width * height occupancy bytes and a disjoint, writable
/// output buffer of the same size, both in row-major order.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_occupied_rim_v1(
    width: usize, height: usize, occupied: *const u8, out: *mut u8,
) -> i32 {
    let Some(area) = width.checked_mul(height) else { return INVALID };
    if area == 0 || area > 8192 * 8192 || occupied.is_null() || out.is_null() {
        return INVALID;
    }
    let input = unsafe { slice::from_raw_parts(occupied, area) };
    let output = unsafe { slice::from_raw_parts_mut(out, area) };
    crate::spatial::occupied_rim(width, height, input, output).map_or(INVALID, |_| 1)
}

/// # Safety
/// Caller provides width * height signed labels and exclusive output bytes.
/// Supply n camera normals and owner IDs, or two null pointers for wire.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_review_contours_v1(
    width: usize, height: usize, labels: *const i32, n: usize, normals: *const [f64; 3],
    owners: *const i32, cosine: f64, out: *mut u8,
) -> i32 {
    let Some(area) = width.checked_mul(height) else { return INVALID };
    if area > 8192 * 8192 || n > 4_000_000 / 3 || labels.is_null() || out.is_null()
        || !labels.is_aligned() || normals.is_null() != owners.is_null()
        || !normals.is_aligned() || !owners.is_aligned()
    {
        return INVALID;
    }
    let surfaces = if normals.is_null() {
        if n != 0 {
            return INVALID;
        }
        None
    } else {
        Some(unsafe { (slice::from_raw_parts(normals, n), slice::from_raw_parts(owners, n), cosine) })
    };
    let grid = crate::spatial::FaceSamples {
        width, height, samples_per_pixel: 1,
        labels: unsafe { slice::from_raw_parts(labels, area) },
    };
    grid.review_contours(surfaces, unsafe { slice::from_raw_parts_mut(out, area) })
        .map_or(INVALID, |_| 1)
}

/// # Safety
/// Caller provides a signed winner grid and five exclusive output integers
/// (face, left, top, right, bottom) in the cropped sample grid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_probe_face_v1(
    width: usize, height: usize, labels: *const i32, x: usize, y: usize, out: *mut [i32; 5],
) -> i32 {
    let Some(area) = width.checked_mul(height) else { return INVALID };
    if area > 8192 * 8192 || labels.is_null() || out.is_null()
        || !labels.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    let grid = crate::spatial::FaceSamples {
        width, height, samples_per_pixel: 2,
        labels: unsafe { slice::from_raw_parts(labels, area) },
    };
    let Ok(values) = grid.probe_face(x, y) else { return INVALID };
    unsafe { out.write(values) };
    1
}

/// # Safety
/// Caller provides width * height signed labels and n disjoint output rows
/// of count and inclusive XYXY. Discard all rows on failure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_owner_boxes_v1(
    width: usize, height: usize, labels: *const i32, n: usize, rows: *mut [u32; 5],
) -> i32 {
    let Some(area) = width.checked_mul(height) else { return INVALID };
    if area == 0 || area > 8192 * 8192 || !(1..=MAX_CORNERS).contains(&n)
        || labels.is_null() || !labels.is_aligned() || rows.is_null() || !rows.is_aligned()
    {
        return INVALID;
    }
    let grid = crate::spatial::FaceSamples {
        width, height, samples_per_pixel: 1,
        labels: unsafe { slice::from_raw_parts(labels, area) },
    };
    grid.owner_boxes(unsafe { slice::from_raw_parts_mut(rows, n) })
        .map_or(INVALID, |()| 1)
}

/// # Safety
/// Caller provides width * height signed labels and n exclusive counts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_review_counts_v1(
    width: usize, height: usize, labels: *const i32, n: usize, counts: *mut u32,
) -> i32 {
    let Some(area) = width.checked_mul(height) else { return INVALID };
    if area > 8192 * 8192 || n > MAX_CORNERS || labels.is_null() || counts.is_null()
        || !labels.is_aligned() || !counts.is_aligned()
    {
        return INVALID;
    }
    let grid = crate::spatial::FaceSamples {
        width, height, samples_per_pixel: 1,
        labels: unsafe { slice::from_raw_parts(labels, area) },
    };
    grid.review_counts(unsafe { slice::from_raw_parts_mut(counts, n) })
        .map_or(INVALID, |hits| hits as i32)
}

/// # Safety
/// Caller provides 14 frame doubles, n XY/depth/reference rows, n disjoint
/// XYZ/gap rows and seven disjoint doubles for scale and projection.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_survey_winners_v1(
    n: usize, frame: *const [f64; 14], samples: *const [f64; 4],
    output: *mut [f64; 4], projection: *mut [f64; 7],
) -> i32 {
    use crate::{math::Vec3, spatial::WitnessSampling};
    if n > 4_000_000 || frame.is_null() || samples.is_null() || output.is_null() || projection.is_null()
        || !frame.is_aligned() || !samples.is_aligned() || !output.is_aligned() || !projection.is_aligned()
    {
        return INVALID;
    }
    let p = unsafe { &*frame };
    let view = WitnessSampling {
        axes: [[p[0], p[1], p[2]], [p[3], p[4], p[5]], [p[6], p[7], p[8]]],
        center: Vec3::new(p[9], p[10], p[11]), size: p[12], span: p[13],
        camera: None, crop: [0., 0.],
    };
    let rows = unsafe { slice::from_raw_parts(samples, n) };
    let result = unsafe { slice::from_raw_parts_mut(output, n) };
    match view.survey_winners(rows, result) {
        Ok(params) => {
            unsafe { *projection = params };
            1
        }
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides n postprojection metric samples, n exclusive bytes
/// and two exclusive doubles for near and far in millimetres.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_review_depth_v1(
    n: usize, input: *const f64, output: *mut u8, range: *mut [f64; 2],
) -> i32 {
    if n == 0 || n > isize::MAX as usize / 8 || input.is_null() || output.is_null()
        || range.is_null() || !input.is_aligned() || !range.is_aligned()
    {
        return INVALID;
    }
    let result = unsafe {
        crate::spatial::WitnessMap::review_depth(
            slice::from_raw_parts(input, n), slice::from_raw_parts_mut(output, n),
        )
    };
    match result {
        Ok(Some(mm)) => { unsafe { range.write(mm) }; 1 }
        Ok(None) => 0,
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides two n-pixel byte rasters, optionally two masks of n
/// bytes, and three exclusive output counts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_review_delta_v1(
    n: usize, channels: usize, left: *const u8, right: *const u8, first: *const u8,
    second: *const u8, scoped: u32, out: *mut [u32; 3],
) -> i32 {
    if n > 8192 * 8192 || !matches!(channels, 3 | 4) || scoped > 1
        || left.is_null() || right.is_null() || first.is_null() != second.is_null()
        || out.is_null() || !out.is_aligned()
    {
        return INVALID;
    }
    let masks = if first.is_null() {
        None
    } else {
        Some(unsafe { (slice::from_raw_parts(first, n), slice::from_raw_parts(second, n)) })
    };
    let result = unsafe {
        crate::spatial::review_delta(
            slice::from_raw_parts(left, n * channels), slice::from_raw_parts(right, n * channels),
            channels, masks, scoped != 0,
        )
    };
    let Ok(values) = result else { return INVALID };
    unsafe { out.write(values) };
    1
}

/// # Safety
/// Caller provides width * height winners, a half-resolution mask, n face
/// owners, m signed hinge triples and four exclusive output doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_fold_lengths_v1(
    width: usize, height: usize, labels: *const i32, mask: *const u8,
    n: usize, owners: *const u32, m: usize, hinges: *const [i32; 3], out: *mut [f64; 4],
) -> i32 {
    let Some(area) = width.checked_mul(height) else { return INVALID };
    if area > 8192 * 8192 || n > MAX_CORNERS || m > MAX_CORNERS
        || labels.is_null() || mask.is_null() || owners.is_null() || hinges.is_null()
        || out.is_null() || !labels.is_aligned() || !owners.is_aligned()
        || !hinges.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    let grid = crate::spatial::FaceSamples {
        width, height, samples_per_pixel: 2,
        labels: unsafe { slice::from_raw_parts(labels, area) },
    };
    let result = unsafe {
        grid.fold_lengths(slice::from_raw_parts(mask, area / 4), slice::from_raw_parts(owners, n),
                          slice::from_raw_parts(hinges, m))
    };
    let Ok(values) = result else { return INVALID };
    unsafe { out.write(values) };
    1
}

/// # Safety
/// Caller provides width * height grayscale bytes. With null mask, out
/// points to eight exclusive byte planes. Otherwise mask is one byte plane,
/// field is eight double planes and out is one exclusive double plane.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_directional_field_v1(
    width: usize, height: usize, grey: *const u8, mask: *const u8,
    field: *const f64, out: *mut u8,
) -> i32 {
    use crate::spatial::WitnessMap;
    if !(2..=420).contains(&width) || !(2..=420).contains(&height)
        || grey.is_null() || out.is_null()
    {
        return INVALID;
    }
    let n = width * height;
    let grey = unsafe { slice::from_raw_parts(grey, n) };
    if mask.is_null() {
        if !field.is_null() {
            return INVALID;
        }
        let layers = unsafe { slice::from_raw_parts_mut(out, 8 * n) };
        return WitnessMap::directional_planes(grey, width, layers).map_or(INVALID, |_| 1);
    }
    let out = out.cast::<f64>();
    if field.is_null() || !field.is_aligned() || !out.is_aligned() {
        return INVALID;
    }
    let samples = unsafe {
        WitnessMap::directional_samples(
            grey, width, slice::from_raw_parts(mask, n), slice::from_raw_parts(field, 8 * n),
        )
    };
    let Ok(values) = samples else { return INVALID };
    unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), out, values.len()) };
    values.len() as i32
}

/// # Safety
/// Caller provides width * height mask bytes and as many exclusive XY rows.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_silhouette_samples_v1(
    width: usize, height: usize, source_width: usize, source_height: usize,
    mask: *const u8, out: *mut [f64; 2],
) -> i32 {
    if !(1..=420).contains(&width) || !(1..=420).contains(&height)
        || mask.is_null() || out.is_null() || !out.is_aligned()
    {
        return INVALID;
    }
    let mask = unsafe { slice::from_raw_parts(mask, width * height) };
    let Ok(points) = crate::spatial::SilhouetteProfile::source_samples(
        mask, [width, height], [source_width, source_height],
    ) else { return INVALID };
    unsafe { std::ptr::copy_nonoverlapping(points.as_ptr(), out, points.len()) };
    points.len() as i32
}

/// # Safety
/// Supply capacity exclusive rows of seven doubles. A null pose selects
/// initial directions, otherwise supply seven readable pose doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_camera_candidates_v1(
    anchors: u32, radius: f64, span: f64, pose: *const [f64; 7], step: f64,
    axis: usize, capacity: usize, out: *mut [f64; 7],
) -> i32 {
    use crate::spatial::WitnessMap;
    if anchors > 1 || out.is_null() || !out.is_aligned() || !pose.is_aligned() {
        return INVALID;
    }
    let result = if pose.is_null() {
        WitnessMap::camera_seeds(anchors != 0, radius)
    } else {
        WitnessMap::camera_neighbors(
            unsafe { *pose }, radius, span, step, (anchors == 0).then_some(axis),
        )
    };
    let Ok(rows) = result else { return INVALID };
    if rows.len() > capacity {
        return INVALID;
    }
    unsafe { std::ptr::copy_nonoverlapping(rows.as_ptr(), out, rows.len()) };
    rows.len() as i32
}

/// # Safety
/// Mode 0 reads n XY pairs and writes a 221-double profile. Mode 1 reads
/// that profile, n XYZ triples and seven pose doubles, writing four doubles.
/// Outputs must be exclusive and all buffers aligned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_silhouette_v1(
    mode: u32, n: usize, points: *const f64, profile: *mut f64,
    pose: *const [f64; 7], out: *mut [f64; 4],
) -> i32 {
    use crate::spatial::SilhouetteProfile;
    const _: () = assert!(std::mem::size_of::<SilhouetteProfile>() == 221 * 8);
    if points.is_null() || profile.is_null() || !points.is_aligned() || !profile.is_aligned() {
        return INVALID;
    }
    let reference = profile.cast::<SilhouetteProfile>();
    match mode {
        0 if (1..=420 * 420).contains(&n) => {
            let xy = unsafe { slice::from_raw_parts(points.cast::<[f64; 2]>(), n) };
            match SilhouetteProfile::measure(xy) {
                Ok(value) => { unsafe { reference.write(value) }; 1 }
                Err(e) if e == SilhouetteProfile::NARROW => -2,
                Err(e) if e == SilhouetteProfile::FRAGMENTED => -3,
                Err(_) => INVALID,
            }
        }
        1 if (1..=16_000).contains(&n) && !pose.is_null() && pose.is_aligned()
            && !out.is_null() && out.is_aligned() => {
            let result = unsafe {
                (*reference).compare(slice::from_raw_parts(points.cast::<[f64; 3]>(), n), *pose)
            };
            let Ok(value) = result else { return INVALID };
            unsafe { out.write(value) };
            1
        }
        _ => INVALID,
    }
}

/// # Safety
/// Caller provides n endpoint/normal pairs, eight height-by-width f64 planes,
/// seven pose doubles and one exclusive result.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_crease_support_v1(
    n: usize, lines: *const [[[f64; 3]; 2]; 2], width: usize, height: usize,
    field: *const f64, factor: f64, pose: *const [f64; 7], out: *mut f64,
) -> i32 {
    if n > MAX_CORNERS || width > 420 || height > 420
        || lines.is_null() || field.is_null() || pose.is_null() || out.is_null()
        || !lines.is_aligned() || !field.is_aligned() || !pose.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    let score = unsafe {
        crate::spatial::WitnessMap::crease_support(
            slice::from_raw_parts(lines, n), slice::from_raw_parts(field, width * height * 8),
            width, height, factor, *pose,
        )
    };
    let Ok(value) = score else { return INVALID };
    unsafe { out.write(value) };
    1
}

/// # Safety
/// Caller provides n XYZ/XY correspondences, centre, seven pose parameters
/// and eight exclusive doubles for loss and updated parameters.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_landmark_step_v1(
    n: usize, points: *const [f64; 3], pixels: *const [f64; 2], center: *const [f64; 3],
    size: f64, radius: f64, pose: *const [f64; 7], output: *mut [f64; 8],
) -> i32 {
    if !(4..=10).contains(&n) || points.is_null() || pixels.is_null() || center.is_null()
        || pose.is_null() || output.is_null() || !points.is_aligned() || !pixels.is_aligned()
        || !center.is_aligned() || !pose.is_aligned() || !output.is_aligned()
    {
        return INVALID;
    }
    let step = unsafe {
        crate::spatial::WitnessMap::landmark_step(
            slice::from_raw_parts(points, n), slice::from_raw_parts(pixels, n),
            crate::math::Vec3::from_array(*center), size, radius, *pose,
        )
    };
    match step {
        Ok(Some(values)) => { unsafe { output.write(values) }; 1 }
        Ok(None) => 0,
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides n XYZ and observed XY pairs, a centre, and five exclusive doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_landmark_fit_v1(
    n: usize, points: *const [f64; 3], pixels: *const [f64; 2], center: *const [f64; 3],
    size: f64, yaw: f64, pitch: f64, inverse: f64, output: *mut [f64; 5],
) -> i32 {
    if !(4..=10).contains(&n) || points.is_null() || pixels.is_null() || center.is_null()
        || output.is_null() || !points.is_aligned() || !pixels.is_aligned()
        || !center.is_aligned() || !output.is_aligned()
    {
        return INVALID;
    }
    let fit = unsafe {
        crate::spatial::WitnessMap::landmark_fit(
            slice::from_raw_parts(points, n), slice::from_raw_parts(pixels, n),
            crate::math::Vec3::from_array(*center), size, [yaw, pitch, inverse],
        )
    };
    let Ok(values) = fit else { return INVALID };
    unsafe { output.write(values) };
    1
}

/// # Safety
/// Caller provides n yaw-pitch pairs and n exclusive signed bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_camera_alignment_v1(
    yaw: f64, pitch: f64, n: usize, views: *const [f64; 2], out: *mut i8,
) -> i32 {
    if n > 1_000_000 || views.is_null() || out.is_null() || !views.is_aligned() {
        return INVALID;
    }
    let result = unsafe {
        crate::spatial::WitnessMap::camera_alignment(
            [yaw, pitch], slice::from_raw_parts(views, n), slice::from_raw_parts_mut(out, n),
        )
    };
    result.map_or(INVALID, |_| 1)
}

/// # Safety
/// Caller provides three readable, aligned world-to-camera rows.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_camera_reversed_v1(
    rows: *const [[f64; 3]; 3],
) -> i32 {
    if rows.is_null() || !rows.is_aligned() {
        return INVALID;
    }
    let axes = unsafe { rows.read() }.map(crate::math::Vec3::from_array);
    match crate::spatial::WitnessMap::camera_reversed(axes) {
        Ok(reversed) => i32::from(reversed),
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides three exclusive rows of three aligned doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_study_axes_v1(
    preset: u32, output: *mut [[f64; 3]; 3],
) -> i32 {
    if output.is_null() || !output.is_aligned() {
        return INVALID;
    }
    let Some(rows) = crate::spatial::WitnessMap::study_axes(preset) else {
        return INVALID;
    };
    unsafe { output.write(rows.map(|v| v.to_array())) };
    1
}

/// # Safety
/// Caller provides three exclusive rows of three aligned doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_camera_axes_v1(
    yaw: f64, pitch: f64, roll: f64, output: *mut [[f64; 3]; 3],
) -> i32 {
    if output.is_null() || !output.is_aligned() {
        return INVALID;
    }
    let Ok(rows) = crate::spatial::WitnessMap::camera_axes([yaw, pitch, roll]) else {
        return INVALID;
    };
    unsafe { output.write(rows.map(|v| v.to_array())) };
    1
}

/// # Safety
/// Caller provides a square n by n depth buffer, four frame doubles,
/// and a disjoint square output with n / stride rows and columns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_witness_depth_v1(
    n: usize, stride: usize, depth: *const f64, params: *const [f64; 4], out: *mut f64,
) -> i32 {
    let Some(count) = n.checked_mul(n) else { return INVALID };
    if count == 0 || count > isize::MAX as usize / std::mem::size_of::<f64>()
        || !matches!(stride, 1 | 2) || n % stride != 0
        || depth.is_null() || params.is_null() || out.is_null()
        || !depth.is_aligned() || !params.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    let input = unsafe { slice::from_raw_parts(depth, count) };
    let result = unsafe { slice::from_raw_parts_mut(out, count / stride / stride) };
    let [span, inverse, scale, side] = unsafe { *params };
    let camera = ([inverse, scale, side] != [0.; 3]).then_some([inverse, scale, side]);
    if crate::spatial::WitnessSampling::metric_depth(input, result, n, stride, span, camera).is_ok() {
        1
    } else {
        INVALID
    }
}

/// # Safety
/// Caller provides a (2*height) by (2*tile) byte mask and seven disjoint
/// result words. Zero means no selected winners in this strip.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_pick_window_v1(
    tile: usize, height: usize, top: usize, mask: *const u8, out: *mut [usize; 7],
) -> i32 {
    let Some(count) = tile.checked_mul(height).and_then(|n| n.checked_mul(4)) else {
        return INVALID;
    };
    if count == 0 || count > isize::MAX as usize || mask.is_null() || out.is_null() || !out.is_aligned() {
        return INVALID;
    }
    let input = unsafe { slice::from_raw_parts(mask, count) };
    match crate::spatial::WitnessSampling::pick_window(input, tile, height, top) {
        Ok(Some(window)) => {
            let [x, y, side] = window.detail;
            let [l, t, r, b] = window.comparison;
            unsafe { out.write([x, y, side, l, t, r, b]) };
            1
        }
        Ok(None) => 0,
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides a writable pair of limits plus, for nonzero n, n local
/// XYZ rows and n output bytes. All three buffers must be disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_draw_near_v1(
    near: f64, inverse: f64, n: usize, points: *const Point, limits: *mut [f64; 2], flags: *mut u8,
) -> i32 {
    use crate::spatial::PhotoWindow;
    if n > 4_000_000 || limits.is_null() || !limits.is_aligned()
        || (n != 0 && (points.is_null() || !points.is_aligned() || flags.is_null())) { return INVALID; }
    let Ok(values) = PhotoWindow::near_limits(near, inverse) else { return INVALID };
    if n != 0 {
        let local = unsafe { slice::from_raw_parts(points, n) };
        let output = unsafe { slice::from_raw_parts_mut(flags, n) };
        if PhotoWindow::near_mask(local, values[0], output).is_err() { return INVALID; }
    }
    unsafe { limits.write(values) };
    1
}

/// # Safety
/// Caller provides n aligned bounds and metadata rows and a disjoint n-row output.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_part_roles_v1(
    n: usize, bounds: *const [f64; 6], metadata: *const [usize; 2], roles: *mut [u8; 3],
) -> i32 {
    if !(1..=4_000_000).contains(&n) || bounds.is_null() || metadata.is_null() || roles.is_null()
        || !bounds.is_aligned() || !metadata.is_aligned() { return INVALID; }
    catch_unwind(|| unsafe {
        crate::spatial::PartRoles::classify(
            slice::from_raw_parts(bounds, n), slice::from_raw_parts(metadata, n),
            slice::from_raw_parts_mut(roles, n),
        ).map_or(INVALID, |_| n as i32)
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides n projected triangles and two disjoint n-row outputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_draw_tiles_v1(
    n: usize, side: u32, sign: i32, triangles: *const [Point; 3],
    edges: *mut [f64; 7], tiles: *mut [i32; 4],
) -> i32 {
    if !(1..=100_000).contains(&n) || triangles.is_null() || edges.is_null() || tiles.is_null()
        || !triangles.is_aligned() || !edges.is_aligned() || !tiles.is_aligned() { return INVALID; }
    catch_unwind(|| unsafe {
        crate::spatial::ClippedDraw::tile_rows(
            slice::from_raw_parts(triangles, n), side, sign,
            slice::from_raw_parts_mut(edges, n), slice::from_raw_parts_mut(tiles, n),
        ).map_or(INVALID, |_| 1)
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides n projected triangles and two disjoint n-row outputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_draw_boxes_v1(
    n: usize, side: u32, sign: i32, triangles: *const [Point; 3],
    edges: *mut [f64; 7], boxes: *mut [i32; 4],
) -> i32 {
    if !(1..=4096).contains(&n) || triangles.is_null() || edges.is_null() || boxes.is_null()
        || !triangles.is_aligned() || !edges.is_aligned() || !boxes.is_aligned() { return INVALID; }
    catch_unwind(|| unsafe {
        crate::spatial::ClippedDraw::pixel_rows(
            slice::from_raw_parts(triangles, n), side, sign,
            slice::from_raw_parts_mut(edges, n), slice::from_raw_parts_mut(boxes, n),
        ).map_or(INVALID, |_| n as i32)
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides n rows and edge records, m sample pairs and disjoint output of m doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_draw_coverage_v1(
    n: usize, m: usize, rows: *const [usize; 6], edges: *const [f64; 7],
    samples: *const [f64; 2], out: *mut f64,
) -> i32 {
    if !(1..=4096).contains(&n) || !(n..=262144).contains(&m)
        || rows.is_null() || edges.is_null() || samples.is_null() || out.is_null()
        || !rows.is_aligned() || !edges.is_aligned() || !samples.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    let result = unsafe {
        crate::spatial::ClippedDraw::wire_coverage(
            std::slice::from_raw_parts(rows, n), std::slice::from_raw_parts(edges, n),
            std::slice::from_raw_parts(samples, m), std::slice::from_raw_parts_mut(out, m),
        )
    };
    if result.is_ok() { 1 } else { INVALID }
}

/// # Safety
/// Caller provides n rows per input, one mask byte per row and disjoint XYZ output.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_draw_wire_v1(
    n: usize, ids: *const [usize; 3], sizes: *const usize, a: *const Point,
    b: *const Point, masks: *const u8, out: *mut Point,
) -> i32 {
    if !(1..=100_000).contains(&n) || ids.is_null() || sizes.is_null() || a.is_null() || b.is_null()
        || masks.is_null() || out.is_null() || !ids.is_aligned() || !sizes.is_aligned()
        || !a.is_aligned() || !b.is_aligned() || !out.is_aligned() { return INVALID; }
    for i in 0..n {
        let mask = unsafe { *masks.add(i) };
        let row = unsafe { crate::spatial::ClippedDraw::wire_lengths(
            *ids.add(i), *sizes.add(i), *a.add(i), *b.add(i), (mask != 255).then_some(mask),
        ) };
        let Ok(value) = row else { return INVALID };
        unsafe { out.add(i).write(value) };
    }
    1
}


/// # Safety
/// Caller provides n XYZ samples, 20 parameters and disjoint output of
/// eight doubles (mode 0, detail), four per sample (mode 1, callouts)
/// twelve doubles (mode 2, detail with evidence bounds), or three per
/// point (mode 3, preview screen positions, mode 4, local XYZ, or mode 5,
/// orthographic raster XYZ with side, span and fixed-frame flag in 16..19).
/// Mode 6 uses three local XYZ rows, corner IDs, polygon size and plane
/// in params[0..5]. Provide 20 output doubles for four XYZ and two fan rows.
/// Mode 7 takes screen XYZ and params[0..4] = origin XY, side, resolution.
/// Provide three disjoint output doubles per point for cropped raster XYZ.
/// Mode 8 takes projected screen XYZ, lens scale and principal in 13..16,
/// side in 16 and returns three doubles for the updated scale and principal.
/// Mode 9 takes world XYZ and center in mm, returning one fixed-center span in mm.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_photo_window_v1(
    mode: u32, n: usize, points: *const [f64; 3], params: *const [f64; 20], out: *mut f64,
) -> i32 {
    use crate::{math::Vec3, spatial::PhotoWindow};
    let limit = if mode == 5 { 6_000_000 } else { 4_000_000 };
    if !(1..=limit).contains(&n) || mode > 9 || points.is_null() || out.is_null()
        || params.is_null() || !points.is_aligned() || !out.is_aligned() || !params.is_aligned()
    {
        return INVALID;
    }
    let p = unsafe { &*params };
    if p.iter().any(|v| !v.is_finite()) {
        return INVALID;
    }
    if mode == 7 {
        let input = unsafe { slice::from_raw_parts(points, n) };
        let output = unsafe { slice::from_raw_parts_mut(out.cast::<[f64; 3]>(), n) };
        return PhotoWindow::draw_crop(input, [p[0], p[1]], p[2], p[3], output)
            .map_or(INVALID, |_| 1);
    }
    if mode == 6 {
        if n != 3 || p[..4].iter().any(|&v| v < 0. || v > 6_000_000. || v.fract() != 0.) {
            return INVALID;
        }
        let xyz = unsafe { points.cast::<[[f64; 3]; 3]>().read() };
        let ids = [p[0] as usize, p[1] as usize, p[2] as usize];
        let Ok(draw) = crate::spatial::ClippedDraw::crossing(xyz, ids, p[3] as usize, p[4]) else {
            return INVALID;
        };
        let target = unsafe { slice::from_raw_parts_mut(out, 20) };
        for (row, point) in target[..12].chunks_exact_mut(3).zip(draw.points) {
            row.copy_from_slice(&point);
        }
        for (row, fan) in target[12..].chunks_exact_mut(4).zip(draw.triangles) {
            row.copy_from_slice(&fan.map(f64::from));
        }
        return draw.corners as i32;
    }
    let camera = PhotoWindow {
        axes: [[p[0], p[1], p[2]], [p[3], p[4], p[5]], [p[6], p[7], p[8]]],
        center: Vec3::new(p[9], p[10], p[11]), inverse: p[12], scale: p[13],
        principal: [p[14], p[15]],
    };
    let input = unsafe { slice::from_raw_parts(points, n) };
    let error = |e: String| if e == PhotoWindow::CLOSE { -2 } else { INVALID };
    if mode == 9 {
        let Ok(span) = camera.contrast_span_mm(input) else { return INVALID };
        unsafe { out.write(span) };
        return 1;
    }
    if mode == 8 {
        let Ok(lens) = camera.fitted_review(input, p[16]) else {
            return INVALID;
        };
        unsafe { out.cast::<[f64; 3]>().write(lens) };
        return 1;
    }
    if mode == 5 {
        let span = match p[18] {
            0. => None,
            1. => Some(p[17]),
            _ => return INVALID,
        };
        let output = unsafe { slice::from_raw_parts_mut(out.cast::<[f64; 3]>(), n) };
        return match camera.study_projection(input, p[16], span, output) {
            Ok(()) => 1,
            Err(_) => INVALID,
        };
    }
    let window = [p[16], p[17]];
    if mode == 4 {
        let output = unsafe { slice::from_raw_parts_mut(out.cast::<[f64; 3]>(), n) };
        for (&point, row) in input.iter().zip(output) {
            *row = camera.camera_local(point);
            if !row.iter().all(|v| v.is_finite()) {
                return INVALID;
            }
        }
        return 1;
    }
    if mode == 3 {
        let near = (p[16] != 0.).then_some(p[16]);
        let output = unsafe { slice::from_raw_parts_mut(out.cast::<[f64; 3]>(), n) };
        if let Err(e) = camera.preview(input, near, output) {
            return error(e);
        }
    } else if mode == 2 {
        match camera.detail_limits(input, window, p[19]) {
            Ok(row) => unsafe { out.cast::<[f64; 12]>().write(row) },
            Err(e) => return error(e),
        }
    } else if mode == 0 {
        match camera.detail(input, window, p[19]) {
            Ok(row) => unsafe { out.cast::<[f64; 8]>().write(row) },
            Err(e) => return error(e),
        }
    } else {
        for (i, &point) in input.iter().enumerate() {
            match camera.mark(point, window, p[18], p[19]) {
                Ok(row) => unsafe { out.cast::<[f64; 4]>().add(i).write(row) },
                Err(e) => return error(e),
            }
        }
    }
    1
}

/// # Safety
/// Caller provides n XYZ samples, 13 frame parameters and eight disjoint result doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_profile_frames_v1(
    n: usize, points: *const [f64; 3], params: *const [f64; 13], out: *mut [[f64; 4]; 2],
) -> i32 {
    use crate::math::Vec3;
    if n > isize::MAX as usize / std::mem::size_of::<[f64; 3]>()
        || points.is_null() || params.is_null() || out.is_null()
        || !points.is_aligned() || !params.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    let input = unsafe { slice::from_raw_parts(points, n) };
    let [a,b,c,d,e,f,x,y,z,u,v,w,span] = unsafe { *params };
    let Ok(result) = crate::spatial::WitnessFit::profile_frames(
        input, [[a,b,c], [d,e,f]], Vec3::new(x,y,z), Vec3::new(u,v,w), span,
    ) else { return INVALID };
    unsafe { out.write(result) };
    1
}

/// # Safety
/// Caller provides two square planes and space for capacity disjoint
/// records of ten doubles. Returns the number of records or INVALID.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_ridge_breaks_v1(
    size: usize, scale: f64, depth: *const f64, owners: *const i32,
    capacity: usize, out: *mut f64,
) -> i32 {
    let Some(count) = size.checked_mul(size) else { return INVALID };
    if count > isize::MAX as usize / std::mem::size_of::<f64>() || depth.is_null() || owners.is_null() || out.is_null()
        || !depth.is_aligned() || !owners.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    let input = unsafe { slice::from_raw_parts(depth, count) };
    let labels = unsafe { slice::from_raw_parts(owners, count) };
    let Ok(hits) = crate::spatial::RidgeBreak::measure(input, labels, size, scale) else {
        return INVALID;
    };
    if hits.len() > capacity {
        return INVALID;
    }
    for (i, hit) in hits.iter().enumerate() {
        let record = [
            hit.from[0] as f64, hit.from[1] as f64, hit.to[0] as f64, hit.to[1] as f64,
            hit.gap, hit.score, hit.interruption, hit.flank_runs[0], hit.flank_runs[1], hit.offset,
        ];
        unsafe { out.add(i * record.len()).copy_from_nonoverlapping(record.as_ptr(), record.len()) };
    }
    hits.len() as i32
}

/// # Safety
/// Caller provides n rows of four u32 indices, a square depth plane (null
/// for fit only) and ten disjoint output doubles. Returns 2 for a rejected step.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_line_track_v1(
    n: usize, rows: *const u32, size: usize, transpose: u32,
    scale: f64, depth: *const f64, out: *mut f64,
) -> i32 {
    use crate::spatial::LineTrack;
    if !(2..=1_000_000).contains(&n) || rows.is_null() || !rows.is_aligned()
        || out.is_null() || !out.is_aligned() || transpose > 1
    {
        return INVALID;
    }
    let track = unsafe { slice::from_raw_parts(rows.cast::<[u32; 4]>(), n) };
    let mut result = [0.; 10];
    if size == 0 {
        let Ok(line) = LineTrack::fit(track) else { return INVALID };
        result[0] = line.slope;
        result[1] = line.residual;
    } else {
        let Some(count) = size.checked_mul(size) else { return INVALID };
        if count > isize::MAX as usize / std::mem::size_of::<f64>() || depth.is_null()
            || !depth.is_aligned() || n > size
        {
            return INVALID;
        }
        let input = unsafe { slice::from_raw_parts(depth, count) };
        let section = match LineTrack::joint(track, input, size, transpose == 1, scale) {
            Ok(Some(section)) => section,
            Ok(None) => return 2,
            Err(_) => return INVALID,
        };
        result[..6].copy_from_slice(&[
            section.length, section.score, section.run, section.residual, section.margin, section.step,
        ]);
        if let Some(profile) = section.profile {
            result[6..].copy_from_slice(&profile);
        }
    }
    unsafe { out.copy_from_nonoverlapping(result.as_ptr(), result.len()) };
    1
}

/// # Safety
/// Caller provides a square depth plane and disjoint equal-sized output,
/// plus one disjoint result double for the millimetres per sample.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_line_depth_v1(
    size: usize, full_scan: u32, measure: f64, depth: *const f64, out: *mut f64, step: *mut f64,
) -> i32 {
    let Some(count) = size.checked_mul(size) else { return INVALID };
    if count == 0 || count > isize::MAX as usize / std::mem::size_of::<f64>() || full_scan > 1
        || depth.is_null() || out.is_null() || step.is_null()
        || !depth.is_aligned() || !out.is_aligned() || !step.is_aligned()
    {
        return INVALID;
    }
    let input = unsafe { slice::from_raw_parts(depth, count) };
    let output = unsafe { slice::from_raw_parts_mut(out, count) };
    match crate::spatial::WitnessSampling::line_depth(input, output, size, measure, full_scan == 1) {
        Ok(value) => {
            unsafe { *step = value };
            1
        }
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides n XYZ triples, three axes, an optional six-double
/// inset description, and seven disjoint output doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_review_frame_v1(
    n: usize, points: *const [f64; 3], axes: *const [[f64; 3]; 3],
    inset: *const [f64; 6], out: *mut [f64; 7],
) -> i32 {
    if n == 0 || n > isize::MAX as usize / std::mem::size_of::<[f64; 3]>()
        || points.is_null() || axes.is_null() || out.is_null()
        || !points.is_aligned() || !axes.is_aligned() || !inset.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    let rows = unsafe { slice::from_raw_parts(points, n) };
    let patch = unsafe { inset.as_ref() }.copied();
    match crate::spatial::WitnessFit::review_frame(rows, unsafe { *axes }, patch) {
        Ok(value) => {
            unsafe { *out = value };
            1
        }
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides n relative XYZ rows, eight camera parameters and n disjoint XY rows.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_review_points_v1(
    n: usize, points: *const [f64; 3], params: *const [f64; 8], out: *mut [f64; 2],
) -> i32 {
    if n > isize::MAX as usize / std::mem::size_of::<[f64; 3]>()
        || points.is_null() || params.is_null() || out.is_null()
        || !points.is_aligned() || !params.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    let source = unsafe { slice::from_raw_parts(points, n) };
    let output = unsafe { slice::from_raw_parts_mut(out, n) };
    let [a, b, c, d, e, f, size, span] = unsafe { *params };
    let axes = [[a, b, c], [d, e, f]];
    match crate::spatial::WitnessSampling::review_points(source, axes, size, span, output) {
        Ok(()) => 1,
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides exclusive access to n XYZ triples, four disjoint input
/// doubles and one disjoint output. Mode 0 centers scratch corners in place.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_surface_span_v1(
    mode: u32, n: usize, points: *mut [f64; 3], params: *const [f64; 4], out: *mut f64,
) -> i32 {
    use crate::{math::Vec3, spatial::WitnessMap};
    if n == 0 || n > isize::MAX as usize / std::mem::size_of::<[f64; 3]>()
        || points.is_null() || params.is_null() || out.is_null()
        || !points.is_aligned() || !params.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    let rows = unsafe { slice::from_raw_parts_mut(points, n) };
    let [a, b, c, d] = unsafe { *params };
    let span = match mode {
        0 => WitnessMap::surface_probe(rows, Vec3::new(a, b, c)),
        1 => WitnessMap::surface_crop(rows, [[a, b], [c, d]]),
        _ => return INVALID,
    };
    match span {
        Ok(value) => {
            unsafe { *out = value };
            1
        }
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides n XYZ triples, 20 parameters, and one disjoint result double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_witness_hits_v1(
    n: usize, points: *const [f64; 3], params: *const [f64; 20], output: *mut f64,
) -> i32 {
    use crate::{math::Vec3, spatial::WitnessFit};
    if n == 0 || n > 4_000_000 || points.is_null() || params.is_null() || output.is_null()
        || !points.is_aligned() || !params.is_aligned() || !output.is_aligned()
    {
        return INVALID;
    }
    let p = unsafe { &*params };
    let axes = [[p[0], p[1], p[2]], [p[3], p[4], p[5]], [p[6], p[7], p[8]]];
    let fit = WitnessFit {
        center: Vec3::new(p[9], p[10], p[11]), inverse_distance: p[12],
        scale: p[13], near: (p[16] != 0.).then_some(p[16]),
    };
    let points = unsafe { slice::from_raw_parts(points, n) };
    match fit.covered_fraction(points, axes, [p[14], p[15]], p[17], p[18], p[19]) {
        Ok(fraction) => {
            unsafe { *output = fraction };
            1
        }
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides n XYZ triples, 21 parameters, and six disjoint result doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_witness_visibility_v1(
    n: usize, points: *const [f64; 3], params: *const [f64; 21], output: *mut [f64; 6],
) -> i32 {
    use crate::{math::Vec3, spatial::WitnessFit};
    if n == 0 || n > 4_000_000 || points.is_null() || params.is_null() || output.is_null()
        || !points.is_aligned() || !params.is_aligned() || !output.is_aligned()
    {
        return INVALID;
    }
    let p = unsafe { &*params };
    let axes = [[p[0], p[1], p[2]], [p[3], p[4], p[5]], [p[6], p[7], p[8]]];
    let fit = WitnessFit {
        center: Vec3::new(p[9], p[10], p[11]), inverse_distance: p[12],
        scale: p[13], near: (p[16] != 0.).then_some(p[16]),
    };
    let section = (p[17] != 0.).then_some(p[18]);
    match fit.visibility(unsafe { slice::from_raw_parts(points, n) }, axes,
                         [p[14], p[15]], p[19], section, p[20] != 0.) {
        Ok(view) => {
            let [x, y, z] = view.horizontal.to_array();
            unsafe { *output = [x, y, z, view.near.unwrap_or(0.), u8::from(view.cropped) as f64, view.clipped as f64] };
            1
        }
        Err(msg) if msg == WitnessFit::SECTION_ERROR => -2,
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides n input triples, 24 view parameters and n disjoint output rows.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_witness_samples_v1(
    n: usize, samples: *const [f64; 3], params: *const [f64; 24], output: *mut [f64; 5],
) -> i32 {
    use crate::{math::Vec3, spatial::WitnessSampling};
    if n == 0 || n > 1_048_576 || samples.is_null() || params.is_null() || output.is_null()
        || !samples.is_aligned() || !params.is_aligned() || !output.is_aligned()
    {
        return INVALID;
    }
    let p = unsafe { &*params };
    let view = WitnessSampling {
        axes: [[p[0], p[1], p[2]], [p[3], p[4], p[5]], [p[6], p[7], p[8]]],
        center: Vec3::new(p[9], p[10], p[11]), size: p[12], span: p[13], crop: [p[14], p[15]],
        camera: (p[16] != 0.).then_some([p[17], p[18], p[19], p[20], p[21], p[22], p[23]]),
    };
    let input = unsafe { slice::from_raw_parts(samples, n) };
    let target = unsafe { slice::from_raw_parts_mut(output, n) };
    if view.unproject(input, target).is_ok() { 1 } else { INVALID }
}

/// # Safety
/// Caller provides n rows of four doubles and a disjoint ten-double output.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_contact_summary_v1(
    n: usize, rows: *const [f64; 4], out: *mut f64,
) -> i32 {
    if n == 0 || n > i32::MAX as usize || n > isize::MAX as usize / std::mem::size_of::<[f64; 4]>()
        || rows.is_null() || out.is_null() || !rows.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    let input = unsafe { slice::from_raw_parts(rows, n) };
    let Ok(result) = crate::spatial::ContactSummary::from_metres(input) else {
        return INVALID;
    };
    let output = unsafe { slice::from_raw_parts_mut(out, 10) };
    output[..4].copy_from_slice(&result.witness_mm);
    output[4..7].copy_from_slice(&result.bounds_mm.min.to_array());
    output[7..].copy_from_slice(&result.bounds_mm.max.to_array());
    result.index as i32
}

/// # Safety
/// Caller provides n and m triples, 18 camera parameters and 6 disjoint
/// output doubles. Zero-length clouds are permitted for a pinned view.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_witness_fit_v1(
    n: usize, points: *const [f64; 3], m: usize, bounds: *const [f64; 3],
    params: *const [f64; 18], output: *mut [f64; 6],
) -> i32 {
    use crate::{math::Vec3, spatial::WitnessFit};
    if n > 4_000_000 || m > 4_000_000 || points.is_null() || bounds.is_null()
        || params.is_null() || output.is_null() || !points.is_aligned() || !bounds.is_aligned()
        || !params.is_aligned() || !output.is_aligned()
    {
        return INVALID;
    }
    let p = unsafe { &*params };
    let axes = [[p[0], p[1], p[2]], [p[3], p[4], p[5]], [p[6], p[7], p[8]]];
    let center = (p[12] != 0.).then(|| Vec3::new(p[9], p[10], p[11]));
    let optional = |v: f64| (v != 0.).then_some(v);
    let fit = WitnessFit::measure(
        unsafe { slice::from_raw_parts(points, n) }, unsafe { slice::from_raw_parts(bounds, m) },
        axes, center, optional(p[13]), optional(p[14]), optional(p[15]), p[16], p[17],
    );
    match fit {
        Ok(f) => {
            let [x, y, z] = f.center.to_array();
            unsafe { *output = [x, y, z, f.inverse_distance, f.scale, f.near.unwrap_or(0.)] };
            1
        }
        Err(msg) if msg == WitnessFit::NEAR_ERROR => -2,
        Err(_) => INVALID,
    }
}

/// # Safety
/// Caller provides disjoint readable and writable spans of n doubles each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_metric_units_v1(
    mode: u32, n: usize, input: *const f64, output: *mut f64,
) -> i32 {
    use crate::spatial::MetricConversion;
    let conversion = match mode {
        0 => MetricConversion::MetresToMillimetres,
        1 => MetricConversion::MillimetresToMetres,
        2 => MetricConversion::MillimetresToSquaredMetres,
        3 => MetricConversion::MillimetresByDivision,
        4 => MetricConversion::SquareMetresToSquareMillimetres,
        5 => MetricConversion::PercentToFraction,
        _ => return INVALID,
    };
    if n == 0 || n > 12_000_000 || input.is_null() || output.is_null()
        || !input.is_aligned() || !output.is_aligned()
    {
        return INVALID;
    }
    let source = unsafe { slice::from_raw_parts(input, n) };
    let target = unsafe { slice::from_raw_parts_mut(output, n) };
    if conversion.convert(source, target).is_ok() { 1 } else { INVALID }
}

const MAX_CORNERS: usize = 1_000_000;

fn valid_sizes(sizes: &[u32], corners: usize) -> bool {
    sizes.iter().all(|n| (3..=256).contains(n))
        && sizes.iter().map(|&n| n as usize).sum::<usize>() == corners
}

/// Returns the island count or -1 on invalid inputs.
/// # Safety
/// Caller owns nf sizes, nc XYZ triples, optional nc UV pairs and a disjoint
/// initialized output of 3*(nc-2*nf) indices. Inputs stay immutable throughout.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_faces_v1(
    nf: usize,
    nc: usize,
    sizes: *const u32,
    points: *const Point,
    uv: *const [f64; 2],
    out: *mut u32,
) -> i32 {
    if nf == 0
        || nc > MAX_CORNERS
        || nf > nc / 3
        || sizes.is_null()
        || points.is_null()
        || out.is_null()
        || !sizes.is_aligned()
        || !points.is_aligned()
        || !out.is_aligned()
        || !uv.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let sizes = unsafe { slice::from_raw_parts(sizes, nf) };
        let points = unsafe { slice::from_raw_parts(points, nc) };
        // Restrict decimal keys to the range where adjacent integers are distinct.
        if !valid_sizes(sizes, nc) || !points.iter().flatten().all(|v| v.abs() < 1e9) {
            return INVALID;
        }
        let result = if uv.is_null() {
            0
        } else {
            let uv = unsafe { slice::from_raw_parts(uv, nc) };
            if !uv.iter().flatten().all(|v| v.abs() < 1e9) {
                return INVALID;
            }
            crate::boundary::soup_charts(sizes, points, uv, 1e5).map_or(INVALID, |rows| rows.len() as i32)
        };
        let out = unsafe { slice::from_raw_parts_mut(out, 3 * (nc - 2 * nf)) };
        let (mut i, mut j) = (0, 0);
        let mut engine = crate::boundary::CornerTriangulator::default();
        for &n in sizes {
            let Ok(rows) = engine.triangles(&points[i..i+n as usize]) else {
                return -2;
            };
            for (dst, &corner) in out[j..].iter_mut().zip(rows.iter().flatten()) {
                *dst = (i + corner) as u32;
            }
            i += n as usize;
            j += 3 * (n as usize - 2);
        }
        result
    })
    .unwrap_or(INVALID)
}

fn seams(sizes: &[u32], indices: &[u32], out: &mut [u32]) -> i32 {
    let ids: Vec<_> = indices.iter().map(|&v| v as usize).collect();
    let mut rest = ids.as_slice();
    let mut seen = std::collections::HashSet::new();
    for &n in sizes {
        let (face, tail) = rest.split_at(n as usize);
        rest = tail;
        seen.clear();
        if face.iter().any(|&v| !seen.insert(v)) {
            return INVALID;
        }
    }
    let mut rest = ids.as_slice();
    let adjacency = crate::mesh::EdgeAdjacency::from_loops(sizes.iter().map(|&n| {
        let (face, tail) = rest.split_at(n as usize);
        rest = tail;
        face
    }));
    let Ok(report) = adjacency.surface_report() else {
        return INVALID;
    };
    out[0] = report.boundary_edges as u32;
    out[1] = report.overused_edges as u32;
    out[2] = report.inconsistent_edges as u32;
    out[3] = report.disconnected_fans.len() as u32;
    // Keep the first five examples in authoring order, independent of vertex IDs.
    let mut examples = std::collections::HashSet::new();
    if out[3] > 0 {
        for v in ids {
            if report.disconnected_fans.binary_search(&v).is_ok() && examples.insert(v) {
                out[3 + examples.len()] = v as u32;
                if examples.len() == 5 {
                    break;
                }
            }
        }
    }
    1
}

/// # Safety
/// Caller owns nf sizes, nc indices and a disjoint initialized 9-word report.
/// Both input buffers stay immutable throughout.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_seams_v1(
    nf: usize,
    nc: usize,
    sizes: *const u32,
    indices: *const u32,
    out: *mut u32,
) -> i32 {
    if nf == 0
        || nc > MAX_CORNERS
        || nf > nc / 3
        || sizes.is_null()
        || indices.is_null()
        || out.is_null()
        || !sizes.is_aligned()
        || !indices.is_aligned()
        || !out.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let sizes = unsafe { slice::from_raw_parts(sizes, nf) };
        if !valid_sizes(sizes, nc) {
            return INVALID;
        }
        let indices = unsafe { slice::from_raw_parts(indices, nc) };
        let out = unsafe { slice::from_raw_parts_mut(out, 9) };
        out.fill(0);
        seams(sizes, indices, out)
    })
    .unwrap_or(INVALID)
}

/// Measure directed open segments in authoring order, without welding.
/// # Safety
/// Caller provides np xyz triples, nf sizes, nc vertex ids, a total and
/// capacity disjoint rows of [length, midpoint XYZ, covered].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_coverage_v1(
    np: usize, points: *const [f64;3], nf: usize, sizes: *const u32, nc: usize, indices: *const u32,
    tolerance: f64, total: *mut f64, capacity: usize, output: *mut [f64;5],
) -> i32 {
    if np == 0 || np > MAX_CORNERS || nf == 0 || nf > nc/3 || nc > MAX_CORNERS || capacity > 4096
        || points.is_null() || sizes.is_null() || indices.is_null() || total.is_null() || output.is_null()
        || !points.is_aligned() || !sizes.is_aligned() || !indices.is_aligned() || !total.is_aligned() || !output.is_aligned()
    {return INVALID;}
    catch_unwind(|| {
        let sizes = unsafe { slice::from_raw_parts(sizes,nf) };
        if !valid_sizes(sizes,nc) {return INVALID;}
        let points = unsafe { slice::from_raw_parts(points,np) };
        let ids = unsafe { slice::from_raw_parts(indices,nc) }.iter().map(|&v|v as usize).collect::<Vec<_>>();
        let mut rest = ids.as_slice();
        let faces = sizes.iter().map(|&n| {
            let (face,tail)=rest.split_at(n as usize);
            rest=tail;
            face
        }).collect::<Vec<_>>();
        let Ok(result) = crate::boundary::boundary_coverage(points,&faces,tolerance,capacity) else {return INVALID;};
        unsafe { *total=result.length; }
        let Some(samples)=result.samples else {return 0;};
        let out=unsafe { slice::from_raw_parts_mut(output,capacity) };
        for (row,item) in out.iter_mut().zip(&samples) {
            let [x,y,z]=item.midpoint;
            *row=[item.length,x,y,z,if item.covered{1.}else{0.}];
        }
        samples.len() as i32
    }).unwrap_or(INVALID)
}

/// Match directed cycles and return the first source corner for UV transport.
/// The source and destination faces are concatenated, already in source point
/// space. Missing vertices are represented by u32::MAX on the target side.
/// # Safety
/// Caller owns ns + nt sizes, nc vertex ids and a disjoint initialized
/// nt-element array of (source face, corner) pairs. Inputs stay immutable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_cycles_v1(
    ns: usize,
    nt: usize,
    nc: usize,
    sizes: *const u32,
    indices: *const u32,
    out: *mut [u32; 2],
) -> i32 {
    if ns == 0
        || nt == 0
        || nc > MAX_CORNERS
        || ns > nc / 3
        || nt > nc / 3
        || sizes.is_null()
        || indices.is_null()
        || out.is_null()
        || !sizes.is_aligned()
        || !indices.is_aligned()
        || !out.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let sizes = unsafe { slice::from_raw_parts(sizes, ns + nt) };
        if !valid_sizes(sizes, nc) {
            return INVALID;
        }
        let indices = unsafe { slice::from_raw_parts(indices, nc) };
        let out = unsafe { slice::from_raw_parts_mut(out, nt) };
        let source_len = sizes[..ns].iter().map(|&n| n as usize).sum::<usize>();
        if indices[..source_len].contains(&u32::MAX) {
            return INVALID;
        }
        let source: Vec<_> = indices[..source_len].iter().map(|&v| v as usize).collect();
        let mut rest = source.as_slice();
        let mut donors = crate::mesh::DirectedFaceIndex::new(sizes[..ns].iter().map(|&n| {
            let (face, tail) = rest.split_at(n as usize);
            rest = tail;
            face
        }));
        let mut mapped = Vec::new();
        let mut start = source_len;
        for (row, &n) in out.iter_mut().zip(&sizes[ns..]) {
            let face = &indices[start..start + n as usize];
            start += face.len();
            mapped.clear();
            mapped.extend(face.iter().map(|&v| v as usize));
            // u32::MAX cannot match a valid source point.
            *row = match donors.take(&mapped) {
                Some((i, offset)) => [i as u32, offset as u32],
                None => [u32::MAX, 0],
            };
        }
        1
    })
    .unwrap_or(INVALID)
}

/// # Safety
/// Caller owns nf sizes, nc vertex labels and two disjoint initialized
/// output buffers of nf words each. Inputs remain immutable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_vertex_groups_v1(
    nv: usize,
    nf: usize,
    nc: usize,
    sizes: *const u32,
    indices: *const u32,
    order: *mut u32,
    lengths: *mut u32,
) -> i32 {
    if nf == 0 || nc > MAX_CORNERS || nf > nc / 3 || sizes.is_null()
        || indices.is_null() || order.is_null() || lengths.is_null()
        || !sizes.is_aligned() || !indices.is_aligned() || !order.is_aligned()
        || !lengths.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let sizes = unsafe { slice::from_raw_parts(sizes, nf) };
        if sizes.iter().map(|&n| n as u64).sum::<u64>() != nc as u64 {
            return INVALID;
        }
        let indices = unsafe { slice::from_raw_parts(indices, nc) };
        let ids: Vec<_> = indices.iter().map(|&v| v as usize).collect();
        let mut start = 0;
        let faces = sizes.iter().map(|&n| {
            let first = start;
            start += n as usize;
            &ids[first..start]
        });
        let Ok(groups) = crate::boundary::vertex_face_groups(nv, faces) else {
            return INVALID;
        };
        let order = unsafe { slice::from_raw_parts_mut(order, nf) };
        let lengths = unsafe { slice::from_raw_parts_mut(lengths, nf) };
        for (slot, &face) in order.iter_mut().zip(groups.iter().flatten()) {
            *slot = face as u32;
        }
        for (slot, group) in lengths.iter_mut().zip(&groups) {
            *slot = group.len() as u32;
        }
        groups.len() as i32
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller owns np points, nf sizes, nc labels and positions, nt triples,
/// nf end offsets and 3*nt output indices. All buffers are disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_draw_corners_v1(
    np: usize, nf: usize, nc: usize, nt: usize,
    points: *const [f32; 3], sizes: *const u32, labels: *const u32,
    positions: *const [f32; 3], triangles: *const [u32; 3],
    ends: *mut u32, output: *mut u32,
) -> i32 {
    if np == 0 || nf == 0 || nc == 0 || nt == 0
        || np.max(nf).max(nc).max(nt) > 4_000_000
        || points.is_null() || sizes.is_null() || labels.is_null() || positions.is_null()
        || triangles.is_null() || ends.is_null() || output.is_null()
        || !points.is_aligned() || !sizes.is_aligned() || !labels.is_aligned()
        || !positions.is_aligned() || !triangles.is_aligned()
        || !ends.is_aligned() || !output.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let Ok(rows) = crate::boundary::draw_corner_order(
            unsafe { slice::from_raw_parts(points, np) },
            unsafe { slice::from_raw_parts(sizes, nf) },
            unsafe { slice::from_raw_parts(labels, nc) },
            unsafe { slice::from_raw_parts(positions, nc) },
            unsafe { slice::from_raw_parts(triangles, nt) },
        ) else {
            return INVALID;
        };
        let ends = unsafe { slice::from_raw_parts_mut(ends, nf) };
        let output = unsafe { slice::from_raw_parts_mut(output, 3 * nt) };
        let mut offset = 0;
        for (end, row) in ends.iter_mut().zip(rows) {
            output[offset..offset+row.len()].copy_from_slice(&row);
            offset += row.len();
            *end = offset as u32;
        }
        1
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller owns np points, nf face sizes, nc vertex labels, nt corner
/// triangles and a disjoint output of nf normal triples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_flat_faces_v1(
    np: usize, nf: usize, nc: usize, nt: usize,
    points: *const [f32; 3], sizes: *const u32, labels: *const u32,
    triangles: *const [u32; 3], normals: *mut [f32; 3],
) -> i32 {
    if np == 0 || nf == 0 || nc == 0 || nt == 0
        || np.max(nf).max(nc).max(nt) > MAX_CORNERS
        || points.is_null() || sizes.is_null() || labels.is_null()
        || triangles.is_null() || normals.is_null()
        || !points.is_aligned() || !sizes.is_aligned() || !labels.is_aligned()
        || !triangles.is_aligned() || !normals.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let Ok(rows) = crate::boundary::checked_flat_normals(
            unsafe { slice::from_raw_parts(points, np) },
            unsafe { slice::from_raw_parts(sizes, nf) },
            unsafe { slice::from_raw_parts(labels, nc) },
            unsafe { slice::from_raw_parts(triangles, nt) },
            1e-12,
        ) else { return INVALID; };
        unsafe { slice::from_raw_parts_mut(normals, nf) }.copy_from_slice(&rows);
        1
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller owns eight point triples and six rows of four point indices.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_check_cuboid_v1(
    points: *const [f32; 3], faces: *const [u32; 4],
) -> i32 {
    if points.is_null() || faces.is_null() || !points.is_aligned() || !faces.is_aligned() {
        return INVALID;
    }
    catch_unwind(|| {
        let points = unsafe { slice::from_raw_parts(points, 8) };
        let faces = unsafe { slice::from_raw_parts(faces, 6) };
        let mut mesh = crate::PolyMesh::new();
        mesh.verts = points.iter().map(|p| crate::math::Vec3::from_array(p.map(f64::from))).collect();
        for row in faces {
            mesh.add_face(smallvec::SmallVec::<[usize; 4]>::from_buf(row.map(|v| v as usize)), 0, None);
        }
        crate::box_grid::check_packed_cuboid(&mesh).map_or(INVALID, |_| 1)
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller owns nf*n triples and a separate output of nf triples.
/// Width 4 selects f32 and width 8 selects f64 for both buffers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_area_vectors_v1(
    nf: usize, n: usize, width: usize, mode: usize,
    points: *const u8, output: *mut u8,
) -> i32 {
    if n < 3 || nf == 0 || nf > 4_000_000 / n || mode > 2 || (mode == 2 && n != 4)
        || points.is_null() || output.is_null()
    {
        return INVALID;
    }
    macro_rules! evaluate {
        ($ty:ty) => {{
            let p = points.cast::<[$ty; 3]>();
            let dst = output.cast::<[$ty; 3]>();
            if !p.is_aligned() || !dst.is_aligned() {
                return INVALID;
            }
            let rings = unsafe { slice::from_raw_parts(p, n*nf) };
            let rows = unsafe { slice::from_raw_parts_mut(dst, nf) };
            for (row, ring) in rows.iter_mut().zip(rings.chunks_exact(n)) {
                *row = match mode {
                    2 => crate::boundary::quad_vector([ring[0],ring[1],ring[2],ring[3]]),
                    _ => crate::boundary::polygon_vector(ring.iter().copied(), mode == 1),
                };
            }
            1
        }};
    }
    catch_unwind(|| match width {
        4 => evaluate!(f32),
        8 => evaluate!(f64),
        _ => INVALID,
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller owns nf sizes, nc vertex labels, and disjoint output storage
/// for nc edge records, nc corner records and nc measurements. When np is
/// positive, points has np triples and normals and facing have nf entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_directed_edges_v1(
    nf: usize, nc: usize, np: usize,
    sizes: *const u32, labels: *const u32, points: *const Point,
    normals: *const Point, facing: *const i8,
    edges: *mut [u32; 4], corners: *mut [u32; 2], measured: *mut [f64; 2],
) -> i32 {
    if nf == 0 || nf > nc / 3 || nc > 4_000_000 || np > 4_000_000
        || sizes.is_null() || labels.is_null() || edges.is_null() || corners.is_null()
        || measured.is_null() || !sizes.is_aligned() || !labels.is_aligned()
        || !edges.is_aligned() || !corners.is_aligned() || !measured.is_aligned()
        || (np != 0 && (points.is_null() || normals.is_null() || facing.is_null()
            || !points.is_aligned() || !normals.is_aligned()))
    {
        return INVALID;
    }
    catch_unwind(|| {
        use crate::math::Vec3;
        let sizes = unsafe { slice::from_raw_parts(sizes, nf) };
        if sizes.iter().map(|&s| u64::from(s)).sum::<u64>() != nc as u64 {
            return INVALID;
        }
        let labels: Vec<_> = unsafe { slice::from_raw_parts(labels, nc) }
            .iter().map(|&v| v as usize).collect();
        let mut rest = labels.as_slice();
        let faces: Vec<_> = sizes.iter().map(|&n| {
            let (face, tail) = rest.split_at(n as usize);
            rest = tail;
            face
        }).collect();
        let Ok((index, mapping)) = crate::boundary::directed_edges(&faces) else {
            return INVALID;
        };
        let edges = unsafe { slice::from_raw_parts_mut(edges, nc) };
        let corners = unsafe { slice::from_raw_parts_mut(corners, nc) };
        let measured = unsafe { slice::from_raw_parts_mut(measured, nc) };
        let (points, normals) = if np == 0 {
            (Vec::new(), Vec::new())
        } else {
            let p = unsafe { slice::from_raw_parts(points, np) };
            let n = unsafe { slice::from_raw_parts(normals, nf) };
            let sign = unsafe { slice::from_raw_parts(facing, nf) };
            if sign.iter().any(|&v| v != 1 && v != -1) { return INVALID; }
            (p.iter().copied().map(Vec3::from_array).collect(),
             n.iter().zip(sign).map(|(&v,&s)| Vec3::from_array(v) * f64::from(s)).collect())
        };
        let mut used = vec![0; index.len()];
        for (dst, id) in corners.iter_mut().zip(mapping) {
            *dst = [id as u32, u32::from(index[id].uses[used[id]].1)];
            used[id] += 1;
        }
        for (i, edge) in index.iter().enumerate() {
            let [u,v] = edge.ends;
            edges[i] = [u as u32, v as u32, u32::MAX, u32::MAX];
            if np == 0 { continue; }
            let Ok((length, angle)) = edge.measure(&points, &normals) else {
                return INVALID;
            };
            measured[i] = [length, angle.map(f64::to_degrees).unwrap_or(f64::NAN)];
            if angle.is_some() {
                edges[i][2] = edge.uses[0].0 as u32;
                edges[i][3] = edge.uses[1].0 as u32;
            }
        }
        index.len() as i32
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller owns nf lengths, nc corner positions and nf disjoint output
/// records. Optional normal and display triangle buffers have nf rows.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_polygon_frames_v1(
    nf: usize, nc: usize, sizes: *const u32, points: *const Point,
    normals: *const Point, triangles: *const [[u32;3];2],
    mode: u32, inverse_distance: f64, output: *mut [f64;10],
) -> i32 {
    if nf == 0 || nf > nc/3 || nc > 4_000_000 || mode > 3
        || !inverse_distance.is_finite() || sizes.is_null() || points.is_null()
        || output.is_null() || !sizes.is_aligned() || !points.is_aligned()
        || !normals.is_aligned() || !triangles.is_aligned() || !output.is_aligned()
    { return INVALID; }
    catch_unwind(|| {
        use crate::{boundary::{PolygonFrame, quad_fold}, math::Vec3};
        let lengths = unsafe { slice::from_raw_parts(sizes, nf) };
        let mut points = unsafe { slice::from_raw_parts(points, nc) };
        let out = unsafe { slice::from_raw_parts_mut(output, nf) };
        for (i, (&size,row)) in lengths.iter().zip(out).enumerate() {
            if size < 3 || size as usize > points.len() { return INVALID; }
            let (ring, rest) = points.split_at(size as usize);
            points = rest;
            // Corner sampling uses the rebased direction even for faces
            // smaller than the diagnostic normalization floor.
            let floor = match mode { 2 => 1e-15, 3 => f64::MIN_POSITIVE, _ => 1e-14 };
            let Ok(mut frame) = PolygonFrame::measure(ring, mode == 0 || mode == 3, floor)
                else { return INVALID; };
            if mode == 3 && frame.magnitude == 0. {
                return INVALID;
            }
            let sign = if mode == 1 {
                frame.facing(frame.center * inverse_distance + Vec3::Z)
            } else { 1 };
            row[..3].copy_from_slice(&(frame.normal * f64::from(sign)).to_array());
            row[3] = frame.magnitude;
            row[4] = f64::from(sign);
            if mode != 0 { continue; }
            row[5] = frame.deviation(ring);
            if !normals.is_null() {
                frame.normal = Vec3::from_array(unsafe { *normals.add(i) });
                if !frame.normal.is_finite() { return INVALID; }
            }
            row[6] = frame.minimum_turn(ring, 0.00025);
            if !triangles.is_null() {
                let Ok(quad) = ring.try_into() else { return INVALID; };
                let pair = unsafe { *triangles.add(i) }.map(|tri|tri.map(|k|k as usize));
                let Ok(([a,b], angle)) = quad_fold(quad, pair) else { return INVALID; };
                row[7] = angle.to_degrees();
                row[8] = a as f64;
                row[9] = b as f64;
            }
        }
        if points.is_empty() { 0 } else { INVALID }
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides n contiguous XYZ triples and a separate output array of
/// n writable labels. All samples in a cell receive the same label.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_grid_labels_v1(
    n: usize, points: *const Point, scale: f64, out: *mut u32,
) -> i32 {
    if !(1..=MAX_CORNERS).contains(&n) || points.is_null() || out.is_null()
        || !points.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let xyz: Vec<_> = unsafe { slice::from_raw_parts(points, n) }
            .iter().copied().map(crate::math::Vec3::from_array).collect();
        let Ok(labels) = crate::spatial::grid_labels(&xyz, scale) else { return INVALID };
        for (slot, label) in unsafe { slice::from_raw_parts_mut(out, n) }.iter_mut().zip(labels) {
            *slot = label as u32;
        }
        1
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides n finite XYZ positions and n disjoint writable labels.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_exact_labels_v1(
    n: usize, points: *const Point, out: *mut u32,
) -> i32 {
    if !(1..=MAX_CORNERS).contains(&n) || points.is_null() || out.is_null()
        || !points.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let xyz = unsafe { slice::from_raw_parts(points, n) };
        let Ok(labels) = crate::spatial::exact_labels(xyz) else { return INVALID };
        for (slot, label) in unsafe { slice::from_raw_parts_mut(out, n) }.iter_mut().zip(labels) {
            *slot = label as u32;
        }
        1
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides n rows, one query, and n separate writable scores.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_feature_scores_v1(
    n: usize, rows: *const [f64; 7], query: *const [f64; 7], radius: f64, out: *mut f64,
) -> i32 {
    if !(1..=MAX_CORNERS).contains(&n) || rows.is_null() || query.is_null() || out.is_null()
        || !rows.is_aligned() || !query.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let feature = |[x, y, z, a, b, c, extent]: [f64; 7]| crate::spatial::SpatialDescriptor {
            center: crate::math::Vec3::from_array([x, y, z]),
            direction: crate::math::Vec3::from_array([a, b, c]),
            extent,
        };
        let target = feature(unsafe { *query });
        let scores = unsafe { slice::from_raw_parts_mut(out, n) };
        for (&row, score) in unsafe { slice::from_raw_parts(rows, n) }.iter().zip(scores) {
            let Ok(value) = target.residual(feature(row), radius, 0.15, [0.05, 0.01]) else {
                return INVALID;
            };
            *score = value.unwrap_or(-1.);
        }
        1
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides nv XYZ rows and the same buffers as vertex_groups_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_grid_groups_v1(
    nv: usize, nf: usize, nc: usize, sizes: *const u32, indices: *const u32,
    order: *mut u32, lengths: *mut u32, points: *const Point, scale: f64,
) -> i32 {
    if nv == 0 || nv > MAX_CORNERS || nc > MAX_CORNERS || points.is_null()
        || !points.is_aligned() || indices.is_null() || !indices.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let xyz: Vec<_> = unsafe { slice::from_raw_parts(points, nv) }
            .iter().copied().map(crate::math::Vec3::from_array).collect();
        let Ok(labels) = crate::spatial::grid_labels(&xyz, scale) else { return INVALID };
        let ids = unsafe { slice::from_raw_parts(indices, nc) };
        let mut mapped = Vec::with_capacity(nc);
        for &id in ids {
            let Some(&label) = labels.get(id as usize) else { return INVALID };
            mapped.push(label as u32);
        }
        unsafe { propc_sculta_vertex_groups_v1(nv, nf, nc, sizes, mapped.as_ptr(), order, lengths) }
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides n XYZ rows and a disjoint buffer of n XYZ rows.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_reflected_v1(
    n: usize, points: *const Point, plane: f64, out: *mut Point,
) -> i32 {
    if n > MAX_CORNERS || points.is_null() || out.is_null()
        || !points.is_aligned() || !out.is_aligned() { return INVALID; }
    catch_unwind(|| {
        let xyz: Vec<_> = unsafe { slice::from_raw_parts(points, n) }
            .iter().copied().map(crate::math::Vec3::from_array).collect();
        let Ok(rows) = crate::spatial::reflected_points(&xyz, 0, plane) else { return INVALID };
        let result = unsafe { slice::from_raw_parts_mut(out, n) };
        for (p, row) in result.iter_mut().zip(rows) { *p = row.to_array(); }
        1
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller supplies na+nb XYZ, fa+fb face sizes, nc local indices and two
/// disjoint output counts. The optional callback is valid throughout.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_mirror_rings_v1(
    na: usize, nb: usize, fa: usize, fb: usize, nc: usize,
    points: *const Point, sizes: *const u32, indices: *const u32, plane: f64,
    scale: f64, stop: Option<extern "C" fn() -> i32>, out: *mut [usize; 2],
) -> i32 {
    if na.max(nb).max(fa).max(fb).max(nc) > MAX_CORNERS || fa + fb > nc / 3
        || points.is_null() || sizes.is_null() || indices.is_null() || out.is_null()
        || !points.is_aligned() || !sizes.is_aligned() || !indices.is_aligned()
        || !out.is_aligned() { return INVALID; }
    catch_unwind(|| {
        let xyz: Vec<_> = unsafe { slice::from_raw_parts(points, na + nb) }
            .iter().copied().map(crate::math::Vec3::from_array).collect();
        let sizes = unsafe { slice::from_raw_parts(sizes, fa + fb) };
        if sizes.iter().map(|&n| n as u64).sum::<u64>() != nc as u64 { return INVALID; }
        let ids: Vec<_> = unsafe { slice::from_raw_parts(indices, nc) }
            .iter().map(|&v| v as usize).collect();
        let mut rest = ids.as_slice();
        let faces: Vec<_> = sizes.iter().map(|&n| {
            let (f, tail) = rest.split_at(n as usize);
            rest = tail;
            f
        }).collect();
        let Ok(diff) = crate::spatial::mirror_ring_difference(
            (&xyz[..na], faces[..fa].iter().copied()),
            (&xyz[na..], faces[fa..].iter().copied()),
            0, plane, scale, || stop.is_some_and(|f| f() != 0),
        ) else { return INVALID };
        unsafe { *out = diff };
        1
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides 2*n lengths, total XYZ rows and four disjoint result scalars.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_translation_residual_v1(
    n: usize, total: usize, sizes: *const u32, points: *const Point, out: *mut [f64;4],
) -> i32 {
    if n == 0 || n > MAX_CORNERS || total > MAX_CORNERS * 4
        || points.is_null() || sizes.is_null() || out.is_null()
        || !points.is_aligned() || !sizes.is_aligned() || !out.is_aligned() { return INVALID; }
    catch_unwind(|| {
        let sizes = unsafe { slice::from_raw_parts(sizes, n*2) };
        if sizes.iter().map(|&v| v as u64).sum::<u64>() != total as u64 { return INVALID; }
        let xyz: Vec<_> = unsafe { slice::from_raw_parts(points, total) }
            .iter().copied().map(crate::math::Vec3::from_array).collect();
        let mut rest = xyz.as_slice();
        let pairs: Vec<_> = sizes.chunks_exact(2).map(|lens| {
            let (a, tail) = rest.split_at(lens[0] as usize);
            let (b, tail) = tail.split_at(lens[1] as usize);
            rest = tail;
            (a, b)
        }).collect();
        match crate::spatial::translation_residual(&pairs) {
            Ok(Some((delta, error))) => {
                unsafe { *out = [delta.x, delta.y, delta.z, error] };
                1
            }
            Ok(None) => 2,
            Err(_) => INVALID,
        }
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides n+m XYZ rows, three tolerance settings, two output scalars
/// and a cancellation callback valid for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_mirror_plane_v1(
    n: usize, m: usize, points: *const Point, tolerance: *const [f64;3], budget: usize,
    stop: Option<extern "C" fn() -> i32>, out: *mut [f64;2],
) -> i32 {
    if n.max(m) > MAX_CORNERS || points.is_null() || tolerance.is_null() || out.is_null()
        || !points.is_aligned() || !tolerance.is_aligned() || !out.is_aligned() { return INVALID; }
    catch_unwind(|| {
        let xyz: Vec<_> = unsafe { slice::from_raw_parts(points, n+m) }
            .iter().copied().map(crate::math::Vec3::from_array).collect();
        match crate::spatial::mirror_plane(
            &xyz[..n], &xyz[n..], 0, unsafe { *tolerance }, budget,
            || stop.is_some_and(|f| f() != 0),
        ) {
            Ok(Some((plane, limit))) => {
                unsafe { *out = [plane, limit] };
                1
            }
            Ok(None) => 2,
            Err(_) => INVALID,
        }
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides n input XYZ rows, a pair of bounds rows and a disjoint
/// output with n rows (mapping) or 2 rows (padded region).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_unit_points_v1(
    mode: u32, n: usize, points: *const Point, bounds: *const [Point; 2],
    floor: f64, padding: f64, out: *mut Point,
) -> i32 {
    if mode > 3 || n > MAX_CORNERS || points.is_null() || bounds.is_null() || out.is_null()
        || !points.is_aligned() || !bounds.is_aligned() || !out.is_aligned() { return INVALID; }
    use crate::{math::Vec3, spatial::Envelope};
    let run = || -> Result<(), String> {
        let frame = Envelope::measure(unsafe { *bounds }.map(Vec3::from_array))?;
        let xyz: Vec<_> = unsafe { slice::from_raw_parts(points, n) }
            .iter().copied().map(Vec3::from_array).collect();
        let data = if mode == 3 {
            frame.volume_points(&xyz, floor)?
        } else if mode == 2 {
            let b = frame.unit_region(&xyz, floor, padding)?;
            vec![b.min, b.max]
        } else {
            frame.unit_points(&xyz, floor, mode == 1)?
        };
        let rows = unsafe { slice::from_raw_parts_mut(out, data.len()) };
        for (row, v) in rows.iter_mut().zip(data) { *row = v.to_array(); }
        Ok(())
    };
    if matches!(catch_unwind(run), Ok(Ok(()))) { 1 } else { INVALID }
}

/// # Safety
/// Caller provides n sample rows, m pairs of box limits and n output bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_region_mask_v1(
    n: usize, points: *const Point, m: usize, boxes: *const [Point;2], margin: f64, out: *mut u8,
) -> i32 {
    if n > MAX_CORNERS || m > MAX_CORNERS || points.is_null() || boxes.is_null() || out.is_null()
        || !points.is_aligned() || !boxes.is_aligned() { return INVALID; }
    use crate::math::{Aabb,Vec3};
    catch_unwind(|| {
        let xyz: Vec<_> = unsafe { slice::from_raw_parts(points, n) }
            .iter().copied().map(Vec3::from_array).collect();
        let regions: Vec<_> = unsafe { slice::from_raw_parts(boxes, m) }
            .iter().map(|b| Aabb { min: Vec3::from_array(b[0]), max: Vec3::from_array(b[1]) }).collect();
        let Ok(mask) = crate::spatial::region_mask(&xyz, &regions, margin) else { return INVALID };
        let rows = unsafe { slice::from_raw_parts_mut(out, n) };
        for (row, value) in rows.iter_mut().zip(mask) { *row = value as u8; }
        1
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides n+m XYZ rows, room for 2*budget disjoint output rows
/// and two counts for the added and removed samples respectively.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_grid_changes_v1(
    n: usize, m: usize, points: *const Point, scale: f64, budget: usize,
    out: *mut Point, counts: *mut [usize;2],
) -> i32 {
    if n.max(m).max(budget) > MAX_CORNERS || points.is_null() || out.is_null()
        || counts.is_null() || !points.is_aligned() || !out.is_aligned()
        || !counts.is_aligned() { return INVALID; }
    catch_unwind(|| {
        let xyz: Vec<_> = unsafe { slice::from_raw_parts(points, n+m) }
            .iter().copied().map(crate::math::Vec3::from_array).collect();
        let Ok(changes) = crate::spatial::grid_changes(&xyz[..n], &xyz[n..], scale, budget)
            else { return INVALID };
        unsafe { *counts = [changes[0].len(), changes[1].len()] };
        let rows = unsafe { slice::from_raw_parts_mut(out, 2 * budget) };
        for (row, value) in rows.iter_mut().zip(changes.into_iter().flatten()) {
            *row = value.to_array();
        }
        1
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides n source and m target rows, space for n pairs of indices
/// and n distances. The callback remains valid throughout the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_displacements_v1(
    n: usize, source: *const Point, m: usize, target: *const Point, limit: usize, floor: f64,
    stop: Option<extern "C" fn() -> i32>, ids: *mut [usize; 2], distances: *mut f64,
) -> i32 {
    if n > 256 || m > MAX_CORNERS || source.is_null() || target.is_null() || ids.is_null()
        || distances.is_null() || !source.is_aligned() || !target.is_aligned()
        || !ids.is_aligned() || !distances.is_aligned() { return INVALID; }
    catch_unwind(|| {
        let vectors = |r: &[Point]| r.iter().copied().map(crate::math::Vec3::from_array).collect::<Vec<_>>();
        let source = vectors(unsafe { slice::from_raw_parts(source, n) });
        let target = vectors(unsafe { slice::from_raw_parts(target, m) });
        let Ok(rows) = crate::spatial::displacement_rows(
            &source, &target, (limit > 0).then_some((limit, floor)), || stop.is_some_and(|f| f() != 0),
        ) else { return INVALID };
        let ids = unsafe { slice::from_raw_parts_mut(ids, n) };
        let distances = unsafe { slice::from_raw_parts_mut(distances, n) };
        for (k, &(i, j, d)) in rows.iter().enumerate() {
            ids[k] = [i, j];
            distances[k] = d;
        }
        rows.len() as i32
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides n measurement rows and a disjoint result triple.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_mirror_witness_v1(
    n: usize, rows: *const [f64; 6], plane: f64, tolerance: f64, out: *mut [f64; 3],
) -> i32 {
    use crate::spatial::MirrorWitness;
    if n > MAX_CORNERS || rows.is_null() || out.is_null()
        || !rows.is_aligned() || !out.is_aligned() { return INVALID; }
    catch_unwind(|| {
        let rows = unsafe { slice::from_raw_parts(rows, n) };
        let iter = rows.iter().enumerate().map(|(i, &[sample, origin, travel, partner_travel, before, after])| {
            (i, MirrorWitness { sample, origin, travel, partner_travel, before, after })
        });
        match MirrorWitness::strongest(iter, plane, tolerance) {
            Ok(Some((i, gain, positive, strong))) => {
                unsafe { *out = [gain, positive as u8 as f64, strong as u8 as f64] };
                i as i32 + 1
            }
            Ok(None) => 0,
            Err(_) => INVALID,
        }
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides n XYZ points, one pivot and n disjoint writable XYZ rows.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_relative_points_v1(
    n: usize, points: *const Point, pivot: *const Point, out: *mut Point,
) -> i32 {
    use crate::{math::Vec3, spatial::WitnessGap};
    if !(1..=100_000).contains(&n) || points.is_null() || pivot.is_null() || out.is_null()
        || !points.is_aligned() || !pivot.is_aligned() || !out.is_aligned() { return INVALID; }
    catch_unwind(|| {
        let origin = Vec3::from_array(unsafe { *pivot });
        let input = unsafe { slice::from_raw_parts(points, n) };
        let output = unsafe { slice::from_raw_parts_mut(out, n) };
        for (&point, row) in input.iter().zip(output) {
            let Ok(gap) = WitnessGap::measure(origin, Vec3::from_array(point), 0.) else { return INVALID };
            *row = gap.delta.to_array();
        }
        1
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller supplies n XYZ rows, three signed axes and a disjoint n-row output.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_signed_axes_v1(
    n: usize, points: *const Point, axes: *const [i8; 3], out: *mut Point,
) -> i32 {
    if n > MAX_CORNERS || points.is_null() || axes.is_null() || out.is_null()
        || !points.is_aligned() || !out.is_aligned() { return INVALID; }
    catch_unwind(|| {
        let input = unsafe { slice::from_raw_parts(points, n) };
        let output = unsafe { slice::from_raw_parts_mut(out, n) };
        crate::spatial::signed_axes_into(input, unsafe { *axes }, output).map_or(INVALID, |_| 1)
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides eight XYZ rows, six quads and six disjoint (axis, side) rows.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_box_panels_v1(
    points: *const Point, faces: *const [u32; 4], out: *mut [u32; 2],
) -> i32 {
    if points.is_null() || faces.is_null() || out.is_null()
        || !points.is_aligned() || !faces.is_aligned() || !out.is_aligned() { return INVALID; }
    catch_unwind(|| {
        let points = unsafe { slice::from_raw_parts(points, 8) };
        let faces = unsafe { slice::from_raw_parts(faces, 6) };
        let mut mesh = crate::PolyMesh::new();
        mesh.verts = points.iter().copied().map(crate::math::Vec3::from_array).collect();
        for row in faces {
            mesh.add_face(smallvec::SmallVec::<[usize; 4]>::from_buf(row.map(|v| v as usize)), 0, None);
        }
        let Ok(panels) = crate::box_grid::box_panels(&mesh) else { return INVALID };
        let rows = unsafe { slice::from_raw_parts_mut(out, 6) };
        for (row, (axis, side)) in rows.iter_mut().zip(panels) {
            *row = [axis as u32, side as u32];
        }
        1
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides n XYZ rows, one pivot and optionally m original offsets.
/// Output is disjoint and holds n triples for seed mode or one otherwise.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_exchange_pivot_v1(
    seed: u32, n: usize, points: *const Point, pivot: *const Point,
    m: usize, local: *const Point, out: *mut Point,
) -> i32 {
    use crate::{math::Vec3, spatial::{Envelope, exchange_seed}};
    if seed > 1 || n == 0 || n > MAX_CORNERS || m > MAX_CORNERS || (seed == 1 && m != 0)
        || points.is_null() || pivot.is_null() || out.is_null() || (m > 0 && local.is_null())
        || !points.is_aligned() || !pivot.is_aligned() || !local.is_aligned() || !out.is_aligned() {
        return INVALID;
    }
    let run = || -> Result<(), String> {
        let input = unsafe { slice::from_raw_parts(points, n) };
        let value = Vec3::from_array(unsafe { *pivot });
        if seed == 1 {
            let placed = exchange_seed(input, value)?;
            let target = unsafe { slice::from_raw_parts_mut(out, n) };
            for (dst, point) in target.iter_mut().zip(placed) {
                *dst = point.to_array();
            }
        } else {
            let bounds = Envelope::measure(input.iter().copied().map(Vec3::from_array))?;
            let offsets = (m != 0).then(|| unsafe { slice::from_raw_parts(local, m) });
            let result = bounds.exchange_pivot(value, offsets)?;
            unsafe { *out = result.to_array() };
        }
        Ok(())
    };
    if matches!(catch_unwind(run), Ok(Ok(()))) { 1 } else { INVALID }
}

/// # Safety
/// Caller provides n XYZ rows, three signed axes, local coordinates, optional
/// fallback coordinates and one disjoint result triple.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_bounds_anchor_v1(
    n: usize, points: *const Point, axes: *const [i8; 3], local: *const Point,
    fallback: *const Point, out: *mut Point,
) -> i32 {
    use crate::{math::Vec3, spatial::Envelope};
    if n > MAX_CORNERS || points.is_null() || axes.is_null() || local.is_null() || out.is_null()
        || !points.is_aligned() || !local.is_aligned() || !fallback.is_aligned() || !out.is_aligned() {
        return INVALID;
    }
    let run = || -> Result<(), String> {
        let input = unsafe { slice::from_raw_parts(points, n) };
        let bounds = Envelope::measure(input.iter().copied().map(Vec3::from_array))?;
        let previous = unsafe { fallback.as_ref() }.copied().map(Vec3::from_array);
        let point = bounds.oriented_anchor(Vec3::from_array(unsafe { *local }), unsafe { *axes }, previous)?;
        unsafe { *out = point.to_array() };
        Ok(())
    };
    if matches!(catch_unwind(run), Ok(Ok(()))) { 1 } else { INVALID }
}

/// # Safety
/// Caller provides n XYZ rows, nf polygon sizes, nc vertex indices, a query
/// and five disjoint output triples (origin, three basis rows and target).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_face_anchor_v1(
    n: usize, points: *const Point, nf: usize, sizes: *const u32, nc: usize, ids: *const u32,
    query: *const Point, choose: u32, epsilon: f64, out: *mut [Point; 5],
) -> i32 {
    use crate::{math::Vec3, spatial::FaceAnchor};
    if choose > 1 || (choose == 0 && nf != 1) || n > MAX_CORNERS || nc > MAX_CORNERS || nf > nc / 3 || nf == 0
        || points.is_null() || sizes.is_null() || ids.is_null() || query.is_null() || out.is_null()
        || !points.is_aligned() || !sizes.is_aligned() || !ids.is_aligned()
        || !query.is_aligned() || !out.is_aligned() { return INVALID; }
    catch_unwind(|| {
        let input = unsafe { slice::from_raw_parts(points, n) };
        let counts = unsafe { slice::from_raw_parts(sizes, nf) };
        if counts.iter().map(|&v| v as u64).sum::<u64>() != nc as u64 { return INVALID; }
        let mut rest = unsafe { slice::from_raw_parts(ids, nc) };
        let mut mesh = crate::PolyMesh::new();
        mesh.verts = input.iter().copied().map(Vec3::from_array).collect();
        for &count in counts {
            let (face, tail) = rest.split_at(count as usize);
            rest = tail;
            if count < 3 || face.iter().any(|&v| v as usize >= n) { return INVALID; }
            let row = face.iter().map(|&v| v as usize).collect::<smallvec::SmallVec<[usize; 4]>>();
            mesh.add_face(row, 0, None);
        }
        let q = Vec3::from_array(unsafe { *query });
        if choose == 1 {
            return FaceAnchor::nearest(&mesh, q, epsilon).map_or(INVALID, |id| id as i32);
        }
        let Ok(frame) = FaceAnchor::measure(&mesh, 0, epsilon) else { return INVALID };
        let Ok(at) = frame.position(q) else { return INVALID };
        let [x, y, z] = frame.basis;
        unsafe { *out = [frame.origin.to_array(), x, y, z, at.to_array()] };
        0
    }).unwrap_or(INVALID)
}

/// # Safety
/// Caller provides n source sizes and five disjoint output counters.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_face_tally_v1(
    n: usize,
    sizes: *const u32,
    out: *mut u32,
) -> i32 {
    if n > 4_000_000 || sizes.is_null() || out.is_null() || !sizes.is_aligned() || !out.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let rows: Vec<_> = unsafe { slice::from_raw_parts(sizes, n) }
            .iter()
            .map(|&x| x as usize)
            .collect();
        let Ok(t) = crate::spatial::FaceTally::measure(&rows) else {
            return INVALID;
        };
        let Ok(total) = u32::try_from(t.tessellated) else {
            return INVALID;
        };
        unsafe { slice::from_raw_parts_mut(out, 5) }.copy_from_slice(&[
            n as u32,
            t.triangles as u32,
            t.quads as u32,
            t.ngons as u32,
            total,
        ]);
        1
    })
    .unwrap_or(INVALID)
}

/// # Safety
/// Each input row is one part label followed by N point indices.
/// Both position buffers and both row buffers are immutable for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_panel_splits_v1(
    a: usize,
    b: usize,
    nq: usize,
    nt: usize,
    before: *const [f32; 3],
    after: *const [f32; 3],
    quads: *const [u32; 5],
    triangles: *const [u32; 4],
) -> i32 {
    if a.max(b).max(nq).max(nt) > 4_000_000
        || a.min(b).min(nq).min(nt) == 0
        || before.is_null()
        || after.is_null()
        || quads.is_null()
        || triangles.is_null()
        || !before.is_aligned()
        || !after.is_aligned()
        || !quads.is_aligned()
        || !triangles.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let point = |points: &[[f32; 3]], i: u32| {
            crate::math::Vec3::from_array(points[i as usize].map(f64::from))
        };
        let before = unsafe { slice::from_raw_parts(before, a) };
        let after = unsafe { slice::from_raw_parts(after, b) };
        let quads = unsafe { slice::from_raw_parts(quads, nq) };
        let triangles = unsafe { slice::from_raw_parts(triangles, nt) };
        if quads
            .iter()
            .any(|q| q[1..].iter().any(|&i| i as usize >= a))
            || triangles
                .iter()
                .any(|q| q[1..].iter().any(|&i| i as usize >= b))
        {
            return INVALID;
        }
        let q: Vec<_> = quads
            .iter()
            .map(|r| {
                (
                    r[0] as usize,
                    std::array::from_fn(|i| point(before, r[i + 1])),
                )
            })
            .collect();
        let t: Vec<_> = triangles
            .iter()
            .map(|r| {
                (
                    r[0] as usize,
                    std::array::from_fn(|i| point(after, r[i + 1])),
                )
            })
            .collect();
        crate::spatial::split_planar_quads(&q, &t, 1e6, 1e-5)
            .map(|ids| ids.len() as i32)
            .unwrap_or(INVALID)
    })
    .unwrap_or(INVALID)
}

/// # Safety
/// Caller provides np f64 positions, nf sizes, nc ordered labels,
/// 31 disjoint unsigned output counters and a disjoint density value.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_face_review_v1(
    np: usize,
    nf: usize,
    nc: usize,
    points: *const crate::math::Vec3,
    sizes: *const u32,
    indices: *const u32,
    ratio: f64,
    report: *mut u32,
    density: *mut f64,
) -> i32 {
    if np == 0
        || np > 4_000_000
        || nf == 0
        || nc > MAX_CORNERS
        || nf > nc / 3
        || points.is_null()
        || sizes.is_null()
        || indices.is_null()
        || report.is_null()
        || density.is_null()
        || !points.is_aligned()
        || !sizes.is_aligned()
        || !indices.is_aligned()
        || !report.is_aligned()
        || !density.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let sizes = unsafe { slice::from_raw_parts(sizes, nf) };
        if !valid_sizes(sizes, nc) {
            return INVALID;
        }
        let points = unsafe { slice::from_raw_parts(points, np) };
        let labels: Vec<_> = unsafe { slice::from_raw_parts(indices, nc) }
            .iter()
            .map(|&v| v as usize)
            .collect();
        let mut rest = labels.as_slice();
        let faces: Vec<_> = sizes
            .iter()
            .map(|&n| {
                let (q, t) = rest.split_at(n as usize);
                rest = t;
                q
            })
            .collect();
        let Ok(r) = crate::spatial::review_faces(points, &faces, (ratio != 0.).then_some(ratio))
        else {
            return INVALID;
        };
        let out = unsafe { slice::from_raw_parts_mut(report, 31) };
        out.fill(0);
        out[..7].copy_from_slice(&[
            nf as u32,
            r.tally.tessellated as u32,
            r.boundary as u32,
            r.overused as u32,
            r.inconsistent as u32,
            r.pinches as u32,
            r.inverted as u32,
        ]);
        for (row, ids) in out[7..].chunks_exact_mut(4).zip([
            r.duplicates,
            r.triangles,
            r.ngons,
            r.collapsed,
            r.folded,
            r.transitions,
        ]) {
            row[0] = ids.len() as u32;
            for (v, i) in row[1..].iter_mut().zip(ids) {
                *v = i as u32;
            }
        }
        unsafe {
            *density = r.density.unwrap_or(0.);
        }
        1
    })
    .unwrap_or(INVALID)
}

/// # Safety
/// Caller provides n source points, n destination points for checks and
/// an exclusive three-double result. All input lengths are identical.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_axis_placement_v1(
    count: usize,
    points: *const Point,
    result: *const Point,
    axis: usize,
    mode: i32,
    target_mm: f64,
    origin_mm: f64,
    offset: *mut Point,
) -> i32 {
    use crate::math::Vec3;
    use crate::spatial::{Envelope, MetricConversion, verify_placement, verify_span_change};
    if count == 0
        || count > MAX_CORNERS
        || points.is_null()
        || !points.is_aligned()
        || offset.is_null()
        || !offset.is_aligned()
        || axis >= 3
        || (mode != 0 && (result.is_null() || !result.is_aligned()))
    {
        return INVALID;
    }
    catch_unwind(|| {
        let rows = |ptr: *const Point| {
            unsafe { slice::from_raw_parts(ptr, count) }
                .iter()
                .copied()
                .map(Vec3::from_array)
                .collect::<Vec<_>>()
        };
        let source = rows(points);
        let mut metres = [0.; 2];
        if matches!(mode, 0..=2) {
            let inputs = [target_mm, if mode == 2 { origin_mm } else { 0. }];
            if MetricConversion::MillimetresByDivision.convert(&inputs, &mut metres).is_err() {
                return INVALID;
            }
        }
        let [target_m, origin_m] = metres;
        if mode == 0 {
            let Ok(bounds) = Envelope::measure(source) else {
                return INVALID;
            };
            let Ok((_, relative)) = bounds.center_placement(axis, target_m) else {
                return INVALID;
            };
            unsafe { *offset = relative.to_array() };
            return 1;
        }
        let target = rows(result);
        let ok = match mode {
            1 => verify_placement(&source, &target, axis, target_m, None, 2e-5).is_ok(),
            2 => verify_placement(
                &source,
                &target,
                axis,
                target_m,
                Some(origin_m),
                2e-5,
            )
            .is_ok(),
            3 => verify_placement(&source, &target, axis, 0., Some(0.), 0.).is_ok(),
            4 | -4 => verify_span_change(&source, &target, axis, mode.signum() as i8, 1e-6).is_ok(),
            _ => return INVALID,
        };
        i32::from(ok)
    })
    .unwrap_or(INVALID)
}

/// Compile bounds, native movement and ordered sheet corners, or check a replay.
/// # Safety
/// Caller supplies three XYZ rows (center, dimensions, source) in millimetres,
/// count Y-up points in metres and six exclusive output rows.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_primitive_v1(
    kind: u32,
    linked: u32,
    input: *const [Point; 3],
    count: usize,
    points: *const Point,
    thickness_mm: f64,
    output: *mut [Point; 6],
) -> i32 {
    use crate::math::Vec3;
    use crate::spatial::{PrimitiveSize, primitive_move_mm};
    if input.is_null()
        || !input.is_aligned()
        || output.is_null()
        || !output.is_aligned()
        || count > MAX_CORNERS
        || (count > 0 && (points.is_null() || !points.is_aligned()))
        || linked > 1
        || !thickness_mm.is_finite()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let [center, dims, source] = unsafe { *input }.map(Vec3::from_array);
        if !center.is_finite() || !source.is_finite() {
            return INVALID;
        }
        let size = match kind {
            0 => PrimitiveSize::Box(dims),
            1 => PrimitiveSize::Sheet(dims.x, dims.z),
            2 => PrimitiveSize::Revolution(dims.x, dims.y),
            3 => PrimitiveSize::Sphere(dims.x),
            4 => PrimitiveSize::Torus(dims.x, dims.y),
            _ => return INVALID,
        };
        let Ok(span) = size.span() else {
            return INVALID;
        };
        let mut rows = [[0.; 3]; 6];
        rows[0] = primitive_move_mm(center, (linked == 1).then_some(source)).to_array();
        rows[1] = span.to_array();
        if kind == 1 {
            let Ok(sheet) = size.sheet_mm(center) else {
                return INVALID;
            };
            rows[2..].copy_from_slice(&sheet.map(Vec3::to_array));
        }
        if count > 0 {
            let actual: Vec<_> = unsafe { slice::from_raw_parts(points, count) }
                .iter()
                .copied()
                .map(Vec3::from_array)
                .collect();
            let check = if thickness_mm >= 0. {
                size.check_sheet_mm(center, thickness_mm, &actual)
            } else {
                size.check_mm(center, &actual)
            };
            if check.is_err() {
                return 0;
            }
        }
        unsafe { *output = rows };
        1
    })
    .unwrap_or(INVALID)
}

/// # Safety
/// Caller provides nf sizes and owners, nc vertex labels, n local pairs
/// and exclusive storage for n address rows.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_part_corners_v1(
    np: usize,
    nf: usize,
    nc: usize,
    sizes: *const u32,
    labels: *const u32,
    owners: *const u32,
    n: usize,
    pairs: *const [u32; 2],
    out: *mut [u32; 4],
) -> i32 {
    if np == 0
        || np > MAX_CORNERS
        || nf == 0
        || nf > nc / 3
        || nc > MAX_CORNERS
        || !(1..=32).contains(&n)
        || [sizes, labels, owners]
            .iter()
            .any(|p| p.is_null() || !p.is_aligned())
        || pairs.is_null()
        || !pairs.is_aligned()
        || out.is_null()
        || !out.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let Ok(rows) = crate::spatial::PartMembership::corner_addresses(
            np,
            unsafe { slice::from_raw_parts(sizes, nf) },
            unsafe { slice::from_raw_parts(labels, nc) },
            unsafe { slice::from_raw_parts(owners, nf) },
            unsafe { slice::from_raw_parts(pairs, n) },
        ) else {
            return INVALID;
        };
        unsafe { slice::from_raw_parts_mut(out, n) }.copy_from_slice(&rows);
        1
    })
    .unwrap_or(INVALID)
}

/// # Safety
/// Caller provides nf sizes and owners, nc vertex labels and exclusive
/// outputs of nf face flags, nc corner flags and np point indices.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_part_membership_v1(
    np: usize,
    nf: usize,
    nc: usize,
    sizes: *const u32,
    labels: *const u32,
    owners: *const u32,
    selected: u32,
    independent: u32,
    faces: *mut u8,
    corners: *mut u8,
    points: *mut u32,
) -> i32 {
    if np == 0
        || np > MAX_CORNERS
        || nf == 0
        || nf > nc / 3
        || nc > MAX_CORNERS
        || [sizes, labels, owners]
            .iter()
            .any(|p| p.is_null() || !p.is_aligned())
        || faces.is_null()
        || corners.is_null()
        || points.is_null()
        || !points.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let Ok(part) = crate::spatial::PartMembership::collect(
            np,
            unsafe { slice::from_raw_parts(sizes, nf) },
            unsafe { slice::from_raw_parts(labels, nc) },
            unsafe { slice::from_raw_parts(owners, nf) },
            selected,
            independent != 0,
        ) else {
            return INVALID;
        };
        let face_mask = unsafe { slice::from_raw_parts_mut(faces, nf) };
        face_mask.fill(0);
        for id in part.faces {
            face_mask[id] = 1;
        }
        for (i, active) in part.corners.into_iter().enumerate() {
            unsafe { *corners.add(i) = u8::from(active) };
        }
        for (i, &id) in part.points.iter().enumerate() {
            unsafe { *points.add(i) = id as u32 };
        }
        part.points.len() as i32
    })
    .unwrap_or(INVALID)
}

/// # Safety
/// Caller provides two streams of np positions, n permitted point IDs
/// and an exclusive output for at most n changed IDs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_owned_changes_v1(
    np: usize,
    before: *const Point,
    after: *const Point,
    n: usize,
    ids: *const u32,
    output: *mut u32,
) -> i32 {
    if n == 0
        || n > np
        || np > MAX_CORNERS
        || ids.is_null()
        || !ids.is_aligned()
        || output.is_null()
        || !output.is_aligned()
        || [before, after]
            .iter()
            .any(|p| p.is_null() || !p.is_aligned())
    {
        return -1;
    }
    catch_unwind(|| {
        let rows = |p| {
            unsafe { slice::from_raw_parts(p, np) }
                .iter()
                .copied()
                .map(crate::math::Vec3::from_array)
                .collect::<Vec<_>>()
        };
        let allowed: Vec<_> = unsafe { slice::from_raw_parts(ids, n) }
            .iter()
            .map(|&id| id as usize)
            .collect();
        let Ok(changed) = crate::spatial::owned_changes(&rows(before), &rows(after), &allowed)
        else {
            return -1;
        };
        for (i, &id) in changed.iter().enumerate() {
            unsafe { *output.add(i) = id as u32 };
        }
        changed.len() as i32
    })
    .unwrap_or(-1)
}

/// # Safety
/// Caller provides two streams of np part positions, n local changed IDs
/// and exclusive space for three measurement rows plus n displacements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_movement_mm_v1(
    np: usize,
    before: *const Point,
    after: *const Point,
    n: usize,
    ids: *const u32,
    output: *mut Point,
) -> i32 {
    if n == 0
        || n > np
        || np > MAX_CORNERS
        || ids.is_null()
        || !ids.is_aligned()
        || output.is_null()
        || !output.is_aligned()
        || [before, after]
            .iter()
            .any(|p| p.is_null() || !p.is_aligned())
    {
        return INVALID;
    }
    catch_unwind(|| {
        let rows = |p| {
            unsafe { slice::from_raw_parts(p, np) }
                .iter()
                .copied()
                .map(crate::math::Vec3::from_array)
                .collect::<Vec<_>>()
        };
        let changed: Vec<_> = unsafe { slice::from_raw_parts(ids, n) }
            .iter()
            .map(|&id| id as usize)
            .collect();
        let Ok(data) =
            crate::spatial::movement_observations_mm(&rows(before), &rows(after), &changed)
        else {
            return INVALID;
        };
        for (i, row) in data.into_iter().enumerate() {
            unsafe { *output.add(i) = row.to_array() };
        }
        1
    })
    .unwrap_or(INVALID)
}

/// # Safety
/// Caller provides n rows per input. A non-null output requests n stored
/// targets from positions and millimetre offsets instead of a comparison.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_point_rows_v1(
    n: usize,
    left: *const Point,
    right: *const Point,
    tolerance: f64,
    output: *mut Point,
) -> i32 {
    if n == 0
        || n > MAX_CORNERS
        || (!output.is_null() && !output.is_aligned())
        || [left, right].iter().any(|p| p.is_null() || !p.is_aligned())
    {
        return INVALID;
    }
    catch_unwind(|| {
        let rows = |p| {
            unsafe { slice::from_raw_parts(p, n) }
                .iter()
                .copied()
                .map(crate::math::Vec3::from_array)
                .collect::<Vec<_>>()
        };
        let (a, b) = (rows(left), rows(right));
        if output.is_null() {
            return crate::spatial::within_components(&a, &b, tolerance)
                .map(i32::from)
                .unwrap_or(INVALID);
        }
        let Ok(targets) = crate::spatial::stored_targets_mm(&a, &b) else {
            return INVALID;
        };
        unsafe { slice::from_raw_parts_mut(output, n) }.copy_from_slice(&targets);
        1
    })
    .unwrap_or(INVALID)
}

/// # Safety
/// Caller provides np positions for both states, nf sizes, nc vertex IDs,
/// four control values and 17 exclusive output doubles. For a flush resize
/// the two compact boxes are concatenated, each with local vertex labels.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_panel_change_v1(
    np: usize,
    before: *const Point,
    after: *const Point,
    nf: usize,
    sizes: *const u32,
    nc: usize,
    labels: *const u32,
    cap: i32,
    controls: *const [f64; 4],
    output: *mut [f64; 17],
) -> i32 {
    use crate::{
        PolyMesh,
        math::Vec3,
        spatial::{FlushResize, RecessChange},
    };
    if np == 0
        || np > MAX_CORNERS
        || nf == 0
        || nf > nc / 3
        || nc > MAX_CORNERS
        || [before, after]
            .iter()
            .any(|p| p.is_null() || !p.is_aligned())
        || [sizes, labels]
            .iter()
            .any(|p| p.is_null() || !p.is_aligned())
        || controls.is_null()
        || !controls.is_aligned()
        || output.is_null()
        || !output.is_aligned()
        || cap < -1
        || (cap == -1 && (np != 16 || nf != 12 || nc != 48))
    {
        return INVALID;
    }
    catch_unwind(|| {
        let values = unsafe { *controls };
        let rows = |p| {
            unsafe { slice::from_raw_parts(p, np) }
                .iter()
                .copied()
                .map(Vec3::from_array)
                .collect::<Vec<_>>()
        };
        let old = rows(before);
        let new = rows(after);
        let ids = unsafe { slice::from_raw_parts(labels, nc) };
        let mut a = PolyMesh::new();
        let mut b = PolyMesh::new();
        if cap == -1 {
            a.verts = old[..8].to_vec();
            b.verts = old[8..].to_vec();
        } else {
            a.verts = old;
        }
        let mut cursor = 0;
        for (i, &size) in unsafe { slice::from_raw_parts(sizes, nf) }
            .iter()
            .enumerate()
        {
            let mesh = if cap == -1 && i >= 6 { &mut b } else { &mut a };
            let end = cursor + size as usize;
            if size < 3
                || end > nc
                || ids[cursor..end]
                    .iter()
                    .any(|&v| v as usize >= mesh.verts.len())
            {
                return INVALID;
            }
            mesh.add_face(
                ids[cursor..end]
                    .iter()
                    .map(|&v| v as usize)
                    .collect::<Vec<_>>(),
                0,
                None,
            );
            cursor = end;
        }
        if cursor != nc {
            return INVALID;
        }
        let mut out = [0.; 17];
        if cap == -1 {
            let [x, y, z, width] = values;
            let Ok(r) = FlushResize::check(
                &a,
                &b,
                &new[..8],
                &new[8..],
                Vec3::new(x, y, z),
                width / 1000.,
                2e-6,
            ) else {
                return INVALID;
            };
            out[..9].copy_from_slice(&[
                r.width * 1000.,
                r.prior * 1000.,
                r.travel * 1000.,
                r.error * 1000.,
                r.area * 1e6,
                r.plane_z * 1000.,
                r.anchor.x * 1000.,
                r.anchor.y * 1000.,
                r.anchor.z * 1000.,
            ]);
        } else {
            let [inset, from, to, _] = values;
            let Ok(r) = RecessChange::check(
                &a,
                &new,
                cap as usize,
                inset / 1000.,
                from / 1000.,
                to / 1000.,
                2e-6,
            ) else {
                return INVALID;
            };
            out[..4].copy_from_slice(&r.walls.map(|x| x as f64));
            out[4..8].copy_from_slice(&r.prior.map(|x| x * 1000.));
            out[8..12].copy_from_slice(&r.heights.map(|x| x * 1000.));
            out[12..16].copy_from_slice(&r.levels.map(|x| x * 1000.));
            out[16] = r.error * 1000.;
        }
        unsafe { *output = out };
        1
    })
    .unwrap_or(INVALID)
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_resize_ratio_v1(
    initial: f64,
    current: f64,
    target: f64,
    minimum: f64,
) -> f64 {
    crate::spatial::resize_ratio(initial, current, target, minimum).unwrap_or(0.)
}

/// # Safety
/// Caller provides two triangle streams, np positions, 13 output doubles
/// and np exclusive triples of signed layout coordinates.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_seat_v1(
    na: usize,
    moving: *const [Point; 3],
    nb: usize,
    support: *const [Point; 3],
    np: usize,
    points: *const Point,
    tolerance: f64,
    metrics: *mut [f64; 13],
    layout: *mut [i64; 3],
) -> i32 {
    use crate::math::Vec3;
    if [na, nb, np].iter().any(|&n| n == 0 || n > MAX_CORNERS)
        || [moving, support]
            .iter()
            .any(|p| p.is_null() || !p.is_aligned())
        || points.is_null()
        || !points.is_aligned()
        || metrics.is_null()
        || !metrics.is_aligned()
        || layout.is_null()
        || !layout.is_aligned()
    {
        return -4;
    }
    catch_unwind(|| {
        let tris = |p: *const [Point; 3], n| {
            unsafe { slice::from_raw_parts(p, n) }
                .iter()
                .map(|t| t.map(Vec3::from_array))
                .collect::<Vec<_>>()
        };
        let xyz = unsafe { slice::from_raw_parts(points, np) }
            .iter()
            .copied()
            .map(Vec3::from_array)
            .collect::<Vec<_>>();
        let Some(seat) = crate::spatial::RectangularSeat::inspect(
            &tris(moving, na),
            &tris(support, nb),
            &xyz,
            tolerance,
            100000.,
        ) else {
            return 0;
        };
        let out = unsafe { &mut *metrics };
        out[..2].copy_from_slice(&seat.center);
        out[2..5].copy_from_slice(&seat.size);
        for (pair, corner) in out[5..].chunks_exact_mut(2).zip(seat.corners) {
            pair.copy_from_slice(&corner);
        }
        unsafe { slice::from_raw_parts_mut(layout, np) }.copy_from_slice(&seat.layout);
        seat.side
    })
    .unwrap_or(-4)
}

/// # Safety
/// Caller provides np positions and optional stable labels, nf face sizes,
/// nc vertex labels and nf exclusive output offsets.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_loop_origins_v1(
    np: usize,
    points: *const Point,
    ids: *const u64,
    nf: usize,
    sizes: *const u32,
    nc: usize,
    corners: *const u32,
    output: *mut u32,
) -> i32 {
    if np == 0
        || np > MAX_CORNERS
        || nf == 0
        || nf > nc / 3
        || nc > MAX_CORNERS
        || points.is_null()
        || !points.is_aligned()
        || (!ids.is_null() && !ids.is_aligned())
        || [sizes, corners]
            .iter()
            .any(|p| p.is_null() || !p.is_aligned())
        || output.is_null()
        || !output.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let xyz = unsafe { slice::from_raw_parts(points, np) }
            .iter()
            .copied()
            .map(crate::math::Vec3::from_array)
            .collect::<Vec<_>>();
        let labels = (!ids.is_null()).then(|| unsafe { slice::from_raw_parts(ids, np) });
        let Ok(rows) = crate::spatial::loop_origins(
            &xyz,
            labels,
            unsafe { slice::from_raw_parts(sizes, nf) },
            unsafe { slice::from_raw_parts(corners, nc) },
        ) else {
            return INVALID;
        };
        for (i, id) in rows.into_iter().enumerate() {
            unsafe { *output.add(i) = id as u32 };
        }
        1
    })
    .unwrap_or(INVALID)
}

/// # Safety
/// Caller provides n coordinate pairs and one exclusive output double.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_movement_summary_v1(
    n: usize,
    pairs: *const [Point; 2],
    peak: *mut f64,
) -> i32 {
    if n == 0
        || n > MAX_CORNERS
        || pairs.is_null()
        || !pairs.is_aligned()
        || peak.is_null()
        || !peak.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let samples = unsafe { slice::from_raw_parts(pairs, n) }
            .iter()
            .map(|p| p.map(crate::math::Vec3::from_array))
            .collect::<Vec<_>>();
        let Ok((count, d)) = crate::spatial::movement_summary(&samples, 1000., 0.001) else {
            return INVALID;
        };
        unsafe { *peak = d };
        count as i32
    })
    .unwrap_or(INVALID)
}

/// # Safety
/// Caller provides n input samples, two region limits, optional focus, optional
/// n owner labels with k flags and exclusive space for k+3 output integers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_region_samples_v1(
    n: usize,
    points: *const Point,
    limits: *const [Point; 2],
    focus: *const Point,
    k: usize,
    tags: *const i32,
    allowed: *const u8,
    output: *mut i32,
) -> i32 {
    use crate::{
        math::Vec3,
        spatial::{Envelope, RegionSamples},
    };
    if n == 0
        || n > MAX_CORNERS
        || k > MAX_CORNERS
        || points.is_null()
        || !points.is_aligned()
        || limits.is_null()
        || !limits.is_aligned()
        || output.is_null()
        || !output.is_aligned()
        || (!focus.is_null() && !focus.is_aligned())
        || (!tags.is_null() && (!tags.is_aligned() || allowed.is_null()))
    {
        return INVALID;
    }
    catch_unwind(|| {
        let xyz = unsafe { slice::from_raw_parts(points, n) }
            .iter()
            .copied()
            .map(Vec3::from_array)
            .collect::<Vec<_>>();
        let [lo, hi] = unsafe { *limits }.map(Vec3::from_array);
        let Ok(bounds) = Envelope::measure([lo, hi]) else {
            return INVALID;
        };
        if bounds.bounds.min != lo || bounds.bounds.max != hi {
            return INVALID;
        }
        let bias = (!focus.is_null()).then(|| (Vec3::from_array(unsafe { *focus }), 0.7, 0.3));
        let flags: Vec<bool> = if tags.is_null() {
            vec![]
        } else {
            unsafe { slice::from_raw_parts(allowed, k) }
                .iter()
                .map(|&v| v != 0)
                .collect()
        };
        let filter = (!tags.is_null())
            .then(|| (unsafe { slice::from_raw_parts(tags, n) }, flags.as_slice()));
        let Ok(result) = RegionSamples::select(&xyz, bounds.bounds, filter, bias) else {
            return INVALID;
        };
        let out = unsafe { slice::from_raw_parts_mut(output, k + 3) };
        out[0] = result.count as i32;
        out[1] = result.nearest.map_or(-1, |i| i as i32);
        out[2] = result.owners.len() as i32;
        for (dst, id) in out[3..].iter_mut().zip(result.owners) {
            *dst = id as i32;
        }
        1
    })
    .unwrap_or(INVALID)
}

/// # Safety
/// Caller provides two ordered min/max pairs and one exclusive result.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_padded_overlap_v1(
    limits: *const [Point; 4],
    width: f64,
    result: *mut f64,
) -> i32 {
    use crate::math::{Aabb, Vec3};
    if limits.is_null() || !limits.is_aligned() || result.is_null() || !result.is_aligned() {
        return INVALID;
    }
    let [a, b, c, d] = unsafe { *limits }.map(Vec3::from_array);
    let first = Aabb { min: a, max: b };
    let second = Aabb { min: c, max: d };
    let Ok(value) = crate::spatial::padded_overlap(first, second, width) else {
        return INVALID;
    };
    unsafe { result.write(value) };
    1
}

/// # Safety
/// Caller provides n points, k landmarks, exclusive output for two triples
/// and optionally an exclusive output for n adjusted points.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_sample_frame_v1(
    n: usize,
    points: *const Point,
    k: usize,
    landmarks: *const Point,
    divisor: f64,
    change: f64,
    frame: *mut [Point; 2],
    adjusted: *mut Point,
) -> i32 {
    use crate::spatial::SampleFrame;
    if !(1..=MAX_CORNERS).contains(&n)
        || !(1..=MAX_CORNERS).contains(&k)
        || points.is_null()
        || !points.is_aligned()
        || landmarks.is_null()
        || !landmarks.is_aligned()
        || frame.is_null()
        || !frame.is_aligned()
        || (!adjusted.is_null() && !adjusted.is_aligned())
    {
        return INVALID;
    }
    std::panic::catch_unwind(|| {
        let xyz = unsafe { slice::from_raw_parts(points, n) };
        let anchors = unsafe { slice::from_raw_parts(landmarks, k) };
        let Ok(value) = SampleFrame::measure(xyz, anchors, divisor) else {
            return INVALID;
        };
        if !adjusted.is_null() {
            let out = unsafe { slice::from_raw_parts_mut(adjusted, n) };
            out.copy_from_slice(xyz);
            if value.stretch(out, change).is_err() {
                return INVALID;
            }
        }
        unsafe { frame.write([value.center.to_array(), value.size.to_array()]) };
        value.axis as i32 + 1
    })
    .unwrap_or(INVALID)
}

/// # Safety
/// Caller provides n ordered positions and n authored corner normals.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_panel_direction_v1(
    n: usize,
    points: *const Point,
    normals: *const Point,
) -> i32 {
    use crate::boundary::PolygonFrame;
    if !(3..=MAX_CORNERS).contains(&n)
        || points.is_null()
        || !points.is_aligned()
        || normals.is_null()
        || !normals.is_aligned()
    {
        return INVALID;
    }
    let ring = unsafe { slice::from_raw_parts(points, n) };
    let authored = unsafe { slice::from_raw_parts(normals, n) };
    // This is an exact transfer guard. Diagnostic normalization floors
    // must not turn a small, valid direction into a shorter vector.
    let Ok(frame) = PolygonFrame::measure(ring, true, f64::MIN_POSITIVE) else {
        return INVALID;
    };
    i32::from(frame.magnitude > 0. && authored.iter().all(|&v| v == frame.normal.to_array()))
}

fn panel_depth_mm(travel: f64) -> Result<f64, String> {
    crate::spatial::measured_step(travel, 1000., 0., 3, None)?
        .ok_or_else(|| "Missing panel travel".to_string())
}

fn seam_caps(input: &[u8]) -> Result<serde_json::Value, String> {
    use crate::{
        math::Vec3,
        spatial::{SeamCap, SeamLimits},
    };
    #[derive(serde::Deserialize)]
    struct Request {
        vertices: Vec<Point>,
        faces: Vec<Vec<usize>>,
        scope: Vec<usize>,
        moves: Vec<(usize, Point)>,
    }
    let data: Request = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if data.scope.len() > 64
        || data.vertices.len() > MAX_CORNERS
        || data.faces.iter().map(Vec::len).sum::<usize>() > MAX_CORNERS
    {
        return Err("cap selection exceeds the supported region".into());
    }
    let points: Vec<_> = data.vertices.into_iter().map(Vec3::from_array).collect();
    let moves: Vec<_> = data
        .moves
        .into_iter()
        .map(|(i, p)| (i, Vec3::from_array(p)))
        .collect();
    let limits = SeamLimits {
        alignment: 0.9998,
        min_area: 1e-8,
        plane_span: 0.00015,
        min_clearance: 0.001,
        max_travel_fraction: 0.6,
        min_travel: 0.0001,
    };
    let caps = SeamCap::find(&points, &data.faces, &data.scope, &moves, &limits)?;
    let depths = caps.iter().map(|cap| panel_depth_mm(cap.travel)).collect::<Result<Vec<_>, _>>()?;
    let rows: Vec<_> = caps
        .into_iter()
        .map(|cap| {
            (
                cap.region,
                cap.corners,
                cap.positions,
                cap.polygons,
                cap.travel,
            )
        })
        .collect();
    Ok(serde_json::json!({"caps": rows, "depthsMm": depths}))
}

/// # Safety
/// Caller provides a bounded JSON request and a disjoint response buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_seam_cap_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { crate::studio_operations::run_json(input, len, output, capacity, seam_caps) }
}

/// # Safety
/// Caller provides n XYZ samples, k source sizes, n mask bytes and four
/// output doubles. All buffers must be disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_cloud_region_v1(
    n: usize,
    points: *const Point,
    k: usize,
    sizes: *const usize,
    span: f64,
    mode: u32,
    mask: *mut u8,
    frame: *mut [f64; 4],
) -> i32 {
    use crate::{math::Vec3, spatial::CloudRegion};
    if n == 0
        || n > MAX_CORNERS
        || k == 0
        || k > MAX_CORNERS
        || mode > 1
        || points.is_null()
        || !points.is_aligned()
        || sizes.is_null()
        || !sizes.is_aligned()
        || mask.is_null()
        || frame.is_null()
        || !frame.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let points: Vec<_> = unsafe { slice::from_raw_parts(points, n) }
            .iter()
            .copied()
            .map(Vec3::from_array)
            .collect();
        let sizes = unsafe { slice::from_raw_parts(sizes, k) };
        if mode == 1 {
            if sizes != [n] {
                return INVALID;
            }
            let Ok((c, r)) = CloudRegion::robust_radius(&points) else {
                return INVALID;
            };
            unsafe {
                frame.write([c.x, c.y, c.z, r]);
            }
            return 1;
        }
        let Ok(region) = CloudRegion::relative(&points, sizes, &[0, 2, 1], span, 0.065, 0.3) else {
            return INVALID;
        };
        let selected = unsafe { slice::from_raw_parts_mut(mask, n) };
        selected.fill(0);
        for id in region.indices {
            selected[id] = 1;
        }
        region.regions as i32
    })
    .unwrap_or(INVALID)
}

/// # Safety
/// Caller provides n XYZ samples, nf contiguous ring lengths (empty for
/// unstructured points), optional [x,y,z,span] and seven disjoint output doubles.
/// Window rows end with +1 for whole-part coverage or -1 for local coverage.
/// Older workers left that field zero. Non-window rows still end in a direction.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_selection_frame_v1(
    n: usize,
    points: *const Point,
    nf: usize,
    sizes: *const u32,
    window: *const [f64; 4],
    output: *mut [f64; 7],
) -> i32 {
    use crate::{
        math::Vec3,
        spatial::{Envelope, SelectionFrame, WitnessGap, landmark_center},
    };
    if n == 0
        || n > MAX_CORNERS
        || nf > n / 3
        || points.is_null()
        || !points.is_aligned()
        || (nf != 0 && (sizes.is_null() || !sizes.is_aligned() || !window.is_null()))
        || !window.is_aligned()
        || output.is_null()
        || !output.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let points = unsafe { slice::from_raw_parts(points, n) };
        let mut row = [0.; 7];
        if !window.is_null() {
            let [x, y, z, span] = unsafe { *window };
            let Ok(bounds) = Envelope::measure(points.iter().copied().map(Vec3::from_array)) else {
                return INVALID;
            };
            let center = Vec3::new(x, y, z);
            let Ok(region) = bounds.clipped_window(center, span) else {
                return INVALID;
            };
            row[..3].copy_from_slice(&region.min.to_array());
            row[3..6].copy_from_slice(&region.max.to_array());
            // Use the vertex centroid, not the midpoint of the bounding box.
            let Ok(gap) =
                landmark_center(points).and_then(|mean| WitnessGap::measure(mean, center, 0.))
            else {
                return INVALID;
            };
            row[6] = if span >= bounds.longest && gap.distance < 0.3 * span {
                1.
            } else {
                -1.
            };
        } else {
            let counts = if nf == 0 {
                &[][..]
            } else {
                unsafe { slice::from_raw_parts(sizes, nf) }
            };
            if nf != 0 && !valid_sizes(counts, n) {
                return INVALID;
            }
            let Ok(frame) =
                SelectionFrame::measure(points, counts, Vec3::new(0.38, 0.32, -0.38), 1e-10)
            else {
                return INVALID;
            };
            row[..3].copy_from_slice(&frame.center.to_array());
            row[3] = frame.diagonal;
            row[4..].copy_from_slice(&frame.direction.to_array());
        }
        if !row.iter().all(|v| v.is_finite()) {
            return INVALID;
        }
        unsafe {
            output.write(row);
        }
        1
    })
    .unwrap_or(INVALID)
}

fn patch_support(input: &[u8]) -> Result<serde_json::Value, String> {
    use crate::{math::Vec3, spatial::PatchSupport};
    #[derive(serde::Deserialize)]
    struct Request {
        points: Vec<Point>,
        faces: Vec<Vec<usize>>,
        scope: Option<Vec<usize>>,
        anchor: Option<usize>,
        depth_mm: Option<f64>,
    }
    let req: Request = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if req.points.len() > MAX_CORNERS
        || req.faces.iter().map(Vec::len).sum::<usize>() > MAX_CORNERS
        || req
            .faces
            .iter()
            .any(|q| q.len() < 3 || q.iter().any(|&i| i >= req.points.len()))
    {
        return Err("invalid support mesh".into());
    }
    let points = req
        .points
        .into_iter()
        .map(Vec3::from_array)
        .collect::<Vec<_>>();
    let faces = req.faces.iter().map(Vec::as_slice).collect::<Vec<_>>();
    if let Some(depth) = req.depth_mm {
        if faces.len() > 12 || req.scope.is_some() || req.anchor.is_some() {
            return Err("invalid support region".into());
        }
        let layouts =
            PatchSupport::layouts(&points, &faces, depth / 1000., 0.75, 0.00025, 0.05, 1e7)?;
        let rows = layouts
            .into_iter()
            .map(|plan| {
                (
                    plan.kind,
                    plan.added
                        .into_iter()
                        .map(Vec3::to_array)
                        .collect::<Vec<_>>(),
                    plan.faces,
                )
            })
            .collect::<Vec<_>>();
        Ok(serde_json::json!({"layouts":rows}))
    } else {
        let regions = PatchSupport::regions(
            &points,
            &faces,
            &req.scope.ok_or("missing support scope")?,
            req.anchor,
            0.75,
            [24, 6, 12],
        )?;
        Ok(serde_json::json!({"regions":regions}))
    }
}

/// # Safety
/// Caller provides a bounded JSON request and a disjoint response buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_patch_support_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { crate::studio_operations::run_json(input, len, output, capacity, patch_support) }
}

/// # Safety
/// For each mesh provide n camera-space triples, nf sizes and nc indices.
/// Output must hold three disjoint rows of four doubles, separate from both meshes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_contrast_sections_v1(
    n: usize,
    nf: usize,
    nc: usize,
    points: *const [f64; 3],
    sizes: *const u32,
    corners: *const u32,
    m: usize,
    mf: usize,
    mc: usize,
    part: *const [f64; 3],
    lengths: *const u32,
    indices: *const u32,
    out: *mut [[f64; 4]; 3],
) -> i32 {
    use crate::spatial::ContrastMesh;
    if [n, nc, m, mc]
        .iter()
        .any(|&k| !(1..=MAX_CORNERS).contains(&k))
        || nf == 0
        || nf > nc / 3
        || mf == 0
        || mf > mc / 3
        || [points, part]
            .iter()
            .any(|p| p.is_null() || !p.is_aligned())
        || [sizes, corners, lengths, indices]
            .iter()
            .any(|p| p.is_null() || !p.is_aligned())
        || out.is_null()
        || !out.is_aligned()
    {
        return 0;
    }
    unsafe {
        let whole = ContrastMesh {
            points: std::slice::from_raw_parts(points, n),
            sizes: std::slice::from_raw_parts(sizes, nf),
            corners: std::slice::from_raw_parts(corners, nc),
        };
        let selected = ContrastMesh {
            points: std::slice::from_raw_parts(part, m),
            sizes: std::slice::from_raw_parts(lengths, mf),
            corners: std::slice::from_raw_parts(indices, mc),
        };
        let Ok(rows) = whole.sections(&selected) else {
            return 0;
        };
        out.write(rows);
    }
    1
}

fn edge_sections(input: &[u8]) -> Result<serde_json::Value, String> {
    use crate::{math::Vec3, spatial};
    #[derive(serde::Deserialize)]
    struct Cut {
        points: Vec<Point>,
        edges: Vec<[usize; 2]>,
        axis: usize,
    }
    let r: Cut = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let points = r
        .points
        .into_iter()
        .map(Vec3::from_array)
        .collect::<Vec<_>>();
    let cuts = spatial::edge_sections(&points, &r.edges, r.axis, &[0.15, 0.5, 0.85])?;
    let rows = cuts
        .into_iter()
        .flatten()
        .map(|e| [e.bounds.min.to_array(), e.bounds.max.to_array()])
        .collect::<Vec<_>>();
    Ok(serde_json::json!({"bounds":rows}))
}

/// # Safety
/// Caller provides a bounded JSON request and a disjoint response buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_edge_sections_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { crate::studio_operations::run_json(input, len, output, capacity, edge_sections) }
}

fn panel_inset(input: &[u8]) -> Result<serde_json::Value, String> {
    use crate::{
        math::Vec3,
        spatial::{Envelope, QuadDisplacement},
    };
    #[derive(serde::Deserialize)]
    struct Request {
        points: Vec<Point>,
        quads: Vec<[usize; 4]>,
        motions: Vec<Vec<(usize, Point)>>,
    }
    let r: Request = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let points = r
        .points
        .into_iter()
        .map(Vec3::from_array)
        .collect::<Vec<_>>();
    let unit = Envelope::measure(points.iter().copied())?.shortest;
    let motions = r
        .motions
        .into_iter()
        .map(|m| {
            m.into_iter()
                .map(|(i, d)| (i, Vec3::from_array(d)))
                .collect()
        })
        .collect::<Vec<_>>();
    let empty = serde_json::json!({"inset":null});
    let Some(measured) = QuadDisplacement::measure(&points, &r.quads, &motions, 1e-12)? else {
        return Ok(empty);
    };
    let inset = measured.inset(
        unit,
        &crate::spatial::InsetLimits {
            min_extent: 1e-6,
            min_edge: 0.005,
            width_fraction: 0.12,
            max_travel_fraction: 0.04,
            min_travel: 0.0001,
            min_ratio: 0.0001,
            max_ratio: 0.05,
        },
    )?;
    let depth = inset.map(|row| panel_depth_mm(row[2])).transpose()?;
    Ok(serde_json::json!({"inset":inset, "depthMm":depth}))
}

/// # Safety
/// Caller provides a bounded JSON request and a disjoint response buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_panel_inset_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { crate::studio_operations::run_json(input, len, output, capacity, panel_inset) }
}

fn quad_support(input: &[u8]) -> Result<serde_json::Value, String> {
    use crate::{
        math::Vec3,
        spatial::{Envelope, QuadQuery, QuadSupport},
    };
    use serde_json::json;
    #[derive(serde::Deserialize)]
    #[serde(tag = "kind")]
    enum Request {
        LiftedChartUv {
            source: [Point; 4],
            base: [usize; 4],
            count: usize,
            labels: Vec<(usize, usize)>,
            saved: [[usize; 3]; 2],
            uv: [[f32; 2]; 4],
            points: Vec<Point>,
            rows: Vec<Vec<usize>>,
        },
        Chart {
            points: [Point; 4],
            ids: [usize; 4],
            saved: Option<[[usize; 3]; 2]>,
        },
        Search {
            points: Vec<Point>,
            faces: Vec<Vec<usize>>,
            rotation: [Point; 3],
            shift: Point,
            children: Vec<Vec<Point>>,
            face: Option<usize>,
            allowed: Option<Vec<usize>>,
            target: Option<Point>,
            axis: Option<Point>,
            depth_mm: Option<f64>,
        },
    }
    let req: Request = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if let Request::LiftedChartUv { source, base, count, labels, saved, uv, points, rows } = req {
        if points.len() > MAX_CORNERS || labels.len() > MAX_CORNERS || !matches!(rows.len(), 4 | 6) {
            return Err("Invalid panel frame size".into());
        }
        let xyz = points.into_iter().map(Vec3::from_array).collect::<Vec<_>>();
        let values = QuadSupport::lifted_chart_uv(
            source.map(Vec3::from_array), base, (count, &labels), saved, uv, &xyz, &rows, 0.36, 2e-6, 1e-10,
        );
        return Ok(json!({"values":values}));
    }
    let Request::Search {
        points,
        faces,
        rotation,
        shift,
        children,
        face,
        allowed,
        target,
        axis,
        depth_mm,
    } = req
    else {
        let Request::Chart { points, ids, saved } = req else {
            unreachable!()
        };
        let plans = QuadSupport::charts(
            points.map(Vec3::from_array),
            ids,
            saved,
            0.36,
            0.00025,
            0.001,
        )
        .map_err(|_| "Choose a convex panel with distinct corners.")?;
        let rows = plans.map(|q| {
            (
                q.added.into_iter().map(Vec3::to_array).collect::<Vec<_>>(),
                q.faces,
            )
        });
        return Ok(json!({"layouts":rows}));
    };
    if points.len() > MAX_CORNERS || faces.iter().map(Vec::len).sum::<usize>() > MAX_CORNERS {
        return Err("panel search exceeds corner limit".into());
    }
    let placement = crate::spatial::QuadPlacement {
        rotation,
        translation: Vec3::from_array(shift),
    };
    let points = points.into_iter().map(Vec3::from_array).collect::<Vec<_>>();
    let faces = faces.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let bounds = Envelope::measure(points.iter().copied())?;
    let obstacles = children
        .iter()
        .map(|vertices| placement.local_bounds(vertices))
        .collect::<Result<Vec<_>, _>>()?;
    let target = target.map(|p| placement.local_point(Vec3::from_array(p)));
    let query = QuadQuery {
        face,
        allowed: allowed.as_deref(),
        obstacles: &obstacles,
        margin: 0.002,
        target,
        alignment: axis.map(|d| placement.local_direction(Vec3::from_array(d))),
        min_edge: 0.005,
        min_area: 1e-8,
        plane_tolerance: 1e-10,
        direction_weight: 0.4,
    };
    let limits = crate::spatial::LiftLimits {
        max_travel: 0.035,
        edge_fraction: 0.22,
        extent_fraction: 0.04,
        min_travel: 0.0001,
        min_width_ratio: 0.0001,
        max_width_ratio: 0.04,
        width_fraction: 0.18,
        default_fraction: 0.6,
        minimum_fraction: 0.35,
    };
    let directions = [Vec3::X, Vec3::Y, Vec3::Z, -Vec3::X, -Vec3::Z];
    let mut plans = Vec::new();
    for q in QuadSupport::ranked(&points, &faces, &query)?
        .into_iter()
        .take(48)
    {
        if target.is_some() && !q.in_reach(&bounds, 0.2, 0.05) {
            plans.push(json!({"far":true}));
            break;
        }
        let exposure = q.exposure(&placement, &directions, 0.45, 0.00005)?;
        let rays = exposure
            .rays
            .into_iter()
            .map(|(p, d)| (p.to_array(), d.to_array()))
            .collect::<Vec<_>>();
        let mut plan = json!({"face":q.face,"edges":q.edges,"folded":q.folded,"world":exposure.center.to_array(),"rays":rays});
        if let Some(range) = q.lift_range(&bounds, target, &limits)? {
            let (maximum, lift) = range.measure(depth_mm, limits.min_travel, 1000., 3)?;
            plan["maxMm"] = json!(maximum);
            if let Some(value) = lift {
                plan["lift"] = json!({"depthMm":value.depth,"displayMm":value.display,
                    "offset":value.offset.to_array(),"thickness":range.width_ratio,"depth":value.ratio});
            }
        } else {
            plan["scale"] = json!(false);
        }
        plans.push(plan);
    }
    Ok(json!({"plans":plans}))
}

/// # Safety
/// Caller provides a bounded JSON request and a disjoint response buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_quad_support_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { crate::studio_operations::run_json(input, len, output, capacity, quad_support) }
}

/// # Safety
/// Caller provides nc XYZ corners grouped by nf lengths. Mode 0 writes nf
/// projected areas; mode 1 writes nf/2 adjacent-ring angles in radians,
/// using -1 for a zero-area witness. Buffers must not alias.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_element_metrics_v1(
    mode: u32,
    nc: usize,
    points: *const Point,
    nf: usize,
    sizes: *const u32,
    out: *mut f64,
) -> i32 {
    use crate::spatial::RingMeasure;
    if mode > 1
        || nf == 0
        || nf > nc / 3
        || nc > MAX_CORNERS
        || (mode == 1 && nf % 2 != 0)
        || points.is_null()
        || !points.is_aligned()
        || sizes.is_null()
        || !sizes.is_aligned()
        || out.is_null()
        || !out.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let sizes = unsafe { slice::from_raw_parts(sizes, nf) };
        let mut xyz = unsafe { slice::from_raw_parts(points, nc) };
        let mut previous: Option<RingMeasure> = None;
        for (i, &n) in sizes.iter().enumerate() {
            let Some((ring, tail)) = xyz.split_at_checked(n as usize) else {
                return INVALID;
            };
            xyz = tail;
            let Ok(measure) = RingMeasure::read(ring) else {
                return INVALID;
            };
            if mode == 0 {
                unsafe {
                    out.add(i).write(measure.area);
                }
            } else if let Some(first) = previous.take() {
                let Ok(angle) = first.angle(&measure) else {
                    return INVALID;
                };
                unsafe {
                    out.add(i / 2).write(angle.unwrap_or(-1.));
                }
            } else {
                previous = Some(measure);
            }
        }
        if xyz.is_empty() { 1 } else { INVALID }
    })
    .unwrap_or(INVALID)
}

/// # Safety
/// Caller provides n XYZ samples in inspection order, plus four writable
/// disjoint rows for minimum, maximum, sum and arithmetic mean.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_sample_statistics_v1(
    n: usize,
    points: *const Point,
    out: *mut [Point; 4],
) -> i32 {
    use crate::spatial::SampleStatistics;
    if n == 0
        || n > MAX_CORNERS
        || points.is_null()
        || !points.is_aligned()
        || out.is_null()
        || !out.is_aligned()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let rows = unsafe { slice::from_raw_parts(points, n) };
        let Ok(stats) = SampleStatistics::measure(rows) else {
            return INVALID;
        };
        let limits = stats.envelope.bounds;
        unsafe {
            out.write([
                limits.min.to_array(),
                limits.max.to_array(),
                stats.total.to_array(),
                stats.mean.to_array(),
            ]);
        }
        1
    })
    .unwrap_or(INVALID)
}

/// # Safety
/// Caller provides np XYZ rows, nc corner IDs, nf lengths and owner IDs,
/// and ng landmark class bytes in first-occurrence order.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_landmark_axis_v1(
    np: usize,
    points: *const [f32; 3],
    nc: usize,
    corners: *const u32,
    nf: usize,
    sizes: *const u32,
    owners: *const u32,
    ng: usize,
    classes: *const u8,
) -> i32 {
    if np == 0
        || np > MAX_CORNERS
        || nc > MAX_CORNERS
        || nf == 0
        || nf > nc / 3
        || ng == 0
        || ng > nf
        || points.is_null()
        || !points.is_aligned()
        || corners.is_null()
        || !corners.is_aligned()
        || sizes.is_null()
        || !sizes.is_aligned()
        || owners.is_null()
        || !owners.is_aligned()
        || classes.is_null()
    {
        return INVALID;
    }
    catch_unwind(|| {
        let result = unsafe {
            crate::spatial::landmark_axis(
                slice::from_raw_parts(points, np),
                slice::from_raw_parts(corners, nc),
                slice::from_raw_parts(sizes, nf),
                slice::from_raw_parts(owners, nf),
                slice::from_raw_parts(classes, ng),
                [0, 2],
                1e-5,
            )
        };
        match result {
            Ok(None) => 0,
            Ok(Some((0, true))) => 1,
            Ok(Some((0, false))) => 2,
            Ok(Some((2, true))) => 3,
            Ok(Some((2, false))) => 4,
            _ => INVALID,
        }
    })
    .unwrap_or(INVALID)
}
