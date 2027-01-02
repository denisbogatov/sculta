// SPDX-License-Identifier: GPL-2.0-or-later
//! Explicit outline operand. Keep the project's graph order, including its
//! reversed loops and the corresponding UV at the start of each half-edge.

use crate::{
    studio_operations::run_json,
    studio_outline::{outline_lattice, signed_area},
};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::{BTreeMap, BTreeSet};

type Cuts = [Vec<f64>; 2];

// Omission selects automatic cuts. An explicit null is not a cut schedule.
fn cuts<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Cuts>, D::Error> {
    Cuts::deserialize(d).map(Some)
}

fn schedule(profile: &[[f64; 2]], mut axes: Cuts) -> Result<[Vec<f32>; 2], String> {
    let mut result = [Vec::new(), Vec::new()];
    for (i, axis) in axes.iter_mut().enumerate() {
        if axis.len() > 256 || axis.iter().any(|v| !(*v as f32).is_finite()) {
            return Err("Expected at most 256 finite cuts per axis".into());
        }
        let lo = profile.iter().map(|p| p[i]).fold(f64::INFINITY, f64::min);
        let hi = profile
            .iter()
            .map(|p| p[i])
            .fold(f64::NEG_INFINITY, f64::max);
        axis.sort_by(f64::total_cmp);
        axis.dedup();
        for &value in axis.iter().filter(|&&v| v > lo && v < hi) {
            let cut = value as f32;
            if cut <= lo as f32 + 1e-4 || cut >= hi as f32 - 1e-4 || result[i].last() == Some(&cut)
            {
                return Err("An internal outline cut collapses at grid precision".into());
            }
            result[i].push(cut);
        }
    }
    Ok(result)
}

// The original lattice may fall back to the unsplit contour. An explicit
// interior line must still have polygon edges on both sides, with no straddler.
fn verify_schedule(axes: &[Vec<f32>; 2], faces: &[Vec<[f32; 2]>]) -> Result<(), String> {
    for (i, lines) in axes.iter().enumerate() {
        let mut sides = vec![0_u8; lines.len()];
        for face in faces {
            let lo = face.iter().map(|p| p[i]).fold(f32::INFINITY, f32::min);
            let hi = face.iter().map(|p| p[i]).fold(f32::NEG_INFINITY, f32::max);
            let eps = 1e-5;
            let first = lines.partition_point(|&line| line < lo - eps);
            for (j, &line) in lines
                .iter()
                .enumerate()
                .skip(first)
                .take_while(|&(_, v)| *v <= hi + eps)
            {
                if lo < line - eps && hi > line + eps {
                    return Err("A polygon crosses an explicit cut".into());
                }
                if face.iter().filter(|p| (p[i] - line).abs() <= eps).count() >= 2 {
                    if lo < line - eps {
                        sides[j] |= 1;
                    }
                    if hi > line + eps {
                        sides[j] |= 2;
                    }
                }
            }
        }
        if sides.iter().any(|&v| v != 3) {
            return Err("An explicit cut did not survive outline clipping".into());
        }
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct Outline {
    profile: Vec<[f64; 2]>,
    max_edge_length: f64,
    #[serde(default)]
    whole: bool,
    #[serde(default, deserialize_with = "cuts")]
    cuts: Option<Cuts>,
}

#[derive(Default, Serialize)]
#[serde(rename_all = "camelCase")]
struct Surface {
    points: Vec<f32>,
    face_sizes: Vec<usize>,
    corners: Vec<usize>,
    uv: Vec<f32>,
}

// A small missing cell can fit inside the accumulated area tolerance. Check
// all exposed half-edges as well. Adjacent clips may differ by a few f32
// roundoff steps. Match their geometry without welding or changing any ID.
fn verify_edges(
    profile: &[[f32; 2]],
    points: &[f32],
    edges: &BTreeSet<(usize, usize)>,
) -> Result<(), String> {
    let point = |i: usize| [points[3 * i] as f64, points[3 * i + 2] as f64];
    let scale = profile
        .iter()
        .flatten()
        .map(|x| x.abs() as f64)
        .fold(1., f64::max);
    let eps = (4.0 * scale * f32::EPSILON as f64).min(1e-5);
    let on_side = |p: [f64; 2], a: [f64; 2], b: [f64; 2]| {
        let (x, y) = (b[0] - a[0], b[1] - a[1]);
        let (u, v) = (p[0] - a[0], p[1] - a[1]);
        let length = x.hypot(y);
        let along = x * u + y * v;
        (x * v - y * u).abs() <= eps * length
            && along >= -eps * length
            && along <= length * (length + eps)
    };
    let mut unmatched = Vec::new();
    for &(i, j) in edges {
        if edges.contains(&(j, i)) {
            continue;
        }
        let (p, q) = (point(i), point(j));
        if (0..profile.len()).any(|k| {
            let a = profile[k].map(f64::from);
            let b = profile[(k + 1) % profile.len()].map(f64::from);
            on_side(p, a, b) && on_side(q, a, b)
        }) {
            continue;
        }
        unmatched.push((p, q));
    }
    unmatched.sort_unstable_by(|a, b| a.0[0].total_cmp(&b.0[0]));
    let close = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).abs() <= eps && (a[1] - b[1]).abs() <= eps;
    let mut budget = 4_000_000usize;
    for &(p, q) in &unmatched {
        let left = unmatched.partition_point(|(v, _)| v[0] < q[0] - eps);
        let right = unmatched.partition_point(|(v, _)| v[0] <= q[0] + eps);
        budget = budget
            .checked_sub(right - left)
            .ok_or("Outline edge check exceeded its work budget")?;
        if close(p, q)
            || unmatched[left..right]
                .iter()
                .filter(|&&(u, v)| close(u, q) && close(v, p))
                .count()
                != 1
        {
            return Err("Missing or ambiguous reverse edge inside the outline".into());
        }
    }
    Ok(())
}

fn execute(input: &[u8]) -> Result<Surface, String> {
    if input.len() > 64 * 1024 {
        return Err("An outline request must fit in 64 KiB".into());
    }
    let Outline {
        profile,
        max_edge_length,
        whole,
        cuts,
    } = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if !(3..=64).contains(&profile.len())
        || !(0.05..=100.0).contains(&max_edge_length)
        || profile.iter().flatten().any(|v| v.abs() > 10000.0)
    {
        return Err("Invalid outline or edge length in metres".into());
    }
    let cuts = cuts.map(|axes| schedule(&profile, axes)).transpose()?;
    let profile: Vec<_> = profile.into_iter().map(|p| p.map(|x| x as f32)).collect();
    let faces = outline_lattice(&profile, max_edge_length as f32, whole, cuts.as_ref())?;
    if faces.is_empty() || faces.len() > 20000 {
        return Err("Expected 1–20000 outline faces".into());
    }
    if let Some(axes) = &cuts {
        verify_schedule(axes, &faces)?;
    }
    let mut surface = Surface::default();
    let mut indices = BTreeMap::new();
    let mut directed = BTreeSet::new();
    let mut covered = 0.0;
    for face in faces {
        let n = face.len();
        if !(3..=64).contains(&n)
            || surface.corners.len() + n > 200000
            || face.iter().flatten().any(|v| !v.is_finite())
            || signed_area(&face) <= 0.0
        {
            return Err("Invalid outline polygon or corner budget".into());
        }
        covered += signed_area(&face);
        let mut ids = Vec::with_capacity(n);
        for &[x, y] in &face {
            // Ordered f32 coordinates compare both signs of zero as one key.
            let key = [x, y].map(|v| if v == 0.0 { 0 } else { v.to_bits() });
            let id = *indices.entry(key).or_insert_with(|| {
                let next = surface.points.len() / 3;
                surface.points.extend([x, 0., y]);
                next
            });
            if id >= 20000 || ids.contains(&id) {
                return Err("Repeated outline corner or point budget exceeded".into());
            }
            ids.push(id);
        }
        surface.face_sizes.push(n);
        for i in 0..n {
            let j = (n - i) % n;
            if !directed.insert((ids[j], ids[(j + n - 1) % n])) {
                return Err("Overlapping directed outline edges".into());
            }
            surface.corners.push(ids[j]);
            surface.uv.extend(face[j]);
        }
    }
    verify_edges(&profile, &surface.points, &directed)?;
    let expected = signed_area(&profile).abs();
    if expected == 0.0 || (covered - expected).abs() > 2e-6 * expected {
        return Err("Outline surface changed the covered area".into());
    }
    Ok(surface)
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_fill_v1() -> u32 {
    1
}

/// # Safety
/// The input and output buffers must be disjoint, initialized and valid for
/// the stated lengths. A zero return invalidates the entire output.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_quad_fill_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    // SAFETY: this entry point has the same buffer contract as run_json.
    unsafe { run_json(input, len, output, capacity, execute) }
}
