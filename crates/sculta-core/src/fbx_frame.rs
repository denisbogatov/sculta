// SPDX-License-Identifier: GPL-3.0-or-later
//! Sculta conversion from reflected Y-up frames to FBX. Input buffers
//! are preflighted by the caller before any geometry is transformed.
use super::RingReversal;
use crate::instancing::quat_to_mat3;
use std::collections::HashMap;

pub fn reflect<T: std::ops::Neg<Output = T>>([x, y, z]: [T; 3]) -> [T; 3] {
    [-x, y, z]
}

pub fn pose(position: [f64; 3], mut q: [f64; 4], scale: [f64; 3]) -> Result<[[f64; 3]; 3], String> {
    if !scale.into_iter().all(|s| s.is_finite() && s >= 0.) {
        return Err("expected finite nonnegative scale".into());
    }
    let magnitude = q.map(|v| v * v).into_iter().sum::<f64>().sqrt();
    if !(magnitude > 0. && magnitude.is_finite()) {
        return Err("expected nonzero finite quaternion".into());
    }
    q[1] = -q[1];
    q[2] = -q[2];
    let basis = quat_to_mat3(q.map(|v| v / magnitude));
    let pitch_sine = (-basis[2][0]).clamp(-1., 1.);
    // Use zero roll at the singularity. Quantize degrees only after
    // extracting all three angles from the orthonormal basis.
    let mut angles = [0., pitch_sine.asin(), 0.];
    if pitch_sine.abs() >= 0.999_999_5 {
        angles[2] = (-basis[0][1]).atan2(basis[1][1]);
    } else {
        angles[0] = basis[2][1].atan2(basis[2][2]);
        angles[2] = basis[1][0].atan2(basis[0][0]);
    }
    Ok([
        reflect(position),
        angles.map(|r| f64::from(r.to_degrees() as f32)),
        scale,
    ])
}

/// Keep vertex zero fixed, but reverse every outgoing edge including zero.
pub fn reverse<T>(values: &mut [T]) {
    RingReversal::reverse_corners(values);
}

pub fn reverse_edges<T>(values: &mut [T]) {
    RingReversal::reverse_edges(values);
}

pub fn tangent_frame(normal: [f32; 3], [x, y, z, w]: [f32; 4]) -> ([f32; 3], [f32; 3]) {
    let a = reflect(normal);
    let b = reflect([x, y, z]);
    let perpendicular = std::array::from_fn(|i| {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        (a[j] * b[k] - a[k] * b[j]) * -w
    });
    (b, perpendicular)
}

/// Number edges in first encounter order. Either side can make an edge hard.
pub fn smoothing(sizes: &[u32], indices: &[u32], flags: &[u32]) -> (Vec<i32>, Vec<i32>) {
    let mut by_endpoints = HashMap::new();
    let mut representatives = Vec::new();
    let mut smooth = Vec::new();
    let mut offset = 0;
    for &width in sizes {
        let ring = &indices[offset..offset + width as usize];
        for (&u, &v) in ring.iter().zip(ring.iter().cycle().skip(1)) {
            let mut pair = [u, v];
            pair.sort_unstable();
            let id = *by_endpoints.entry(pair).or_insert_with(|| {
                representatives.push(offset as i32);
                smooth.push(1);
                smooth.len() - 1
            });
            smooth[id] &= i32::from(flags[offset] & 1 == 0);
            offset += 1;
        }
    }
    (representatives, smooth)
}
