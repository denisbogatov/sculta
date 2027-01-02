// SPDX-License-Identifier: GPL-2.0-or-later
//! Private SolidifyExtrude for complete planar, ordered Grid operands.
//! Positions and topology come from Sculta. Remap its interleaved shell
//! into source point order, then Grid's two ordered families of rim edges.

use crate::{
    deform::solidify_mesh,
    studio_edge_split::{Face, Source},
    studio_operations::{check_mesh, check_weld_faces, run_json},
};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    source: Source,
    selection: Selection,
    parameters: Parameters,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Selection {
    faces: Vec<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    thickness: f32,
    offset: f32,
    use_rim: bool,
    shell: bool,
    use_flip_normals: bool,
    use_even_offset: bool,
    use_quality_normals: bool,
}

fn execute(input: &[u8]) -> Result<Source, String> {
    let Request {
        source,
        selection,
        parameters: p,
    } = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if !(1e-6..=1.).contains(&p.thickness)
        || p.offset != -1.
        || !p.use_rim
        || !p.shell
        || p.use_flip_normals
    {
        return Err("Expected positive inward thickness, both shells and a closed rim".into());
    }
    let mesh = source.checked_mesh()?;
    let count = mesh.verts.len();
    let nf = mesh.faces.len();
    let ny = source.faces[0].points[1];
    if ny < 2 || count % ny != 0 || count > 10000 || selection.faces.into_iter().ne(0..nf) {
        return Err("Select the complete ordered Grid".into());
    }
    let nx = count / ny;
    let rim = 2 * (nx + ny - 2);
    if nx < 2 || nf != (nx - 1) * (ny - 1) || 2 * nf + rim > 20000 {
        return Err("Unsupported Grid dimensions".into());
    }
    let first = &source.faces[0];
    let normal = mesh.face_normal(0);
    // On a single plane, angle weighting and even offset both reduce
    // to the same constant normal. Reject a crease under either setting.
    let _settings = (p.use_even_offset, p.use_quality_normals);
    let mut rim_edges = BTreeMap::new();
    for (i, f) in source.faces.iter().enumerate() {
        let x = i / (ny - 1);
        let y = i % (ny - 1);
        let a = x * ny + y;
        if f.points != [a, a + ny, a + ny + 1, a + 1]
            || f.role != first.role
            || f.slot != first.slot
            || f.flags.iter().any(|&v| v != 0)
            || (mesh.face_normal(i) - normal).len() > 1e-10
        {
            return Err("Expected one planar unmarked Grid with a common material".into());
        }
        // Grid stores Y edges before X edges, increasing along each axis.
        if x == 0 {
            rim_edges.insert((0, y), (i, 3));
        }
        if x == nx - 2 {
            rim_edges.insert((1, y), (i, 1));
        }
        if y == 0 {
            rim_edges.insert((2, x), (i, 0));
        }
        if y == ny - 2 {
            rim_edges.insert((3, x), (i, 2));
        }
    }
    check_weld_faces(&mesh)?;
    let shell = solidify_mesh(&mesh, p.thickness as f64, -1., false, 0)?;
    if shell.verts.len() != 2 * count || shell.faces.len() != 2 * nf + rim {
        return Err("Solidify altered the expected shell size".into());
    }
    // Establish the exact donor of each outer vertex by position. Inner
    // partners must agree with the plane offset at graph storage precision.
    let key = |v: crate::math::Vec3| v.to_array().map(|x| (x + 0.).to_bits());
    let mut original: BTreeMap<_, _> = mesh
        .verts
        .iter()
        .enumerate()
        .map(|(i, &v)| (key(v), i))
        .collect();
    let mut ids = Vec::new();
    let mut points = vec![[0.; 3]; count * 2];
    for pair in shell.verts.chunks_exact(2) {
        let i = original
            .remove(&key(pair[0]))
            .ok_or("Missing source point")?;
        ids.extend([i, i + count]);
        points[i] = pair[0].to_f32_array();
        points[i + count] = pair[1].to_f32_array();
        let delta = crate::math::Vec3::from_array(points[i + count].map(f64::from)) - pair[0];
        let t = p.thickness as f64;
        if (delta + normal * t).len() > 1e-5 * t {
            return Err("Thickness lost at graph precision".into());
        }
    }
    let mut loops = BTreeMap::new();
    for face in &shell.faces {
        if face.verts.len() != 4 {
            return Err("Unexpected Solidify face".into());
        }
        let mut ring = face.verts.iter().map(|&i| ids[i]).collect::<Vec<_>>();
        let start = (0..4).min_by_key(|&i| ring[i]).unwrap();
        ring.rotate_left(start);
        if loops.insert(ring, ()).is_some() {
            return Err("Repeated Solidify face".into());
        }
    }
    let mut faces = Vec::new();
    let mut emit = |f: &Face, corners: [usize; 4], layers: [usize; 4]| -> Result<(), String> {
        let row: Vec<_> = (0..4)
            .map(|k| f.points[corners[k]] + layers[k] * count)
            .collect();
        let mut ring = row.clone();
        let start = (0..4).min_by_key(|&i| ring[i]).unwrap();
        ring.rotate_left(start);
        loops
            .remove(&ring)
            .ok_or("Unverified Solidify winding or donor")?;
        faces.push(Face {
            points: row,
            role: f.role.clone(),
            slot: f.slot,
            uv0: if f.uv0.is_empty() {
                vec![]
            } else {
                corners.map(|k| f.uv0[k]).to_vec()
            },
            flags: f.flags.clone(),
        });
        Ok(())
    };
    for f in &source.faces {
        emit(f, [0, 1, 2, 3], [0; 4])?;
    }
    for f in &source.faces {
        emit(f, [0, 3, 2, 1], [1; 4])?;
    }
    for (_, (i, k)) in rim_edges {
        let j = (k + 1) % 4;
        emit(&source.faces[i], [j, k, k, j], [0, 0, 1, 1])?;
    }
    if !loops.is_empty() {
        return Err("Unmatched Solidify faces".into());
    }
    let result = Source { points, faces };
    check_mesh(&result.checked_mesh()?)?;
    Ok(result)
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_solidify_v1() -> u32 {
    1
}

/// # Safety
/// Caller must supply the same disjoint buffers as run_json.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_solidify_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, execute) }
}
