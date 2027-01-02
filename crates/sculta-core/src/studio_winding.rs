// SPDX-License-Identifier: GPL-2.0-or-later
//! Orient graph surfaces while preserving point IDs.
//! Graph loops keep their first corner and flags describe outgoing edges.

use crate::{
    MeshInvariants, PolyMesh,
    math::Vec3,
    studio_edge_split::Source,
    studio_operations::{check_weld_component, check_weld_faces, check_weld_layout, run_json},
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request<S = Source> {
    source: S,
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
struct Parameters {}

fn reverse(face: &mut crate::studio_edge_split::Face) {
    use crate::spatial::RingReversal;
    RingReversal::reverse_corners(&mut face.points);
    RingReversal::reverse_corners(&mut face.uv0);
    RingReversal::reverse_edges(&mut face.flags);
}

// Before material assignment a complete surface may have only ordered loops.
// Choose the variant for the entire operand so mixed faces cannot drop data.
#[derive(Deserialize, Serialize)]
#[serde(untagged)]
enum Surface {
    Attributed(Source),
    Bare(Geometry),
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Geometry {
    points: Vec<[f64; 3]>,
    faces: Vec<Loop>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Loop {
    points: Vec<usize>,
}

impl Surface {
    fn rings(&self) -> Vec<&[usize]> {
        match self {
            Self::Attributed(s) => s.faces.iter().map(|f| f.points.as_slice()).collect(),
            Self::Bare(s) => s.faces.iter().map(|f| f.points.as_slice()).collect(),
        }
    }

    fn reverse(&mut self, i: usize) {
        match self {
            Self::Attributed(s) => reverse(&mut s.faces[i]),
            Self::Bare(s) => crate::spatial::RingReversal::reverse_corners(&mut s.faces[i].points),
        }
    }

    fn checked_mesh(&self) -> Result<PolyMesh, String> {
        let s = match self {
            Self::Attributed(s) => return s.checked_mesh(),
            Self::Bare(s) => s,
        };
        // Preserve native coordinates through layout and planarity checks.
        // Distinct IDs must still survive eventual packing at graph precision.
        if !(3..=20000).contains(&s.points.len())
            || !(1..=20000).contains(&s.faces.len())
            || s.faces.iter().map(|f| f.points.len()).sum::<usize>() > 200000
        {
            return Err("Invalid surface size or corner budget".into());
        }
        let mut mesh = PolyMesh::new();
        let mut seen = BTreeSet::new();
        for &p in &s.points {
            if p.iter().any(|x| !x.is_finite() || x.abs() > 10000.)
                || !seen.insert(p.map(|x| (x as f32 + 0.).to_bits()))
            {
                return Err("Invalid or coincident surface points at graph precision".into());
            }
            mesh.add_vert(Vec3::from_array(p));
        }
        for face in &s.faces {
            mesh.add_face(
                smallvec::SmallVec::<[usize; 4]>::from_slice(&face.points),
                0,
                None,
            );
        }
        check_weld_layout(&mesh)?;
        check_weld_component(&mesh)?;
        Ok(mesh)
    }
}

fn orient<const CLOSED: bool>(input: &[u8]) -> Result<Surface, String> {
    let Request {
        mut source,
        selection,
        ..
    }: Request<Surface> = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if !CLOSED && matches!(source, Surface::Bare(_)) {
        return Err("Expected attributed faces for component flipping".into());
    }
    let rings = source.rings();
    let n = rings.len();
    if !(1..=20000).contains(&n)
        || selection.faces.is_empty()
        || rings.iter().map(|ring| ring.len()).sum::<usize>() > 200000
    {
        return Err("Expected bounded faces and a nonempty selection".into());
    }
    let mut selected = vec![false; n];
    for i in selection.faces {
        if i >= n || std::mem::replace(&mut selected[i], true) {
            return Err("Invalid or repeated face".into());
        }
    }
    if rings.iter().any(|ring| ring.len() > 256) {
        return Err("Invalid face size".into());
    }
    let plan = crate::boundary::winding_plan(&rings)?;
    if CLOSED && plan.components.len() != 1 {
        return Err("Expected one closed shell".into());
    }
    for component in &plan.components {
        if component.closed != CLOSED {
            return Err("Unsupported component boundary".into());
        }
        let chosen = selected[component.faces[0]];
        if !CLOSED && component.faces.iter().any(|&i| plan.flip[i] || selected[i] != chosen) {
            return Err("Select whole consistently oriented components".into());
        }
    }
    let flips = if CLOSED { &plan.flip } else { &selected };
    for (i, &flip) in flips.iter().enumerate() {
        if flip {
            source.reverse(i);
        }
    }
    // The seed can face inward. checked_mesh already requires positive
    // compactness for a closed shell, so validate both possible polarities
    // with the same checks before accepting a repair.
    let (mesh, invert) = match source.checked_mesh() {
        Ok(mesh) => (mesh, false),
        Err(_) if CLOSED => {
            for i in 0..n {
                source.reverse(i);
            }
            (source.checked_mesh()?, true)
        }
        Err(e) => return Err(e),
    };
    if CLOSED && matches!(source, Surface::Bare(_)) {
        // Only geometry-only repair can use the bounded separation proof.
        crate::studio_operations::check_convex_faces(&mesh, true)?;
    } else {
        check_weld_faces(&mesh)?;
    }
    if CLOSED
        && plan.flip
            .iter()
            .zip(selected)
            .any(|(&flip, chosen)| !chosen && flip != invert)
    {
        return Err("Repair would change an unselected face".into());
    }
    Ok(source)
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_recalc_faces_v1() -> u32 {
    1
}

/// # Safety
/// The caller supplies disjoint input and output buffers of the indicated lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_recalc_faces_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, orient::<true>) }
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_flip_components_v1() -> u32 {
    1
}

/// # Safety
/// The caller supplies disjoint input and output buffers of the indicated lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_flip_components_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, orient::<false>) }
}

fn execute(input: &[u8]) -> Result<Surface, String> {
    let Request {
        mut source,
        selection,
        parameters: Parameters {},
    }: Request<Surface> = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let mut mesh = source.checked_mesh()?;
    let inv = MeshInvariants::compute(&mesh);
    if selection.faces.into_iter().ne(0..mesh.faces.len())
        || inv.components != 1
        || inv.boundary_edges == 0
    {
        return Err("FlipFaces requires one complete open surface in source order".into());
    }
    check_weld_faces(&mesh)?;
    mesh.flip_winding();
    // Sculta reverses the complete ring. The graph keeps corner zero,
    // including on unassigned surfaces before role or UV generation.
    for (i, face) in mesh.faces.iter_mut().enumerate() {
        face.verts.rotate_right(1);
        source.reverse(i);
    }
    if source
        .rings()
        .into_iter()
        .ne(mesh.faces.iter().map(|f| f.verts.as_slice()))
    {
        return Err("FlipFaces changed the directed corner order".into());
    }
    source.checked_mesh()?;
    Ok(source)
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_winding_v1() -> u32 {
    1
}

/// # Safety
/// Caller must supply the same disjoint buffers as run_json.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_winding_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, execute) }
}
