//! Directed loop bridging. Selection and integer twist semantics reference
//! Blender Authors, bmo_bridge.cc (bmo_bridge_loops_exec, fbe6228777e7,
//! GPL-2.0-or-later). This API takes explicit starting vertices.

use crate::boolean::{check_self_intersections, OverlapCheck, SELF_INTERSECTION_BUDGET};
use crate::{MeshInvariants, PolyMesh};
use std::collections::{HashMap, HashSet};

pub struct Bridge {
    pub mesh: PolyMesh,
    /// Input face indices in retained order. The new walls follow them.
    pub retained: Vec<usize>,
    /// From the first loop to the second, in first-loop order.
    pub rails: Vec<[usize; 2]>,
}

fn corners<const N: usize>(layers: [(&[[f32; N]], usize); 2]) -> Result<Vec<[f32; N]>, String> {
    if layers.iter().all(|(layer, _)| layer.is_empty()) {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(4);
    for (layer, start) in layers {
        if layer.is_empty() {
            return Err("bridge: incomplete corner channel across rims".into());
        }
        out.extend([layer[(start + 1) % layer.len()], layer[start]]);
    }
    Ok(out)
}

/// Join two simple cycles of equal size, without repeating the first index.
/// Wind each cycle against its retained neighbours. Either both cycles bound
/// holes or each names a single cap to remove. Vertex i on the first cycle
/// joins vertex (twist - i) modulo size on the second. Walls inherit material
/// from the first side and corner UVs and colors from both adjacent faces.
/// No UV packing or automatic twist search. Requires a closed solid result.
pub fn bridge_loops(
    input: &PolyMesh,
    first: &[usize],
    second: &[usize],
    twist: i32,
    op_id: u32,
) -> Result<Bridge, String> {
    let n = first.len();
    if n < 3
        || second.len() != n
        || n > input.verts.len() / 2
        || first.iter().chain(second).collect::<HashSet<_>>().len() != 2 * n
    {
        return Err("bridge: expected equal disjoint simple loops".into());
    }
    if input.verts.iter().any(|v| !v.is_finite()) {
        return Err("bridge: nonfinite vertex".into());
    }
    // A directed half-edge identifies both the face and the donor corner.
    let mut owner = HashMap::new();
    for (id, face) in input.faces.iter().enumerate() {
        let size = face.verts.len();
        if size < 3
            || [face.uvs.len(), face.colors.len()]
                .iter()
                .any(|&k| k != 0 && k != size)
            || face.verts.iter().collect::<HashSet<_>>().len() != size
        {
            return Err("bridge: invalid face or corner layout".into());
        }
        for (k, &a) in face.verts.iter().enumerate() {
            let b = face.verts[(k + 1) % size];
            if a >= input.verts.len() || owner.insert((a, b), (id, k)).is_some() {
                return Err("bridge: invalid or ambiguous directed edge".into());
            }
        }
    }
    let cap = |rim: &[usize]| -> Result<Option<usize>, String> {
        let id = owner.get(&(rim[0], rim[1])).map(|p| p.0);
        if id.is_some_and(|i| input.faces[i].verts.len() != n) {
            return Err("bridge: cap size differs from loop".into());
        }
        for (i, &a) in rim.iter().enumerate() {
            let b = rim[(i + 1) % n];
            if !owner.contains_key(&(b, a)) || owner.get(&(a, b)).map(|p| p.0) != id {
                return Err("bridge: missing neighbour or inconsistent cap".into());
            }
        }
        Ok(id)
    };
    let caps = [cap(first)?, cap(second)?];
    if caps[0].is_some() != caps[1].is_some() {
        return Err("bridge: cannot mix capped and open loops".into());
    }
    let mut mesh = input.clone();
    let mut retained = Vec::with_capacity(input.faces.len());
    let mut index = 0;
    mesh.faces.retain(|_| {
        let keep = !caps.contains(&Some(index));
        if keep {
            retained.push(index);
        }
        index += 1;
        keep
    });
    let offset = (twist as i64).rem_euclid(n as i64) as usize;
    let rails: Vec<_> = first
        .iter()
        .enumerate()
        .map(|(i, &a)| [a, second[(offset + n - i) % n]])
        .collect();
    for (i, &[a, d]) in rails.iter().enumerate() {
        if owner.contains_key(&(a, d)) || owner.contains_key(&(d, a)) {
            return Err("bridge: rail already exists".into());
        }
        let [b, c] = rails[(i + 1) % n];
        let (left, j) = owner[&(b, a)];
        let (right, k) = owner[&(d, c)];
        let (u, v) = (&input.faces[left], &input.faces[right]);
        let id = mesh.add_face([a, b, c, d], op_id, Some("bridge"));
        let wall = &mut mesh.faces[id];
        wall.mat_id = u.mat_id;
        wall.uvs = corners([(&u.uvs, j), (&v.uvs, k)])?;
        wall.colors = corners([(&u.colors, j), (&v.colors, k)])?;
    }
    let inv = MeshInvariants::compute(&mesh);
    if !inv.is_valid_solid() || inv.degenerate_faces != 0 {
        return Err("bridge: result must be a nondegenerate solid".into());
    }
    match check_self_intersections(&mesh, SELF_INTERSECTION_BUDGET) {
        OverlapCheck::Clear => Ok(Bridge {
            mesh,
            retained,
            rails,
        }),
        OverlapCheck::Overlap => Err("bridge: result intersects itself".into()),
        OverlapCheck::Unverified => Err("bridge: intersection check exceeded budget".into()),
    }
}
