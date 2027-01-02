use super::{MAX_ELEMENTS, PolyMesh, Vec3, run_json};
use crate::{
    influence::{Distance, Falloff},
    mesh::Face,
};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    points: Vec<[f64; 3]>,
    faces: Vec<Vec<usize>>,
    seeds: Vec<usize>,
    radius: f64,
    surface: bool,
    #[serde(default)]
    compact: bool,
    #[serde(default)]
    cosine_v1: bool,
}

fn sample(input: &[u8]) -> Result<serde_json::Value, String> {
    let req: Request = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if !(1..=MAX_ELEMENTS).contains(&req.points.len())
        || !(1..=32).contains(&req.seeds.len())
        || req.faces.len() > MAX_ELEMENTS
        || req.faces.iter().any(|f| f.len() < 3)
        || req.faces.iter().map(Vec::len).sum::<usize>() > MAX_ELEMENTS * 8
    {
        return Err("Invalid soft selection limits".into());
    }
    let mut mesh = PolyMesh::new();
    mesh.verts = req.points.into_iter().map(Vec3::from_array).collect();
    let metric = if req.surface {
        mesh.faces = req.faces.into_iter().map(|f| Face::new(f, 0, 0)).collect();
        Distance::Edges
    } else {
        Distance::Volume
    };
    let curve = if req.cosine_v1 {
        Falloff::Cosine
    } else {
        Falloff::Smoothstep
    };
    let weights = mesh.soft_weights_with_falloff(&req.seeds, req.radius, metric, curve)?;
    if req.compact {
        let samples = crate::spatial::positive_weights(&weights, &req.seeds, 8)?;
        return Ok(serde_json::json!({"samples":samples}));
    }
    Ok(serde_json::json!({"weights":weights}))
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_soft_weights_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, sample) }
}
