// SPDX-License-Identifier: GPL-2.0-or-later
//! Project mesh Fill, restricted to independent, exposed planar caps.
//! Accept only the first clean sparse lattice, without growth or wall splits.

use crate::{
    studio_edge_split::{Face, Source},
    studio_operations::run_json,
    studio_outline::outline_lattice,
};
use serde::{Deserialize, Serialize};
use crate::boundary::{PatchSource, PatchPlan, PatchRun, PatchCapacity};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    source: Source,
    selection: Selection,
    parameters: Parameters,
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Selection {
    Faces { faces: Vec<usize> },
    Edges { edges: Vec<[usize; 2]> },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    mode: String,
    max_edge_length: f64,
}

#[derive(Serialize)]
struct OutputFace {
    #[serde(flatten)]
    face: Face,
    corners: Vec<i32>,
}

#[derive(Serialize)]
struct Filled {
    faces: Vec<usize>,
}

#[derive(Serialize)]
struct Outputs {
    fill: Filled,
}

#[derive(Serialize)]
struct Reply {
    donors: Vec<usize>,
    points: Vec<[f32; 3]>,
    faces: Vec<OutputFace>,
    outputs: Outputs,
}

fn fill(source: &Source, cap: &PatchRun, cell: f32) -> Result<Vec<Face>, String> {
    let points: Vec<_> = cap.perimeter.iter().map(|&i| source.points[i]).collect();
    let limits = crate::boundary::SparseLimits {
        max_edge: cell, min_opening_radians: 10.5_f32.to_radians(), min_sine: 0.0087,
        min_separation: 1e-4, half_plane_fraction: 1e-6, area_tolerance: 1e-3,
    };
    let cells = crate::boundary::SparseCells::from_candidate(&points, &limits, |projection| {
        projection.sparse_layout(cell, 100., crate::studio_fill::cap_metric(), |profile, step| {
            outline_lattice(profile, step, true, None)
        })
    })?;
    let donor = &source.faces[cap.donor];
    Ok(cap.materialize(&cells)?.into_iter().map(|row| Face {
        points: row.iter().map(|c| c.0).collect(),
        role: donor.role.clone(),
        slot: donor.slot,
        uv0: if donor.uv0.is_empty() { vec![] } else { row.iter().map(|c| c.1).collect() },
        flags: if donor.flags.is_empty() { vec![] } else { vec![0; row.len()] },
    }).collect())
}

fn execute(input: &[u8]) -> Result<Reply, String> {
    let Request {
        source,
        selection,
        parameters,
    } = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if !(0.05..=100.0).contains(&parameters.max_edge_length) {
        return Err("Fill edge length must be within 0.05..100 metres".into());
    }
    let mesh = source.checked_mesh()?;
    let target = match (parameters.mode.as_str(), &selection) {
        ("FACES", Selection::Faces { faces }) => PatchSource::Regions(faces),
        ("HOLES", Selection::Edges { edges }) => {
            if edges.len() > 20000 {
                return Err("Expected at most 20000 boundary edges".into());
            }
            PatchSource::Borders(edges)
        }
        _ => return Err("Fill needs FACES with faces or HOLES with edges".into()),
    };
    let flags = source.faces.iter().map(|f| f.flags.as_slice()).collect::<Vec<_>>();
    let plan = PatchPlan::build(&mesh, target, &flags, |id| {
        let f = &source.faces[id];
        ((f.role.as_str(), f.slot), f.role.len())
    }, PatchCapacity {
        polygons: 20000, corners: 200000, comparisons: 4_000_000, payload_bytes: 16 * 1024 * 1024,
    }).map_err(|why| match why.as_str() {
        "incompatible region labels or marks" => "Fill needs compatible panel materials and marks".into(),
        "empty patch request" => "Empty Fill selection".into(),
        "replacement exceeds capacity" => "Fill exceeds the mesh or separation budget".into(),
        _ => why,
    })?;
    let fills = plan.runs.iter()
        .map(|run| fill(&source, run, parameters.max_edge_length as f32))
        .collect::<Result<Vec<_>, _>>()?;
    let donors = plan.runs.iter().flat_map(|run| run.output.clone().map(move |_| run.donor)).collect();
    let mut result = Source { points: source.points, faces: Vec::with_capacity(plan.generated.end) };
    let mut origins = Vec::with_capacity(plan.generated.end);
    let mut faces = source.faces.into_iter().enumerate();
    for (id, span) in &plan.kept {
        let (_, face) = faces.find(|(index, _)| index == id).ok_or("missing source face")?;
        origins.push(span.clone().map(|i| i as i32).collect::<Vec<_>>());
        result.faces.push(face);
    }
    for face in fills.into_iter().flatten() {
        origins.push(vec![-1; face.points.len()]);
        result.faces.push(face);
    }
    plan.check(&result.checked_mesh()?, 1e-6)?;
    let faces = result
        .faces
        .into_iter()
        .zip(origins)
        .map(|(face, corners)| OutputFace { face, corners })
        .collect();
    Ok(Reply {
        donors,
        points: result.points,
        faces,
        outputs: Outputs {
            fill: Filled {
                faces: plan.generated.collect(),
            },
        },
    })
}

// Topology only. Keep the original point indices, including sparse indices
// on an extracted patch. The selected wall winds opposite the native cap.
fn panel_boundary(input: &[u8]) -> Result<serde_json::Value, String> {
    let faces: Vec<Vec<u32>> = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if faces.is_empty() || faces.len() > 100_000 || faces.iter().map(Vec::len).sum::<usize>() > 600_000 {
        return Err("Invalid panel selection size".into());
    }
    let rows: Vec<Vec<usize>> = faces.into_iter()
        .map(|face| face.into_iter().map(|v| v as usize).collect()).collect();
    let border = crate::boundary::patch_outline(&rows)?;
    let ring = border.vertices;
    if !(3..=256).contains(&ring.len()) {
        return Err("Select a perimeter of 3 to 256 edges".into());
    }
    let walls = border.walls;
    Ok(serde_json::json!({"ring":ring, "walls":walls}))
}

/// # Safety
/// The buffers must meet the preconditions of studio_operations::run_json.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_panel_boundary_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, panel_boundary) }
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_mesh_fill_v1() -> u32 {
    1
}

/// # Safety
/// The buffers must meet the preconditions of studio_operations::run_json.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_fill_selected_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    // SAFETY: this entry point has the same buffer contract as run_json.
    unsafe { run_json(input, len, output, capacity, execute) }
}
