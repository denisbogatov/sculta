// SPDX-License-Identifier: GPL-2.0-or-later
//! Selected edge cuts for graph operands, in the source frame and metres.
//! Both incident loops share the new point but retain their own corner charts.

use crate::math::Vec3;
use crate::mesh::PolyMesh;
use crate::studio_operations::{
    check_convex_faces, check_weld_component, check_weld_layout, run_json,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Face {
    pub points: Vec<usize>,
    pub role: String,
    pub slot: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub uv0: Vec<[f32; 2]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub flags: Vec<u8>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Source {
    pub points: Vec<[f32; 3]>,
    pub faces: Vec<Face>,
}

impl Source {
    pub(crate) fn checked_mesh(&self) -> Result<PolyMesh, String> {
        self.validate_surface(false)
    }

    /// Independent UV sheets can meet at a world position. Never weld by position
    /// or admit a duplicated point inside one connected component.
    pub(crate) fn checked_uv_mesh(&self) -> Result<PolyMesh, String> {
        self.validate_surface(true)
    }

    fn validate_surface(&self, uv: bool) -> Result<PolyMesh, String> {
        use crate::boundary::{check_sheet_positions, SurfaceFault};

        if !(3..=20000).contains(&self.points.len())
            || !(1..=20000).contains(&self.faces.len())
            || self.faces.iter().map(|f| f.points.len()).sum::<usize>() > 200000
        {
            return Err("Invalid surface size or corner budget".into());
        }
        let mut mesh = PolyMesh::new();
        for &p in &self.points {
            mesh.add_vert(Vec3::from_array(p.map(f64::from)));
        }
        let chart = !self.faces[0].uv0.is_empty();
        let flags = !self.faces[0].flags.is_empty();
        for face in &self.faces {
            let n = face.points.len();
            if !(3..=256).contains(&n)
                || face.role.trim().is_empty()
                || face.slot > 32767
                || face.uv0.len() != if chart { n } else { 0 }
                || face.flags.len() != if flags { n } else { 0 }
                || face.uv0.iter().flatten().any(|v| !v.is_finite())
                || face.flags.iter().any(|&v| v > 3)
            {
                return Err("Invalid face, role, material slot or corner stream".into());
            }
            mesh.add_face(
                smallvec::SmallVec::<[usize; 4]>::from_slice(&face.points),
                0,
                None,
            );
        }
        let marks = self.faces.iter().map(|f| f.flags.as_slice()).collect::<Vec<_>>();
        check_sheet_positions(&mesh, &marks, uv.then_some(2), 10000.).map_err(|why| match why {
            SurfaceFault::Opposite => "Both directions must agree on sharp and seam flags",
            SurfaceFault::Contact => "Coincident UV points require distinct cut boundaries",
            SurfaceFault::Index(_) if uv => "UV point outside surface",
            SurfaceFault::Index(_) => "Invalid surface connectivity, loose points or degenerate face",
            _ => "Invalid or coincident surface points at graph precision",
        })?;
        check_weld_layout(&mesh)
            .map_err(|_| "Invalid surface connectivity, loose points or degenerate face")?;
        check_weld_component(&mesh).map_err(|_| "Expected an oriented manifold surface")?;
        Ok(mesh)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Selection {
    edges: Vec<[usize; 2]>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    cuts: u32,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    source: Source,
    selection: Selection,
    parameters: Parameters,
}

#[derive(Serialize)]
struct Child {
    #[serde(flatten)]
    face: Face,
    source: usize,
    // Keep the graph's integer interpolation key for compatibility. Only
    // cornerDonors distinguishes an inserted corner from its neighbours.
    corners: Vec<usize>,
    #[serde(rename = "cornerDonors")]
    donors: Vec<[usize; 2]>,
    #[serde(rename = "cornerThirds", skip_serializing_if = "Vec::is_empty")]
    thirds: Vec<u8>,
}
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Reply {
    points: Vec<[f32; 3]>,
    faces: Vec<Child>,
    source_points: Vec<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    midpoints: Vec<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    cut_points: Vec<[usize; 2]>,
}

// The graph exchange carries one-based integer order metadata. Interpolated
// values round to nearest. For equal keys, the first point in face order owns
// the key and the remaining points follow by first use. Never infer identity
// from this sort key. Report the exact source and midpoint maps separately.
fn order(keys: &[usize], faces: &[Child], original: usize) -> Vec<usize> {
    let mut first = vec![None; original];
    let mut extra = Vec::new();
    let mut used = vec![false; keys.len()];
    for id in faces.iter().flat_map(|f| f.face.points.iter().copied()) {
        if std::mem::replace(&mut used[id], true) {
            continue;
        }
        let slot = &mut first[keys[id]];
        if slot.is_none() {
            *slot = Some(id);
        } else {
            extra.push(id);
        }
    }
    let mut remap = vec![usize::MAX; keys.len()];
    for (i, id) in first.into_iter().flatten().chain(extra).enumerate() {
        remap[id] = i;
    }
    remap
}

pub(crate) fn contact_error(fault: crate::boundary::PanelFault) -> String {
    use crate::boundary::PanelFault::*;
    match fault {
        Work => "Weld face verification budget exceeded".into(),
        Shape(i) => format!("Weld face {i} must be a simple, strictly convex planar loop"),
        Fold => "Weld would fold adjacent faces over one another".into(),
        Unresolved => "Sculta could not rule out overlapping weld faces".into(),
        Crossing => "Cannot verify split source intersections".into(),
        Bounds => "Invalid separation bounds".into(),
        PairBudget => "Face separation budget exceeded".into(),
        Duplicate => "Coincident source faces".into(),
        Pair { first, second, common } => format!(
            "No separation witness for faces {first} and {second} ({common} shared vertices)"
        ),
    }
}

pub(crate) fn contact_check() -> crate::boundary::ContactCheck {
    // BEGIN fork corner
    let certificate = Some(crate::spatial::corner_separator as crate::boundary::RayCertificate);
    // END fork corner
    crate::boundary::ContactCheck { work: 256 * 255 / 2 * 16 * 16, corner: certificate }
}

pub(crate) fn prove_separation(mesh: &PolyMesh, normals: &[Vec3]) -> Result<(), String> {
    let check = contact_check();
    crate::boundary::certify_contacts(mesh, normals, check.work, check.corner).map_err(contact_error)
}

fn execute(input: &[u8]) -> Result<Reply, String> {
    let Request {
        source,
        selection,
        parameters,
    } = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let count = source.points.len();
    let edges = selection.edges;
    let thirds = parameters.cuts == 2;
    if !matches!(parameters.cuts, 1 | 2)
        || edges.is_empty()
        || count + edges.len() * parameters.cuts as usize > 20000
    {
        return Err("Select existing edges for one or two cuts within the point budget".into());
    }
    let mut surface = source.checked_mesh()?;
    check_convex_faces(&surface, true)
        .map_err(|why| format!("BisectEdges source validation: {why}"))?;
    for (face, row) in surface.faces.iter_mut().zip(&source.faces) {
        face.uvs.clone_from(&row.uv0);
    }
    let divided = crate::edge_split::packed_division(&surface, &edges, parameters.cuts as usize)?;
    let mesh = divided.mesh;
    let mut faces = Vec::with_capacity(source.faces.len());
    let mut base = 0;
    let mut total = 0;
    for (index, (mut face, labels)) in source.faces.into_iter().zip(divided.corners).enumerate() {
        total += labels.len();
        if total > 200000 || labels.len() > 256 {
            return Err("Bisected polygon exceeds the corner budget".into());
        }
        let size = face.points.len();
        face.points = mesh.faces[index].verts.to_vec();
        face.uv0.clone_from(&mesh.faces[index].uvs);
        if !face.flags.is_empty() {
            face.flags = labels.iter().map(|([a, _], _)| face.flags[a - base]).collect();
        }
        // The serialized integer keys are independent of directed ancestry.
        let corners = labels.iter().map(|&([a, b], t)| {
            if thirds {
                ((3 - t as usize) * a + t as usize * b + 1) / 3
            } else {
                (a + b).div_ceil(2)
            }
        }).collect();
        let weights = if thirds { labels.iter().map(|row| row.1).collect() } else { vec![] };
        let donors = labels.into_iter().map(|row| row.0).collect();
        faces.push(Child { face, source: index, corners, donors, thirds: weights });
        base += size;
    }
    let map = if thirds {
        (0..mesh.verts.len()).collect()
    } else {
        let keys: Vec<_> = (0..count).chain(edges.iter().map(|[a, b]| (a + b).div_ceil(2))).collect();
        order(&keys, &faces, count)
    };
    let mut points = vec![[0.; 3]; map.len()];
    for (&id, p) in map.iter().zip(mesh.verts) {
        points[id] = p.to_f32_array();
    }
    for face in &mut faces {
        for v in &mut face.face.points {
            *v = map[*v];
        }
    }
    Ok(Reply {
        points,
        faces,
        source_points: map[..count].to_vec(),
        midpoints: if thirds {
            vec![]
        } else {
            map[count..].to_vec()
        },
        cut_points: if thirds {
            map[count..].chunks_exact(2).map(|p| [p[0], p[1]]).collect()
        } else {
            vec![]
        },
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_bisect_edges_v1() -> u32 {
    1
}

/// # Safety
/// Caller provides readable input and disjoint initialized output for the
/// indicated lengths. A zero return invalidates the response.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_split_selected_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    // SAFETY: this entry point has the same buffer contract as run_json.
    unsafe { run_json(input, len, output, capacity, execute) }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Perimeter {
    source: Source,
    face: usize,
    edges: [[usize; 2]; 4],
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Detached {
    draft: Source,
    point_donors: Vec<usize>,
    exterior_corners: Vec<Vec<usize>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    seam: Vec<usize>,
}

fn closed_shell(source: &Source) -> Result<PolyMesh, String> {
    use crate::{MeshInvariants, boolean::connected_face_groups};
    let mesh = source.checked_mesh()?;
    if !MeshInvariants::compute(&mesh).is_valid_solid() || connected_face_groups(&mesh).len() != 1 {
        return Err("Expected one closed oriented shell".into());
    }
    check_convex_faces(&mesh, true)?;
    Ok(mesh)
}

// Preserve the original full-domain ABI for archived callers.
#[derive(Deserialize)]
#[serde(untagged)]
enum FanSelection {
    Full(Source),
    Selected { source: Source, edges: Vec<(usize, usize)> },
}

fn split_all(input: &[u8]) -> Result<Detached, String> {
    let request: FanSelection = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let (source, selected) = match request {
        FanSelection::Full(source) => (source, None),
        FanSelection::Selected { source, edges } => (source, Some(edges)),
    };
    if source.faces.len() > 5000
        || source
            .faces
            .iter()
            .any(|f| f.points.len() != 4 || f.uv0.len() != 4)
    {
        return Err("Expected a charted quad shell within the split point budget".into());
    }
    let mesh = source.checked_mesh()?;
    check_convex_faces(&mesh, true)?;
    let edges = selected.unwrap_or_else(|| mesh.build_adjacency().edge_faces.into_keys().collect());
    let (cut, seam, count) = crate::edge_split::component_fans(&mesh, &edges)?;
    let mut result = detached_source(source, cut)?;
    result.seam = seam;
    if count > 1 {
        result.exterior_corners.clear();
    }
    Ok(result)
}

fn detached_source(mut source: Source, cut: crate::edge_split::EdgeSplit) -> Result<Detached, String> {
    check_weld_layout(&cut.mesh)?;
    check_weld_component(&cut.mesh)?;
    let point_donors = cut.source_vertices;
    source.points = point_donors.iter().map(|&v| source.points[v]).collect();
    for (row, face) in source.faces.iter_mut().zip(cut.mesh.faces) {
        row.points = face.verts.into_vec();
    }
    Ok(Detached {
        draft: source,
        point_donors,
        exterior_corners: vec![Vec::new(); 4],
        seam: Vec::new(),
    })
}

/// # Safety
/// Caller provides readable input and disjoint initialized output for the indicated lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_split_all_edges_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    // SAFETY: identical buffer contract to run_json.
    unsafe { run_json(input, len, output, capacity, split_all) }
}

// Cutting the full directed perimeter isolates exactly one face. A closed
// manifold star minus this one sector must leave a single exterior fan.
fn detach(input: &[u8]) -> Result<Detached, String> {
    let Perimeter {
        source,
        face,
        edges,
    } = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let count = source.points.len();
    if count > 19996
        || face >= source.faces.len()
        || source
            .faces
            .iter()
            .any(|f| f.points.len() != 4 || f.uv0.len() != 4)
    {
        return Err("Select one charted quad on a closed quad shell".into());
    }
    let mesh = closed_shell(&source)?;
    let (cut, outside) = crate::edge_split::detach_polygon(
        &mesh, face, &edges.map(|[a, b]| (a, b)),
    )?;
    let exterior_corners = outside;
    let mut result = detached_source(source, cut)?;
    result.exterior_corners = exterior_corners;
    Ok(result)
}

/// # Safety
/// Caller provides readable input and disjoint initialized output for the indicated lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_detach_perimeter_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    // SAFETY: identical buffer contract to run_json.
    unsafe { run_json(input, len, output, capacity, detach) }
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_panel_drafts_v1() -> u32 {
    1
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ShellMask {
    source: Source,
    weights: Vec<u8>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Masked {
    draft: Source,
    point_donors: Vec<usize>,
    face_donors: Vec<usize>,
}

// Binary Mask with threshold 0.5. No clipping, capping or point interpolation.
fn mask_shells(input: &[u8]) -> Result<Masked, String> {
    use crate::MeshInvariants;
    let ShellMask { source, weights } = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if source.faces.len() > 32
        || weights.len() != source.points.len()
        || weights.iter().any(|&w| w > 1)
        || !weights.contains(&0)
        || !weights.contains(&1)
        || source
            .faces
            .iter()
            .any(|f| f.points.len() != 4 || f.uv0.len() != 4)
    {
        return Err("Select a strict subset of the charted quad shells".into());
    }
    let mesh = source.checked_mesh()?;
    if !MeshInvariants::compute(&mesh).is_valid_solid() {
        return Err("Expected closed shells before Mask".into());
    }
    check_convex_faces(&mesh, true)?;
    let keep: Vec<_> = weights.iter().map(|&w| w == 1).collect();
    let (mesh, point_donors, face_donors) = mesh.masked_shells(&keep)?;
    if !MeshInvariants::compute(&mesh).is_valid_solid() {
        return Err("Mask did not preserve the retained solids".into());
    }
    let points = point_donors.iter().map(|&i| source.points[i]).collect();
    let faces = mesh
        .faces
        .iter()
        .zip(&face_donors)
        .map(|(face, &i)| {
            let mut row = source.faces[i].clone();
            row.points = face.verts.to_vec();
            row
        })
        .collect();
    let draft = Source { points, faces };
    draft.checked_mesh()?;
    Ok(Masked {
        draft,
        point_donors,
        face_donors,
    })
}

/// # Safety
/// Caller provides readable input and disjoint initialized output for the indicated lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_mask_shells_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    // SAFETY: identical buffer contract to run_json.
    unsafe { run_json(input, len, output, capacity, mask_shells) }
}
