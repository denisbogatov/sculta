//! Exact authoring selections for the pinned Sculta solid operations.
//! Inputs use the original polygon loops, Sculta Z-up axes and metres.

use crate::boolean::{OverlapCheck, SELF_INTERSECTION_BUDGET, check_self_intersections};
use crate::math::Vec3;
use crate::mesh::edge_key;
use crate::{FaceSelector, MeshInvariants, PolyMesh, ops};
use crate::ops::{bevel_edge_pairs_profiled, BevelMeasure};
use serde::{Deserialize, Serialize};
use std::{panic::catch_unwind, slice};

#[path = "studio_bands.rs"]
mod studio_bands;
#[path = "studio_insert.rs"]
mod studio_insert;

/// The distribution must also advertise this ABI before callers can use it.
#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_bands_v1() -> u32 {
    1
}

const MAX_BYTES: usize = 16 * 1024 * 1024;
const MAX_ELEMENTS: usize = 20_000;
const PICKED: &str = "studio:selected";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    operation: String,
    points: Vec<[f64; 3]>,
    faces: Vec<Vec<usize>>,
    selection: Selection,
    amount: f64,
    depth: f64,
    inputs: Option<BandInputs>,
    segments: Option<usize>,
    profile: Option<f32>,
    clamp_overlap: Option<bool>,
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum BandInputs {
    Seam { origins: Vec<usize> },
    Charts { charts: Vec<Vec<[f32; 2]>> },
    Bridge {
        use_pairs: bool,
        twist_offset: i32,
    },
    Cut {
        number_cuts: usize,
        slide: f64,
        smoothness: f64,
    },
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Selection {
    Faces(Vec<usize>),
    Edges(Vec<[usize; 2]>),
}

#[derive(Serialize)]
#[serde(untagged)]
enum FaceMap {
    Direct(Vec<usize>),
    Children(Vec<Vec<usize>>),
}

#[derive(Serialize)]
struct Reply {
    points: Vec<[f64; 3]>,
    faces: Vec<Vec<usize>>,
    selected: Vec<usize>,
    /// Source face ID -> resulting face ID in original authoring order.
    #[serde(rename = "sourceFaces")]
    source_faces: FaceMap,
    #[serde(rename = "createdEdges", skip_serializing_if = "Option::is_none")]
    created_edges: Option<Vec<[usize; 2]>>,
    #[serde(rename = "ringCycles", skip_serializing_if = "Option::is_none")]
    ring_cycles: Option<Vec<Vec<usize>>>,
    #[serde(rename = "selectedEdges", skip_serializing_if = "Option::is_none")]
    selected_edges: Option<Vec<[usize; 2]>>,
    #[serde(rename = "vertexPatches", skip_serializing_if = "Option::is_none")]
    vertex_patches: Option<Vec<(usize, usize, Vec<usize>)>>,
    #[serde(rename = "bevelAmounts", skip_serializing_if = "Option::is_none")]
    bevel_amounts: Option<(Option<f64>, f64)>,
    #[serde(skip_serializing_if = "Option::is_none")]
    contraction: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    retired: Option<Vec<[usize; 2]>>,
}

use crate::boundary::check_components as check_each_shell;

pub(crate) fn check_mesh(mesh: &PolyMesh) -> Result<MeshInvariants, String> {
    check_edit_mesh(mesh, false)
}

fn check_edit_mesh(mesh: &PolyMesh, allow_placements: bool) -> Result<MeshInvariants, String> {
    let count = mesh.verts.len();
    if !(1..=MAX_ELEMENTS).contains(&count) || !(1..=MAX_ELEMENTS).contains(&mesh.faces.len()) {
        return Err("Expected 1–20000 points and polygons".into());
    }
    if mesh.verts.iter().any(|p| !p.is_finite()) {
        return Err("Non-finite point coordinates".into());
    }
    let mut used = vec![usize::MAX; count];
    for (i, face) in mesh.faces.iter().enumerate() {
        if !(3..=256).contains(&face.verts.len()) {
            return Err(format!("Face {i} needs 3–256 corners"));
        }
        for &v in &face.verts {
            if v >= count || used[v] == i {
                return Err(format!("Invalid or repeated point {v} on face {i}"));
            }
            used[v] = i;
        }
    }
    if used.contains(&usize::MAX) {
        return Err("Unexpected loose points".into());
    }
    let inv = MeshInvariants::compute(mesh);
    if !inv.is_valid_solid() || inv.degenerate_faces != 0 {
        return Err("Expected one outward, closed manifold without degenerate faces".into());
    }
    // A face edit or directed loop cut can follow an applied placement. Keep the same
    // strict separation at Studio precision on both sides of the edit.
    if inv.components != 1 {
        if !allow_placements || !(2..=32).contains(&inv.components) {
            return Err("Expected one solid or separate placements for a single face edit or loop cut".into());
        }
        let mut bounds = Vec::with_capacity(inv.components);
        let count = check_each_shell(mesh, |part| {
            let shell = MeshInvariants::compute(part);
            if shell.components != 1 || !shell.is_valid_solid() || shell.degenerate_faces != 0 {
                return Err("Each placement must be an outward closed solid".into());
            }
            let bbox = part.aabb();
            if bounds.iter().any(|other| bbox.overlaps(other, 1e-6)) {
                return Err("Keep placement bounds separate before and after the face edit".into());
            }
            bounds.push(bbox);
            Ok(())
        })?;
        if count != inv.components {
            return Err("Ambiguous placement components".into());
        }
    }
    match check_self_intersections(mesh, SELF_INTERSECTION_BUDGET) {
        OverlapCheck::Clear => Ok(inv),
        OverlapCheck::Overlap => Err("Sculta detected a self-intersection".into()),
        OverlapCheck::Unverified => Err("Sculta could not verify self-intersections".into()),
    }
}

fn edit_faces(
    mesh: &mut PolyMesh,
    ids: &[usize],
    operation: &str,
    amount: f64,
    depth: f64,
) -> Result<(PolyMesh, Vec<usize>), String> {
    if !(1..=32).contains(&ids.len()) {
        return Err("Select 1–32 distinct faces".into());
    }
    for &id in ids {
        let face = mesh.faces.get_mut(id).ok_or("Face outside this mesh")?;
        face.add_tag(PICKED);
    }
    let selector = FaceSelector::Tag(PICKED.into());
    let mut expected = ids.to_vec();
    expected.sort_unstable();
    if selector.select(mesh) != expected {
        return Err("Repeated or ambiguous face selection".into());
    }
    let (result, tag) = match operation {
        "inset" => (
            ops::inset_individual_faces(mesh, &selector, amount, depth, 1)?,
            "inner",
        ),
        "extrude" => {
            if depth != 0.0 || amount <= 0.0 {
                return Err("Extrude requires positive amount and zero depth".into());
            }
            // An inward extrusion is a boolean pocket. Its caps cannot be
            // identified one-to-one with the selected source faces.
            let direction = crate::spatial::outward_face_sum(mesh, &expected)
                .ok_or("Selected faces have no common outward extrusion direction")?;
            (ops::extrude_faces(mesh, &selector, amount, Some(direction), 1)?, "cap")
        }
        _ => return Err("Expected inset or extrude for a face selection".into()),
    };

    // Both operations keep the lineage of each source face. Generated walls
    // and rims can reuse a numeric lineage, so also require both tags.
    let mut selected = Vec::with_capacity(ids.len());
    for &id in ids {
        let source = &mesh.faces[id];
        let mut matches = result.faces.iter().enumerate().filter(|(_, face)| {
            face.lineage == source.lineage && face.has_tag(PICKED) && face.has_tag(tag)
        });
        let (index, face) = matches.next().ok_or("Missing inner face or cap")?;
        if matches.next().is_some() || face.verts.len() != source.verts.len() {
            return Err("Ambiguous inner face or cap".into());
        }
        selected.push(index);
    }
    Ok((result, selected))
}

// Preserve the actual loops. Only the generated region may have twisted
// quads. Verify the triangulation used by the kernel for intersections.
fn check_bevel_surface(out: &PolyMesh, first: usize, straight: bool, twisted: bool) -> Result<(), String> {
    let witness = crate::spatial::bevel_validation_mesh(out, first, straight, twisted)?;
    check_mesh(&witness)?;
    check_convex_faces(&witness, true)
}

fn bevel(
    mesh: &mut PolyMesh,
    edges: &[[usize; 2]],
    width: f64,
    depth: f64,
    mode: &str,
    segments: usize,
    profile: f32,
    clamp: bool,
) -> Result<(PolyMesh, Option<(Option<f64>, f64)>), String> {
    if !(0.0..=1.0).contains(&profile) {
        return Err("Bevel profile must be in [0,1]".into());
    }
    if !(1..=crate::STUDIO_EDGE_SEGMENT_MAX).contains(&segments) {
        return Err(format!("Use 1 to {} bevel segments", crate::STUDIO_EDGE_SEGMENT_MAX));
    }
    if edges.is_empty() || mesh.faces.len() + edges.len() * segments > MAX_ELEMENTS {
        return Err("Select bevel edges within the output face budget".into());
    }
    if depth != 0.0 || !width.is_finite() || width <= 1e-7 {
        return Err("Bevel requires finite width above 0.0000001 metres and zero depth".into());
    }
    let adjacency = mesh.build_adjacency();
    let mut expected: Vec<_> = edges.iter().map(|&[a, b]| edge_key(a, b)).collect();
    expected.sort_unstable();
    if expected.windows(2).any(|p| p[0] == p[1]) { return Err("Duplicate bevel edge".into()); }
    for edge in &expected {
        if adjacency.edge_faces.get(edge).map(|faces| faces.len()) != Some(2) {
            return Err("Bevel needs exactly two adjacent faces".into());
        }
    }
    if segments > 8 {
        // Budget only retained corner faces. Inward arms share indices.
        let mut degree = vec![0usize; mesh.verts.len()];
        for &(a, b) in &expected {
            degree[a] += 1;
            degree[b] += 1;
        }
        let patch_faces: usize = degree.iter().filter(|&&d| d >= 3).map(|&d| {
            if profile == 0.0 && crate::STUDIO_INWARD_CORNER { segments % 2 }
            else { d * (segments / 2) * segments.div_ceil(2) + segments % 2 }
        }).sum();
        let mut valence = vec![0usize; mesh.verts.len()];
        for &id in mesh.faces.iter().flat_map(|f| f.verts.iter()) {
            valence[id] += 1;
        }
        let terminals: usize = degree.iter().zip(valence).map(|(&d, n)| match (d, n) {
            (1, 4) => segments,
            (1, 5..) => 1,
            _ => 0,
        }).sum();
        if mesh.faces.len() + edges.len() * segments + terminals + patch_faces > MAX_ELEMENTS {
            return Err("Bevel needs supported junctions within the output face budget".into());
        }
    }
    let (width, measure) = match mode {
        "bevelWidth" => (width, BevelMeasure::Width),
        "bevelDepth" => (width, BevelMeasure::Depth),
        "bevelPercent" => (width, BevelMeasure::Percent),
        "bevelAbsolute" => (width, BevelMeasure::Absolute),
        "bevel" => (width, BevelMeasure::Offset),
        _ => return Err("Unsupported bevel size mode".into()),
    };
    let (result, amounts) = bevel_edge_pairs_profiled(
        mesh, &expected, width, measure, segments, profile, clamp.then_some(0.0001), 1,
    )?;
    let sizes = clamp.then_some((amounts.contact, amounts.applied));
    // BEGIN native profile validation
    let mut result = result;
    if segments > 1 {
        let first = mesh.faces.len();
        let end = first + segments * expected.len();
        if result.faces.len() < end || result.faces[first..end].iter()
            .any(|face| face.verts.len() != 4 || !face.has_tag("bevel"))
            || result.faces[end..].iter().any(|face| !face.has_tag("bevel_corner"))
        {
            return Err("Missing Sculta bevel strips or corner assignments".into());
        }
        // Generated surfaces are reconstructed from the saved operand on revision.
        for f in &mut result.faces[first..] {
            f.surface = None;
        }
        let mut degree = vec![0usize; mesh.verts.len()];
        for &(a, b) in &expected { degree[a] += 1; degree[b] += 1; }
        let mut valence = vec![0usize; mesh.verts.len()];
        for &v in mesh.faces.iter().flat_map(|f| f.verts.iter()) { valence[v] += 1; }
        let twisted = degree.iter().zip(valence).any(|(&d, n)| d >= 3 || (d == 2 && n >= 4)) || matches!(mode, "bevelPercent" | "bevelAbsolute");
        let straight = crate::bevel::exponent(profile) == Some(1.0);
        // Check generated terminal polygons on their kernel triangles.
        let terminal = !twisted && end < result.faces.len();
        if !terminal && !twisted && !straight && profile > 0.25 && profile < 0.95 {
            check_convex_faces(&result, true)?;
        } else {
            check_bevel_surface(&result, first, straight, twisted)?;
        }
    }
    // END native profile validation
    Ok((result, sizes))
}

// Called by the attribute adapter only for an explicitly bound chamfer.
// Repeat the authoring operation before allowing nonuniform or twisted walls.
pub fn studio_chamfer_replay(
    mesh: &mut PolyMesh,
    edges: &[[usize; 2]],
    amount: f64,
    mode: &str,
    clamp: bool,
    segments: usize,
    profile: f32,
) -> Result<PolyMesh, String> {
    check_mesh(mesh)?;
    let (result, _) = bevel(mesh, edges, amount, 0.0, mode, segments, profile, clamp)?;
    if segments > 1 { check_mesh(&result)?; return Ok(result); }
    check_mesh(&result)?;
    check_bevel_surface(&result, mesh.faces.len(), false, true)?;
    Ok(result)
}

// A profile can have a boundary and a seam can split an otherwise connected
// vertex fan. Check the raw loops before Sculta dereferences indices or cleans
// faces, and require a manifold only after the seam has been joined.
pub(crate) fn check_weld_layout(mesh: &PolyMesh) -> Result<(), String> {
    use crate::boundary::{SurfaceFault, SurfaceLimits};
    SurfaceLimits { elements: MAX_ELEMENTS, arity: 256, min_area: 1e-12 }
        .check(mesh)
        .map_err(|why| match why {
            SurfaceFault::Arity(i) => format!("Weld face {i} needs 3–256 corners"),
            SurfaceFault::Index(i) => format!("Invalid or collapsed weld corner on face {i}"),
            SurfaceFault::Area(i) => format!("Degenerate weld face {i}"),
            SurfaceFault::Unused => "Weld cannot discard loose points".into(),
            _ => "Invalid weld point or polygon data".into(),
        })
}

pub(crate) fn check_weld_faces(mesh: &PolyMesh) -> Result<(), String> {
    check_convex_faces(mesh, false)
}

pub(crate) fn check_convex_faces(mesh: &PolyMesh, prove_overlap: bool) -> Result<(), String> {
    let proof = prove_overlap.then(crate::studio_edge_split::contact_check);
    crate::boundary::strict_supports(mesh, proof)
        .map_err(crate::studio_edge_split::contact_error)

}

pub(crate) fn check_weld_component(mesh: &PolyMesh) -> Result<(), String> {
    if !crate::boundary::manifold_or_open(mesh) {
        return Err("Weld requires a consistently wound manifold, with or without boundary".into());
    }
    Ok(())
}

// A Grid before channel assignment may intentionally collapse a row or a
// column. Authored welds below still require every original corner.
fn weld_grid(mesh: PolyMesh, tolerance: f64) -> Result<Reply, String> {
    use std::collections::BTreeMap;

    let ny = *mesh
        .faces
        .first()
        .and_then(|f| f.verts.get(1))
        .ok_or("Missing Grid")?;
    let count = mesh.verts.len();
    if ny < 2
        || ny > count / 2
        || count % ny != 0
        || mesh.faces.len() != (count / ny - 1) * (ny - 1)
        || mesh.verts.iter().any(|p| !p.is_finite())
    {
        return Err("Expected a complete rectangular Grid".into());
    }
    for (i, face) in mesh.faces.iter().enumerate() {
        let a = i + i / (ny - 1);
        if face.verts.as_slice() != [a, a + ny, a + ny + 1, a + 1] {
            return Err("Grid weld requires original ordered quads".into());
        }
    }

    let mut result = mesh.clone();
    result.weld_and_clean(tolerance);
    check_weld_layout(&result)?;
    check_weld_component(&result)?;
    if crate::boolean::connected_face_groups(&result).len() != 1 {
        return Err("Grid weld separated the surface".into());
    }
    // A tilted open patch may require the independent separation proof.
    check_convex_faces(&result, true)?;

    // Verify Sculta's output against exact coincident runs, including the
    // wrap edge. Never accept a moved point or a discarded nonzero panel.
    let key = |p: &Vec3| p.to_array().map(|x| (x + 0.).to_bits());
    let index: BTreeMap<_, _> = result
        .verts
        .iter()
        .enumerate()
        .map(|(i, p)| (key(p), i))
        .collect();
    if index.len() != result.verts.len() {
        return Err("Ambiguous Grid representative".into());
    }
    let mut children = vec![Vec::new(); mesh.faces.len()];
    let mut next = 0;
    for (i, source) in mesh.faces.iter().enumerate() {
        let mut ids = Vec::with_capacity(4);
        for &v in &source.verts {
            let &point = index
                .get(&key(&mesh.verts[v]))
                .ok_or("Grid weld moved or lost a point")?;
            if ids.last() != Some(&point) {
                ids.push(point);
            }
        }
        if ids.len() > 1 && ids.first() == ids.last() {
            ids.pop();
        }
        if ids.len() == 2 {
            continue;
        }
        let target = result.faces.get(next).ok_or("Grid weld lost a panel")?;
        if target.lineage != source.lineage || target.verts.as_slice() != ids.as_slice() {
            return Err("Grid weld changed directed corners or ancestry".into());
        }
        children[i].push(next);
        next += 1;
    }
    if next != result.faces.len() {
        return Err("Unexpected Grid weld output".into());
    }
    let mut output = reply(result, Vec::new(), Vec::new());
    output.source_faces = FaceMap::Children(children);
    Ok(output)
}

fn station_weld(mesh: &PolyMesh, tolerance: f64) -> Result<PolyMesh, String> {
    use crate::boundary::{SurfaceLimits, weld_preserving_corners};
    let limits = SurfaceLimits { elements: MAX_ELEMENTS, arity: 256, min_area: 1e-12 };
    weld_preserving_corners(mesh, tolerance, limits, Some(crate::studio_edge_split::contact_check()))
}

fn weld(
    mesh: PolyMesh,
    selection: Selection,
    tolerance: f64,
    depth: f64,
    grid: bool,
) -> Result<Reply, String> {
    if !matches!(selection, Selection::Faces(ids) if ids.is_empty())
        || !(0.0..=1.0).contains(&tolerance)
        || depth != 0.0
    {
        return Err("Weld requires selection=[], amount in [0, 1] metres and zero depth".into());
    }
    if grid {
        return weld_grid(mesh, tolerance);
    }
    let result = station_weld(&mesh, tolerance)?;
    let source_faces = (0..mesh.faces.len()).collect();
    Ok(reply(result, Vec::new(), source_faces))
}

/// Join two ordered, equally sampled rims. A capped rim consumes its exact
/// face, an open rim consumes no faces. Never guess a start point or twist.
/// Resolve one inward pass between congruent, oppositely wound quad caps.
/// A conservative separating-plane test rejects intervening surfaces. The
/// ordinary BridgeLoops operation checks and constructs the final solid.
fn smart_pass(mesh: &PolyMesh, face: usize, reach_mm: f64) -> Result<(usize, usize), String> {
    const EPS: f64 = 2e-6;
    if !(0.001..=10000.0).contains(&reach_mm) {
        return Err("Set the inward reach between 0.001 and 10000 mm".into());
    }
    check_mesh(mesh)?;
    check_convex_faces(mesh, true)?;
    let source = mesh.faces.get(face).ok_or("Select a visible inset")?;
    let rim: [usize; 4] = source.verts.as_slice().try_into()
        .map_err(|_| "Smart Extrude needs one planar quad")?;
    let cap = rim.map(|i| mesh.verts[i]);
    let normal = mesh.face_normal(face).normalized();
    let inward = normal * -1.0;
    let mut matched = None;
    for (id, other) in mesh.faces.iter().enumerate() {
        let row = &other.verts;
        if id == face || row.len() != 4 || row.iter().any(|i| rim.contains(i)) {
            continue;
        }
        for twist in 0..4 {
            let distance = (mesh.verts[row[twist]] - cap[0]).dot(inward);
            if distance <= 4.0 * EPS || !(0..4).all(|i| {
                let far = mesh.verts[row[(twist + 4 - i) % 4]];
                (far - cap[i] - inward * distance).len() <= EPS
            }) {
                continue;
            }
            if matched.replace((id, twist, distance)).is_some() {
                return Err("Smart Extrude found multiple aligned exits".into());
            }
        }
    }
    let (target, twist, distance) = matched.ok_or(
        "Smart Extrude needs an aligned inset on the opposite wall")?;
    if reach_mm < (distance - EPS) * 1000.0 {
        return Err(format!("Reach the opposite inset at {:.3} mm to cut through", distance * 1000.0));
    }
    let sides = [0usize, 1, 2, 3].map(|i| {
        let edge = cap[(i + 1) % 4] - cap[i];
        (cap[i], normal.cross(edge).normalized())
    });
    for (id, polygon) in mesh.faces.iter().enumerate() {
        if id == face || id == target {
            continue;
        }
        let outside = |origin: Vec3, axis: Vec3| polygon.verts.iter()
            .all(|&v| (mesh.verts[v] - origin).dot(axis) <= EPS);
        if !outside(cap[0], inward) && !outside(cap[0] + inward * distance, normal)
            && !sides.iter().any(|&(p, axis)| outside(p, axis))
        {
            return Err("Cannot verify a clear passage between the two insets".into());
        }
    }
    Ok((target, twist))
}

fn bridge_loops(mesh: PolyMesh, edges: &[[usize; 2]], twist: i32) -> Result<Reply, String> {
    if !(6..=32).contains(&edges.len()) || edges.len() % 2 != 0 || !(-16..=16).contains(&twist) {
        return Err("Select two cycles of 3–16 edges and a twist of -16 to 16 steps".into());
    }
    check_weld_layout(&mesh)?;
    check_weld_component(&mesh)?;
    check_weld_faces(&mesh)?;
    let cycle = |rim: &[[usize; 2]]| -> Result<Vec<usize>, String> {
        rim.iter().enumerate().map(|(i, &[a,b])| {
            if rim[(i+1) % rim.len()][0] != b {
                return Err("Bridge requires ordered closed cycles".into());
            }
            Ok(a)
        }).collect()
    };
    let (a,b) = edges.split_at(edges.len()/2);
    let joined = crate::bridge::bridge_loops(&mesh, &cycle(a)?, &cycle(b)?, twist, 1)?;
    let result = joined.mesh;
    let mut children = vec![Vec::new(); mesh.faces.len()];
    for (new, &old) in joined.retained.iter().enumerate() {
        children[old].push(new);
    }
    let selected = (joined.retained.len()..result.faces.len()).collect();
    let created = joined.rails;
    check_mesh(&result)?;
    check_weld_faces(&result)?;
    studio_bands::check_studio_mesh(&result, 1)?;
    band_reply(&mesh, result, children, selected, created, None)
}

fn execute(input: &[u8]) -> Result<Reply, String> {
    let request: Request = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if request.points.len() > MAX_ELEMENTS || request.faces.len() > MAX_ELEMENTS {
        return Err("Sculta input exceeds 20000 points or polygons".into());
    }
    if !request.amount.is_finite() || !request.depth.is_finite() {
        return Err("Distances must be finite metres".into());
    }
    let mut mesh = PolyMesh::new();
    mesh.verts = request.points.into_iter().map(Vec3::from_array).collect();
    for face in request.faces {
        mesh.add_face(smallvec::SmallVec::<[usize; 4]>::from_vec(face), 0, None);
    }
    let edge_bevel = matches!(request.operation.as_str(), "bevel" | "bevelWidth" | "bevelDepth" | "bevelPercent" | "bevelAbsolute");
    if request.clamp_overlap.is_some() && !edge_bevel && !matches!(request.operation.as_str(),
        "bevelVertex" | "bevelVertexPercent" | "bevelVertexWidth" | "bevelVertexDepth" | "bevelVertexAbsolute") {
        return Err("Overlap limiting requires bevel".into());
    }
    // BEGIN fork vertex charts
    if matches!(request.operation.as_str(), "collapseToTarget" | "collapseToMidpoint") {
        use crate::mesh::EdgePlacement;
        let Selection::Edges(edges) = request.selection else {
            return Err("Select a directed polygon edge".into());
        };
        if edges.len() != 1 || request.amount != 0.0 || request.depth != 0.0
            || request.inputs.is_some() || request.segments.is_some() || request.profile.is_some()
        {
            return Err("Expected one directed edge without additional parameters".into());
        }
        check_mesh(&mesh)?;
        let placement = if request.operation == "collapseToTarget" {
            EdgePlacement::Target
        } else {
            EdgePlacement::Midpoint
        };
        let out = mesh.collapse_polygon_edge(edges[0], placement)?;
        check_mesh(&out.mesh)?;
        // As for short station removal, selected is the old-to-new point map.
        let origins = crate::spatial::ContractedCorners::inspect(
            &mesh, &out.mesh, &out.vertices, edges[0], out.removed_corners, placement == EdgePlacement::Midpoint,
        )?;
        return Ok(contraction_reply(out.mesh, out.vertices, origins));
    }
    if request.operation.starts_with("bevelVertex") && request.depth == 0.0 && request.inputs.is_none()
        && (request.segments.is_some() || request.profile.is_some())
    {
        let Selection::Faces(ids) = request.selection else { return Err("Select vertices".into()); };
        let clamp = request.clamp_overlap.unwrap_or(false);
        let grid = studio_vertex_grid(&mesh, &ids, &request.operation, request.amount,
            request.segments.unwrap_or(1), request.profile.unwrap_or(0.5), clamp)?;
        let end = grid.mesh.faces.len();
        let mut output = reply(grid.mesh, (mesh.faces.len()..end).collect(),
            (0..mesh.faces.len()).collect());
        output.vertex_patches = Some(grid.patches.into_iter()
            .map(|p| (p.vertex, p.first_face, p.donors)).collect());
        if clamp { output.bevel_amounts = Some((grid.amounts.contact, grid.amounts.applied)); }
        return Ok(output);
    }
    // END fork vertex charts
    if (request.segments.is_some() || request.profile.is_some()) && !edge_bevel {
        return Err("Segments require edge bevel".into());
    }
    if let Some(BandInputs::Charts { charts }) = request.inputs {
        if request.depth != 0.0 || charts.len() != mesh.faces.len() {
            return Err("Expected ordered face charts".into());
        }
        check_mesh(&mesh)?;
        for (face, chart) in mesh.faces.iter_mut().zip(charts) {
            if !chart.is_empty() && chart.len() != face.verts.len() {
                return Err("Incomplete face chart".into());
            }
            face.uvs = chart;
        }
        if request.operation == "JoinTriangles" && request.amount == 0.0 {
            let Selection::Faces(ids) = request.selection else {
                return Err("Select two incident triangles".into());
            };
            if ids.len() != 2 || ids[0] >= ids[1] {
                return Err("Select the triangles in face order".into());
            }
            let plan = mesh.planar_triangle_joins(&ids, 0.0001)?.pop()
                .ok_or("Expected two compatible planar triangles")?;
            let [i, j] = plan.faces;
            let source = (0..mesh.faces.len()).filter(|&f| f != j).collect();
            mesh.faces[i].verts = smallvec::SmallVec::from_slice(&plan.verts);
            mesh.faces[i].uvs.clear();
            mesh.faces.remove(j);
            check_mesh(&mesh)?;
            return Ok(reply(mesh, vec![i, j], source));
        }
        let Selection::Edges(edges) = request.selection else {
            return Err("Select one edge".into());
        };
        if edges.len() != 1 {
            return Err("Select one edge".into());
        }
        if request.operation == "RotateEdges" && request.amount == 0.0 {
            let (result, plan) = mesh.rotate_triangle_edge(edges[0], 0.0001)?;
            check_mesh(&result)?;
            return Ok(reply(result, plan.faces.to_vec(), (0..mesh.faces.len()).collect()));
        }
        if request.operation != "DissolveDegenerate" {
            return Err("Unsupported chart operation".into());
        }
        let (result, map, origins) = mesh.dissolve_short_edge_with_corners(edges[0], request.amount)?;
        check_mesh(&result)?;
        return Ok(contraction_reply(result, map, origins));
    }
    // BEGIN selected seam adapters
    if matches!(request.operation.as_str(), "weldSelected" | "offsetPanel") {
        let Selection::Faces(ids) = request.selection else {
            return Err("Expected point indices or one detached panel".into());
        };
        if !(1e-6..=0.02).contains(&request.amount) || request.depth != 0.0 {
            return Err("Expected a seam distance in [0.000001, 0.02] metres".into());
        }
        check_weld_layout(&mesh)?;
        check_weld_component(&mesh)?;
        let faces = (0..mesh.faces.len()).collect();
        let origins = match request.inputs {
            Some(BandInputs::Seam { origins }) => Some(origins),
            None => None,
            _ => return Err("Unexpected seam controls".into()),
        };
        let check_restore = |joined: &PolyMesh| -> Result<(), String> {
            check_weld_layout(joined)?;
            check_mesh(joined)?;
            check_convex_faces(joined, true)
        };
        if request.operation == "weldSelected" {
            let Some(origins) = origins else {
                let (out, map) = mesh.weld_selected(&ids, request.amount)?;
                check_restore(&out)?;
                return Ok(reply(out, map, faces));
            };
            let (out, retired) = mesh.restore_perimeter(&origins, Some(&ids), request.amount)?;
            if retired.len() != 4 {
                return Err("Choose an independent quad".into());
            }
            check_restore(&out)?;
            let mut response = reply(out, origins, faces);
            response.retired = Some(retired);
            return Ok(response);
        }
        let &[face] = ids.as_slice() else {
            return Err("Choose one detached panel".into());
        };
        let (moved, panel, recovered) = mesh.checked_offset(face, request.amount, 1e-7, origins.as_deref(), 0.02)?;
        if panel.len() != 4 {
            return Err("Choose an independent quad".into());
        }
        check_weld_layout(&moved)?;
        check_convex_faces(&moved, false)?;
        if let Some(restored) = recovered {
            check_restore(&restored)?;
        }
        return Ok(reply(moved, panel, faces));
    }
    // END selected seam adapters
    if let Some(inputs) = request.inputs {
        let Selection::Edges(edges) = request.selection else {
            return Err("Select inspected edges for a band".into());
        };
        if request.amount != 0.0 || request.depth != 0.0 {
            return Err("Band operations do not accept distances".into());
        }
        return match (request.operation.as_str(), inputs) {
            (
                "BridgeLoops",
                BandInputs::Bridge {
                    use_pairs: true,
                    twist_offset,
                },
            ) => bridge_loops(mesh, &edges, twist_offset),
            (
                "LoopCut",
                BandInputs::Cut {
                    number_cuts,
                    slide,
                    smoothness: 0.0,
                },
            ) => studio_bands::loop_cut(&mesh, &edges, number_cuts, slide),
            _ => Err("Expected paired bridge loops or a planar loop cut".into()),
        };
    }
    if matches!(request.operation.as_str(), "weld" | "weld_grid") {
        return weld(
            mesh,
            request.selection,
            request.amount,
            request.depth,
            request.operation == "weld_grid",
        );
    }
    if request.operation == "regionInset" {
        let Selection::Faces(ids) = request.selection else {
            return Err("Select the quad patch by face".into());
        };
        if !(2..=31).contains(&ids.len()) {
            return Err("Select a single quad patch with 6–64 boundary points".into());
        }
        let rows = mesh.faces.iter().map(|f| f.verts.to_vec()).collect::<Vec<_>>();
        let patch = crate::boundary::QuadPatch::from_rows(&rows, &ids)?;
        let mut joined = patch.joined(&mesh)?;
        let before = check_edit_mesh(&joined, true)?;
        let (single, caps) = edit_faces(&mut joined, &[0], "inset", request.amount, request.depth)?;
        let after = check_edit_mesh(&single, true)?;
        if before.components != after.components || before.euler != after.euler {
            return Err("Inset changed shell topology".into());
        }
        let (result, selected, source) = patch.subdivide_cap(&joined, &single, caps[0])?;
        check_edit_mesh(&result, true)?;
        return Ok(reply(result, selected, source));
    }
    let placement_edit = matches!(request.operation.as_str(), "inset" | "extrude")
        && matches!(&request.selection, Selection::Faces(ids) if ids.len() == 1);
    let before = check_edit_mesh(&mesh, placement_edit)?;
    if matches!(request.operation.as_str(), "bevelAngle" | "bevelAll") {
        if !matches!(request.selection, Selection::Faces(ref ids) if ids.is_empty())
            || request.depth != 0.0 || !(0.0..=180.0).contains(&request.amount)
            || (request.operation == "bevelAll" && request.amount != 0.0)
        {
            return Err("Expected an unselected mesh and a bevel angle in degrees".into());
        }
        // Blender Authors, GPL-2.0-or-later, fbe6228777e7 MOD_bevel.cc::modify_mesh.
        // EdgeSelector::Sharp includes equality. Blender uses a strict f32
        // cosine comparison with a small angular bias on two-face edges.
        let threshold = ((request.amount as f32).to_radians() + 0.000000175_f32).cos();
        let normals: Vec<_> = (0..mesh.faces.len())
            .map(|i| mesh.face_normal(i).to_array().map(|x| x as f32)).collect();
        let mut edges = Vec::new();
        for (&(a, b), faces) in &mesh.build_adjacency().edge_faces {
            let &[i, j] = faces.as_slice() else { continue };
            let (x, y) = (normals[i], normals[j]);
            let dot = x[0]*y[0] + x[1]*y[1] + x[2]*y[2];
            if request.operation == "bevelAll" || dot < threshold {
                edges.push([a, b]);
            }
        }
        edges.sort_unstable();
        let mut output = reply(PolyMesh::new(), Vec::new(), Vec::new());
        output.selected_edges = Some(edges);
        return Ok(output);
    }
    let original: Vec<_> = mesh.faces.iter().map(|f| f.lineage).collect();
    let mut amounts = None;
    let (result, selected) = match (request.operation.as_str(), request.selection) {
        (op @ ("inset" | "extrude"), Selection::Faces(ids)) => {
            edit_faces(&mut mesh, &ids, op, request.amount, request.depth)?
        }
        (op @ ("bevelVertex" | "bevelVertexPercent" | "bevelVertexWidth" | "bevelVertexDepth" | "bevelVertexAbsolute"),
         Selection::Faces(ids)) if request.depth == 0.0 => {
            let measure = match op {
                "bevelVertexWidth" => BevelMeasure::Width,
                "bevelVertexDepth" => BevelMeasure::Depth,
                "bevelVertexPercent" => BevelMeasure::Percent,
                "bevelVertexAbsolute" => BevelMeasure::Absolute,
                _ => BevelMeasure::Offset,
            };
            let clearance = request.clamp_overlap.unwrap_or(false).then_some(0.0001);
            let (out, sizes) = crate::ops::bevel_vertices(&mesh, &ids, request.amount, measure, clearance, 1)?;
            check_convex_faces(&out, true)?;
            if clearance.is_some() {
                amounts = Some((sizes.contact, sizes.applied));
            }
            (out, (mesh.faces.len()..mesh.faces.len() + ids.len()).collect())
        }
        (op @ ("bevel" | "bevelWidth" | "bevelDepth" | "bevelPercent" | "bevelAbsolute"), Selection::Edges(edges)) => {
            let (out, sizes) = bevel(&mut mesh, &edges, request.amount, request.depth, op,
                request.segments.unwrap_or(1), request.profile.unwrap_or(0.5), request.clamp_overlap.unwrap_or(false))?;
            amounts = sizes;
            (out, Vec::new())
        }
        _ => return Err("Expected inset/extrude face IDs or bevel edge pairs".into()),
    };
    let after = check_edit_mesh(&result, placement_edit)?;
    if before.components != after.components || before.euler != after.euler {
        return Err("Sculta changed the component count or topology".into());
    }
    let source_faces: Vec<_> = result
        .faces
        .iter()
        .enumerate()
        .filter_map(|(i, f)| (f.op_id == 0 || f.has_tag(PICKED)).then_some(i))
        .collect();
    if !source_faces
        .iter()
        .map(|&i| result.faces[i].lineage)
        .eq(original)
    {
        return Err("Sculta lost or reordered source polygons".into());
    }
    let mut output = reply(result, selected, source_faces);
    output.bevel_amounts = amounts;
    Ok(output)
}

fn contraction_reply(mesh: PolyMesh, map: Vec<usize>, origins: crate::spatial::ContractedCorners) -> Reply {
    let count=mesh.faces.len();
    let mut result=reply(mesh,map,(0..count).collect());
    result.contraction=Some(serde_json::json!({
        "cornerDonors": origins.donors, "removedCorners": origins.removed,
        "retired": origins.source, "orderedFaces": origins.ordered_faces,
        "originalIds": origins.original_ids, "compactIds": origins.compact_ids,
        "unchanged": origins.unchanged, "span": origins.span
    }));
    result
}

fn reply(result: PolyMesh, selected: Vec<usize>, source_faces: Vec<usize>) -> Reply {
    Reply {
        points: result.verts.into_iter().map(Vec3::to_array).collect(),
        faces: result
            .faces
            .into_iter()
            .map(|f| f.verts.into_vec())
            .collect(),
        selected,
        source_faces: FaceMap::Direct(source_faces),
        created_edges: None,
        ring_cycles: None,
        selected_edges: None,
        vertex_patches: None,
        bevel_amounts: None,
        contraction: None,
        retired: None,
    }
}

fn band_reply(
    source: &PolyMesh,
    result: PolyMesh,
    children: Vec<Vec<usize>>,
    selected: Vec<usize>,
    edges: Vec<[usize; 2]>,
    cuts: Option<usize>,
) -> Result<Reply, String> {
    let layout = crate::quad_ring::band_layout(source, &result, &children, &selected, &edges, cuts)?;
    Ok(Reply {
        points: layout.points.into_iter().map(Vec3::to_array).collect(),
        faces: layout.faces,
        selected,
        source_faces: FaceMap::Children(children),
        created_edges: Some(layout.edges),
        ring_cycles: Some(layout.cycles),
        selected_edges: None,
        vertex_patches: None,
        bevel_amounts: None,
        contraction: None,
        retired: None,
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_ring_slide_v1(center: f64) -> f64 {
    crate::quad_ring::ring_slide(center).unwrap_or(f64::NAN)
}

fn write_json(output: &mut [u8], value: &impl Serialize) -> Option<usize> {
    let capacity = output.len();
    let mut writer = output;
    serde_json::to_writer(&mut writer, value).ok()?;
    Some(capacity - writer.len())
}

/// Execute one operation on a private mesh. No session or caller data is retained.
///
/// # Safety
/// Caller supplies np positions, nt triples of indices and optionally np normals.
/// All non-null inputs must remain readable and aligned for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_inspect_triangles_v1(
    np: usize, nt: usize, points: *const [f32;3], indices: *const [u32;3],
    normals: *const [f32;3], reverse: u8,
) -> i32 {
    if np.min(nt) == 0 || np.max(nt) > 4_000_000 || reverse > 1
        || points.is_null() || indices.is_null() || !points.is_aligned() || !indices.is_aligned()
        || (!normals.is_null() && !normals.is_aligned())
    { return -1; }
    catch_unwind(|| {
        let p = unsafe { slice::from_raw_parts(points, np) };
        let t = unsafe { slice::from_raw_parts(indices, nt) };
        let n = (!normals.is_null()).then(|| unsafe { slice::from_raw_parts(normals, np) });
        match crate::quad_refine::inspect_triangles(p, n, t, reverse != 0, 1e-12) {
            Ok((collapsed, conflict)) => i32::from(collapsed) | (i32::from(conflict) << 1),
            Err(_) => -1,
        }
    }).unwrap_or(-1)
}

/// # Safety
/// `input` must be readable for `len` bytes. `output` must be disjoint,
/// initialized and writable for `capacity` bytes. A zero return invalidates
/// the entire output. Only the returned prefix contains a JSON response.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_operations_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    // SAFETY: this entry point has the same buffer contract as run_json.
    unsafe { run_json(input, len, output, capacity, execute) }
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
pub(crate) unsafe fn run_json<T: Serialize>(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
    operation: fn(&[u8]) -> Result<T, String>,
) -> usize {
    if input.is_null() || output.is_null() || capacity == 0 {
        return 0;
    }
    catch_unwind(|| {
        // SAFETY: the caller provides exclusive output storage for this call.
        let out = unsafe { slice::from_raw_parts_mut(output, capacity.min(MAX_BYTES)) };
        let result = if len > MAX_BYTES {
            Err("Sculta request exceeds 16 MiB".to_owned())
        } else {
            // SAFETY: the caller provides a readable, bounded, disjoint input.
            operation(unsafe { slice::from_raw_parts(input, len) })
        };
        let error = match result {
            Ok(reply) => match write_json(out, &reply) {
                Some(size) => return size,
                None => "Sculta response exceeds output capacity".to_owned(),
            },
            Err(error) => error,
        };
        write_json(out, &serde_json::json!({ "error": error })).unwrap_or(0)
    })
    .unwrap_or(0)
}

fn reduce_quads(input: &[u8]) -> Result<serde_json::Value, String> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Levels {
        source: crate::studio_edge_split::Source,
        iterations: usize,
        #[serde(default)]
        anchor: usize,
    }
    let (source, iterations, anchor) = match serde_json::from_slice::<Levels>(input) {
        Ok(req) => (req.source, req.iterations, req.anchor),
        Err(_) => (serde_json::from_slice(input).map_err(|e| e.to_string())?, 2, 0),
    };
    let count = source.faces.len();
    if !matches!((count, iterations), (24, 2) | (96, 2 | 4)) || source.points.len() != count + 2 {
        return Err("Select one or two levels of regular quad refinement".into());
    }
    let mesh = source.checked_mesh()?;
    check_mesh(&mesh)?;
    check_convex_faces(&mesh, false)?;
    let plan = mesh.unsubdivide_plan(anchor, iterations)?;
    let retained = plan.survivors.last().ok_or("Missing reduction pass")?;
    if plan.quads.len() != count >> iterations || retained.len() != plan.quads.len() + 2 {
        return Err("Unexpected quad reduction".into());
    }
    let mut out = PolyMesh::new();
    let mut indices = vec![usize::MAX; mesh.verts.len()];
    for &v in retained {
        indices[v] = out.verts.len();
        out.add_vert(mesh.verts[v]);
    }
    let faces: Vec<_> = plan.quads.iter().map(|q| q.map(|v| indices[v])).collect();
    for q in &faces {
        out.add_face(*q, 0, None);
    }
    check_mesh(&out)?;
    check_convex_faces(&out, false)?;
    let normals: Vec<_> = (0..faces.len()).map(|i| out.face_normal(i).to_array()).collect();
    Ok(serde_json::json!({
        "first": plan.survivors[0], "retained": retained, "faces": faces, "normals": normals
    }))
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_unsubdivide_levels_v1() -> u32 {
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_unsubdivide_v1() -> u32 {
    1
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_unsubdivide_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, reduce_quads) }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AperturePanel {
    size: [f64; 3],
    holes: Vec<[f64; 4]>,
    depth: Option<f64>,
}

// Through and recessed panels with one vertical column of disjoint openings.
// Keep each jamb and ordered front/back ring. Grid cuts bisect the gaps,
// so the two neighbouring rings share vertices without a hidden wall.
fn aperture_panel(input: &[u8]) -> Result<serde_json::Value, String> {
    use std::collections::BTreeMap;

    let panel: AperturePanel = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if !(1..=16).contains(&panel.holes.len())
        || panel.size.iter().any(|d| !(0.00001..=1000.).contains(d))
    {
        return Err("Expected one column of 1..16 panel openings".into());
    }
    let [x, y, z] = panel.size.map(|v| v * 0.5);
    let floor = match panel.depth {
        Some(t) if panel.holes.len() == 1 && t > 1e-5 && t < 2. * z - 1e-5 => z - t,
        Some(_) => return Err("A single recess requires positive depth and backing".into()),
        None => -z,
    };
    let mut inset = None;
    let mut holes = Vec::new();
    let mut top = -y;
    for [cx, cy, w, h] in panel.holes {
        let a = cx - w * 0.5;
        let b = cx + w * 0.5;
        let c = cy - h * 0.5;
        let d = cy + h * 0.5;
        if w <= 1e-5 || h <= 1e-5 || a <= -x + 1e-5 || b >= x - 1e-5
            || c <= top + 1e-5 || d >= y - 1e-5 || a >= 0. || b <= 0.
        {
            return Err("Expected disjoint ordered apertures crossing the panel centreline".into());
        }
        holes.push([a, b, c, d]);
        top = d;
    }
    let mut out = PolyMesh::new();
    let mut ids = BTreeMap::new();
    let mut jambs = Vec::new();
    let mut bottom = -y;
    for (index, &[a,b,c,d]) in holes.iter().enumerate() {
        let last = index + 1 == holes.len();
        top = if last { y } else { (d + holes[index+1][2]) * 0.5 };
        let outer = [[-x,bottom], [x,bottom], [x,top], [-x,top]];
        let inner = [[a,c], [b,c], [b,d], [a,d]];
        let mut face = |corners: [([f64; 2], f64); 4]| {
            let quad = corners.map(|([u,v], depth)| {
                let key = [u,v,depth].map(|t| (t + 0.).to_bits());
                *ids.entry(key).or_insert_with(|| out.add_vert(Vec3::new(u, v, depth)))
            });
            out.add_face(quad, 0, None)
        };
        let outer_wall = |i: usize, j: usize| [(outer[i],-z),(outer[j],-z),(outer[j],z),(outer[i],z)];
        for i in 0..4 {
            let j = (i+1)%4;
            let ring = [outer[i],outer[j],inner[j],inner[i]];
            face(ring.map(|p| (p,z)));
            if panel.depth.is_none() {
                face([ring[3],ring[2],ring[1],ring[0]].map(|p| (p,-z)));
            }
            if holes.len() == 1 {
                face(outer_wall(i,j));
            }
            jambs.push(face([(inner[j],floor),(inner[i],floor),(inner[i],z),(inner[j],z)]));
        }
        if panel.depth.is_some() {
            face([outer[3],outer[2],outer[1],outer[0]].map(|p| (p,-z)));
            inset = Some(face(inner.map(|p| (p,floor))));
        }
        if holes.len() > 1 {
            for i in 0..4 {
                if (i != 0 || index == 0) && (i != 2 || last) {
                    face(outer_wall(i,(i+1)%4));
                }
            }
        }
        bottom = top;
    }
    check_mesh(&out)?;
    let mut reply = quad_result(&out)?;
    reply["jambs"] = serde_json::json!(jambs);
    if let Some(i) = inset {
        reply["inset"] = serde_json::json!([i]);
    }
    Ok(reply)
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_aperture_panel_v1() -> u32 {
    1
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_aperture_panel_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, aperture_panel) }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SharpBox {
    source: crate::studio_edge_split::Source,
    depth: u32,
}

fn sharp_box(input: &[u8]) -> Result<serde_json::Value, String> {
    let req: SharpBox = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if !(4..=5).contains(&req.depth) {
        return Err("Select Remesh depth 4 or 5".into());
    }
    let mesh = req.source.checked_mesh()?;
    check_mesh(&mesh)?;
    check_convex_faces(&mesh, false)?;
    let size = mesh.aabb().size();
    if size.x.min(size.y).min(size.z) < 2e-5 {
        return Err("Box too thin for Remesh".into());
    }
    let grid = crate::box_grid::sharp_box_grid(&mesh, req.depth as u8, 0.9, 0)?;
    check_mesh(&grid.mesh)?;
    let mut reply = quad_result(&grid.mesh)?;
    reply["donors"] = serde_json::json!(grid.source_faces);
    Ok(reply)
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_sharp_box_v1() -> u32 {
    1
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_sharp_box_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, sharp_box) }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireRequest {
    source: crate::studio_edge_split::Source,
    thickness: f64,
}

// Closed orthogonal shell. Each panel supplies four inset junctions and
// two strips per directed edge, sharing the inner and outer corner rails.
fn wire_box(input: &[u8]) -> Result<serde_json::Value, String> {
    let req: WireRequest = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if !(0.0001..=1.).contains(&req.thickness)
        || req.source.points.len() != 8
        || req.source.faces.len() != 6
        || req.source.faces.iter().any(|f| f.points.len() != 4)
    {
        return Err("Wireframe needs six box panels and a positive thickness".into());
    }
    let mesh = req.source.checked_mesh()?;
    check_mesh(&mesh)?;
    check_convex_faces(&mesh, false)?;
    let grid = crate::box_grid::box_frame(&mesh, req.thickness, 0)?;
    let out = &grid.mesh;
    check_mesh(out)?;
    // Tilted strips need a pairwise separation proof on the connected mesh.
    check_convex_faces(out, true)?;
    let mut result = quad_result(out)?;
    result["cornerOrigins"] = serde_json::json!(grid.frame_corner_origins(&mesh)?);
    result["sourceFaces"] = serde_json::json!(grid.source_faces);
    Ok(result)
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_wireframe_v1() -> u32 {
    1
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_wireframe_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, wire_box) }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SkinLinkRequest {
    source: crate::studio_edge_split::Source,
    edge: [usize; 2],
    radius: f64,
}

fn skin_link(input: &[u8]) -> Result<serde_json::Value, String> {
    let req: SkinLinkRequest = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let mesh = req.source.checked_mesh()?;
    check_mesh(&mesh)?;
    let path = mesh.skin_link_path(req.edge, req.radius)?;
    let stations: Vec<_> = path.iter().map(|p| p.to_array()).collect();
    let profile = crate::box_grid::square_profile(req.radius)?;
    Ok(serde_json::json!({"path":stations,"profile":profile}))
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_skin_link_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, skin_link) }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BoundsRequest {
    points: Vec<[f64; 3]>,
    anchor: [f64; 3],
    scale: [f64; 3],
    offset: [f64; 3],
}

fn bounds_positions(input: &[u8]) -> Result<serde_json::Value, String> {
    let req: BoundsRequest = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if !(1..=MAX_ELEMENTS).contains(&req.points.len()) {
        return Err("Invalid transform point count".into());
    }
    let mut mesh = PolyMesh::new();
    mesh.verts = req.points.into_iter().map(Vec3::from_array).collect();
    let moved = mesh.bounds_positions(
        Vec3::from_array(req.anchor),
        Vec3::from_array(req.scale),
        Vec3::from_array(req.offset),
    )?;
    let positions: Vec<_> = moved.into_iter().map(Vec3::to_array).collect();
    Ok(serde_json::json!({"positions": positions}))
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_bounds_positions_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, bounds_positions) }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DissolvedUvRequest {
    points: [[f64; 3]; 6],
    left: [[f32; 2]; 4],
    right: [[f32; 2]; 4],
}

fn dissolved_uv(input: &[u8]) -> Result<serde_json::Value, String> {
    let req: DissolvedUvRequest = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let uv = crate::quad_ring::dissolved_quad_uvs(req.points.map(Vec3::from_array), req.left, req.right)
        .ok_or("Dissolve would remove a UV seam or change the chart")?;
    Ok(serde_json::json!({"uv": uv}))
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_dissolved_uv_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, dissolved_uv) }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SmartPassRequest {
    points: Vec<[f64; 3]>,
    faces: Vec<Vec<usize>>,
    face: usize,
    reach_mm: f64,
}

fn smart_pass_json(input: &[u8]) -> Result<serde_json::Value, String> {
    let req: SmartPassRequest = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if req.points.len() > MAX_ELEMENTS || req.faces.len() > MAX_ELEMENTS {
        return Err("Smart Extrude exceeds the inspected mesh limit".into());
    }
    let mut mesh = PolyMesh::new();
    mesh.verts = req.points.into_iter().map(Vec3::from_array).collect();
    for row in req.faces {
        mesh.add_face(smallvec::SmallVec::<[usize; 4]>::from_vec(row), 0, None);
    }
    let (target, twist) = smart_pass(&mesh, req.face, req.reach_mm)?;
    Ok(serde_json::json!({"target": target, "twist": twist}))
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_smart_pass_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, smart_pass_json) }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TaperRequest {
    points: Vec<[f64; 3]>,
    axis: char,
    factor: f64,
}

fn taper_positions(input: &[u8]) -> Result<serde_json::Value, String> {
    let req: TaperRequest = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if !(1..=MAX_ELEMENTS).contains(&req.points.len()) {
        return Err("Invalid taper point count".into());
    }
    let mut mesh = PolyMesh::new();
    mesh.verts = req.points.into_iter().map(Vec3::from_array).collect();
    let moved = crate::deform::taper_with_limits(&mesh, req.axis, req.factor, (0.8,1.2))?;
    let positions: Vec<_> = moved.into_iter().map(Vec3::to_f32_array).collect();
    Ok(serde_json::json!({"positions": positions}))
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_taper_positions_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, taper_positions) }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SegmentRequest {
    source: crate::studio_edge_split::Source,
    path: [[f64; 3]; 2],
}

fn curve_segment(input: &[u8]) -> Result<serde_json::Value, String> {
    let req: SegmentRequest = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let mesh = req.source.checked_mesh()?;
    check_mesh(&mesh)?;
    let [start, end] = req.path.map(Vec3::from_array);
    if end.x <= start.x { return Err("Choose a path toward +X".into()); }
    let (scale, yaw, shift) = mesh.x_segment_transform(start, end)?;
    Ok(serde_json::json!({"scale":scale, "yaw":yaw, "shift":shift.to_array()}))
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_curve_segment_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, curve_segment) }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LaplacianBoxRequest {
    source: crate::studio_edge_split::Source,
    strength: f64,
}

fn laplacian_box(input: &[u8]) -> Result<serde_json::Value, String> {
    let req: LaplacianBoxRequest = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let mesh = req.source.checked_mesh()?;
    check_mesh(&mesh)?;
    crate::box_grid::BoxMotion::check_smoothing_area(mesh.aabb().size())?;
    let (scale, shift) = crate::box_grid::laplacian_box_transform(&mesh, req.strength)?;
    Ok(serde_json::json!({"scale":scale.to_array(), "shift":shift.to_array()}))
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_laplacian_box_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, laplacian_box) }
}

// Catmull-Clark control mesh only. The caller follows direct children
// in parent corner order and carries directed face-varying channels.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ControlCage {
    source: crate::studio_edge_split::Source,
    level: usize,
}

fn subdivided_cage(input: &[u8]) -> Result<serde_json::Value, String> {
    let cage: ControlCage = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if !(1..=2).contains(&cage.level)
        || cage.source.points.len() != 8
        || cage.source.faces.len() != 6
        || cage.source.faces.iter().any(|f| f.points.len() != 4)
    {
        return Err("Subdivision expects six original quads and level 1 or 2".into());
    }
    let source = cage.source.checked_mesh()?;
    check_mesh(&source)?;
    check_convex_faces(&source, false)?;
    let result = ops::subsurf_catmull_clark(&source, cage.level, 1);
    check_mesh(&result)?;
    quad_result(&result)
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_incoming_sheet_v1() -> u32 { 1 }

fn linear_quads(input: &[u8]) -> Result<serde_json::Value, String> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct BoxLayout {
        oriented: bool,
        readback: Option<SelectionMesh>,
        creased: Option<(u8, SelectionMesh)>,
    }
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Packing {
        parents: Vec<[[f64; 3]; 4]>,
        exact: Vec<[f64; 3]>,
        actual: Vec<[f32; 3]>,
        sizes: Vec<usize>,
        indices: Vec<[usize; 16]>,
        generated: Vec<[[f64; 3]; 16]>,
        donors: Vec<[[f64; 3]; 4]>,
        independent: Vec<bool>,
        triangles: Vec<[usize; 3]>,
    }
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Request {
        #[serde(default)]
        points: Vec<[f64; 3]>,
        #[serde(default)]
        faces: Vec<[usize; 4]>,
        #[serde(default)]
        charts: Vec<[[f32; 2]; 4]>,
        #[serde(default)]
        colors: Vec<[[f32; 4]; 4]>,
        #[serde(default)]
        sides: Vec<[u32; 4]>,
        #[serde(default)]
        recover: Vec<[[u32; 4]; 4]>,
        packing: Option<Packing>,
        box_layout: Option<BoxLayout>,
        #[serde(default)]
        open_sheet: bool,
        #[serde(default)]
        sheet_sides: bool,
        #[serde(default)]
        incoming_box: bool,
        #[serde(default)]
        chart_positions: Vec<[[f64; 3]; 4]>,
    }
    let req: Request = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if req.sheet_sides && req.sides.is_empty() {
        return Err("Missing outgoing sheet sides".into());
    }
    if !req.chart_positions.is_empty() && (req.chart_positions.len() != req.charts.len()
        || !req.colors.is_empty() || !req.sides.is_empty() || !req.recover.is_empty()
        || req.packing.is_some()) {
        return Err("Expected one position loop per sheet chart".into());
    }
    if let Some(layout) = req.box_layout {
        if req.packing.is_some() || req.open_sheet || !req.charts.is_empty() || !req.colors.is_empty()
            || !req.sides.is_empty() || !req.recover.is_empty()
            || !matches!((req.points.len(), req.faces.len()), (8,6) | (26,24)) {
            return Err("Expected one box refinement source".into());
        }
        let mut mesh = PolyMesh::new();
        mesh.verts = req.points.into_iter().map(Vec3::from_array).collect();
        for row in req.faces {
            if row.iter().any(|&v| v >= mesh.verts.len()) { return Err("Invalid box corner".into()); }
            mesh.add_face(row, 0, None);
        }
        if mesh.faces.len() == 6 { crate::box_grid::box_panels(&mesh)?; }
        if let Some((level, placed)) = layout.creased {
            if placed.points.len() > 98 || placed.faces.len() > 96
                || placed.faces.iter().any(|q| q.len() != 4) {
                return Err("Invalid creased box readback size".into());
            }
            crate::quad_refine::check_creased_levels(&mesh, &placed.into_mesh(), level, 6)?;
        }
        let (refined, plan) = crate::quad_refine::incoming_layout(&mesh, 6, layout.oriented)?;
        if let Some(readback) = layout.readback {
            if readback.points.len() != plan.stored.len() || readback.faces.len() != plan.faces.len()
                || readback.faces.iter().any(|q| q.len() != 4) {
                return Err("Invalid box readback size".into());
            }
            plan.check_readback(&readback.into_mesh())?;
        }
        let mut reply = quad_result(&refined)?;
        reply["layout"] = serde_json::json!({
            "retained": plan.retained, "parents": plan.parents, "donors": plan.donors,
            "points": plan.stored, "faces": plan.faces,
        });
        return Ok(reply);
    }
    if req.open_sheet && (req.faces.is_empty() || req.packing.is_some()
        || !req.charts.is_empty() || !req.colors.is_empty() || !req.sides.is_empty()
        || !req.recover.is_empty()) {
        return Err("Expected sheet geometry alone".into());
    }
    if let Some(p) = req.packing {
        let n = p.parents.len();
        if n == 0 || n > 5000 || p.indices.len() != n || p.exact.len() > 20000 || p.generated.len() != n
            || p.donors.len() != n || p.independent.len() != n || p.triangles.len() != n * 8
            || !req.points.is_empty() || !req.faces.is_empty() || !req.charts.is_empty()
            || !req.colors.is_empty() || !req.sides.is_empty() || !req.recover.is_empty()
        {
            return Err("Expected one complete refinement record per parent".into());
        }
        crate::quad_refine::check_packed_positions(&p.exact, &p.actual, &p.sizes)?;
        let mut report = Vec::new();
        let mut normals = Vec::with_capacity(n * 16);
        let mut positions = Vec::with_capacity(n * 16);
        for i in 0..n {
            let donor = p.donors[i].map(Vec3::from_array);
            if p.indices[i].iter().any(|&v| v >= p.exact.len()) {
                return Err("Invalid refinement index".into());
            }
            let exact = p.indices[i].map(|v| Vec3::from_array(p.exact[v]));
            let generated = p.generated[i].map(Vec3::from_array);
            let (checked, rounding) = crate::quad_refine::sheet_corner_normals(
                p.parents[i].map(Vec3::from_array), &crate::quad_refine::anchor_samples(exact),
                &crate::quad_refine::anchor_samples(generated), &donor, p.independent[i],
            )?;
            if let Some(stats) = rounding {
                report.push(serde_json::json!({"face":i,"maxDistanceM":stats.max_distance,
                    "boundAtMaxM":stats.bound_at_max,"maxNormalDelta":stats.max_normal_delta}));
            }
            positions.extend(exact.map(|v| v.to_f32_array()));
            // Each verified child has one flat or donor normal at all four corners.
            normals.extend(checked);
        }
        crate::quad_refine::check_corner_winding(&positions, &normals, &p.triangles, true)?;
        return Ok(serde_json::json!({"rounding":report,"normals":normals}));
    }
    if !req.sides.is_empty() || !req.recover.is_empty() {
        if !req.points.is_empty() || !req.faces.is_empty() || !req.charts.is_empty()
            || !req.colors.is_empty() || req.sides.len().max(req.recover.len()) > 5000
            || (!req.sides.is_empty() && !req.recover.is_empty())
            || req.sides.iter().flatten().chain(req.recover.iter().flatten().flatten()).any(|&v| v > 3)
        {
            return Err("Expected bounded directed quad flags alone".into());
        }
        // Linear face division introduces hard spokes without a seam bit.
        if !req.recover.is_empty() {
            let sides: Vec<_> = req.recover.into_iter()
                .map(|q| crate::quad_refine::recover_quad_sides(if req.incoming_box { q.map(crate::quad_refine::anchor_first) } else { q }, 1)
                    .ok_or("A subdivision half or internal edge changed"))
                .collect::<Result<_, _>>()?;
            return Ok(serde_json::json!({ "sides": sides }));
        }
        let sides: Vec<_> = req.sides.into_iter()
            .map(|q| {
                let v = crate::quad_refine::quad_sides(q, 1);
                if req.sheet_sides || req.incoming_box { v.map(crate::quad_refine::incoming_first) } else { v }
            }).collect();
        return Ok(serde_json::json!({ "sides": sides }));
    }
    if !req.colors.is_empty() {
        if !req.points.is_empty() || !req.faces.is_empty() || !req.charts.is_empty()
            || req.colors.len() > 5000
            || req.colors.iter().flatten().flatten().any(|x| !(0.0..=1.0).contains(x))
        {
            return Err("Expected bounded RGBA charts alone".into());
        }
        let colors: Vec<_> = req.colors.into_iter().map(crate::quad_refine::quad_charts)
            .map(|v| if req.incoming_box { v.map(crate::quad_refine::incoming_first) } else { v }).collect();
        return Ok(serde_json::json!({ "colors": colors }));
    }
    if !req.charts.is_empty() {
        if !req.points.is_empty() || !req.faces.is_empty() || req.charts.len() > 5000
            || req.charts.iter().flatten().flatten().any(|x| !x.is_finite())
        {
            return Err("Expected finite quad charts alone".into());
        }
        let charts: Vec<_> = if req.chart_positions.is_empty() {
            req.charts.into_iter().map(crate::quad_refine::quad_charts)
                .map(|v| if req.incoming_box { v.map(crate::quad_refine::incoming_first) } else { v }).collect()
        } else {
            req.chart_positions.into_iter().zip(req.charts)
                .map(|(p, uv)| crate::quad_refine::sheet_charts(p.map(Vec3::from_array), uv)
                    .map(|rows| rows.map(crate::quad_refine::incoming_first)))
                .collect::<Result<_, _>>()?
        };
        return Ok(serde_json::json!({ "charts": charts }));
    }
    if req.faces.is_empty() || req.faces.len() > 5000 || req.points.len() > 20000 {
        return Err("Expected bounded quad input".into());
    }
    let mut mesh = PolyMesh::new();
    for [x, y, z] in req.points {
        mesh.add_vert(Vec3::new(x, y, z));
    }
    for q in req.faces {
        mesh.add_face(q, 0, None);
    }
    let out = if req.open_sheet {
        mesh.subdivide_sheet_incoming(1)?
    } else {
        mesh.subdivide_quads(1)?
    };
    if out.verts.len() > 20000 {
        return Err("Quad refinement exceeds the point budget".into());
    }
    quad_result(&out)
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_linear_quads_v1() -> u32 {
    1
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_linear_quads_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, linear_quads) }
}

fn quad_result(result: &PolyMesh) -> Result<serde_json::Value, String> {
    let points: Vec<_> = result.verts.iter().map(|p| p.to_array()).collect();
    let mut faces = Vec::with_capacity(result.faces.len());
    let mut normals = Vec::with_capacity(result.faces.len());
    for (i, face) in result.faces.iter().enumerate() {
        let n = result.face_normal(i);
        if face.verts.len() != 4 || !n.is_finite() || n.len_sq() < 0.99 {
            return Err("Invalid quadrilateral output face".into());
        }
        faces.push(face.verts.to_vec());
        normals.push(n.to_array());
    }
    Ok(serde_json::json!({ "points": points, "faces": faces, "normals": normals }))
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_subdivision_v1() -> u32 {
    1
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_subdivision_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, subdivided_cage) }
}

// Recompute the worker's default shading from the saved coordinates. This
// operand never carries authored normals, edge marks or shading overrides.
fn derived_normals(input: &[u8]) -> Result<serde_json::Value, String> {
    let source: crate::studio_edge_split::Source =
        serde_json::from_slice(input).map_err(|e| e.to_string())?;
    // A collapsed edge turns both adjacent quads into triangles.
    if source.points.len() > 32 || source.faces.iter().any(|f| !(3..=4).contains(&f.points.len())) {
        return Err("Expected a small triangle or quad shell".into());
    }
    let mesh = source.checked_mesh()?;
    let normals: Vec<_> = mesh.compute_corner_normals().into_iter().flatten()
        .map(|v| v.to_array()).collect();
    Ok(serde_json::json!({ "normals": normals }))
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_derived_normals_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, derived_normals) }
}

fn quad_join(input: &[u8]) -> Result<serde_json::Value, String> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Request {
        source: crate::studio_edge_split::Source,
        faces: [usize; 2],
        angle: f64,
    }
    let req: Request = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let mut mesh = req.source.checked_mesh()?;
    for (face, row) in mesh.faces.iter_mut().zip(req.source.faces) {
        face.uvs = row.uv0;
        face.mat_id = row.slot as u16;
        face.add_tag(row.role.as_str());
    }
    let plan = crate::spatial::two_cell_join(&mesh, req.faces, req.angle)?;
    Ok(serde_json::json!({ "points": plan.vertices, "corners": plan.corners }))
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_quad_join_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, quad_join) }
}

fn loop_move(input: &[u8]) -> Result<serde_json::Value, String> {
    use crate::quad_ring::{LoopMotion, packed_loop_move};
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Request {
        source: crate::studio_edge_split::Source,
        edges: Vec<[usize; 2]>,
        axis: usize,
        operation: String,
        factor: f64,
    }
    let req: Request = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let mesh = req.source.checked_mesh()?;
    let motion = match req.operation.as_str() {
        "EdgeSlide" => LoopMotion::Slide(req.factor),
        "SpaceEdgeLoopsEvenly" => LoopMotion::Even(req.factor),
        _ => return Err("Unknown loop motion".into()),
    };
    let (ids, offset, points) = packed_loop_move(&mesh, &req.edges, req.axis, motion, 6)?;
    Ok(serde_json::json!({ "ids": ids, "offset": offset.to_array(), "points":points }))
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_loop_move_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, loop_move) }
}

fn vertex_slide(input: &[u8]) -> Result<serde_json::Value, String> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Request {
        source: crate::studio_edge_split::Source,
        edge: [usize; 2],
        factor: f64,
    }
    let req: Request = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let mesh = req.source.checked_mesh()?;
    let position = mesh.directed_slide(req.edge, req.factor)?;
    Ok(serde_json::json!({ "position": position.to_array() }))
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_vertex_slide_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, vertex_slide) }
}

fn face_fit(input: &[u8]) -> Result<serde_json::Value, String> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Request {
        source: crate::studio_edge_split::Source,
        face: usize,
        operation: String,
        factor: f64,
    }
    let req: Request = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let mesh = req.source.checked_mesh()?;
    let positions = match req.operation.as_str() {
        "Flatten" => mesh.flatten_face_positions(req.face, req.factor)?,
        "Circularize" => mesh.circularize_face_positions(req.face, req.factor)?,
        _ => return Err("Unknown face fit".into()),
    };
    let positions: Vec<_> = positions.into_iter().map(|p| p.to_array()).collect();
    Ok(serde_json::json!({ "positions": positions }))
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_face_fit_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, face_fit) }
}

fn scale_face(input: &[u8]) -> Result<serde_json::Value, String> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Request {
        source: crate::studio_edge_split::Source,
        face: usize,
        factor: f64,
        axis: usize,
    }
    let req: Request = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if !(0.01..=10.).contains(&req.factor) || req.factor == 1. || req.axis >= 3 {
        return Err("Expected one axis and a nontrivial face scale".into());
    }
    let mesh = req.source.checked_mesh()?;
    let face = mesh.faces.get(req.face).ok_or("Unknown face")?;
    let pivot = mesh.face_centroid(req.face);
    let mut selected = PolyMesh::new();
    selected.verts = face.verts.iter().map(|&i| mesh.verts[i]).collect();
    let mut factors = [1.; 3];
    factors[req.axis] = req.factor;
    selected.translate(-pivot);
    selected.scale(Vec3::new(factors[0], factors[1], factors[2]));
    selected.translate(pivot);
    let positions: Vec<_> = selected.verts.iter().map(|v| v.to_array()).collect();
    Ok(serde_json::json!({ "positions": positions, "center": pivot.to_array() }))
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_scale_face_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, scale_face) }
}

fn planar_face_selection(input: &[u8]) -> Result<serde_json::Value, String> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Request {
        source: crate::studio_edge_split::Source,
        face: usize,
        factor: f64,
    }
    let req: Request = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let mesh = req.source.checked_mesh()?;
    let positions: Vec<_> = mesh.planar_face_positions(req.face, req.factor)?
        .into_iter().map(|p| p.to_array()).collect();
    Ok(serde_json::json!({ "positions": positions }))
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_planar_face_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, planar_face_selection) }
}

fn symmetry_selection(input: &[u8]) -> Result<serde_json::Value, String> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Request {
        source: crate::studio_edge_split::Source,
        vertices: Vec<usize>,
        axis: char,
        #[serde(default)]
        relative: bool,
        threshold: f64,
        factor: f64,
    }
    let req: Request = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if req.vertices.len() > 32 {
        return Err("Select up to 16 inspected opposite pairs".into());
    }
    let mesh = req.source.checked_mesh()?;
    let threshold = if req.relative {
        if req.axis != 'X' || req.factor != 0.5 {
            return Err("Select X and midpoint factor with a relative threshold".into());
        }
        mesh.pair_threshold(&req.vertices, req.threshold)?
    } else {
        req.threshold
    };
    let positions: Vec<_> = mesh.symmetric_positions(&req.vertices, req.axis, threshold, req.factor)?
        .into_iter().map(|p| p.to_array()).collect();
    let mut reply = serde_json::json!({ "positions": positions });
    if req.relative {
        reply["thresholdM"] = serde_json::json!(threshold);
    }
    Ok(reply)
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_symmetry_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, symmetry_selection) }
}

fn smooth_selection(input: &[u8]) -> Result<serde_json::Value, String> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Request {
        source: crate::studio_edge_split::Source,
        vertices: Vec<usize>,
        factor: f64,
    }
    let req: Request = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if req.vertices.is_empty() || req.vertices.len() > MAX_ELEMENTS || req.factor.abs() > 1. {
        return Err("Invalid smooth selection or factor".into());
    }
    let mesh = req.source.checked_mesh()?;
    let positions: Vec<_> = mesh.smoothed_positions(&req.vertices, req.factor)?
        .into_iter().map(|p| p.to_array()).collect();
    Ok(serde_json::json!({ "positions": positions }))
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_smooth_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, smooth_selection) }
}

#[derive(serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SelectionMesh {
    points: Vec<[f64; 3]>,
    faces: Vec<Vec<usize>>,
}

impl SelectionMesh {
    fn into_mesh(self) -> PolyMesh {
        let mut mesh = PolyMesh::new();
        mesh.verts = self.points.into_iter().map(Vec3::from_array).collect();
        for row in self.faces {
            mesh.add_face(row, 0, None);
        }
        mesh
    }
}

#[derive(Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
enum TransferRequest {
    DecimalTranslation { source: [(bool, Vec<u8>, i32); 6], shift: [(bool, Vec<u8>, i32); 3] },
    DecimalPoints { points: Vec<[f64; 3]> },
    BoundsMask { points: Vec<[f64; 3]>, region: [[f64; 3]; 2], offset: [f64; 3] },
    PointFrame { points: Vec<[f64; 3]>, origin: [f64; 3], placement: [[f64; 3]; 3], mode: String },
    StoredDelta { points: Vec<[f64; 3]>, targets: Vec<[f64; 3]> },
    MeasuredOffsets { points: Vec<[f64; 3]>, shifts: Vec<(usize, [f64; 3])> },
    InspectionRegions { points: Vec<[f64; 3]>, regions: Vec<[[f64; 3]; 2]> },
    ResizePaths {
        points: Vec<[f64; 3]>, origin: [f64; 3], placement: [[f64; 3]; 3],
        anchor: [f64; 3], scale: [f64; 3], offset: [f64; 3],
    },
    LandmarkPaths {
        moves: Vec<[[f64; 3]; 2]>, cuts: Vec<[[f64; 3]; 3]>,
        origin: [f64; 3], placement: [[f64; 3]; 3],
    },
    PlacedLandmarks {
        mesh: SelectionMesh, shifts: Vec<(usize, [f64; 3])>, origin: [f64; 3],
        placement: [[f64; 3]; 3], strength: f64, millimetres: bool,
    },
    LandmarkStrip {
        mesh: SelectionMesh, moves: Vec<[[f64; 3]; 2]>, cuts: Vec<[[f64; 3]; 3]>,
        reference: Option<[[f64; 3]; 2]>, strength: [f64; 2],
    },
    CapCollapse {
        mesh: SelectionMesh, seed: [usize; 2],
        proof: Option<(SelectionMesh, Vec<Option<usize>>)>,
    },
    RingStrip {
        mesh: SelectionMesh, seed: [usize; 2], selected: Option<Vec<[usize; 2]>>,
    },
    CenteredRing {
        before: SelectionMesh, after: SelectionMesh, uv: Vec<Vec<[f32; 2]>>, seed: [usize; 2],
        points: Vec<usize>, edges: Vec<[usize; 2]>, faces: Vec<usize>,
    },
    Division {
        before: SelectionMesh, after: SelectionMesh, operand: crate::studio_edge_split::Source,
        split: Vec<[usize; 2]>, cuts: usize, points: Vec<usize>, edges: Vec<[usize; 2]>, faces: Vec<usize>,
    },
    Labels {
        count: usize,
        retained: Vec<(usize, usize)>,
        previous: Option<Vec<u64>>,
        next: Option<u64>,
    },
    Refined {
        #[serde(default)]
        incoming: bool,
        #[serde(default)]
        inverse: bool,
        counts: [usize; 2],
        before: Vec<[usize; 4]>,
        after: Vec<[usize; 4]>,
        vertices: Vec<(usize, usize)>,
        points: Vec<usize>,
        edges: Vec<[usize; 2]>,
        faces: Vec<usize>,
    },
    QuadRefill {
        walls:Vec<[usize;4]>, slot:usize, selected:Vec<[usize;2]>, rails:bool,
        border:[[usize;2];4], corners:[[usize;2];4], inspected:[usize;4], generated:[usize;4],
        donor:[usize;4], marks:Option<(Vec<[u32;4]>,[u32;4],[u32;4])>
    },
    QuadOpening { mesh:SelectionMesh, edges:Vec<[usize;2]>, rails:bool, rectangular:bool },
    ClosedSurface { mesh:SelectionMesh },
    SplitPanel { count:usize, before:Vec<Vec<usize>>, face:usize, pair:[[usize;3];2] },
    RecoverSplit { points: Vec<[f64;3]>, pair: [[usize;3];2] },
    PanelLineage {
        count: usize, before: Vec<Vec<usize>>, after: Vec<Vec<usize>>, donors: Vec<Vec<usize>>,
        children: Option<Vec<Vec<usize>>>, samples: Option<Vec<[f64;2]>>, flags: Option<Vec<u32>>,
        islands: Option<[Vec<(usize,f64)>;2]>,
        #[serde(default)] points: Vec<usize>,
        #[serde(default)] edges: Vec<[usize;2]>,
        #[serde(default)] faces: Vec<usize>,
    },
    Picks {
        #[serde(default)]
        station: Option<(usize, [usize; 2])>,
        #[serde(default)]
        region: Option<Vec<usize>>,
        counts: [usize; 2],
        before: Vec<Vec<usize>>,
        after: Vec<Vec<usize>>,
        vertices: Vec<(usize, usize)>,
        polygons: Vec<(usize, usize)>,
        points: Vec<usize>,
        edges: Vec<[usize; 2]>,
        faces: Vec<usize>,
    },
}

fn carry_components(input: &[u8]) -> Result<serde_json::Value, String> {
    use crate::boundary::ComponentRemap;
    use serde_json::json;
    match serde_json::from_slice(input).map_err(|e| e.to_string())? {
        TransferRequest::DecimalTranslation { source, shift } => {
            use crate::spatial::DecimalCoordinate;
            let number = |(negative, digits, exponent)| DecimalCoordinate(negative, digits, exponent);
            let source = source.map(number);
            let zero = DecimalCoordinate(false, vec![0], 0);
            for input in &source {
                input.translated(&zero, 28, 3)?;
            }
            let offsets = source[3..].iter().zip(shift.map(number))
                .map(|(value, delta)| value.translated(&delta, 28, 3))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(json!({"offsets":offsets}))
        }
        TransferRequest::DecimalPoints { points } => {
            if points.len() > MAX_ELEMENTS {
                return Err("Point stream exceeds the mesh budget".into());
            }
            let packed = points.into_iter().map(|p|
                crate::quad_ring::decimal_position(crate::math::Vec3::from_array(p), 6)
            ).collect::<Result<Vec<_>, _>>()?;
            Ok(json!({"points":packed}))
        }
        TransferRequest::BoundsMask { points, region, offset } => {
            if points.len() > MAX_ELEMENTS {
                return Err("Mask exceeds the mesh budget".into());
            }
            let mut mesh = PolyMesh::new();
            mesh.verts = points.into_iter().map(Vec3::from_array).collect();
            let (mask, shift) = crate::quad_ring::bounds_mask(
                &mesh, region.map(Vec3::from_array), Vec3::from_array(offset), 1e-6)?;
            Ok(json!({"mask":mask, "shift":shift.to_array()}))
        }
        TransferRequest::PointFrame { points, origin, placement, mode } => {
            if !(1..=MAX_ELEMENTS).contains(&points.len()) {
                return Err("Invalid frame point count".into());
            }
            let frame = crate::quad_ring::PointFrame::new(Vec3::from_array(origin), placement)?;
            let mut output = Vec::with_capacity(points.len());
            for p in points.into_iter().map(Vec3::from_array) {
                let v = match mode.as_str() {
                    "place" => frame.placed_point(p),
                    "local" => frame.local_point(p),
                    "localMm" => frame.local_vector(p) / 1000.,
                    _ => return Err("Invalid point frame direction".into()),
                };
                if !v.is_finite() {
                    return Err("Nonfinite point frame result".into());
                }
                output.push(v.to_array());
            }
            Ok(json!({"points":output}))
        }
        TransferRequest::StoredDelta { points, targets } => {
            if points.len() != targets.len() || points.len() > MAX_ELEMENTS {
                return Err("Invalid stored target count".into());
            }
            let mut rows = Vec::with_capacity(points.len());
            for (p, t) in points.into_iter().zip(targets) {
                rows.push(crate::quad_ring::stored_displacement(
                    Vec3::from_array(p), Vec3::from_array(t), 6, 1e-6)?.to_array());
            }
            Ok(json!({"delta":rows}))
        }
        TransferRequest::MeasuredOffsets { points, shifts } => {
            if points.len() > MAX_ELEMENTS || shifts.len() > 256 {
                return Err("Measured offsets exceed the mesh budget".into());
            }
            let mut mesh = PolyMesh::new();
            mesh.verts = points.into_iter().map(Vec3::from_array).collect();
            let mut delta = std::collections::HashMap::new();
            let shifts: Vec<_> = shifts.into_iter().map(|(i, v)| {
                let d = Vec3::from_array(v);
                delta.insert(i, (d * 1000.).to_array());
                (i, d)
            }).collect();
            let local = crate::quad_ring::measured_offsets(&mesh, &shifts, 6)?;
            let rows: Vec<_> = local.into_iter().map(|(i, d)| (i, d.to_array(), delta[&i])).collect();
            Ok(json!({"offsets":rows}))
        }
        TransferRequest::InspectionRegions { points, regions } => {
            if points.len() > MAX_ELEMENTS || regions.len() > MAX_ELEMENTS {
                return Err("Inspection regions exceed the mesh budget".into());
            }
            let mut mesh = PolyMesh::new();
            mesh.verts = points.into_iter().map(|p| Vec3::from_array(p) * 1000.).collect();
            let mut boxes = Vec::with_capacity(regions.len());
            for region in regions {
                boxes.push(crate::quad_ring::inspection_region(
                    &mesh, region.map(Vec3::from_array), 1., 0.01)?);
            }
            Ok(json!({"boxes":boxes}))
        }
        TransferRequest::ResizePaths { points, origin, placement, anchor, scale, offset } => {
            if points.len() > MAX_ELEMENTS {
                return Err("Resize paths exceed the mesh budget".into());
            }
            let frame = crate::quad_ring::PointFrame::new(Vec3::from_array(origin), placement)?;
            let stride = (points.len() / 64).max(1);
            let mut mesh = PolyMesh::new();
            mesh.verts = points.into_iter().map(Vec3::from_array).collect();
            let paths = crate::quad_ring::resize_paths(&mesh, &frame, Vec3::from_array(anchor),
                Vec3::from_array(scale), Vec3::from_array(offset), stride)?;
            let rows: Vec<_> = paths.into_iter().map(|r| r.map(Vec3::to_array)).collect();
            Ok(json!({"paths":rows}))
        }
        TransferRequest::LandmarkPaths { moves, cuts, origin, placement } => {
            if moves.len() > 256 || cuts.len() > 128 {
                return Err("Landmark paths exceed the mesh budget".into());
            }
            let frame = crate::quad_ring::PointFrame::new(Vec3::from_array(origin), placement)?;
            let moves: Vec<_> = moves.into_iter().map(|r| r.map(Vec3::from_array)).collect();
            let cuts: Vec<_> = cuts.into_iter().map(|r| r.map(Vec3::from_array)).collect();
            let rows: Vec<_> = frame.landmark_paths(&moves, &cuts)?.into_iter()
                .map(|r| r.map(Vec3::to_array)).collect();
            Ok(json!({"paths":rows}))
        }
        TransferRequest::PlacedLandmarks { mesh, shifts, origin, placement, strength, millimetres } => {
            use crate::math::Vec3;
            if mesh.points.len() > MAX_ELEMENTS || mesh.faces.len() > MAX_ELEMENTS || shifts.len() > 256 {
                return Err("Placed movement exceeds the mesh budget".into());
            }
            let divisor = if millimetres { 1000. } else { 1. };
            let shifts: Vec<_> = shifts.into_iter()
                .map(|(i, v)| (i, Vec3::from_array(v) / divisor)).collect();
            let (draft, local) = crate::quad_ring::placed_landmarks(
                &mesh.into_mesh(), &shifts, Vec3::from_array(origin), placement,
                strength, 1e-5, 0.00005)?;
            let points: Vec<_> = draft.points.into_iter().map(Vec3::to_array).collect();
            let moves: Vec<_> = local.into_iter().map(|r| r.map(Vec3::to_array)).collect();
            Ok(json!({"points":points, "moves":moves}))
        }
        TransferRequest::LandmarkStrip { mesh, moves, cuts, reference, strength } => {
            use crate::math::Vec3;
            if mesh.points.len() + cuts.len() > MAX_ELEMENTS || mesh.faces.len() > MAX_ELEMENTS
                || moves.len() > mesh.points.len() {
                return Err("Strip exceeds the mesh budget".into());
            }
            let moves: Vec<_> = moves.into_iter().map(|r| r.map(Vec3::from_array)).collect();
            let cuts: Vec<_> = cuts.into_iter().map(|r| r.map(Vec3::from_array)).collect();
            let draft = crate::quad_ring::landmark_strip(&mesh.into_mesh(), &moves, &cuts,
                reference.map(|r| r.map(Vec3::from_array)), strength, 0.00005)?;
            let points: Vec<_> = draft.points.into_iter().map(|p| p.to_array()).collect();
            Ok(json!({"points":points, "faces":draft.faces, "moved":draft.moved}))
        }
        TransferRequest::CapCollapse { mesh, seed, proof } => {
            if mesh.points.len() > MAX_ELEMENTS || mesh.faces.len() > MAX_ELEMENTS {
                return Err("Band exceeds the mesh budget".into());
            }
            let index = crate::quad_ring::QuadRingIndex::new(mesh.into_mesh())?;
            if let Some((result, retained)) = proof {
                if result.points.len() > MAX_ELEMENTS || result.faces.len() > MAX_ELEMENTS {
                    return Err("Collapse result exceeds the mesh budget".into());
                }
                index.check_cap_collapse(seed, 12, 1e-6, &result.into_mesh(), &retained, 2e-6)?;
                return Ok(json!({"verified":true}));
            }
            let plan = index.cap_collapse(seed, 12, 1e-6)?;
            let path: Vec<_> = plan.midpoints.into_iter().map(Vec3::to_array).collect();
            Ok(json!({"cap":plan.cap,"support":plan.support,"path":path,
                      "deltaMm":(plan.displacement * 1000.).to_array()}))
        }
        TransferRequest::RingStrip { mesh, seed, selected } => {
            if mesh.points.len() > MAX_ELEMENTS || mesh.faces.len() > MAX_ELEMENTS {
                return Err("Ring operand exceeds the mesh budget".into());
            }
            let index = crate::quad_ring::QuadRingIndex::new(mesh.into_mesh())?;
            Ok(json!({"rails":index.strip(seed, 128, selected.as_deref())?}))
        }
        TransferRequest::CenteredRing { before, after, uv, seed, points, edges, faces } => {
            if before.points.len() > MAX_ELEMENTS || after.points.len() > MAX_ELEMENTS
                || before.faces.len() > MAX_ELEMENTS || after.faces.len() > MAX_ELEMENTS
                || uv.len() != before.faces.len()
                || uv.iter().zip(&before.faces).any(|(row,q)| row.len() != q.len()
                    || row.iter().flatten().any(|v| !v.is_finite()))
            {
                return Err("Invalid ring operand or chart".into());
            }
            let mut source = before.into_mesh();
            for (f, chart) in source.faces.iter_mut().zip(uv) {
                f.uvs = chart;
            }
            let plan = crate::quad_ring::centered_ring(&source, &after.into_mesh(), seed, &points, &edges, &faces)?;
            let retained: Vec<_> = plan.retained.iter().enumerate().map(|(i,&j)| (j,i)).collect();
            Ok(json!({"retained":retained, "intact":plan.intact, "uv":plan.uvs, "expanded":plan.expanded,
                      "selection":{"points":plan.points, "edges":plan.edges, "faces":plan.faces}}))
        }
        TransferRequest::Division { before, after, operand, split, cuts, points, edges, faces } => {
            if after.points.len() > MAX_ELEMENTS || before.points.len() > MAX_ELEMENTS
                || before.faces.len() > MAX_ELEMENTS || after.faces.len() != before.faces.len()
                || operand.faces.len() != before.faces.len()
                || operand.faces.iter().zip(&before.faces).any(|(f,q)| f.points != *q)
                || operand.points.len() != before.points.len()
                || operand.points.iter().zip(&before.points).any(|(&[x,y,z], p)| [x,z,-y].map(f64::from) != *p)
            {
                return Err("Edge division requires the original ordered operand".into());
            }
            check_convex_faces(&operand.checked_mesh()?, true)?;
            let mut source = before.into_mesh();
            for (f, chart) in source.faces.iter_mut().zip(operand.faces) {
                f.uvs = chart.uv0;
            }
            let target = after.into_mesh();
            let plan = crate::edge_split::division_readback_at(&source, &target, &split, cuts, &edges, Some(6))?;
            let retained: Vec<_> = plan.retained.iter().enumerate().map(|(i,&j)| (j,i)).collect();
            let map = ComponentRemap::new(source.verts.len(), target.verts.len(), &retained)?;
            if faces.iter().any(|&i| i >= source.faces.len()) {
                return Err("Unknown selected face".into());
            }
            let donors: Vec<_> = plan.corners.iter().flatten().map(|r| r.0).collect();
            let steps: Vec<_> = plan.corners.iter().flatten().map(|r| r.1).collect();
            Ok(json!({"retained":retained, "inserted":plan.inserted, "cornerDonors":donors,
                      "steps":steps, "uv":plan.uvs, "selection":{"points":map.picks(&points)?, "edges":plan.selected, "faces":faces}}))
        }
        TransferRequest::Labels { count, retained, previous, next } => {
            if count > MAX_ELEMENTS {
                return Err("Component count exceeds the mesh limit".into());
            }
            let (labels, counter) = if let Some(old) = previous {
                ComponentRemap::new(old.len(), count, &retained)?.labels(Some(&old), next)?
            } else {
                let counter = match next {
                    Some(n) => n,
                    None => retained.iter().map(|&(_, i)| i as u64).max()
                        .map_or(Some(0), |i| i.checked_add(1)).ok_or("Identity counter overflow")?,
                };
                ComponentRemap::from_labels(count, &retained, counter)?
            };
            Ok(json!({"ids":labels, "next":counter}))
        }
        TransferRequest::Refined { counts, incoming, inverse, before, mut after, vertices, points, edges, faces } => {
            if counts[1] > MAX_ELEMENTS || after.len() > MAX_ELEMENTS {
                return Err("Selection target exceeds the mesh limit".into());
            }
            let v = ComponentRemap::new(counts[0], counts[1], &vertices)?;
            if incoming {
                for q in &mut after { *q = crate::quad_refine::anchor_first(*q); }
            }
            if inverse {
                if counts[0] != vertices.len() { return Err("Incomplete parent points".into()); }
                let (points, edges, faces) = crate::quad_refine::parent_picks(
                    &before, &after, counts[1], &vertices, &points, &edges, &faces)?;
                return Ok(json!({"points":points, "edges":edges, "faces":faces}));
            }
            let (edges, faces) = v.refined_picks(&before, &after, &edges, &faces)?;
            let points = v.picks(&points)?;
            if points.iter().collect::<std::collections::HashSet<_>>().len() != points.len() {
                return Err("Duplicate source points".into());
            }
            Ok(json!({"points":points, "edges":edges, "faces":faces}))
        }
        TransferRequest::QuadRefill { walls,slot,selected,rails,border,corners,inspected,generated,donor,marks } => {
            if !(5..=31).contains(&walls.len()) {
                return Err("Shell exceeds the rim budget".into());
            }
            let cap = crate::box_grid::QuadRefill { border,corners,inspected,generated,donor };
            let flags = marks.as_ref().map(|(walls,old,new)|(walls.as_slice(),*old,*new));
            let lifted = cap.recover(&walls,slot,&selected,rails,flags)?;
            Ok(json!({"wallCorners":lifted,"points":donor}))
        }
        TransferRequest::QuadOpening { mesh, edges, rails, rectangular } => {
            if mesh.faces.len() > 31 || mesh.points.len() > 34 {
                return Err("Shell exceeds the rim budget".into());
            }
            let plan = crate::box_grid::QuadOpening::inspect(&mesh.into_mesh(), &edges, rails, rectangular)?;
            Ok(json!({"border":plan.border,"wallCorners":plan.corners,"firstWall":plan.first,"cap":plan.cap}))
        }
        TransferRequest::ClosedSurface { mesh } => {
            if mesh.faces.len() > MAX_ELEMENTS || mesh.points.len() > MAX_ELEMENTS {
                return Err("Shell exceeds the mesh budget".into());
            }
            let volume = crate::boundary::closed_fan_volume(&mesh.into_mesh(), 1e-10)?;
            Ok(json!({"volume":volume}))
        }
        TransferRequest::SplitPanel { count, before, face, pair } => {
            if count > MAX_ELEMENTS || before.len() >= MAX_ELEMENTS {
                return Err("Panel split exceeds the mesh limit".into());
            }
            let plan = crate::boundary::split_panel(count, &before, face, pair)?;
            Ok(json!({"polygons":plan.polygons, "sourceFaces":plan.faces, "sourceCorners":plan.corners}))
        }
        TransferRequest::RecoverSplit { points, pair } => {
            let ring = crate::boundary::recover_split_quad(&points, pair, 1e-10, 0.99999)?;
            Ok(json!({"ring":ring}))
        }
        TransferRequest::PanelLineage { count, before, after, donors, children, samples, flags, islands, points, edges, faces } => {
            if count > MAX_ELEMENTS || before.len() > MAX_ELEMENTS || after.len() > MAX_ELEMENTS {
                return Err("Panel rewrite exceeds the mesh limit".into());
            }
            let plan = crate::boundary::PanelLineage::trace(count, &before, &after, &donors)?;
            if let Some([source, target]) = islands {
                plan.check_islands(&source, &target, 1e-6)?;
                return Ok(json!({"verified":true}));
            }
            if let Some(uv) = samples {
                let (sides, removed) = plan.chart(&uv, flags.as_deref())?;
                return Ok(json!({"cornerDonors":plan.corners(), "edgeDonors":sides, "removedEdges":removed}));
            }
            let (points, edges, faces) = plan.picks(&points, &edges, &faces, children.as_deref())?;
            Ok(json!({"selection":{"points":points, "edges":edges, "faces":faces},
                      "retained":plan.retained(), "orderedFaces":plan.stored(),
                      "originalIds":plan.originals(), "cornerDonors":plan.corners()}))
        }
        TransferRequest::Picks { station, region, counts, before, after, vertices, polygons, points, edges, faces } => {
            if counts[1] > MAX_ELEMENTS || after.len() > MAX_ELEMENTS {
                return Err("Selection target exceeds the mesh limit".into());
            }
            let v = ComponentRemap::new(counts[0], counts[1], &vertices)?;
            let p = ComponentRemap::new(before.len(), after.len(), &polygons)?;
            if let Some((mid, span)) = station {
                if region.is_some() || points.contains(&mid) {
                    return Err("Deselect the retired vertex and use a single remap mode".into());
                }
                let (kept, joined) = v.joined_edges(&before, &after, &edges, mid, span)?;
                return Ok(json!({"points":v.picks(&points)?, "faces":p.picks(&faces)?,
                                 "edges":kept, "joined":joined}));
            }
            let (p, kept) = if let Some(ids) = region {
                if ids.len() != 2 {
                    return Err("Select two quads for an inset".into());
                }
                crate::boundary::QuadPatch::from_rows(&before, &ids)?
                    .carry(&before, &after, &v, &p, &edges)?
            } else {
                (p, v.edges(&before, &after, &edges)?)
            };
            Ok(json!({"points":v.picks(&points)?, "faces":p.picks(&faces)?, "edges":kept}))
        }
    }
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_remap_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, carry_components) }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FieldData {
    triangles: Option<Vec<[usize; 3]>>,
    points: Vec<[f64; 3]>,
    values: Vec<Vec<f64>>,
}

#[derive(Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
enum MotionProof {
    Fixed,
    Shift { delta: [f32;3], samples: Vec<(usize,[f32;3])> },
    Linear { undo: bool, basis: [[f64;3];3], pivot: Option<[f64;3]>, ids: Vec<usize> },
    Whole { basis: [[f32;3];3], pivot: [f32;3] },
}

/// # Safety
/// Both point arrays and the permutation have n aligned elements.
/// The request remains readable for len bytes throughout the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_motion_proof_v1(
    n: usize, before: *const [f32;3], after: *const [f32;3], indices: *const u32,
    request: *const u8, len: usize,
) -> i32 {
    use crate::quad_ring::{PackedMotion, verify_packed_motion};
    if n == 0 || n > 4_000_000 || len == 0 || len > 65536 || request.is_null()
        || before.is_null() || after.is_null() || indices.is_null()
        || !before.is_aligned() || !after.is_aligned() || !indices.is_aligned()
    { return -1; }
    catch_unwind(|| {
        let bytes = unsafe { slice::from_raw_parts(request, len) };
        let Ok(cmd) = serde_json::from_slice::<MotionProof>(bytes) else { return -1; };
        let reverse = matches!(&cmd, MotionProof::Linear { undo:true, .. });
        let motion = match &cmd {
            MotionProof::Fixed => PackedMotion::Fixed,
            MotionProof::Shift { delta, samples } => PackedMotion::Shift { delta:*delta, units_per_point:1000., samples },
            MotionProof::Linear { basis, pivot, ids, .. } => PackedMotion::Linear {
                basis:*basis, pivot:pivot.map(Vec3::from_array), ids,
            },
            MotionProof::Whole { basis, pivot } => PackedMotion::Whole { basis:*basis, pivot:*pivot },
        };
        let source = unsafe { slice::from_raw_parts(before, n) };
        let target = unsafe { slice::from_raw_parts(after, n) };
        let mapping = unsafe { slice::from_raw_parts(indices, n) };
        let inverse;
        let mapping = if reverse {
            let Ok(rows) = crate::quad_ring::inverse_permutation(mapping) else { return -1; };
            inverse = rows;
            &inverse[..]
        } else { mapping };
        i32::from(verify_packed_motion(source, target, mapping, motion, 2e-6).is_err())
    }).unwrap_or(-1)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RetainedChart {
    center: usize,
    fan: [(Vec<usize>, Vec<[f32;2]>);4],
    points: [[f64;3];5],
    uv: [[f32;2];4],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BandData {
    uv: Option<Vec<[f32;2]>>,
    flags: Option<Vec<u32>>,
    colors: Option<Vec<[f32;4]>>,
    normals: Option<Vec<[f32;3]>>,
}
impl BandData {
    fn layers(&self) -> crate::spatial::BandLayers<'_> {
        crate::spatial::BandLayers { uv:self.uv.as_deref(), flags:self.flags.as_deref(),
            colors:self.colors.as_deref(), normals:self.normals.as_deref() }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProfileSamples {
    center: [u64; 3],
    points: Vec<[u64; 3]>,
    offsets: Vec<[u64; 3]>,
    scale: [u64; 3],
}

#[derive(Deserialize)]
enum RingKeys {
    Id(Vec<u64>),
    Station(Vec<[u64; 2]>),
    Label(Vec<String>),
    Position(Vec<[f64; 3]>),
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum MotionWeights {
    Dense(Vec<f64>),
    Sampled { bits: Vec<[u64; 2]> },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OwnerSnapshot {
    points: Vec<[f64; 3]>,
    polygons: Vec<Vec<u32>>,
    owners: Vec<usize>,
    point_ids: Option<Vec<u64>>,
    face_ids: Option<Vec<u64>>,
}

impl OwnerSnapshot {
    fn into_state(self) -> crate::spatial::ComponentState {
        crate::spatial::ComponentState {
            points: self.points.into_iter().map(crate::math::Vec3::from_array).collect(),
            polygons: self.polygons,
            owners: self.owners,
            point_ids: self.point_ids,
            face_ids: self.face_ids,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StripTransfer {
    old_points: Vec<u64>,
    new_points: Vec<u64>,
    face_ids: Vec<u64>,
    next_face: u64,
    created: usize,
    removed: usize,
    retained: bool,
}

#[derive(Clone, Copy, Deserialize, serde::Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct ObjectChannels {
    translate: [f64; 3],
    rotate: [f64; 3],
    scale: [f64; 3],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FreezeMask {
    translate: bool,
    rotate: bool,
    scale: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FrozenSamples {
    points: Vec<[f64; 3]>,
    normals: Vec<[f64; 3]>,
    pivot: [f64; 3],
}

#[derive(Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
enum FieldRequest {
    IssueInstance { operation:String, target:studio_insert::Snapshot, source:studio_insert::Snapshot,
                    prefix:Vec<studio_insert::Reservation> },
    ComposeInstance { operation:String, target:studio_insert::Snapshot, source:studio_insert::Snapshot,
                      ledger:Vec<studio_insert::Reservation>, replay:Option<studio_insert::InsertMap> },
    ReplayInstances { base:studio_insert::Snapshot, ledger:Vec<studio_insert::Reservation>, inherited:usize,
                      steps:Vec<studio_insert::Step>, expected:studio_insert::Snapshot, originals:Option<Vec<studio_insert::Prototype>>, picks:Option<studio_insert::Picks> },
    InstanceChannels { source:studio_insert::Snapshot, prototypes:Vec<studio_insert::Prototype>, groups:std::collections::BTreeMap<String,String> },
    JoinInstances { base:studio_insert::Snapshot, ledger:Vec<studio_insert::Reservation>, inherited:usize,
                    steps:Vec<studio_insert::Step>, expected:studio_insert::Snapshot, originals:Vec<studio_insert::Prototype>, picks:studio_insert::Picks },
    InstanceBatch { operation:String, target:studio_insert::Snapshot, source:studio_insert::Snapshot,
                    prefix:Vec<studio_insert::Reservation>, mapping:studio_insert::InsertMap, prototypes:Vec<studio_insert::Prototype> },
    SplitInstances { source:studio_insert::Snapshot, data:studio_insert::Assembly },
    SampleProfile { points:Vec<[f64;3]>, axes:[usize;2], region:[[f64;3];2], samples:Vec<f64>, fade:bool },
    CheckSupport { source:SelectionMesh, seed:[usize;2], expected:Option<Vec<[usize;2]>>, layers:BandData, diagonal:Option<u64> },
    RemovedBand { source:SelectionMesh, target:SelectionMesh, before:Vec<usize>, after:Vec<usize>,
                  points:Vec<(usize,usize)>, faces:Vec<(usize,usize)>, layers:BandData },
    PartitionCaps { source:SelectionMesh, ids:Vec<usize>, groups:Vec<Vec<Vec<usize>>> },
    QuadFan { source:[[f64;3];4], base:[usize;4], count:usize, labels:Vec<(usize,usize)>,
              points:Vec<[f64;3]>, faces:[[usize;3];4], uv:[[f32;2];4] },
    FacePatch { source:SelectionMesh, ids:Option<Vec<usize>>, target:Option<[f64;3]>, rings:Option<usize> },
    SurfaceBends { points:Vec<[f64;3]>, rows:Vec<Vec<usize>>, span:Option<f64> },
    PeerPoints { source:Vec<[f64;3]>, target:Vec<[f64;3]>, mirrored:bool },
    SurfaceLandmarks { groups:Vec<Vec<[f64;3]>> },
    MotionProfile { size:[u64;3], samples:Option<ProfileSamples> },
    SelectedPolygon { faces:Vec<Vec<usize>>, ids:Vec<usize> },
    RoundedRings { mesh:SelectionMesh },
    SupportSpan { faces:Vec<Vec<usize>>, ids:Vec<usize> },
    LocateSpan { faces:Vec<Vec<usize>>, labels:Vec<u64>, corners:[u64;4] },
    QuadLattice { projection:Option<([u64;4],[[u64;4];2],[u64;8])> },
    LayerWalls { stride:usize, front:Vec<Vec<usize>>, walls:Vec<[usize;4]> },
    SplitLabels { source:Vec<usize>, faces:Option<Vec<Vec<usize>>> },
    DirectionAngles { axis: [u64; 3], right: Option<[u64; 3]> },
    ProjectedViews { scene: [[u64;3];2], focus: [[u64;3];2], motion: [u64;3] },
    FocusFrame { sample: [u64; 4], probe: bool },
    FocusOverlap { pair: [[u64; 4]; 2] },
    SampleLandmarks { points: Vec<[u64; 3]>, center: bool, #[serde(default)] world: bool },
    DetailFrame { center: [u64; 3], extent: u64, scene: Option<u64>, parent: Option<u64> },
    DetailSizes { scene: u64, sizes: Vec<u64> },
    DimensionValues { values: Vec<u64> },
    LinkedPosition { values: [u64; 3] },
    MotionSpan { delta: [u64; 3], radius: u64 },
    InspectionRows { points: Vec<[u64; 3]>, lengths: Option<Vec<u64>>, #[serde(default)] fine: bool,
        #[serde(default)] patch: bool },
    LeafAlignment { leaf: [[u64; 3]; 2], references: Vec<[[u64; 3]; 2]> },
    RegionMark { pixel: [i32; 2], previous: Vec<[i32; 2]>, surface: [u64; 3] },
    NearbySamples { query: [u64; 4], samples: Vec<[u64; 4]> },
    WitnessTicks { pairs:Vec<[[u64;3];2]> },
    AxisChange { ratios:[u64;3], axis:usize, sign:i8 },
    OwnerChanges { before:OwnerSnapshot, after:OwnerSnapshot, count:usize },
    PolygonScope { rows:Vec<Vec<usize>>, faces:Vec<usize>, points:Vec<usize>,
                   edges:Vec<[usize;2]>, probes:Vec<Vec<usize>> },
    BoxNeighbors { boxes:Vec<[[f64;3];2]>, parents:Vec<Option<usize>>, selected:Vec<usize> },
    EdgeHint { bounds:[[f64;3];2], centers:[[f64;3];2], directions:[[f64;3];2] },
    SpanErrors { reference:[f64;3], others:Vec<[f64;3]> },
    CreaseComparison {
        rows: Vec<(Vec<[f64;3]>, Vec<[f64;3]>, [f64;2], bool)>,
        spans: [f64;2],
        samples: [Vec<([f64;3], f64)>;2],
    },
    NearbyFaces { mesh:SelectionMesh, anchor:Vec<[f64;3]>, arch:bool },
    CreaseEvidence { rows:Vec<(Vec<[f64;3]>,Vec<[f64;3]>,Vec<[f64;3]>,f64)>, radius:f64 },
    GrowStrip { rows:Vec<Vec<usize>>, scope:Vec<usize>, pair:[usize;2], edge:[usize;2], limit:usize },
    StripCollar { points:Vec<[f64;3]>, rows:Vec<Vec<usize>>, normal:[f64;3], depth:f64 },
    WiderPatch { points:Vec<[f64;3]>, rows:Vec<Vec<usize>>, pair:[usize;2] },
    StripCheck { ends:[[f64;3];2], wall:[[f64;3];4], parents:[Vec<[f64;3]>;2], width:Option<f64>, twisted:bool },
    QuadDirection { points:[[f64;3];4] },
    SupportedPairs { points:Vec<[f64;3]>, rows:Vec<Vec<usize>>, scope:Vec<usize>, motions:Vec<Vec<(usize,[f64;3])>>, limit:usize, turns:bool },
    RetiledCorners { source:Vec<[f64;3]>, target:Vec<[f64;3]>, before:Vec<Vec<usize>>, after:Vec<Vec<usize>>,
                     labels:Vec<(usize,usize)>, samples:Vec<[f32;6]>, spans:Vec<[usize;2]>, assignments:Vec<Vec<u32>> },
    ResizedSelection { prefix:usize, totals:[usize;2], groups:Option<[Vec<usize>;2]>, runs:Option<usize>, selected:Vec<usize> },
    StripSupports { source:Vec<[f64;3]>, target:Vec<[f64;3]>, before:Vec<Vec<usize>>, after:Vec<Vec<usize>>, points:Vec<(usize,usize)>, faces:Vec<(usize,usize)>, totals:[usize;2], runs:usize },
    SharedVertex { rows:[Vec<usize>;2] },
    BevelRuns { edges:Vec<[usize;2]>, points:Vec<usize>, corners:Vec<usize>, fans:bool, polygons:bool, profiles:Option<[(usize,bool);2]> },
    LegProof { points:Vec<[f64;3]>, ends:[usize;2], rows:[Vec<usize>;2], corners:[[f64;3];4], adjacent:Vec<[usize;2]>, percent:Option<f64>, absolute_mm:Option<f64> },
    MeasuredOffset { supports:Option<[[[f64;3];4];2]>, amount_mm:f64, width:Option<bool> },
    RailWeights { origin:[f64;3], points:Vec<[f64;3]>, concave:bool, rail:Vec<usize>, supports:[(usize,Vec<usize>);2] },
    AffineChannels { rows:Vec<(Vec<[f64;4]>,Vec<f64>,Vec<usize>)> },
    GridWeights { origin:[f64;3], points:Vec<[f64;3]>, rails:Vec<Vec<usize>>, cells:Vec<Vec<usize>>, inward:bool, center:Option<usize> },
    TrimFan { center:usize, edges:Vec<[usize;2]>, faces:Vec<[Vec<(usize,[f64;3])>;2]>, bounds:Option<Vec<usize>>, uv:Option<Vec<Vec<[f64;2]>>> },
    ProfileGrid {segments:usize,inward:bool,#[serde(default)] labels:Vec<[usize;3]>,#[serde(default)] profiles:Vec<(usize,Vec<usize>,bool,Option<usize>)>,rows:Vec<[usize;3]>,fans:Vec<(usize,Vec<Vec<usize>>)>,cells:Vec<Vec<usize>>},
    FlatQuadSamples { source:Vec<[[f64;3];4]>, stored:Vec<[[f64;3];4]>, triangles:Vec<[u32;3]> },
    ConnectQuad { points:[[f64;3];4], limit:Option<f64> },
    InteriorCenter { points:Vec<[f64;3]>, supplied:Option<[f64;3]> },
    ComponentLandmarks { mesh:SelectionMesh, landmarks:Vec<[f64;3]>, delta:[f64;3], whole:bool },
    ComponentShift { points:Vec<[f64;3]>, stored:Vec<[f64;3]>, ids:Vec<usize>, delta:[f64;3] },
    ImprovedDiagonal { before:[[[f64;3];3];2], after:[[[f64;3];3];2] },
    MidpointSupport { mesh:SelectionMesh, ids:[usize;4], charts:Vec<Vec<[f64;2]>> },
    MidpointOrigins { mesh:SelectionMesh, ids:[usize;4], result:SelectionMesh,
                      children:Vec<Vec<usize>>, edges:Vec<[usize;2]> },
    HalfStations { points:[[f64;3];6], chart:Option<[[f64;2];6]> },
    RetainedDirections { sizes:Vec<usize>, before:Vec<[f64;3]>, after:Vec<[f64;3]>, donors:Vec<Vec<usize>>, removed:Vec<usize> },
    LoopSamples { rings:Vec<Vec<[f64;3]>>, samples:Vec<[f64;3]>, tolerance:f64 },
    SplitFan { quad:[[f64;3];4], pair:[[usize;3];2], samples:[[f64;3];6] },
    StoredRows { before:Vec<[f64;3]>, expected:Vec<[f64;3]>, stored:Vec<[f64;3]>, keep_equal:bool,
        fixed:[bool;3], moved:Option<usize>, shift:Option<[f64;3]>, ids:Option<Vec<usize>>,
        scale:Option<[f64;3]>, stretch:Option<f64> },
    PanelTarget { mesh:SelectionMesh, ids:Vec<usize>, opposite:bool, draw:Option<[[f64;3];6]>,
        nearest:Option<Vec<[f64;3]>>, strength:Option<f64> },
    BoxPulse { points:Vec<[f64;3]>, offsets:Vec<[f64;3]>, start:f64, height:f64, precision:Option<usize> },
    LatticeEnds { points:Vec<[f64;3]>, low:f64, high:f64 },
    StretchFactor { value: u64, from_scale: bool },
    CopySpacing { width: u64 },
    PairedStretch { factor:f64 },
    CornerCast { points:Vec<[f64;3]>, ratio:f64, factor:f64 },
    DisplaceAmount { strength:Option<f64>, distance:Option<f64>, mid:f64 },
    CornerPush { points:Vec<[f64;3]>, strength:f64, mid:f64 },
    OrderedOffsets { before:Vec<[f64;3]>, after:Vec<[f64;3]>, #[serde(default)] stored:bool },
    StripSelection { source:Vec<[f64;3]>, output:Vec<[f64;3]>, edge:[usize;2],
        before:usize, after:usize, selected:Vec<(usize,Vec<usize>)>,
        amount_mm:f64, transfer:Option<StripTransfer> },
    StripRulers { ends:[[f64;3];2], outer:[[f64;3];4], amount_mm:f64 },
    CheckRulers { ends:[[f64;3];2], rulers:[[[f64;3];2];4] },
    RailOffset { ends:[[f64;3];2], outer:[[f64;3];4], width:f64, ids:[usize;4], projected:[Option<usize>;2] },
    RetainedCap {
        root:usize, cap:[usize;3], strip:[usize;4], sides:[usize;2],
        incident:[usize;4], rim:Vec<(usize,usize,usize)>,
        chart:Option<Box<RetainedChart>>,
    },
    TerminalPatch {
        center:usize, neighbor:usize, sides:[usize;2], source:Vec<(usize,Vec<(usize,[f64;3])>)>,
        child:Vec<(usize,[f64;3])>, grid:Vec<Vec<usize>>, rail:Vec<usize>, rim:Vec<(usize,usize,usize)>,
        used:Vec<usize>, offset:Option<f64>, percent:Option<f64>, profile:f32,
    },
    ViewPriority { points:Vec<[f64;3]>, rows:Vec<Vec<usize>>, weights:Vec<f64>, minimum:f64 },
    CornerLevel { points:Vec<[f64;3]>, rows:Vec<Vec<usize>>, region:Vec<usize> },
    PeerPolygons { rows:Vec<Vec<usize>>, faces:Vec<Vec<usize>>, forward:Vec<Option<usize>>, reverse:Vec<Option<usize>> },
    PatchMeasures { points:Vec<[f64;3]>, rows:Vec<Vec<usize>> },
    EdgeBends { points:Vec<[f64;3]>, rows:[Vec<usize>;2], draw:[Vec<[usize;3]>;2], edge:[usize;2] },
    PatchLayouts { points:Vec<[f64;3]>, rows:Vec<Vec<usize>> },
    PatchRim { rows:Vec<Vec<usize>>, strip:bool },
    ElementSides { points:Vec<[f64;3]>, rows:Vec<Vec<usize>>, requests:Vec<Vec<usize>> },
    PatchBoundary { rows:Vec<Vec<usize>> },
    ReplacePatch { source:SelectionMesh, ids:Vec<usize>, extra:Vec<[f64;3]>, rows:Vec<Vec<usize>> },
    AppendParts { pieces:Vec<SelectionMesh> },
    DetectBands { profiles:Vec<Vec<[f64;3]>>, supports:Vec<[[f64;3];2]> },
    SplitBands { rows:Vec<Vec<[f64;3]>>, width:f64, middle:Option<[f64;2]> },
    JoinBands { pieces:Vec<SelectionMesh>, width:f64, middle:Option<[f64;2]> },
    SectionGrid { rows:Vec<Vec<[f64;3]>>, closed:bool },
    BoxGrid { size:[f64;3], center:[f64;3] },
    SectionSolid { source:SelectionMesh, thickness:Option<f64> },
    FitCage { before:Vec<[f64;3]>, after:Vec<[f64;3]> },
    BindCage { target:Vec<[f64;3]>, scale:[f64;3], offset:[f64;3], sections:Vec<[f64;3]> },
    PlaceCage { size:[f64;3], center:[f64;3], sections:Vec<[f64;3]> },
    MetricEdit { points:Vec<[f64;3]>, scale:[f64;3], shift:[f64;3], region:Option<[[f64;3];2]> },
    ReachPlane { source:SelectionMesh, origin:[f64;3], frame:[[f64;3];3], fraction:f64 },
    CheckMount { actual:[f64;3], expected:[f64;3], frames:Option<[[[f64;3];3];2]>, tolerance:f64 },
    FitRelief { source:SelectionMesh, output:SelectionMesh, reroute:bool },
    ApplyRelief {
        source:SelectionMesh, anchors:Vec<[f64;3]>, remove:Vec<Vec<usize>>, pins:Vec<[usize;2]>,
        base:Vec<[f64;3]>, relief:Vec<[f64;3]>, faces:Vec<Vec<usize>>, factor:f64,
    },
    SolidCheck { mesh:SelectionMesh },
    FitBounds { source:SelectionMesh, output:SelectionMesh },
    FitTurn { source:SelectionMesh, output:SelectionMesh },
    CentroidTurn { points:Vec<[f64;3]>, degrees:[f64;3], offset:[f64;3] },
    SeatedQuad { panel: SelectionMesh, face: usize, fitting: SelectionMesh, tolerance: f64 },
    DrawWinding { points: Vec<[f32;3]>, normals: Vec<[f32;3]>, triangles: Vec<[usize;3]> },
    FlatSamples { rings: Vec<[[f64;3];4]>, normals: Vec<[f32;3]>, tolerance: f64 },
    DirectionDelta { before: Vec<[f64;3]>, after: Vec<[f64;3]>, basis: [[f64;3];3] },
    ChannelBasis { degrees: [f64;3] },
    ObjectMotion { channels: ObjectChannels, delta: Option<[f64; 3]>,
                   degrees: Option<[f64; 3]>, factors: Option<[f64; 3]> },
    FreezeChannels { channels: ObjectChannels, mask: FreezeMask,
                     points: Vec<[f64; 3]>, normals: Vec<[f64; 3]>, pivot: [f64; 3] },
    CheckFrozen { channels: ObjectChannels, local: FrozenSamples, world: FrozenSamples },
    CheckTurn { before: Vec<[f64;3]>, after: Vec<[f64;3]>, groups: Vec<Vec<usize>>,
                pivot: [f64;3], basis: [[f64;3];3] },
    EdgePlan { points:Vec<[f64;3]>, pivot:usize, basis:[[f64;3];3], axis:[f64;3], degrees:f64,
               world:bool, rebuilt:Option<Vec<[f64;3]>> },
    EdgeTurn { mesh:SelectionMesh, ids:[usize;2], world:bool, degrees:f64 },
    VerifyEdgeTurn { mesh:SelectionMesh, ids:[usize;2], pivot:usize, reported:[f64;3], degrees:f64,
                     world:bool, axis:[f64;3], basis:[[f64;3];3] },
    VerifyAnchorPoint { actual:[f64;3], expected:[f64;3] },
    VertexPatchSources { faces:Vec<Vec<usize>>, selected:Vec<usize>, patches:Vec<(usize,usize,Vec<usize>)>, count:usize },
    VertexGridProof { count:usize, faces:Vec<Vec<usize>>, selected:Vec<usize>, parents:Vec<[usize;2]>,
                      flags:Option<Vec<u32>>, patches:Vec<(usize,usize,Vec<usize>)>, replay:SelectionMesh, output:SelectionMesh },
    VertexTrims { source:SelectionMesh, output:SelectionMesh, selected:Vec<usize>,
                  rows:Vec<usize>, starts:Vec<usize>, flags:Option<Vec<u32>>, layers:Vec<Vec<Vec<f32>>>,
                  after:Vec<usize>, offsets:Vec<usize>, charts:Vec<Option<usize>>,
                  parents:Vec<Option<usize>>, size:String, value:f64 },
    ComparisonFrame { bounds:Option<[[f64;3];2]>, regions:Vec<([f64;3],f64)> },
    RadialMatch { center:[f64;3], diameter:f64, candidates:Vec<([f64;3],f64)> },
    RadialRange { target:[f64;3], span:f64, circles:Vec<([f64;3],f64)> },
    SupportSpread { clouds:Vec<Vec<[f64;3]>>, scale:f64, plane:f64 },
    SupportClearance { spans:Vec<f64> },
    ExtentBands { boxes:Vec<[[f64;3];2]>, pairs:Vec<[usize;2]>, bands:Vec<(f64,f64,bool)>,
                  axis:usize, scale:f64, plane:Option<f64> },
    Elevation { points:Vec<[f64;3]> },
    ElevationOffset { first:[[f64;2];4], tips:[[f64;2];4], anchors:[[f64;3];4],
                      slope:[f64;2], height:f64, seam:bool },
    WitnessPixels { rows:Vec<[f64;4]>, points:Vec<[f64;3]>,
                    clip:Option<([f64;3],[f64;3],f64)>, subpixels:bool },
    WitnessMap { axes:[[f64;3];3], center:[f64;3], lens:[f64;4], size:f64, crop:[f64;2], near:Option<f64> },
    WitnessEye { eye:[f64;3], aim:[f64;3], axis:bool, size:f64, fov:f64, near:Option<f64> },
    WitnessClip { inverse:f64 },
    WitnessOverview { low:[f64;2], high:[f64;2], size:u32,
                      frame:Option<([[f64;3];3],[f64;3],f64)> },
    WitnessSections { rims:Vec<([f64;3],f64)> },
    MountFrame { samples:Vec<([[f64;3];2],[[f64;3];2],bool)>, axes:[[f64;3];3] },
    WitnessRedraw { size:u32, views:Vec<[u64;8]> },
    SurfaceViews { normal:[u64;3] },
    PerspectiveSlope { degrees:u64 },
    SurveyShift { rows:Vec<[u64;9]> },
    ReviewOrientation { offset:[u64;3] },
    DetailExtent { lengths:[u64;2], edit:bool, single:bool },
    ReviewDolly { lens:[u64;3] },
    SurfaceOrder { mesh:SelectionMesh, solids:bool },
    SurfaceCells { mesh:SelectionMesh },
    SharedBounds { cells:Vec<[i64;3]> },
    TerminalAlignment { bounds:[[f64;3];2], pairs:Vec<[([f64;3],[f64;3],f64,usize,[f64;3]);2]> },
    PairedCenters { pairs:Vec<[[f64;3];2]>, singles:Vec<[f64;3]> },
    InspectionFrames { bounds:[[f64;3];2], limits:Vec<Vec<[f64;3]>> },
    MountGaps { bounds:[[f64;3];2], mounts:Vec<[[[f64;3];2];2]> },
    AnnularLips { mesh:SelectionMesh },
    GridTransfer { source:SelectionMesh, previous:SelectionMesh, stored:SelectionMesh, donors:Vec<usize>,
                   normals:Vec<[f64;3]>, charts:[[[f64;2];4];6], selected:Vec<[usize;2]> },
    RadialSection { points:[[f64;3];4], result:Option<(SelectionMesh,usize,Vec<[f64;3]>)> },
    VerifyDraw { mesh:SelectionMesh, before:Vec<[u32;3]>, after:Vec<[u32;3]> },
    StoredQuads { mesh:SelectionMesh, normals:Vec<[f64;3]> },
    SkinPanels { source:SelectionMesh, edge:[usize;2], radius:f64, stored:SelectionMesh,
                 normals:Vec<[f64;3]>, charts:[[[f64;2];4];6] },
    BoxChamfer { source:SelectionMesh, stored:SelectionMesh, charts:[[[f64;2];4];6], amount:f64 },
    BoxSlot { source:SelectionMesh, charts:[[[f64;2];4];6], deep:bool,
              result:Option<(SelectionMesh,Vec<[String;1]>,Vec<usize>)> },
    OpenBoxShell { source:SelectionMesh, stored:SelectionMesh, normals:Vec<[f64;3]>, thickness:f64 },
    BackLoops { source:SelectionMesh, loops:Vec<(Vec<usize>, Option<Vec<[f64;3]>>, Vec<[f64;3]>, bool)> },
    BoxMotion { original:[[f64;3];8], previous:[[f64;3];8], stored:[[f64;3];8],
                path:Option<[[f64;3];2]>, transform:Option<[[f64;3];2]>, centered:bool },
    StudyDetailFrame { bounds_mm: [u64; 6] },
    CutTagSources {
        base: usize, outputs: usize, placements: usize, material: usize,
        donors: Vec<usize>, tools: Vec<usize>,
    },
    ReductionBudget { pairs:usize, fraction:f64 },
    ReductionCharts { source:SelectionMesh, target:SelectionMesh, texels:Vec<[f64;2]>,
                      directions:Vec<[f64;3]>, lattice:Option<usize>, patches:bool },
    LocalAnchor { bounds: [[f64;3];2], point:[f64;3], axes:[i8;3] },
    ChangedAnchor { points: Vec<[f64;3]>, point:[f64;3], previous:Option<[f64;3]> },
    ScaleBasis { axes: [[f64;3];3], factors: [f64;3] },
    RingBasis { axis: [f64;3], degrees: f64 },
    TurnBasis { degrees: [f64;3] },
    MirrorSelection { mesh: SelectionMesh, seeds: Vec<usize>, axis: usize, plane: f64, tolerance: f64,
                      seam: Option<f64>, partial: bool },
    MirrorSamples { points: Vec<[f64;3]>, weights: Vec<f64>, axis: usize, primary: usize,
                    plane: f64, tolerance: f64, seam: Option<f64> },
    NormalOffsets { points: Vec<[f64;3]> },
    OrientedChord { rim: Vec<[f64;3]>, ends: [usize;2], advance: i32 },
    SpacedSamples { samples: Vec<([f64;3], f64, usize, usize)>, limit: usize },
    LocateSample { points: Vec<[f64;3]>, target: [f64;3] },
    SampleSpan { points: Vec<[f64;3]>, image: Option<([f64; 2], Vec<[u64; 2]>)> },
    WireSamples { points: Vec<[f64;3]>, rows: Vec<Vec<usize>>, sample: bool },
    HingeAngles { points: Vec<[f64;3]>, rows: Vec<Vec<usize>> },
    PanelBounds { bounds: Vec<[[f64;3];2]> },
    AxisAlignment { axis: [f64;3], directions: Vec<[f64;3]> },
    ProjectedFalloff { points: Vec<[f64;3]>, reference: [f64;3], normal: [f64;3], axis: usize },
    ChangedFaceBounds { before: SelectionMesh, after: SelectionMesh, scale: f64 },
    RadialSamples { points: Vec<[f64;3]>, center: [f64;3], radius: f64, inner: f64, minimum: f64, pin: Option<f64> },
    WeightedMotion { delta: [f64;3], weights: MotionWeights, mirror: Option<(usize,usize)>, falloff: bool },
    TurnOffsets { points: Vec<[f64;3]>, pivot: [f64;3], degrees: [f64;3] },
    VerifyMotion { before: Vec<[f64;3]>, after: Vec<[f64;3]>, ids: Vec<usize>, offsets: Vec<[f64;3]> },
    RigidNormals { before: Vec<[f64;3]>, after: Vec<[f64;3]>, normals: Vec<[f64;3]>,
                   pivot: [f64;3], degrees: [f64;3] },
    CheckDirections { before: Vec<[f64;3]>, after: Vec<[f64;3]>, basis: [[f64;3];3], tolerance: f64 },
    ScaleOffsets { points: Vec<[f64;3]>, pivot: Option<[f64;3]>, axes: [[f64;3];3], factors: [f64;3] },
    SurfaceDelta { before: SelectionMesh, after: SelectionMesh, exact_grid: bool },
    AnchorMotion {
        before: Vec<[f64;3]>, after: Vec<[f64;3]>, start: [f64;3], end: Option<[f64;3]>,
        parents: Option<[Vec<[f64;3]>;2]>, offset: bool, points: Vec<[f64;3]>,
        shift: [f64;3], axes: Option<[[f64;3];3]>, tolerance: f64,
    },
    CopyPlacement { source: SelectionMesh, count: usize, axis: Option<usize>, plane: Option<f64>,
                    step: Option<[f64;3]>, raw: Option<SelectionMesh> },
    ReflectionProof { before: SelectionMesh, after: SelectionMesh, uv: Option<Vec<[f32;2]>> },
    ScaleChange { before: SelectionMesh, after: SelectionMesh, initial: Vec<[f64;3]>, revised: Vec<[f64;3]> },
    BandDepth { source: Vec<[f64;3]>, mesh: SelectionMesh, first: usize, depth: f64 },
    PatchChart { before: SelectionMesh, after: SelectionMesh, ids: [usize;2],
                 original: Vec<[f32;2]>, current: Vec<[f32;2]> },
    BandDirections { cap: usize, donor: usize, start: usize, walls: Vec<usize>, starts: Vec<usize>,
                     offsets: Vec<usize>, gather: Vec<Option<usize>>, authored: Vec<[f32;3]>,
                     normals: Vec<[f32;3]>, valid: Vec<bool>, axes: Vec<[f64;3]>, recessed: bool,
                     positions: Vec<[f32;3]>, indices: Vec<[u32;3]> },
    QuadDonors { count: usize, parents: Vec<usize>, corners: Vec<usize>, normals: Option<Vec<[f32;3]>> },
    QuadNormals { corners: Vec<[f64;3]>, normals: Vec<[f64;3]> },
    QuadTurns { before: Vec<[f64;3]>, after: Vec<[f64;3]>, first: usize, count: usize },
    ReverseRows { points: Vec<[f64;3]>, rings: Vec<Vec<usize>>, normals: Vec<Option<Vec<[f64;3]>>> },
    ResolveDirections { source: Vec<[f64;3]>, output: Vec<[f64;3]>, original: Vec<usize>, sizes: Vec<usize>,
                        donors: Vec<Option<usize>>, authored: Vec<[f32;3]>, display: Vec<[f32;3]>,
                        valid: Vec<bool>, walls: Vec<usize>, edit: String },
    Copies { mesh: SelectionMesh, count: usize, axis: Option<usize>, step: Option<[f64;3]> },
    DirectedRings { keys: RingKeys, faces: Vec<Vec<usize>> },
    InteriorOverlap { first: [[f64; 3]; 2], second: [[f64; 3]; 2] },
    FlatPanelNormals { panels: Vec<[[f64; 3]; 4]>, normals: Vec<[f64; 3]> },
    OpenBoxWalls { source: SelectionMesh, thickness: f64 },
    StationWeld {
        points: Vec<[u64; 3]>, faces: Vec<[usize; 4]>, groups: Vec<Vec<usize>>,
        flat: bool, flags: Vec<Vec<u8>>, normals: Vec<[u64; 3]>, distance: f64,
    },
    TrimmedSides {
        old:Vec<Vec<usize>>, new:Vec<Vec<usize>>, changed:Vec<(usize,usize)>, edges:Vec<[usize;2]>,
        flags:Option<Vec<u32>>, layers:Vec<Vec<Vec<f32>>>, slots:Vec<u32>,
        strips:Vec<usize>, segments:usize, mixed:bool, charts:bool, patches:Vec<usize>,
        retained:Option<([usize;2],usize,Vec<usize>)>,
    },
    StripOrigins {
        base:Vec<Vec<usize>>,
        before:(Vec<[u64;3]>,Vec<Vec<usize>>,Vec<[usize;2]>),
        after:(Vec<[u64;3]>,Vec<Vec<usize>>,Vec<[usize;2]>),
    },
    PerimeterScope { count:usize, rings:Vec<Vec<usize>>, face:usize, border:[[usize;2];4], selected:Vec<[usize;2]> },
    LocalRings { count: usize, rings: Vec<Vec<usize>>, parent: Option<(Vec<usize>,Vec<usize>)> },
    CopyOrigins { source: SelectionMesh, mesh: SelectionMesh, axis: Option<usize> },
    CopyReceipt { source: SelectionMesh, mesh: SelectionMesh, count: usize },
    ReflectionChannels { sizes: Vec<usize>, axis: usize },
    PackedArray { source: SelectionMesh, output: SelectionMesh, count: usize, step: f64 },
    BandWidth { before: SelectionMesh, after: SelectionMesh },
    FaceSupport { mesh: SelectionMesh, original: Vec<[f64;3]>, pivot: [f64;3], tolerance: f64 },
    BevelAncestry { source: Vec<[f64; 3]>, output: Vec<[f64; 3]>, parents: Vec<[usize; 2]>,
                    edges: Vec<[usize; 2]>, generated: Vec<(usize, Vec<usize>)>,
                    mapped: Vec<usize>, segments: usize, square: bool },
    WeldUvSamples { faces: Vec<Vec<usize>>, rails: Vec<(usize, [usize; 2])>,
                    junctions: Vec<(usize, usize)>, projected: Vec<usize> },
    SampleRows { values: Vec<[f32; 2]>, donors: Vec<Vec<usize>> },
    CheckNormals { before: Vec<[f32; 3]>, after: Vec<[f32; 3]>, donors: Vec<Vec<usize>> },
    Interface { faces: Vec<Vec<usize>>, marked: Vec<bool>, samples: Vec<[f64;3]>, reference: Vec<[f64;3]> },
    Triangles {
        before: SelectionMesh, after: SelectionMesh, parents: Vec<(usize, usize)>,
        vertices: Vec<(usize, usize)>, corners: Vec<isize>,
    },
    Weights {
        before: Vec<Vec<usize>>, values: Vec<f32>,
        after: Option<Vec<Vec<usize>>>, donors: Option<Vec<Option<usize>>>,
    },
    Subedges { pairs: Vec<(Vec<[f64; 3]>, Vec<[f64; 3]>)> },
    Replacement {
        before: SelectionMesh, after: SelectionMesh,
        vertices: Vec<(usize, usize)>, polygons: Vec<(usize, usize)>,
        parents: Vec<(usize, usize)>, recessed: bool,
    },
    Extend {
        points: Vec<[f64; 3]>, faces: Vec<Vec<usize>>,
        seeds: Vec<Option<(usize, bool, Vec<[f32; 2]>)>>, point_contacts: bool,
    },
    Band {
        base: Vec<usize>, source: Vec<[f64; 3]>, inset: bool, counts: [usize; 2],
        faces: Vec<Vec<usize>>, positions: Vec<Vec<[f64; 3]>>,
        labels: Vec<(usize, usize)>,
    },
    BandCharts { cap: Vec<[f64;3]>, walls: Vec<Vec<[f64;3]>>, source: Vec<[f32;2]>, start: usize },
    Shift { source: Vec<[f64; 3]>, target: Vec<[f64; 3]> },
    Sample { source: FieldData, target: Vec<[f64; 3]> },
    Project { sources: Vec<FieldData>, targets: Vec<Vec<[f64; 3]>> },
}

fn section_result(mesh: PolyMesh) -> serde_json::Value {
    serde_json::json!({"points":mesh.verts.into_iter().map(Vec3::to_array).collect::<Vec<_>>(),
                       "faces":mesh.faces.into_iter().map(|q|q.verts.to_vec()).collect::<Vec<_>>()})
}

fn panel_fields(source: &PolyMesh, charts: [[[f64;2];4];6])
    -> Result<Vec<crate::boundary::CornerField>, String>
{
    crate::box_grid::box_panels(source)?;
    source.faces.iter().zip(charts).map(|(face, chart)| {
        let points: Vec<_> = face.verts.iter().map(|&v| source.verts[v]).collect();
        let coords: Vec<_> = points.iter().map(|p| p.to_array()).collect();
        let triangles = crate::studio_weld::field_triangles(&coords);
        crate::boundary::CornerField::new(points, chart.into_iter().map(|v| v.to_vec()).collect(), triangles)
    }).collect()
}

/// Boolean donors index all copies at cut time, then the cutter faces.
/// Later placements repeat the whole result, including the wall materials.
fn cut_tag_sources(base: usize, outputs: usize, placements: usize, material: usize,
                   donors: &[usize], tools: &[usize], sides: usize)
    -> Result<(usize, Vec<[usize; 2]>), String>
{
    if donors.is_empty() || !(1..=MAX_ELEMENTS).contains(&outputs) || outputs % donors.len() != 0 {
        return Err("Missing complete Boolean donor blocks".into());
    }
    let repeats = outputs / donors.len();
    if placements == 0 || placements % repeats != 0 {
        return Err("Invalid Boolean placement count".into());
    }
    let count = base.checked_mul(placements / repeats)
        .filter(|&n| n <= MAX_ELEMENTS && material < n)
        .ok_or("Invalid Boolean material source")?;
    let mut walls = tools.iter().copied();
    let mut rows = Vec::with_capacity(donors.len());
    for (i, &d) in donors.iter().enumerate() {
        rows.push(if d < count {
            [d % base, d % base]
        } else if d - count < sides && walls.next() == Some(i) {
            [material % base, base + (d - count)]
        } else {
            return Err("Invalid Boolean wall source".into());
        });
    }
    if tools.is_empty() || walls.next().is_some() {
        return Err("Missing or repeated Boolean walls".into());
    }
    Ok((repeats, rows))
}

// Only the transferred mesh has stable point IDs. The outline and all
// geometric checks use the same local indices for both preview and replay.
fn strip_selection(
    source: &[Vec3], output: &[Vec3], edge: [usize; 2], before: usize, after: usize,
    selected: &[(usize, Vec<usize>)], amount_mm: f64, transfer: Option<StripTransfer>,
) -> Result<serde_json::Value, String> {
    use std::collections::{HashMap, HashSet};
    const BAD: &str = "Cannot verify one new bevel strip.";
    let strip = match selected {
        [(i, ring)] if *i < after => ring,
        [(i, ring), (j, cap)] if *i == before && *j == before + 1 && after == before + 2
            && output.len() == source.len() + 3 && cap.len() == 3
            && cap.iter().filter(|v| ring.contains(v)).count() == 2 => ring,
        _ => return Err(BAD.into()),
    };
    if edge[0] == edge[1] || edge.iter().any(|&v| v >= source.len())
        || selected.iter().any(|(_, row)| row.iter().enumerate()
            .any(|(i, &v)| v >= output.len() || row[..i].contains(&v))) {
        return Err(BAD.into());
    }
    let ring: [usize; 4] = strip.as_slice().try_into().map_err(|_| BAD)?;
    let rulers = crate::spatial::strip_rulers(edge.map(|i| source[i]),
        ring.map(|i| output[i]), amount_mm / 1000., 1e-6)?;
    if let Some(t) = transfer {
        if t.created != selected.len() || t.removed != 0 || t.face_ids.len() != after
            || t.old_points.len() != source.len() || t.new_points.len() != output.len()
            || selected.iter().any(|(i, _)| t.face_ids[*i] < t.next_face)
            || (selected.len() == 2 && !t.retained) {
            return Err(BAD.into());
        }
        let prior: HashMap<_, _> = t.old_points.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        if prior.len() != source.len() || t.new_points.iter().collect::<HashSet<_>>().len() != output.len() {
            return Err(BAD.into());
        }
        let links: Vec<_> = t.new_points.iter().enumerate()
            .filter_map(|(j, v)| prior.get(v).map(|&i| [j, i])).collect();
        crate::boundary::bevel_ancestry(source, output, &links, &[edge], selected, &[], 1, false)?;
    }
    Ok(serde_json::json!({"ring":ring,"rulers":rulers.map(|row| row.map(Vec3::to_array))}))
}

impl ObjectChannels {
    fn placement(self) -> Result<crate::instancing::Trs, String> {
        let basis = crate::quad_ring::PointFrame::reflected_xzy(self.rotate)?;
        Ok(crate::instancing::Trs {
            translation: self.translate.map(|mm| mm * 0.001),
            rotation: crate::instancing::mat3_to_quat(&basis),
            scale: self.scale,
        })
    }

    fn frame(self) -> Result<crate::quad_ring::PointFrame, String> {
        use crate::quad_ring::PointFrame;
        if self.scale.iter().any(|v| !(1e-8..=1e8).contains(&v.abs())) {
            return Err("Singular or unstable object transform. Restore nonzero scale first.".into());
        }
        PointFrame::new(Vec3::from_array(self.translate) * 0.001, PointFrame::reflected_xzy(self.rotate)?)
    }

    fn turn(&mut self, degrees: [f64; 3]) -> Result<(), String> {
        use crate::quad_ring::PointFrame;
        let a = PointFrame::reflected_xzy(degrees)?;
        let b = PointFrame::reflected_xzy(self.rotate)?;
        let basis = crate::instancing::mat3_mul(&a, &b);
        let unit = [Vec3::X, Vec3::Y, Vec3::Z];
        self.rotate = if unit.iter().all(|&v| (v.mul_mat3(&basis) - v).len() <= 1e-12) {
            [0.; 3]
        } else if self.rotate == [0.; 3] {
            degrees
        } else {
            PointFrame::new(Vec3::ZERO, basis)?.turn_controls(&unit)?.0
        };
        Ok(())
    }
}

fn scaled_point(p: Vec3, s: [f64; 3]) -> Vec3 {
    Vec3::new(p.x * s[0], p.y * s[1], p.z * s[2])
}

fn oriented_normal(v: Vec3, s: [f64; 3]) -> Vec3 {
    let sign = (s[0] * s[1] * s[2]).signum();
    scaled_point(v, s.map(f64::recip)).normalized() * sign
}

fn freeze_channels(old: ObjectChannels, mask: FreezeMask, points: Vec<[f64; 3]>,
                   normals: Vec<[f64; 3]>, pivot: [f64; 3]) -> Result<serde_json::Value, String> {
    let new = ObjectChannels {
        translate: if mask.translate { [0.; 3] } else { old.translate },
        rotate: if mask.rotate { [0.; 3] } else { old.rotate },
        scale: if mask.scale { [1.; 3] } else { old.scale },
    };
    let (source, target) = (old.frame()?, new.frame()?);
    let (original, retained) = (old.placement()?, new.placement()?);
    if new == old || points.is_empty() || normals.is_empty() {
        return Err("Choose a non-neutral channel on a complete mesh.".into());
    }
    let world_point = |xyz| {
        let p = Vec3::from_array(xyz);
        // The worker retains the evaluated world mesh. Bake new^-1 * old
        // into its local point basis, including the independent tool pivot.
        let local = scaled_point(source.local_point(p), old.scale.map(f64::recip));
        let placed = original.apply_point(local);
        let baked = scaled_point(target.local_point(placed), new.scale.map(f64::recip));
        let restored = retained.apply_point(baked);
        if !restored.is_finite() || (restored - p).len() > 1e-9 {
            return Err("Freeze would move a point or pivot.".to_string());
        }
        Ok(baked.to_array())
    };
    let local_points = points.into_iter().map(&world_point).collect::<Result<Vec<_>, _>>()?;
    let local_pivot = world_point(pivot)?;
    // Cofactor directions preserve the side of each oriented triangle,
    // including the winding change under a negative determinant.
    let source_axes = crate::quad_ring::PointFrame::reflected_xzy(old.rotate)?;
    let target_axes = crate::quad_ring::PointFrame::reflected_xzy(new.rotate)?;
    let mut local_normals = Vec::with_capacity(normals.len());
    for row in normals {
        let n = Vec3::from_array(row);
        let local = oriented_normal(source.local_vector(n), old.scale.map(f64::recip));
        let placed = oriented_normal(local, old.scale).mul_mat3(&source_axes);
        let baked = oriented_normal(target.local_vector(placed), new.scale.map(f64::recip));
        let restored = oriented_normal(baked, new.scale).mul_mat3(&target_axes);
        if !restored.is_finite() || (restored - n).len() > 1e-5 {
            return Err("Freeze would change a visible corner normal.".into());
        }
        local_normals.push(baked.to_array());
    }
    Ok(serde_json::json!({"channels":new, "local":{"points":local_points,
        "pivot":local_pivot, "normals":local_normals}}))
}

fn field_samples(input: &[u8]) -> Result<serde_json::Value, String> {
    use crate::boundary::{CornerField, FieldMatch};
    use serde_json::json;
    let positions = |points: Vec<[f64; 3]>| points.into_iter().map(Vec3::from_array).collect::<Vec<_>>();
    let field = |data: FieldData| {
        let triangles = data.triangles.unwrap_or_else(|| crate::studio_weld::field_triangles(&data.points));
        CornerField::new(positions(data.points), data.values, triangles)
    };
    const EPS: f64 = 2e-6;
    const MARGIN: f64 = 2e-5;
    match serde_json::from_slice(input).map_err(|e| e.to_string())? {
        FieldRequest::IssueInstance { operation, target, source, prefix } =>
            studio_insert::plan(operation, target, source, prefix),
        FieldRequest::ComposeInstance { operation, target, source, ledger, replay } =>
            studio_insert::compose(operation, target, source, ledger, replay),
        FieldRequest::ReplayInstances { base, ledger, inherited, steps, expected, originals, picks } =>
            studio_insert::restore_branch(base,ledger,inherited,steps,expected,originals,picks,false),
        FieldRequest::InstanceChannels { source, prototypes, groups } =>
            studio_insert::instance_channels(source,prototypes,groups),
        FieldRequest::JoinInstances { base, ledger, inherited, steps, expected, originals, picks } =>
            studio_insert::restore_branch(base,ledger,inherited,steps,expected,Some(originals),Some(picks),true),
        FieldRequest::InstanceBatch { operation,target,source,prefix,mapping,prototypes } =>
            studio_insert::instance_batch(operation,target,source,prefix,mapping,prototypes),
        FieldRequest::SplitInstances { source, data } => studio_insert::split(source, data),
        FieldRequest::BevelAncestry { source, output, parents, edges, generated, mapped, segments, square } => {
            if source.len() > MAX_ELEMENTS || output.len() > MAX_ELEMENTS || edges.len() > MAX_ELEMENTS
                || mapped.len() > MAX_ELEMENTS || generated.len() > MAX_ELEMENTS
                || generated.iter().map(|(_, ring)| ring.len()).sum::<usize>() > 200_000
            {
                return Err("Bevel ancestry exceeds mesh budget".into());
            }
            let proof = crate::boundary::bevel_ancestry(
                &positions(source), &positions(output), &parents, &edges, &generated, &mapped, segments, square)?;
            Ok(json!({"centers": proof.centers, "retained": proof.retained, "connected": proof.connected}))
        }
        FieldRequest::WeldUvSamples { faces, rails, mut junctions, mut projected } => {
            if faces.len() > MAX_ELEMENTS || rails.len() + junctions.len() + projected.len() > faces.len() {
                return Err("UV contributors exceed face budget".into());
            }
            let rows = crate::boundary::weld_uv_samples(&faces, &rails, &mut junctions, &mut projected)?;
            if rows.len() > MAX_ELEMENTS * 8 { return Err("UV samples exceed corner budget".into()); }
            Ok(json!({"rows": rows}))
        }
        FieldRequest::SampleRows { values, donors } => {
            let samples = crate::quad_refine::sample_rows(&values, &donors)?;
            Ok(json!({"values": samples}))
        }
        FieldRequest::CheckNormals { before, after, donors } => {
            crate::quad_refine::check_split_normals(&before, &after, &donors, 1e-6)?;
            Ok(json!({"verified": true}))
        }
        FieldRequest::Interface { faces, marked, samples, reference } => {
            let rows = faces.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let indices = crate::spatial::checked_interface(&rows, &marked, &positions(samples), &positions(reference))?;
            Ok(json!({"indices":indices}))
        }
        FieldRequest::Triangles { before, after, parents, vertices, corners } => {
            let n = before.faces.len();
            if n == 0 || after.faces.len() != 2 * n || before.points.len() != after.points.len()
                || before.faces.iter().any(|q| q.len() != 4) || after.faces.iter().any(|q| q.len() != 3)
                || parents.len() != 2 * n || parents.iter().enumerate().any(|(i,&p)| p != (i,i/2))
            {
                return Ok(json!({"sides":null}));
            }
            let ids = crate::boundary::ComponentRemap::new(before.points.len(), after.points.len(), &vertices)?;
            let corners = corners.into_iter().map(|k| k as usize).collect::<Vec<_>>();
            let sides = ids.split_side_sources(&before.into_mesh(), &after.into_mesh(), &corners)?;
            Ok(json!({"sides":sides}))
        }
        FieldRequest::Weights { before, values, after, donors } => {
            use crate::boundary::polygon_edges;
            let source = polygon_edges(before.iter().map(Vec::as_slice))?;
            let result = match (after, donors) {
                (Some(faces), Some(ids)) => {
                    let target = polygon_edges(faces.iter().map(Vec::as_slice))?;
                    source.carry_weights(&values, &target, &ids)?
                }
                (None, None) => {
                    let ids = (0..values.len()).map(Some).collect::<Vec<_>>();
                    source.carry_weights(&values, &source, &ids)?
                }
                _ => return Err("Missing crease correspondence".into()),
            };
            Ok(json!({"values":result}))
        }
        FieldRequest::Subedges { pairs } => {
            let rows = pairs.into_iter().map(|(src, dst)| {
                let hits = crate::boundary::directed_subedges(
                    &positions(src), &positions(dst), EPS, 1e-7,
                )?;
                Ok(hits.into_iter().enumerate().filter_map(|(j,i)| i.map(|i| [j,i]))
                    .collect::<Vec<_>>())
            }).collect::<Result<Vec<_>, String>>()?;
            Ok(json!({"rows":rows}))
        }
        FieldRequest::Extend { points, faces, seeds, point_contacts } => {
            use crate::boundary::ChartSeed;
            if faces.len() != seeds.len() {
                return Err("Invalid chart extension mesh".into());
            }
            let mut mesh = crate::mesh::PolyMesh::new();
            mesh.verts = positions(points);
            for row in faces {
                mesh.add_face(row, 0, None);
            }
            let seeds: Vec<_> = seeds.into_iter().map(|seed| {
                seed.map(|(source, projected, uv)| ChartSeed { source, projected, uv })
            }).collect();
            let out = mesh.extend_charts(&seeds, point_contacts)?;
            let rows: Vec<_> = out.into_iter().enumerate().filter_map(|(i, value)| {
                if seeds[i].is_some() { return None; }
                value.map(|seed| (i, seed.source, seed.uv))
            }).collect();
            Ok(json!({"rows":rows}))
        }
        FieldRequest::BandCharts { cap, walls, source, start } => {
            let sides = walls.into_iter().map(positions).collect::<Vec<_>>();
            let rows = crate::boundary::band_charts(&positions(cap), &sides, &source, start)?;
            Ok(json!({"rows":rows}))
        }
        FieldRequest::Replacement { before, after, vertices, polygons, parents, recessed } => {
            use crate::boundary::{ComponentRemap, FaceBand};
            let count = after.faces.len().saturating_sub(before.faces.len());
            if count < 3 || after.points.len() != before.points.len() + count {
                return Ok(json!({"ring":null}));
            }
            let before = before.into_mesh();
            let after = after.into_mesh();
            let Ok(vertices) = ComponentRemap::new(before.verts.len(), after.verts.len(), &vertices)
                else { return Ok(json!({"ring":[]})); };
            let Ok(faces) = ComponentRemap::new(before.faces.len(), after.faces.len(), &polygons)
                else { return Ok(json!({"ring":[]})); };
            let (donor, band) = match FaceBand::replacement(&before, &after, &vertices, &faces) {
                Ok(None) => return Ok(json!({"ring":null})),
                Err(_) => return Ok(json!({"ring":[]})),
                Ok(Some(pair)) => pair,
            };
            let parents: std::collections::BTreeMap<_,_> = parents.into_iter().collect();
            if polygons.iter().any(|&(j,i)| parents.get(&j) != Some(&i))
                || band.walls.iter().chain([&band.cap]).any(|j| parents.get(j) != Some(&donor))
            {
                return Ok(json!({"ring":[]}));
            }
            let normals = band.wall_normals(&before, donor, &after, recessed, EPS, 1e-12)
                .map(|axes| axes.iter().map(|n| n.to_array()).collect::<Vec<_>>());
            let ring: Vec<_> = band.walls.iter().enumerate()
                .map(|(i,&wall)| (wall, donor, (i + band.start) % band.walls.len())).collect();
            Ok(json!({"ring":ring,"cap":band.cap,"normals":normals,"donor":donor,"start":band.start,"walls":band.walls}))
        }
        FieldRequest::Band { base, source, inset, faces, positions: coords, labels, counts } => {
            let ring = (|| {
                if counts[1] > MAX_ELEMENTS { return None; }
                let ids = crate::boundary::ComponentRemap::new(counts[0], counts[1], &labels).ok()?;
                let rows = faces.iter().map(Vec::as_slice).collect::<Vec<_>>();
                let samples = coords.into_iter().map(positions).collect::<Vec<_>>();
                let band = ids.aligned_band(&base, &positions(source), &rows, &samples, inset, EPS)?;
                Some((band.cap, band.start, band.walls))
            })();
            Ok(json!({"ring":ring}))
        }
        FieldRequest::CopyPlacement { source, count, axis, plane, step, raw } => {
            use crate::spatial::CopyPlacement;
            let source = source.into_mesh();
            if !(2..=32).contains(&count) || source.verts.len().max(source.faces.len()) > 20000/count {
                return Err("invalid copy count or input budget".into());
            }
            let plan = match (axis, plane, step) {
                (Some(i), Some(at), None) if count == 2 => CopyPlacement::reflected(&source.verts, i, at, 1e-6)?,
                (None, None, Some(s)) => CopyPlacement::separate(&source.verts, count, Vec3::from_array(s), 1e-6)?,
                _ => return Err("expected a single copy placement".into()),
            };
            if let Some(raw) = raw {
                let mesh = plan.join_result(&source, raw.into_mesh(), 1e-6, 2e-7)?;
                if axis.is_none() {
                    return Ok(json!({"verified": true}));
                }
                let points: Vec<_> = mesh.verts.into_iter().map(Vec3::to_array).collect();
                let faces: Vec<_> = mesh.faces.into_iter().map(|f| f.verts.to_vec()).collect();
                Ok(json!({"points": points, "faces": faces}))
            } else {
                let offset = crate::spatial::signed_axes(&[plan.offset], [1,-3,2])?;
                let scale = crate::spatial::signed_axes(&[plan.scale], [1,3,2])?;
                Ok(json!({"offset":offset[0].to_array(), "scale":scale[0].to_array()}))
            }
        }
        FieldRequest::ReflectionProof { before, after, uv } => {
            let mut original = before.into_mesh();
            let mut reflected = after.into_mesh();
            let (vertices, map) = crate::spatial::ReflectionChannels::between(&original, &reflected, 0)?;
            let mut result = json!({"vertices": vertices, "corners":map.corners, "edges":map.sides, "axes":map.axes});
            if let Some(values) = uv {
                if values.len() != map.corners.len() || !values.iter().flatten().all(|v| v.is_finite()) {
                    return Err("invalid reflected UV stream".into());
                }
                let mut start = 0;
                for (src, dst) in original.faces.iter_mut().zip(&mut reflected.faces) {
                    let end = start + src.verts.len();
                    src.uvs = values[start..end].to_vec();
                    dst.uvs = map.corners[start..end].iter().map(|&i| values[i]).collect();
                    start = end;
                }
                result["before"] = original.studio_channels(None)?["uv"].clone();
                result["after"] = reflected.studio_channels(None)?["uv"].clone();
            }
            Ok(result)
        }
        FieldRequest::ScaleChange { before, after, initial, revised } => {
            let ratio = crate::spatial::ordered_scale_change(
                &before.into_mesh(), &after.into_mesh(), &positions(initial), &positions(revised), 2e-6,
            );
            Ok(json!({"ratio":ratio.map(Vec3::to_array)}))
        }
        FieldRequest::RigidNormals { before, after, normals, pivot, degrees: [x,y,z] } => {
            let basis = Vec3::euler_xyz_deg_matrix(x,y,z);
            let frame = crate::quad_ring::PointFrame::new(Vec3::from_array(pivot), basis)?;
            let turned = frame.rigid_normals(&positions(before), &positions(after), &positions(normals), 2e-6)?;
            Ok(json!({"basis":basis,"normals":turned.into_iter().map(Vec3::to_array).collect::<Vec<_>>()}))
        }
        FieldRequest::CheckDirections { before, after, basis, tolerance } => {
            let frame = crate::quad_ring::PointFrame::new(Vec3::ZERO, basis)?;
            frame.check_directions(&positions(before), &positions(after), tolerance)?;
            Ok(json!({"verified":true}))
        }
        FieldRequest::RingBasis { axis, degrees } => {
            let (basis, channels) = crate::quad_ring::PointFrame::axis_turn(Vec3::from_array(axis), degrees)?;
            Ok(json!({"basis":basis,"degrees":channels}))
        }
        FieldRequest::TurnBasis { degrees:[x,y,z] } => {
            Ok(json!({"basis":Vec3::euler_xyz_deg_matrix(x,y,z)}))
        }
        FieldRequest::ScaleBasis { axes, factors } => {
            let basis = crate::quad_ring::scale_matrix(axes.map(Vec3::from_array), Vec3::from_array(factors))?;
            Ok(json!({"basis":basis}))
        }
        FieldRequest::VerifyAnchorPoint { actual, expected } => {
            crate::quad_ring::verify_displacements(
                &[Vec3::from_array(expected)], &[Vec3::from_array(actual)], &[0], &[Vec3::ZERO], 1e-10,
            )?;
            Ok(json!({"verified":true}))
        }
        FieldRequest::VertexPatchSources { faces, selected, patches, count } => {
            if count > MAX_ELEMENTS || selected.len() > MAX_ELEMENTS {
                return Err("Vertex patch exceeds mesh budget".into());
            }
            let rows: Vec<_> = faces.iter().map(Vec::as_slice).collect();
            crate::boundary::vertex_patch_sources(&rows, &selected, &patches, count)?;
            Ok(json!({"verified":true}))
        }
        FieldRequest::VertexGridProof { count, faces, selected, parents, flags, patches, replay, output } => {
            if count > MAX_ELEMENTS || faces.len() > MAX_ELEMENTS || selected.len() > count
                || parents.len() > count || replay.points.len() > MAX_ELEMENTS || output.points.len() > MAX_ELEMENTS
                || replay.faces.len() > MAX_ELEMENTS || output.faces.len() > MAX_ELEMENTS
            {
                return Err("Vertex grid exceeds mesh budget".into());
            }
            let rows: Vec<_> = faces.iter().map(Vec::as_slice).collect();
            let sources = crate::boundary::vertex_patch_sources(&rows, &selected, &patches, output.faces.len())?;
            crate::boundary::vertex_grid_proof(count, &rows, &selected, &parents, flags.as_deref(),
                &replay.into_mesh(), &output.into_mesh())?;
            Ok(json!({"verified":true,"sources":sources}))
        }
        FieldRequest::VertexTrims { source, output, selected, parents, size, value, rows, starts, flags, layers,
                                    after, offsets, charts } => {
            let metric = match size.as_str() {
                "percent" => BevelMeasure::Percent,
                "widthMm" => BevelMeasure::Width,
                "depthMm" => BevelMeasure::Depth,
                "amountMm" => BevelMeasure::Offset,
                "absoluteMm" => BevelMeasure::Absolute,
                _ => return Err("Unknown vertex bevel measure".into()),
            };
            let amount = if metric == BevelMeasure::Percent { value } else { value / 1000. };
            let mesh = source.into_mesh();
            let target = output.into_mesh();
            let proof = crate::spatial::VertexTrims::inspect(&mesh, &target,
                &selected, &parents, metric, amount, 2e-6)?;
            let faces: Vec<_> = mesh.faces.iter().map(|face| face.verts.as_slice()).collect();
            let donors = crate::boundary::vertex_trim_donors(
                &faces, &selected, &proof.incident, &rows, &starts, flags.as_deref(), &layers)?;
            let output: Vec<_> = target.faces.iter().map(|face| face.verts.as_slice()).collect();
            let links = crate::boundary::vertex_trim_links(&proof.caps, &donors, &charts,
                &rows, &starts, &after, &offsets, &output)?;
            Ok(json!({"incident":proof.incident, "links":links}))
        }
        FieldRequest::ComparisonFrame { bounds, regions } => {
            let frame = crate::spatial::ComparisonFrame::measure(bounds, &regions)?;
            Ok(json!({"diagonals":frame.diagonals,"center":frame.center.to_array(),"span":frame.span}))
        }
        FieldRequest::RadialMatch { center, diameter, candidates } => {
            use crate::spatial::CircularWitness;
            let source = CircularWitness::new(Vec3::from_array(center), diameter)?;
            let mut found = false;
            for (p, r) in candidates {
                found |= source.matches_mm(&CircularWitness::from_radius(Vec3::from_array(p), r)?)?;
            }
            Ok(json!({"found":found}))
        }
        FieldRequest::RadialRange { target, span, circles } => {
            use crate::spatial::CircularWitness;
            let mut found = false;
            for (p, d) in circles {
                let ring = CircularWitness::new(Vec3::from_array(p), d)?;
                found |= ring.in_range(Vec3::from_array(target), span)?;
            }
            Ok(json!({"found":found}))
        }
        FieldRequest::SupportSpread { clouds, scale, plane } => support_samples::spread(&clouds, scale, plane),
        FieldRequest::SupportClearance { spans } => support_samples::clearance(spans),
        FieldRequest::ExtentBands { boxes, pairs, bands, axis, scale, plane } => {
            use crate::spatial::ExtentBands;
            if boxes.len() > 16384 || bands.len() > 8 || pairs.len() > 65536 {
                return Err("too many relative limits".into());
            }
            let rows = boxes.into_iter().map(|b| ExtentBands::measure(b,scale,&bands))
                .collect::<Result<Vec<_>,_>>()?;
            let (largest, mid, limits) = ExtentBands::reflection_mm(&rows, &pairs, axis)?;
            let side = match plane {
                None => None,
                Some(at) => ExtentBands::separated_mm(rows.as_slice().try_into()
                    .map_err(|_| "expected a pair of components")?, axis, at)?,
            };
            let values = rows.iter().map(|r| json!([r.frame.bounds.min.to_array(),
                r.frame.bounds.max.to_array(), r.frame.center.to_array(), r.frame.longest,
                r.limits])).collect::<Vec<_>>();
            Ok(json!({"rows":values, "plane":mid, "largest":largest, "side":side, "symmetry":limits}))
        }
        FieldRequest::Elevation { points } => {
            let result = crate::spatial::Elevation::measure(&positions(points))?;
            Ok(json!({"section":result.map(|s| json!({"tips":s.tips,"anchors":s.anchors,
                                                      "slope":s.slope,"height":s.height}))}))
        }
        FieldRequest::ElevationOffset { first, tips, anchors, slope, height, seam } => {
            let section = crate::spatial::Elevation { tips, anchors, slope, height };
            let result = section.difference(first, seam)?;
            Ok(json!({"offset":result.map(|o| json!({"tip":o.tip, "difference":o.difference,
                "move":o.delta, "radius":o.radius, "span":o.span, "pin":o.pin}))}))
        }
        FieldRequest::WitnessPixels { rows, points, clip, subpixels } => {
            let pixels = crate::spatial::project_witnesses(&rows, &points, clip, subpixels)?;
            Ok(json!({"pixels":pixels}))
        }
        FieldRequest::WitnessMap { axes, center, lens, size, crop, near } => {
            let view = crate::spatial::WitnessMap::from_view(axes, center, lens, size, crop, near)?;
            Ok(json!({"rows":view.rows, "targetMm":view.target_mm, "spanMm":view.span_mm,
                      "eyeMm":view.eye_mm, "fov":view.fov_degrees, "nearMm":view.near_mm}))
        }
        FieldRequest::WitnessEye { eye, aim, axis, size, fov, near } => {
            let (fit, axes) = crate::spatial::WitnessFit::from_eye(
                crate::math::Vec3::from_array(eye), crate::math::Vec3::from_array(aim),
                axis, size, fov, near,
            )?;
            Ok(json!({"axes":axes, "center":fit.center.to_array(), "inverse":fit.inverse_distance,
                      "scale":fit.scale, "near":fit.near}))
        }
        FieldRequest::WitnessClip { inverse } => {
            let depth = crate::spatial::WitnessFit::clip_depth(inverse.recip(), None)?;
            Ok(json!({"near":depth}))
        }
        FieldRequest::WitnessOverview { low, high, size, frame } => {
            use crate::spatial::WitnessMap;
            let crop = WitnessMap::overview_crop(low, high, size)?;
            if let Some((axes, center, span)) = frame {
                let (view, step) = WitnessMap::overview(axes, center, span, size, crop)?;
                Ok(json!({"crop":crop, "matrix":&view.rows[..2], "step":step}))
            } else {
                Ok(json!({"crop":crop}))
            }
        }
        FieldRequest::WitnessSections { rims } => {
            use crate::spatial::CircularWitness;
            let spans = rims.into_iter().map(|(p, diameter)| {
                CircularWitness::new(Vec3::from_array(p), diameter)?.section_span_mm()
            }).collect::<Result<Vec<_>, String>>()?;
            Ok(json!({"spans":spans}))
        }
        FieldRequest::MountFrame { samples, axes } => {
            use crate::spatial::MountSample;
            let rows = samples.into_iter().map(|(bounds_m, witnesses_mm, separated)| {
                MountSample { bounds_m, witnesses_mm, separated }
            }).collect::<Vec<_>>();
            let (index, center, span) = MountSample::comparison(&rows, axes)?;
            Ok(json!({"index":index, "center":center.to_array(), "span":span}))
        }
        FieldRequest::WitnessRedraw { size, views } => {
            let rows = views.into_iter().map(|view| {
                let [x,y,z,a,b,c,inverse,scale] = view.map(f64::from_bits);
                crate::spatial::WitnessMap::redraw(
                    Vec3::new(x,y,z), Vec3::new(a,b,c), inverse, scale, size as f64,
                )
            }).collect::<Result<Vec<_>, _>>()?;
            Ok(json!({"frames":rows}))
        }
        FieldRequest::SurfaceViews { normal } => {
            let [x,y,z] = normal.map(f64::from_bits);
            let views = crate::spatial::WitnessMap::surface_views(Vec3::new(x,y,z))?;
            Ok(json!({"views":views}))
        }
        FieldRequest::PerspectiveSlope { degrees } => {
            let slope = crate::spatial::WitnessFit::perspective_slope(f64::from_bits(degrees))?;
            Ok(json!({"slope":slope}))
        }
        FieldRequest::SurveyShift { rows } => {
            if rows.len() > MAX_ELEMENTS {
                return Err("Too many survey projections".into());
            }
            let rows: Vec<_> = rows.into_iter().map(|row| row.map(f64::from_bits)).collect();
            let shift = crate::spatial::WitnessSampling::max_step_px(&rows)?;
            Ok(json!({"pixels":shift}))
        }
        FieldRequest::ReviewOrientation { offset } => {
            let delta = Vec3::from_array(offset.map(f64::from_bits));
            let view = crate::spatial::ReviewOrientation::from_offset(delta)?;
            Ok(json!({"axes":view.axes, "back":view.back, "left":view.left, "leftQuarter":view.left_quarter}))
        }
        FieldRequest::DetailExtent { lengths, edit, single } => {
            let [diagonal, scene] = lengths.map(f64::from_bits);
            let extent = crate::spatial::WitnessFit::detail_extent(diagonal, scene, edit, single)?;
            Ok(json!({"extent":extent}))
        }
        FieldRequest::ReviewDolly { lens } => {
            let [size, scale, inverse] = lens.map(f64::from_bits);
            let rows = crate::spatial::WitnessFit::dolly(size, scale, inverse)?;
            Ok(json!({"rows":rows}))
        }
        FieldRequest::SurfaceOrder { mesh, solids } => {
            let rows = crate::spatial::SurfaceOrder::measure(&positions(mesh.points), &mesh.faces, solids)?;
            Ok(json!({"mm":rows.grid.mm,"cells":rows.grid.cells,"bounds":rows.grid.bounds,
                      "rings":rows.rings,"order":rows.order,"solids":rows.solids}))
        }
        FieldRequest::SurfaceCells { mesh } => {
            let rows = crate::spatial::SurfaceCells::measure(&positions(mesh.points), &mesh.faces)?;
            Ok(json!({"mm":rows.mm,"cells":rows.cells,"starts":rows.starts,"bounds":rows.bounds}))
        }
        FieldRequest::SharedBounds { cells } => {
            Ok(json!({"bounds":crate::spatial::SurfaceCells::shared_bounds(&cells)?}))
        }
        FieldRequest::TerminalAlignment { bounds, pairs } => {
            let scene = crate::spatial::Envelope::measure(bounds.map(Vec3::from_array))?;
            let mut diameters = Vec::with_capacity(pairs.len());
            let rows = pairs.into_iter().map(|pair| {
                let terminals = pair.map(|(center,normal,radius,sectors,size)| crate::spatial::Terminal {
                    center:Vec3::from_array(center), normal:Vec3::from_array(normal), radius, sectors,
                    size:Vec3::from_array(size),
                });
                let result = scene.terminal_alignment(&terminals)?;
                let diameter = |t: &crate::spatial::Terminal| {
                    crate::spatial::CircularWitness::from_radius(t.center,t.radius).map(|w| w.diameter)
                };
                diameters.push([diameter(&terminals[0])?,diameter(&terminals[1])?]);
                Ok(result)
            }).collect::<Result<Vec<_>, String>>()?;
            Ok(json!({"alignments":rows,"diameters":diameters}))
        }
        FieldRequest::PairedCenters { pairs, singles } => {
            let Some(p) = crate::spatial::PairedCenters::inspect(&pairs, &singles)? else {
                return Ok(json!({"axis":null}));
            };
            Ok(json!({"axis":p.axis,"plane":p.plane,"same":p.same_side,"missing":p.missing}))
        }
        FieldRequest::InspectionFrames { bounds, limits } => {
            let scene = crate::spatial::Envelope::measure(bounds.map(Vec3::from_array))?;
            let rows = limits.iter().map(|points| {
                let f = scene.inspection_frame(points)?;
                Ok((f.center, f.direction, f.span, f.bucket))
            }).collect::<Result<Vec<_>, String>>()?;
            Ok(json!({"frames":rows}))
        }
        FieldRequest::MountGaps { bounds, mounts } => {
            let scene = crate::spatial::Envelope::measure(bounds.map(Vec3::from_array))?;
            let gaps = mounts.into_iter().map(|[a,b]| scene.mount_gap(a,b)).collect::<Result<Vec<_>, _>>()?;
            Ok(json!({"gaps":gaps}))
        }
        FieldRequest::AnnularLips { mesh } => {
            let lips = crate::quad_ring::annular_lips(&positions(mesh.points), &mesh.faces)?;
            let rows: Vec<_> = lips.into_iter().map(|lip| {
                (lip.center.to_array(), lip.normal.to_array(), lip.radius, lip.vertices)
            }).collect();
            Ok(json!({"lips":rows}))
        }
        FieldRequest::GridTransfer { source, previous, stored, donors, normals, charts, selected } => {
            let out = crate::box_grid::transfer_grid(
                &source.into_mesh(), &previous.into_mesh(), &stored.into_mesh(),
                &donors, &normals, &charts, &selected,
            )?;
            Ok(json!({"original":out.original,"points":out.points,"faces":out.faces,
                      "edges":out.edges,"uv":out.uv}))
        }
        FieldRequest::RadialSection { points, result } => {
            let section = crate::box_grid::RadialSection::new(points)?;
            let Some((mesh, steps, normals)) = result else {
                return Ok(json!({"profile":section.profile,"angle":std::f64::consts::TAU}));
            };
            let output = section.inspect(&mesh.into_mesh(), steps, &normals)?;
            Ok(json!({"stations":output.stations,"edges":output.edges,"corners":output.corners}))
        }
        FieldRequest::VerifyDraw { mesh, before, after } => {
            if mesh.faces.iter().flatten().any(|&v| v >= mesh.points.len()) {
                return Err("Unknown polygon vertex".into());
            }
            crate::boundary::verify_draw_replacement(&mesh.into_mesh(), &before, &after)?;
            Ok(json!({"checked":true}))
        }
        FieldRequest::StoredQuads { mesh, normals } => {
            crate::box_grid::check_stored_quads(&mesh.into_mesh(), &normals)?;
            Ok(json!({"checked":true}))
        }
        FieldRequest::SkinPanels { source, edge, radius, stored, normals, charts } => {
            let source = source.into_mesh();
            let fields = panel_fields(&source, charts)?;
            let (addresses, layers) = crate::box_grid::skin_panels(
                &source, edge, radius, &stored.into_mesh(), &normals, &fields,
            )?;
            Ok(json!({"addresses":addresses,"parents":layers.parents,"uv":layers.uv}))
        }
        FieldRequest::BoxChamfer { source, stored, charts, amount } => {
            let source = source.into_mesh();
            let fields = panel_fields(&source, charts)?;
            let (stations, layers) = crate::box_grid::chamfer_panels(
                &source, &stored.into_mesh(), &fields, amount,
            )?;
            Ok(json!({"stations":stations,"parents":layers.parents,"normals":layers.normals,"uv":layers.uv}))
        }
        FieldRequest::BoxSlot { source, charts, deep, result } => {
            let source = source.into_mesh();
            let plan = crate::box_grid::ThroughSlot::plan(&source, &charts, deep)?;
            let Some((stored, tags, slots)) = result else {
                return Ok(json!({"centerM":plan.center,"sizeM":plan.extent}));
            };
            let fields = panel_fields(&source, charts)?;
            let tags = tags.into_iter().map(|[t]| t).collect::<Vec<_>>();
            let out = plan.inspect(&stored.into_mesh(), &fields, &tags, &slots)?;
            Ok(json!({"addresses":out.addresses,"cuts":out.cuts,"retained":out.retained,
                      "parents":out.layers.parents,"normals":out.layers.normals,"uv":out.layers.uv}))
        }
        FieldRequest::OpenBoxShell { source, stored, normals, thickness } => {
            let result = crate::box_grid::open_box_shell(
                &source.into_mesh(), &stored.into_mesh(), &normals, 1, thickness,
            )?;
            Ok(json!({"walls":result.walls, "stations":result.stations,
                      "donors":result.donors, "rim":result.rim}))
        }
        FieldRequest::BackLoops { source, loops } => {
            use crate::boundary::{BackingLoop, back_loops};
            if source.points.len() > MAX_ELEMENTS || source.faces.len() > MAX_ELEMENTS
                || loops.iter().map(|(_,_,inner,_)|inner.len()).sum::<usize>() > MAX_ELEMENTS {
                return Err("panel closure exceeds the mesh limit".into());
            }
            let caps = loops.into_iter().map(|(perimeter, offsets, inner, reverse)| BackingLoop {
                perimeter, inner, reverse,
                offsets: offsets.map(|steps| steps.into_iter().map(Vec3::from_array).collect()),
            }).collect();
            let shell = back_loops(source.into_mesh(), caps, 1e-10, 0.99999)?;
            let points: Vec<_> = shell.verts.iter().map(|v| v.to_array()).collect();
            let faces: Vec<_> = shell.faces.iter().map(|f| f.verts.as_slice()).collect();
            Ok(json!({"points":points, "faces":faces}))
        }
        FieldRequest::BoxMotion { original, previous, stored, path, transform, centered } => {
            use crate::box_grid::BoxMotion;
            let motion = match (path, transform) {
                (Some([start, end]), None) if !centered => BoxMotion::Segment {
                    start: Vec3::from_array(start), end: Vec3::from_array(end),
                },
                (None, Some([scale, shift])) => BoxMotion::Smooth {
                    scale: Vec3::from_array(scale), shift: Vec3::from_array(shift), centered,
                },
                _ => return Err("expected one box transform".into()),
            };
            motion.check(original.map(Vec3::from_array), previous.map(Vec3::from_array),
                         stored.map(Vec3::from_array))?;
            Ok(json!({"checked":true}))
        }
        FieldRequest::StudyDetailFrame { bounds_mm } => {
            use crate::spatial::{Envelope, MetricConversion, SampleFrame};
            let mm = bounds_mm.map(f64::from_bits);
            let mut metres = [0.; 6];
            MetricConversion::MillimetresByDivision.convert(&mm, &mut metres)?;
            let [x, y, z, u, v, w] = metres;
            let bounds = Envelope::measure([Vec3::new(x, y, z), Vec3::new(u, v, w)])?;
            let span = SampleFrame::detail_span(bounds.size.len(), 0., 1.22, 0., None)?
                .filter(|&width| width >= 1e-6).ok_or("No detail extent.")?;
            Ok(json!({"center":bounds.center.to_array().map(f64::to_bits),
                      "span":span.to_bits(), "left":mm[0] + mm[3] < 0.}))
        }
        FieldRequest::CutTagSources { base, outputs, placements, material, donors, tools } => {
            let tool = crate::primitives::make_box(1., 1., 1., 1);
            let (repeats, rows) = cut_tag_sources(base, outputs, placements, material,
                                                  &donors, &tools, tool.faces.len())?;
            let sides: Vec<Vec<_>> = tool.faces.iter()
                .map(|face| face.tags.iter().map(|tag| tag.as_str()).collect()).collect();
            Ok(json!({"repeats":repeats, "rows":rows, "sides":sides}))
        }
        FieldRequest::ReductionBudget { pairs, fraction } => {
            let triangles = crate::spatial::ReductionCharts::paired_budget(pairs, fraction)?;
            Ok(json!({"triangles":triangles}))
        }
        FieldRequest::ReductionCharts { source, target, texels, directions, lattice, patches } => {
            if source.faces.len() > 96 || source.points.len() > 98 {
                return Err("Reduction exceeds the bounded chart domain".into());
            }
            let charts = crate::spatial::ReductionCharts::recover(
                &source.points, &source.faces, &texels, &target.points, &target.faces,
                &directions, lattice, patches,
            )?;
            Ok(json!({"points": charts.vertices, "regions": charts.regions, "samples": charts.samples, "sides": charts.sides}))
        }
        FieldRequest::LocalAnchor { bounds, point, axes } => {
            let frame = crate::spatial::Envelope::measure(bounds.map(Vec3::from_array))?;
            let local = frame.local_anchor(Vec3::from_array(point), axes, 1e-10)?;
            Ok(json!({"local":local.to_array()}))
        }
        FieldRequest::ChangedAnchor { points, point, previous } => {
            let xyz = positions(points);
            let frame = crate::spatial::Envelope::measure(xyz.iter().copied())?;
            crate::spatial::Envelope::check_relative_storage(&xyz, Vec3::from_array(point), 2e-6)?;
            let local = frame.changed_anchor(Vec3::from_array(point), previous.map(Vec3::from_array), 1e-8, 1e-10)?;
            Ok(json!({"local":local.to_array()}))
        }
        FieldRequest::DrawWinding { points, normals, triangles } => {
            crate::quad_refine::check_corner_winding(&points, &normals, &triangles, true)?;
            Ok(json!({"verified":true}))
        }
        FieldRequest::FlatSamples { rings, normals, tolerance } => {
            crate::quad_ring::PointFrame::check_flat_samples(&rings, &normals, tolerance)?;
            Ok(json!({"verified":true}))
        }
        FieldRequest::DirectionDelta { before, after, basis } => {
            let frame = crate::quad_ring::PointFrame::new(Vec3::ZERO, basis)?;
            let (rows, peak) = frame.direction_delta(&positions(before), &positions(after))?;
            Ok(json!({"normals":rows.into_iter().map(Vec3::to_array).collect::<Vec<_>>(), "peak":peak}))
        }
        FieldRequest::ObjectMotion { mut channels, delta, degrees, factors } => {
            match (delta, degrees, factors) {
                (Some(d), None, None) => {
                    for (v, offset) in channels.translate.iter_mut().zip(d) { *v += offset; }
                }
                (None, Some(turn), None) => channels.turn(turn)?,
                (None, None, Some(s)) => {
                    for (v, factor) in channels.scale.iter_mut().zip(s) { *v *= factor; }
                }
                _ => return Err("Expected exactly one whole-part motion.".into()),
            }
            channels.frame()?;
            Ok(json!({"channels": channels}))
        }
        FieldRequest::FreezeChannels { channels, mask, points, normals, pivot } =>
            freeze_channels(channels, mask, points, normals, pivot),
        FieldRequest::CheckFrozen { channels, local, world } => {
            channels.frame()?;
            let frame = channels.placement()?;
            let basis = crate::quad_ring::PointFrame::reflected_xzy(channels.rotate)?;
            let agrees = |v: Vec3, w, eps| v.is_finite() && (v - Vec3::from_array(w)).len() <= eps;
            if local.points.len() != world.points.len() || local.normals.len() != world.normals.len()
                || !local.points.into_iter().chain([local.pivot]).zip(world.points.into_iter().chain([world.pivot]))
                    .all(|(p, q)| agrees(frame.apply_point(Vec3::from_array(p)), q, 1e-9))
                || !local.normals.into_iter().zip(world.normals).all(|(n, m)|
                    agrees(oriented_normal(Vec3::from_array(n), channels.scale).mul_mat3(&basis), m, 1e-5))
            {
                return Err("Saved local mesh, pivot or normals no longer match the evaluated part.".into());
            }
            Ok(json!({"verified":true}))
        }
        FieldRequest::ChannelBasis { degrees } => {
            let basis = crate::quad_ring::PointFrame::reflected_xzy(degrees)?;
            Ok(json!({"basis":basis}))
        }
        FieldRequest::CheckTurn { before, after, groups, pivot, basis } => {
            let frame = crate::quad_ring::PointFrame::new(Vec3::from_array(pivot), basis)?;
            let errors = frame.check_turn_groups(&positions(before), &positions(after), &groups, 2e-6)?;
            Ok(json!({"errors":errors}))
        }
        FieldRequest::SeatedQuad { panel, face, fitting, tolerance } => {
            let seat = crate::quad_ring::seated_quad(&panel.into_mesh(), face, &fitting.into_mesh(), tolerance)?;
            Ok(json!({"seat":seat}))
        }
        FieldRequest::CheckMount { actual, expected, frames, tolerance } => {
            crate::spatial::check_mount(Vec3::from_array(actual), Vec3::from_array(expected),
                                       frames, tolerance, 2e-6)?;
            Ok(json!({"verified":true}))
        }
        FieldRequest::ReachPlane { source, origin, frame, fraction } => {
            let origin = Vec3::from_array(origin);
            let placement = crate::quad_ring::PointFrame::new(Vec3::ZERO, frame)?;
            let (face, points, faces) = crate::spatial::reach_plane(
                &source.into_mesh(), origin, placement.placed_point(Vec3::Z),
                fraction, [0.0001, 0.15], 0.94,
            )?;
            Ok(json!({"face":face,"points":points,"faces":faces}))
        }
        FieldRequest::FitCage { before, after } => {
            let frame = crate::spatial::RelativeCage::fit(&positions(before), &positions(after))?;
            Ok(json!({"scale":frame.scale,"offset":frame.offset,"sections":frame.sections}))
        }
        FieldRequest::BindCage { target, scale, offset, sections } => {
            let frame = crate::spatial::RelativeCage { scale, offset, sections };
            let rows = frame.replay(&positions(target))?;
            Ok(json!({"points":rows.into_iter().map(Vec3::to_array).collect::<Vec<_>>()}))
        }
        FieldRequest::PlaceCage { size, center, sections } => {
            let rows = crate::spatial::RelativeCage::place(
                &sections, Vec3::from_array(size), Vec3::from_array(center))?;
            Ok(json!({"points":rows.into_iter().map(Vec3::to_array).collect::<Vec<_>>()}))
        }
        FieldRequest::MetricEdit { points, scale, shift, region } => {
            let (ids, rows) = crate::spatial::metric_edit(
                &positions(points), Vec3::from_array(scale), Vec3::from_array(shift),
                region.map(|pair|pair.map(Vec3::from_array)), 1e-7, 1e4)?;
            Ok(json!({"ids":ids,"points":rows.into_iter().map(Vec3::to_array).collect::<Vec<_>>()}))
        }
        FieldRequest::DetectBands { profiles, supports } => {
            let Some((bands,order)) = crate::spatial::CrossBands::detect(&profiles,&supports)?
                else { return Ok(json!({"matched":false})); };
            Ok(json!({"matched":true,"width":bands.width,"middle":bands.middle,"order":order}))
        }
        FieldRequest::SplitBands { rows, width, middle } => {
            let bands = crate::spatial::CrossBands { width, middle };
            Ok(json!({"rows":bands.stations(rows)?}))
        }
        FieldRequest::JoinBands { pieces, width, middle } => {
            let bands = crate::spatial::CrossBands { width, middle };
            let parts = pieces.into_iter().map(SelectionMesh::into_mesh).collect::<Vec<_>>();
            Ok(section_result(bands.join(&parts)?))
        }
        FieldRequest::SectionGrid { rows, closed } =>
            Ok(section_result(crate::spatial::section_grid(&rows,closed)?)),
        FieldRequest::BoxGrid { size, center } =>
            Ok(section_result(crate::spatial::box_grid(Vec3::from_array(size),Vec3::from_array(center))?)),
        FieldRequest::SectionSolid { source, thickness } =>
            Ok(section_result(crate::spatial::section_solid(&source.into_mesh(),thickness)?)),
        FieldRequest::PartitionCaps { source, ids, groups } => {
            let faces = crate::spatial::FacePatch::partition(&source.into_mesh(), &ids, &groups, EPS, 0.00025)?;
            Ok(json!({"faces":faces}))
        }
        FieldRequest::QuadFan { source, base, count, labels, points, faces, uv } => {
            let values = crate::spatial::quad_fan_uv(source.map(Vec3::from_array), base, (count, &labels),
                                                    &positions(points), faces, uv, EPS);
            Ok(json!({"values":values}))
        }
        FieldRequest::SampleProfile { points, axes, region, samples, fade } => {
            let shifts = crate::spatial::profile_offsets(&positions(points), axes, region, &samples, fade, 0.01)?;
            Ok(json!({"shifts":shifts.into_iter().map(|(i,d)|(i,d.to_array())).collect::<Vec<_>>()}))
        }
        FieldRequest::CheckSupport { source, seed, expected, layers, diagonal } => {
            let mesh = source.into_mesh();
            let strip = crate::spatial::SupportRemoval::inspect(&mesh, seed, expected.as_deref(), 12)?;
            let refusal = layers.layers().check(&mesh,&strip).err();
            let relative = diagonal.map(|bits| (f64::from_bits(bits), 0.1));
            let (raw, display, close) = strip.deviation_report(1000., 3, 0.5, relative)?;
            Ok(json!({"ids":strip.patch.ids,"faces":strip.replacement,"errorMm":raw,
                      "displayMm":display,"withinDisplayLimit":close,
                      "cycle":strip.loop_ids,"refusal":refusal}))
        }
        FieldRequest::RemovedBand { source, target, before, after, points, faces, layers } => {
            let band = crate::spatial::RemovedBand { before:&before, after:&after,
                points:&points, faces:&faces, layers:layers.layers() };
            Ok(json!({"rows":band.donors(&source.into_mesh(), &target.into_mesh(), 12)?}))
        }
        FieldRequest::FacePatch { source, ids, target, rings } => {
            use crate::spatial::FacePatch;
            let mesh = source.into_mesh();
            let patch = match target {
                Some(at) => FacePatch::around(&mesh, Vec3::from_array(at), ids.as_deref(), rings.unwrap_or(0))?,
                None => FacePatch::read(&mesh, ids.as_deref().ok_or("Missing source faces")?)?,
            };
            Ok(json!({"ids":patch.ids, "vertices":patch.vertices, "faces":patch.faces,
                      "edges":crate::spatial::patch_boundary(&patch.faces)}))
        }
        FieldRequest::SurfaceBends { points, rows, span } => {
            let refs=rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let m=crate::spatial::SurfaceBends::read(&positions(points),&refs,[-1,2,-3])?;
            if let Some(span) = span {
                let report = m.candidates(span)?;
                return Ok(json!({"folds":report.folds,"edges":report.edges}));
            }
            Ok(json!({"folds":m.folds.into_iter().map(|(i,a)|(i,a.to_degrees())).collect::<Vec<_>>(),
                      "edges":m.edges.into_iter().map(|(e,d,a)|(e,d,a.to_degrees())).collect::<Vec<_>>()}))
        }
        FieldRequest::PeerPoints { source, target, mirrored } => {
            Ok(json!({"mapping":crate::spatial::peer_points(&positions(source),&positions(target),mirrored)?}))
        }
        FieldRequest::PeerPolygons { rows, faces, forward, reverse } => {
            let from=rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let to=faces.iter().map(Vec::as_slice).collect::<Vec<_>>();
            Ok(json!({"matches":crate::spatial::peer_polygons(&from,&to,&forward,&reverse)?}))
        }
        FieldRequest::SurfaceLandmarks { groups } => {
            let mut centers=Vec::with_capacity(groups.len());
            for group in groups { centers.push(crate::spatial::landmark_center(&group)?.to_array()); }
            Ok(json!({"centers":centers}))
        }
        FieldRequest::SelectedPolygon { faces, ids } => {
            if ids.len() > MAX_ELEMENTS || faces.iter().map(Vec::len).sum::<usize>() > 4_000_000 {
                return Err("Polygon selection exceeds the mesh budget".into());
            }
            let (face, corners) = crate::spatial::selected_polygon(&faces, &ids)?;
            Ok(json!({"face":face, "corners":corners}))
        }
        FieldRequest::RoundedRings { mesh } => {
            if mesh.points.len() > MAX_ELEMENTS || mesh.faces.iter().map(Vec::len).sum::<usize>() > 4_000_000 {
                return Err("Rounded surface exceeds the mesh budget".into());
            }
            let xyz: Vec<_> = mesh.points.into_iter().map(Vec3::from_array).collect();
            let (points, rings) = crate::spatial::SurfaceOrder::rounded_rings(&xyz, &mesh.faces)?;
            Ok(json!({"points":points, "rings":rings}))
        }
        FieldRequest::SupportSpan { faces, ids } => support_samples::span(&faces, &ids),
        FieldRequest::LocateSpan { faces, labels, corners } => support_samples::locate(&faces, &labels, corners),
        FieldRequest::QuadLattice { projection } => {
            let cell = crate::spatial::QuadLattice::unit_cell();
            if let Some((front, layers, visible)) = projection {
                Ok(json!({"corners":cell.project(front, &layers, &visible)?}))
            } else {
                Ok(json!({"corners":cell.corners, "ring":cell.ring}))
            }
        }
        FieldRequest::LayerWalls { stride, front, walls } => {
            if front.len() > 20_000 || walls.len() > 20_000 || front.iter().any(|q| q.len() != 4) {
                return Err("Invalid layer dimensions".into());
            }
            Ok(json!({"donors":crate::spatial::layer_walls(stride, &front, &walls)?}))
        }
        FieldRequest::SplitLabels { source, faces } => {
            if source.len() > 4_000_000 {
                return Err("Too many split labels".into());
            }
            if let Some(rows) = faces {
                if rows.iter().map(Vec::len).sum::<usize>() > 4_000_000 {
                    return Err("Too many split corners".into());
                }
                Ok(json!({"edges":crate::spatial::source_boundary(&source, &rows)?}))
            } else {
                Ok(json!({"indices":crate::spatial::repeated_vertices(&source)}))
            }
        }
        FieldRequest::DirectionAngles { axis, right } => {
            let vec = |row: [u64; 3]| Vec3::from_array(row.map(f64::from_bits));
            let lateral = right.map(|v| (vec(v), 0.55));
            let angles = crate::spatial::WitnessMap::direction_angles(vec(axis), lateral)?;
            Ok(json!({"angles":angles}))
        }
        FieldRequest::ProjectedViews { scene, focus, motion } => {
            let unpack = |row: [u64; 3]| row.map(f64::from_bits);
            // Direction keys follow the established lexical tie order.
            let names = ["back", "bottom", "front", "left", "right", "top"];
            let picks = crate::spatial::projected_views(
                scene.map(unpack), focus.map(unpack), unpack(motion),
                [[3, 4], [1, 5], [2, 0]], [0.001, 1.35, 0.15],
            )?;
            Ok(json!({"views": picks.map(|(key, _)| names[key]), "spans": picks.map(|(_, span)| span)}))
        }
        FieldRequest::FocusFrame { sample, probe } => {
            let [x, y, z, span] = sample.map(f64::from_bits);
            let (units, factor) = if probe { (1., 3.) } else { (1000., 1350.) };
            let (at, size) = crate::spatial::SampleFrame::report([x, y, z], span, units, factor, 1.)?;
            Ok(json!({"at":at, "span":size}))
        }
        FieldRequest::FocusOverlap { pair } => {
            let [a, b] = pair.map(|row| row.map(f64::from_bits));
            let (near, local, wider, crop) = crate::spatial::SampleFrame::revisit(a, b, 0.42, 4., 1.25)?;
            Ok(json!({"near":near, "local":local, "wider":wider, "crop":crop}))
        }
        FieldRequest::SampleLandmarks { points, center, world } => {
            use crate::spatial::{landmark_center, quantized_landmarks};
            if points.is_empty() || points.len() > MAX_ELEMENTS {
                return Err("Invalid landmark count".into());
            }
            let rows: Vec<_> = points.into_iter().map(|p| p.map(f64::from_bits)).collect();
            let samples = if center {
                let units = if world { 1000. } else { 1. };
                quantized_landmarks(&[landmark_center(&rows)?.to_array()], units, 100.)?
            } else {
                quantized_landmarks(&rows, 1000., 1000.)?
            };
            Ok(json!({"samples":samples}))
        }
        FieldRequest::DetailSizes { scene, sizes } => {
            if sizes.len() > 64 {
                return Err("Invalid detail sample count".into());
            }
            let rows: Vec<_> = sizes.into_iter().map(f64::from_bits).collect();
            let large = crate::spatial::WitnessGap::above_fraction(f64::from_bits(scene), &rows, 0.42)?;
            Ok(json!({"large":large}))
        }
        FieldRequest::DetailFrame { center, extent, scene, parent } => {
            use crate::spatial::SampleFrame;
            let size = f64::from_bits(extent);
            let span = match (scene.map(f64::from_bits), parent.map(f64::from_bits)) {
                (None, None) => Some(size),
                (Some(full), None) => SampleFrame::detail_span(size, full, 1.18, 0.045, None)?,
                (Some(full), Some(outer)) =>
                    SampleFrame::detail_span(size, full, 3., 0.04, Some((outer, 0.7, 0.25)))?,
                _ => return Err("Missing detail scene".into()),
            };
            let Some(span) = span else { return Ok(json!({"frame":null})) };
            let point = center.map(f64::from_bits);
            let (at, display) = SampleFrame::detail_report(point, span, 1000., 2)?;
            let (fine, width) = SampleFrame::detail_report(point, span, 1000., 3)?;
            Ok(json!({"frame":{"at":at,"display":display,"span":span.to_bits(),"fine":fine,"width":width}}))
        }
        FieldRequest::LinkedPosition { values } => {
            let result = crate::spatial::decimal_measurements(&values.map(f64::from_bits), 12)?;
            Ok(json!({"values":result.into_iter().map(f64::to_bits).collect::<Vec<_>>()}))
        }
        FieldRequest::DimensionValues { values } => {
            if values.is_empty() || values.len() > 32 {
                return Err("Invalid primitive dimensions".into());
            }
            let rows: Vec<_> = values.into_iter().map(f64::from_bits).collect();
            let result = crate::spatial::decimal_measurements(&rows, 9)?;
            Ok(json!({"values":result.into_iter().map(f64::to_bits).collect::<Vec<_>>()}))
        }
        FieldRequest::MotionSpan { delta, radius } => {
            let movement = Vec3::from_array(delta.map(f64::from_bits));
            let span = crate::spatial::SampleFrame::motion_span(
                movement, 1e-5, f64::from_bits(radius), 4000.)?;
            Ok(json!({"span":span}))
        }
        FieldRequest::InspectionRows { points, lengths, fine, patch } => {
            use crate::spatial::{quantized_landmarks, WitnessGap};
            if points.len() > MAX_ELEMENTS {
                return Err("Invalid inspection count".into());
            }
            let rows: Vec<_> = points.into_iter().map(|p| p.map(f64::from_bits)).collect();
            if patch {
                if fine || lengths.is_some() {
                    return Err("Unexpected patch measurements".into());
                }
                let samples = quantized_landmarks(&rows, 1000., 10_000.)?;
                return Ok(json!({"patchMm":samples}));
            }
            let samples = quantized_landmarks(&rows, 1000., if fine { 100_000. } else { 100. })?;
            let long = if let Some(bits) = lengths {
                if bits.len() != rows.len() + 1 {
                    return Err("Invalid inspection lengths".into());
                }
                let values: Vec<_> = bits.into_iter().map(f64::from_bits).collect();
                WitnessGap::above_fraction(values[0], &values[1..], 0.15)?
            } else {
                Vec::new()
            };
            Ok(json!({"samples":samples, "long":long}))
        }
        FieldRequest::LeafAlignment { leaf, references } => {
            if references.len() > MAX_ELEMENTS {
                return Err("Invalid reference count".into());
            }
            let decode = |rows: [[u64; 3]; 2]| rows.map(|row| row.map(f64::from_bits));
            let leaf = decode(leaf);
            let mut targets = Vec::with_capacity(references.len());
            for reference in references {
                let [centre, min, max, before, after] =
                    crate::spatial::WitnessMap::leaf_alignment(leaf, decode(reference))?;
                targets.push(json!({
                    "Centre": centre, "Minimum": min, "Maximum": max,
                    "Before": before, "After": after,
                }));
            }
            Ok(json!({"targets": targets}))
        }
        FieldRequest::RegionMark { pixel, previous, surface } => {
            let marked = crate::spatial::WitnessMap::region_mark(
                pixel, &previous, surface.map(f64::from_bits),
            )?;
            Ok(json!({"surfaceMm":marked}))
        }
        FieldRequest::NearbySamples { query, samples } => {
            use crate::spatial::WitnessGap;
            if samples.is_empty() || samples.len() > MAX_ELEMENTS {
                return Err("Invalid sample count".into());
            }
            let [x, y, z, span] = query.map(f64::from_bits);
            let center = Vec3::from_array([x, y, z]);
            for row in samples {
                let [a, b, c, size] = row.map(f64::from_bits);
                if WitnessGap::within_footprint(center, Vec3::from_array([a, b, c]), [span, size], 0.5)? {
                    return Ok(json!({"nearby":true}));
                }
            }
            Ok(json!({"nearby":false}))
        }
        FieldRequest::WitnessTicks { pairs } => {
            use crate::spatial::WitnessGap;
            if !(1..=100_000).contains(&pairs.len()) {
                return Err("Invalid displacement samples".into());
            }
            let offsets = pairs.into_iter().map(|pair| {
                let [a,b] = pair.map(|row| Vec3::from_array(row.map(f64::from_bits)));
                WitnessGap::measure(a, b, 0.)?.ticks(1e9)
            }).collect::<Result<Vec<_>, String>>()?;
            Ok(json!({"offsets":offsets}))
        }
        FieldRequest::AxisChange { ratios, axis, sign } => {
            let yes = crate::spatial::MotionProfile::axis_change(ratios.map(f64::from_bits), axis, sign, 1e-5);
            Ok(json!({"matches":yes}))
        }
        FieldRequest::MotionProfile { size, samples } => {
            use crate::spatial::MotionProfile;
            let xyz = |row: [u64; 3]| Vec3::from_array(row.map(f64::from_bits));
            let size = xyz(size);
            let shape = MotionProfile::proportions(size, 2);
            let mut reply = json!({"proportions":shape});
            if let Some(data) = samples {
                let profile = MotionProfile::measure(
                    size, xyz(data.center), &data.points.into_iter().map(xyz).collect::<Vec<_>>(),
                    &data.offsets.into_iter().map(xyz).collect::<Vec<_>>(), data.scale.map(f64::from_bits), 5,
                )?;
                reply["translation"] = json!(profile.translation);
                reply["region"] = json!(profile.region);
                reply["scale"] = json!(profile.scale);
            }
            Ok(reply)
        }
        FieldRequest::OwnerChanges { before, after, count } => {
            if count > 65536 {
                return Err("Too many owner labels".into());
            }
            let changes = before.into_state().changes(&after.into_state(), count, 1000., 0.001)?;
            let rows = changes.into_iter().map(|row| json!({
                "counts":row.counts, "same":row.same_loops, "movement":row.movement,
                "points":row.retired_points, "faces":row.retired_faces,
            })).collect::<Vec<_>>();
            Ok(json!({"rows":rows}))
        }
        FieldRequest::PolygonScope { rows, faces, points, edges, probes } => {
            if probes.len() > 6 {
                return Err("Too many locator probes".into());
            }
            let scope = crate::spatial::PolygonScope::collect(&rows, faces, &points, &edges, &probes)?;
            Ok(json!({"faces":scope.faces,"points":scope.points,"matches":scope.matches}))
        }
        FieldRequest::BoxNeighbors { boxes, parents, selected } => {
            if boxes.len().saturating_mul(selected.len()) > 16_777_216 {
                return Err("Neighbor request too large".into());
            }
            let bounds: Vec<_> = boxes.into_iter().map(|[lo, hi]| crate::math::Aabb {
                min: Vec3::from_array(lo), max: Vec3::from_array(hi),
            }).collect();
            let indices = crate::spatial::box_neighbors(&bounds, &parents, &selected, 6)?;
            Ok(json!({"indices":indices}))
        }
        FieldRequest::EdgeHint { bounds, centers, directions } => {
            let at = |i: usize| crate::spatial::EdgeHint {
                midpoint: Vec3::from_array(centers[i]),
                direction: Vec3::from_array(directions[i]),
            };
            let aligned = at(0).nearby(&at(1), bounds.map(Vec3::from_array), 0.94, 0.25)?;
            Ok(json!({"aligned":aligned}))
        }
        FieldRequest::SpanErrors { reference, others } => {
            let mut spans=Vec::with_capacity(others.len());
            for other in positions(others) {
                spans.push(crate::spatial::Envelope::relative_span_error(crate::math::Vec3::from_array(reference),other,1e-6)?);
            }
            Ok(json!({"errors":spans}))
        }
        FieldRequest::CreaseComparison { rows, spans, samples } => {
            if rows.len() > MAX_ELEMENTS || samples[0].len() + samples[1].len() > 12 {
                return Err("Invalid crease comparison batch".into());
            }
            let mut results = Vec::with_capacity(rows.len());
            for (face, peer, angles, edge) in rows {
                results.push(crate::spatial::CreaseEvidence::compare(
                    &face, &peer, &samples[usize::from(edge)], angles, spans,
                )?);
            }
            Ok(json!({"measurements":results}))
        }
        FieldRequest::NearbyFaces { mesh, anchor, arch } => {
            if anchor.len() > MAX_ELEMENTS || mesh.points.len() > MAX_ELEMENTS
                || mesh.faces.len() > MAX_ELEMENTS {
                return Err("Panel selection exceeds the mesh budget".into());
            }
            let bounds = crate::spatial::Envelope::measure(positions(anchor))?;
            let faces = bounds.nearby_faces(&positions(mesh.points), &mesh.faces, arch)?;
            Ok(json!({"faces": faces}))
        }
        FieldRequest::CreaseEvidence { rows, radius } => {
            let mut results=Vec::with_capacity(rows.len());
            for (face,peer,samples,weight) in rows {
                let r=crate::spatial::CreaseEvidence::read(&face,&peer,&positions(samples),radius,weight)?;
                results.push((r.projected_area,r.first,r.weight));
            }
            Ok(json!({"measurements":results}))
        }
        FieldRequest::GrowStrip { rows, scope, pair, edge, limit } => {
            let refs=rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
            Ok(json!({"region":crate::spatial::grow_quad_strip(&refs,&scope,pair,edge,limit)?}))
        }
        FieldRequest::StripCollar { points, rows, normal, depth } => {
            let refs=rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let collar=crate::spatial::StripCollar::build(&positions(points),&refs,crate::math::Vec3::from_array(normal),depth)?;
            Ok(json!({"collar":collar.map(|c|json!({
                "points":c.added.into_iter().map(|p|p.to_array()).collect::<Vec<_>>(),
                "rows":c.rows,"width":c.width,"height":c.height}))}))
        }
        FieldRequest::WiderPatch { points, rows, pair } => {
            let refs=rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
            Ok(json!({"third":crate::spatial::wider_patch(&positions(points),&refs,pair,[-1,2,-3],0.00025,0.02)?}))
        }
        FieldRequest::StripCheck { ends, wall, parents, width, twisted } => {
            let measures=crate::spatial::StripMeasures::inspect(ends.map(Vec3::from_array),wall.map(Vec3::from_array),4)?;
            if let Some(expected)=width { measures.width(Some(expected))?; }
            measures.verify([&parents[0],&parents[1]],twisted)?;
            Ok(json!({"verified":true}))
        }
        FieldRequest::QuadDirection { points } => {
            Ok(json!({"normal":crate::spatial::quad_direction(points,1e-12)?.to_array()}))
        }
        FieldRequest::SupportedPairs { points, rows, scope, motions, limit, turns } => {
            let refs=rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let fields=motions.into_iter().map(|field|field.into_iter().map(|(id,d)|(id,crate::math::Vec3::from_array(d))).collect::<Vec<_>>()).collect::<Vec<_>>();
            let ranked=crate::spatial::SupportedPair::rank(&positions(points),&refs,&scope,&fields,limit,turns)?;
            Ok(json!({"pairs":ranked.into_iter().map(|p|json!({
                "pair":p.pair,"edge":p.edge,"direction":p.direction.to_array(),
                "depth":p.depth,"allowed":p.allowed,"turns":p.turns})).collect::<Vec<_>>()}))
        }
        FieldRequest::RetiledCorners { source, target, before, after, labels, samples, spans, assignments } => {
            let from=before.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let to=after.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let offsets = crate::boundary::retiled_donors(
                &positions(source), &positions(target), &from, &to, &labels, &samples, &spans, &assignments)?;
            Ok(json!({"offsets":offsets}))
        }
        FieldRequest::ResizedSelection { prefix, totals, groups, runs, selected } => {
            let ids=match (groups,runs) {
                (Some([old,new]),None)=>crate::spatial::resized_face_selection(prefix,totals,&old,&new,&selected)?,
                (None,Some(count))=>crate::spatial::resized_strip_selection(prefix,totals,count,&selected)?,
                _=>return Err("Expected one strip layout".into()),
            };
            Ok(json!({"faces":ids}))
        }
        FieldRequest::StripSupports { source, target, before, after, points, faces, totals, runs } => {
            let from=before.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let to=after.iter().map(Vec::as_slice).collect::<Vec<_>>();
            Ok(json!({"caps":crate::spatial::revised_strip_caps(&positions(source),&positions(target),&from,&to,&points,&faces,totals,runs)?}))
        }
        FieldRequest::SharedVertex { mut rows } => {
            for row in &mut rows {
                row.sort_unstable();
                row.dedup();
            }
            let shared = crate::boundary::shared_vertex(rows.iter().map(Vec::as_slice));
            Ok(json!({"shared":shared.is_some()}))
        }
        FieldRequest::BevelRuns { edges, points, corners, fans, polygons, profiles } => {
            let layout=crate::spatial::BevelRuns::inspect(&edges,&points,&corners,fans,polygons)?;
            let widths=match profiles {
                Some([(a,b),(c,d)])=>Some([layout.widths(a,b)?,layout.widths(c,d)?]),
                None=>None,
            };
            Ok(json!({"maximum":layout.maximum(),"pairs":layout.has_degree(2),"triples":layout.has_degree(3),
                      "terminals":layout.has_terminals(),"widths":widths}))
        }
        FieldRequest::LegProof { points, ends, rows, corners, adjacent, percent, absolute_mm } => {
            use crate::spatial::LegSlide;
            let slide=match (percent,absolute_mm){
                (Some(p),None)=>LegSlide::Percent(p/100.),
                (None,Some(a))=>LegSlide::Absolute(a/1000.),
                _=>return Err("Expected one slide measure".into()),
            };
            slide.verify(&positions(points),ends,[&rows[0],&rows[1]],corners.map(Vec3::from_array),&adjacent,2e-6)?;
            Ok(json!({"verified":true}))
        }
        FieldRequest::MeasuredOffset { supports, amount_mm, width } => {
            if supports.is_some()!=width.is_some(){return Err("Expected two measured supports".into())}
            Ok(json!({"offset":crate::spatial::measured_quad_offset(supports.unwrap_or([[[0.;3];4];2]),amount_mm,width)?}))
        }
        FieldRequest::AffineChannels { rows } => {
            let samples=rows.iter().map(|(values,weights,sides)|crate::spatial::affine_channels(values,weights,sides)).collect::<Result<Vec<_>,_>>()?;
            Ok(json!({"samples":samples}))
        }
        FieldRequest::RailWeights { origin, points, concave, rail, supports } => {
            if points.len()!=rail.len(){return Err("Invalid rail vertex count".into())}
            let [a,b]=supports;
            let ids=crate::spatial::rail_donors(&rail,[(a.0,&a.1),(b.0,&b.1)])?;
            Ok(json!({"donors":ids,"weights":crate::spatial::rail_weights(Vec3::from_array(origin),&positions(points),concave)?}))
        }
        FieldRequest::GridWeights { origin, points, rails, cells, inward, center } => {
            Ok(json!({"weights":crate::spatial::checked_grid(Vec3::from_array(origin),&positions(points),&rails,&cells,inward,center)?}))
        }
        FieldRequest::TrimFan { center, edges, faces, bounds, uv } => {
            let corners=|row:Vec<(usize,[f64;3])>|row.into_iter().map(|(i,p)|(i,Vec3::from_array(p))).collect();
            let rows=faces.into_iter().map(|[a,b]|crate::spatial::TrimFace{source:corners(a),child:corners(b)}).collect::<Vec<_>>();
            let fan=crate::spatial::TrimFan::inspect(center,&edges,&rows)?;
            if let Some(bounds)=bounds {
                fan.check_spokes(&bounds)?;
                return Ok(json!({"checked":true}))
            }
            if !fan.projects(){return Ok(json!({"projected":false}))}
            let (point,samples)=fan.projected_samples(&uv.ok_or("Projected bevel needs a UV chart")?)?;
            Ok(json!({"projected":true,"point":point,"samples":samples}))
        }
        FieldRequest::ProfileGrid {segments,inward,rows,fans,cells,profiles,labels}=>{
            if rows.len()>MAX_ELEMENTS || cells.len()>MAX_ELEMENTS || fans.len()>rows.len()
                || fans.iter().map(|(_,r)|r.len()).sum::<usize>()>MAX_ELEMENTS
                || labels.len()>MAX_ELEMENTS || profiles.len()>MAX_ELEMENTS || cells.iter().chain(profiles.iter().map(|(_,r,_,_)|r)).chain(fans.iter().flat_map(|(_,r)|r)).map(Vec::len).sum::<usize>()>400_000 {
                return Err("Bevel grid exceeds mesh budget".into());
            }
            let layout=crate::spatial::ProfileGrid::new(segments,inward)?;
            layout.check_rails(&profiles)?;
            let (bound,neighbors)=layout.sector_neighbors(&rows,&fans,&cells,&labels)?;
            let patches=bound.into_iter().map(|(v,(start,size))|[v,start,size]).collect::<Vec<_>>();
            Ok(json!({"midpoint":layout.midpoint(),"sector":layout.sector(),"patches":patches,"neighbors":neighbors}))
        },
        FieldRequest::FlatQuadSamples { source,stored,triangles } => {
            let (parents,before,after)=crate::spatial::flat_quad_samples(&source,&stored,&triangles,1e-6)?;
            Ok(json!({"parents":parents,"before":before,"after":after}))
        }
        FieldRequest::ConnectQuad { points, limit } => {
            let (pair,fold) = crate::spatial::connect_quad(points, limit)?;
            Ok(json!({"pair":pair,"fold":fold}))
        }
        FieldRequest::InteriorCenter { points,supplied } => {
            let center=crate::spatial::interior_center(&positions(points),supplied.map(Vec3::from_array))?;
            Ok(json!({"center":center.to_array()}))
        }
        FieldRequest::ComponentLandmarks {mesh,landmarks,delta,whole} => {
            let ids=crate::spatial::component_landmarks(&mesh.into_mesh(), &positions(landmarks),Vec3::from_array(delta),whole)?;
            Ok(json!({"ids":ids}))
        }
        FieldRequest::ComponentShift {points,stored,ids,delta} => {
            crate::spatial::check_component_shift(&positions(points),&positions(stored),&ids,Vec3::from_array(delta),1e-6)?;
            Ok(json!({"verified":true}))
        }
        FieldRequest::ImprovedDiagonal {before,after} => {
            let scores=crate::spatial::improved_diagonal(before,after,0.00025,1e-6)?;
            Ok(json!({"scores":scores}))
        }
        FieldRequest::MidpointSupport { mesh, ids, charts } => {
            let input = mesh.into_mesh();
            let support = crate::box_grid::MidpointBand::inspect(&input, ids, Some(&charts))?;
            let points: Vec<_> = support.stock.verts.iter().map(|p|p.to_array()).collect();
            let faces: Vec<_> = support.stock.faces.iter().map(|f|f.verts.as_slice()).collect();
            Ok(json!({"points":points, "faces":faces, "edge":support.edge}))
        }
        FieldRequest::MidpointOrigins { mesh, ids, result, children, edges } => {
            let input = mesh.into_mesh();
            let support = crate::box_grid::MidpointBand::inspect(&input, ids, None)?;
            let origins = support.origins(&result.into_mesh(), &children, &edges)?;
            Ok(json!({"sourcePoints":origins.points, "sourceFaces":origins.faces, "sourceCorners":origins.corners}))
        }
        FieldRequest::HalfStations {points,chart} => {
            let ids=crate::spatial::half_stations(points,chart)?.map(|v|v.to_vec()).unwrap_or_default();
            Ok(json!({"ids":ids}))
        }
        FieldRequest::RetainedDirections { sizes, before, after, donors, removed } => {
            crate::spatial::check_retained_directions(&sizes,&before,&after,&donors,&removed,1e-6)?;
            Ok(json!({"verified":true}))
        }
        FieldRequest::LoopSamples {rings,samples,tolerance} => {
            crate::spatial::flat_loop_samples(&rings,&samples,tolerance)?;
            Ok(json!({"verified":true}))
        }
        FieldRequest::SplitFan {quad,pair,samples} => {
            crate::spatial::split_fan_samples(quad,pair,samples,1e-12)?;
            Ok(json!({"verified":true}))
        }
        FieldRequest::StoredRows {before,expected,stored,keep_equal,fixed,moved,shift,ids,scale,stretch}=>{
            let (a,b,c)=(positions(before),positions(expected),positions(stored));
            let count=crate::spatial::check_stored_rows(&a,&b,&c,keep_equal,fixed)?;
            let all:Vec<_>=(0..a.len()).collect();
            if let Some(want)=moved {
                if count!=want {return Err("Stored movement changed the affected point count".into())}
                crate::quad_ring::verify_displacements(&b,&c,&all,&[Vec3::ZERO],1e-6)?;
            }
            if let Some(offset)=shift {
                crate::quad_ring::verify_displacements(&a,&c,ids.as_deref().unwrap_or(&all),
                    &[Vec3::from_array(offset)],1e-6)?;
            }
            if let Some(scale)=scale {
                crate::spatial::check_bound_scale(&a,&c,Vec3::from_array(scale),stretch,1e-6)?;
            }
            Ok(json!({"verified":true}))
        }
        FieldRequest::PanelTarget { mesh, ids, opposite, draw, nearest, strength } => {
            let mesh = mesh.into_mesh();
            let panel = crate::spatial::BoxPanel::resolve(&mesh, &ids, opposite)?;
            let corners = draw.map(|pair| panel.triangle_corners(pair.map(Vec3::from_array))).transpose()?;
            let offsets = if let Some(samples) = nearest {
                let rows = panel.projection_offsets(&mesh.verts, &positions(samples), &ids,
                    strength.ok_or("Missing projection factor")?)?;
                Some(rows.into_iter().map(Vec3::to_array).collect::<Vec<_>>())
            } else { None };
            Ok(json!({"face":panel.face,"axis":panel.axis,"upper":panel.upper,
                "corners":corners,"offsets":offsets}))
        }
        FieldRequest::BoxPulse { points, offsets, start, height, precision } => {
            let delta = crate::spatial::box_pulse(&positions(points), &positions(offsets), start, height, precision)?;
            Ok(json!({"offsets":delta.into_iter().map(Vec3::to_array).collect::<Vec<_>>() }))
        }
        FieldRequest::LatticeEnds { points, low, high } => {
            let bounds = crate::spatial::Envelope::measure(positions(points))?;
            let (scale, grid) = crate::spatial::lattice_ends(bounds.size.x, low, high)?;
            Ok(json!({"scale":scale, "min":bounds.bounds.min.to_array(),"max":bounds.bounds.max.to_array(),
                "offsets":grid.map(Vec3::to_array)}))
        }
        FieldRequest::StretchFactor { value, from_scale } => {
            let offset = if from_scale { -1. } else { 0. };
            let factor = crate::spatial::measured_step(f64::from_bits(value), 1., offset, 9, None)?;
            Ok(json!({"factor":factor}))
        }
        FieldRequest::CopySpacing { width } => {
            let step = crate::spatial::measured_step(f64::from_bits(width), 1.5, 0.001, 6, Some(100.))?;
            Ok(json!({"step":step}))
        }
        FieldRequest::PairedStretch { factor } => Ok(json!({"scale":crate::spatial::paired_stretch(factor)?})),
        FieldRequest::CornerCast { points, ratio, factor } => {
            let bounds = crate::spatial::Envelope::measure(positions(points))?;
            let (size, scale) = bounds.corner_cast(ratio, factor)?;
            Ok(json!({"size":size,"scale":scale,"center":bounds.center.to_array()}))
        }
        FieldRequest::DisplaceAmount { strength, distance, mid } => match (strength, distance) {
            (Some(s), None) => Ok(json!({"distance":crate::spatial::normal_offset(s, mid)?})),
            (None, Some(d)) => Ok(json!({"strength":crate::spatial::normal_strength(d, mid)?})),
            _ => Err("Expected either normal distance or strength".into()),
        },
        FieldRequest::CornerPush { points, strength, mid } => {
            let bounds = crate::spatial::Envelope::measure(positions(points))?;
            let scale = bounds.corner_displacement(strength,mid)?;
            Ok(json!({"scale":scale.to_array()}))
        }
        FieldRequest::OrderedOffsets { before, after, stored } => {
            let (points, targets) = (positions(before), positions(after));
            let rows = if stored {
                crate::spatial::stored_offsets(&points, &targets, 6, 1e-6)?
            } else {
                crate::spatial::ordered_offsets(&points, &targets)?
            };
            Ok(json!({"offsets":rows.into_iter().map(Vec3::to_array).collect::<Vec<_>>() }))
        }
        FieldRequest::StripSelection { source, output, edge, before, after, selected, amount_mm, transfer } => {
            if source.len() > MAX_ELEMENTS || output.len() > MAX_ELEMENTS
                || before > MAX_ELEMENTS || after > MAX_ELEMENTS || selected.iter().any(|(_, r)| r.len() > 4) {
                return Err("Bevel selection exceeds mesh budget".into());
            }
            strip_selection(&positions(source), &positions(output), edge, before, after, &selected, amount_mm, transfer)
        }
        FieldRequest::StripRulers { ends, outer, amount_mm } => {
            let rulers = crate::spatial::strip_rulers(ends.map(Vec3::from_array),
                outer.map(Vec3::from_array), amount_mm / 1000., 1e-6)?;
            Ok(json!({"rulers":rulers.map(|row| row.map(Vec3::to_array))}))
        }
        FieldRequest::CheckRulers { ends, rulers } => {
            crate::spatial::check_strip_rulers(ends.map(Vec3::from_array),
                rulers.map(|row|row.map(Vec3::from_array)), 2e-6)?;
            Ok(json!({"verified":true}))
        }
        FieldRequest::RailOffset {ends,outer,width,ids,projected}=>{
            crate::spatial::verify_rail_offset(ends.map(Vec3::from_array),outer.map(Vec3::from_array),width,ids,projected)?;
            Ok(json!({"verified":true}))
        }
        FieldRequest::RetainedCap {root,cap,strip,sides,incident,rim,chart}=>{
            use std::collections::BTreeMap;
            let mut owners = BTreeMap::new();
            for (a,b,face) in rim {
                if owners.insert((a,b),face).is_some() {
                    return Err("Repeated cap boundary".into());
                }
            }
            let supports = crate::boundary::retained_terminal(
                root, cap, strip, sides, incident, |edge| owners.get(&edge).copied(),
            )?.supports;
            if let Some(data) = chart {
                let fan: Vec<_> = incident.into_iter().zip(&data.fan)
                    .map(|(id, (face, uv))| (id, face.as_slice(), uv.as_slice())).collect();
                let xyz: BTreeMap<_,_> = strip.into_iter().chain([root])
                    .zip(data.points.map(Vec3::from_array)).collect();
                let samples = crate::boundary::retained_chart(
                    data.center, &fan, &supports, root, &strip, &data.uv, &cap,
                    |id| xyz.get(&id).copied(),
                ).ok_or("Invalid retained bevel chart")?;
                return Ok(json!({"supports":supports,"uv":samples}));
            }
            Ok(json!({"supports":supports}))
        }
        FieldRequest::TerminalPatch {center,neighbor,sides,source,child,grid,rail,rim,used,offset,percent,profile}=>{
            use crate::spatial::{LegSlide, TerminalPatch, terminal_border};
            let rim:std::collections::BTreeMap<_,_>=rim.into_iter().map(|(x,y,i)|((x,y),i)).collect();
            let grid:Vec<_>=grid.iter().map(Vec::as_slice).collect();
            let (roots,owners)=terminal_border(source.len(),&rail,&grid,|e|rim.get(&e).copied())?;
            if roots.iter().any(|r|used.contains(r)){return Err("Unbound terminal supports".into())}
            let corners=|row:Vec<(usize,[f64;3])>|row.into_iter().map(|(i,p)|(i,Vec3::from_array(p))).collect::<Vec<_>>();
            let source:Vec<_>=source.into_iter().map(|(i,row)|(i,corners(row))).collect();
            let slide=match (offset,percent){
                (Some(d),None)=>LegSlide::Absolute(d),
                (None,Some(f))=>LegSlide::Percent(f/100.),
                _=>return Err("Missing terminal slide".into())
            };
            TerminalPatch{center,neighbor,sides,source:&source,child:&corners(child)}.verify(&roots,&owners,slide,f64::from(profile))?;
            Ok(json!({"supports":roots.into_iter().zip(owners).collect::<Vec<_>>()}))
        }
        FieldRequest::ViewPriority { points, rows, weights, minimum } => {
            let refs=rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
            Ok(json!({"choice":crate::spatial::FaceView::prioritize(&positions(points),&refs,&weights,minimum)?}))
        }
        FieldRequest::CornerLevel { points, rows, region } => {
            let refs=rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let proposal=crate::spatial::level_corner(&positions(points),&refs,&region,[-1,2,-3])?;
            Ok(json!({"proposal":proposal.map(|p|json!({
                "picks":p.picks,"vertex":p.vertex,"axis":p.axis,"distance":p.displacement*1000.,
                "checkedFaces":p.checked,"adjacentQuads":p.neighbors,"adjacentFace":p.worst,
                "adjacentFoldIncreaseDeg":p.increase.to_degrees(),"peakDrawDegBefore":p.before.to_degrees(),
                "peakDrawDegAfter":p.after.to_degrees()}))}))
        }
        FieldRequest::PatchMeasures { points, rows } => {
            let refs=rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let m=crate::spatial::PatchMeasures::read(&positions(points),&refs,[-1,2,-3],0.00025)?;
            Ok(json!({"peakCreaseDeg":m.crease.to_degrees(), "peakDrawDeg":m.draw.to_degrees(),
                      "maxPlaneMm":m.deviation*1000., "maxFoldDeg":m.fold.to_degrees(),
                      "minCornerSine":m.turn, "triangleFaces":m.triangles, "gameTris":m.display}))
        }
        FieldRequest::EdgeBends { points, rows, draw, edge } => {
            let angles=crate::spatial::edge_bends(&positions(points),[&rows[0],&rows[1]], [&draw[0],&draw[1]],edge)?;
            Ok(json!({"degrees":angles.map(f64::to_degrees)}))
        }
        FieldRequest::PatchLayouts { points, rows } => {
            let refs=rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let choices=crate::spatial::patch_layouts(&positions(points),&refs,0.00025,0.02)?;
            Ok(json!({"choices":choices}))
        }
        FieldRequest::PatchRim { rows, strip } => {
            let refs=rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
            Ok(json!({"rim":crate::spatial::patch_rim(&refs,strip).ok()}))
        }
        FieldRequest::ElementSides { points, rows, requests } => {
            let refs=rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let elements=crate::spatial::element_sides(&positions(points),&refs,&requests)?;
            Ok(json!({"items":elements.into_iter().map(|e|(e.uses,e.length)).collect::<Vec<_>>()}))
        }
        FieldRequest::PatchBoundary { rows } => Ok(json!({"edges":crate::spatial::patch_boundary(&rows)})),
        FieldRequest::ReplacePatch { source, ids, extra, rows } => {
            let result = crate::spatial::FacePatch::replace(&source.into_mesh(), &ids, &extra, &rows)?;
            Ok(json!({"points":result.points, "faces":result.faces, "retained":result.retained}))
        }
        FieldRequest::AppendParts { pieces } => {
            let mut mesh = PolyMesh::new();
            for part in pieces { mesh.append_mesh(&part.into_mesh()); }
            Ok(section_result(mesh))
        }
        FieldRequest::FitRelief { source, output, reroute } => {
            let Some((p, added)) = crate::spatial::ReliefPatch::fit(
                &source.into_mesh(), &output.into_mesh(), reroute
            )? else { return Ok(json!({"matched":false})); };
            Ok(json!({"matched":true, "added":added, "anchors":p.anchors, "remove":p.remove,
                "pins":p.pins,"base":p.base,"relief":p.relief,"faces":p.faces}))
        }
        FieldRequest::ApplyRelief { source, anchors, remove, pins, base, relief, faces, factor } => {
            let patch = crate::spatial::ReliefPatch { anchors, remove, pins, base, relief, faces };
            let out = patch.replay(&source.into_mesh(), factor)?;
            Ok(json!({"points":out.points,"faces":out.faces,"retained":out.retained}))
        }
        FieldRequest::FitBounds { source, output } => {
            let Some((edit, points)) = crate::spatial::BoundsEdit::candidate(&source.into_mesh(), &output.into_mesh())
                else { return Ok(json!({"matched":false})); };
            Ok(json!({"matched":true, "scale":edit.scale, "anchor":edit.anchor, "offset":edit.offset,
                      "points":points.into_iter().map(Vec3::to_array).collect::<Vec<_>>()}))
        }
        FieldRequest::FitTurn { source, output } => {
            let Some(turn) = crate::spatial::CentroidTurn::fit(&source.into_mesh(), &output.into_mesh(), 2e-6)
                else { return Ok(json!({"matched":false})); };
            Ok(json!({"matched":true, "degrees":turn.degrees, "offset":turn.offset}))
        }
        FieldRequest::CentroidTurn { points, degrees, offset } => {
            let turn = crate::spatial::CentroidTurn { degrees, offset };
            let rows = turn.apply(&positions(points))?;
            Ok(json!({"points":rows.into_iter().map(Vec3::to_array).collect::<Vec<_>>()}))
        }
        FieldRequest::SolidCheck { mesh } => {
            crate::boundary::check_solid(&mesh.into_mesh(),1e-12)?;
            Ok(json!({"verified":true}))
        }
        FieldRequest::EdgePlan { points, pivot, basis, axis, degrees, world, rebuilt } => {
            use crate::quad_ring::EdgeTurn;
            let xyz = positions(points);
            let origin = *xyz.get(pivot).ok_or("missing pivot")?;
            let frame = EdgeTurn { axis:Vec3::from_array(axis), basis };
            let (angles, applied) = if world {
                (frame.world_controls(degrees)?, basis)
            } else {
                frame.controls(&xyz, origin)?
            };
            let evaluated = rebuilt.map(positions);
            let offset = EdgeTurn::relative_shift(&xyz, pivot, applied, evaluated.as_deref())?;
            Ok(json!({"degrees":angles,"basis":applied,"offset":offset.to_array()}))
        }
        FieldRequest::EdgeTurn { mesh, ids, world, degrees } => {
            let frame = crate::quad_ring::EdgeTurn::measure(&mesh.into_mesh(), ids, world, degrees)?;
            Ok(json!({"axis":frame.axis.to_array(),"basis":frame.basis}))
        }
        FieldRequest::VerifyEdgeTurn { mesh, ids, pivot, reported, degrees, world, axis, basis } => {
            let frame = crate::quad_ring::EdgeTurn { axis:Vec3::from_array(axis), basis };
            frame.verify(&mesh.into_mesh(), ids, pivot, Vec3::from_array(reported), degrees, world)?;
            Ok(json!({"verified":true}))
        }
        FieldRequest::TurnOffsets { points, pivot, degrees: [x,y,z] } => {
            let frame = crate::quad_ring::PointFrame::new(Vec3::from_array(pivot), Vec3::euler_xyz_deg_matrix(x,y,z))?;
            let shifts = frame.turn_offsets(&positions(points))?;
            Ok(json!({"offsets":shifts.into_iter().map(Vec3::to_array).collect::<Vec<_>>()}))
        }
        FieldRequest::VerifyMotion { before, after, ids, offsets } => {
            crate::quad_ring::verify_displacements(&positions(before), &positions(after), &ids, &positions(offsets), EPS)?;
            Ok(json!({"verified":true}))
        }
        FieldRequest::MirrorSelection { mesh, seeds, axis, plane, tolerance, seam, partial } => {
            let rows = crate::spatial::mirror_selection(
                &mesh.into_mesh(), &seeds, axis, plane, tolerance, seam, partial,
            )?;
            Ok(json!({"members":rows}))
        }
        FieldRequest::MirrorSamples { points, weights, axis, primary, plane, tolerance, seam } => {
            crate::spatial::verify_mirror_samples(&positions(points), &weights, axis, primary, plane, tolerance, seam)?;
            Ok(json!({"verified":true}))
        }
        FieldRequest::NormalOffsets { points } => {
            let frame = crate::spatial::NormalOffsets::measure(
                &points, 1000., 1e-8, 0.1, 0.12, 0.06,
            )?;
            let (display, span) = frame.report(2.7)?;
            Ok(json!({"center": frame.center.to_array(), "radius": frame.radius,
                      "offsets": frame.offsets.map(Vec3::to_array),
                      "report": {"atMm":display.center.to_array(), "radiusMm":display.radius,
                                 "moveMm":display.offsets[0].to_array(),
                                 "alsoMm":display.offsets[1].to_array(), "spanMm":span}}))
        }
        FieldRequest::OrientedChord { rim, ends, advance } => {
            if !(4..=5).contains(&rim.len()) || !(-1..=1).contains(&advance) {
                return Err("Invalid diagonal request".into());
            }
            let (edge, children) = crate::spatial::oriented_chord(&rim, ends, advance)?;
            Ok(json!({"edge":edge, "children":children}))
        }
        FieldRequest::SpacedSamples { samples, limit } => {
            if samples.len() > MAX_ELEMENTS || limit > 256 {
                return Err("Sample selection exceeds the inspection budget".into());
            }
            Ok(json!({"kept": crate::spatial::spaced_samples(&samples, 0.08, limit)?}))
        }
        FieldRequest::LocateSample { points, target } => {
            let (count, index) = crate::spatial::locate_sample(&points, 1000., target, 0.001)?;
            Ok(json!({"count": count, "index": index}))
        }
        FieldRequest::SampleSpan { points, image } => {
            if !(4..=10).contains(&points.len()) {
                return Err("Invalid sample count".into());
            }
            let spread = if let Some((size, bits)) = image {
                if bits.len() != points.len() {
                    return Err("Mismatched landmark count".into());
                }
                let pixels: Vec<_> = bits.into_iter().map(|p| p.map(f64::from_bits)).collect();
                crate::spatial::WitnessMap::landmark_spread(&pixels, size)?
            } else {
                true
            };
            Ok(json!({"valid": spread && crate::spatial::spans_directions(&points)?}))
        }
        FieldRequest::WireSamples { points, rows, sample } => {
            let frame = crate::spatial::WireFrame::from_loops(&positions(points), &rows, 1e-10)?;
            let cloud = if sample {
                frame.samples(40., 80, 16000)?
                    .into_iter().map(Vec3::to_array).collect::<Vec<_>>()
            } else {
                Vec::new()
            };
            let lines = frame.creases(0.97, 0.045)
                .map(|pair| pair.map(|ends| ends.map(Vec3::to_array))).collect::<Vec<_>>();
            Ok(json!({"center": frame.center.to_array(), "radius": frame.radius,
                      "cloud": cloud, "lines": lines}))
        }
        FieldRequest::HingeAngles { points, rows } => {
            let folds = crate::spatial::sharp_hinges(&positions(points), &rows, 0.94)?;
            Ok(json!({"folds": folds}))
        }
        FieldRequest::PanelBounds { bounds } => {
            if bounds.is_empty() || bounds.len() > MAX_ELEMENTS {
                return Err("Invalid panel count".into());
            }
            let mut rows = Vec::with_capacity(bounds.len());
            for pair in &bounds {
                let frame = crate::spatial::Envelope::measure(pair.map(Vec3::from_array))?;
                rows.push(frame.broad_side(0.22)?);
            }
            let all = crate::spatial::Envelope::measure(bounds.into_iter().flatten().map(Vec3::from_array))?;
            Ok(json!({"center":all.center.to_array(),"rows":rows}))
        }
        FieldRequest::AxisAlignment { axis, directions } => {
            if directions.len() > MAX_ELEMENTS {
                return Err("Invalid alignment samples".into());
            }
            let scores = crate::spatial::absolute_projections(
                Vec3::from_array(axis), &positions(directions),
            )?;
            Ok(json!({"scores":scores}))
        }
        FieldRequest::ProjectedFalloff { points, reference, normal, axis } => {
            if axis >= 3 || points.len() > MAX_ELEMENTS {
                return Err("Invalid projected influence frame".into());
            }
            let frame = crate::face_fit::ProjectedFalloff::measure(
                &positions(points), Vec3::from_array(reference), Vec3::from_array(normal),
                [Vec3::X, Vec3::Y, Vec3::Z][axis], 0.88,
            )?;
            let [u, v] = frame.size;
            if u.min(v) < 1e-6 {
                return Err("No stable profile across this part".into());
            }
            let samples: Vec<_> = frame.weights.iter().copied().enumerate()
                .filter(|(_, w)| *w > 1e-4).take(257).collect();
            if samples.is_empty() || samples.len() > 256 {
                return Err("Use a local sketch on a smaller region".into());
            }
            let inner: Vec<_> = samples.iter().map(|&(i,w)| (i,w*w)).filter(|(_,w)| *w > 1e-4).collect();
            if inner.is_empty() {
                return Err("No interior samples. Use sketch to choose the region.".into());
            }
            let shift = frame.normal * (u.min(v) * 0.032);
            let views = crate::spatial::WitnessMap::panel_views(frame.normal, frame.along, frame.across)?;
            Ok(json!({"center":frame.center.to_array(), "span":u.max(v), "views":views,
                "basis":[frame.normal.to_array(),frame.along.to_array(),frame.across.to_array()],
                "variants":[[samples,(-shift).to_array()],[inner,shift.to_array()]]}))
        }
        FieldRequest::ChangedFaceBounds { before, after, scale } => {
            let bounds = crate::spatial::changed_face_bounds(
                (&positions(before.points), &before.faces), (&positions(after.points), &after.faces), scale,
            )?;
            Ok(json!({"bounds":bounds.map(|b| [b.min.to_array(), b.max.to_array()])}))
        }
        FieldRequest::RadialSamples { points, center, radius, inner, minimum, pin } => {
            if points.len() > MAX_ELEMENTS || !(0.0..=1.0).contains(&minimum)
                || pin.is_some_and(|p| !p.is_finite() || p < 0. || p > radius)
            {
                return Err("Invalid radial sample limits".into());
            }
            let rows = crate::spatial::radial_samples(&positions(points), Vec3::from_array(center), radius, inner)?;
            let selected: Vec<_> = rows.into_iter().enumerate()
                .filter(|(_, (_, weight))| *weight > minimum)
                .map(|(i, (d, w))| (i, w, pin.is_none_or(|limit| d <= limit)))
                .collect();
            Ok(json!({"count":selected.len(), "samples":&selected[..selected.len().min(256)]}))
        }
        FieldRequest::WeightedMotion { delta, weights, mirror, falloff } => {
            let weights = match weights {
                MotionWeights::Dense(values) => values,
                MotionWeights::Sampled { bits } => {
                    let samples = bits.into_iter().map(|row| row.map(f64::from_bits)).collect::<Vec<_>>();
                    crate::spatial::weight_witness(&samples, 1e-14)
                        .map_err(|_| "Soft selection changed. Sample the current points again.")?
                }
            };
            let rows = crate::spatial::weighted_motion(Vec3::from_array(delta), &weights, mirror, falloff)?;
            Ok(json!({"offsets":rows.into_iter().map(Vec3::to_array).collect::<Vec<_>>()}))
        }
        FieldRequest::ScaleOffsets { points, pivot, axes, factors } => {
            let shifts = crate::quad_ring::scale_displacements(
                &positions(points), pivot.map(Vec3::from_array), axes.map(Vec3::from_array),
                Vec3::from_array(factors),
            )?;
            Ok(json!({"offsets":shifts.into_iter().map(Vec3::to_array).collect::<Vec<_>>()}))
        }
        FieldRequest::SurfaceDelta { before, after, exact_grid } => {
            let change = crate::spatial::surface_delta(
                &before.into_mesh(), &after.into_mesh(), 1e6, if exact_grid { 0. } else { 1.1e-6 }, 1e-6,
            )?;
            Ok(json!({"sameLayout":change.same_layout, "unchanged":change.unchanged,
                      "translated":change.translated, "shift":change.shift.to_array(),
                      "resize":change.resize.to_array()}))
        }
        FieldRequest::BandDepth { source, mesh, first, depth } => {
            let verified = crate::spatial::observed_depth(&positions(source), &mesh.into_mesh(), first, depth, 1e-6);
            Ok(json!({"verified":verified}))
        }
        FieldRequest::PatchChart { before, after, ids, original, current } => {
            crate::spatial::verify_patch_chart(&before.into_mesh(), &after.into_mesh(), ids,
                                               &original, &current, 1e-7, 1e-6)?;
            Ok(json!({"verified":true}))
        }
        FieldRequest::BandDirections { cap, donor, start, walls, starts, offsets, gather, authored, mut normals,
            valid, axes, recessed, positions, indices } => {
            crate::spatial::canonical_sides(&offsets, &walls, &axes, &positions, &indices, &mut normals)?;
            let band = crate::boundary::FaceBand { cap, start, walls };
            let result = crate::spatial::band_directions(&band, donor, &starts, &offsets,
                &gather, &authored, &normals, &valid, &axes, recessed);
            Ok(json!({"normals":result}))
        }
        FieldRequest::QuadDonors { count, parents, corners, normals } => {
            let (turned, edges, values) = crate::spatial::quad_donors(count, &parents, &corners, normals.as_deref())?;
            Ok(json!({"turned":turned, "edges":edges, "normals":values}))
        }
        FieldRequest::QuadNormals { corners, normals } => {
            let exact = crate::spatial::geometric_quad_samples(&corners, &normals, 1e-6)?;
            Ok(json!({"exact":exact}))
        }
        FieldRequest::QuadTurns { before, after, first, count } => {
            let end = first.checked_add(count).ok_or("Invalid turn range")?;
            crate::spatial::check_quad_turns(&before, &after, first..end)?;
            Ok(json!({"checked":true}))
        }
        FieldRequest::ReverseRows { points, rings, normals } => {
            if rings.len() != normals.len() {
                return Err("Missing corner samples".into());
            }
            let mut rows = Vec::new();
            for (ring, samples) in rings.iter().zip(normals) {
                let map = crate::spatial::RingReversal::new(ring.len()).ok_or("Short ring")?;
                let xyz = ring.iter().map(|&i| points.get(i).copied().ok_or("Unknown vertex"))
                    .collect::<Result<Vec<_>, _>>()?;
                let values = samples.map(|n| map.flat_normals(&xyz, &n, 1e-6)).transpose()?;
                rows.push(json!({"corners":map.corners, "edges":map.outgoing, "normals":values}));
            }
            Ok(json!({"rows":rows}))
        }
        FieldRequest::ResolveDirections { source, output, original, sizes, donors, authored, display, valid, walls, edit } => {
            use crate::spatial::DirectionEdit as Mode;
            let mode = match edit.as_str() {
                "sample" => Mode::Sample,
                "plane" => Mode::FixedPlane,
                "reverse" => Mode::ReverseQuads,
                "mirror" => Mode::Reflected,
                "scale" => Mode::Scaled,
                _ => return Err("Unknown direction edit".into()),
            };
            let (normals, retained) = crate::spatial::resolve_directions(
                &source, &output, &original, &sizes, &donors, authored, &display, valid, &walls, mode, 2e-6,
            )?;
            Ok(json!({"normals": normals, "retained": retained}))
        }
        FieldRequest::Copies { mesh, count, axis, step } => {
            let input = mesh.into_mesh();
            if !(2..=32).contains(&count) || input.verts.len().max(input.faces.len()) > 20000/count {
                return Err("invalid copy count or input budget".into());
            }
            let (out, channels) = match (axis, step) {
                (Some(axis), None) if count == 2 => {
                    let copy = crate::spatial::ReflectedCopy::from_geometry(&input, axis)?;
                    let map = copy.channels;
                    (copy.mesh, json!({"corners":map.corners, "edges":map.sides, "axes":map.axes}))
                }
                (None, Some(step)) => (crate::ops::array_linear_bounded(&input, count, Vec3::from_array(step), false, 20000, 0)?, serde_json::Value::Null),
                _ => return Err("expected one copy operation".into()),
            };
            let points: Vec<_> = out.verts.into_iter().map(Vec3::to_array).collect();
            let faces: Vec<_> = out.faces.into_iter().map(|f| f.verts.to_vec()).collect();
            Ok(json!({"points":points, "faces":faces, "channels":channels}))
        }
        FieldRequest::DirectedRings { keys, faces } => {
            use crate::spatial::directed_rings;
            let rings = match keys {
                RingKeys::Id(rows) => directed_rings(&rows, faces)?,
                RingKeys::Station(rows) => directed_rings(&rows, faces)?,
                RingKeys::Label(rows) => directed_rings(&rows, faces)?,
                RingKeys::Position(rows) => directed_rings(&rows, faces)?,
            };
            Ok(json!({"rings":rings}))
        }
        FieldRequest::InteriorOverlap { first, second } => {
            use crate::spatial::Envelope;
            let a = Envelope::measure(first.map(Vec3::from_array))?;
            let b = Envelope::measure(second.map(Vec3::from_array))?;
            Ok(json!({"overlap":a.shares_interior(&b)}))
        }
        FieldRequest::FlatPanelNormals { panels, normals } => {
            let checked = crate::boundary::flat_panel_samples(&panels, &normals, 2e-5, 1e-5)?;
            Ok(json!({"checked":checked}))
        }
        FieldRequest::StationWeld { points, faces, groups, flat, flags, normals, distance } => {
            if points.len() > MAX_ELEMENTS || faces.len() > MAX_ELEMENTS
                || groups.len() > MAX_ELEMENTS / 2 || groups.iter().map(Vec::len).sum::<usize>() > points.len()
                || distance <= 0. || distance > 1. {
                return Err("Invalid weld request".into());
            }
            let points: Vec<_> = points.into_iter().map(|p| p.map(f64::from_bits)).collect();
            let normals: Vec<_> = normals.into_iter().map(|p| p.map(f64::from_bits)).collect();
            let seams = crate::boundary::ExactSeams::from_selection(&points, &groups, flat, 10000.)?;
            let mesh = SelectionMesh { points, faces: faces.into_iter().map(Vec::from).collect() }.into_mesh();
            let welded = station_weld(&mesh, distance)?;
            let graph = seams.reconcile(&mesh, &welded, &flags, &normals, 1e-6)?;
            let rows: Vec<_> = graph.faces.iter().map(|p| p.verts.as_slice()).collect();
            let xyz: Vec<_> = graph.verts.iter().map(|p| p.to_array()).collect();
            Ok(json!({"points":xyz, "faces":rows, "retired":seams.retired, "labels":seams.labels}))
        }
        FieldRequest::TrimmedSides {old,new,changed,edges,flags,layers,slots,strips,segments,mixed,charts,patches,retained} => {
            let count=old.iter().map(Vec::len).sum::<usize>();
            if count > 200_000 || new.iter().map(Vec::len).sum::<usize>()>200_000 ||
                old.len()>MAX_ELEMENTS || new.len()>MAX_ELEMENTS || edges.len()>MAX_ELEMENTS ||
                changed.len()>MAX_ELEMENTS || strips.len()>MAX_ELEMENTS || slots.len()!=old.len() ||
                flags.as_ref().is_some_and(|f| f.len()!=count) || layers.len()>2 ||
                layers.iter().any(|layer|layer.len()!=count || layer.iter().any(|v|!matches!(v.len(),2|4))) {
                return Err("Incomplete bevel source layers".into());
            }
            let old=old.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let new=new.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let borders=crate::boundary::TrimmedSides::inspect(&old,&new,&changed)?;
            let pairs=borders.selected(&edges,flags.as_deref())?;
            let mut walls=Vec::new();
            let mut junctions=Vec::new();
            if patches.len()>MAX_ELEMENTS || (!patches.is_empty() && segments!=1) {
                return Err("Invalid single-step patches".into());
            }
            if segments==1 {
                let (mut fans,rows)=borders.indexed_walls(&new,&strips,&pairs)?;
                let mut links=std::collections::HashMap::new();
                for (&face,(index,sides)) in strips.iter().zip(rows) {
                    let [a,b,i,j,_]=pairs[index];
                    let corners=borders.wall_corners(new[face],[i,j],sides);
                    if let Some(ids)=corners {
                        for (&v,c) in new[face].iter().zip(ids) {links.insert((face,v),c);}
                    }
                    let direct=borders.continuous([a,b], |x,y| layers.iter().all(|v| v[x]==v[y]));
                    walls.push((index,corners,direct));
                }
                for face in patches {
                    let q=*new.get(face).ok_or("Missing bevel corner polygon")?;
                    let fan=fans.junction(q)?;
                    let corners=fan.direct(|wall,v|links.get(&(wall,v)).copied());
                    junctions.push((fan.center,fan.walls,fan.spokes,corners));
                }
            }
            let terminal=if let Some((ids,face,before))=retained {
                let ([strip], [pair])=(strips.as_slice(),pairs.as_slice()) else {
                    return Err("Expected one retained strip".into());
                };
                if segments!=1 || !junctions.is_empty() || before.len()>MAX_ELEMENTS {
                    return Err("Invalid retained fan".into());
                }
                let cap=(*new.get(face).ok_or("Missing terminal")?).try_into().map_err(|_|"Expected triangle")?;
                let wall=new[*strip].try_into().map_err(|_|"Expected quad")?;
                let src=borders.retained_source(&old,&before,ids,cap,wall,*pair)?;
                let direct=src.direct(flags.as_deref(),&layers)?;
                Some((src.incident,src.terminal.supports,src.children,direct))
            } else {None};
            let mut profiles=Vec::new();
            let mut ends=Vec::new();
            if segments>1 {
                for end in borders.profile_endpoints(&old,&changed,&pairs)? {
                    let direct=end.continuous(&layers);
                    let marked=flags.as_deref().is_some_and(|mask|end.marked(mask));
                    ends.push((end.vertex,end.degree,end.faces,end.corners[0],direct,marked));
                }
                for (index,profile) in borders.selected_profiles(&new,&strips,segments,&pairs)? {
                    profiles.push((index,profile.source,profile.outer,profile.forward(),profile.lines,profile.caps));
                }
            }
            let requests=borders.chart_routes(&new,if charts {&strips} else {&[]},segments,&pairs,mixed,&slots,&layers)?;
            Ok(json!({"pairs":pairs,"rim":borders.ordered,"requests":requests,"walls":walls,"junctions":junctions,"terminal":terminal,"profiles":profiles,"ends":ends}))
        }
        FieldRequest::StripOrigins {base, before, after} => {
            use crate::boundary::{StripOrigins,StripResult};
            if [before.0.len(),after.0.len(),before.2.len(),after.2.len()].into_iter().any(|n|n>MAX_ELEMENTS)
                || [&base,&before.1,&after.1].iter().any(|rows|rows.len()>MAX_ELEMENTS ||
                    rows.iter().map(Vec::len).sum::<usize>()>200_000) {
                return Err("Selection exceeds graph operand limits".into());
            }
            let decode = |rows:Vec<[u64;3]>| rows.into_iter().map(|p|p.map(f64::from_bits)).collect::<Vec<_>>();
            let origins=StripOrigins::between(&base,
                StripResult{points:&decode(before.0),faces:&before.1,edges:&before.2},
                StripResult{points:&decode(after.0),faces:&after.1,edges:&after.2})?;
            Ok(json!({"points":origins.points,"faces":origins.faces}))
        }
        FieldRequest::PerimeterScope { count, rings, face, border, selected } => {
            if count > MAX_ELEMENTS || rings.len() > MAX_ELEMENTS || selected.len() > 4
                || rings.iter().map(Vec::len).sum::<usize>() > 200_000 {
                return Err("Selection exceeds graph operand limits".into());
            }
            let scope = crate::boundary::PerimeterScope::collect(count, &rings, face, &border, &selected)?;
            Ok(json!({"group":scope.faces,"slot":scope.slot,"ids":scope.local.vertices,
                "rings":scope.local.rings,"corners":scope.corners,"border":scope.border,
                "selected":scope.selected,"origins":scope.origins,"copies":scope.copies,"seam":scope.seam}))
        }
        FieldRequest::LocalRings { count, rings, parent } => {
            if count > MAX_ELEMENTS || rings.len() > MAX_ELEMENTS
                || rings.iter().map(Vec::len).sum::<usize>() > 200_000 {
                return Err("Selection exceeds graph operand limits".into());
            }
            let local = crate::boundary::LocalRings::from_selection(count, &rings)?;
            let corners = parent.map(|(sizes, faces)| local.original_corners(&sizes, &faces)).transpose()?;
            Ok(json!({"ids":local.vertices,"rings":local.rings,"corners":corners}))
        }
        FieldRequest::OpenBoxWalls { source, thickness } => {
            let walls = crate::box_grid::open_box_walls(&source.into_mesh(), 1, thickness)?;
            Ok(json!({"walls":walls}))
        }
        FieldRequest::CopyOrigins { source, mesh, axis } => {
            let (points, faces) = crate::spatial::CopyReceipt::attribute_origins(
                &source.into_mesh(), &mesh.into_mesh(), axis,
            )?;
            Ok(json!({"points":points, "faces":faces}))
        }
        FieldRequest::CopyReceipt { source, mesh, count } => {
            let map = crate::spatial::CopyReceipt::verify(&source.into_mesh(), &mesh.into_mesh(), count)?;
            Ok(json!({"parents":map.parents,"starts":map.starts,"points":map.retained_points,"faces":map.retained_faces}))
        }
        FieldRequest::ReflectionChannels { sizes, axis } => {
            if sizes.iter().try_fold(0usize, |n, &k| n.checked_add(k)).is_none_or(|n| n > 1_000_000) {
                return Err("invalid reflection corner count".into());
            }
            let map = crate::spatial::ReflectionChannels::new(sizes, axis)?;
            Ok(json!({"corners":map.corners, "edges":map.sides, "axes":map.axes}))
        }
        FieldRequest::PackedArray { source, output, count, step } => {
            let mut out = output.into_mesh();
            crate::spatial::packed_x_array(&source.into_mesh(), &mut out, count, step)?;
            let points: Vec<_> = out.verts.into_iter().map(Vec3::to_array).collect();
            Ok(json!({"points":points}))
        }
        FieldRequest::BandWidth { before, after } => {
            Ok(json!({"matched":crate::spatial::band_width_change(&before.into_mesh(), &after.into_mesh(), 1e-6)}))
        }
        FieldRequest::FaceSupport { mesh, original, pivot, tolerance } => {
            use crate::spatial::{FaceAnchor, FaceSupport};
            let found = FaceAnchor::support(
                &mesh.into_mesh(), &positions(original), Vec3::from_array(pivot), tolerance, 0.99, 1e-10,
            )?;
            Ok(match found {
                FaceSupport::Missing => json!({}),
                FaceSupport::Retained(face) => json!({"retained":face}),
                FaceSupport::Expanded {face,local} => json!({"expanded":face,"local":local.to_array()}),
            })
        }
        FieldRequest::AnchorMotion { before, after, start, end, parents, offset, points, shift, axes, tolerance } => {
            use crate::spatial::{AnchorMotion, Envelope};
            let start = Vec3::from_array(start);
            let motion = if let Some(target) = end {
                AnchorMotion::translation(start, Vec3::from_array(target))?
            } else {
                let bounds = |rows| Envelope::measure(positions(rows).into_iter());
                let frames = match parents {
                    Some([a,b]) => Some((bounds(a)?, bounds(b)?)),
                    None => None,
                };
                let rebind = frames.as_ref().map(|(a,b)| (a,b,EPS,1e-7,1e-6));
                AnchorMotion::follow(&positions(before), &positions(after), rebind, start, offset, 1e-10)?
            };
            let (target,moved) = motion.apply(&positions(points), tolerance)?;
            let (origin,basis) = motion.placement(Vec3::from_array(shift), axes)?;
            Ok(json!({
                "position":motion.position.to_array(), "offset":motion.offset.map(|p| p.to_array()),
                "shift":origin.to_array(), "axes":basis, "moved":moved,
                "points":target.into_iter().map(|p| p.to_array()).collect::<Vec<_>>(),
            }))
        }
        FieldRequest::Shift { source, target } => {
            let start = CornerField::translated_start(&positions(source), &positions(target), EPS);
            Ok(json!({"start":start}))
        }
        FieldRequest::Sample { source, target } => {
            let values = field(source)?.sample(&positions(target), EPS, MARGIN);
            Ok(json!({"values":values}))
        }
        FieldRequest::Project { sources, targets } => {
            let sources = sources.into_iter().map(field).collect::<Result<Vec<_>, _>>()?;
            let mut rows = Vec::with_capacity(targets.len());
            for target in targets {
                rows.push(match CornerField::resolve(&sources, &positions(target), EPS, MARGIN, 0.9999, 1e-5)? {
                    FieldMatch::Missing => serde_json::Value::Null,
                    FieldMatch::Ambiguous => json!({"ambiguous":true}),
                    FieldMatch::Unique { source, coplanar, values } => json!({
                        "source":source, "coplanar":coplanar, "values":values,
                    }),
                });
            }
            Ok(json!({"rows":rows}))
        }
    }
}

mod support_samples {
    use serde_json::{json, Value};

    pub(super) fn spread(clouds: &[Vec<[f64; 3]>], scale: f64, plane: f64) -> Result<Value, String> {
        if clouds.len() > 16384 { return Err("too many support groups".into()); }
        let r = crate::spatial::SupportSpread::measure(clouds, scale, plane)?;
        Ok(json!({"height":r.height,"lateral":r.lateral,"longitudinal":r.longitudinal,
                  "angle":r.angle_degrees,"deviation":r.deviation,"at":r.witness}))
    }

    pub(super) fn clearance(spans: Vec<f64>) -> Result<Value, String> {
        let limit = crate::spatial::SupportSpread::clearance_mm(spans)?;
        Ok(json!({"limit":limit}))
    }

    pub(super) fn span(faces: &[Vec<usize>], ids: &[usize]) -> Result<Value, String> {
        if !(3..=12).contains(&ids.len()) {
            return Err("Invalid support loop size".into());
        }
        let span = crate::spatial::SupportSpan::from_mask(faces, ids)?;
        Ok(json!({"edges":span.edges,"anchors":span.anchors}))
    }

    pub(super) fn locate(faces: &[Vec<usize>], labels: &[u64], corners: [u64; 4]) -> Result<Value, String> {
        let ring = crate::spatial::SupportSpan::locate(faces, labels, corners)?;
        Ok(json!({"ring":ring}))
    }
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_corner_field_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, field_samples) }
}

/// # Safety
/// Supply a live index and an exclusive output array with room for limit directed pairs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_loops_edges_v1(
    index: *const crate::quad_ring::QuadLoops,
    from: u32,
    to: u32,
    output: *mut [u32; 2],
    limit: usize,
) -> usize {
    if index.is_null() || output.is_null() || !(3..=65536).contains(&limit) {
        return 0;
    }
    catch_unwind(|| {
        let path = unsafe { &*index }.trace([from as usize, to as usize], limit).ok()?;
        let edges = unsafe { slice::from_raw_parts_mut(output, limit) };
        for (out, (a, b)) in edges.iter_mut().zip(crate::boundary::sides(&path.vertices)) {
            *out = [u32::try_from(a).ok()?, u32::try_from(b).ok()?];
        }
        Some(path.vertices.len())
    }).ok().flatten().unwrap_or(0)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SubfaceRequest {
    sources: Vec<Vec<usize>>,
    targets: Vec<Vec<usize>>,
    vertices: Vec<(usize, usize)>,
}

fn match_subfaces(input: &[u8]) -> Result<serde_json::Value, String> {
    let q: SubfaceRequest = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let index = crate::boundary::SubfaceIndex::new(q.sources.iter().map(Vec::as_slice))?;
    let vertices = q.vertices.into_iter().collect();
    let rows = q.targets.iter().map(|face| index.locate_mapped(face, &vertices)).collect::<Vec<_>>();
    Ok(serde_json::json!({"rows":rows}))
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_subfaces_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, match_subfaces) }
}

#[derive(Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
enum BandProof {
    Positions {
        native: SelectionMesh,
        placed: SelectionMesh,
        group: Vec<usize>,
        sizes: Option<Vec<usize>>,
    },
    Corners {
        before: Vec<usize>,
        after: Vec<usize>,
        retained: Vec<(usize, usize)>,
        children: Vec<(usize, usize)>,
        offsets: Vec<usize>,
        cuts: usize,
    },
}

fn prove_band(input: &[u8]) -> Result<serde_json::Value, String> {
    use crate::quad_ring::{cut_corner_indices, group_positions};
    use serde_json::json;
    match serde_json::from_slice(input).map_err(|e| e.to_string())? {
        BandProof::Positions { mut native, mut placed, group, sizes } => {
            if let Some(expected) = sizes {
                if native.faces.iter().map(Vec::len).ne(expected) {
                    return Err("Band evidence has different polygon sizes".into());
                }
            }
            // Native Z-up wire input and placed Y-up float32 readback.
            for p in &mut native.points {
                *p = [p[0], p[2], -p[1]];
            }
            for p in &mut placed.points {
                *p = p.map(|x| f64::from(x as f32));
            }
            let pairs = group_positions(&native.into_mesh(), &placed.into_mesh(), &group, 6)?;
            let (ids, points): (Vec<_>, Vec<_>) = pairs.into_iter().map(|(i, p)| (i, p.to_array())).unzip();
            Ok(json!({"ids":ids, "points":points}))
        }
        BandProof::Corners { before, after, retained, children, offsets, cuts } => {
            let ids = cut_corner_indices(&before, &after, &retained, &children, &offsets, cuts)?;
            Ok(json!({"ids":ids}))
        }
    }
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_band_proof_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, prove_band) }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BindingRequest {
    source: SelectionMesh,
    target: Option<SelectionMesh>,
    domain: String,
    indices: serde_json::Value,
    radius: f64,
    limit: usize,
    neighbor: Option<usize>,
}

fn bind_components(input: &[u8]) -> Result<serde_json::Value, String> {
    use crate::boundary::ComponentIds;
    use serde_json::{from_value, json};
    let q: BindingRequest = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let selection = match q.domain.as_str() {
        "EDGE" => from_value(q.indices).map(ComponentIds::Edges),
        "POINT" => from_value(q.indices).map(ComponentIds::Vertices),
        "FACE" => from_value(q.indices).map(ComponentIds::Faces),
        _ => return Err("Invalid component domain".into()),
    }.map_err(|e| e.to_string())?;
    let source = q.source.into_mesh();
    let Some(target) = q.target else {
        selection.footprint(&source, q.neighbor)?;
        return Ok(json!({"verified":true}));
    };
    let result = selection.rebind(&source, &target.into_mesh(), q.radius, q.limit, q.neighbor)?;
    Ok(match result {
        ComponentIds::Edges(ids) => json!({"indices":ids}),
        ComponentIds::Vertices(ids) | ComponentIds::Faces(ids) => json!({"indices":ids}),
    })
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_rebind_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, bind_components) }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ComponentRequest {
    points: Vec<[f64; 3]>,
    faces: Vec<Vec<usize>>,
    domain: String,
    ids: Option<Vec<usize>>,
    pairs: Option<Vec<[usize; 2]>>,
    bounds: [[f64; 3]; 2],
    offset: usize,
    limit: usize,
    matched: bool,
}

fn components(input: &[u8]) -> Result<serde_json::Value, String> {
    use crate::boundary::ComponentQuery;
    use serde_json::json;
    let q: ComponentRequest = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let mesh = SelectionMesh { points: q.points, faces: q.faces }.into_mesh();
    let query = match q.domain.as_str() {
        "EDGE" if q.ids.is_none() => ComponentQuery::Edges(q.pairs.as_deref()),
        "POINT" if q.pairs.is_none() => ComponentQuery::Vertices(q.ids.as_deref()),
        "FACE" if q.pairs.is_none() => ComponentQuery::Faces(q.ids.as_deref()),
        _ => return Err("Invalid component domain or picks".into()),
    };
    let (table, rows) = mesh.component_centers(query, q.bounds)?;
    let id = |i: usize| if q.domain == "EDGE" { json!(table.edges[i]) } else { json!(i) };
    let mut items = Vec::new();
    for row in rows.iter().skip(q.offset).take(q.limit.min(32)) {
        let i = row.index;
        let mut item = json!({"id": id(i), "center": row.normalized});
        let prefix = |v: &[usize]| json!(&v[..v.len().min(32)]);
        match q.domain.as_str() {
            "EDGE" => {
                item["faces"] = prefix(&table.owners[i]);
                if rows.len() == 1 {
                    // Only a filter. The operation must still prove the solid,
                    // straight span, length and both corner streams.
                    item["twoFaceEndpoint"] = json!(mesh.short_edge_endpoints(table.edges[i]).is_ok());
                }
            }
            "POINT" => item["neighbors"] = prefix(table.neighbors.get(&i).map(Vec::as_slice).unwrap_or_default()),
            _ => {
                item["points"] = prefix(&mesh.faces[i].verts);
                item["normal"] = json!(mesh.face_normal(i).to_array());
            }
        }
        items.push(item);
    }
    let mut reply = json!({
        "counts":[mesh.verts.len(), table.edges.len(), mesh.faces.len()],
        "items":items, "matches":rows.len()
    });
    if q.matched {
        reply["matched"] = serde_json::Value::Array(rows.iter().map(|r| id(r.index)).collect());
    }
    Ok(reply)
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_components_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, components) }
}

fn polygon_edges(input: &[u8]) -> Result<serde_json::Value, String> {
    if input.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'{') {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct LabeledFaces {
            faces: Vec<Vec<usize>>,
            labels: Vec<u32>,
        }
        let request: LabeledFaces = serde_json::from_slice(input).map_err(|e| e.to_string())?;
        if request.faces.len() != request.labels.len() {
            return Err("expected one label per face".into());
        }
        let data = crate::boundary::polygon_edges(request.faces.iter().map(Vec::as_slice))?;
        let links = data.face_links(&request.labels)?;
        return Ok(serde_json::json!({"faces": links.faces, "ranges": links.ranges}));
    }
    let faces: Vec<Vec<usize>> = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let data = crate::boundary::polygon_edges(faces.iter().map(Vec::as_slice))?;
    Ok(serde_json::json!({
        "edges":data.edges, "corners":data.corner_edges,
        "owners":data.owners, "neighbors":data.neighbors,
    }))
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_polygon_edges_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, polygon_edges) }
}

/// # Safety
/// Caller provides a readable, bounded array of polygon indices in JSON.
/// On success close the returned immutable handle once after all queries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_loops_open_v1(
    input: *const u8, len: usize,
) -> *mut crate::quad_ring::QuadLoops {
    if input.is_null() || len > MAX_BYTES {
        return std::ptr::null_mut();
    }
    catch_unwind(|| {
        let data = unsafe { slice::from_raw_parts(input, len) };
        let faces: Vec<Vec<usize>> = serde_json::from_slice(data).ok()?;
        let index = crate::quad_ring::QuadLoops::new(faces.iter().map(Vec::as_slice)).ok()?;
        Some(Box::into_raw(Box::new(index)))
    }).ok().flatten().unwrap_or(std::ptr::null_mut())
}

/// # Safety
/// Supply a live handle from loops_open and invalidate it after this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_loops_close_v1(index: *mut crate::quad_ring::QuadLoops) {
    if !index.is_null() {
        unsafe { drop(Box::from_raw(index)); }
    }
}

/// # Safety
/// Supply a live index and an exclusive output array with room for limit vertex IDs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_loops_trace_v1(
    index: *const crate::quad_ring::QuadLoops,
    from: u32,
    to: u32,
    output: *mut u32,
    limit: usize,
) -> usize {
    if index.is_null() || output.is_null() || !(3..=65536).contains(&limit) {
        return 0;
    }
    catch_unwind(|| {
        let path = unsafe { &*index }.trace([from as usize, to as usize], limit).ok()?;
        let ids = unsafe { slice::from_raw_parts_mut(output, limit) };
        for (out, &id) in ids.iter_mut().zip(&path.vertices) {
            *out = u32::try_from(id).ok()?;
        }
        Some(path.vertices.len())
    }).ok().flatten().unwrap_or(0)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LoopQuery {
    faces: Vec<Vec<usize>>,
    ids: Vec<usize>,
    support: bool,
    limit: usize,
}

fn loop_query(input: &[u8]) -> Result<serde_json::Value, String> {
    let q: LoopQuery = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let index = crate::quad_ring::QuadLoops::new(q.faces.iter().map(Vec::as_slice))?;
    let path = if q.support {
        if q.ids.len() > q.limit {
            return Err("Loop exceeds the selection limit".into());
        }
        index.support(&q.ids)?
    } else {
        let seed = q.ids.try_into().map_err(|_| "Expected one directed edge")?;
        index.trace(seed, q.limit)?
    };
    let edges: Vec<_> = crate::boundary::sides(&path.vertices).collect();
    Ok(serde_json::json!({"vertices":path.vertices, "rails":path.rails, "edges":edges}))
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_quad_loop_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, loop_query) }
}

fn scale_normals(input: &[u8]) -> Result<serde_json::Value, String> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Request {
        scale: [f64; 3],
        normals: Vec<[f64; 3]>,
    }
    let req: Request = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let normals = crate::spatial::scale_unit_normals(&req.normals, req.scale)?;
    Ok(serde_json::json!({ "normals": normals }))
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_scaled_normals_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, scale_normals) }
}

// BEGIN fork geometry adapters
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StrokeRequest {
    points: Vec<[f64; 3]>,
    faces: Vec<Vec<usize>>,
    #[serde(default)]
    path: Vec<usize>,
}

fn stroke_input(input: &[u8]) -> Result<(crate::mesh::PolygonPaths, Vec<usize>), String> {
    let request: StrokeRequest = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let points = request.points.into_iter().map(Vec3::from_array).collect();
    let index = crate::mesh::PolygonPaths::new(points, request.faces, 2e-6, 0.00025)?;
    Ok((index, request.path))
}

pub struct StrokeIndex {
    paths: crate::mesh::PolygonPaths,
    bands: std::sync::OnceLock<Option<crate::quad_ring::QuadRingIndex>>,
}

/// # Safety
/// Keep the cut index live. Supply three readable f64 coordinates and 289
/// disjoint writable f64 outputs for the station, 32 directed rails and up to
/// 32 generated points. Zero count requests only the directed rail positions.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_band_guide_v1(
    index: *const StrokeIndex, a: u32, b: u32, count: u32, station: u32, step: u32,
    perpendicular: u32, point: *const f64, output: *mut f64,
) -> usize {
    if index.is_null() || point.is_null() || output.is_null() || count > 4 {
        return 0;
    }
    catch_unwind(|| -> Option<usize> {
        use crate::quad_ring::{ring_slide, ring_samples, ring_station, perpendicular_station};
        let index = unsafe { &*index };
        let rings = index.bands.get_or_init(|| index.paths.quad_rings().ok()).as_ref()?;
        let rails = rings.guide([a as usize, b as usize], 32 / count.max(1) as usize).ok()?;
        let data = unsafe { slice::from_raw_parts_mut(output, 289) };
        for (pair, dst) in rails.iter().zip(data[1..193].chunks_exact_mut(6)) {
            dst[..3].copy_from_slice(&pair[0].to_array());
            dst[3..].copy_from_slice(&pair[1].to_array());
        }
        if count == 0 { return Some(rails.len()); }
        let mut at = if station == 0 {
            let xyz = unsafe { slice::from_raw_parts(point, 3) };
            ring_station(rails[0], Vec3::new(xyz[0],xyz[1],xyz[2]),100,3..=97,(step>0).then_some(step))?
        } else { station };
        if !(3..=97).contains(&at) { return None; }
        if perpendicular != 0 {
            if count != 1 { return None; }
            at = perpendicular_station(&rails, at, 3..=97, 100)?;
        }
        let slide = ring_slide(f64::from(at) / 100.).ok()?;
        let samples = ring_samples(&rails, count as usize, slide).ok()?;
        for (p,dst) in samples.iter().flatten().zip(data[193..].chunks_exact_mut(3)) {
            dst.copy_from_slice(&p.to_array());
        }
        data[0] = f64::from(at);
        Some(rails.len())
    }).ok().flatten().unwrap_or(0)
}

/// # Safety
/// Supply len readable bytes. Release the returned index once with cut_close.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_cut_open_v1(input: *const u8, len: usize) -> *mut StrokeIndex {
    if input.is_null() || len > MAX_BYTES {
        return std::ptr::null_mut();
    }
    catch_unwind(|| {
        let data = unsafe { slice::from_raw_parts(input, len) };
        stroke_input(data).map(|(index, _)| Box::into_raw(Box::new(StrokeIndex{paths:index,bands:std::sync::OnceLock::new()})))
    }).ok().and_then(Result::ok).unwrap_or(std::ptr::null_mut())
}

/// # Safety
/// Pass a live pointer returned by cut_open, after the last query.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_cut_close_v1(index: *mut StrokeIndex) {
    if !index.is_null() {
        drop(unsafe { Box::from_raw(index) });
    }
}

/// # Safety
/// Keep the index alive. Supply count readable u32 IDs and two disjoint
/// writable f64 outputs. The caller retains ownership of both buffers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_cut_query_v1(
    index: *const StrokeIndex, mode: u32, ids: *const u32, count: usize, out: *mut f64,
) -> u32 {
    if index.is_null() || ids.is_null() || out.is_null() || !(2..=32).contains(&count) {
        return 0;
    }
    catch_unwind(|| {
        let index = unsafe { &*index };
        let index = &index.paths;
        let path: Vec<_> = unsafe { slice::from_raw_parts(ids, count) }.iter().map(|&v| v as usize).collect();
        let reply = unsafe { slice::from_raw_parts_mut(out, 2) };
        match (mode, path.as_slice()) {
            (0, _) => match index.splits(&path) {
                Ok(steps) if steps.is_empty() => 1,
                Ok(_) => 2,
                Err(_) => 0,
            },
            (1, &[a,b]) => {
                let Some((id, angle)) = index.nearest_edge(a,b) else { return 0 };
                reply.copy_from_slice(&[id as f64, angle]);
                1
            }
            (2, &[a,b,c]) => {
                let Some(angle) = index.turn(a,b,c) else { return 0 };
                reply[0] = angle;
                1
            }
            (3, &[a,b]) => {
                let Some(distance) = index.distance(a,b) else { return 0 };
                reply[0] = distance;
                1
            }
            _ => 0,
        }
    }).unwrap_or(0)
}

fn polygon_cut(input: &[u8]) -> Result<serde_json::Value, String> {
    let (index, path) = stroke_input(input)?;
    let cut = index.cut(&path)?;
    let positions: Vec<_> = cut.points.iter().map(|p| p.to_array()).collect();
    Ok(serde_json::json!({
        "points": positions, "faces": cut.faces, "donors": cut.donors,
        "segments": cut.segments, "parents": cut.parents, "corners": cut.corners, "diagonals": cut.diagonals,
        "vertices": cut.vertices, "path": cut.path, "selected": cut.children,
        "sourceFaces": cut.outputs,
    }))
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_polygon_cut_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, polygon_cut) }
}

fn planar_joins(input: &[u8]) -> Result<serde_json::Value, String> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Request {
        source: crate::studio_edge_split::Source,
        faces: Vec<usize>,
        angle: f64,
        normals: Option<Vec<[f32; 3]>>,
        colors: Option<Vec<[f32; 4]>>,
    }
    let req: Request = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let mut mesh = req.source.checked_mesh()?;
    check_mesh(&mesh)?;
    for (face, row) in mesh.faces.iter_mut().zip(req.source.faces) {
        if row.flags.iter().any(|&v| v != 0) || row.uv0.is_empty() {
            return Err("Planar reduction requires unmarked edges and directed UVs".into());
        }
        face.uvs = row.uv0;
        face.mat_id = row.slot as u16;
        face.add_tag(row.role.as_str());
    }
    if let Some(normals) = req.normals {
        let r = mesh.planar_reduction(&req.faces, req.angle, &normals, req.colors.as_deref())?;
        return Ok(serde_json::json!({"faces":r.faces, "parents":r.parents, "corners":r.corners}));
    }
    if req.colors.is_some() {
        return Err("missing planar normals".into());
    }
    let plans = mesh.planar_triangle_joins(&req.faces, req.angle)?;
    let joins: Vec<_> = plans.into_iter().map(|plan| serde_json::json!({
        "faces": plan.faces, "points": plan.verts, "corners": plan.corners,
    })).collect();
    Ok(serde_json::json!({ "joins": joins }))
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_planar_joins_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, planar_joins) }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BooleanRequest {
    source: crate::studio_edge_split::Source,
    tool: Option<crate::studio_edge_split::Source>,
    normals: Option<Vec<Vec<[f32; 3]>>>,
    colors: Option<Vec<Vec<[f32; 4]>>>,
    tool_color: Option<[f32; 4]>,
    operation: String,
    center: [f64; 3],
    size: [f64; 3],
}

// A surviving edge can be shortened or split by the cut. For two closed
// operands its incident donor faces still identify the original edge.
fn boolean_marks(
    source: &crate::studio_edge_split::Source,
    tool: &crate::studio_edge_split::Source,
    mesh: &PolyMesh,
    parents: &[usize],
) -> Result<Vec<u8>, String> {
    use std::collections::BTreeMap;
    let split = source.faces.len();
    let mut marks = BTreeMap::new();
    for (offset, input) in [(0, source), (split, tool)] {
        let mut sides = BTreeMap::new();
        for (i, face) in input.faces.iter().enumerate() {
            for (j, &a) in face.points.iter().enumerate() {
                let b = face.points[(j + 1) % face.points.len()];
                let flag = face.flags.get(j).copied().unwrap_or(0);
                if let Some((other, reverse)) = sides.remove(&(b, a)) {
                    if flag != reverse || marks.insert((other, i + offset), flag).is_some() {
                        return Err("Ambiguous Boolean donor edge".into());
                    }
                } else {
                    sides.insert((a, b), (i + offset, flag));
                }
            }
        }
        if !sides.is_empty() {
            return Err("Open Boolean operand".into());
        }
    }
    let mut result = Vec::new();
    let mut pending = BTreeMap::<(usize, usize), (usize, usize)>::new();
    for (face, &parent) in mesh.faces.iter().zip(parents) {
        for (j, &a) in face.verts.iter().enumerate() {
            let b = face.verts[(j + 1) % face.verts.len()];
            if let Some((index, other)) = pending.remove(&(b, a)) {
                let flag = if parent == other {
                    0 // An internal tessellation edge.
                } else if (parent < split) != (other < split) {
                    2 // The cut separates two independent UV charts.
                } else {
                    *marks.get(&(other.min(parent), other.max(parent)))
                        .ok_or("Missing Boolean donor edge")?
                };
                result[index] = flag;
                result.push(flag);
            } else {
                pending.insert((a, b), (result.len(), parent));
                result.push(0);
            }
        }
    }
    if !pending.is_empty() {
        return Err("Open Boolean cut".into());
    }
    Ok(result)
}

// Studio supplies placed, outward XYZ polygons in metres. Both operands stay
// in this frame, including source loop indices and the analytic box normals.
fn boolean_box(input: &[u8]) -> Result<serde_json::Value, String> {
    use crate::boolean::{BoolOp, BooleanSource, boolean_op_with_corner_map};
    let request: BooleanRequest = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if request.center.iter().any(|v| !v.is_finite() || v.abs() > 10000.)
        || request.size.iter().any(|v| !v.is_finite() || *v <= 0. || *v > 20000.) {
        return Err("Invalid cutter center or dimensions".into());
    }
    let op = match request.operation.as_str() {
        "DIFFERENCE" => BoolOp::Difference,
        "UNION" => BoolOp::Union,
        "INTERSECT" => BoolOp::Intersect,
        _ => return Err("Unknown Boolean operation".into()),
    };
    let mut base = request.source.checked_mesh()?;
    let sizes = || base.faces.iter().map(|f| f.verts.len());
    if request.normals.as_ref().is_some_and(|rows| rows.iter().map(Vec::len).ne(sizes()))
        || request.colors.as_ref().is_some_and(|rows| rows.iter().map(Vec::len).ne(sizes()))
        || request.tool_color.is_some() != request.colors.is_some()
    {
        return Err("Incomplete Boolean corner layers".into());
    }
    // A placed difference may cut one of several independent copies.
    // Reuse the same per-shell bounds and manifold checks as face edits.
    let placed = request.operation == "DIFFERENCE";
    let before = check_edit_mesh(&base, placed)?;
    for (f, row) in base.faces.iter_mut().zip(&request.source.faces) {
        if request.tool.is_none() && row.flags.iter().any(|&v| v != 0) {
            return Err("Boolean requires unmarked edges".into());
        }
        f.uvs.extend(row.uv0.iter().copied());
    }
    let tool = if let Some(input) = &request.tool {
        let mut tool = input.checked_mesh()?;
        check_mesh(&tool)?;
        if !placed || before.components != 1 || request.source.faces[0].uv0.is_empty()
            || input.faces[0].uv0.is_empty() {
            return Err("Expected two closed UV operands for Difference".into());
        }
        for (f, row) in tool.faces.iter_mut().zip(&input.faces) {
            f.uvs.extend(row.uv0.iter().copied());
        }
        tool
    } else {
        let [x,y,z] = request.size;
        let mut tool = crate::primitives::make_box(x, y, z, 1);
        tool.translate(Vec3::from_array(request.center));
        check_mesh(&tool)?;
        for f in &mut tool.faces {
            f.uvs.extend([[0.,0.], [1.,0.], [1.,1.], [0.,1.]]);
        }
        tool
    };
    let mut samples = Vec::new();
    let (mesh, donors) = boolean_op_with_corner_map(&base, &tool, op, None, 2, |source, c| {
        samples.push((source, c));
    })?;
    let after = check_edit_mesh(&mesh, before.components > 1)?;
    if after.components != before.components {
        return Err("The cutter must preserve the number of separate placements".into());
    }
    let mut tool_faces = 0;
    let parents: Vec<_> = donors.iter().map(|d| match d {
        BooleanSource::Base(i) => *i,
        BooleanSource::Tool(i) => { tool_faces += 1; base.faces.len() + *i }
    }).collect();
    if tool_faces == 0 || tool_faces == donors.len() {
        return Err("Select a cutter crossing the solid boundary".into());
    }
    let points: Vec<_> = mesh.verts.iter().map(|p| p.to_array()).collect();
    let faces: Vec<_> = mesh.faces.iter().map(|f| f.verts.to_vec()).collect();
    let uv: Vec<_> = mesh.faces.iter().flat_map(|f| f.uvs.iter().copied()).collect();
    let mut normals: Vec<_> = mesh.compute_corner_normals().into_iter().flatten().map(|v| v.to_array()).collect();
    if samples.len() != normals.len() {
        return Err("Missing Boolean corner samples".into());
    }
    let mut colors = Vec::new();
    for (i, (source, sample)) in samples.into_iter().enumerate() {
        match source {
            BooleanSource::Base(face) => {
                if let Some(rows) = &request.normals {
                    normals[i] = sample.interpolate_normal(&rows[face])
                        .ok_or("Ambiguous Boolean corner normal")?.map(f64::from);
                }
                if let Some(rows) = &request.colors {
                    colors.push(sample.interpolate(&rows[face]).ok_or("Invalid Boolean corner color")?);
                }
            }
            BooleanSource::Tool(_) => {
                if let Some(tint) = request.tool_color {
                    colors.push(tint);
                }
            }
        }
    }
    let changed = crate::spatial::volume_changed(
        before.volume, after.volume, request.operation == "UNION", 1e-9,
    );
    let edges = request.tool.as_ref()
        .map(|input| boolean_marks(&request.source, input, &mesh, &parents)).transpose()?;
    Ok(serde_json::json!({"points":points, "faces":faces, "uv":uv, "colors":colors, "edges":edges,
        "volumeChanged":changed,
        "parents":parents, "normals":normals, "before":before.volume, "after":after.volume}))
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_boolean_box_json_v1(
    input: *const u8, len: usize, output: *mut u8, capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, boolean_box) }
}
// END fork geometry adapters

// v1 FACE_AREA with weight 50 has a unit rank multiplier for every face.
// No fan split, group filter or strength masks. Keep Sculta's native area
// and direction, including contributions below its CAD smoothing cutoff.
fn area_normals(input: &[u8]) -> Result<serde_json::Value, String> {
    let source: crate::studio_edge_split::Source =
        serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if !(6..=32).contains(&source.faces.len()) || source.faces.iter().any(|f| f.points.len() != 4) {
        return Err("WeightedNormal needs 6–32 quad panels".into());
    }
    let mesh = source.checked_mesh()?;
    check_mesh(&mesh)?;
    check_convex_faces(&mesh, false)?;
    let normals = mesh.area_weighted_vertex_normals()?;
    let normals: Vec<_> = normals.into_iter().map(Vec3::to_array).collect();
    Ok(serde_json::json!({ "normals": normals }))
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_weighted_normal_v1() -> u32 {
    1
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_weighted_normal_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, area_normals) }
}

// Full-strength radial COPY in local metres. The implicit ellipsoid has the
// input bounds' aspect ratio. Its gradient is proportional to (p-c)/size².
// Return one direction per point so callers retain their ordered corner IDs.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RadialField {
    points: Vec<[f64; 3]>,
    center: [f64; 3],
}

fn radial_normals(input: &[u8]) -> Result<serde_json::Value, String> {
    let field: RadialField = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if !(4..=MAX_ELEMENTS).contains(&field.points.len())
        || field
            .points
            .iter()
            .chain([&field.center])
            .flatten()
            .any(|v| !v.is_finite() || v.abs() > 1.0e6)
    {
        return Err("Invalid radial NormalEdit coordinates".into());
    }
    let mut mesh = PolyMesh::new();
    mesh.verts = field.points.into_iter().map(Vec3::from_array).collect();
    let normals = mesh.radial_vertex_normals(Vec3::from_array(field.center))?;
    let normals: Vec<_> = normals.into_iter().map(Vec3::to_array).collect();
    Ok(serde_json::json!({ "normals": normals }))
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_normal_edit_v1() -> u32 {
    1
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_normal_edit_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, radial_normals) }
}

// Static v1 Wave field. Mesh edits and selection stay in the shared SetPosition path.
// Input uses v1 XZY metres, so the displacement is on Studio Y.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WaveField {
    points: Vec<[f64; 3]>,
    motion: String,
    time: f64,
    height: f64,
    width: f64,
    speed: f64,
    start_position: [f64; 3],
    use_cyclic: bool,
}

fn wave_offsets(input: &[u8]) -> Result<serde_json::Value, String> {
    let field: WaveField = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    if !(1..=MAX_ELEMENTS).contains(&field.points.len())
        || !(0.01..=10.0).contains(&field.width)
        || field.height.abs() > 1.0
        || field.time.abs() > 1000.0
        || field.speed.abs() > 10.0
        || field
            .points
            .iter()
            .chain([&field.start_position])
            .flatten()
            .any(|v| !v.is_finite() || v.abs() > 1.0e6)
    {
        return Err("Invalid static Wave coordinates or parameters".into());
    }
    use crate::deform::{WaveMotion, wave_heights};
    let motion = match field.motion.as_str() {
        "X" => WaveMotion::X,
        "Y" => WaveMotion::Y,
        "CIRCULAR_XY" => WaveMotion::XY,
        _ => return Err("Unknown Wave motion".into()),
    };
    let points: Vec<_> = field.points.into_iter().map(Vec3::from_array).collect();
    let heights = wave_heights(
        &points,
        motion,
        Vec3::from_array(field.start_position),
        f64::from(field.time as f32 * field.speed as f32),
        f64::from(field.width as f32),
        f64::from(field.height as f32),
        field.use_cyclic,
    )?;
    let offsets: Vec<_> = heights.into_iter().map(|z| [0.0, z, 0.0]).collect();
    Ok(serde_json::json!({ "offsets": offsets, "positionDecimals": 6 }))
}

#[unsafe(no_mangle)]
pub extern "C" fn propc_sculta_wave_v1() -> u32 {
    1
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_wave_json_v1(
    input: *const u8,
    len: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, wave_offsets) }
}

// BEGIN fork vertex charts
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CapRequest {
    junctions: Option<Vec<(usize, Vec<usize>, usize, Vec<Vec<[f64; 3]>>)>>,
    merge: Option<Vec<(usize, usize, usize, [f32; 2])>>,
    strips: Option<Vec<(usize, usize, Vec<[[f64; 3]; 4]>)>>,
    strip_domains: Option<(Option<Vec<u32>>, bool)>,
    grid: Option<(Vec<usize>, String, f64, usize, f32, bool)>,
    points: Vec<[f64; 3]>,
    faces: Vec<Vec<usize>>,
    uv: Vec<[f32; 2]>,
    colors: Vec<[f32; 4]>,
    slots: Vec<u16>,
    caps: Vec<(usize, Vec<[f64; 3]>)>,
}

pub fn studio_vertex_grid(
    mesh: &PolyMesh, ids: &[usize], mode: &str, amount: f64, n: usize, profile: f32, clamp: bool,
) -> Result<ops::VertexBevel, String> {
    let measure = match mode {
        "bevelVertex" => BevelMeasure::Offset,
        "bevelVertexWidth" => BevelMeasure::Width,
        "bevelVertexDepth" => BevelMeasure::Depth,
        "bevelVertexPercent" => BevelMeasure::Percent,
        "bevelVertexAbsolute" => BevelMeasure::Absolute,
        _ => return Err("Invalid vertex size mode".into()),
    };
    let before = check_mesh(mesh)?;
    if !(2..=1000).contains(&n) || ids.is_empty() || ids.len() > mesh.verts.len() {
        return Err("Invalid vertex grid request".into());
    }
    let mut degree = vec![0usize; mesh.verts.len()];
    for face in &mesh.faces {
        for &v in &face.verts { degree[v] += 1; }
    }
    let mut points = mesh.verts.len() - ids.len();
    let mut faces = mesh.faces.len();
    let (half, odd) = (n / 2, n % 2);
    for &v in ids {
        let d = *degree.get(v).ok_or("Unknown vertex")?;
        points += d * (n + half * (half + odd - 1)) + (1 - odd);
        faces += d * half * (half + odd) + odd;
        if points > MAX_ELEMENTS || faces > MAX_ELEMENTS {
            return Err("Vertex grid exceeds 20000 points or polygons".into());
        }
    }
    let grid = ops::bevel_vertices_profile(mesh, ids, amount, measure,
        clamp.then_some(0.0001), n as u16, profile, 1)?;
    let after = check_mesh(&grid.mesh)?;
    if before.components != after.components || before.euler != after.euler
        || grid.mesh.verts.len() != points || grid.mesh.faces.len() != faces {
        return Err("Vertex grid changed topology or dimensions".into());
    }
    check_bevel_surface(&grid.mesh, mesh.faces.len(), profile == 0.25, true)?;
    Ok(grid)
}

// Evaluate the same source chart on saved authoring layers as on the live part.
fn cap_layers(input: &[u8]) -> Result<serde_json::Value, String> {
    let req = match serde_json::from_slice::<CapRequest>(input) {
        Ok(req) => req,
        // A one-field struct also accepts a one-element sequence in serde.
        Err(error) if input.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'{') => {
            #[derive(Deserialize)]
            #[serde(deny_unknown_fields)]
            struct Profile { profile: f32 }
            let Profile { profile } = serde_json::from_slice(input).map_err(|_| error.to_string())?;
            let power = crate::bevel::exponent(profile).ok_or("Invalid bevel profile")?;
            return Ok(serde_json::json!({"square": power == f64::INFINITY}));
        },
        Err(error) => return Err(error.to_string()),
    };
    if req.points.len() > MAX_ELEMENTS || req.faces.len() + req.caps.len() > MAX_ELEMENTS
        || req.strip_domains.is_some() && req.strips.is_none()
        || req.faces.len() != req.slots.len() || usize::from(!req.caps.is_empty()) + usize::from(req.grid.is_some()) + usize::from(req.strips.is_some()) + usize::from(req.merge.is_some()) + usize::from(req.junctions.is_some()) != 1
    {
        return Err("Invalid cap chart dimensions".into());
    }
    let mut mesh = PolyMesh::new();
    mesh.verts = req.points.into_iter().map(Vec3::from_array).collect();
    let mut offset = 0;
    for (q, slot) in req.faces.into_iter().zip(req.slots) {
        let end = offset + q.len();
        let id = mesh.add_face(smallvec::SmallVec::from_vec(q), 1, None);
        let f = &mut mesh.faces[id];
        f.mat_id = slot;
        if !req.uv.is_empty() {
            f.uvs = req.uv.get(offset..end).ok_or("Missing source UVs")?.to_vec();
        }
        if !req.colors.is_empty() {
            f.colors = req.colors.get(offset..end).ok_or("Missing source colors")?.to_vec();
        }
        offset = end;
    }
    if [req.uv.len(), req.colors.len()].iter().any(|&n| n != 0 && n != offset) {
        return Err("Unexpected source corners".into());
    }
    if let Some((ids, mode, amount, n, profile, clamp)) = req.grid {
        let grid = studio_vertex_grid(&mesh, &ids, &mode, amount, n, profile, clamp)?;
        let out = grid.mesh;
        return Ok(serde_json::json!({
            "points": out.verts.into_iter().map(Vec3::to_array).collect::<Vec<_>>(),
            "layers": out.faces.into_iter().map(|f| (f.verts.into_vec(), f.uvs, f.colors)).collect::<Vec<_>>(),
            "patches": grid.patches.into_iter().map(|p| (p.vertex, p.first_face, p.donors)).collect::<Vec<_>>(),
        }));
    }
    let charts = ops::VertexCapCharts::new(&mesh)?;
    if let Some(junctions) = req.junctions {
        let mut total = mesh.faces.len();
        let mut rows = Vec::new();
        for (v, neighbors, n, grid) in junctions {
            total += grid.len();
            if total > MAX_ELEMENTS { return Err("Junction exceeds face budget".into()); }
            let loops: Vec<Vec<_>> = grid.into_iter().map(|q|
                q.into_iter().map(Vec3::from_array).collect()).collect();
            let samples = charts.junction_samples(v, &neighbors, n, &loops)?;
            rows.push(samples.into_iter().map(|s| (s.face, s.uvs, s.colors)).collect::<Vec<_>>());
        }
        return Ok(serde_json::json!({"junctions": rows}));
    }
    if let Some(merge) = req.merge {
        if merge.len() > MAX_ELEMENTS * 8 { return Err("UV samples exceed corner budget".into()); }
        let corners: Vec<_> = merge.into_iter().map(|(vertex, source_vertex, source_face, uv)|
            ops::ProfileUvCorner { vertex, source_vertex, source_face, uv }).collect();
        return Ok(serde_json::json!({"merged": charts.merged_corner_uvs(&corners)?}));
    }
    if let Some(strips) = req.strips {
        let mut rows = Vec::new();
        let mut total = mesh.faces.len();
        let edges: Vec<_> = strips.iter().map(|(a, b, _)| (*a, *b)).collect();
        let mask = charts.profile_layer_mask(&edges)?;
        for ((a, b, run), sampled) in strips.into_iter().zip(mask) {
            total += run.len();
            if total > MAX_ELEMENTS { return Err("Strip chart exceeds face budget".into()); }
            let binding = charts.edge_strip(a, b, run.len())?;
            // profile_layer_mask includes direct seams and material changes across the selected component.
            let layers = if sampled {
                if let Some((roles, custom_normals)) = &req.strip_domains {
                    charts.check_strip_domains(&binding, roles.as_deref(), *custom_normals)?;
                }
                let quads: Vec<_> = run.into_iter().map(|q| q.map(Vec3::from_array)).collect();
                Some(charts.strip_samples(a, b, &quads)?.into_iter()
                    .map(|s| (s.face, s.uvs, s.colors)).collect::<Vec<_>>())
            } else { None };
            rows.push((binding.faces, layers));
        }
        return Ok(serde_json::json!({"strips": rows}));
    }
    let mut caps = Vec::new();
    for (v, points) in req.caps {
        let cuts: Vec<_> = points.into_iter().map(Vec3::from_array).collect();
        let layer = charts.project(v, &cuts)?;
        caps.push(layer.map(|x| (x.face, x.uvs, x.colors)));
    }
    Ok(serde_json::json!({"caps": caps}))
}

/// # Safety
/// The buffers must meet the requirements of propc_sculta_operations_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_vertex_charts_v1(
    input: *const u8, len: usize, output: *mut u8, capacity: usize,
) -> usize {
    unsafe { run_json(input, len, output, capacity, cap_layers) }
}
// END fork vertex charts

/// # Safety
/// Caller provides np positions and nt complete triangles, two disjoint
/// writable buffers of nt vectors, and non-overlapping aligned storage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_indexed_areas_v1(
    np: usize, nt: usize, points: *const [f32;3], indices: *const [u32;3],
    areas: *mut [f32;3], volume: *mut [f32;3],
) -> i32 {
    if np.min(nt) == 0 || np.max(nt) > 4_000_000
        || points.is_null() || indices.is_null() || areas.is_null() || volume.is_null()
        || !points.is_aligned() || !indices.is_aligned() || !areas.is_aligned() || !volume.is_aligned()
    { return -1; }
    catch_unwind(|| {
        let p = unsafe { slice::from_raw_parts(points, np) };
        let t = unsafe { slice::from_raw_parts(indices, nt) };
        let Ok(rows) = crate::spatial::indexed_areas(p, t) else { return -1; };
        let Ok(terms) = crate::spatial::volume_terms(p, t, &rows) else { return -1; };
        unsafe {
            areas.copy_from_nonoverlapping(rows.as_ptr(), nt);
            volume.copy_from_nonoverlapping(terms.as_ptr(), nt);
        }
        0
    }).unwrap_or(-1)
}

/// # Safety
/// Input contains nt aligned volume terms.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_positive_volume_v1(nt: usize, terms: *const [f32;3]) -> i32 {
    if nt == 0 || nt > 4_000_000 || terms.is_null() || !terms.is_aligned() { return -1; }
    catch_unwind(|| {
        crate::spatial::positive_volume(unsafe { slice::from_raw_parts(terms, nt) })
            .map(i32::from).unwrap_or(-1)
    }).unwrap_or(-1)
}

/// # Safety
/// Caller provides nt triangles and area vectors, nt output triangles
/// and np output directions in disjoint aligned buffers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn propc_sculta_orient_indices_v1(
    np: usize, nt: usize, indices: *const [u32;3], areas: *const [f32;3], reverse: u32,
    output: *mut [u32;3], normals: *mut [f32;3],
) -> i32 {
    if np.min(nt) == 0 || np.max(nt) > 4_000_000 || reverse > 1
        || indices.is_null() || areas.is_null() || output.is_null() || normals.is_null()
        || !indices.is_aligned() || !areas.is_aligned() || !output.is_aligned() || !normals.is_aligned()
    { return -1; }
    catch_unwind(|| {
        let t = unsafe { slice::from_raw_parts(indices, nt) };
        let a = unsafe { slice::from_raw_parts(areas, nt) };
        let Ok((rows, directions)) = crate::spatial::oriented_indices(np, t, a, reverse != 0) else { return -1; };
        unsafe {
            output.copy_from_nonoverlapping(rows.as_ptr(), nt);
            normals.copy_from_nonoverlapping(directions.as_ptr(), np);
        }
        0
    }).unwrap_or(-1)
}

#[path = "studio_influence.rs"]
mod studio_influence;
