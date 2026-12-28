//! Edits of connectivity: insets, ring cuts, bridges, edge dissolving and halving, and undoing
//! subdivision.

use sculta_core::bridge::bridge_loops;
use sculta_core::invariants::MeshInvariants;
use sculta_core::math::Vec3;
use sculta_core::mesh::{DirectedFaceIndex, PolyMesh};
use sculta_core::ops::{
    extrude_faces, inset_faces, inset_individual_faces, subsurf_catmull_clark,
};
use sculta_core::primitives::make_box;
use sculta_core::quad_ring::cut_quad_ring;
use sculta_core::selector::FaceSelector;

const UNIT_SQUARE: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];

fn box_with_uvs(x: f64, y: f64, z: f64) -> PolyMesh {
    let mut mesh = make_box(x, y, z, 1);
    for face in &mut mesh.faces {
        face.uvs = UNIT_SQUARE.to_vec();
    }
    mesh
}

fn is_solid(mesh: &PolyMesh) -> bool {
    MeshInvariants::compute(mesh).is_valid_solid()
}

/// Call `query` and check that it did not touch the mesh.
fn unchanged<T>(mesh: &PolyMesh, query: impl FnOnce(&PolyMesh) -> T) -> T {
    let before = serde_json::to_string(mesh).expect("mesh to JSON");
    let result = query(mesh);
    assert_eq!(before, serde_json::to_string(mesh).expect("mesh to JSON"));
    result
}

#[test]
fn extrusion_walls_unfold_from_the_cap() {
    let base = make_box(2.0, 2.0, 1.0, 1);
    let mesh = extrude_faces(&base, &FaceSelector::Top, 0.5, None, 2).expect("extrude the top");
    let tagged = |tag: &str| -> Vec<usize> {
        (0..mesh.faces.len()).filter(|&f| mesh.faces[f].has_tag(tag)).collect()
    };
    let (caps, walls) = (tagged("cap"), tagged("wall"));
    assert_eq!((caps.len(), walls.len()), (1, 4));
    let unfold = |wall: usize, cap_uvs: &[[f32; 2]]| {
        unchanged(&mesh, |m| m.extrusion_wall_uvs(caps[0], wall, cap_uvs))
    };

    assert_eq!(
        unfold(walls[0], &UNIT_SQUARE),
        Ok([[0.0, -0.25], [1.0, -0.25], [1.0, 0.0], [0.0, 0.0]])
    );
    for &wall in &walls {
        let uvs = unfold(wall, &UNIT_SQUARE).expect("a wall beside the cap");
        let ring = &mesh.faces[wall].verts;
        let mut upright = 0;
        for i in 0..4 {
            let j = (i + 1) % 4;
            let along = mesh.verts[ring[j]] - mesh.verts[ring[i]];
            if along.z.abs() > 0.1 {
                upright += 1;
                let length = (uvs[j][0] - uvs[i][0]).hypot(uvs[j][1] - uvs[i][1]);
                assert!((length - 0.25).abs() < 1e-6);
            }
        }
        assert_eq!(upright, 2);
    }

    assert!(unfold(walls[0], &[[0.5, 0.5]; 4]).is_err(), "all equal");
    assert!(unfold(walls[0], &UNIT_SQUARE[..3]).is_err(), "one missing");
    let on_a_line = [[0.0, 0.0], [0.25, 0.25], [0.5, 0.5], [1.0, 1.0]];
    assert!(unfold(walls[0], &on_a_line).is_err());
}

#[test]
fn individual_inset_treats_neighbours_separately() {
    let mut mesh = PolyMesh::new();
    for y in [0.0, 1.0] {
        for x in [0.0, 1.0, 2.0] {
            mesh.add_vert(Vec3::new(x, y, 0.0));
        }
    }
    mesh.add_face([0, 1, 4, 3], 1, None);
    mesh.add_face([1, 2, 5, 4], 1, None);
    let inner = |m: &PolyMesh| m.faces.iter().filter(|f| f.has_tag("inner")).count();

    let each = unchanged(&mesh, |m| inset_individual_faces(m, &FaceSelector::All, 0.1, 0.0, 2))
        .expect("inset");
    assert_eq!(each.faces.len(), 10);
    assert_eq!(inner(&each), 2);
    for (group, source) in each.faces.chunks(5).zip(&mesh.faces) {
        assert_eq!(group[4].lineage, source.lineage);
    }
    let merged = inset_faces(&mesh, &FaceSelector::All, 0.1, 0.0, 2).expect("inset");
    assert_eq!(inner(&merged), 1);
    assert!(inset_individual_faces(&mesh, &FaceSelector::All, 0.0, 0.0, 2).is_err());
}

#[test]
fn quad_ring_cut_adds_loops_around_a_box() {
    let mesh = box_with_uvs(2.0, 4.0, 8.0);
    let cut = |edge, fractions: &[f64]| unchanged(&mesh, |m| cut_quad_ring(m, edge, fractions, 2));
    let ring = cut([0, 4], &[0.25, 0.5]).expect("ring of four quads");
    assert_eq!((ring.mesh.verts.len(), ring.mesh.faces.len()), (16, 14));
    assert_eq!((ring.source_faces.len(), ring.edges.len()), (14, 8));
    assert_eq!((ring.mesh.verts[8].z, ring.mesh.verts[9].z), (-2.0, 0.0));
    assert!((ring.mesh.signed_volume() - 64.0).abs() < 1e-9);
    assert!(ring.mesh.faces.iter().all(|f| f.uvs.len() == 4));

    assert!(cut([0, 6], &[0.5]).is_err(), "diagonal");
    assert!(cut([0, 4], &[0.5, 0.25]).is_err());
    assert!(cut([0, 4], &[0.0]).is_err());
}

#[test]
fn bridge_joins_two_boxes() {
    let mut mesh = box_with_uvs(2.0, 2.0, 2.0);
    let mut upper = mesh.clone();
    upper.translate(Vec3::new(0.0, 0.0, 4.0));
    mesh.append_mesh(&upper);
    let bridge = |m: &PolyMesh| {
        unchanged(m, |m| bridge_loops(m, &[4, 5, 6, 7], &[8, 11, 10, 9], 0, 2))
    };

    let closed = bridge(&mesh).expect("facing caps");
    assert_eq!(closed.rails, [[4, 8], [5, 9], [6, 10], [7, 11]]);
    assert_eq!((closed.mesh.faces.len(), closed.mesh.verts.len()), (14, 16));
    assert!(is_solid(&closed.mesh));
    assert!((closed.mesh.signed_volume() - 24.0).abs() < 1e-9);
    assert_eq!(closed.mesh.faces[10].uvs.len(), 4);

    // The caps are the first box's top, face 0, and the second box's bottom, face 7.
    let mut half_open = mesh.clone();
    half_open.faces.remove(7);
    assert!(bridge(&half_open).is_err(), "only one cap");
    let mut open = half_open;
    open.faces.remove(0);
    let from_open = bridge(&open).expect("two open rims");
    assert_eq!(from_open.mesh.faces.len(), 14);
    assert_eq!(from_open.mesh.faces[10].uvs, closed.mesh.faces[10].uvs);
}

/// A 2 x 2 x 2 box with one more vertex an eighth of the way along the first edge of face 0, and
/// that edge.
fn box_with_split_edge() -> (PolyMesh, [usize; 2]) {
    let mut mesh = make_box(2.0, 2.0, 2.0, 1);
    let (a, b) = (mesh.faces[0].verts[0], mesh.faces[0].verts[1]);
    let extra = mesh.add_vert(mesh.verts[a].lerp(mesh.verts[b], 0.125));
    for face in &mut mesh.faces {
        let n = face.verts.len();
        let side = (0..n).find(|&i| {
            let pair = (face.verts[i], face.verts[(i + 1) % n]);
            pair == (a, b) || pair == (b, a)
        });
        if let Some(i) = side {
            face.verts.insert(i + 1, extra);
        }
    }
    (mesh, [a, b])
}

#[test]
fn short_edge_dissolves_into_its_near_end() {
    let (mut mesh, [near, far]) = box_with_split_edge();
    let extra = 8;
    assert!(is_solid(&mesh));
    let (out, map) =
        unchanged(&mesh, |m| m.dissolve_short_edge([near, extra], 0.3)).expect("0.25 is short");
    assert_eq!((out.verts.len(), out.faces.len()), (8, 6));
    assert_eq!(map[extra], map[near]);
    assert!(is_solid(&out));
    assert!(mesh.dissolve_short_edge([near, extra], 0.25).is_err(), "not below the threshold");

    // U runs along the edge. It may be dropped only where it is linear.
    let start = mesh.verts[near];
    let along = (mesh.verts[far] - start) / 2.0;
    let verts = mesh.verts.clone();
    for face in &mut mesh.faces {
        face.uvs = face.verts.iter().map(|&v| [(verts[v] - start).dot(along) as f32, 0.5]).collect();
    }
    assert!(mesh.dissolve_short_edge([near, extra], 0.3).is_ok());
    let corner = mesh.faces[0].verts.iter().position(|&v| v == extra).expect("on face 0");
    mesh.faces[0].uvs[corner][1] += 0.1;
    assert!(mesh.dissolve_short_edge([near, extra], 0.3).is_err());
}

#[test]
fn bisect_edges_adds_midpoints_to_both_faces() {
    let mut mesh = box_with_uvs(2.0, 4.0, 6.0);
    let ring = mesh.faces[0].verts.clone();
    let edges = [[ring[1], ring[0]], [ring[1], ring[2]]];
    let out = unchanged(&mesh, |m| m.bisect_edges(&edges)).expect("two edges of the box");
    assert_eq!((out.verts.len(), out.faces.len()), (10, 6));
    assert!(is_solid(&out));
    assert_eq!((out.faces[0].verts.len(), out.faces[0].uvs.len()), (6, 6));

    assert!(mesh.bisect_edges(&[[0, 6]]).is_err(), "diagonal");
    assert!(mesh.bisect_edges(&[[0, 1], [1, 0]]).is_err(), "same edge twice");
    mesh.faces[3].uvs.pop();
    assert!(mesh.bisect_edges(&edges).is_err(), "a UV is missing");
}

#[test]
fn unsubdivide_plan_recovers_the_original_box() {
    let coarse = make_box(2.0, 3.0, 4.0, 1);
    let mut fine = subsurf_catmull_clark(&coarse, 2, 2);
    let plan = |m: &PolyMesh, passes| unchanged(m, |m| m.unsubdivide_plan(0, passes));

    let untouched = plan(&fine, 0).expect("a regular quad surface");
    assert_eq!((untouched.survivors.len(), untouched.quads.len()), (0, fine.faces.len()));
    assert_eq!(plan(&fine, 2).expect("one level").quads.len(), 24);

    let full = plan(&fine, 4).expect("two levels");
    assert_eq!(full.survivors.iter().map(Vec::len).collect::<Vec<_>>(), [50, 26, 14, 8]);
    assert!(full.survivors.iter().all(|kept| kept.is_sorted() && kept[0] == 0));
    assert_eq!(full.quads.len(), 6);
    let mut faces = DirectedFaceIndex::new(coarse.faces.iter().map(|f| f.verts.as_slice()));
    let mut found: Vec<usize> = full
        .quads
        .iter()
        .map(|quad| faces.take(quad).expect("a face of the box, wound the same way").0)
        .collect();
    found.sort_unstable();
    assert_eq!(found, [0, 1, 2, 3, 4, 5]);

    assert!(plan(&fine, 5).is_err(), "box corners have three quads, not four");
    fine.faces.pop();
    assert!(plan(&fine, 2).is_err(), "the surface is open");
}
