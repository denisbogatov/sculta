//! Lookups, UV islands, weights and per-vertex position queries.

use sculta_core::boolean::CornerSample;
use sculta_core::boundary::winding_plan;
use sculta_core::box_grid::sharp_box_grid;
use sculta_core::edge_split::split_edge_fans;
use sculta_core::influence::Distance;
use sculta_core::invariants::MeshInvariants;
use sculta_core::math::Vec3;
use sculta_core::mesh::{DirectedFaceIndex, EdgeAdjacency, PolyMesh, SurfaceReport};
use sculta_core::primitives::make_box;
use sculta_core::uv::indexed_islands;

fn mesh_of(verts: &[[f64; 3]], faces: &[&[usize]]) -> PolyMesh {
    let mut mesh = PolyMesh::new();
    mesh.verts = verts.iter().map(|&p| Vec3::from_array(p)).collect();
    for &face in faces {
        mesh.add_face(face.to_vec(), 1, None);
    }
    mesh
}

/// The four sides of a face as vertex pairs.
fn sides(mesh: &PolyMesh, face: usize) -> Vec<(usize, usize)> {
    let ring = &mesh.faces[face].verts;
    (0..ring.len()).map(|i| (ring[i], ring[(i + 1) % ring.len()])).collect()
}

/// Call `query` and check that it did not touch the mesh.
fn unchanged<T>(mesh: &PolyMesh, query: impl FnOnce(&PolyMesh) -> T) -> T {
    let before = serde_json::to_string(mesh).expect("mesh to JSON");
    let result = query(mesh);
    assert_eq!(before, serde_json::to_string(mesh).expect("mesh to JSON"));
    result
}

#[test]
fn corner_samples_blend_attributes_and_normals() {
    let half = CornerSample { indices: [2, 0, 1], weights: [0.5, 0.5, 0.0] };
    let red = [1.0f32, 0.0, 0.0, 1.0];
    let green = [0.0f32, 1.0, 0.0, 1.0];
    let clear_blue = [0.0f32, 0.0, 1.0, 0.0];
    assert_eq!(half.interpolate(&[red, green, clear_blue]), Some([0.5, 0.0, 0.5, 0.5]));
    assert_eq!(half.interpolate(&[red, green]), None);

    let (x, y, z) = ([1.0f32, 0.0, 0.0], [0.0f32, 1.0, 0.0], [0.0f32, 0.0, 1.0]);
    let n = half.interpolate_normal(&[x, z, y]).expect("X and Y do not cancel");
    let diagonal = std::f32::consts::FRAC_1_SQRT_2;
    for (got, want) in n.into_iter().zip([diagonal, diagonal, 0.0]) {
        assert!((got - want).abs() < 1e-6);
    }
    assert_eq!(half.interpolate_normal(&[x, z]), None);
    assert_eq!(half.interpolate_normal(&[x, z, [-1.0, 0.0, 0.0]]), None, "opposite normals");

    let exact = CornerSample { indices: [2, 0, 1], weights: [0.0, 1.0, 0.0] };
    let signed_zero = [-0.0f32, 1.0, -0.0];
    let bits = |v: [f32; 3]| v.map(f32::to_bits);
    let layer = [signed_zero, x, y];
    assert_eq!(exact.interpolate(&layer).map(bits), Some(bits(signed_zero)));
    assert_eq!(exact.interpolate_normal(&layer).map(bits), Some(bits(signed_zero)));
}

#[test]
fn directed_face_index_hands_out_unique_loops_once() {
    let sources: [&[usize]; 3] = [&[5, 2, 7, 3], &[10, 11, 12], &[12, 10, 11]];
    let mut index = DirectedFaceIndex::new(sources);
    assert_eq!(index.take(&[3, 7, 2, 5]), None, "reversed");
    assert_eq!(index.take(&[7, 3, 5, 2]), Some((0, 2)));
    assert_eq!(index.take(&[2, 7, 3, 5]), None, "already taken");
    assert_eq!(index.take(&[11, 12, 10]), None, "ambiguous");

    let malformed: [&[usize]; 2] = [&[1, 2], &[4, 5, 4, 6]];
    let mut index = DirectedFaceIndex::new(malformed);
    assert_eq!(index.take(&[1, 2]), None);
    assert_eq!(index.take(&[4, 5, 4, 6]), None);
}

#[test]
fn directed_face_index_shift_maps_corners() {
    let source = [9usize, 4, 6, 1, 8];
    for turn in 0..source.len() {
        let mut query = source;
        query.rotate_left(turn);
        let mut index = DirectedFaceIndex::new([source.as_slice()]);
        let (face, shift) = index.take(&query).expect("same loop");
        assert_eq!((face, shift), (0, turn));
        for (j, v) in query.into_iter().enumerate() {
            assert_eq!(v, source[(j + shift) % source.len()]);
        }
    }
}

#[test]
fn surface_report_counts_edge_and_fan_defects() {
    let report = |loops: &[&[usize]]| {
        EdgeAdjacency::from_loops(loops.iter().copied()).surface_report().expect("report")
    };
    assert_eq!(
        report(&[&[7, 1, 2], &[7, 3, 4], &[3, 4, 5]]),
        SurfaceReport {
            boundary_edges: 7,
            inconsistent_edges: 1,
            overused_edges: 0,
            disconnected_fans: vec![7],
        }
    );
    let book = report(&[&[0, 1, 2], &[1, 0, 3], &[0, 1, 4]]);
    assert_eq!(book.overused_edges, 1);
    assert!(book.disconnected_fans.is_empty());

    let mesh = make_box(1.0, 2.0, 3.0, 1);
    assert_eq!(
        mesh.build_adjacency().surface_report().expect("report"),
        SurfaceReport {
            boundary_edges: 0,
            inconsistent_edges: 0,
            overused_edges: 0,
            disconnected_fans: Vec::new(),
        }
    );
}

#[test]
fn indexed_islands_split_at_cuts_and_uv_gaps() {
    let corners = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]];
    let mut mesh = mesh_of(&corners, &[&[0, 1, 2], &[2, 1, 3]]);
    let uv = [[0.0f32, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]];
    let uncut = [false; 6];
    let whole = vec![vec![0, 1]];
    let halves = vec![vec![0], vec![1]];
    let islands = |uv: &[[f32; 2]], cut: &[bool]| unchanged(&mesh, |m| indexed_islands(m, uv, cut));
    assert_eq!(islands(&uv, &uncut), Ok(whole));

    // Corner 3 is where the second triangle starts along the shared edge.
    let mut cut = uncut;
    cut[3] = true;
    assert_eq!(islands(&uv, &cut), Ok(halves.clone()));
    let mut gap = uv;
    gap[4][1] += 1e-6;
    assert_eq!(islands(&gap, &uncut), Ok(halves));

    assert!(islands(&uv[..5], &uncut).is_err());
    mesh.faces[1].verts.reverse();
    assert!(indexed_islands(&mesh, &uv, &uncut).is_err(), "edge used twice in one direction");
}

#[test]
fn soft_weights_follow_edges_or_space() {
    let verts = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mesh = mesh_of(&verts, &[&[0, 1, 2, 3]]);
    let weights = |seeds: &[usize], radius, mode| {
        unchanged(&mesh, |m| m.soft_weights(seeds, radius, mode))
    };
    assert_eq!(weights(&[0], 2.0, Distance::Edges), Ok(vec![1.0, 0.5, 0.0, 0.5, 0.0]));
    let through_space = weights(&[0], 2.0, Distance::Volume).expect("weights");
    assert_eq!(through_space[4], 0.5);
    assert!(through_space[2] > 0.0);
    assert_eq!(weights(&[0, 4], 2.0, Distance::Edges).expect("weights")[4], 1.0);

    assert!(weights(&[5], 2.0, Distance::Edges).is_err());
    assert!(weights(&[0], 0.0, Distance::Edges).is_err());
    assert!(weights(&[0], f64::NAN, Distance::Volume).is_err());
}

#[test]
fn smoothed_positions_use_the_original_neighbours() {
    let verts = [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 3.0, 0.0], [0.0, 3.0, 0.0]];
    let mesh = mesh_of(&verts, &[&[0, 1, 2], &[0, 2, 3]]);
    let (a, b) = (Vec3::new(0.5, 0.5, 0.0), Vec3::new(2.5, 2.5, 0.0));
    let smooth = |selected: &[usize], factor| {
        unchanged(&mesh, |m| m.smoothed_positions(selected, factor))
    };
    assert_eq!(smooth(&[0, 2], 0.25), Ok(vec![a, b]));
    assert_eq!(smooth(&[2, 0], 0.25), Ok(vec![b, a]));
    assert!(smooth(&[0, 0], 0.25).is_err());
    assert!(smooth(&[4], 0.25).is_err());
    assert!(smooth(&[0], f64::NAN).is_err());
}

#[test]
fn sharp_box_grid_keeps_the_box_exact() {
    // The longest side is `fill` of 2^depth cells of size h. A side of length s has its stops at
    // the cell middles inside it and at its two ends: 2 floor(s / 2h) + 1 spans.
    for (size, depth, fill) in [([2.0, 3.0, 5.0], 4, 0.9), ([1.0, 1.0, 1.0], 3, 0.7), ([6.0, 0.5, 2.5], 5, 0.8)] {
        let [x, y, z]: [f64; 3] = size;
        let cell = x.max(y).max(z) / (fill * f64::from(1 << depth));
        let spans = size.map(|side: f64| 2 * (side / (2.0 * cell)).floor() as usize + 1);
        let block = make_box(x, y, z, 1);
        let grid = unchanged(&block, |m| sharp_box_grid(m, depth, fill, 2)).expect("no wall on a lattice plane");

        // Top and bottom, front and back, left and right, in the order of the panels of a box.
        let per_panel = [spans[0] * spans[1], spans[0] * spans[2], spans[1] * spans[2]];
        let mut quads = [0; 6];
        let mut areas = [0.0; 6];
        for (i, &panel) in grid.source_faces.iter().enumerate() {
            let (middle, normal) = (grid.mesh.face_centroid(i), block.face_normal(panel));
            assert!((middle - block.face_centroid(panel)).dot(normal).abs() < 1e-12, "quad {i} left panel {panel}");
            assert!((grid.mesh.face_normal(i) - normal).len() < 1e-9, "quad {i} is tilted");
            quads[panel] += 1;
            areas[panel] += grid.mesh.face_area(i);
        }
        assert_eq!(quads, [0, 0, 1, 1, 2, 2].map(|pair: usize| per_panel[pair]), "{size:?}");
        for (panel, area) in areas.into_iter().enumerate() {
            let full = [x * y, x * z, y * z][panel / 2];
            assert!((area - full).abs() < 1e-9, "panel {panel}: {area} of {full} covered");
        }
        // A closed quad surface without holes has two more vertices than faces.
        assert_eq!((grid.mesh.faces.len(), grid.mesh.verts.len()), (grid.source_faces.len(), grid.source_faces.len() + 2));
        assert!(MeshInvariants::compute(&grid.mesh).is_valid_solid());
        assert!((grid.mesh.signed_volume() - x * y * z).abs() < 1e-9);
    }

    let mut block = make_box(2.0, 3.0, 5.0, 1);
    for (why, depth, fill) in [
        ("a wall lies on a grid plane", 4, 0.5),
        ("no levels", 0, 0.9),
        ("too many levels", 8, 0.9),
        ("filled to the brim", 4, 1.0),
        ("nothing filled", 4, 0.0),
    ] {
        assert!(sharp_box_grid(&block, depth, fill, 2).is_err(), "accepted: {why}");
    }
    block.faces[4].verts.reverse();
    assert!(sharp_box_grid(&block, 4, 0.9, 2).is_err(), "a panel faces inward");
}

#[test]
fn split_edge_fans_detaches_a_ringed_face() {
    let mesh = make_box(2.0, 3.0, 5.0, 1);
    let rim = sides(&mesh, 0);
    let split = unchanged(&mesh, |m| split_edge_fans(m, &rim)).expect("closed ring of edges");
    assert_eq!(split.mesh.verts.len(), 12);
    let report = split.mesh.build_adjacency().surface_report().expect("report");
    assert_eq!(report.boundary_edges, 8);
    let rings: Vec<&[usize]> = split.mesh.faces.iter().map(|f| f.verts.as_slice()).collect();
    assert_eq!(winding_plan(&rings).expect("orientable").components.len(), 2);

    assert!(split_edge_fans(&mesh, &rim[..1]).is_err(), "one edge opens nothing");
}

#[test]
fn weld_selected_undoes_a_split() {
    // Cut each panel of the box loose in turn, pull it 0.0004 away, and put it back.
    const GAP: f64 = 0.0004;
    let block = make_box(2.0, 3.0, 5.0, 1);
    for panel in 0..block.faces.len() {
        let mut cut = split_edge_fans(&block, &sides(&block, panel)).expect("a ring of edges");
        let copies = block.verts.len()..cut.mesh.verts.len();
        assert_eq!(copies.len(), 4, "one copy of each corner of the panel");
        for v in copies.clone() {
            cut.mesh.verts[v] += block.face_normal(panel) * GAP;
        }
        let loose = cut.mesh;
        let around: Vec<usize> = copies.clone().chain(block.faces[panel].verts.iter().copied()).collect();

        // Out of reach, everything stays; within reach, each copy joins the corner it came from.
        let (same, map) = unchanged(&loose, |m| m.weld_selected(&around, GAP / 2.0)).expect("nothing in reach");
        assert_eq!((same.verts, map), (loose.verts.clone(), (0..copies.end).collect()));
        let (whole, map) = unchanged(&loose, |m| m.weld_selected(&around, GAP * 1.5)).expect("four pairs");
        assert_eq!(map, cut.source_vertices);
        assert_eq!(whole.verts, block.verts, "the lower number of a pair keeps its place");
        assert!(whole.faces.iter().map(|f| &f.verts).eq(block.faces.iter().map(|f| &f.verts)));
        assert!(MeshInvariants::compute(&whole).is_valid_solid());

        let corners = &block.faces[panel].verts;
        assert!(loose.weld_selected(corners, 10.0).is_err(), "would collapse panel {panel}");
        assert!(loose.weld_selected(&[copies.end], GAP).is_err(), "there is no such vertex");
        for reach in [f64::NAN, -GAP] {
            assert!(loose.weld_selected(&around, reach).is_err(), "reach {reach}");
        }
    }
}

#[test]
fn symmetric_positions_blend_a_mirror_pair() {
    let mut mesh = mesh_of(&[[1.0, 0.0, -2.0], [1.0, 0.0, 2.25]], &[]);
    let pair = |m: &PolyMesh, selected: &[usize], threshold, factor| {
        unchanged(m, |m| m.symmetric_positions(selected, 'Z', threshold, factor))
    };
    let expected = vec![Vec3::new(1.0, 0.0, 2.0625), Vec3::new(1.0, 0.0, -2.0625)];
    assert_eq!(pair(&mesh, &[1, 0], 0.25, 0.25), Ok(expected));
    // The ends of the blend copy one side exactly.
    assert!(pair(&mesh, &[0], 0.25, 0.0).is_err(), "the partner is not selected");
    assert_eq!(pair(&mesh, &[0, 1], 0.25, 0.0).expect("pair")[1].z, 2.0);
    assert_eq!(pair(&mesh, &[0, 1], 0.25, 1.0).expect("pair")[0].z, -2.25);

    assert!(pair(&mesh, &[1, 0], 0.249, 0.25).is_err());
    assert!(pair(&mesh, &[1, 0, 1], 0.25, 0.25).is_err());
    assert!(pair(&mesh, &[1, 0], 0.25, f64::NAN).is_err());
    assert!(mesh.symmetric_positions(&[1, 0], 'w', 0.25, 0.25).is_err());
    mesh.add_vert(Vec3::new(1.0, 0.0, 2.1));
    assert!(pair(&mesh, &[1, 0], 0.25, 0.25).is_err(), "two candidates");
}

#[test]
fn planar_face_positions_flatten_a_warped_quad() {
    let verts = [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 2.0, 0.4], [0.0, 1.0, 0.0]];
    let mesh = mesh_of(&verts, &[&[0, 1, 2, 3]]);
    for (factor, z) in [(1.0, 0.326829268292683), (0.5, 0.3634146341463415)] {
        let moved = unchanged(&mesh, |m| m.planar_face_positions(0, factor)).expect("warped quad");
        assert_eq!(moved.len(), 4);
        assert!((moved[2].z - z).abs() < 1e-12);
    }
    assert_eq!(mesh.planar_face_positions(0, 0.0), Ok(mesh.verts.clone()));
    assert!(mesh.planar_face_positions(1, 1.0).is_err());
    assert!(mesh.planar_face_positions(0, f64::NAN).is_err());
}
