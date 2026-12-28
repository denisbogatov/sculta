//! Bevels of explicit edges and vertices: clamping, profiles, materials and corner attributes.

use sculta_core::invariants::MeshInvariants;
use sculta_core::math::Vec3;
use sculta_core::mesh::{Material, PolyMesh};
use sculta_core::ops::{
    bevel_edge_pairs_clamped, bevel_edge_pairs_profiled, bevel_vertices, bevel_vertices_profile,
    BevelMeasure, BevelUvCorner, VertexCapCharts,
};
use sculta_core::primitives::{make_box, make_cone};

/// The three edges that meet at box vertex 5.
const CORNER_EDGES: [(usize, usize); 3] = [(1, 5), (4, 5), (5, 6)];

fn assert_solid(mesh: &PolyMesh) {
    let inv = MeshInvariants::compute(mesh);
    assert!(inv.is_valid_solid(), "{inv:?}");
}

/// Make material `i` exist for every face and give face `i` the material `pick(i)`.
fn paint(mesh: &mut PolyMesh, pick: impl Fn(usize) -> u16) {
    mesh.materials = vec![Material::default(); mesh.faces.len()];
    for (i, f) in mesh.faces.iter_mut().enumerate() {
        f.mat_id = pick(i);
    }
}

fn set_uvs(mesh: &mut PolyMesh, uv: impl Fn(usize, Vec3) -> [f64; 2]) {
    for (i, f) in mesh.faces.iter_mut().enumerate() {
        f.uvs = f
            .verts
            .iter()
            .map(|&v| uv(i, mesh.verts[v]).map(|c| c as f32))
            .collect();
    }
}

fn set_colors(mesh: &mut PolyMesh) {
    for f in &mut mesh.faces {
        f.colors = vec![[0.25, 0.5, 0.75, 1.0]; f.verts.len()];
    }
}

fn materials_from(mesh: &PolyMesh, first: usize) -> Vec<u16> {
    mesh.faces[first..].iter().map(|f| f.mat_id).collect()
}

fn points(mesh: &PolyMesh, face: usize) -> Vec<Vec3> {
    mesh.faces[face]
        .verts
        .iter()
        .map(|&v| mesh.verts[v])
        .collect()
}

fn quad(mesh: &PolyMesh, face: usize) -> [Vec3; 4] {
    points(mesh, face)
        .try_into()
        .expect("a strip face is a quad")
}

#[test]
fn box_layout_is_what_these_tests_assume() {
    let b = make_box(2.0, 4.0, 6.0, 1);
    assert_eq!(b.verts[0], Vec3::new(-1.0, -2.0, -3.0));
    assert_eq!(b.verts[2], Vec3::new(1.0, 2.0, -3.0));
    assert_eq!(b.verts[5], Vec3::new(1.0, -2.0, 3.0));
    let normals: Vec<Vec3> = (0..6).map(|f| b.face_normal(f)).collect();
    assert_eq!(
        normals,
        [Vec3::Z, -Vec3::Z, -Vec3::Y, Vec3::Y, -Vec3::X, Vec3::X]
    );
}

#[test]
fn edge_bevel_clamps_to_just_short_of_contact() {
    let block = make_box(2.0, 5.0, 7.0, 1);
    let edges = [(0, 4), (1, 5), (2, 6)];
    let (out, sizes) =
        bevel_edge_pairs_clamped(&block, &edges, 1.4, BevelMeasure::Offset, 1, 1e-4, 2).unwrap();
    assert_eq!(sizes.requested, 1.4);
    assert!((sizes.contact.unwrap() - 1.0).abs() < 1e-12);
    assert!((sizes.applied - 0.9999).abs() < 1e-12);
    assert_eq!(out.faces.len(), block.faces.len() + 3);
    assert_solid(&out);
    for (strip, &(a, _)) in edges.iter().enumerate() {
        let line = block.verts[a];
        for p in points(&out, block.faces.len() + strip) {
            let distance = (p.x - line.x).hypot(p.y - line.y);
            assert!(
                (distance - 0.9999).abs() < 1e-9,
                "strip {strip}: {distance}"
            );
        }
    }
}

#[test]
fn vertex_cuts_clamp_to_just_short_of_contact() {
    let mut block = make_box(2.0, 5.0, 7.0, 1);
    set_uvs(&mut block, |_, p| [p.x + p.z, p.y]);
    set_colors(&mut block);
    let cut = |margin| bevel_vertices(&block, &[0, 1], 70.0, BevelMeasure::Percent, margin, 2);
    assert!(cut(None).is_err());
    let (out, sizes) = cut(Some(1e-4)).unwrap();
    assert_eq!(sizes.requested, 70.0);
    assert!((sizes.contact.unwrap() - 50.0).abs() < 1e-12);
    assert!((sizes.applied - 49.995).abs() < 1e-12);
    assert_eq!((out.verts.len(), out.faces.len()), (12, 8));
    assert_solid(&out);
}

#[test]
fn strip_quads_take_the_nearer_face_and_stop_charts_at_a_seam() {
    let mut cube = make_box(2.0, 2.0, 2.0, 1);
    paint(&mut cube, |f| u16::from(f == 2));
    // Unrolled around edge (1, 5), where x = 1 and y = -1, with every face moved to its own place.
    set_uvs(&mut cube, |f, p| [p.x + p.y + 10.0 * f as f64, p.z]);
    set_colors(&mut cube);
    let strip = |segments| {
        bevel_edge_pairs_profiled(
            &cube,
            &[(1, 5)],
            0.2,
            BevelMeasure::Offset,
            segments,
            0.5,
            None,
            2,
        )
        .unwrap()
        .0
    };
    let three = strip(3);
    assert_solid(&three);
    assert_eq!(materials_from(&three, 6), [1, 1, 0]);
    assert_eq!(materials_from(&strip(4), 6), [1, 1, 0, 0]);

    let charts = VertexCapCharts::new(&cube).unwrap();
    let mut quads: Vec<[Vec3; 4]> = (6..9).map(|f| quad(&three, f)).collect();
    let samples = charts.strip_samples(1, 5, &quads).unwrap();
    let sources =
        |s: &[sculta_core::ops::StripSample]| s.iter().map(|s| s.face).collect::<Vec<_>>();
    assert_eq!(sources(&samples), [2, 2, 5]);
    for s in &samples {
        // U is about 0 near the edge, plus ten times the face number.
        assert!(
            s.uvs
                .iter()
                .all(|uv| (uv[0] - 10.0 * s.face as f32).abs() < 0.3),
            "{s:?}"
        );
        assert_eq!(s.colors, [[0.25, 0.5, 0.75, 1.0]; 4]);
    }
    // Both charts end on the original edge, where U is a whole multiple of ten.
    let on_edge = |s: &sculta_core::ops::StripSample, u: f32| {
        s.uvs.iter().filter(|uv| (uv[0] - u).abs() < 1e-5).count()
    };
    assert_eq!(
        [on_edge(&samples[0], 20.0), on_edge(&samples[1], 20.0)],
        [0, 2]
    );
    assert_eq!(on_edge(&samples[2], 50.0), 2);

    quads.reverse();
    assert_eq!(
        sources(&charts.strip_samples(1, 5, &quads).unwrap()),
        [5, 2, 2]
    );
    quads.reverse();
    quads[1][0].z += 0.5;
    assert!(charts.strip_samples(1, 5, &quads).is_err());
    assert!(charts.strip_samples(1, 5, &[]).is_err());
    assert!(charts.strip_samples(0, 5, &quads[..1]).is_err());
}

#[test]
fn middle_strip_quad_spans_both_faces_of_a_continuous_edge() {
    let mut cube = make_box(2.0, 2.0, 2.0, 1);
    set_uvs(&mut cube, |_, p| [p.x + p.y, p.z]);
    let (out, _) =
        bevel_edge_pairs_profiled(&cube, &[(1, 5)], 0.2, BevelMeasure::Offset, 1, 0.5, None, 2)
            .unwrap();
    let samples = VertexCapCharts::new(&cube)
        .unwrap()
        .strip_samples(1, 5, &[quad(&out, 6)])
        .unwrap();
    assert_eq!(samples[0].face, 2);
    let mut us: Vec<f32> = samples[0].uvs.iter().map(|uv| uv[0]).collect();
    us.sort_by(f32::total_cmp);
    for (u, expected) in us.iter().zip([-0.2, -0.2, 0.2, 0.2]) {
        assert!((u - expected).abs() < 1e-5, "{us:?}");
    }
    assert!(samples[0].colors.is_empty());
}

#[test]
fn corner_uvs_merge_within_one_island_only() {
    let mut cube = make_box(2.0, 2.0, 2.0, 1);
    set_uvs(&mut cube, |_, _| [0.0, 0.0]);
    for (face, uv) in [(2, [0.0001, 0.0001]), (5, [0.00021, 0.0])] {
        let at = cube.faces[face].verts.iter().position(|&v| v == 5).unwrap();
        cube.faces[face].uvs[at] = uv;
    }
    let charts = VertexCapCharts::new(&cube).unwrap();
    let corner = |out_vert, src_face, uv| BevelUvCorner {
        out_vert,
        src_vert: 5,
        src_face,
        uv,
    };
    let given = [
        corner(10, 0, [0.0, 1.0]),
        corner(10, 2, [1.0, 0.0]),
        corner(10, 5, [0.25, 0.75]),
        corner(11, 0, [0.1, 0.2]),
    ];
    let mut merged = given;
    charts.merge_corner_uvs(&mut merged).unwrap();
    assert_eq!(
        merged.map(|c| c.uv),
        [[0.5, 0.5], [0.5, 0.5], [0.25, 0.75], [0.1, 0.2]]
    );

    let fails = |change: fn(&mut BevelUvCorner)| {
        let mut bad = given;
        change(&mut bad[1]);
        charts.merge_corner_uvs(&mut bad).is_err()
    };
    assert!(fails(|c| c.src_vert = 4));
    assert!(fails(|c| c.uv[0] = f32::NAN));
    assert!(fails(|c| c.src_face = 6));
    assert!(fails(|c| c.src_face = 1));
}

#[test]
fn seam_mask_spreads_along_connected_edges() {
    // One corner of face 2 has another UV than its neighbours have at vertex 5. Of the two edges
    // of that face at the vertex, 1-5 comes with the strips below, so it is the only seam.
    let mut cube = make_box(2.0, 2.0, 2.0, 1);
    set_uvs(&mut cube, |face, p| {
        let odd = face == 2 && p == Vec3::new(1.0, -1.0, 1.0);
        if odd { [0.25, 0.5] } else { [0.0, 0.0] }
    });
    let charts = VertexCapCharts::new(&cube).unwrap();
    const SEAM: (usize, usize) = (1, 5);

    // A strip samples on its own if a chain of the given edges leads from it to the seam.
    let samples_alone = |edges: &[(usize, usize)]| -> Vec<bool> {
        let mut reached = vec![SEAM.0, SEAM.1];
        for _ in edges {
            for &(a, b) in edges {
                if reached.contains(&a) || reached.contains(&b) {
                    reached.extend([a, b]);
                }
            }
        }
        edges.iter().map(|(a, _)| edges.contains(&SEAM) && reached.contains(a)).collect()
    };
    for edges in [
        &[SEAM][..],
        &[(6, 7), SEAM, (0, 3)],
        &[(6, 7), SEAM, (0, 3), (5, 6)],
        &[(3, 7), (0, 3), (6, 7), (5, 6), SEAM],
        &[(6, 7), (0, 3), (2, 3)],
    ] {
        let mask = charts.strip_layer_mask(edges).unwrap_or_else(|e| panic!("{edges:?}: {e}"));
        assert_eq!(mask.seams, edges.iter().map(|&edge| edge == SEAM).collect::<Vec<_>>(), "{edges:?}");
        assert_eq!(mask.independent_samples, samples_alone(edges), "{edges:?}");
    }
    for (why, edges) in [("the same edge twice", [SEAM, (5, 1)]), ("a diagonal", [SEAM, (0, 6)])] {
        assert!(charts.strip_layer_mask(&edges).is_err(), "accepted: {why}");
    }
}

/// A cube with material `i` on face `i`, bevelled at the three edges of vertex 5.
fn junction(segments: usize, offset: f64, shape: f64) -> (PolyMesh, PolyMesh) {
    let mut cube = make_box(2.0, 2.0, 2.0, 1);
    paint(&mut cube, |f| f as u16);
    set_uvs(&mut cube, |_, p| [p.x + p.z, p.y]);
    let measure = BevelMeasure::Offset;
    let (out, _) = bevel_edge_pairs_profiled(
        &cube,
        &CORNER_EDGES,
        offset,
        measure,
        segments,
        shape,
        None,
        2,
    )
    .unwrap_or_else(|e| panic!("{segments} segments, shape {shape}: {e}"));
    assert_solid(&out);
    (cube, out)
}

#[test]
fn junction_patch_takes_sector_materials() {
    assert_eq!(
        materials_from(&junction(2, 0.2, 0.5).1, 6 + 3 * 2),
        [2, 0, 5]
    );
    assert_eq!(
        materials_from(&junction(3, 0.2, 0.5).1, 6 + 3 * 3),
        [2, 2, 0, 0, 5, 0, 0]
    );
}

#[test]
fn junction_samples_of_one_polygon() {
    let (mut cube, out) = junction(1, 0.2, 0.5);
    let patch = vec![points(&out, out.faces.len() - 1)];
    let sample = |cube: &PolyMesh, spokes: &[usize]| {
        VertexCapCharts::new(cube)
            .unwrap()
            .junction_samples(5, spokes, 1, &patch)
    };
    let one = sample(&cube, &[4, 1, 6]).unwrap();
    assert_eq!((one.len(), one[0].face, one[0].uvs.len()), (1, 0, 3));
    assert!(sample(&cube, &[6, 1, 4]).is_err());
    assert!(sample(&cube, &[4, 1]).is_err());
    assert!(sample(&cube, &[4, 1, 1]).is_err());
    assert!(sample(&cube, &[4, 1, 3]).is_err());

    assert_eq!(cube.faces[0].verts[1], 5);
    cube.faces[0].uvs[1][0] += 4.0;
    let seam = sample(&cube, &[4, 1, 6]).unwrap();
    assert_eq!(seam[0].face, 0);
    assert!(seam[0].uvs.iter().all(|uv| uv[0] > 4.0), "{seam:?}");
}

#[test]
fn junction_samples_agree_with_the_emitted_materials() {
    for segments in [2, 3, 4, 5] {
        let (mut cube, out) = junction(segments, 0.3, 0.5);
        let first = 6 + 3 * segments;
        let grid: Vec<Vec<Vec3>> = (first..out.faces.len()).map(|f| points(&out, f)).collect();
        for seams in [false, true] {
            if seams {
                set_uvs(&mut cube, |f, p| [p.x + 10.0 * f as f64, p.y + p.z]);
            }
            let charts = VertexCapCharts::new(&cube).unwrap();
            // The answer cannot depend on which spoke is named first.
            for spokes in [[4, 1, 6], [1, 6, 4], [6, 4, 1]] {
                let samples = charts
                    .junction_samples(5, &spokes, segments, &grid)
                    .unwrap();
                let faces: Vec<u16> = samples.iter().map(|s| s.face as u16).collect();
                assert_eq!(faces, materials_from(&out, first), "{segments} segments");
                assert!(
                    !seams
                        || samples.iter().all(|s| {
                            s.uvs
                                .iter()
                                .all(|uv| (uv[0] - 10.0 * s.face as f32).abs() < 1.5)
                        })
                );
            }
            assert!(charts
                .junction_samples(5, &[4, 1, 6], segments, &grid[1..])
                .is_err());
            assert!(charts.junction_samples(5, &[4, 1, 6], 0, &grid).is_err());
        }
    }
}

#[test]
fn junction_vertices_lie_on_the_superellipsoid() {
    for (shape, r) in [(0.125, 2.0 / 3.0), (0.5, 2.0)] {
        let (_, out) = junction(4, 0.5, shape);
        let center = Vec3::new(0.5, -0.5, 0.5);
        let patch = 6 + 3 * 4..out.faces.len();
        assert_eq!(patch.len(), 12);
        for p in patch.flat_map(|f| points(&out, f)) {
            let q = (p - center) / 0.5;
            let sum: f64 = q.to_array().iter().map(|c| c.abs().powf(r)).sum();
            assert!((sum - 1.0).abs() < 2e-7, "shape {shape}: {p:?} gives {sum}");
        }
    }
}

#[test]
fn junctions_are_solid_for_every_profile() {
    for segments in 1..=7 {
        let mut last = 0.0;
        for shape in [0.0, 0.1, 0.25, 0.4, 0.5, 0.8, 1.0] {
            let volume = junction(segments, 0.4, shape).1.signed_volume();
            assert!(volume >= last - 1e-9, "{segments} segments, shape {shape}");
            last = volume;
        }
        // Shape 1 leads through the original corner, which an even count samples.
        let square = junction(segments, 0.4, 1.0).1;
        let corner = Vec3::new(1.0, -1.0, 1.0);
        let kept = square.verts.iter().any(|&p| (p - corner).len() < 1e-9);
        assert_eq!(kept, segments % 2 == 0, "{segments} segments");
    }
}

/// A sheared box with one chart per face and a second material on face 4, which is the bottom.
fn sheared_box() -> PolyMesh {
    let mut b = make_box(2.0, 4.0, 3.0, 1);
    b.clear_surfaces();
    for v in &mut b.verts[4..] {
        *v += Vec3::new(0.4, 0.6, 0.0);
    }
    b.faces.swap(1, 4);
    set_uvs(&mut b, |f, p| [p.x + 10.0 * f as f64, p.y]);
    paint(&mut b, |f| u16::from(f == 4));
    assert_solid(&b);
    b
}

#[test]
fn single_vertex_cut_samples_one_chart() {
    let b = sheared_box();
    let (out, _) = bevel_vertices(&b, &[0], 0.25, BevelMeasure::Offset, None, 2).unwrap();
    assert_solid(&out);
    assert_eq!(out.faces.len(), 7);
    let cap = &out.faces[6];
    assert_eq!((cap.mat_id, cap.uvs.len()), (1, 3));
    for expected in [[39.0, -1.75], [39.25, -2.0], [39.03241, -1.9513847]] {
        let found = cap
            .uvs
            .iter()
            .any(|uv| (uv[0] - expected[0]).abs() < 1e-4 && (uv[1] - expected[1]).abs() < 1e-4);
        assert!(found, "{expected:?} not in {:?}", cap.uvs);
    }
}

#[test]
fn profiled_vertex_cut_reports_its_sources() {
    let b = sheared_box();
    let cut =
        |shape| bevel_vertices_profile(&b, &[0], 0.25, BevelMeasure::Offset, None, 3, shape, 2);
    for shape in [0.5, 0.125, 0.0] {
        let result = cut(shape).unwrap();
        assert_solid(&result.mesh);
        assert_eq!(result.patches.len(), 1);
        assert_eq!(result.patches[0].first_face, 6);
        assert_eq!(result.patches[0].donors, [4, 4, 2, 2, 1, 1, 4]);
        let last = result.mesh.faces.last().unwrap();
        assert_eq!(last.mat_id, 1);
        assert!(
            last.uvs.iter().all(|uv| (38.5..41.5).contains(&uv[0])),
            "{:?}",
            last.uvs
        );
    }
    assert!(cut(1.0).is_err());
}

#[test]
fn vertex_cut_patches_have_the_expected_size() {
    let cut = |mesh: &PolyMesh, verts: &[usize], offset, segments, shape| {
        let out = bevel_vertices_profile(
            mesh,
            verts,
            offset,
            BevelMeasure::Offset,
            None,
            segments,
            shape,
            2,
        )
        .unwrap()
        .mesh;
        assert_solid(&out);
        out
    };
    let cube = make_box(2.0, 2.0, 2.0, 1);
    let two = cut(&cube, &[0, 1], 0.25, 3, 0.5);
    assert_eq!((two.verts.len(), two.faces.len()), (30, 20));

    let pyramid = make_cone(1.0, 0.0, 2.0, 5, 1);
    let apex = (0..pyramid.verts.len())
        .max_by(|&a, &b| pyramid.verts[a].z.total_cmp(&pyramid.verts[b].z))
        .unwrap();
    let blunt = cut(&pyramid, &[apex], 0.3, 4, 0.5);
    assert_eq!((blunt.verts.len(), blunt.faces.len()), (36, 26));

    let notched = cut(&cube, &[0], 0.5, 4, 0.0);
    for step in [[0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]] {
        let target = cube.verts[0] + Vec3::from_array(step);
        assert!(
            notched.verts.iter().any(|&p| (p - target).len() < 1e-9),
            "{target:?}"
        );
    }
}

#[test]
fn vertex_cuts_are_solid_for_every_profile() {
    let cube = make_box(2.0, 2.0, 2.0, 1);
    let pyramid = make_cone(1.0, 0.0, 2.0, 5, 1);
    for mesh in [&cube, &pyramid] {
        for segments in 1..=6 {
            for shape in [0.0, 0.125, 0.25, 0.5, 0.75, 0.95] {
                let result = bevel_vertices_profile(
                    mesh,
                    &[0, 2],
                    0.3,
                    BevelMeasure::Offset,
                    None,
                    segments,
                    shape,
                    2,
                )
                .unwrap_or_else(|e| panic!("{segments} segments, shape {shape}: {e}"));
                assert_solid(&result.mesh);
            }
        }
    }
}
