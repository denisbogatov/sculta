//! Kernel invariant tests for multi-shell overlap checks, extreme-ratio CSG,
//! self-intersection guards, exact inset geometry, text3d glyph validation, and revolve bounds.
use sculta_core::boolean::{check_overlapping_components, has_overlapping_components, OverlapCheck};
use sculta_core::{math::Vec3, MeshInvariants, PolyMesh, Scene};
use std::time::Instant;

/// Add the tetrahedron with the base `a`, `b`, `c` to `m`, faces outward whatever the winding given.
fn add_tet(m: &mut PolyMesh, a: Vec3, b: Vec3, c: Vec3, tip: Vec3) {
    let [a, b, c, tip] = [a, b, c, tip].map(|corner| m.add_vert(corner));
    let height = (m.verts[tip] - m.verts[a]).dot((m.verts[b] - m.verts[a]).cross(m.verts[c] - m.verts[a]));
    // Seen from the tip the base has to run counter-clockwise.
    let base = if height > 0.0 { [a, b, c] } else { [a, c, b] };
    for i in 0..3 {
        m.add_face(vec![base[i], base[(i + 1) % 3], tip], 0, None);
    }
    m.add_face(base.into_iter().rev().collect::<Vec<_>>(), 0, None);
}

/// N long thin parallel tetrahedra along (1,1,0): no two intersect, though every pair of
/// axis-aligned shell bounding boxes overlaps.
fn sliver_mesh(n: usize) -> PolyMesh {
    let half = std::f64::consts::FRAC_1_SQRT_2;
    let (along, across) = (Vec3::new(half, half, 0.0), Vec3::new(half, -half, 0.0));
    let spacing = 5.0 / n as f64;
    let width = (spacing / 4.0).min(0.001);
    let mut m = PolyMesh::new();
    for i in 0..n {
        let start = Vec3::new(i as f64 * spacing, 0.0, 0.0);
        add_tet(
            &mut m,
            start,
            start + across * width,
            start + Vec3::Z * width,
            start + along * 10.0,
        );
    }
    m
}

/// N tetrahedra 0.5 to 0.6 in size, one in each cell of a unit grid, at jittered positions.
fn loose_shell_mesh(n: usize) -> PolyMesh {
    let side = (1..).find(|s: &usize| s.pow(3) >= n).expect("some cube holds n cells");
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut m = PolyMesh::new();
    for cell in 0..n {
        let (i, j, l) = (cell % side, cell / side % side, cell / (side * side));
        let o = Vec3::new(
            i as f64 + rnd() * 0.2,
            j as f64 + rnd() * 0.2,
            l as f64 + rnd() * 0.2,
        );
        let size = 0.5 + 0.1 * rnd();
        add_tet(&mut m, o, o + Vec3::X * size, o + Vec3::Y * size, o + Vec3::Z * size);
    }
    m
}

#[test]
fn overlap_check_is_near_linear_on_thousands_of_shells() {
    // Parallel diagonal slivers (overlapping AABBs) and jittered loose shells must both clear rapidly.
    let slivers = sliver_mesh(8000);
    let loose = loose_shell_mesh(6000);
    let t0 = Instant::now();
    let r1 = check_overlapping_components(&slivers);
    let dt_sliver = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let r2 = check_overlapping_components(&loose);
    let dt_loose = t0.elapsed().as_secs_f64();
    assert_eq!(r1, OverlapCheck::Clear, "parallel slivers do not overlap");
    assert_eq!(
        r2,
        OverlapCheck::Clear,
        "jittered grid shells do not overlap"
    );

    println!("overlap_check: 8000 slivers {dt_sliver:.3}s, 6000 loose shells {dt_loose:.3}s");
    let sliver_limit = if cfg!(debug_assertions) { 5.0 } else { 1.0 };
    let loose_limit = if cfg!(debug_assertions) { 5.0 } else { 1.0 };
    assert!(
        dt_sliver < sliver_limit,
        "8000 slivers took {dt_sliver:.2}s (limit {sliver_limit:.1}s)"
    );
    assert!(
        dt_loose < loose_limit,
        "6000 loose shells took {dt_loose:.2}s (limit {loose_limit:.1}s)"
    );
}

#[test]
fn strict_eval_path_on_slivers_is_fast_and_ok() {
    let mut s = Scene::new();
    s.strict_manifold = true;
    let t0 = Instant::now();
    let inv = s
        .set_part("m", sliver_mesh(4000))
        .expect("valid disjoint slivers pass strict");
    assert_eq!(inv.components, 4000);
    let obs = s.observe(0.0, None);
    let dt = t0.elapsed().as_secs_f64();
    assert!(
        obs.warnings.iter().all(|w| !w.contains("overlap")),
        "{:?}",
        obs.warnings
    );
    let eval_limit = if cfg!(debug_assertions) { 15.0 } else { 2.0 };
    assert!(
        dt < eval_limit,
        "strict set_part + observe on 4000 slivers took {dt:.2}s (limit {eval_limit:.1}s)"
    );
}

#[test]
fn overlap_check_detects_crossing_contained_and_coplanar_shells() {
    // One extra shell in the cell already occupied by the first loose shell.
    let mut m = loose_shell_mesh(3000);
    assert!(!has_overlapping_components(&m));
    let o = Vec3::splat(0.05);
    add_tet(
        &mut m,
        o,
        o + Vec3::X * 0.55,
        o + Vec3::Y * 0.55,
        o + Vec3::Z * 0.55,
    );
    assert!(
        has_overlapping_components(&m),
        "a shell crossing another must be reported"
    );

    // A small solid entirely inside a big one: no surfaces cross.
    let mut big = PolyMesh::new();
    add_tet(
        &mut big,
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(10.0, 0.0, 0.0),
        Vec3::new(0.0, 10.0, 0.0),
        Vec3::new(0.0, 0.0, 10.0),
    );
    add_tet(
        &mut big,
        Vec3::new(1.0, 1.0, 1.0),
        Vec3::new(2.0, 1.0, 1.0),
        Vec3::new(1.0, 2.0, 1.0),
        Vec3::new(1.0, 1.0, 2.0),
    );
    assert_eq!(
        check_overlapping_components(&big),
        OverlapCheck::Overlap,
        "contained solid must be reported"
    );

    // The same two solids side by side.
    let mut apart = PolyMesh::new();
    add_tet(
        &mut apart,
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(10.0, 0.0, 0.0),
        Vec3::new(0.0, 10.0, 0.0),
        Vec3::new(0.0, 0.0, 10.0),
    );
    add_tet(
        &mut apart,
        Vec3::new(21.0, 1.0, 1.0),
        Vec3::new(22.0, 1.0, 1.0),
        Vec3::new(21.0, 2.0, 1.0),
        Vec3::new(21.0, 1.0, 2.0),
    );
    assert_eq!(check_overlapping_components(&apart), OverlapCheck::Clear);

    // One shell cutting across thousands of slivers.
    let mut sl = sliver_mesh(8000);
    add_tet(
        &mut sl,
        Vec3::new(4.0, 6.0, -1.0),
        Vec3::new(4.2, 6.0, -1.0),
        Vec3::new(9.0, 2.0, 1.0),
        Vec3::new(4.0, 6.2, -1.0),
    );
    assert_eq!(
        check_overlapping_components(&sl),
        OverlapCheck::Overlap,
        "crossing sliver must be reported"
    );

    // Two shells with overlapping coplanar faces (identical Z=0 base plane, overlapping interiors).
    let mut coplanar = PolyMesh::new();
    add_tet(
        &mut coplanar,
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(2.0, 0.0, 0.0),
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::new(0.0, 0.0, 2.0),
    );
    add_tet(
        &mut coplanar,
        Vec3::new(0.2, 0.2, 0.0),
        Vec3::new(1.5, 0.2, 0.0),
        Vec3::new(0.2, 1.5, 0.0),
        Vec3::new(0.2, 0.2, -1.5),
    );
    assert_eq!(
        check_overlapping_components(&coplanar),
        OverlapCheck::Overlap,
        "coplanar overlapping faces must be reported"
    );

    // A cavity is a shell inside a shell, but not an overlap.
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.add_box("b", 2.0, 2.0, 2.0, Vec3::ZERO).unwrap();
    let inv = s
        .shell("b", 0.2, false)
        .expect("closed shell is a valid two-shell solid");
    assert_eq!(inv.components, 2);
    assert_eq!(
        check_overlapping_components(s.get_part("b").unwrap()),
        OverlapCheck::Clear
    );
}
// Extreme part-to-cutter size ratios in boolean difference
#[test]
fn a_unit_drill_goes_through_a_block_of_any_size() {
    use sculta_core::boolean::BoolOp;
    // A regular 12-gon of radius 1 has an area of exactly 3.
    const DRILL_AREA: f64 = 3.0;
    let mut size = 1e3;
    while size < 2e6 {
        let at = Vec3::new(0.25 * size, -0.125 * size, 0.0);
        let mut shop = Scene::new();
        shop.strict_manifold = true;
        shop.add_box("block", size, size, size, Vec3::ZERO).expect("block");
        shop.add_cyl("drill", 1.0, 1.5 * size, 12, at, 'z').expect("drill");
        let drilled = shop.boolean_parts("block", "drill", BoolOp::Difference, false);
        let drilled = drilled.unwrap_or_else(|e| panic!("size {size:e}: {e}"));
        assert_eq!((drilled.genus, drilled.degenerate_faces), (1, 0), "size {size:e}");

        // The rims of the hole are the drill's own two outlines, one on each side of the block.
        let block = shop.get_part("block").expect("block");
        let mut rims = [0, 0];
        for v in &block.verts {
            if (v.x - at.x).hypot(v.y - at.y) < 2.0 {
                assert!(((v.x - at.x).hypot(v.y - at.y) - 1.0).abs() < 1e-3, "size {size:e}: {v:?}");
                assert!((v.z.abs() - 0.5 * size).abs() < 1e-12 * size, "size {size:e}: {v:?}");
                rims[usize::from(v.z > 0.0)] += 1;
            }
        }
        assert_eq!(rims, [12, 12], "size {size:e}");
        let (whole, chips) = (size.powi(3), DRILL_AREA * size);
        let error = whole - chips - drilled.volume;
        assert!(error.abs() <= 1e-3 * chips + 1e-12 * whole, "size {size:e}: {error:e} of {chips:e}");
        size *= 10.0;
    }
}

#[test]
fn millimetre_plate_small_hole_is_clean() {
    use sculta_core::boolean::{has_self_intersections, BoolOp};
    // A sheet of 420 x 260 x 3 with a hole of radius 0.4, away from the middle.
    let (area, thickness, radius, sides) = (420.0 * 260.0, 3.0, 0.4, 24);
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    scene.add_box("sheet", 420.0, 260.0, thickness, Vec3::ZERO).expect("sheet");
    let at = Vec3::new(-61.0, 37.0, 0.0);
    scene.add_cyl("drill", radius, 8.0, sides, at, 'z').expect("drill");
    let drilled = scene
        .boolean_parts("sheet", "drill", BoolOp::Difference, false)
        .expect("drill the sheet");
    assert_eq!((drilled.genus, drilled.degenerate_faces), (1, 0), "one hole and no slivers");
    let hole = 0.5 * sides as f64 * radius * radius * (std::f64::consts::TAU / sides as f64).sin();
    let expected = (area - hole) * thickness;
    assert!((drilled.volume - expected).abs() < 1e-6, "volume {}, not {expected}", drilled.volume);
    assert!(!has_self_intersections(scene.get_part("sheet").expect("sheet")));
}

#[test]
fn unresolvable_ratio_fails_loudly_never_silently() {
    use sculta_core::boolean::BoolOp;
    // The hole may be beyond what doubles can resolve; an untouched part must then be an error.
    for size in [1e9, 1e12, 1e15] {
        let mut s = Scene::new();
        s.add_box("p", size, size, size, Vec3::ZERO).unwrap();
        s.add_cyl("c", 1.0, 2.0 * size, 32, Vec3::ZERO, 'z')
            .unwrap();
        s.strict_manifold = true;
        match s.boolean_parts("p", "c", BoolOp::Difference, false) {
            Ok(inv) => assert_eq!(
                inv.genus, 1,
                "ratio {size:e}: OK result must contain the hole"
            ),
            Err(e) => {
                let msg = e.to_string();
                assert!(
                    !msg.contains("components overlap"),
                    "ratio {size:e}: misleading error: {msg}"
                );
            }
        }
    }
}
// Single-shell self-intersection guards (deformed meshes, negative extrude, tube paths, empty CSG)
#[test]
fn strict_rejects_single_shell_self_intersection() {
    use sculta_core::boolean::{check_overlapping_components, has_self_intersections};
    // Drag the lower left front corner of a block out through its right wall. The surface stays
    // closed and in one piece, and passes through itself.
    let mut twisted = sculta_core::primitives::make_box(4.0, 2.0, 3.0, 1);
    for v in &mut twisted.verts {
        if v.x < 0.0 && v.y < 0.0 && v.z < 0.0 {
            *v = Vec3::new(5.0, 0.3, 0.4);
        }
    }
    let shape = MeshInvariants::compute(&twisted);
    assert_eq!((shape.components, shape.non_manifold_edges, shape.watertight), (1, 0, true));
    // The check between shells has nothing to compare; the one within a shell finds it.
    assert!(has_self_intersections(&twisted));
    assert_eq!(check_overlapping_components(&twisted), OverlapCheck::Clear);

    let store = |strict: bool| {
        let mut scene = Scene::new();
        scene.strict_manifold = strict;
        let stored = scene.set_part("twisted", twisted.clone()).map(drop);
        (scene, stored)
    };
    let (_, refused) = store(true);
    let reason = refused.expect_err("a strict scene takes no such part").to_string();
    assert!(reason.contains("self-intersecting"), "{reason}");

    let (scene, kept) = store(false);
    kept.expect("a permissive scene takes it");
    let report = scene.observe(0.0, None);
    assert!(!report.ok, "a part that crosses itself was called good");
    assert!(report.warnings.concat().contains("self-intersecting"), "{:?}", report.warnings);
}

#[test]
fn a_negative_extrude_takes_material_away_from_any_side() {
    use sculta_core::boolean::has_self_intersections;
    use sculta_core::ops::extrude_faces;
    use sculta_core::selector::FaceSelector;
    let sides = [3.0, 2.0, 1.5];
    let block = sculta_core::primitives::make_box(sides[0], sides[1], sides[2], 1);
    let scene_with_block = || {
        let mut scene = Scene::new();
        scene.strict_manifold = true;
        scene.set_part("block", block.clone()).expect("a box");
        scene
    };
    for (side, axis, at_max) in [
        (FaceSelector::Top, 2, true),
        (FaceSelector::Bottom, 2, false),
        (FaceSelector::Left, 0, false),
        (FaceSelector::Back, 1, true),
    ] {
        let thickness = sides[axis];
        for share in [0.125, 0.5, 0.9] {
            let depth = share * thickness;
            let stored = scene_with_block().extrude("block", &side, -depth, None);
            let stored = stored.unwrap_or_else(|e| panic!("{side:?} by {depth}: {e}"));
            // A smaller box: one side has moved, the opposite one and the other four have not.
            let (mut min, mut max) = (sides.map(|s| -0.5 * s), sides.map(|s| 0.5 * s));
            if at_max {
                max[axis] -= depth;
            } else {
                min[axis] += depth;
            }
            for (got, want) in stored.bbox_min.iter().chain(&stored.bbox_max).zip(min.iter().chain(&max)) {
                assert!((got - want).abs() < 1e-9, "{side:?} by {depth}: {stored:?}");
            }
            let left = sides.iter().product::<f64>() * (1.0 - share);
            assert!((stored.volume - left).abs() < 1e-9, "{side:?} by {depth}: volume {}", stored.volume);

            let direct = extrude_faces(&block, &side, -depth, None, 2).expect("the same without a scene");
            assert!((direct.signed_volume() - left).abs() < 1e-9 && !has_self_intersections(&direct), "{side:?}");
        }
        // Through the whole block, or beyond it.
        for depth in [thickness, 2.0 * thickness] {
            let refusals = [
                scene_with_block().extrude("block", &side, -depth, None).map(drop).map_err(|e| e.to_string()),
                extrude_faces(&block, &side, -depth, None, 2).map(drop),
            ];
            for refusal in refusals {
                let why = refusal.expect_err("nothing would be left");
                assert!(why.contains("extrude") && why.contains(&format!("-{depth}")), "{side:?}: {why}");
            }
        }
    }

    // The floor of a recess, pushed further down, makes a pocket with straight walls.
    let mut scene = scene_with_block();
    let recess = scene.inset("block", &FaceSelector::Top, 0.25, 0.0).expect("inset").volume;
    let pocket = scene.extrude("block", &FaceSelector::Tag("inner".into()), -0.75, None).expect("pocket");
    assert!((recess - pocket.volume - 2.5 * 1.5 * 0.75).abs() < 1e-9, "volume {}", pocket.volume);
    assert_eq!(pocket.bbox_max[2], 0.75, "the rim stays where it was");
}

#[test]
fn extrude_zero_distance_is_rejected() {
    use sculta_core::selector::FaceSelector;
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    scene.add_box("plinth", 3.0, 2.0, 0.5, Vec3::ZERO).expect("plinth");
    let before = std::sync::Arc::clone(scene.get_part("plinth").expect("plinth"));
    for side in [FaceSelector::Right, FaceSelector::Top] {
        for nothing in [-0.0, 0.0] {
            let refusal = sculta_core::ops::extrude_faces(&before, &side, nothing, None, 7)
                .expect_err("an extrusion by nothing");
            for word in ["non-zero", "extrude"] {
                assert!(refusal.contains(word), "{side:?} by {nothing:?}: {refusal}");
            }
            assert!(scene.extrude("plinth", &side, nothing, None).is_err(), "{side:?} by {nothing:?}");
        }
    }
    let after = scene.get_part("plinth").expect("the part is still there");
    assert_eq!((after.faces.len(), &after.verts), (6, &before.verts), "refusals change nothing");
}

#[test]
fn tube_repeated_closing_and_foldback_paths() {
    use sculta_core::primitives::make_tube;
    let p = |x: f64, y: f64| Vec3::new(x, y, 0.0);
    let bend = make_tube(&[p(0.0, 0.0), p(1.0, 0.0), p(1.0, 1.0)], 0.1, 12, false, 1).unwrap();
    // A repeated point adds nothing.
    let dup = make_tube(
        &[p(0.0, 0.0), p(1.0, 0.0), p(1.0, 0.0), p(1.0, 1.0)],
        0.1,
        12,
        false,
        1,
    )
    .unwrap();
    assert_eq!(dup.verts.len(), bend.verts.len());
    assert!(MeshInvariants::compute(&dup).is_valid_solid());

    // Ending on the first point closes the loop.
    let ring = make_tube(
        &[p(0.0, 0.0), p(1.0, 0.0), p(1.0, 1.0), p(0.0, 0.0)],
        0.1,
        12,
        false,
        1,
    )
    .unwrap();
    let inv = MeshInvariants::compute(&ring);
    assert!(
        inv.watertight && inv.genus == 1,
        "closed loop must be a torus-like shell: {inv:?}"
    );
    // The path doubles back closer than the tube is wide.
    let hairpin = [p(0.0, 0.0), p(1.0, 0.0), p(0.0, 0.05)];
    let err = make_tube(&hairpin, 0.2, 12, false, 1).unwrap_err();
    assert!(
        err.starts_with("tube:") && err.contains("self-intersects"),
        "{err}"
    );
    assert!(make_tube(&[p(1.0, 1.0); 3], 0.1, 12, false, 1).is_err());
    let straight = [p(0.0, 0.0), p(1.0, 0.0)];
    let square_u = [p(0.0, 1.0), p(0.0, 0.0), p(1.0, 0.0), p(1.0, 1.0)];
    for path in [&straight[..], &square_u[..]] {
        let tube = make_tube(path, 0.1, 12, false, 1).unwrap();
        assert!(MeshInvariants::compute(&tube).is_valid_solid());
    }
    let nan = make_tube(&[p(0.0, 0.0), p(f64::NAN, 0.0)], 0.1, 12, false, 1).unwrap_err();
    assert!(nan.starts_with("tube:") && nan.contains('1'), "{nan}");
}

// Issues #42 and #71: every corner of a tube or sweep is a miter joint. The expected values are
// worked out by hand: a mitred band of half-width r along a centreline of length L covers 2rL in
// the path plane, and a profile centred on the path sweeps (profile area) x L. A 12-gon ring of
// radius r has area 3r^2 and its in-plane extremes are vertices.

const SQUARE_R02: [(f64, f64); 4] = [(-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2)];

fn xyz(x: f64, y: f64, z: f64) -> Vec3 {
    Vec3::new(x, y, z)
}

fn assert_near(got: f64, want: f64, what: &str) {
    assert!((got - want).abs() < 1e-9, "{what}: got {got}, want {want}");
}

fn has_vertex(m: &PolyMesh, p: Vec3) -> bool {
    m.verts.iter().any(|v| (*v - p).len() < 1e-9)
}

/// `make_sweep` and `make_sweep_advanced` without taper or twist, which must build the same rings.
fn both_sweeps(profile: &[(f64, f64)], path: &[Vec3], closed: bool) -> [PolyMesh; 2] {
    let plain =
        sculta_core::primitives::make_sweep(profile, path, closed, 1).expect("make_sweep succeeds");
    let adv = sculta_core::curves::make_sweep_advanced(profile, path, 1.0, 0.0, closed, 1)
        .expect("make_sweep_advanced succeeds");
    assert_eq!(plain.verts.len(), adv.verts.len());
    for (i, (a, b)) in plain.verts.iter().zip(&adv.verts).enumerate() {
        assert!(
            (*a - *b).len() < 1e-12,
            "sweep and sweep_advanced differ at vertex {i}: {a:?} vs {b:?}"
        );
    }
    [plain, adv]
}

#[test]
fn tube_and_sweep_keep_their_full_width_through_a_right_angle() {
    use sculta_core::primitives::make_tube;
    use sculta_core::spatial::section_z;
    let l_path = [xyz(0.0, 0.0, 0.0), xyz(2.0, 0.0, 0.0), xyz(2.0, 2.0, 0.0)];
    let tube = make_tube(&l_path, 0.2, 12, false, 1).unwrap();
    assert_near(section_z(&tube, 0.0).area, 1.6, "tube L section"); // 0.4 wide, 4 long
    assert_near(tube.signed_volume(), 0.48, "tube L volume"); // 3 * 0.2^2 * 4
                                                              // Miter corners: outer at (2 + r, -r), inner at (2 - r, r).
    assert!(has_vertex(&tube, xyz(2.2, -0.2, 0.0)) && has_vertex(&tube, xyz(1.8, 0.2, 0.0)));
    for sweep in both_sweeps(&SQUARE_R02, &l_path, false) {
        assert_near(section_z(&sweep, 0.0).area, 1.6, "sweep L section");
        assert_near(sweep.signed_volume(), 0.64, "sweep L volume"); // 0.4^2 * 4
    }
}

#[test]
fn closed_square_tube_and_sweep_reach_full_radius_at_every_corner() {
    use sculta_core::primitives::make_tube;
    let square = [
        xyz(0.0, 0.0, 0.0),
        xyz(2.0, 0.0, 0.0),
        xyz(2.0, 2.0, 0.0),
        xyz(0.0, 2.0, 0.0),
    ];
    let mut back_to_start = square.to_vec();
    back_to_start.push(square[0]);
    let tube = make_tube(&back_to_start, 0.2, 12, false, 1).unwrap();
    let [plain, adv] = both_sweeps(&SQUARE_R02, &square, true);
    // Perimeter 8: tube 3 * 0.2^2 * 8, sweep 0.4^2 * 8.
    for (m, volume) in [(&tube, 0.96), (&plain, 1.28), (&adv, 1.28)] {
        let bb = m.aabb();
        assert_near(bb.min.x, -0.2, "min x");
        assert_near(bb.min.y, -0.2, "min y");
        assert_near(bb.max.x, 2.2, "max x");
        assert_near(bb.max.y, 2.2, "max y");
        assert_near(m.signed_volume(), volume, "closed square volume");
    }
}

#[test]
fn corners_sit_on_the_true_bisector_for_unequal_legs_and_sharp_turns() {
    use sculta_core::primitives::make_tube;
    use sculta_core::spatial::section_z;
    // Legs of 2 and 0.6: the inner corner is r in from both walls, not tilted toward the long leg.
    let t = make_tube(
        &[xyz(0.0, 0.0, 0.0), xyz(2.0, 0.0, 0.0), xyz(2.0, 0.6, 0.0)],
        0.1,
        12,
        false,
        1,
    )
    .unwrap();
    assert_near(section_z(&t, 0.0).area, 0.52, "unequal legs section"); // 0.2 * 2.6
    assert!(has_vertex(&t, xyz(1.9, 0.1, 0.0)) && has_vertex(&t, xyz(2.1, -0.1, 0.0)));
    // A 120-degree turn stretches the miter 1 / cos(60) = 2 times in the bend plane.
    let sharp = [
        xyz(0.0, 0.0, 0.0),
        xyz(1.0, 0.0, 0.0),
        xyz(0.5, 0.75f64.sqrt(), 0.0),
    ];
    let t = make_tube(&sharp, 0.1, 12, false, 1).unwrap();
    assert_near(section_z(&t, 0.0).area, 0.4, "120-degree turn section"); // 0.2 * 2
                                                                          // Issue #71: a 50 x 200 mm moulding swept inside a 6 x 4 m room.
    let room = [
        xyz(0.0, 0.0, 0.0),
        xyz(0.0, 4.0, 0.0),
        xyz(6.0, 4.0, 0.0),
        xyz(6.0, 0.0, 0.0),
    ];
    let moulding = [(0.0, 0.0), (0.05, 0.0), (0.05, -0.2), (0.0, -0.2)];
    for sweep in both_sweeps(&moulding, &room, true) {
        assert_near(sweep.signed_volume(), 0.198, "moulding volume"); // (24 - 5.9 * 3.9) * 0.2
        for (x, y) in [(0.05, 0.05), (0.05, 3.95), (5.95, 3.95), (5.95, 0.05)] {
            for z in [0.0, 0.2] {
                assert!(
                    has_vertex(&sweep, xyz(x, y, z)),
                    "inner corner ({x}, {y}, {z}) is not 0.05 from both walls"
                );
            }
        }
    }
}

/// Pins the frame convention: on a straight path every ring is the plain cross-section, tube rings
/// start at +Z and turn toward -Y, and sweep profiles map x to -Y and y to -Z.
#[test]
fn straight_paths_keep_their_rings_and_frame_orientation() {
    use sculta_core::primitives::make_tube;
    use std::f64::consts::PI;
    let line = [xyz(0.0, 0.0, 0.0), xyz(1.0, 0.0, 0.0), xyz(3.0, 0.0, 0.0)];
    let tube = make_tube(&line, 0.2, 12, false, 1).unwrap();
    let bar = [(-0.3, -0.1), (0.3, -0.1), (0.3, 0.1), (-0.3, 0.1)];
    let sweeps = both_sweeps(&bar, &line, false);
    for (i, p) in line.iter().enumerate() {
        for j in 0..12 {
            let (s, c) = (2.0 * PI * j as f64 / 12.0).sin_cos();
            let v = tube.verts[i * 12 + j];
            assert!(
                (v - xyz(p.x, -0.2 * s, 0.2 * c)).len() < 1e-12,
                "tube ring {i} vertex {j}: {v:?}"
            );
        }
        for (j, &(px, py)) in bar.iter().enumerate() {
            let v = sweeps[0].verts[i * 4 + j];
            assert!(
                (v - xyz(p.x, -px, -py)).len() < 1e-12,
                "sweep ring {i} vertex {j}: {v:?}"
            );
        }
    }
}

/// Pins the first frame of a closed path: it is built for the direction at point 0
/// (`p[1] - p[n-1]`), so on a vertical loop the bar's wide side faces out of the loop's plane.
#[test]
fn closed_vertical_loops_keep_their_profile_roll() {
    let bar = [(-0.3, -0.1), (0.3, -0.1), (0.3, 0.1), (-0.3, 0.1)];
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let walls = [
        (
            [
                xyz(0.0, 0.0, 0.0),
                xyz(0.0, 0.0, 2.0),
                xyz(0.0, 2.0, 2.0),
                xyz(0.0, 2.0, 0.0),
            ],
            xyz(1.0, 0.0, 0.0),
        ),
        (
            [
                xyz(0.0, 0.0, 0.0),
                xyz(0.0, 0.0, 2.0),
                xyz(1.0, 1.0, 2.0),
                xyz(1.0, 1.0, 0.0),
            ],
            xyz(s, -s, 0.0),
        ),
    ];
    for (loop_path, wall_normal) in walls {
        for sweep in both_sweeps(&bar, &loop_path, true) {
            let off_wall: Vec<f64> = sweep.verts.iter().map(|v| v.dot(wall_normal)).collect();
            let (lo, hi) = off_wall
                .iter()
                .fold((f64::MAX, f64::MIN), |(lo, hi), &d| (lo.min(d), hi.max(d)));
            assert_near(lo, -0.3, "wide side behind the wall");
            assert_near(hi, 0.3, "wide side in front of the wall");
        }
    }
}

#[test]
fn a_finely_segmented_arc_keeps_its_section() {
    use sculta_core::primitives::make_tube;
    use sculta_core::spatial::section_z;
    use std::f64::consts::PI;
    // 16 chords of a quarter circle of radius 2; every joint turns 5.625 degrees.
    let arc: Vec<Vec3> = (0..=16)
        .map(|i| {
            let a = PI / 2.0 * i as f64 / 16.0;
            xyz(2.0 * a.cos(), 2.0 * a.sin(), 0.0)
        })
        .collect();
    let tube = make_tube(&arc, 0.1, 12, false, 1).unwrap();
    let chords = 16.0 * 4.0 * (PI / 64.0).sin(); // 16 chords of length 2 * 2 * sin(pi / 64)
    let area = section_z(&tube, 0.0).area;
    assert_near(area, 0.2 * chords, "arc section"); // 0.628066
    assert!(
        (area / (0.2 * PI) - 1.0).abs() < 5e-4,
        "arc section {area} drifts from the true 0.2 * pi"
    );
}

#[test]
fn a_non_planar_sweep_keeps_the_exact_profile_along_every_run() {
    // A 0.6 x 0.2 bar along +X, then +Y, then +Z. Each run must be a plain prism of the profile:
    // every edge parallel to its run, so the profile neither twists nor shrinks between corners.
    let bar = [(-0.3, -0.1), (0.3, -0.1), (0.3, 0.1), (-0.3, 0.1)];
    let path = [
        xyz(0.0, 0.0, 0.0),
        xyz(2.0, 0.0, 0.0),
        xyz(2.0, 2.0, 0.0),
        xyz(2.0, 2.0, 2.0),
    ];
    for sweep in both_sweeps(&bar, &path, false) {
        assert_near(sweep.signed_volume(), 0.72, "bar volume"); // 0.12 * 6
        for k in 0..3 {
            let run = (path[k + 1] - path[k]).normalized();
            for j in 0..4 {
                let edge = sweep.verts[(k + 1) * 4 + j] - sweep.verts[k * 4 + j];
                assert!(
                    edge.cross(run).len() < 1e-12,
                    "run {k}, profile point {j} is not parallel to its run: {edge:?}"
                );
            }
        }
        // The frame starts as x -> -Y, y -> -Z; turning +X to +Y rolls it about Z and +Y to +Z
        // about X, so the last ring carries profile x along +X and y along +Y.
        for (j, &(px, py)) in bar.iter().enumerate() {
            let v = sweep.verts[3 * 4 + j];
            assert!(
                (v - xyz(2.0 + px, 2.0 + py, 2.0)).len() < 1e-12,
                "end ring vertex {j}: {v:?}"
            );
        }
    }
}

#[test]
fn a_path_that_turns_straight_back_is_a_named_error() {
    use sculta_core::curves::make_sweep_advanced;
    use sculta_core::primitives::{make_sweep, make_tube};
    // A 180-degree turn has no miter plane; it must not become a spike or a self-intersection.
    let back = [xyz(0.0, 0.0, 0.0), xyz(2.0, 0.0, 0.0), xyz(1.0, 0.0, 0.0)];
    let err = make_tube(&back, 0.1, 12, false, 1).unwrap_err();
    assert!(
        err.starts_with("tube:") && err.contains("turns back") && err.contains("(2, 0, 0)"),
        "{err}"
    );
    let err = make_sweep(&SQUARE_R02, &back, false, 1).unwrap_err();
    assert!(
        err.starts_with("sweep:") && err.contains("turns back") && err.contains("(2, 0, 0)"),
        "{err}"
    );
    let err = make_sweep_advanced(&SQUARE_R02, &back, 0.5, 30.0, false, 1).unwrap_err();
    assert!(
        err.starts_with("sweep:") && err.contains("turns back") && err.contains("(2, 0, 0)"),
        "{err}"
    );
    // The joint where a closed path wraps around counts too.
    let line = [xyz(0.0, 0.0, 0.0), xyz(1.0, 0.0, 0.0), xyz(2.0, 0.0, 0.0)];
    let err = make_sweep(&SQUARE_R02, &line, true, 1).unwrap_err();
    assert!(
        err.starts_with("sweep:") && err.contains("turns back"),
        "{err}"
    );
    let err = make_tube(&line, 0.1, 12, true, 1).unwrap_err();
    assert!(
        err.starts_with("tube:") && err.contains("turns back"),
        "{err}"
    );
}

#[test]
fn a_segment_too_short_for_its_miter_is_a_named_error() {
    use sculta_core::curves::make_sweep_advanced;
    use sculta_core::primitives::{make_sweep, make_tube};
    // The outlines reach 0.2 from the path. At a turn the inner corner of the miter then lies
    // 0.2 tan(turn / 2) along the next segment. If that segment is shorter, an edge runs backwards
    // and the solid folds over itself, which the triangle-pair self-intersection test can miss.
    const REACH: f64 = 0.2;
    let build = |path: &[Vec3]| {
        [
            ("tube:", make_tube(path, REACH, 12, false, 1)),
            ("sweep:", make_sweep(&SQUARE_R02, path, false, 1)),
            ("sweep:", make_sweep_advanced(&SQUARE_R02, path, 1.0, 0.0, false, 1)),
        ]
    };
    let turn_at = xyz(1.0, 2.0, 0.0);
    let heading = |deg: f64| {
        let (sin, cos) = deg.to_radians().sin_cos();
        xyz(cos, sin, 0.0)
    };
    // After the corner comes either the free end, or a second turn to the same side. Such a segment
    // has a miter at each end and needs twice the length.
    for (turn, counts) in [(60.0, &[1.0, 2.0][..]), (90.0, &[1.0, 2.0]), (120.0, &[1.0])] {
        for &miters in counts {
            let needed = miters * REACH * f64::to_radians(turn / 2.0).tan();
            let path = |length: f64| {
                let next = turn_at + heading(turn) * length;
                let mut path = vec![xyz(-2.0, 2.0, 0.0), turn_at, next];
                if miters > 1.0 {
                    path.push(next + heading(2.0 * turn) * 3.0);
                }
                path
            };
            for (name, built) in build(&path(1.05 * needed)) {
                let solid = built.unwrap_or_else(|e| panic!("{turn} degrees, room for {miters} miters: {e}"));
                assert!(MeshInvariants::compute(&solid).is_valid_solid(), "{name} {turn} degrees");
            }
            for (name, built) in build(&path(0.95 * needed)) {
                let why = built.map(drop).expect_err("a segment without room for its miters");
                let named = why.starts_with(name) && why.contains("self-intersects");
                assert!(named && why.contains("the segment from (1, 2, 0) to ("), "{turn} degrees: {why}");
            }
        }
    }
}

/// A cut or intersect whose true result is empty must return an empty mesh rather than a
/// zero-thickness perturbation skin.
#[test]
fn cut_or_intersect_with_empty_result_never_returns_a_skin() {
    use sculta_core::boolean::{boolean_op, BoolOp};
    use sculta_core::primitives::{make_box, make_cylinder};
    let moved = |mut solid: PolyMesh, by: Vec3| {
        solid.translate(by);
        solid
    };
    let brick = || make_box(3.0, 1.5, 1.0, 1);
    let pillar = || make_cylinder(0.5, 2.0, 18, 1);
    // First what lies wholly inside the second solid, then what only touches it or lies apart.
    let covered = [
        ("a brick and itself", brick(), brick()),
        ("a pillar and itself", pillar(), pillar()),
        ("flush at the bottom", brick(), moved(make_box(4.0, 2.0, 3.0, 1), Vec3::Z)),
        ("a pillar in a block of its height", pillar(), make_box(1.5, 1.5, 2.0, 1)),
    ];
    let apart = [
        ("side by side", brick(), moved(brick(), Vec3::X * 3.0)),
        ("one on the other, offset", brick(), moved(brick(), Vec3::new(1.0, 0.5, -1.0))),
        ("edge to edge", brick(), moved(brick(), Vec3::new(3.0, 1.5, 0.0))),
        ("a pillar on a brick", pillar(), moved(brick(), Vec3::Z * 1.5)),
        ("far away", brick(), moved(pillar(), Vec3::Y * 9.0)),
    ];
    let cuts = covered.iter().map(|case| (BoolOp::Difference, case));
    for (op, (why, a, b)) in cuts.chain(apart.iter().map(|case| (BoolOp::Intersect, case))) {
        let rest = boolean_op(a, b, op, None, 2).unwrap_or_else(|e| panic!("{op:?}, {why}: {e}"));
        assert_eq!(rest.faces.len(), 0, "{op:?}, {why}: faces left");

        // A strict scene says so instead of storing it, and keeps both parts.
        let mut scene = Scene::new();
        scene.strict_manifold = true;
        scene.set_part("a", a.clone()).expect("a");
        scene.set_part("b", b.clone()).expect("b");
        let refusal = scene.boolean_parts("a", "b", op, true).map(drop).map_err(|e| e.to_string());
        assert!(refusal.as_ref().is_err_and(|e| e.contains("empty result")), "{op:?}, {why}: {refusal:?}");
        assert_eq!(scene.part_names().len(), 2, "{op:?}, {why}");
    }
}
// Exact edge-offset inset geometry and bounds validation
#[test]
fn inset_border_is_exactly_amount_wide_on_every_side() {
    use sculta_core::ops::inset_faces;
    use sculta_core::primitives::{make_box, make_cylinder};
    use sculta_core::selector::FaceSelector;
    // Moving every side of a convex outline inward by t leaves the area A - P t + C t^2, where P
    // is the perimeter and C the sum of tan(turn / 2) over the corners.
    let regular = |n: usize, r: f64| {
        let corner = std::f64::consts::TAU / n as f64;
        let area = 0.5 * n as f64 * r * r * corner.sin();
        [area, 2.0 * n as f64 * r * (0.5 * corner).sin(), n as f64 * (0.5 * corner).tan()]
    };
    const HEIGHT: f64 = 1.0;
    for (what, prism, [area, perimeter, corners]) in [
        ("a long block", make_box(4.0, 1.0, HEIGHT, 1), [4.0, 10.0, 4.0]),
        ("a triangle", make_cylinder(1.5, HEIGHT, 3, 1), regular(3, 1.5)),
        ("a hexagon", make_cylinder(1.0, HEIGHT, 6, 1), regular(6, 1.0)),
    ] {
        let top = prism.faces.iter().find(|f| f.has_tag("top")).expect("a top");
        let outline: Vec<Vec3> = top.verts.iter().map(|&v| prism.verts[v]).collect();
        // A recess, a raised panel, and a flat border so narrow that clamping would show.
        for (width, depth) in [(0.3, -0.5), (0.125, 0.25), (1e-4, 0.0)] {
            let what = format!("{what}, {width} wide and {depth} deep");
            let bordered = inset_faces(&prism, &FaceSelector::Top, width, depth, 2).expect(&what);
            let mut inner = bordered.faces.iter().filter(|f| f.has_tag("inner"));
            let panel = inner.next().unwrap_or_else(|| panic!("{what}: no inner face"));
            assert!(inner.next().is_none() && panel.verts.len() == outline.len(), "{what}");
            for &v in &panel.verts {
                let p = bordered.verts[v];
                assert!((p.z - 0.5 * HEIGHT - depth).abs() < 1e-12, "{what}: {p:?}");
                let mut to_sides: Vec<f64> = (0..outline.len())
                    .map(|i| {
                        let (from, to) = (outline[i], outline[(i + 1) % outline.len()]);
                        Vec3::Z.cross((to - from).normalized()).dot(p - from)
                    })
                    .collect();
                to_sides.sort_by(f64::total_cmp);
                // A corner of the panel is as far from both of its sides, and from no side nearer.
                assert!(to_sides[..2].iter().all(|d| (d - width).abs() < 1e-12), "{what}: {to_sides:?}");
            }

            // The slanted walls make the area change evenly from the rim to the panel.
            let step = depth * (area - perimeter * width / 2.0 + corners * width * width / 3.0);
            let mut scene = Scene::new();
            scene.strict_manifold = true;
            scene.set_part("prism", prism.clone()).expect("a prism");
            let solid = scene.inset("prism", &FaceSelector::Top, width, depth).expect(&what);
            assert!((solid.volume - (area * HEIGHT + step)).abs() < 1e-9, "{what}: volume {}", solid.volume);
            if depth != 0.0 {
                let half = area - perimeter * width / 2.0 + corners * width * width / 4.0;
                let cut = scene.section_z("prism", 0.5 * (HEIGHT + depth)).expect("a section");
                let expected = if depth < 0.0 { area - half } else { half };
                assert!((cut.area - expected).abs() < 1e-6, "{what}: section {} not {expected}", cut.area);
            }
        }
    }
}

#[test]
fn inset_that_cannot_fit_or_is_not_positive_is_an_error() {
    use sculta_core::{ops::inset_faces, primitives::make_box, selector::FaceSelector};
    let bar = make_box(4.0, 1.0, 1.0, 1);
    let inset = |amount: f64, depth: f64| inset_faces(&bar, &FaceSelector::Top, amount, depth, 2);
    // 0.5 collapses the 1-wide face completely and must return an error.
    let err = inset(0.5, 0.0).unwrap_err();
    assert!(
        err.starts_with("inset:") && err.contains("does not fit") && err.contains("0.5"),
        "{err}"
    );
    assert!(inset(0.49, 0.0).is_ok());
    for amount in [0.0, -0.1, f64::NAN, f64::INFINITY] {
        let err = inset(amount, 0.0).unwrap_err();
        assert!(err.starts_with("inset: amount"), "{err}");
    }
    assert!(inset(0.1, f64::NAN).is_err());
}
// Input validation for text3d glyphs and revolve radii
#[test]
fn text3d_names_unsupported_characters() {
    use sculta_core::primitives::make_text_3d;
    // Letters, digits, the punctuation of labels, and Latin-1 letters with accents (#760).
    for label in ["Lid 12-3.4_5:6", "\u{dc}ber gro\u{df}", "\u{e7}\u{e3}o \u{f1}", "A!B"] {
        let solid = make_text_3d(label, 0.5, 0.1, 1).unwrap_or_else(|e| panic!("{label}: {e}"));
        assert!(!solid.faces.is_empty(), "{label}");
    }
    // Currency, Cyrillic, Japanese and a pictogram, first one at a time and then all in one label.
    let foreign = ['\u{20ac}', '\u{42f}', '\u{3042}', '\u{1f600}'];
    let mut labels: Vec<(String, &[char])> =
        foreign.iter().map(|c| (format!("OK {c} 7"), std::slice::from_ref(c))).collect();
    labels.push((foreign.iter().collect(), &foreign));
    for (label, unknown) in labels {
        let why = make_text_3d(&label, 0.5, 0.1, 1).expect_err(&label);
        assert!(why.starts_with("text3d: unsupported character"), "{why}");
        for c in foreign {
            assert_eq!(why.contains(c), unknown.contains(&c), "{c} in: {why}");
        }
    }
    for bad in [f64::NAN, f64::INFINITY] {
        assert!(make_text_3d("A", bad, 0.1, 1).is_err(), "height {bad}");
        assert!(make_text_3d("A", 0.5, bad, 1).is_err(), "depth {bad}");
    }
}

#[test]
fn a_loft_takes_each_elevation_once() {
    use sculta_core::primitives::make_loft;
    let loft = |elevations: &[f64]| {
        let kite = [(0.0, -2.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)];
        let sections: Vec<_> = elevations.iter().map(|&z| (z, kite.to_vec())).collect();
        make_loft(&sections, 24, 1)
    };
    // The same section at every elevation: a prism with the area 1/2 (3 x 2) of the kite.
    for elevations in [&[0.0, 2.0][..], &[-1.0, 0.25, 1.0]] {
        let prism = loft(elevations).unwrap_or_else(|e| panic!("{elevations:?}: {e}"));
        assert!((prism.signed_volume() - 3.0 * 2.0).abs() < 1e-9, "{elevations:?}: {}", prism.signed_volume());
    }
    // Next to each other, with another one between, and at the end.
    for (elevations, repeated) in [
        (&[0.5, 0.5][..], "0.5"),
        (&[3.0, -1.0, 3.0], "3"),
        (&[0.0, 1.0, 2.0, 2.0], "2"),
    ] {
        let why = loft(elevations).expect_err("two sections at one elevation");
        assert!(why.contains("loft requires distinct section elevations"), "{why}");
        assert!(why.contains(&format!("z={repeated} is repeated")), "{elevations:?}: {why}");
    }
}

#[test]
fn revolve_rejects_negative_and_non_finite_radii() {
    use sculta_core::primitives::make_revolve;
    // Half the outline of a bottle, from the axis back to the axis.
    let bottle = [(0.0, 0.0), (1.0, 0.0), (1.0, 2.0), (0.25, 2.5), (0.25, 3.0), (0.0, 3.0)];
    assert!(make_revolve(&bottle, 24, 1).is_ok());
    for i in 0..bottle.len() {
        let with = |radius: Option<f64>, z: Option<f64>| {
            let mut spoiled = bottle;
            spoiled[i] = (radius.unwrap_or(bottle[i].0), z.unwrap_or(bottle[i].1));
            make_revolve(&spoiled, 24, 1)
        };
        let why = with(Some(-0.125), None).expect_err("a point beyond the axis");
        assert!(why.starts_with("revolve:") && why.contains("negative radius"), "{why}");
        assert!(why.contains(&format!("point {i}")), "point {i} is not named: {why}");
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(with(Some(bad), None).is_err() && with(None, Some(bad)).is_err(), "point {i}: {bad}");
        }
    }
}

#[test]
fn remesh_bisect_direct_watertight_across_offsets_and_hollow_shells() {
    use sculta_core::boolean::{boolean_op, BoolOp};
    use sculta_core::ops::shell_solid;
    use sculta_core::primitives::{make_box, make_sphere};
    use sculta_core::remesh::{bisect_mesh, remesh_voxel};

    let b = make_box(2.0, 2.0, 2.0, 1);
    let sp = make_sphere(1.25, 24, 16, 2);
    let combined = boolean_op(&b, &sp, BoolOp::Union, Some("sp"), 3).unwrap();
    let rem = remesh_voxel(&combined, 0.14, 4).unwrap();

    // Previously failed strict manifold checks with NM=5..9 at offset=0.4 and NM=1/B=3 at offset=0.35.
    for (offset, clear_inner) in [
        (0.4, false),
        (0.35, false),
        (0.4, true),
        (0.0, false),
        (-0.4, true),
    ] {
        let cut = bisect_mesh(&rem, Vec3::Z, offset, clear_inner, 5).unwrap();
        let inv = MeshInvariants::compute(&cut);
        assert!(
            inv.watertight
                && inv.consistent_winding
                && inv.non_manifold_edges == 0
                && inv.boundary_edges == 0,
            "remesh(0.14)|bisect(z={offset}, clear={clear_inner}) invalid: WT={} CW={} NM={} B={}",
            inv.watertight,
            inv.consistent_winding,
            inv.non_manifold_edges,
            inv.boundary_edges
        );
        assert!(inv.volume > 0.5, "unexpected tiny volume {}", inv.volume);
    }

    // Hollow shell bisect (multi-hole planar cap) and dual orthogonal bisect (quarter cutaway)
    let hollow = shell_solid(&make_sphere(1.4, 24, 16, 1), 0.18, false, 2).unwrap();
    let half_dome = bisect_mesh(&hollow, Vec3::Z, 0.0, false, 3).unwrap();
    let hd_inv = MeshInvariants::compute(&half_dome);
    assert!(
        hd_inv.watertight && hd_inv.non_manifold_edges == 0 && hd_inv.boundary_edges == 0,
        "hollow dome bisect invalid: {hd_inv:?}"
    );
    let quarter = bisect_mesh(&half_dome, Vec3::X, 0.0, false, 4).unwrap();
    let q_inv = MeshInvariants::compute(&quarter);
    assert!(
        q_inv.watertight && q_inv.non_manifold_edges == 0 && q_inv.boundary_edges == 0,
        "quarter dome bisect invalid: {q_inv:?}"
    );
    assert!(
        (q_inv.volume - 0.5 * hd_inv.volume).abs() / hd_inv.volume < 0.02,
        "quarter volume {} should be ~half of dome volume {}",
        q_inv.volume,
        hd_inv.volume
    );
}

#[test]
fn issue_188_blueprint_draws_outlines_of_smooth_surfaces() {
    use sculta_core::primitives::{make_cylinder, make_sphere};
    use sculta_core::render::render_blueprint_svg_string;
    let geometry_lines = |svg: &str| {
        let g = svg
            .split(r##"<g stroke="#0f172a""##)
            .skip(1)
            .map(|chunk| chunk.split("</g>").next().unwrap_or(""));
        g.map(|c| c.matches("<line").count()).collect::<Vec<_>>()
    };
    let sphere = render_blueprint_svg_string(&make_sphere(1.0, 32, 16, 1), "a").unwrap();
    let per_view = geometry_lines(&sphere);
    assert_eq!(per_view.len(), 4);
    assert!(
        per_view.iter().all(|&n| n >= 16),
        "every view outlines the sphere: {per_view:?}"
    );
    let cyl_old_style = render_blueprint_svg_string(&make_cylinder(0.5, 2.0, 32, 1), "a").unwrap();
    let front = geometry_lines(&cyl_old_style)[0];
    // Front view: two cap edges (seen edge-on) plus the two side outlines.
    assert!(front >= 4, "cylinder front view has side outlines: {front}");
}

/// Signed area of a 2D loop (shoelace).
fn loop_area(p: &[(f64, f64)]) -> f64 {
    let n = p.len();
    (0..n)
        .map(|i| p[i].0 * p[(i + 1) % n].1 - p[(i + 1) % n].0 * p[i].1)
        .sum::<f64>()
        * 0.5
}

fn assert_plate(outer: &[(f64, f64)], holes: &[Vec<(f64, f64)>], label: &str) {
    use sculta_core::curves::make_extrude_2d_with_holes;
    let m = make_extrude_2d_with_holes(outer, holes, 0.0, 1.0, 1)
        .unwrap_or_else(|e| panic!("{label}: {e}"));
    let inv = sculta_core::MeshInvariants::compute(&m);
    assert!(
        inv.watertight && inv.non_manifold_edges == 0,
        "{label}: {inv:?}"
    );
    assert_eq!(
        inv.genus as usize,
        holes.len(),
        "{label}: one tunnel per hole"
    );
    let want = loop_area(outer).abs() - holes.iter().map(|h| loop_area(h).abs()).sum::<f64>();
    assert!(
        (inv.volume - want).abs() < 1e-6 * want.max(1.0),
        "{label}: volume {} vs {want}",
        inv.volume
    );
}

#[test]
fn issue_184_hole_bridge_never_runs_through_its_own_hole() {
    // The closest outer vertex (-1, 5) is straight left of the diamond, so a bridge to it would
    // cross the hole itself.
    assert_plate(
        &[
            (0.0, 0.0),
            (20.0, 0.0),
            (20.0, 10.0),
            (0.0, 10.0),
            (-1.0, 5.0),
        ],
        &[vec![(0.5, 5.0), (1.5, 4.0), (2.5, 5.0), (1.5, 6.0)]],
        "#184",
    );
}

#[test]
fn second_hole_bridges_into_the_correct_copy_of_a_shared_vertex() {
    // Both holes bridge to the same outer vertex; the second must enter the copy that faces it.
    assert_plate(
        &[
            (4.618, 5.779),
            (-0.224, 7.113),
            (-4.054, 6.747),
            (-6.022, -2.691),
            (-4.696, -4.525),
            (-0.833, -6.961),
            (1.295, -6.661),
            (5.167, -7.62),
        ],
        &[
            vec![
                (0.459, 1.226),
                (0.847, 1.844),
                (0.229, 2.232),
                (-0.159, 1.614),
            ],
            vec![(0.899, -0.779), (0.12, -0.509), (0.275, -1.319)],
        ],
        "shared bridge vertex",
    );
}

#[test]
fn seeded_plates_with_many_holes_stay_watertight() {
    // Deterministic LCG so the cases are identical on every run.
    let mut state: u64 = 0x5EED_F0F0;
    let mut rnd = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    };
    for case in 0..300 {
        // Evenly spaced outer vertices with radius in [8, 10] keep every chord farther than 6.9
        // from the centre, so holes within radius 5.5 are always inside.
        let m = 6 + (rnd() * 7.0) as usize;
        let outer: Vec<(f64, f64)> = (0..m)
            .map(|i| {
                let a = std::f64::consts::TAU * i as f64 / m as f64;
                let r = 8.0 + 2.0 * rnd();
                (r * a.cos(), r * a.sin())
            })
            .collect();
        let mut circles: Vec<(f64, f64, f64)> = Vec::new();
        for _ in 0..40 {
            if circles.len() >= 5 {
                break;
            }
            let (cx, cy, r) = (rnd() * 8.0 - 4.0, rnd() * 8.0 - 4.0, 0.3 + rnd() * 0.9);
            if (cx * cx + cy * cy).sqrt() + r > 5.5
                || circles
                    .iter()
                    .any(|c| ((cx - c.0).powi(2) + (cy - c.1).powi(2)).sqrt() < c.2 + r + 0.3)
            {
                continue;
            }
            circles.push((cx, cy, r));
        }
        let holes: Vec<Vec<(f64, f64)>> = circles
            .iter()
            .map(|&(cx, cy, r)| {
                let s = 3 + (rnd() * 5.0) as usize;
                let ph = rnd() * std::f64::consts::TAU;
                (0..s)
                    .map(|j| {
                        let a = ph + std::f64::consts::TAU * j as f64 / s as f64;
                        (cx + r * a.cos(), cy + r * a.sin())
                    })
                    .collect()
            })
            .collect();
        assert_plate(&outer, &holes, &format!("case {case}"));
    }
}

#[test]
fn bisect_preserves_the_open_boundary_of_a_missing_face() {
    use sculta_core::remesh::bisect_mesh;
    let cap_verts = |m: &PolyMesh| -> Vec<Vec3> {
        let caps = m.faces.iter().filter(|f| f.has_tag("bisect_cap"));
        caps.flat_map(|f| f.verts.iter().map(|&v| m.verts[v])).collect()
    };

    // A 4 x 2 x 6 block, and the same block without its floor.
    let mut block = sculta_core::primitives::make_box(4.0, 2.0, 6.0, 1);
    block.add_certificates(false, true);
    let mut bell = block.clone();
    bell.faces.retain(|f| !f.has_tag("bottom"));
    assert!(!bell.manifold_certified(), "the certificate belongs to the closed block");
    assert_eq!(MeshInvariants::compute(&bell).boundary_edges, 4);

    // The plane x = 1 crosses the opening. Areas: roof + end wall + two side walls.
    for (above, area, volume) in [(true, 2.0 + 12.0 + 12.0, 12.0), (false, 6.0 + 12.0 + 36.0, 36.0)] {
        let piece = bisect_mesh(&bell, Vec3::X, 1.0, above, 2).expect("cut the bell");
        let seen = MeshInvariants::compute(&piece);
        assert!(!seen.watertight && seen.boundary_edges > 0, "above={above}: {seen:?}");
        assert!(seen.consistent_winding && seen.non_manifold_edges == 0, "above={above}: {seen:?}");
        assert!((seen.surface_area - area).abs() < 1e-9, "above={above}: area {}", seen.surface_area);
        assert!(cap_verts(&piece).is_empty(), "above={above}: an open shell gets no cap");
        let side = if above { seen.bbox_min } else { seen.bbox_max };
        assert_eq!(side[0], 1.0, "above={above}: the piece ends at the plane");

        let piece = bisect_mesh(&block, Vec3::X, 1.0, above, 2).expect("cut the block");
        let seen = MeshInvariants::compute(&piece);
        assert!(seen.watertight && seen.non_manifold_edges == 0, "above={above}: {seen:?}");
        assert!((seen.volume - volume).abs() < 1e-9, "above={above}: volume {}", seen.volume);
        let cap = cap_verts(&piece);
        assert!(!cap.is_empty() && cap.iter().all(|v| v.x == 1.0), "above={above}: {cap:?}");
    }

    // Across z = 1, the lower piece is a sleeve with both ends open: four walls of height 4.
    let sleeve = bisect_mesh(&bell, Vec3::Z, 1.0, false, 2).expect("lower piece");
    let seen = MeshInvariants::compute(&sleeve);
    assert!(!seen.watertight && seen.boundary_edges > 0, "{seen:?}");
    assert!((seen.surface_area - 48.0).abs() < 1e-9, "area {}", seen.surface_area);
    assert!(cap_verts(&sleeve).is_empty());

    // The upper piece has lost the opening altogether, so a cap makes it a solid of height 2.
    let lid = bisect_mesh(&bell, Vec3::Z, 1.0, true, 2).expect("upper piece");
    let seen = MeshInvariants::compute(&lid);
    assert!(seen.watertight && (seen.volume - 16.0).abs() < 1e-9, "{seen:?}");
    assert!(!cap_verts(&lid).is_empty());
}

/// Two unit cubes as two GLB primitives: the first has no material, the second is red.
fn mixed_material_glb() -> Vec<u8> {
    let faces: [[u16; 3]; 12] = [
        [0, 2, 1],
        [1, 2, 3],
        [4, 5, 6],
        [5, 7, 6],
        [0, 1, 4],
        [1, 5, 4],
        [2, 6, 3],
        [3, 6, 7],
        [0, 4, 2],
        [2, 4, 6],
        [1, 3, 5],
        [3, 7, 5],
    ];
    let mut bin: Vec<u8> = Vec::new();
    let (mut views, mut accs, mut prims) = (Vec::new(), Vec::new(), Vec::new());
    for (k, ox) in [0.0f32, 3.0].into_iter().enumerate() {
        let start = bin.len();
        for x in [0.0, 1.0] {
            for y in [0.0f32, 1.0] {
                for z in [0.0f32, 1.0] {
                    for c in [ox + x, y, z] {
                        bin.extend_from_slice(&c.to_le_bytes());
                    }
                }
            }
        }
        views.push(
            serde_json::json!({"buffer":0,"byteOffset":start,"byteLength":96,"target":34962}),
        );
        accs.push(serde_json::json!({"bufferView":views.len()-1,"componentType":5126,"count":8,"type":"VEC3","min":[ox,0,0],"max":[ox+1.0,1,1]}));
        let istart = bin.len();
        for f in faces {
            for i in f {
                bin.extend_from_slice(&i.to_le_bytes());
            }
        }
        views.push(
            serde_json::json!({"buffer":0,"byteOffset":istart,"byteLength":72,"target":34963}),
        );
        accs.push(serde_json::json!({"bufferView":views.len()-1,"componentType":5123,"count":36,"type":"SCALAR"}));
        let mut p =
            serde_json::json!({"attributes":{"POSITION":accs.len()-2},"indices":accs.len()-1});
        if k == 1 {
            p["material"] = serde_json::json!(0);
        }
        prims.push(p);
    }
    let j = serde_json::json!({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
        "meshes":[{"primitives":prims}],"materials":[{"pbrMetallicRoughness":{"baseColorFactor":[1,0,0,1]}}],
        "accessors":accs,"bufferViews":views,"buffers":[{"byteLength":bin.len()}]});
    let mut js = j.to_string().into_bytes();
    while js.len() % 4 != 0 {
        js.push(b' ');
    }
    let mut out = Vec::new();
    for v in [
        0x4654_6C67u32,
        2,
        (12 + 8 + js.len() + 8 + bin.len()) as u32,
        js.len() as u32,
        0x4E4F_534A,
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&js);
    for v in [bin.len() as u32, 0x004E_4942] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&bin);
    out
}

#[test]
fn issue_187_glb_primitive_without_material_keeps_the_default() {
    let m = sculta_core::import::import_mesh_bytes_with_opts(&mixed_material_glb(), "glb", None)
        .unwrap();
    assert_eq!(m.materials.len(), 2, "default slot + red");
    assert_eq!(m.materials[0], sculta_core::Material::default());
    assert!(
        (m.materials[1].color[0] - 1.0).abs() < 1e-5 && m.materials[1].color[1] < 1e-5,
        "{:?}",
        m.materials[1].color
    );
    let red = m.faces.iter().filter(|f| f.mat_id == 1).count();
    let plain = m.faces.iter().filter(|f| f.mat_id == 0).count();
    assert_eq!((plain, red), (12, 12));

    // The per-part reader (scene import) keeps the default slot too.
    let parts = sculta_core::import::read_glb_parts(&mixed_material_glb(), None).unwrap();
    assert_eq!(parts.len(), 1);
    let p = &parts[0].1;
    assert_eq!(p.materials.len(), 2, "default slot + red");
    assert_eq!(p.materials[0], sculta_core::Material::default());
    assert_eq!(p.faces.iter().filter(|f| f.mat_id == 0).count(), 12);
}

#[test]
fn issue_282_shell_open_top_on_cone_is_byte_deterministic() {
    use sculta_core::export::export_mesh_bytes;
    use sculta_core::ops::shell_solid;
    use sculta_core::primitives::{make_cone, make_loft};

    let cone = make_cone(0.6, 1.6, 2.4, 32, 1);
    let loft = make_loft(
        &[
            (0.0, vec![(0.0, 0.0), (2.0, 0.0), (2.0, 2.0)]),
            (2.0, vec![(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0)]),
        ],
        16,
        2,
    )
    .unwrap();

    for (label, mesh, open_top) in [
        ("cone open_top", &cone, true),
        ("cone closed", &cone, false),
        ("tapered loft open_top", &loft, true),
        ("tapered loft closed", &loft, false),
    ] {
        let baseline =
            export_mesh_bytes(&shell_solid(mesh, 0.08, open_top, 3).unwrap(), "glb").unwrap();
        for run in 0..5 {
            let shelled = shell_solid(mesh, 0.08, open_top, 3).unwrap();
            let inv = MeshInvariants::compute(&shelled);
            assert!(
                inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0,
                "{label} run {run}: {inv:?}"
            );
            let glb = export_mesh_bytes(&shelled, "glb").unwrap();
            assert_eq!(
                glb, baseline,
                "{label} run {run} must produce byte-identical GLBs"
            );
        }
    }
}

#[test]
fn test_issue_183_concave_quad_triangulation_and_glb() {
    let build_prism = |pts: [(f64, f64); 4]| -> PolyMesh {
        let mut m = PolyMesh::new();
        for &(x, y) in &pts {
            m.add_vert(Vec3::new(x, y, 0.0));
        }
        for &(x, y) in &pts {
            m.add_vert(Vec3::new(x, y, 1.0));
        }
        m.add_face(vec![3, 2, 1, 0], 0, Some("bottom"));
        m.add_face(vec![4, 5, 6, 7], 0, Some("top"));
        m.add_face(vec![0, 1, 5, 4], 0, Some("side"));
        m.add_face(vec![1, 2, 6, 5], 0, Some("side"));
        m.add_face(vec![2, 3, 7, 6], 0, Some("side"));
        m.add_face(vec![3, 0, 4, 7], 0, Some("side"));
        m
    };

    let signed_xy_area = |a: Vec3, b: Vec3, c: Vec3| -> f64 {
        0.5 * ((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x))
    };

    // Outside diagonal (length 4) is shorter than the interior diagonal (length 5).
    // Test both cyclic rotations so both (true, false) and (false, true) branches run.
    let base = [(0.0, 5.0), (-2.0, -1.0), (0.0, 0.0), (2.0, -1.0)];
    let rotated = [(-2.0, -1.0), (0.0, 0.0), (2.0, -1.0), (0.0, 5.0)];

    for pts in [base, rotated] {
        let prism = build_prism(pts);
        let direct_tris = prism.triangulate_face(1);
        assert_eq!(direct_tris.len(), 2);
        for [ia, ib, ic] in direct_tris {
            let area = signed_xy_area(prism.verts[ia], prism.verts[ib], prism.verts[ic]);
            assert_near(area, 5.0, "direct concave quad triangle area");
        }

        let glb = sculta_core::export::write_glb_bytes(&prism, true).expect("write glb");
        let imported = sculta_core::import::read_glb_bytes(&glb).expect("read glb");
        let mut top_areas = Vec::new();
        for fi in 0..imported.faces.len() {
            for [ia, ib, ic] in imported.triangulate_face(fi) {
                let (a, b, c) = (imported.verts[ia], imported.verts[ib], imported.verts[ic]);
                if (a.z - 1.0).abs() < 1e-4 && (b.z - 1.0).abs() < 1e-4 && (c.z - 1.0).abs() < 1e-4
                {
                    top_areas.push(signed_xy_area(a, b, c));
                }
            }
        }
        assert_eq!(top_areas.len(), 2, "expected 2 top triangles in GLB");
        for area in top_areas {
            assert!(
                (area - 5.0).abs() < 1e-4,
                "GLB top triangle area {area} expected 5.0"
            );
        }
    }
}

#[test]
fn test_issue_186_section_loops_scale_invariant() {
    use sculta_core::boolean::{boolean_op, BoolOp};
    use sculta_core::primitives::make_cylinder;
    use sculta_core::spatial::section_z;

    let rod_m = make_cylinder(0.001, 0.02, 64, 1);
    let rod_mm = make_cylinder(1.0, 20.0, 64, 1);
    let sec_rod_m = section_z(&rod_m, 0.0);
    let sec_rod_mm = section_z(&rod_mm, 0.0);
    assert_eq!(sec_rod_m.loops, 1, "metre rod loops");
    assert_eq!(sec_rod_mm.loops, 1, "millimetre rod loops");
    assert_near(sec_rod_m.area * 1e6, sec_rod_mm.area, "rod area unit scale");
    assert_near(
        sec_rod_m.perimeter * 1e3,
        sec_rod_mm.perimeter,
        "rod perimeter unit scale",
    );

    let pipe_m = boolean_op(
        &make_cylinder(0.001, 0.02, 64, 1),
        &make_cylinder(0.0005, 0.03, 64, 2),
        BoolOp::Difference,
        None,
        3,
    )
    .expect("metre pipe boolean");
    let pipe_mm = boolean_op(
        &make_cylinder(1.0, 20.0, 64, 1),
        &make_cylinder(0.5, 30.0, 64, 2),
        BoolOp::Difference,
        None,
        3,
    )
    .expect("millimetre pipe boolean");
    let sec_pipe_m = section_z(&pipe_m, 0.0);
    let sec_pipe_mm = section_z(&pipe_mm, 0.0);
    assert_eq!(sec_pipe_m.loops, 2, "metre pipe loops");
    assert_eq!(sec_pipe_mm.loops, 2, "millimetre pipe loops");

    let big = make_cylinder(1000.0, 2000.0, 64, 1);
    assert_eq!(section_z(&big, 0.0).loops, 1, "large cylinder loops");
}

#[test]
fn issue_281_gear_shell_top_tear() {
    let gear26 = sculta_core::primitives::make_gear(26, 0.81, 0.27, 20.0, 0.0, 1).unwrap();
    for t in [
        0.07, 0.08, 0.09, 0.10, 0.105, 0.11, 0.115, 0.12, 0.13, 0.14, 0.15,
    ] {
        let shelled = sculta_core::ops::shell_solid(&gear26, t, true, 2).unwrap();
        let inv = MeshInvariants::compute(&shelled);
        assert!(
            inv.watertight
                && inv.consistent_winding
                && inv.non_manifold_edges == 0
                && inv.boundary_edges == 0,
            "gear(26)|shell({t}) failed: WT={} CW={} NM={} B={}",
            inv.watertight,
            inv.consistent_winding,
            inv.non_manifold_edges,
            inv.boundary_edges,
        );
        assert!(
            inv.volume > 0.0,
            "gear(26)|shell({t}) non-positive volume {}",
            inv.volume
        );
    }
    for z in [12_usize, 20, 21, 30, 40] {
        let g = sculta_core::primitives::make_gear(z, 0.81, 0.27, 20.0, 0.0, 1).unwrap();
        for open in [true, false] {
            let shelled = sculta_core::ops::shell_solid(&g, 0.11, open, 2).unwrap();
            let inv = MeshInvariants::compute(&shelled);
            assert!(
                inv.watertight
                    && inv.consistent_winding
                    && inv.non_manifold_edges == 0
                    && inv.boundary_edges == 0,
                "gear({z})|shell(0.11, open={open}) failed: WT={} CW={} NM={} B={}",
                inv.watertight,
                inv.consistent_winding,
                inv.non_manifold_edges,
                inv.boundary_edges,
            );
            assert!(inv.volume > 0.0);
        }
    }
}

#[test]
fn stl_over_face_budget_says_too_many_triangles() {
    // A valid binary STL one triangle over the import budget must name the budget,
    // not claim the file is neither binary nor ASCII.
    let n: usize = 200_001;
    let mut bytes = vec![0u8; 84 + n * 50];
    bytes[80..84].copy_from_slice(&(n as u32).to_le_bytes());
    let err = sculta_core::import::read_stl_bytes(&bytes).unwrap_err();
    assert!(
        err.contains("max face budget") && err.contains("200001"),
        "{err}"
    );
}

#[test]
fn issue_398_loft_preserves_profile_corners() {
    use sculta_core::ops::bevel_edges;
    use sculta_core::primitives::{make_extrude_2d, make_loft};
    use sculta_core::selector::EdgeSelector;

    // Nine uneven points: a 31 x 0.6 arm along the bottom that meets the body in a sharp inner
    // corner, and a 0.3 long edge on the left. Fewer points than the 24 loft segments.
    let outline = vec![
        (0.0, 0.0),
        (31.0, 0.0),
        (31.0, 0.6),
        (13.0, 0.6),
        (17.5, 14.0),
        (9.0, 22.3),
        (2.5, 19.0),
        (-4.0, 8.2),
        (-4.0, 7.9),
    ];
    let corners = outline.len();
    let ref_ext = make_extrude_2d(&outline, 0.0, 6.5, 1).unwrap();
    let lofted = make_loft(&[(0.0, outline.clone()), (6.5, outline)], 24, 2).unwrap();

    let inv_ref = MeshInvariants::compute(&ref_ext);
    let inv_loft = MeshInvariants::compute(&lofted);
    assert!(
        inv_loft.watertight && inv_loft.non_manifold_edges == 0 && inv_loft.boundary_edges == 0
    );
    assert!(
        (inv_loft.volume - inv_ref.volume).abs() < 1e-6,
        "loft vol {} must match extrude2d vol {}",
        inv_loft.volume,
        inv_ref.volume
    );
    assert!(
        (inv_loft.bbox_max[0] - 31.0).abs() < 1e-9 && (inv_loft.bbox_max[1] - 22.3).abs() < 1e-9
    );
    assert!((inv_loft.bbox_min[0] + 4.0).abs() < 1e-9 && inv_loft.bbox_min[1].abs() < 1e-9);
    // One ring of corners at each end, one wall per outline edge, two caps.
    assert_eq!(lofted.verts.len(), 2 * corners);
    assert_eq!(lofted.faces.len(), corners + 2);

    // Subsequent sharp multi-segment bevel must succeed without short corner resampling slivers.
    let beveled = bevel_edges(&lofted, &EdgeSelector::Sharp { min_deg: 30.0 }, 0.12, 3, 3).unwrap();
    let binv = MeshInvariants::compute(&beveled);
    assert!(
        binv.watertight && binv.non_manifold_edges == 0 && binv.boundary_edges == 0,
        "{binv:?}"
    );

    // Mixed section counts (4-pt square -> 8-pt octagon, segs=24) must also keep exact input corners.
    let sq = vec![(-10.0, -10.0), (10.0, -10.0), (10.0, 10.0), (-10.0, 10.0)];
    let mut oct = Vec::with_capacity(8);
    for i in 0..8 {
        let a = (i as f64) * std::f64::consts::FRAC_PI_4;
        oct.push((8.0 * a.cos(), 8.0 * a.sin()));
    }
    let mixed = make_loft(&[(0.0, sq.clone()), (5.0, oct.clone())], 24, 4).unwrap();
    let minv = MeshInvariants::compute(&mixed);
    assert!(minv.watertight && minv.non_manifold_edges == 0 && minv.boundary_edges == 0);
    for &(x, y) in &sq {
        assert!(mixed
            .verts
            .iter()
            .any(|v| (v.x - x).abs() < 1e-9 && (v.y - y).abs() < 1e-9 && v.z.abs() < 1e-9));
    }
    for &(x, y) in &oct {
        assert!(mixed
            .verts
            .iter()
            .any(|v| (v.x - x).abs() < 1e-9 && (v.y - y).abs() < 1e-9 && (v.z - 5.0).abs() < 1e-9));
    }
}

#[test]
fn obj_and_stl_weld_coincident_vertices_without_losing_small_triangles() {
    use sculta_core::import::{read_obj_bytes, read_stl_bytes};

    let obj = b"v 0 0 0\nv 0.000001 0 0\nv 0 1 0\nf 1 2 3\n";
    let stl = b"solid micro\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 0.000001 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid micro\n";
    for mesh in [read_obj_bytes(obj), read_stl_bytes(stl)] {
        let mesh = mesh.expect("one micro triangle");
        assert_eq!((mesh.verts.len(), mesh.faces.len()), (3, 1));
    }

    // Two facets share an edge; one spells its x = 0 as -0. Their tips are 2e-6 apart.
    let facets = [
        [[0.0f32, 0.0, 0.0], [1e-6, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[-0.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [-1e-6, 0.0, 0.0]],
    ];
    let mut binary = vec![0u8; 80];
    binary.extend_from_slice(&(facets.len() as u32).to_le_bytes());
    for facet in facets {
        binary.extend_from_slice(&[0; 12]); // normal, recomputed on import
        for coord in facet.iter().flatten() {
            binary.extend_from_slice(&coord.to_le_bytes());
        }
        binary.extend_from_slice(&[0; 2]);
    }
    let mesh = read_stl_bytes(&binary).expect("two micro triangles");
    assert_eq!((mesh.verts.len(), mesh.faces.len()), (4, 2));
}

#[test]
fn relief_band_keeps_both_cut_planes() {
    use sculta_core::boolean::{boolean_op, BoolOp};
    use sculta_core::import::read_obj_bytes;
    use sculta_core::primitives::make_box;

    // #455. One seam left open edges, the other produced a closed but displaced band.
    let tile = read_obj_bytes(include_bytes!("fixtures/relief-grid.obj")).unwrap();
    for z in [12.893, 12.933, 13.1] {
        let mut tool = make_box(152.0, 152.0, 4.0, 1);
        tool.translate(Vec3::new(75.0, 75.0, z + 2.0));
        let band = boolean_op(&tile, &tool, BoolOp::Intersect, None, 2).unwrap();
        let inv = MeshInvariants::compute(&band);
        assert!(inv.watertight && inv.consistent_winding, "z={z}");
        assert!(
            (inv.bbox_min[2] - z).abs() < 1e-8,
            "z={z}, min={:?}",
            inv.bbox_min
        );
        assert!(
            (inv.bbox_max[2] - (z + 4.0)).abs() < 1e-8,
            "z={z}, max={:?}",
            inv.bbox_max
        );
    }
}

/// The smallest GLB writer that can hold one primitive: every accessor has a view of its own.
#[derive(Default)]
struct OnePrimitive {
    bin: Vec<u8>,
    views: Vec<serde_json::Value>,
    accessors: Vec<serde_json::Value>,
}

impl OnePrimitive {
    /// Store little-endian values of `width` components each and return the accessor's index.
    fn add<const N: usize>(&mut self, component: u32, width: usize, values: impl Iterator<Item = [u8; N]>) -> usize {
        let from = self.bin.len();
        self.bin.extend(values.flatten());
        let length = self.bin.len() - from;
        self.bin.resize(self.bin.len().next_multiple_of(4), 0);
        self.views.push(serde_json::json!({ "buffer": 0, "byteOffset": from, "byteLength": length }));
        self.accessors.push(serde_json::json!({
            "bufferView": self.accessors.len(),
            "componentType": component,
            "type": (["SCALAR", "VEC2", "VEC3"][width - 1]),
            "count": length / (N * width),
        }));
        self.accessors.len() - 1
    }

    fn finish(self, primitive: &serde_json::Value) -> Vec<u8> {
        let mut doc = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": self.bin.len() }],
            "bufferViews": self.views,
            "accessors": self.accessors,
            "meshes": [{ "primitives": [primitive] }],
            "nodes": [{ "mesh": 0 }],
            "scenes": [{ "nodes": [0] }],
        })
        .to_string();
        while doc.len() % 4 != 0 {
            doc.push(' ');
        }
        let le = |n: usize| u32::try_from(n).expect("a small file").to_le_bytes();
        let total = 28 + doc.len() + self.bin.len();
        let head = [*b"glTF", le(2), le(total), le(doc.len()), *b"JSON"].concat();
        [head, doc.into_bytes(), le(self.bin.len()).to_vec(), b"BIN\0".to_vec(), self.bin].concat()
    }
}

#[test]
fn glb_import_accepts_indexed_and_nonindexed_triangle_strips() {
    const FLOAT: u32 = 5126;
    const UNSIGNED_SHORT: u32 = 5123;
    // The tips of an octahedron, and one strip over its eight faces. It starts with a repeated
    // tip, and turns at two others: 13 entries make 11 triangles, three of them without area.
    let tips = [[1.0f32, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];
    let strip = [0u16, 0, 2, 5, 1, 3, 1, 4, 2, 4, 0, 3, 5];
    // A colour and a place on the texture that follow from the position. Colours are linear in the
    // file and sRGB in the mesh.
    let color_at = |p: [f32; 3]| p.map(|c| 0.5 + 0.5 * c);
    let to_srgb = |c: f32| if c <= 0.003_130_8 { 12.92 * c } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    let texture_at = |[x, y, z]: [f32; 3]| [0.5 + 0.25 * x + 0.125 * z, 0.5 + 0.25 * y];

    let import = |points: &[[f32; 3]], order: Option<&[u16]>| {
        let bytes = |c: f32| c.to_le_bytes();
        let mut file = OnePrimitive::default();
        let mut primitive = serde_json::json!({ "mode": 5 });
        if let Some(order) = order {
            primitive["indices"] = file.add(UNSIGNED_SHORT, 1, order.iter().map(|i| i.to_le_bytes())).into();
        }
        primitive["attributes"] = serde_json::json!({
            "TEXCOORD_0": file.add(FLOAT, 2, points.iter().flat_map(|&p| texture_at(p)).map(bytes)),
            "COLOR_0": file.add(FLOAT, 3, points.iter().flat_map(|&p| color_at(p)).map(bytes)),
            "POSITION": file.add(FLOAT, 3, points.iter().flatten().copied().map(bytes)),
        });
        sculta_core::import::read_glb_bytes_with_opts(&file.finish(&primitive), Some(false)).expect("a triangle strip")
    };
    let spelled_out: Vec<[f32; 3]> = strip.iter().map(|&i| tips[usize::from(i)]).collect();
    for (how, mesh) in [("by index", import(&tips, Some(&strip))), ("spelled out", import(&spelled_out, None))] {
        let solid = MeshInvariants::compute(&mesh);
        assert!(solid.watertight && solid.consistent_winding, "{how}: {solid:?}");
        assert_eq!((solid.faces, mesh.verts.len()), (8, tips.len()), "{how}");
        // Two pyramids over a square of area 2, with height 1.
        assert!((solid.signed_volume - 4.0 / 3.0).abs() < 1e-9, "{how}: {}", solid.signed_volume);
        for face in &mesh.faces {
            assert_eq!((face.uvs.len(), face.colors.len()), (3, 3), "{how}");
            for ((&v, uv), color) in face.verts.iter().zip(&face.uvs).zip(&face.colors) {
                let p = mesh.verts[v].to_array().map(|c| c as f32);
                let [s, t] = texture_at(p);
                assert_eq!(*uv, [s, 1.0 - t], "{how}: the image is upside down in glTF");
                assert!(color.iter().zip(color_at(p).map(to_srgb)).all(|(got, want)| (got - want).abs() < 1e-6), "{how}: {color:?}");
            }
        }
    }
}

/// From an extension to the bytes of a file.
type Export = Box<dyn Fn(&str) -> Result<Vec<u8>, String>>;

/// Both ways to export bytes, by the word that their errors use for them.
fn exporters() -> [(&'static str, Export); 2] {
    let block = sculta_core::primitives::make_box(1.0, 2.0, 3.0, 1);
    let mut scene = Scene::new();
    scene.set_part("block", block.clone()).expect("a box");
    [
        ("export", Box::new(move |ext| sculta_core::export::export_mesh_bytes(&block, ext))),
        ("scene export", Box::new(move |ext| scene.export_scene_bytes(ext).map_err(|e| e.to_string()))),
    ]
}

/// The extensions between "(supported: " and ")" in an error, without their dots.
fn supported_in(error: &str) -> Vec<String> {
    let (_, list) = error.split_once("(supported: ").unwrap_or_else(|| panic!("no list in: {error}"));
    let (list, _) = list.split_once(')').expect("the end of the list");
    list.split(", ").map(|ext| ext.trim_start_matches('.').to_owned()).collect()
}

#[test]
fn every_extension_that_an_export_error_lists_can_be_written() {
    let common = [
        "glb", "gltf", "obj", "stl", "3mf", "ply", "off", "usda", "usdz", "dae", "amf", "x3d", "wrl", "vox", "dxf",
        "step", "stp",
    ];
    for ((kind, export), pictures) in exporters().into_iter().zip([&[][..], &["png", "svg"]]) {
        let listed = supported_in(&export("fbx").expect_err("no FBX writer"));
        for ext in common.iter().chain(pictures) {
            assert!(listed.iter().any(|l| l == ext), "{kind}: .{ext} is not in {listed:?}");
        }
        for ext in &listed {
            // In lower case, in capitals, and as a word.
            let word = format!("{}{}", ext[..1].to_uppercase(), &ext[1..]);
            for spelling in [ext.clone(), ext.to_uppercase(), word] {
                let file = export(&spelling).unwrap_or_else(|e| panic!("{kind} to {spelling}: {e}"));
                assert!(!file.is_empty(), "{kind} to {spelling}");
            }
        }
    }
}

#[test]
fn an_unsupported_extension_is_led_to_the_closest_supported_one() {
    // Relatives of a format, slips of one key, and names that are near to none. "stx" is as close
    // to STL as it is to STP.
    let routes = [
        ("fbx", Some("glb")),
        ("FBX", Some("glb")),
        (".fbx", Some("glb")),
        ("3ds", Some("glb")),
        ("usd", Some("usda")),
        ("vrml", Some("wrl")),
        ("stepp", Some("step")),
        ("glx", Some("glb")),
        ("ob", Some("obj")),
        ("stx", None),
        ("unrelated", None),
        ("", None),
    ];
    for (kind, export) in exporters() {
        for (ext, closest) in routes {
            let why = export(ext).expect_err("an unsupported extension");
            let plain = ext.trim_start_matches('.').to_lowercase();
            assert!(why.contains(&format!("unsupported {kind} extension '.{plain}'")), "{kind} to {ext:?}: {why}");
            let offered = why.split_once("Closest supported format is .").map(|(_, rest)| rest);
            match closest {
                Some(target) => assert!(offered.is_some_and(|o| o.starts_with(&format!("{target}."))), "{kind}: {why}"),
                None => assert_eq!(offered, None, "{kind} to {ext:?}: {why}"),
            }
            assert_eq!(why.contains("Blender"), plain == "fbx", "only FBX has a detour: {why}");
        }
    }
}

#[test]
fn a_refused_export_to_a_path_names_the_route_and_leaves_no_file() {
    let block = sculta_core::primitives::make_box(1.0, 2.0, 3.0, 1);
    let path = std::env::temp_dir().join(format!("sculta_refused_{}.fbx", std::process::id()));
    let by_mesh = sculta_core::export::export_mesh(&block, &path).expect_err("no FBX writer");
    let mut scene = Scene::new();
    scene.set_part("block", block).expect("a box");
    let by_scene = scene.export_scene_path(&path).expect_err("no FBX writer").to_string();
    for why in [&by_mesh, &by_scene] {
        assert!(why.contains("Closest supported format is .glb."), "{why}");
    }
    // Only an export to a path can go through Blender itself.
    assert_eq!(supported_in(&by_scene)[..3], ["glb", "gltf", "blend"]);
    assert!(!path.exists(), "a refused export left {}", path.display());
}

#[test]
fn issue_795_scale_invariant_selectors_and_uppercase_coord_axes() {
    use sculta_core::boolean::{boolean_op, BoolOp};
    use sculta_core::primitives::make_box;
    use sculta_core::selector::{EdgeSelector, FaceSelector};

    // 1. Sub-mm box in metres: max_z must select only the top face (1 quad), same as mm.
    let box_m = make_box(0.01, 0.01, 0.001, 1);
    let box_mm = make_box(10.0, 10.0, 1.0, 1);
    assert_eq!(FaceSelector::MaxZ.select(&box_m).len(), 1);
    assert_eq!(FaceSelector::MaxZ.select(&box_mm).len(), 1);
    assert_eq!(FaceSelector::MinZ.select(&box_m).len(), 1);

    // 2. Stepped L-solid with 0.25 mm ledge below top (2.25 mm total): top_rim must NOT sweep
    //    the lower ledge in metres, matching millimetres edge-for-edge.
    let mut base_mm = make_box(10.0, 10.0, 2.0, 1);
    base_mm.translate(Vec3::new(0.0, 0.0, 1.0));
    let mut step_mm = make_box(5.0, 10.0, 0.5, 2);
    step_mm.translate(Vec3::new(2.5, 0.0, 2.0));
    let stepped_mm = boolean_op(&base_mm, &step_mm, BoolOp::Union, None, 3).unwrap();

    let mut base_m = make_box(0.01, 0.01, 0.002, 1);
    base_m.translate(Vec3::new(0.0, 0.0, 0.001));
    let mut step_m = make_box(0.005, 0.01, 0.0005, 2);
    step_m.translate(Vec3::new(0.0025, 0.0, 0.002));
    let stepped_m = boolean_op(&base_m, &step_m, BoolOp::Union, None, 3).unwrap();

    let top_mm = EdgeSelector::TopRim.select(&stepped_mm);
    let top_m = EdgeSelector::TopRim.select(&stepped_m);
    assert_eq!(top_m.len(), top_mm.len(), "top_rim count should match m vs mm");
    assert_eq!(top_m.len(), 4, "only the 4 top-ledge rim edges should match");

    let bot_mm = EdgeSelector::BottomRim.select(&stepped_mm);
    let bot_m = EdgeSelector::BottomRim.select(&stepped_m);
    assert_eq!(bot_m.len(), bot_mm.len(), "bottom_rim count should match m vs mm");

    // 3. Uppercase coordinate selectors work both via parse_simple and direct CoordGt/CoordLt.
    let cube = make_box(2.0, 2.0, 2.0, 1);
    let x_lo = FaceSelector::parse_simple("x>0").unwrap().select(&cube);
    let x_hi = FaceSelector::parse_simple("X>0").unwrap().select(&cube);
    assert_eq!(x_hi, x_lo);
    assert_eq!(x_hi.len(), 1);
    let y_hi = FaceSelector::parse_simple("Y<0").unwrap().select(&cube);
    assert_eq!(y_hi, FaceSelector::parse_simple("y<0").unwrap().select(&cube));
    assert_eq!(
        FaceSelector::CoordGt { axis: 'X', val: 0.0 }.select(&cube),
        x_lo
    );
    assert_eq!(
        FaceSelector::CoordLt { axis: 'Y', val: 0.0 }.select(&cube),
        y_hi
    );
}

#[test]
fn issue_825_importers_share_single_imported_tag_allocation() {
    use sculta_core::export::export_mesh_bytes;
    use sculta_core::import::{import_mesh_bytes, read_stl_bytes};
    use sculta_core::primitives::make_box;

    let cube = make_box(2.0, 2.0, 2.0, 1);
    for ext in ["obj", "stl", "glb", "gltf", "3mf", "ply", "off", "dae", "amf", "x3d", "wrl", "usda"] {
        let bytes = export_mesh_bytes(&cube, ext).unwrap_or_else(|e| panic!("export {ext}: {e}"));
        let mesh = import_mesh_bytes(&bytes, ext).unwrap_or_else(|e| panic!("import {ext}: {e}"));
        assert!(mesh.faces.len() >= 6, "{ext}: expected multiple faces");
        let first_ptr = mesh.faces[0].tags[0].as_str().as_ptr();
        for (i, f) in mesh.faces.iter().enumerate() {
            assert_eq!(f.tags[0].as_str(), "imported", "{ext} face {i}");
            assert_eq!(
                f.tags[0].as_str().as_ptr(),
                first_ptr,
                "{ext} face {i} must share the same interned 'imported' tag allocation"
            );
        }
    }

    // Also verify ASCII STL branch shares one tag allocation across all facets.
    let ascii_stl = b"solid s\n\
        facet normal 0 0 1\n outer loop\n  vertex 0 0 0\n  vertex 1 0 0\n  vertex 0 1 0\n endloop\nendfacet\n\
        facet normal 0 0 1\n outer loop\n  vertex 1 0 0\n  vertex 1 1 0\n  vertex 0 1 0\n endloop\nendfacet\n\
        endsolid s\n";
    let mesh = read_stl_bytes(ascii_stl).expect("ascii stl");
    assert_eq!(mesh.faces.len(), 2);
    assert_eq!(
        mesh.faces[0].tags[0].as_str().as_ptr(),
        mesh.faces[1].tags[0].as_str().as_ptr()
    );
}

#[test]
fn issue_819_strict_rejects_inverted_outer_shell_but_allows_cavities() {
    use sculta_core::boolean::{boolean_op, has_inverted_outer_shell, BoolOp};
    use sculta_core::primitives::make_box;

    // 1. Two disjoint boxes where the second outer shell is inverted (net volume stays > 0).
    let mut big = make_box(4.0, 4.0, 4.0, 1);
    let mut small = make_box(1.0, 1.0, 1.0, 2);
    small.translate(Vec3::new(6.0, 0.0, 0.0));
    for f in &mut small.faces {
        f.verts.reverse();
    }
    big.append_mesh(&small);
    assert!(big.signed_volume() > 0.0);
    assert!(
        has_inverted_outer_shell(&big),
        "disjoint inverted shell must be flagged"
    );

    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let err = scene
        .set_part("bad", big)
        .expect_err("strict mode must reject inverted outer shell")
        .to_string();
    assert!(err.contains("inside-out"), "{err}");

    // 2. Legitimate internal cavity (negative-volume shell enclosed inside positive shell) is allowed.
    let outer = make_box(4.0, 4.0, 4.0, 1);
    let inner = make_box(2.0, 2.0, 2.0, 2);
    let hollow = boolean_op(&outer, &inner, BoolOp::Difference, None, 3).expect("hollow box");
    assert!(
        !has_inverted_outer_shell(&hollow),
        "enclosed cavity must not be mistaken for an inverted outer shell"
    );
    scene
        .set_part("hollow", hollow)
        .expect("strict mode accepts enclosed cavity");
}

#[test]
fn issue_799_inset_merges_coplanar_regions_on_boolean_and_bisected_faces() {
    use sculta_core::boolean::{boolean_op, BoolOp};
    use sculta_core::ops::inset_faces;
    use sculta_core::primitives::{make_box, make_cylinder};
    use sculta_core::remesh::bisect_mesh;
    use sculta_core::selector::FaceSelector;

    // 1. Box with through-hole: top face is boolean-triangulated into 36 triangles around the bore.
    let base = boolean_op(
        &make_box(2.0, 2.0, 1.0, 1),
        &make_cylinder(0.3, 2.0, 32, 2),
        BoolOp::Difference,
        None,
        3,
    )
    .expect("box cut cyl");
    let top_sel = FaceSelector::parse_simple("top").unwrap();
    assert_eq!(top_sel.select(&base).len(), 36);

    for (amount, depth, expected_vol) in [
        (0.05, -0.05, 3.545),
        (0.005, -0.05, 3.534),
        (0.05, 0.0, 3.719),
    ] {
        let res = inset_faces(&base, &top_sel, amount, depth, 4).expect("merged inset");
        let inv = MeshInvariants::compute(&res);
        assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0);
        assert_eq!(inv.genus, 1);
        assert!(
            (inv.volume - expected_vol).abs() < 0.01,
            "amount={amount} depth={depth}: got vol={}",
            inv.volume
        );
        let rim_count = res
            .faces
            .iter()
            .filter(|f| f.tags.iter().any(|t| t == "rim"))
            .count();
        assert_eq!(
            rim_count, 36,
            "merged outer square (4) + 32-gon bore (32) = 36 rim faces, not 36*3=108 per-triangle rims"
        );
    }

    // Oversized inset that makes the hole border hit the outer border must fail cleanly.
    let err = inset_faces(&base, &top_sel, 0.9, -0.05, 4).unwrap_err();
    assert!(err.contains("offset hole reaches outer border"), "{err}");

    // 2. Bisected box: top face is split into multiple coplanar triangles.
    let half = bisect_mesh(
        &make_box(2.0, 2.0, 1.0, 1),
        Vec3::new(1.0, 0.0, 0.0),
        0.0,
        false,
        2,
    )
    .expect("bisect");
    assert!(top_sel.select(&half).len() > 1, "bisect splits top face");
    let half_inset = inset_faces(&half, &top_sel, 0.05, -0.05, 3).expect("bisected inset");
    let inv = MeshInvariants::compute(&half_inset);
    assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0);
    assert!((inv.volume - 1.907).abs() < 0.01, "got vol={}", inv.volume);
    let rim_count = half_inset
        .faces
        .iter()
        .filter(|f| f.tags.iter().any(|t| t == "rim"))
        .count();
    let inner_count = half_inset
        .faces
        .iter()
        .filter(|f| f.tags.iter().any(|t| t == "inner"))
        .count();
    assert_eq!(rim_count, 4);
    assert_eq!(inner_count, 1);

    // 3. Concave L-shaped boolean-triangulated top face.
    let mut notch = make_box(1.0, 1.0, 2.0, 2);
    notch.translate(Vec3::new(0.5, 0.5, 0.0));
    let l_plate = boolean_op(&make_box(2.0, 2.0, 1.0, 1), &notch, BoolOp::Difference, None, 3)
        .expect("L-plate");
    let l_inset = inset_faces(&l_plate, &top_sel, 0.05, -0.05, 4).expect("concave L inset");
    let l_inv = MeshInvariants::compute(&l_inset);
    assert!(l_inv.watertight && l_inv.non_manifold_edges == 0 && l_inv.boundary_edges == 0);
    let l_rims = l_inset
        .faces
        .iter()
        .filter(|f| f.tags.iter().any(|t| t == "rim"))
        .count();
    assert_eq!(l_rims, 6);
}

/// Two triangles that share the edge from `(0, 0, 0)` to `(3, 1, 0)`, folded along it by `fold`
/// radians, behind a third triangle that touches neither.
fn hinge(fold: f64) -> PolyMesh {
    let (pin, side) = (Vec3::new(3.0, 1.0, 0.0), Vec3::new(-1.0, 3.0, 0.0).normalized());
    let mut m = PolyMesh::new();
    m.verts = vec![
        Vec3::new(9.0, 0.0, 0.0),
        Vec3::new(9.0, 1.0, 0.0),
        Vec3::new(8.0, 0.0, 0.0),
        Vec3::ZERO,
        pin,
        pin * 0.5 - side,
        pin * 0.5 + side * fold.cos() + Vec3::Z * fold.sin(),
    ];
    for corners in [[0, 1, 2], [5, 4, 3], [6, 3, 4]] {
        m.add_face(corners.to_vec(), 1, None);
    }
    m
}

#[test]
fn planar_triangle_joins_pair_the_two_sides_of_a_flat_hinge() {
    let flat = hinge(0.0);
    let joins = flat.planar_triangle_joins(&[0, 1, 2], 0.01).expect("three triangles");
    let [join] = joins[..] else { panic!("one pair expected: {joins:?}") };
    assert_eq!(join.faces, [1, 2]);
    // Each corner of the quad is named twice: as a vertex, and as a corner of one of the faces.
    assert_eq!(join.corners.map(|(face, corner)| flat.faces[face].verts[corner]), join.verts);
    let quad = join.verts.map(|v| flat.verts[v]);
    for i in 0..4 {
        let (at, next, after) = (quad[i], quad[(i + 1) % 4], quad[(i + 2) % 4]);
        assert!((next - at).cross(after - next).z > 0.0, "not convex and counter-clockwise: {quad:?}");
    }
    // Half the product of the diagonals: the hinge, and the two tips at distance 1 from it.
    let area = 0.5 * (quad[2] - quad[0]).cross(quad[3] - quad[1]).z;
    assert!((area - 10f64.sqrt()).abs() < 1e-12, "area {area}");
}

#[test]
fn planar_triangle_joins_need_a_fold_below_the_limit_and_equal_attributes() {
    let joined = |m: &PolyMesh, limit: f64| match m.planar_triangle_joins(&[2, 1], limit) {
        Ok(joins) => !joins.is_empty(),
        Err(e) => panic!("limit {limit}: {e}"),
    };
    for fold in [0.0, 0.03, 0.4, 1.2] {
        for m in [hinge(fold), hinge(-fold)] {
            assert!(joined(&m, fold + 1e-3), "a fold of {fold} is below the limit");
            assert!(!joined(&m, (fold - 1e-3).max(0.0)), "a fold of {fold} is not");
        }
    }

    // UVs projected from above agree on the hinge. Then one thing at a time is spoiled on face 2,
    // whose corners 1 and 2 lie on the hinge.
    let mut mapped = hinge(0.0);
    let from_above: Vec<[f32; 2]> = mapped.verts.iter().map(|p| [p.x as f32 / 9.0, p.y as f32 / 9.0]).collect();
    for face in &mut mapped.faces {
        face.uvs = face.verts.iter().map(|&v| from_above[v]).collect();
    }
    let spoiled = |change: &dyn Fn(&mut sculta_core::mesh::Face)| {
        let mut m = mapped.clone();
        change(&mut m.faces[2]);
        joined(&m, 0.01)
    };
    assert!(spoiled(&|_| ()), "the UVs agree on the hinge");
    assert!(spoiled(&|f| f.uvs[0][0] += 0.5), "the tip is not on the hinge");
    for end in [1, 2] {
        assert!(!spoiled(&|f| f.uvs[end][1] += 0.125), "a UV seam at corner {end}");
    }
    assert!(!spoiled(&|f| f.uvs.clear()), "UVs on one face only");
    assert!(!spoiled(&|f| f.mat_id = 3), "two materials");

    let flat = hinge(0.0);
    for limit in [-1e-3, f64::NAN, f64::INFINITY] {
        assert!(flat.planar_triangle_joins(&[1, 2], limit).is_err(), "limit {limit}");
    }
    assert!(flat.planar_triangle_joins(&[1, 3], 0.01).is_err(), "face 3 does not exist");
}

#[test]
fn issue_818_invariants_tri_fast_path_matches_general_path() {
    use sculta_core::primitives::make_box;

    // Adding a disjoint valid quad cube forces the general path while shifting counts by exact constants.
    let assert_matches_general = |tri_mesh: &PolyMesh, label: &str| {
        let inv_tri = MeshInvariants::compute(tri_mesh);
        let mut with_quad = tri_mesh.clone();
        let mut qbox = make_box(1.0, 1.0, 1.0, 99);
        qbox.translate(Vec3::new(1000.0, 1000.0, 1000.0));
        with_quad.append_mesh(&qbox);
        let inv_gen = MeshInvariants::compute(&with_quad);
        assert_eq!(inv_tri.edges + 12, inv_gen.edges, "{label}: edges");
        assert_eq!(inv_tri.boundary_edges, inv_gen.boundary_edges, "{label}: boundary");
        assert_eq!(inv_tri.non_manifold_edges, inv_gen.non_manifold_edges, "{label}: nm_edges");
        assert_eq!(inv_tri.non_manifold_verts, inv_gen.non_manifold_verts, "{label}: nm_verts");
        assert_eq!(inv_tri.consistent_winding, inv_gen.consistent_winding, "{label}: cw");
        assert_eq!(inv_tri.components + 1, inv_gen.components, "{label}: components");
        assert_eq!(inv_tri.watertight, inv_gen.watertight, "{label}: watertight");
    };

    // 1. Closed triangulated box.
    let mut closed = PolyMesh::new();
    add_tet(&mut closed, Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z);
    assert_matches_general(&closed, "closed_tet");

    // 2. Open mesh (missing one face -> 3 boundary edges).
    let mut open = closed.clone();
    open.faces.pop();
    assert_matches_general(&open, "open_tet");

    // 3. Pinched vertex (two tets sharing one corner).
    let mut pinched = closed.clone();
    add_tet(
        &mut pinched,
        Vec3::ZERO,
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(0.0, -1.0, 0.0),
        Vec3::new(0.0, 0.0, -1.0),
    );
    pinched.weld_and_clean(1e-9);
    let p_inv = MeshInvariants::compute(&pinched);
    assert_eq!(p_inv.non_manifold_verts, 1);
    assert_eq!(p_inv.boundary_edges, 0);
    assert_eq!(p_inv.non_manifold_edges, 0);
    assert!(p_inv.consistent_winding);
    assert!(!p_inv.watertight);
    assert_matches_general(&pinched, "pinched_tets");

    // 4. Non-manifold edge (3 triangles sharing one edge).
    let mut fin = closed.clone();
    let v_extra = fin.add_vert(Vec3::new(0.5, 0.5, -1.0));
    fin.add_face(vec![0, 1, v_extra], 0, None);
    assert_matches_general(&fin, "nm_edge_fin");

    // 5. Flipped face winding on closed shell.
    let mut flipped = closed.clone();
    flipped.faces[0].verts.reverse();
    assert_matches_general(&flipped, "flipped_tet");
}

#[test]
fn issue_829_pinched_vertex_skips_bad_edge_diagnosis_with_identical_message() {
    let mut pinched = PolyMesh::new();
    add_tet(&mut pinched, Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z);
    add_tet(
        &mut pinched,
        Vec3::ZERO,
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(0.0, -1.0, 0.0),
        Vec3::new(0.0, 0.0, -1.0),
    );
    pinched.weld_and_clean(1e-9);

    let mut strict_scene = Scene::new();
    strict_scene.strict_manifold = true;
    let err = strict_scene.set_part("p", pinched.clone()).unwrap_err().to_string();
    assert!(err.contains("NMV=1") && err.contains("B=0") && err.contains("NM=0"), "{err}");
    assert!(!err.contains("bad edge"), "pinched vertex has no bad edges: {err}");

    let mut loose = Scene::new();
    loose.set_part("p", pinched).unwrap();
    let obs = loose.observe(0.0, None);
    assert!(!obs.ok);
    let w = obs.warnings.join(" | ");
    assert!(w.contains("invalid solid") && !w.contains("bad edge"), "{w}");
}

#[test]
fn issue_828_817_823_self_intersection_predicates_and_bvh_self_walk_agree() {
    use sculta_core::boolean::{
        check_self_intersections_with_witness, face_pairs_self_intersect, SELF_INTERSECTION_BUDGET,
    };
    use sculta_core::primitives::make_box;

    // Quad box + triangulated box: clean in both full check and all-pairs check.
    let qbox = make_box(2.0, 2.0, 2.0, 1);
    let mut tbox = PolyMesh::new();
    for &v in &qbox.verts {
        tbox.add_vert(v);
    }
    for fi in 0..qbox.faces.len() {
        for tri in qbox.triangulate_face(fi) {
            tbox.add_face(tri.to_vec(), 0, None);
        }
    }
    for (label, m) in [("quad_box", &qbox), ("tri_box", &tbox)] {
        assert_eq!(check_self_intersections_with_witness(m, SELF_INTERSECTION_BUDGET).0, OverlapCheck::Clear, "{label}");
        let all_pairs: Vec<(usize, usize)> = (0..m.faces.len())
            .flat_map(|i| ((i + 1)..m.faces.len()).map(move |j| (i, j)))
            .collect();
        assert!(!face_pairs_self_intersect(m, &all_pairs), "{label}");
    }

    // Two overlapping boxes in one mesh: both full check and listed pairs detect crossing.
    let mut crossing = make_box(2.0, 2.0, 2.0, 1);
    let mut other = make_box(2.0, 2.0, 2.0, 2);
    other.translate(Vec3::new(0.5, 0.5, 0.5));
    let split = crossing.faces.len();
    crossing.append_mesh(&other);
    assert_eq!(
        check_self_intersections_with_witness(&crossing, SELF_INTERSECTION_BUDGET).0,
        OverlapCheck::Overlap
    );
    let cross_pairs: Vec<(usize, usize)> = (0..split)
        .flat_map(|i| (split..crossing.faces.len()).map(move |j| (i, j)))
        .collect();
    assert!(face_pairs_self_intersect(&crossing, &cross_pairs));
    let rev_pairs: Vec<(usize, usize)> = cross_pairs.iter().map(|&(a, b)| (b, a)).collect();
    assert!(face_pairs_self_intersect(&crossing, &rev_pairs));

    // Invalid, self, and out-of-range pairs report false without panicking.
    assert!(!face_pairs_self_intersect(&crossing, &[(0, 0), (999, 0), (0, 999)]));

    // Subdivided clean mesh (~6k tris) clears cleanly through the zero-Tri-copy BVH self-walk.
    let dense = sculta_core::ops::subsurf_catmull_clark(&qbox, 4, 2);
    let (ov, wit) = check_self_intersections_with_witness(&dense, SELF_INTERSECTION_BUDGET);
    assert_eq!(ov, OverlapCheck::Clear);
    assert!(wit.is_none());
}

#[test]
fn issue_826_827_stl_binary_and_ascii_fast_paths_preserve_weld_and_errors() {
    use sculta_core::export::write_stl_binary_bytes;
    use sculta_core::import::read_stl_bytes;
    use sculta_core::primitives::make_box;

    // 1. Binary STL roundtrip preserves exact vertex count and watertightness.
    let cube = make_box(2.0, 2.0, 2.0, 1);
    let bin = write_stl_binary_bytes(&cube).expect("write binary STL");
    let loaded = read_stl_bytes(&bin).expect("binary STL");
    let inv = MeshInvariants::compute(&loaded);
    assert!(inv.watertight && inv.verts == 8 && inv.faces == 12, "{inv:?}");

    // Binary STL with -0.0 and +0.0 welds them to the same vertex.
    let mut neg_zero_bin = vec![0u8; 84 + 50];
    neg_zero_bin[80..84].copy_from_slice(&1u32.to_le_bytes());
    let put_v = |buf: &mut [u8], off: usize, v: [f32; 3]| {
        for (i, c) in v.into_iter().enumerate() {
            buf[off + i * 4..off + i * 4 + 4].copy_from_slice(&c.to_le_bytes());
        }
    };
    put_v(&mut neg_zero_bin, 84 + 12, [-0.0, 0.0, 0.0]);
    put_v(&mut neg_zero_bin, 84 + 24, [1.0, 0.0, 0.0]);
    put_v(&mut neg_zero_bin, 84 + 36, [0.0, 1.0, 0.0]);
    let m0 = read_stl_bytes(&neg_zero_bin).expect("-0.0 binary STL");
    assert_eq!(m0.verts.len(), 3);

    // 2. ASCII STL edge cases: CRLF, tabs, mixed case, Unicode whitespace, vertical tab, no trailing newline.
    let ascii = "SOLID s\r\n\
        \tFaCeT normal 0 0 1\r\n\
        \t  OUTER loop\r\n\
        \t    VERTEX\t0\u{00A0}0\t0\r\n\
        \x0b   vertex 1 0 0\r\n\
        \t    vertex 0 1 0\r\n\
        \t  ENDLOOP\r\n\
        \tEndFacet\r\n\
        facet normal 0 0 1\n\
          outer loop\n\
            vertex 1 0 0\n\
            vertex 1 1 0\n\
            vertex 0 1 0\n\
          endloop\n\
        endfacet\n\
        endsolid s";
    let ma = read_stl_bytes(ascii.as_bytes()).expect("exotic ASCII STL");
    assert_eq!(ma.verts.len(), 4);
    assert_eq!(ma.faces.len(), 2);

    // Error paths stay intact.
    assert!(read_stl_bytes(b"solid s\nvertex 0 0 0\nendsolid\n").is_err());
    assert!(read_stl_bytes(b"solid s\nfacet normal 0 0 1\nvertex 0 0 0\nendsolid\n").is_err());
    assert!(read_stl_bytes(b"solid s\nfacet normal 0 0 1\nvertex NaN 0 0\nvertex 1 0 0\nvertex 0 1 0\nendfacet\nendsolid\n").is_err());
    assert!(read_stl_bytes(&[0xff, 0xfe, 0xfd]).is_err());
}

#[test]
fn issue_820_indexed_triangles_export_and_glb_roundtrip() {
    use sculta_core::export::{
        export_indexed_triangles, write_glb_bytes, write_indexed_triangles_bytes,
    };
    use sculta_core::import::read_glb_bytes;
    use sculta_core::primitives::make_box;

    let mut cube = make_box(2.0, 2.0, 2.0, 1);
    cube.translate(Vec3::new(1.0e7, 0.0, 0.0));

    let idx = export_indexed_triangles(&cube);
    assert_eq!(idx.positions.len(), cube.verts.len() * 3);
    assert_eq!(idx.indices.len(), 12 * 3);

    // Packed exact-size buffer with f64-to-display centering keeps sub-unit precision at 1e7.
    let bb = cube.aabb();
    let center = bb.center();
    let buf = write_indexed_triangles_bytes(&cube, |p| p - center).expect("packed indexed tris");
    assert_eq!(buf.len(), 8 + cube.verts.len() * 12 + 12 * 12);
    let nv = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
    let ni = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
    assert_eq!((nv, ni), (8, 36));
    let x0 = f32::from_le_bytes(buf[8..12].try_into().unwrap());
    assert!((x0.abs() - 1.0).abs() < 1e-6, "centered x={x0}");

    // GLB roundtrip with right-sized GroupBuilder stays intact.
    let glb = write_glb_bytes(&make_box(2.0, 2.0, 2.0, 1), true).expect("glb");
    let reloaded = read_glb_bytes(&glb).expect("reload glb");
    let inv = MeshInvariants::compute(&reloaded);
    assert!(inv.watertight && (inv.volume - 8.0).abs() < 1e-4, "{inv:?}");
}

#[test]
fn shelling_gears_with_narrow_tooth_necks_keeps_a_solid() {
    use sculta_core::ops::shell_solid;
    // Gears, and walls for which the inward offset of a tooth pinches off at its neck.
    let gears = [(20, 0.3, 0.074..=0.088), (8, 0.5, 0.089..=0.097), (12, 0.5, 0.095..=0.103)];
    for (teeth, height, necks) in gears {
        let gear = sculta_core::primitives::make_gear(teeth, 0.1, height, 20.0, 0.0, 1).expect("gear");
        let solid_gear = MeshInvariants::compute(&gear).volume;
        let (from, to) = necks.into_inner();
        let material = |open_top: bool| -> Vec<f64> {
            let walls = (0..=6).map(|i| from + (to - from) * f64::from(i) / 6.0);
            walls
                .map(|wall| {
                    let what = format!("{teeth} teeth, wall {wall:.4}, open top: {open_top}");
                    let hollow = shell_solid(&gear, wall, open_top, 2).unwrap_or_else(|e| panic!("{what}: {e}"));
                    let seen = MeshInvariants::compute(&hollow);
                    let defects = (seen.boundary_edges, seen.non_manifold_edges);
                    assert!(seen.watertight && seen.consistent_winding && defects == (0, 0), "{what}: {seen:?}");
                    seen.volume
                })
                .collect()
        };
        let (cup, closed) = (material(true), material(false));
        for volume in cup.iter().chain(&closed) {
            assert!(*volume > 0.0 && *volume < solid_gear, "{teeth} teeth: {volume} of {solid_gear}");
        }
        assert!(cup.is_sorted(), "{teeth} teeth: a thicker wall has less material: {cup:?}");
    }
}

#[test]
fn issue_763_many_vertex_360pt_knob_boolean_exact_without_shift() {
    use sculta_core::boolean::{boolean_op, with_tool_nudge_report, BoolOp};
    use sculta_core::curves::make_extrude_2d_with_holes;
    use sculta_core::primitives::make_box;

    let mut plate = make_box(30.0, 30.0, 3.0, 1);
    plate.translate(Vec3::new(0.0, 0.0, 1.5));

    for shift in [0usize, 1, 72] {
        let pts: Vec<(f64, f64)> = (0..360)
            .map(|i| {
                let k = ((i + shift) % 360) as f64;
                let r = 8.0 + 0.3 * (k * 0.087266463).sin();
                (r * (k * 0.017453293).cos(), r * (k * 0.017453293).sin())
            })
            .collect();
        let knob = make_extrude_2d_with_holes(&pts, &[], 2.5, 4.5, 2).expect("knob");
        let (res, nudges) =
            with_tool_nudge_report(|| boolean_op(&plate, &knob, BoolOp::Union, None, 3))
                .expect("360-pt union");
        assert!(nudges.is_empty(), "shift={shift} used tool nudge: {nudges:?}");
        let inv = MeshInvariants::compute(&res);
        assert!(
            inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0 && inv.genus == 0,
            "shift={shift}: {inv:?}"
        );
        assert!((inv.volume - 3001.789).abs() < 0.05, "shift={shift} vol={}", inv.volume);
    }

    // Cut through-hole with 240-pt lobed outline also succeeds cleanly without shift.
    let pts240: Vec<(f64, f64)> = (0..240)
        .map(|i| {
            let a = (i as f64) * std::f64::consts::TAU / 240.0;
            let r = 8.0 + 0.3 * (5.0 * a).sin();
            (r * a.cos(), r * a.sin())
        })
        .collect();
    let cutter = make_extrude_2d_with_holes(&pts240, &[], -0.5, 3.5, 4).expect("cutter");
    let (cut_res, nudges) =
        with_tool_nudge_report(|| boolean_op(&plate, &cutter, BoolOp::Difference, None, 5))
            .expect("240-pt cut");
    assert!(nudges.is_empty(), "240-pt cut nudged: {nudges:?}");
    let cut_inv = MeshInvariants::compute(&cut_res);
    assert!(cut_inv.watertight && cut_inv.genus == 1, "{cut_inv:?}");
}

#[test]
fn issue_788_symmetric_bevel_miter_creases_and_2x_ssaa() {
    use sculta_core::ops::bevel_edges;
    use sculta_core::primitives::make_box;
    use sculta_core::render::{render_view_png_with_options, PreviewOptions};
    use sculta_core::selector::EdgeSelector;

    let b = make_box(200.0, 140.0, 200.0, 1);
    let b1 = bevel_edges(&b, &EdgeSelector::Vertical, 24.0, 1, 2).expect("vertical bevel");
    let m = bevel_edges(&b1, &EdgeSelector::TopRim, 12.0, 1, 3).expect("top_rim bevel");

    // Default planar crease threshold (25 deg) captures all 8 symmetric 31.4 deg miter edges,
    // matching explicit crease_angle_deg = Some(25.0) byte-for-byte.
    let def_png =
        render_view_png_with_options(&m, 256, "iso", PreviewOptions::default()).expect("iso");
    let explicit_25 = render_view_png_with_options(
        &m,
        256,
        "iso",
        PreviewOptions {
            crease_angle_deg: Some(25.0),
            ..Default::default()
        },
    )
    .expect("iso 25");
    assert_eq!(def_png, explicit_25, "default should draw all 31.4 deg planar bevel miters");

    let suppressed_40 = render_view_png_with_options(
        &m,
        256,
        "iso",
        PreviewOptions {
            crease_angle_deg: Some(40.0),
            ..Default::default()
        },
    )
    .expect("iso 40");
    assert_ne!(def_png, suppressed_40, "31.4 deg miter edges must visibly render at default");

    // Opt-in 2x SSAA produces a valid PNG of the same 256x256 dimensions and softens jagged edges.
    let aa_png = render_view_png_with_options(
        &m,
        256,
        "iso",
        PreviewOptions {
            aa: true,
            ..Default::default()
        },
    )
    .expect("iso aa");
    assert_eq!(&aa_png[..8], b"\x89PNG\r\n\x1a\n");
    let w = u32::from_be_bytes(aa_png[16..20].try_into().unwrap());
    let h = u32::from_be_bytes(aa_png[20..24].try_into().unwrap());
    assert_eq!((w, h), (256, 256));
    assert_ne!(def_png, aa_png, "2x SSAA must produce antialiased output distinct from 1x");
}

#[test]
fn issue_146_svg_blueprint_hlr_and_adaptive_vol() {
    use sculta_core::primitives::make_box;
    use sculta_core::render::render_blueprint_svg_string;

    // 1. Isometric panel removes the 3 hidden back edges of a box (9 visible edges, not 12).
    let cube = make_box(2.0, 2.0, 2.0, 1);
    let svg = render_blueprint_svg_string(&cube, "cube").expect("svg");
    let iso_start = svg.find("ISOMETRIC 3/4").expect("iso panel");
    let iso_end = svg[iso_start..].find("</g>").expect("iso group end") + iso_start;
    let iso_section = &svg[iso_start..iso_end];
    let iso_lines = iso_section.matches("<line ").count();
    assert_eq!(
        iso_lines, 9,
        "isometric HLR of a cube should show 9 visible edges (hiding 3 back edges), got {iso_lines}"
    );
    assert!(
        !iso_section.contains("stroke-dasharray"),
        "isometric panel should hide occluded edges rather than drawing wireframe"
    );

    // 2. Tiny mm-scale box in metres prints scientific volume instead of 0.0000.
    let tiny = make_box(0.01, 0.01, 0.01, 1);
    let tiny_svg = render_blueprint_svg_string(&tiny, "tiny").expect("tiny svg");
    assert!(
        tiny_svg.contains("VOL:  1.000e-6 m^3"),
        "expected scientific volume in SVG title block, got: {}",
        &tiny_svg[tiny_svg.find("VOL:").unwrap_or(0)..]
    );
}

#[test]
fn issue_845_obj_import_handles_cr_only_records() {
    use sculta_core::import::{read_obj_bytes, read_obj_bytes_with_opts, read_obj_parts};

    // One quad, with each of the three record endings that OBJ files use.
    for eol in ["\n", "\r\n", "\r"] {
        let mut obj = ["v 0 0 0.5", "v 2.5 0 0.5", "v 2.5 1.5 0.5", "v 0 1.5 0.5", "f 1 2 3 4"]
            .join(eol);
        obj.push_str(eol);
        let mesh = read_obj_bytes(obj.as_bytes()).unwrap_or_else(|e| panic!("eol={eol:?}: {e}"));
        assert_eq!(mesh.verts.len(), 4, "eol={eol:?}");
        assert_eq!(mesh.faces.len(), 1, "eol={eol:?}");

        let parts = read_obj_parts(obj.as_bytes()).unwrap_or_else(|e| panic!("parts eol={eol:?}: {e}"));
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].1.faces.len(), 1);
    }

    // CR-only `# up: Y` directive is also detected properly.
    let cr_yup = "# up: Y\rv 0 0 0\rv 1 0 0\rv 0 3 0\rf 1 2 3\r";
    let m = read_obj_bytes_with_opts(cr_yup.as_bytes(), None).expect("cr-only yup header");
    assert!((m.aabb().size().z - 3.0).abs() < 1e-6);
}

#[test]
fn issue_838_839_bevel_all_skips_flat_diagonals_and_rim_warns_skipped_holes() {
    use sculta_core::curves::make_extrude_2d_with_holes;
    use sculta_core::ops::bevel_edges_with_warning;
    use sculta_core::selector::EdgeSelector;

    // A 3 x 1.25 plate, 0.2 thick, with one 0.75 x 0.5 hole wound against the outline.
    let outline = [(0.0, 0.0), (3.0, 0.0), (3.0, 1.25), (0.0, 1.25)];
    let hole = vec![(0.5, 0.375), (0.5, 0.875), (1.25, 0.875), (1.25, 0.375)];
    let plate = make_extrude_2d_with_holes(&outline, &[hole], 0.0, 0.2, 1).expect("plate");
    // Each rim edge loses a triangle of w^2 / 2 per unit length, on the top and on the bottom:
    // w^2 * (outline perimeter + hole perimeter) = 0.02^2 * (8.5 + 2.5).
    let removed = 0.02 * 0.02 * (8.5 + 2.5);
    let orig_vol = MeshInvariants::compute(&plate).volume;

    // #838: EdgeSelector::All and Horizontal skip coplanar (<2 deg) triangulation diagonals,
    // so bevel(all) matches bevel(sharp) on a holed plate.
    let (bev_all, _) = bevel_edges_with_warning(&plate, &EdgeSelector::All, 0.02, 1, 2).expect("all");
    let (bev_sharp, _) =
        bevel_edges_with_warning(&plate, &EdgeSelector::Sharp { min_deg: 35.0 }, 0.02, 1, 2)
            .expect("sharp");
    let inv_all = MeshInvariants::compute(&bev_all);
    let inv_sharp = MeshInvariants::compute(&bev_sharp);
    assert!(inv_all.watertight && inv_all.non_manifold_edges == 0);
    assert_eq!(inv_all.verts, inv_sharp.verts);
    assert_eq!(inv_all.faces, inv_sharp.faces);
    assert!((inv_all.volume - inv_sharp.volume).abs() < 1e-9);
    assert!(((orig_vol - inv_all.volume) - removed).abs() < 1e-4);

    let (bev_h, _) =
        bevel_edges_with_warning(&plate, &EdgeSelector::Horizontal, 0.02, 1, 3).expect("horiz");
    let inv_h = MeshInvariants::compute(&bev_h);
    assert!(inv_h.watertight);
    assert!(((orig_vol - inv_h.volume) - removed).abs() < 1e-4);

    // #839: top_rim / bottom_rim / outer_rim report a helpful warning when skipping hole rims.
    for (sel, expected_sel, expected_hint) in [
        (EdgeSelector::TopRim, "top_rim", "between(top, sides)"),
        (EdgeSelector::BottomRim, "bottom_rim", "between(bottom, sides)"),
        (EdgeSelector::OuterRim, "outer_rim", "between(top, sides)"),
    ] {
        let (m, warn) = bevel_edges_with_warning(&plate, &sel, 0.02, 1, 4).expect("rim bevel");
        assert!(MeshInvariants::compute(&m).watertight);
        let msg = warn.expect("expected skipped-hole warning");
        assert!(
            msg.contains(expected_sel) && msg.contains("skipped 1 hole rim") && msg.contains(expected_hint),
            "unexpected warning: {msg}"
        );
    }
}

#[test]
fn extrusion_holes_must_be_inside_and_apart() {
    use sculta_core::curves::make_extrude_2d_with_holes;

    let square = |x: f64, y: f64, side: f64| {
        vec![(x, y), (x + side, y), (x + side, y + side), (x, y + side)]
    };
    let outline = square(0.0, 0.0, 4.0);
    for (case, holes, phrase) in [
        ("outside", vec![square(5.0, 1.0, 1.0)], "hole 0 must lie strictly inside"),
        ("touching", vec![square(3.0, 1.0, 1.0)], "hole 0 must lie strictly inside"),
        ("crossing", vec![square(3.5, 1.0, 1.0)], "hole 0 must lie strictly inside"),
        (
            "overlapping",
            vec![square(1.0, 1.0, 1.0), square(1.5, 1.5, 1.0)],
            "holes 0 and 1 overlap",
        ),
        (
            "side by side",
            vec![square(1.0, 1.0, 1.0), square(2.0, 1.0, 1.0)],
            "holes 0 and 1 overlap",
        ),
        ("nested", vec![square(1.0, 1.0, 2.0), square(1.5, 1.5, 0.5)], "holes 0 and 1 overlap"),
    ] {
        let err = make_extrude_2d_with_holes(&outline, &holes, 0.0, 1.0, 1).expect_err(case);
        assert!(err.contains(phrase), "{case}: {err}");
    }

    let holes = [square(0.5, 0.5, 1.0), square(2.5, 2.0, 1.0)];
    let plate = make_extrude_2d_with_holes(&outline, &holes, 0.0, 1.0, 1).expect("two holes");
    let inv = MeshInvariants::compute(&plate);
    assert!(inv.watertight, "{inv:?}");
    assert!((inv.volume - (16.0 - 2.0)).abs() < 1e-6, "{}", inv.volume);
}

#[test]
fn issue_850_facets_mitred_roof_winding_check_and_tags() {
    use sculta_core::invariants::MeshInvariants;
    use sculta_core::primitives::make_facets;

    // Two roof planes over x = -2.4..2.4 that meet in a level ridge at x = 0, 0.7 above the eaves.
    const RUN: f64 = 2.4;
    const RISE: f64 = 0.7;
    const THICKNESS: f64 = 0.18;
    let ridge_height = 2.0 + RISE;
    let pts = vec![
        Vec3::new(-RUN, 0.0, 2.0),
        Vec3::new(-RUN, 5.5, 2.0),
        Vec3::new(0.0, 0.0, ridge_height),
        Vec3::new(0.0, 5.5, ridge_height),
        Vec3::new(RUN, 0.0, 2.0),
        Vec3::new(RUN, 5.5, 2.0),
    ];
    let faces = vec![vec![0, 2, 3, 1], vec![2, 4, 5, 3]];
    let tags = vec!["west".to_string(), "east".to_string()];

    let roof = make_facets(&pts, &faces, Some(THICKNESS), 0.0, Some(&tags), 1).expect("roof");
    let inv = MeshInvariants::compute(&roof);
    assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0);
    assert_eq!(inv.genus, 0);

    // On the mitre, half the thickness measured along the vertical is t/2 / cos(slope).
    let expected_dz = THICKNESS / 2.0 * RUN.hypot(RISE) / RUN;
    let ridge_z: Vec<f64> = roof
        .verts
        .iter()
        .filter(|v| v.x.abs() < 1e-6 && v.y.abs() < 1e-6)
        .map(|v| v.z)
        .collect();
    assert_eq!(ridge_z.len(), 2, "ridge_z={ridge_z:?}");
    let z_lo = ridge_z[0].min(ridge_z[1]);
    let z_hi = ridge_z[0].max(ridge_z[1]);
    assert!((z_hi - (ridge_height + expected_dz)).abs() < 1e-9, "z_hi={z_hi}");
    assert!((z_lo - (ridge_height - expected_dz)).abs() < 1e-9, "z_lo={z_lo}");

    assert_eq!(
        roof.faces.iter().filter(|f| f.has_tag("west")).count(),
        2
    );
    assert_eq!(
        roof.faces.iter().filter(|f| f.has_tag("east")).count(),
        2
    );

    // Reversed winding on face 1 must error naming both faces.
    let bad_faces = vec![vec![0, 2, 3, 1], vec![3, 5, 4, 2]];
    let err = make_facets(&pts, &bad_faces, Some(THICKNESS), 0.0, None, 2).unwrap_err();
    assert!(
        err.contains("face 1") && err.contains("face 0"),
        "expected winding error naming faces, got: {err}"
    );

    // Open surface without thickness must error clearly.
    assert!(make_facets(&pts, &faces, None, 0.0, None, 3)
        .unwrap_err()
        .contains("requires thickness"));
}

#[test]
fn issue_852_grid_on_faces_clips_leaning_tapered_and_holed_faces() {
    use sculta_core::curves::make_extrude_2d_with_holes;
    use sculta_core::ops::{grid_on_faces, FaceGridOptions};
    use sculta_core::primitives::make_facets;
    use sculta_core::selector::FaceSelector;

    // Leaning, tapering trapezoidal facade built from explicit corners.
    let pts = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(6.0, 0.0, 0.0),
        Vec3::new(5.0, 1.0, 6.0),
        Vec3::new(1.0, 1.0, 6.0),
    ];
    let panel = make_facets(&pts, &[vec![0, 1, 2, 3]], Some(0.1), -1.0, Some(&["facade".into()]), 1)
        .expect("leaning panel");
    let opts = FaceGridOptions {
        du: Some(1.5),
        dv: Some(2.0),
        width: 0.08,
        depth: 0.15,
        origin: Vec3::ZERO,
        offset: 1.0,
    };
    let bars = grid_on_faces(&panel, &FaceSelector::Tag("outer".into()), opts, 2).expect("bars");
    let inv = MeshInvariants::compute(&bars);
    assert!(
        inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0,
        "bars must be watertight: {inv:?}"
    );
    // All bar vertices must stay within the tapered face's X span [0, 6] and Z span (with normal extrusion).
    let bb = bars.aabb();
    assert!(bb.min.x >= -1e-6 && bb.max.x <= 6.0 + 1e-6, "bb={bb:?}");

    // Holed planar plate: bars must clip cleanly around the window hole.
    let outer = vec![(0.0, 0.0), (6.0, 0.0), (6.0, 4.0), (0.0, 4.0)];
    let hole = vec![(2.0, 1.0), (2.0, 3.0), (4.0, 3.0), (4.0, 1.0)];
    let plate = make_extrude_2d_with_holes(&outer, &[hole], 0.0, 0.4, 3).expect("plate");
    let top_bars = grid_on_faces(
        &plate,
        &FaceSelector::Top,
        FaceGridOptions {
            du: Some(1.5),
            dv: Some(1.5),
            width: 0.1,
            depth: 0.1,
            origin: Vec3::ZERO,
            offset: 1.0,
        },
        4,
    )
    .expect("top bars");
    let top_inv = MeshInvariants::compute(&top_bars);
    assert!(
        top_inv.watertight && top_inv.non_manifold_edges == 0 && top_inv.boundary_edges == 0,
        "holed-face grid must be watertight: {top_inv:?}"
    );
}
