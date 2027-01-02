//! `.3mf` export adds facets to curved faces until they follow the exact surface.

use sculta_core::boolean::{boolean_op, check_self_intersections, BoolOp, OverlapCheck};
use sculta_core::export::export_mesh_bytes_with_unit;
use sculta_core::import::import_mesh_bytes;
use sculta_core::primitives::{make_box, make_cone, make_cylinder, make_sphere, make_torus};
use sculta_core::print_facets::refine_curved_facets;
use sculta_core::{AnalyticSurface, MeshInvariants, PolyMesh, Unit};
use std::borrow::Cow;

/// Largest and area-weighted mean distance between the curved faces and their exact surfaces,
/// sampled across every triangle.
fn gaps(mesh: &PolyMesh) -> (f64, f64) {
    const STEPS: usize = 6;
    let (mut worst, mut total, mut area) = (0.0_f64, 0.0, 0.0);
    for (fi, face) in mesh.faces.iter().enumerate() {
        let Some(surface) = face.surface.map(|s| mesh.surfaces[s.id as usize]) else { continue };
        if matches!(surface, AnalyticSurface::Plane { .. }) {
            continue;
        }
        for [a, b, c] in mesh.triangulate_face(fi) {
            let [a, b, c] = [a, b, c].map(|v| mesh.verts[v]);
            let weight = (b - a).cross(c - a).len();
            for i in 0..=STEPS {
                for j in 0..=STEPS - i {
                    let (u, v) = (i as f64 / STEPS as f64, j as f64 / STEPS as f64);
                    let p = a + (b - a) * u + (c - a) * v;
                    let gap = surface.signed_distance(p).abs();
                    worst = worst.max(gap);
                    total += gap * weight;
                    area += weight;
                }
            }
        }
    }
    (worst, total / area)
}

fn largest_gap(mesh: &PolyMesh) -> f64 {
    gaps(mesh).0
}

fn assert_printable(name: &str, mesh: &PolyMesh) {
    let report = MeshInvariants::compute(mesh);
    assert!(report.is_valid_solid(), "{name}: not a valid solid: {report:?}");
    assert_eq!(check_self_intersections(mesh, u64::MAX), OverlapCheck::Clear, "{name}");
}

fn refined(name: &str, mesh: &PolyMesh, mm_per_unit: f64) -> PolyMesh {
    let out = refine_curved_facets(mesh, mm_per_unit);
    assert!(matches!(out, Cow::Owned(_)), "{name}: expected finer facets");
    assert_printable(name, &out);
    out.into_owned()
}

fn cut(a: &PolyMesh, b: &PolyMesh) -> PolyMesh {
    boolean_op(a, b, BoolOp::Difference, None, 3).expect("cut")
}

#[test]
fn curved_primitives_follow_their_surface_within_a_hundredth_of_a_millimetre() {
    for (name, mesh) in [
        ("cylinder", make_cylinder(10.0, 20.0, 32, 1)),
        ("cone", make_cone(12.0, 4.0, 20.0, 32, 1)),
        ("sphere", make_sphere(10.0, 32, 16, 1)),
        ("torus", make_torus(20.0, 5.0, 32, 16, 1)),
    ] {
        assert!(largest_gap(&mesh) > 0.04, "{name}: the source should be coarse");
        let out = refined(name, &mesh, 1.0);
        let gap = largest_gap(&out);
        assert!(gap <= 0.0105, "{name}: gap {gap} mm");
    }
}

#[test]
fn holes_are_refined_too() {
    let plate = cut(&make_box(40.0, 20.0, 4.0, 1), &make_cylinder(5.0, 30.0, 32, 2));
    let gap = largest_gap(&refined("plate", &plate, 1.0));
    assert!(gap <= 0.0105, "gap {gap} mm");
}

#[test]
fn crossing_bores_improve_without_folding_slivers() {
    let mut across = make_cylinder(4.0, 40.0, 32, 3);
    across.rotate_deg(0.0, 90.0, 0.0);
    let crossed = cut(&make_cylinder(10.0, 30.0, 32, 1), &across);
    let (worst_before, mean_before) = gaps(&crossed);
    let (worst, mean) = gaps(&refined("crossed", &crossed, 1.0));
    // Slivers along the crossing cannot all move without folding over, and those stay as they were.
    assert!(worst <= worst_before + 1e-9, "worst gap {worst_before} -> {worst} mm");
    assert!(mean < mean_before / 5.0, "mean gap {mean_before} -> {mean} mm");
}

#[test]
fn flat_and_small_parts_are_left_alone() {
    for (name, mesh) in [
        ("box", make_box(10.0, 20.0, 30.0, 1)),
        // 32 facets are already within 0.003 mm at this size.
        ("pin", make_cylinder(0.5, 3.0, 32, 1)),
        // A nut-like prism is meant to be flat-sided.
        ("hexagon", make_cylinder(10.0, 5.0, 6, 1)),
    ] {
        assert!(matches!(refine_curved_facets(&mesh, 1.0), Cow::Borrowed(_)), "{name}");
    }
}

#[test]
fn the_tolerance_is_in_millimetres_whatever_the_unit() {
    let in_mm = refined("mm", &make_cylinder(10.0, 20.0, 32, 1), 1.0);
    let in_m = refined("m", &make_cylinder(0.01, 0.02, 32, 1), 1000.0);
    assert_eq!(in_mm.faces.len(), in_m.faces.len());
}

#[test]
fn a_huge_part_stays_a_reasonable_size() {
    let out = refined("sphere", &make_sphere(1.0, 32, 16, 1), 1000.0);
    assert!(out.faces.len() <= 100_000, "{} triangles", out.faces.len());
}

#[test]
fn a_thin_wall_does_not_cross_itself() {
    let tube = cut(&make_cylinder(10.0, 20.0, 32, 1), &make_cylinder(9.98, 30.0, 32, 2));
    assert_printable("tube", &refine_curved_facets(&tube, 1.0));
}

#[test]
fn a_deformed_part_is_not_pulled_back_to_its_old_surface() {
    let mut mesh = make_cylinder(10.0, 20.0, 32, 1);
    for v in &mut mesh.verts {
        v.y *= 1.5;
    }
    assert!(matches!(refine_curved_facets(&mesh, 1.0), Cow::Borrowed(_)));
}

#[test]
fn only_3mf_gets_the_extra_facets() {
    let mesh = make_sphere(10.0, 32, 16, 1);
    let triangles = |ext: &str| {
        let bytes = export_mesh_bytes_with_unit(&mesh, ext, Unit::Millimeter).expect(ext);
        let back = import_mesh_bytes(&bytes, ext).expect(ext);
        (0..back.faces.len()).map(|f| back.triangulate_face(f).len()).sum::<usize>()
    };
    let source: usize = (0..mesh.faces.len()).map(|f| mesh.triangulate_face(f).len()).sum();
    assert_eq!(triangles("stl"), source);
    assert!(triangles("3mf") > 2 * source);
}
