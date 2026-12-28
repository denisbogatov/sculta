//! Decimation must not push one wall of a thin part through another: when the input passes the
//! strict self-intersection check, so must the output.

use sculta_core::boolean::{check_self_intersections, OverlapCheck, SELF_INTERSECTION_BUDGET};
use sculta_core::invariants::MeshInvariants;
use sculta_core::math::Vec3;
use sculta_core::mesh::Material;
use sculta_core::ops::decimate_mesh;
use sculta_core::primitives::{make_pipe, make_sphere, make_torus};
use sculta_core::{PolyMesh, Scene};

/// The same geometry without any stored certificate.
fn uncertified(m: &PolyMesh) -> PolyMesh {
    let mut out = PolyMesh::new();
    out.append_mesh(m);
    assert!(!out.self_intersection_certified());
    out
}

fn verdict(m: &PolyMesh) -> OverlapCheck {
    check_self_intersections(&uncertified(m), SELF_INTERSECTION_BUDGET)
}

fn assert_strict_accepts(m: &PolyMesh, what: &str) {
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.set_part("p", m.clone()).unwrap_or_else(|e| panic!("strict refused the {what}: {e}"));
}

/// Decimate the clean solid `input` to a quarter and check that the result is a clean solid too.
fn decimate_cleanly(input: &PolyMesh) -> PolyMesh {
    assert_eq!(verdict(input), OverlapCheck::Clear, "input");
    assert_strict_accepts(input, "input");
    let before = MeshInvariants::compute(input);

    let out = decimate_mesh(input, 0.25, None, 9).expect("decimate");
    assert!(out.self_intersection_certified());
    assert_eq!(verdict(&out), OverlapCheck::Clear, "output");
    assert_strict_accepts(&out, "output");
    let triangles: usize = (0..input.faces.len()).map(|fi| input.triangulate_face(fi).len()).sum();
    assert!(out.faces.len() * 10 <= triangles * 9, "{} of {triangles} triangles left", out.faces.len());
    let after = MeshInvariants::compute(&out);
    assert!(after.watertight && after.non_manifold_edges == 0 && after.signed_volume > 0.0, "{after:?}");
    assert_eq!(after.components, before.components);
    out
}

#[test]
fn thin_pipe_stays_clean_and_keeps_its_settings() {
    // The wall is a hundredth of the radius thick.
    let mut sleeve = make_pipe(2.0, 1.98, 3.0, 56, 1).expect("sleeve");
    let named = |name: &str| Material { name: name.to_owned(), ..Material::default() };
    sleeve.assign_material(named("steel"), None);
    sleeve.assign_material(named("ptfe"), Some("bore"));
    (sleeve.smooth_angle_deg, sleeve.weighted_normals) = (Some(41.5), false);

    let coarse = decimate_cleanly(&sleeve);
    assert_eq!((coarse.smooth_angle_deg, coarse.weighted_normals), (Some(41.5), false));
    // The inside keeps its tag and its material, and shares neither with the outside.
    let (inside, outside): (Vec<_>, Vec<_>) = coarse.faces.iter().partition(|f| f.has_tag("bore"));
    assert!(!inside.is_empty() && !outside.is_empty());
    for (faces, material) in [(inside, "ptfe"), (outside, "steel")] {
        for f in faces {
            assert_eq!(coarse.materials[usize::from(f.mat_id)].name, material);
        }
    }
}

#[test]
fn finely_divided_long_pipe_stays_clean() {
    let n = 2500;
    let mut pipe = PolyMesh::new();
    // Ring k holds vertices k*n..(k+1)*n: outer bottom, outer top, inner top, inner bottom.
    for (r, z) in [(1.0, -5.0), (1.0, 5.0), (0.99, 5.0), (0.99, -5.0)] {
        for i in 0..n {
            let (sin, cos) = (i as f64 / n as f64 * std::f64::consts::TAU).sin_cos();
            pipe.add_vert(Vec3::new(r * cos, r * sin, z));
        }
    }
    for k in 0..4 {
        let (low, high) = (k * n, (k + 1) % 4 * n);
        for i in 0..n {
            let j = (i + 1) % n;
            pipe.add_face(&[low + i, low + j, high + j][..], 1, None);
            pipe.add_face(&[low + i, high + j, high + i][..], 1, None);
        }
    }
    pipe.rotate_deg(0.0, 2.0, 0.0);
    assert_eq!(pipe.faces.len(), 20_000);
    decimate_cleanly(&pipe);
}

#[test]
fn close_concentric_spheres_stay_clean_and_repeatable() {
    let mut hollow = make_sphere(1.0, 32, 16, 1);
    let mut cavity = make_sphere(0.995, 32, 16, 2);
    for f in &mut cavity.faces {
        f.verts.reverse();
        f.uvs.reverse();
        f.surface = f.surface.map(|s| sculta_core::SurfaceRef::new(s.id, !s.same_sense));
    }
    hollow.append_mesh(&cavity);
    let first = decimate_cleanly(&hollow);
    let second = decimate_cleanly(&hollow);
    assert_eq!(first.geometry_fingerprint(), second.geometry_fingerprint());
}

#[test]
fn nearly_touching_coaxial_tori_far_from_the_origin_stay_clean() {
    let mut rings = PolyMesh::new();
    for major in [1.0, 1.244, 1.488] {
        rings.append_mesh(&make_torus(major, 0.12, 64, 16, 1));
    }
    rings.translate(Vec3::new(1200.0, -600.0, 75.0));
    decimate_cleanly(&rings);
}

#[test]
fn an_input_that_already_overlaps_still_reaches_the_exact_goal() {
    let mut pair = make_sphere(1.0, 16, 8, 1);
    let mut other = make_sphere(1.0, 16, 8, 2);
    other.translate(Vec3::new(0.83, 0.12, 0.04));
    pair.append_mesh(&other);
    assert_eq!(verdict(&pair), OverlapCheck::Overlap);
    let out = decimate_mesh(&pair, 0.25, Some(100), 3).expect("decimate");
    assert_eq!(out.faces.len(), 100);
}
