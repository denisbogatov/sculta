//! Icosphere primitive: counts, topology, roundness and limits.
use sculta_core::primitives::{icosphere_face_count, make_icosphere, MAX_ICOSPHERE_SUBDIV};
use sculta_core::MeshInvariants;

#[test]
fn counts_follow_the_subdivision_formulas() {
    for level in 0..=MAX_ICOSPHERE_SUBDIV {
        let growth = 4usize.pow(level as u32);
        let inv = MeshInvariants::compute(&make_icosphere(1.0, level, 1));
        assert_eq!(inv.faces, 20 * growth, "level {level}");
        assert_eq!(inv.faces, icosphere_face_count(level), "level {level}");
        assert_eq!(inv.tris, inv.faces, "level {level}: triangles only");
        assert_eq!(inv.verts, 10 * growth + 2, "level {level}");
        assert_eq!(inv.edges, 30 * growth, "level {level}");
    }
    assert_eq!(icosphere_face_count(6), 81_920);
    assert_eq!(icosphere_face_count(usize::MAX), usize::MAX);
}

#[test]
fn every_level_is_one_closed_ball() {
    for level in 0..=3 {
        let m = make_icosphere(1.0, level, 1);
        let inv = MeshInvariants::compute(&m);
        assert!(inv.is_valid_solid(), "level {level}: {inv:?}");
        assert_eq!(
            (inv.components, inv.genus, inv.euler),
            (1, 0, 2),
            "level {level}"
        );
        assert!(m.faces.iter().all(|f| f.has_tag("surface")));
    }
}

#[test]
fn vertices_are_on_the_sphere_and_volume_approaches_it() {
    let radius = 2.5;
    let ball = 4.0 / 3.0 * std::f64::consts::PI * radius * radius * radius;
    let mut previous = 0.0;
    for level in 0..=4 {
        let m = make_icosphere(radius, level, 1);
        assert!(m.verts.iter().all(|v| (v.len() - radius).abs() < 1e-12));
        let volume = m.signed_volume();
        assert!(
            volume > previous && volume < ball,
            "level {level}: {volume}"
        );
        previous = volume;
    }
    assert!(previous > 0.9 * ball);
}

#[test]
fn builds_are_repeatable_and_limits_hold() {
    let (a, b) = (make_icosphere(1.0, 3, 1), make_icosphere(1.0, 3, 1));
    assert_eq!(a.verts, b.verts);
    assert!(a
        .faces
        .iter()
        .zip(&b.faces)
        .all(|(f, g)| f.verts == g.verts));
    assert!(make_icosphere(0.0, 1, 1).faces.is_empty());
    assert!(make_icosphere(f64::NAN, 1, 1).faces.is_empty());

    let (deep, max) = (make_icosphere(1.0, 8, 1), make_icosphere(1.0, 5, 1));
    assert_eq!(deep.geometry_fingerprint(), max.geometry_fingerprint());
}
