//! `icosphere` in both dialects: levels, placement and refused arguments.
use sculta_core::{math::Vec3, MeshInvariants, PolyMesh, Scene};
use sculta_lang::{eval_script, Dialect};

/// Run a one-line script and return the part that it defines. It is an error if there is a warning
/// or any other part.
fn ball(dialect: Dialect, line: &str) -> Result<PolyMesh, String> {
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let report = eval_script(&mut scene, dialect, line)?;
    match &scene.part_names()[..] {
        [name] if report.warnings.is_empty() => {
            scene.get_part(name).map(|mesh| PolyMesh::clone(mesh)).map_err(|e| e.to_string())
        }
        names => Err(format!("parts {names:?} with warnings {:?}", report.warnings)),
    }
}

fn pipe(arguments: &str) -> PolyMesh {
    let line = format!("marble = icosphere({arguments})");
    ball(Dialect::Pipe, &line).unwrap_or_else(|e| panic!("{line}: {e}"))
}

#[test]
fn each_level_splits_every_face_in_four_and_stays_on_the_sphere() {
    let radius: f64 = 1.5;
    let mut inside = 0.0;
    // Every way to name the level, from the plain icosahedron to the finest.
    for (level, arguments) in ["1.5, 0", "1.5", "radius=1.5, level=2", "1.5, subdiv=3", "1.5, 4", "1.5, levels=5"].iter().enumerate() {
        let marble = pipe(arguments);
        let faces = 20 << (2 * level);
        // Three edges to two triangles, so on a sphere the vertices are half the faces and two.
        assert_eq!((marble.faces.len(), marble.verts.len()), (faces, faces / 2 + 2), "icosphere({arguments})");
        let furthest_off = marble.verts.iter().map(|v| (v.len() - radius).abs()).fold(0.0, f64::max);
        assert!(furthest_off < 1e-12, "icosphere({arguments}): {furthest_off} off the sphere");
        let solid = MeshInvariants::compute(&marble);
        assert!(solid.is_valid_solid() && (solid.components, solid.genus) == (1, 0), "{solid:?}");
        // Each level fills more of the sphere, and none sticks out of it.
        let sphere = 4.0 / 3.0 * std::f64::consts::PI * radius.powi(3);
        assert!(solid.volume > inside && solid.volume < sphere, "icosphere({arguments}): {}", solid.volume);
        inside = solid.volume;
    }
}

#[test]
fn placement_only_moves_the_ball_and_reruns_agree() {
    let plain = pipe("1.25, 3");
    assert_eq!(plain.geometry_fingerprint(), pipe("1.25, 3").geometry_fingerprint(), "two runs differ");
    // `at` places the centre, `z0` the lowest point.
    for (placement, by) in [
        ("at=(3, -2, 5)", Vec3::new(3.0, -2.0, 5.0)),
        ("z0=2", Vec3::Z * (2.0 - plain.aabb().min.z)),
    ] {
        let placed = pipe(&format!("1.25, 3, {placement}"));
        let strays = placed.verts.iter().zip(&plain.verts).filter(|(p, q)| (**p - **q - by).len() > 1e-12);
        assert_eq!((placed.verts.len(), strays.count()), (plain.verts.len(), 0), "{placement}");
    }
}

#[test]
fn bad_arguments_say_what_is_accepted() {
    for (arguments, reason) in [
        ("1, 2, 3", "at most 2 positional"),
        ("0", "positive radius"),
        ("-1", "positive radius"),
        ("1, -1", "whole numbers"),
        ("1, 1.5", "whole numbers"),
        ("1, 6", "81920 faces"),
        ("1, levels=6", "exceeds max subdiv 5"),
    ] {
        let refusal = ball(Dialect::Pipe, &format!("marble = icosphere({arguments})"));
        let why = refusal.map(drop).expect_err(arguments);
        assert!(why.contains(reason), "icosphere({arguments}): {why}");
    }
}

#[test]
fn compact_makes_the_same_ball_and_keeps_it_when_a_later_one_is_refused() {
    for word in ["ico", "icosphere"] {
        let compact = ball(Dialect::Compact, &format!("new marble {word} 2 2 z0 3")).expect(word);
        assert_eq!(compact.geometry_fingerprint(), pipe("2, 2, z0=3").geometry_fingerprint(), "{word}");
    }
    let mut scene = Scene::new();
    eval_script(&mut scene, Dialect::Compact, "new marble ico 2 2").expect("a ball");
    let before = scene.get_part("marble").expect("marble").geometry_fingerprint();
    for (level, reason) in [("-1", "whole numbers"), ("1.5", "whole numbers"), ("6", "81920 faces")] {
        let refusal = eval_script(&mut scene, Dialect::Compact, &format!("new marble icosphere 2 {level}"));
        assert!(refusal.as_ref().is_err_and(|e| e.contains(reason)), "level {level}: {:?}", refusal.err());
        assert_eq!(scene.get_part("marble").expect("marble").geometry_fingerprint(), before, "level {level}");
    }
}
