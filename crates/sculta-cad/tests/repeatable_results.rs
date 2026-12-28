//! STEP colours and workplane faces come in an order given by the model. Every standard hash map
//! gets its own seed, so repeating a call in one process shows an order that comes from a map.
use sculta_cad::step_import::inspect_step_bytes;
use sculta_cad::{resolve_face_reference, FaceReference, ReferenceStatus};
use sculta_core::scene::Scene;
use sculta_lang::{eval_script, Dialect};

const CALLS: usize = 24;

fn build(script: &str) -> Scene {
    let mut scene = Scene::new();
    eval_script(&mut scene, Dialect::Pipe, script).expect("eval");
    scene
}

#[test]
fn step_colours_are_listed_in_file_order() {
    let script: String = (0..6)
        .map(|i| {
            format!("p{i} = box(1,1,1) | mat(\"m{i}\", color=(0.{}, 0.5, 0.2)) | move({}, 0, 0)\n", i + 1, 3 * i)
        })
        .collect();
    let step = build(&script).export_scene_bytes("step").expect("export STEP");
    let colours = || -> Vec<_> {
        let summary = inspect_step_bytes(&step).expect("inspect STEP");
        summary.colors.into_iter().map(|c| c.rgb.map(f64::to_bits)).collect()
    };
    let first = colours();
    assert_eq!(first.len(), 6);
    assert!((1..CALLS).all(|_| colours() == first), "the colour order varies");
}

#[test]
fn workplane_lists_its_faces_in_one_order() {
    let scene = build("pad = box(4,4,1) | subsurf(2, crease=true) | rot(17, 8, 0)");
    let reference = FaceReference {
        id: "mount".into(),
        part: "pad".into(),
        face_tag: Some("top".into()),
        expected_normal: None,
        normal_tol_deg: 25.0,
        anchor_hint: None,
        edge_axis_hint: None,
        dependent_features: Vec::new(),
    };
    let faces = || match resolve_face_reference(&scene, &reference) {
        ReferenceStatus::Resolved { workplane } => {
            (workplane.face_indices, workplane.origin.map(f64::to_bits), workplane.normal.map(f64::to_bits))
        }
        other => panic!("{other:?}"),
    };
    let first = faces();
    assert!(first.0.len() >= 16, "{} faces", first.0.len());
    assert!((1..CALLS).all(|_| faces() == first), "the workplane varies");
}
