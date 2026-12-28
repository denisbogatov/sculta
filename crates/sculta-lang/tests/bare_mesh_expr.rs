//! A mesh that no name keeps: the first one becomes `result`, later ones are errors.
use sculta_core::{Scene, Unit};
use sculta_lang::{eval_script, Dialect};

fn strict_scene() -> Scene {
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    scene
}

#[test]
fn a_lone_bare_mesh_becomes_result() {
    let mut s = strict_scene();
    let obs = eval_script(&mut s, Dialect::Pipe, "box(4, 2, 0.4) | cut(cyl(0.5, 1))")
        .expect("implicit result");
    assert!(obs.ok);
    assert_eq!(s.part_names(), vec!["result".to_string()]);
}

#[test]
fn a_bare_mesh_next_to_a_part_is_refused_with_the_repair() {
    let mut s = strict_scene();
    eval_script(&mut s, Dialect::Pipe, "plate = box(4, 2, 0.4)").expect("plate");
    let faces = s.get_part("plate").expect("plate").faces.len();
    let cases: [(&str, &[&str]); 4] = [
        (
            "plate = box(4, 2, 0.4)\nplate | cut(cyl(0.5, 1))",
            &["line 2:", "plate = plate | cut(...)"],
        ),
        (
            "plate | cut(cyl(0.5, 1)) | move(1, 0, 0)",
            &[
                "line 1:",
                "prefix the statement with 'plate = '",
                "plate = plate | cut(...) | ...",
            ],
        ),
        ("box(1, 1, 1)", &["line 1:", "name = ..."]),
        ("_tmp = box(1, 1, 1)\n_tmp", &["line 2:", "name = ..."]),
    ];
    for (src, needles) in cases {
        let e = eval_script(&mut s, Dialect::Pipe, src).expect_err(src);
        for needle in needles {
            assert!(e.contains(needle), "{src:?} lacks {needle:?}: {e}");
        }
        assert_eq!(s.part_names(), vec!["plate".to_string()], "{src:?}");
        assert_eq!(s.get_part("plate").expect("plate").faces.len(), faces, "{src:?}");
    }
}
#[test]
fn a_bare_mesh_list_is_refused_with_and_without_parts() {
    let mut s = strict_scene();
    let err_empty = eval_script(&mut s, Dialect::Pipe, "[box(1, 1, 1)]").expect_err("bare list");
    assert!(
        err_empty.contains("line 1:"),
        "expected line 1 in error: {err_empty}"
    );
    assert!(err_empty.contains("union([...])"), "{err_empty}");
    assert!(s.part_names().is_empty());

    let script = "plate = box(4, 2, 0.4)\n[box(1, 1, 1)]";
    let err = eval_script(&mut s, Dialect::Pipe, script).expect_err("bare list after a part");
    assert!(err.contains("line 2:"), "{err}");
    assert!(
        err.contains("union([...])"),
        "expected union hint in error: {err}"
    );
    assert!(
        s.part_names().is_empty(),
        "transactional eval must roll back: {:?}",
        s.part_names()
    );
}

#[test]
fn statements_that_build_nothing_stay_legal_after_parts_exist() {
    let script = "units(\"mm\")\n\
         base = box(12, 8, 3) | cut(cyl(1.5, 4))\n\
         knob = sphere(2, at=(20, 0, 0))\n\
         section(base, 0.5)\n\
         clearance(base, knob)\n\
         features(base)\n\
         smooth(40)\n\
         knob\n\
         2 + 3\n\
         # done";
    let mut s = strict_scene();
    let obs = eval_script(&mut s, Dialect::Pipe, script).expect("legal bare statements");
    assert!(obs.ok);
    assert_eq!(s.part_names(), vec!["base".to_string(), "knob".to_string()]);
    assert_eq!(s.unit, Unit::Millimeter);
    assert_eq!(s.export_settings.smooth_deg, Some(40.0));
}
