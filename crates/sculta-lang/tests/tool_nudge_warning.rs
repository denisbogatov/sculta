//! Booleans that only worked with a shifted tool: refused in strict mode, reported otherwise.
use sculta_core::{LintOptions, MeshInvariants, Scene};
use sculta_lang::{eval_script_typed, Dialect};

const CODE: &str = "SCULTA_BOOLEAN_APPROXIMATE";

const NEAR: &str = "p = box(2,2,2)|add(box(1,1,1)|rot(0,0,0.0000001),at=(1.499999,1,1.5))";
const EXACT: &str = "p=box(2,2,2)|add(box(2,2,2),at=(1,0,0))";
// Contacts in a single point or along edges only.
const CORNER: &str = "p = box(3, 1.5, 2) | add(box(0.5, 1, 1.5), at=(1.75, 1.25, 1.75))";
const EDGE: &str = "p = cyl(1.5, 2, segs=48) | add(box(1, 2.5, 3), at=(2, 0.5, 0))";
const DIAMOND: &str = "p = box(5, 5, 1.5) | cut(box(3, 3, 2)) | add(cyl(1.5, 1, segs=4))";

fn strict_scene() -> Scene {
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    scene
}

/// The largest shift that a warning reports.
fn displacement(warning: &str) -> f64 {
    let rest = warning.split("displacement=").nth(1).expect("a displacement");
    let end = rest.find(|c: char| !(c.is_ascii_digit() || "+-.e".contains(c)));
    let number = rest[..end.unwrap_or(rest.len())].trim_end_matches('.');
    number.parse().unwrap_or_else(|e| panic!("{number:?}: {e}"))
}
#[test]
fn a_shifted_union_is_refused_or_reported() {
    for (src, ideal) in [
        (NEAR, 9.0),
        (
            "p = box(2,2,2) | add(box(1,1,1) | rot(0,0,0.0000001),at=(1.499999,1.5,1.5))",
            9.0,
        ),
    ] {
        let mut s = strict_scene();
        let err = eval_script_typed(&mut s, Dialect::Pipe, src).expect_err("strict rejects shift");
        assert!(err.is_invariant_violation(), "{src}: {err}");
        assert!(err.to_string().contains(CODE), "{src}: {err}");
        assert!(s.part_names().is_empty(), "{src}");

        let mut s = Scene::new();
        let obs = eval_script_typed(&mut s, Dialect::Pipe, src).expect("permissive");
        assert!(obs.boolean_approximate, "{src}");
        let reported: Vec<_> = obs.warnings.iter().filter(|w| w.contains(CODE)).collect();
        assert_eq!(reported.len(), 1, "{src}: {:?}", obs.warnings);
        assert!(reported[0].contains("line 1: | add()"), "{}", reported[0]);
        let shift = displacement(reported[0]);
        assert!((1e-6..1e-3).contains(&shift), "{src}: shifted by {shift}");
        let volume = MeshInvariants::compute(s.get_part("p").expect("p part")).volume;
        let off = (volume - ideal).abs();
        assert!(off > 1e-9 && off < 0.01, "{src}: volume {volume}");
    }
}
#[test]
fn exact_contacts_stay_silent_and_a_warning_names_its_line() {
    for src in [
            CORNER,
            EDGE,
            DIAMOND,
            EXACT,
        ] {
        let mut s = strict_scene();
        let obs = eval_script_typed(&mut s, Dialect::Pipe, src)
            .unwrap_or_else(|e| panic!("{src}: {e}"));
        assert!(!obs.boolean_approximate, "{src}");
        assert!(!obs.warnings.iter().any(|w| w.contains(CODE)), "{src}: {:?}", obs.warnings);
    }

    let script = [
            "b = box(1,1,1,at=(9,0,0))".to_string(),
            NEAR.replace("p =", "a ="),
    ]
    .join("\n");
    let obs = eval_script_typed(&mut Scene::new(), Dialect::Pipe, &script).expect("permissive");
    let warning = obs.warnings.iter().find(|w| w.contains(CODE)).expect("reported");
    assert!(warning.contains("line 2: | add()"), "{warning}");
}
#[test]
fn every_way_to_write_the_union_is_covered() {
    // A lug on the back edge of a base plate: it reaches a hair into the back face, is turned by a
    // hair about X, and its underside is level with the top of the plate.
    let as_list = "p = union([box(5,4,2.5), box(2,3,1) | rot(0.0000001,0,0) | move(1.5,3.499999,1.75)])";
    let two_parts =
        "new base box 5 4 2.5\nnew lug box 2 3 1 rot 0.0000001 0 0 @ 1.5 3.499999 1.75\nadd base lug";
    let inline = "new base box 5 4 2.5\nadd base box 2 3 1 rot 0.0000001 0 0 @ 1.5 3.499999 1.75";
    for (dialect, script) in
        [(Dialect::Pipe, as_list), (Dialect::Compact, inline), (Dialect::Compact, two_parts)]
    {
        let mut strict = strict_scene();
        let refusal = match eval_script_typed(&mut strict, dialect, script) {
            Ok(_) => panic!("strict accepted a shifted union: {script}"),
            Err(e) => e,
        };
        assert!(refusal.is_invariant_violation(), "{script}: {refusal}");
        assert!(refusal.to_string().contains(CODE), "{script}: {refusal}");
        assert_eq!(strict.part_names(), Vec::<String>::new(), "{script}");

        let seen = eval_script_typed(&mut Scene::new(), dialect, script)
            .unwrap_or_else(|e| panic!("permissive refused {script}: {e}"));
        let told = seen.warnings.iter().any(|w| w.contains(CODE));
        assert!(told && seen.boolean_approximate, "{script}: {:?}", seen.warnings);
    }
}

#[test]
fn the_mark_follows_the_history_and_not_the_warnings() {
    let mut s = Scene::new();
    // The union runs before the second line fails.
    assert!(eval_script_typed(&mut s, Dialect::Pipe, &format!("{NEAR}\nq=box(-1,1,1)")).is_err());
    assert!(s.part_names().is_empty() && s.take_warnings().is_empty());
    let control = eval_script_typed(&mut s, Dialect::Pipe, EXACT).expect("exact control");
    assert!(!control.boolean_approximate && control.warnings.is_empty());
    let o = eval_script_typed(&mut s, Dialect::Pipe, NEAR).expect("permissive");
    assert!(o.boolean_approximate);
    assert!(s.take_warnings().is_empty(), "the observation took them");

    let later = eval_script_typed(&mut s, Dialect::Pipe, "far = box(1,1,1,at=(9,0,0))")
        .expect("unrelated edit");
    // The first warning was taken. What remains is one reminder about the scene's history.
    assert!(later.boolean_approximate);
    assert_eq!(later.warnings.len(), 1, "{:?}", later.warnings);
    assert!(later.warnings[0].contains(CODE) && !later.warnings[0].contains("| add()"));
    let report = s.lint(LintOptions::default());
    assert!(!report.clean);
    assert!(report.findings.iter().any(|f| f.part == "scene" && f.code == CODE));

    // Strict mode refuses to go on from here or to export.
    s.strict_manifold = true;
    let e = eval_script_typed(&mut s, Dialect::Pipe, EXACT).expect_err("prior shifted tool");
    assert!(e.is_invariant_violation() && e.to_string().contains(CODE));
    assert!(s.export_scene_bytes("stl").is_err());
    // Undo the unrelated edit first, then the approximate union.
    s.undo().expect("undo edit");
    assert!(s.export_scene_bytes("stl").is_err());
    s.undo().expect("undo union");
    let clean = eval_script_typed(&mut s, Dialect::Pipe, EXACT).expect("clean after undo");
    assert!(!clean.boolean_approximate);
    assert!(s.export_scene_bytes("stl").is_ok());
}

#[test]
fn direct_parser_public_entries_enforce_strict_mode() {
    let mut s = strict_scene();
    let err = sculta_lang::pipeline::eval_pipe_typed(&mut s, NEAR).expect_err("pipe direct");
    assert!(err.is_invariant_violation() && err.to_string().contains(CODE));
    assert!(s.part_names().is_empty());
    let err = sculta_lang::compact::eval_compact(
        &mut s,
        "new a box 2 2 2\nadd a box 1 1 1 rot 0 0 0.0000001 @ 1.499999 1 1.5",
    )
    .expect_err("compact direct");
    assert!(err.contains(CODE));
    assert!(s.part_names().is_empty());
}
