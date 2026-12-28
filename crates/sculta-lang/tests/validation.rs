//! Argument checking in both dialects: what is refused, how the message reads, and which nearby
//! forms stay valid.
use sculta_core::Scene;
use sculta_lang::{eval_script, Dialect};

fn strict_scene() -> Scene {
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    scene
}

fn refusal(dialect: Dialect, src: &str) -> String {
    match eval_script(&mut strict_scene(), dialect, src) {
        Ok(_) => panic!("accepted: {src}"),
        Err(e) => e,
    }
}

fn pipe_err(src: &str) -> String {
    refusal(Dialect::Pipe, src)
}

fn compact_err(src: &str) -> String {
    refusal(Dialect::Compact, src)
}

#[test]
fn errors_after_a_multiline_string_name_the_right_line() {
    for (src, want) in [
        ("s = \"one\ntwo\nthree\"\nvalue = 1 % 0", "line 4: arithmetic: '%' by zero"),
        ("s = 'one\r\ntwo'\r\n@", "line 3: unexpected character '@'"),
        ("s = \"one\ntwo\"\nt = \"open", "line 3: unterminated string literal"),
    ] {
        assert_eq!(pipe_err(src), want, "{src:?}");
    }
}

#[test]
fn pipe_reports_surplus_positional_arguments() {
    let unit_ops = [
        "move(1,2,3,4)",
        "scale(1,1,1,5)",
        "rot(1,2,3,4)",
        "shell(0.1, true, 0.3)",
        "inset(top, 0.1, 0.2, 0.3)",
        "subsurf(1,false,3)",
        "decimate(0.5, 3, 4)",
        "cut(sphere(0.2), sphere(0.3))",
    ];
    let calls = [
        "box(1,1,1,1,1)",
        "sphere(1,2,3,4,5)",
        "torus(2,0.5,16,9)",
        "move(box(1,1,1), 1, 2, 3, 4)",
    ];
    let piped = unit_ops.iter().map(|op| format!("p = box(1,1,1) | {op}"));
    for src in piped.chain(calls.iter().map(|call| format!("p = {call}"))) {
        let e = pipe_err(&src);
        assert!(e.contains("positional argument") && e.lines().count() == 1, "{src} -> {e}");
    }
    let e = pipe_err("p = box(1,1,1) | shell(0.1, true, 0.3)");
    assert!(
        e.contains("shell()") && e.contains("at most 2") && e.contains("open_top"),
        "{e}"
    );
}

#[test]
fn pipe_deform_rejects_a_positional_argument_it_would_drop() {
    // deform's positional arguments fill mode, then that mode's parameters, in order. One whose
    // parameter was also given by keyword, or that filled none, used to be ignored: deform("curve",
    // path=p, "x") warped along z, and deform(mode="twist", "x", 90) twisted 45 degrees around z.
    // A misspelt mode has no parameters to check, so it still reports the mode.
    for (src, needle) in [
        (
            "p = box(2,0.4,0.4) | deform(\"curve\", path=[(0,0,0),(2,0,0)], \"x\")",
            "line 1: | deform(): parameter 'path' passed both positionally and by keyword (positional order: mode, path, axis)",
        ),
        ("p = box(2,0.4,0.4) | deform(\"curve\", [(0,0,0),(2,0,0)], \"x\", axis=\"y\")", "parameter 'axis' passed both positionally and by keyword (positional order: mode, path, axis)"),
        ("p = box(0.4,0.4,3) | deform(mode=\"twist\", \"x\", 90)", "parameter 'mode' passed both positionally and by keyword (positional order: mode, axis, angle)"),
        ("p = box(3,0.4,0.4) | deform(\"bend\", \"x\", axis=\"y\")", "parameter 'axis' passed both positionally and by keyword (positional order: mode, axis, angle)"),
        ("p = box(3,0.4,0.4) | deform(\"twist\", \"x\", 90, angle=45)", "parameter 'angle' passed both positionally and by keyword (positional order: mode, axis, angle)"),
        ("p = box(1,1,2) | deform(\"Taper\", \"z\", 1.0, factor=0.5)", "parameter 'factor' passed both positionally and by keyword (positional order: mode, axis, factor)"),
        (
            "c = [(-1,-1,-1),(1,-1,-1),(-1,1,-1),(1,1,-1),(-2,-2,1),(2,-2,1),(-2,2,1),(2,2,1)]\np = box(2,2,2) | deform(\"lattice\", c, corners=c)",
            "line 2: | deform(): parameter 'corners' passed both positionally and by keyword (positional order: mode, corners)",
        ),
        (
            "c = [(-1,-1,-1),(1,-1,-1),(-1,1,-1),(1,1,-1),(-2,-2,1),(2,-2,1),(-2,2,1),(2,2,1)]\np = box(2,2,2) | deform(\"lattice\", c, \"x\")",
            "line 2: | deform(): takes at most 2 positional argument(s) (mode, corners), got 3",
        ),
        (
            "b = box(2,0.4,0.4)\np = deform(b, \"curve\", path=[(0,0,0),(2,0,0)], \"x\")",
            "line 2: | deform(): parameter 'path' passed both positionally and by keyword (positional order: mode, path, axis)",
        ),
        ("p = box(3,0.4,0.4) | deform(\"twsit\", \"x\", 90, angle=45)", "deform(): deform: unknown mode 'twsit'"),
    ] {
        let e = pipe_err(src);
        assert!(e.contains(needle), "{src} -> {e}");
        assert_eq!(e.lines().count(), 1, "{src} -> {e}");
    }
}

#[test]
fn pipe_valid_deform_argument_forms_still_shape_the_part() {
    // Positional, keyword and mixed forms, in either order, read each argument once. A curve warp
    // of a bar along a straight path as long as the bar leaves its size as it was. Twisting a
    // 0.4 x 0.4 bar 90 degrees makes it 0.4*sqrt(2) across. A taper along x with factor 1 doubles
    // the far end of a 2 x 1 x 1 block. The lattice cage c widens the top of a 2-unit cube to 4 x 4.
    // No axis, angle or factor here is its default (z, 45, 0.5), so ignoring one changes the size.
    let d = 0.4 * 2f64.sqrt();
    for (src, want) in [
        ("p = box(2,0.4,0.4) | deform(\"curve\", [(0,0,0),(2,0,0)], \"x\")", [2.0, 0.4, 0.4]),
        ("p = box(2,0.4,0.4) | deform(\"curve\", path=[(0,0,0),(2,0,0)], axis=x)", [2.0, 0.4, 0.4]),
        ("p = box(2,0.4,0.4) | deform(\"curve\", axis=x, [(0,0,0),(2,0,0)])", [2.0, 0.4, 0.4]),
        ("p = deform(box(2,0.4,0.4), \"curve\", [(0,0,0),(2,0,0)], axis=\"x\")", [2.0, 0.4, 0.4]),
        ("p = box(3,0.4,0.4) | deform(\"twist\", \"x\", 90)", [3.0, d, d]),
        ("p = box(3,0.4,0.4) | deform(\"twist\", angle=90, \"x\")", [3.0, d, d]),
        ("p = box(3,0.4,0.4) | deform(mode=\"twist\", axis=\"x\", angle=90)", [3.0, d, d]),
        ("p = box(3,0.4,0.4) | deform(\"twist\", \"x\", 90, subdivs=4)", [3.0, d, d]),
        ("p = box(2,1,1) | deform(\"taper\", \"x\", 1.0)", [2.0, 2.0, 2.0]),
        ("p = box(2,1,1) | deform(\"Taper\", factor=1.0, \"x\")", [2.0, 2.0, 2.0]),
        ("c = [(-1,-1,-1),(1,-1,-1),(-1,1,-1),(1,1,-1),(-2,-2,1),(2,-2,1),(-2,2,1),(2,2,1)]\np = box(2,2,2) | deform(\"lattice\", c)", [4.0, 4.0, 2.0]),
        ("c = [(-1,-1,-1),(1,-1,-1),(-1,1,-1),(1,1,-1),(-2,-2,1),(2,-2,1),(-2,2,1),(2,2,1)]\np = box(2,2,2) | deform(mode=\"lattice\", corners=c)", [4.0, 4.0, 2.0]),
    ] {
        let mut s = strict_scene();
        if let Err(e) = eval_script(&mut s, Dialect::Pipe, src) {
            panic!("{src} -> {e}");
        }
        let got = sculta_core::MeshInvariants::compute(s.get_part("p").unwrap()).size;
        assert!((0..3).all(|i| (got[i] - want[i]).abs() < 1e-9), "{src} -> size {got:?}, want {want:?}");
    }
}

#[test]
fn pipe_deform_refines_only_faces_that_cross_the_axis() {
    // A twist about z turns each slice z = const rigidly, so a gear's end faces stay as they are,
    // and subdivs= sets how finely the flanks are cut along z.
    fn part(src: &str) -> std::sync::Arc<sculta_core::mesh::PolyMesh> {
        let mut s = strict_scene();
        if let Err(e) = eval_script(&mut s, Dialect::Pipe, src) {
            panic!("{src} -> {e}");
        }
        let Ok(g) = s.get_part("g") else {
            panic!("no part g after: {src}");
        };
        std::sync::Arc::clone(g)
    }
    fn end_face_tris(m: &sculta_core::mesh::PolyMesh) -> usize {
        let z0 = m.aabb().min.z;
        (0..m.faces.len())
            .filter(|&fi| {
                m.faces[fi]
                    .verts
                    .iter()
                    .all(|&v| (m.verts[v].z - z0).abs() < 1e-9)
            })
            .map(|fi| m.triangulate_face(fi).len())
            .sum()
    }
    let gear = "g = gear(20, module=2, h=10)";
    let twisted = |sd: usize| {
        part(&format!(
            "{gear} | deform(\"twist\", axis=z, angle=7.676, subdivs={sd})"
        ))
    };
    let flat = end_face_tris(&part(gear));
    let (coarse, fine) = (twisted(2), twisted(24));
    assert_eq!(end_face_tris(&coarse), flat, "end faces were refined");
    assert_eq!(end_face_tris(&fine), flat, "end faces were refined");
    assert!(
        coarse.faces.len() < fine.faces.len(),
        "subdivs=2 gave {} triangles, subdivs=24 {}",
        coarse.faces.len(),
        fine.faces.len()
    );
}

#[test]
fn pipe_rejects_a_second_expression_on_the_same_line() {
    for (src, tok) in [
        ("x = 5 (2)", "'('"),
        ("x = 5 2", "number"),
        ("a = box(1,1,1) box(2,2,2)", "identifier 'box'"),
        ("box(1,1,1) sphere(1)", "identifier 'sphere'"),
    ] {
        let e = pipe_err(src);
        assert!(
            e.contains("unexpected") && e.contains(tok) && e.contains("end of statement"),
            "{src:?} -> {e}"
        );
        assert_eq!(e.lines().count(), 1, "{src:?} -> {e}");
    }
    // Indexing non-lists (numbers, meshes) still fails cleanly with the line number.
    let e_num = pipe_err("x = 5 [2]");
    assert!(e_num.starts_with("line 1:") && e_num.contains("cannot index"), "{e_num}");
    // Indexing tuples/lists (including macro returns) succeeds (#782).
    let mut s_idx = Scene::new();
    eval_script(
        &mut s_idx,
        Dialect::Pipe,
        "def p(a) = (a, 0, 1)\nz = p(30)[2]\nw = (1, 2, 3)[2]",
    )
    .expect("tuple/list indexing");
    assert_eq!(s_idx.scalars().get("z").copied(), Some(1.0));
    assert_eq!(s_idx.scalars().get("w").copied(), Some(3.0));

    // A newline or ';' still separates statements, and a rejected line rolls back.
    let mut s = strict_scene();
    eval_script(
        &mut s,
        Dialect::Pipe,
        "a = box(1,1,1); b = box(2,2,2)\nc = sphere(1)",
    )
    .unwrap();
    assert!(eval_script(&mut s, Dialect::Pipe, "d = box(1,1,1) [2]").is_err());
    assert_eq!(
        s.part_names(),
        vec!["a".to_string(), "b".to_string(), "c".to_string()]
    );
}

#[test]
fn pipe_comments_start_with_hash() {
    // What SKILL.md and docs/reference/language-and-formats.md say about comments.
    let mut s = strict_scene();
    let src = "# a whole-line comment\nbase = box(4, 2, 0.4)  # after a statement\nlid = box(1, 1, 1)\n  # between pipe steps\n  | mat(\"lid #2\")";
    eval_script(&mut s, Dialect::Pipe, src).expect("hash comments");
    assert_eq!(s.part_names(), vec!["base".to_string(), "lid".to_string()]);
    assert_eq!(
        s.get_part("lid").expect("lid part").materials[0].name,
        "lid #2",
        "a # inside a string is not a comment"
    );

    for src in [
        "// a comment\nb = box(1,1,1)",
        "/* a comment */\nb = box(1,1,1)",
    ] {
        assert!(
            pipe_err(src).starts_with("line 1:"),
            "{src:?} must not parse as a comment"
        );
    }
}

#[test]
fn pipe_rejects_duplicate_keyword_arguments() {
    for (src, key) in [
        ("p = box(sx=1, sx=2)", "sx"),
        (
            "p = box(1,1,1) | mat(\"m\", metallic=0.1, metallic=0.9)",
            "metallic",
        ),
    ] {
        let e = pipe_err(src);
        assert!(
            e.contains("duplicate keyword argument") && e.contains(key),
            "{src} -> {e}"
        );
        assert_eq!(e.lines().count(), 1, "{src} -> {e}");
    }

    let mut s = strict_scene();
    eval_script(&mut s, Dialect::Pipe, "a = box(1,1,1)").unwrap();
    let e = eval_script(
        &mut s,
        Dialect::Pipe,
        "b = box(1,1,1) | mat(\"m\", metallic=0.1, metallic=0.9)",
    )
    .unwrap_err();
    assert!(e.contains("duplicate keyword argument 'metallic'"), "{e}");
    assert_eq!(s.part_names(), vec!["a".to_string()]);
}

#[test]
fn pipe_valid_forms_from_the_spec_evaluate() {
    let assert_builds_p = |script: &str| {
        let mut scene = strict_scene();
        let outcome = eval_script(&mut scene, Dialect::Pipe, script);
        assert!(outcome.is_ok(), "refused: {script}\n{:?}", outcome.err());
        assert!(scene.get_part("p").is_ok(), "no part p: {script}");
    };

    for maker in [
        // Solids of revolution, with positional and named arguments.
        "sphere(0.75)",
        "torus(3, 0.8)",
        "cone(1.5, 0.25, 4)",
        "pipe(2.5, 2, 6)",
        "cyl(0.5, 3, 20)",
        "cyl(1.25, 0.5, axis=y, segs=9)",
        "revolve([(0.5,-1), (1.5,-1), (1.5,2), (0.5,2)], segs=20)",
        // Boxes, outlines and paths.
        "box(1.5)",
        "box(6, 0.5, 2.5)",
        "extrude2d([(-1,0), (2,0), (0,3)], -0.5, 0.75)",
        "tube([(0,0,0), (0,0,2), (0,1.5,3)], r=0.15)",
        "text3d(\"K7 X\", depth=0.2, height=0.8)",
    ] {
        assert_builds_p(&format!("p = {maker}"));
    }

    for step in [
        "scale(2, 1, 0.5) | rot(30, 0, 0) | move(-4, 0, 1)",
        "move((0, -2, 5))",
        "align(y, max, 1.5)",
        "mirror(y)",
        "radial(5, r=9)",
        "array(4, (0, 3.5, 0))",
        "extrude(top, 1.25)",
        "inset(top, 0.4, -0.3)",
        "bevel(vertical, 0.25, segs=3)",
        "shell(0.2, open_top=true)",
        "subsurf(2)",
        "cut(cyl(0.6, 5))",
        "mat(\"brass\", roughness=0.3, metallic=1)",
        "mat(\"clay\", color=(0.7, 0.35, 0.2))",
    ] {
        assert_builds_p(&format!("p = box(5, 3, 2) | {step}"));
    }

    // `cut` also works as a function of two named parts.
    assert_builds_p("block = box(5, 3, 2)\ndrill = cyl(0.6, 5)\np = cut(block, drill)");
}

#[test]
fn pipe_mirror_and_align_reject_an_empty_axis() {
    // An empty string names no axis: mirror("") and align("", ...) fail rather than act on x and z,
    // just as mirror() and align() with no axis fail with "missing axis".
    for (src, needle) in [
        (
            "p = box(1,1,1) | mirror(\"\")",
            "line 1: | mirror(): invalid axis '' (use x, y, z)",
        ),
        (
            "p = box(1,1,1) | mirror(axis=\"\", union=false)",
            "| mirror(): invalid axis ''",
        ),
        (
            "p = mirror(box(1,1,1), \"\")",
            "| mirror(): invalid axis ''",
        ),
        (
            "p = box(1,1,1) | align(\"\", min, 0)",
            "line 1: | align(): invalid axis '' (use x, y, z)",
        ),
        (
            "p = box(1,1,1) | align(axis=\"\", mode=max, val=2)",
            "| align(): invalid axis ''",
        ),
        (
            "p = box(1,1,1)\nq = align(p, \"\", center, 1)",
            "line 2: | align(): invalid axis ''",
        ),
    ] {
        let e = pipe_err(src);
        assert!(e.contains(needle), "{src} -> {e}");
        assert_eq!(e.lines().count(), 1, "{src} -> {e}");
    }
}

#[test]
fn valid_mirror_and_align_axes_act_on_that_axis() {
    // A unit cube moved to (1,2,3) and mirrored with union reaches -1.5, -2.5 or -3.5 on the
    // mirrored axis only. Moved to (5,6,7), its lowest corner is (4.5,5.5,6.5), and align shifts
    // it along the named axis only. Axes take either case, and only their first letter counts.
    for (dialect, src, want) in [
        (
            Dialect::Pipe,
            "p = box(1,1,1) | move(1,2,3) | mirror(x)",
            [-1.5, 1.5, 2.5],
        ),
        (
            Dialect::Pipe,
            "p = box(1,1,1) | move(1,2,3) | mirror(\"Y\")",
            [0.5, -2.5, 2.5],
        ),
        (
            Dialect::Pipe,
            "p = box(1,1,1) | move(1,2,3) | mirror(axis=z)",
            [0.5, 1.5, -3.5],
        ),
        (
            Dialect::Pipe,
            "p = box(1,1,1) | move(1,2,3) | mirror(\"xq\")",
            [-1.5, 1.5, 2.5],
        ),
        (
            Dialect::Pipe,
            "p = mirror(move(box(1,1,1), 1, 2, 3), \"z\")",
            [0.5, 1.5, -3.5],
        ),
        (
            Dialect::Compact,
            "new p box 1 1 1\nmov p 1 2 3\nmir p y",
            [0.5, -2.5, 2.5],
        ),
        (
            Dialect::Pipe,
            "p = box(1,1,1) | move(5,6,7) | align(x, min, 0)",
            [0.0, 5.5, 6.5],
        ),
        (
            Dialect::Pipe,
            "p = box(1,1,1) | move(5,6,7) | align(\"Y\", max, 1)",
            [4.5, 0.0, 6.5],
        ),
        (
            Dialect::Pipe,
            "p = box(1,1,1) | move(5,6,7) | align(axis=z, mode=center, val=2)",
            [4.5, 5.5, 1.5],
        ),
        (
            Dialect::Pipe,
            "p = box(1,1,1) | move(5,6,7) | align(\"zq\", min, 0)",
            [4.5, 5.5, 0.0],
        ),
        (
            Dialect::Pipe,
            "p = align(move(box(1,1,1), 5, 6, 7), \"x\", max, -1)",
            [-2.0, 5.5, 6.5],
        ),
    ] {
        let mut s = strict_scene();
        if let Err(e) = eval_script(&mut s, dialect, src) {
            panic!("{src} -> {e}");
        }
        let got = sculta_core::MeshInvariants::compute(s.get_part("p").unwrap()).bbox_min;
        assert!(
            (0..3).all(|i| (got[i] - want[i]).abs() < 1e-9),
            "{src} -> bbox min {got:?}, want {want:?}"
        );
    }
}

#[test]
fn pipe_camera_and_light_names_point_to_the_render_step() {
    // camera(), light(), and sun() are now supported glTF scene nodes (#472);
    // unknown renderer-specific names and piping into light() still point to the render step.
    for src in [
        "lamp()",
        "spot()",
        "point_light()",
        "key = area_light(ev=1)",
        "sky()",
        "p = box(1,1,1) | light()",
    ] {
        let e = pipe_err(src);
        assert!(
            e.contains("sculta render --camera")
                && e.contains("Jolteon")
                && !e.contains("did you mean"),
            "{src} -> {e}"
        );
        assert!(
            e.contains("accepted:") && e.lines().count() == 1,
            "{src} -> {e}"
        );
    }
}

#[test]
fn pipe_unknown_names_get_a_suggestion_and_a_verified_fix() {
    // One slip in a name: the message ends with the corrected line, and needs no list of names.
    for (typo, kind, wrong, right) in [
        ("p = sphre(2)", "function", "sphre", "sphere"),
        ("p = box(4,3,2) | shel(0.2)", "pipeline op", "shel", "shell"),
    ] {
        let message = pipe_err(typo);
        assert!(message.contains(&format!("unknown {kind} '{wrong}'")), "{message}");
        assert!(message.contains(&format!("did you mean '{right}'")), "{message}");
        let fix = format!("; fix: {}", typo.replace(wrong, right));
        assert!(message.ends_with(&fix), "{message}");
        assert!(!message.contains("accepted:") && message.lines().count() == 1, "{message}");
    }

    // A name like no other gets the list of names instead, each of them once.
    let message = pipe_err("p = qqwv(2)");
    assert!(message.contains("unknown function 'qqwv'") && !message.contains("fix:"), "{message}");
    let (_, list) = message.split_once("accepted: ").expect("a list of accepted names");
    let mut names: Vec<&str> = list.split(", ").collect();
    let listed = names.len();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), listed, "some name is listed twice: {message}");

    // Known functions with wrong arguments say which function and which argument.
    for (call, parts) in [
        ("cone(1, 0.5)", &["cone()", "missing argument 'h'"][..]),
        ("sphere(\"wide\")", &["sphere()", "expected number"]),
        ("cyl(1, 2, colour=3)", &["cyl()", "unknown keyword argument 'colour'", "valid:"]),
    ] {
        let message = pipe_err(&format!("p = {call}"));
        for part in parts {
            assert!(message.contains(part), "{call} lacks {part:?}: {message}");
        }
    }
}

#[test]
fn pipe_load_of_a_step_file_names_the_sculta_cad_import() {
    // Core load() reads .glb, .obj and .stl. STEP import lives in the opt-in sculta-cad, so the
    // error names the command that turns the file into something load() reads.
    for ext in ["step", "STP"] {
        let path =
            std::env::temp_dir().join(format!("sculta_load_step_{}.{ext}", std::process::id()));
        std::fs::write(&path, "ISO-10303-21;\nEND-ISO-10303-21;\n").expect("write the STEP file");
        let e = pipe_err(&format!("p = load({:?})", path.to_string_lossy()));
        let _ = std::fs::remove_file(&path);
        assert!(
            e.contains(
                "(supported: .glb, .gltf, .obj, .stl, .3mf, .ply, .off, .usda, .usdz, .dae, .amf, .x3d, .wrl, .fbx, .vox, .dxf, .svg)"
            ),
            "{e}"
        );
        assert!(e.contains("sculta-cad import-step"), "{e}");
    }
}

#[test]
fn sandbox_step_load_points_to_a_glb_without_requesting_a_step_upload() {
    let mut scene = Scene::new();
    scene.allow_fs_import = false;
    for ext in ["STEP", "stp"] {
        let src = format!("p = load(\"plate.{ext}\")");
        let err = eval_script(&mut scene, Dialect::Pipe, &src).unwrap_err();
        assert!(
            err.contains("filesystem import disabled") && err.contains("sculta-cad import-step"),
            "{err}"
        );
        assert!(!err.contains("upload 'plate."), "{err}");
    }
    let err = eval_script(&mut scene, Dialect::Pipe, "p = load(\"plate.glb\")").unwrap_err();
    assert!(
        err.contains("upload 'plate.glb'") && !err.contains("sculta-cad"),
        "{err}"
    );
}

#[test]
fn pipe_passes_on_what_the_kernel_refuses() {
    assert!(pipe_err("p = text3d(\"A\u{4f60}\", height=0.5, depth=0.1)")
        .contains("text3d: unsupported character"));
    for (src, needle) in [
        ("p = revolve([(-1,0),(1,0),(1,1)])", "negative radius"),
        ("p = box(2,2,1) | inset(top, 5)", "does not fit"),
        ("p = box(2,2,1) | inset(top, 0)", "inset: amount"),
        ("p = box(2,2,1) | extrude(top, -2)", "extrude:"),
        ("p = tube([(0,0,0),(1,0,0),(0,0.05,0)], r=0.2)", "tube:"),
        ("p = box(2,2,2) | cut(box(3,3,3))", "empty result"),
    ] {
        let e = pipe_err(src);
        assert!(e.contains(needle), "{src} -> {e}");
    }
}

#[test]
fn pipe_open_imported_surface_points_to_solidify() {
    // A one-triangle OBJ has three boundary edges and no cutter: the hint must not talk about one.
    let mut s = strict_scene();
    s.insert_asset(
        "sheet.obj",
        b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n".to_vec(),
    );
    let load = r#"p = load("sheet.obj")"#;
    let e = eval_script(&mut s, Dialect::Pipe, load).unwrap_err();
    assert!(
        e.contains("B=3") && e.contains("| solidify(t)") && !e.contains("cutter"),
        "{e}"
    );
    assert!(s.part_names().is_empty());

    eval_script(&mut s, Dialect::Pipe, &format!("{load} | solidify(0.05)")).unwrap();
    assert_eq!(s.part_names(), ["p"]);
}

#[test]
fn pipe_radial_rejects_an_axis_that_is_not_a_letter() {
    // radial(axis=) used to read any value that is not a string, and "", as z. A bare x, y or z
    // that names a variable or part is that value, so the message says what it got.
    for (src, needle) in [
        ("p = box(1,1,1) | radial(4, r=2, axis=5)", "line 1: | radial(): invalid axis: got 5, not x, y or z"),
        ("p = box(1,1,1) | pattern_radial(4, r=2, axis=(1,0,0))", "pattern_radial(): invalid axis: got a list"),
        ("p = box(1,1,1) | radial(4, r=2, axis=true)", "radial(): invalid axis: got true"),
        ("p = box(1,1,1) | radial(4, r=2, axis=\"\")", "radial(): invalid axis '' (use x, y, z)"),
        (
            "z = 2\np = box(1,1,1) | radial(4, r=2, axis=z)",
            "line 2: | radial(): invalid axis: got 2, not x, y or z (quote the axis if a variable or part has that name)",
        ),
        ("x = box(1,1,1)\np = box(1,1,1) | radial(4, r=2, axis=x)", "radial(): invalid axis: got a mesh"),
    ] {
        let e = pipe_err(src);
        assert!(e.contains(needle), "{src} -> {e}");
        assert_eq!(e.lines().count(), 1, "{src} -> {e}");
    }
}

#[test]
fn pipe_deform_rejects_an_axis_that_is_not_a_letter() {
    // deform(axis=) did the same. Its 2nd positional argument is the axis, so deform("bend", 60)
    // used to drop the 60 and bend 45 degrees around z.
    for (src, needle) in [
        (
            "p = box(0.4,0.4,3) | deform(\"bend\", axis=5, angle=60)",
            "line 1: | deform(): invalid axis: got 5, not x, y or z",
        ),
        (
            "p = box(0.4,0.4,3) | deform(\"bend\", 60)",
            "deform(): invalid axis: got 60",
        ),
        (
            "p = box(0.4,0.4,3) | deform(\"twist\", axis=(1,0,0))",
            "deform(): invalid axis: got a list",
        ),
        (
            "p = box(0.4,0.4,3) | deform(\"taper\", axis=\"\")",
            "deform(): invalid axis '' (use x, y, z)",
        ),
        (
            "x = 1\np = box(0.4,0.4,3) | deform(\"bend\", axis=x)",
            "line 2: | deform(): invalid axis: got 1, not x, y or z",
        ),
        (
            "p = box(2,0.4,0.4) | deform(\"curve\", path=[(0,0,0),(2,0,0)], axis=5)",
            "deform(): invalid axis: got 5",
        ),
        (
            "p = box(2,0.4,0.4) | deform(\"curve\", [(0,0,0),(2,0,0)], true)",
            "deform(): invalid axis: got true",
        ),
    ] {
        let e = pipe_err(src);
        assert!(e.contains(needle), "{src} -> {e}");
        assert_eq!(e.lines().count(), 1, "{src} -> {e}");
    }
}

#[test]
fn pipe_deform_rejects_an_unknown_axis_letter() {
    // radial, mirror and align already refused a letter other than x, y or z; deform bent,
    // twisted, tapered and warped along z instead.
    for src in [
        "p = box(0.4,0.4,3) | deform(\"bend\", axis=\"q\", angle=60)",
        "p = box(0.4,0.4,3) | deform(\"twist\", \"q\", 90)",
        "p = box(0.4,0.4,3) | deform(\"taper\", axis=\"q\", factor=-0.5)",
        "p = box(2,0.4,0.4) | deform(\"curve\", [(0,0,0),(2,0,0)], \"q\")",
        "p = box(2,0.4,0.4) | deform(\"curve\", path=[(0,0,0),(2,0,0)], axis=\"q\")",
    ] {
        let e = pipe_err(src);
        assert!(
            e.contains("line 1: | deform(): invalid deform axis 'q' (use x, y, z)"),
            "{src} -> {e}"
        );
        assert_eq!(e.lines().count(), 1, "{src} -> {e}");
    }
}

#[test]
fn valid_radial_and_deform_axes_still_orient_the_part() {
    // radial(4, r=2) of a unit cube spans 5 x 5 across its axis and 1 along it. Twisting a
    // 0.4 x 0.4 bar 90 degrees turns its ends 45 degrees each way, so it is 0.4*sqrt(2) across
    // and keeps its length. A curve warp of such a bar along a straight path as long as the bar
    // leaves its size as it was. Axes take either case and, as in mirror and align, only their
    // first letter counts.
    let d = 0.4 * 2f64.sqrt();
    for (src, want) in [
        ("p = box(1,1,1) | radial(4, r=2)", [5.0, 5.0, 1.0]),
        ("p = box(1,1,1) | radial(4, r=2, axis=x)", [1.0, 5.0, 5.0]),
        (
            "p = box(1,1,1) | radial(4, r=2, axis=\"Y\")",
            [5.0, 1.0, 5.0],
        ),
        (
            "p = box(1,1,1) | pattern_radial(4, 2, axis=\"xq\")",
            [1.0, 5.0, 5.0],
        ),
        (
            "p = box(0.4,0.4,3) | deform(\"twist\", angle=90)",
            [d, d, 3.0],
        ),
        (
            "p = box(3,0.4,0.4) | deform(\"twist\", axis=x, angle=90)",
            [3.0, d, d],
        ),
        (
            "p = box(0.4,3,0.4) | deform(\"twist\", \"Y\", 90)",
            [d, 3.0, d],
        ),
        (
            "p = box(3,0.4,0.4) | deform(\"twist\", axis=\"xq\", angle=90)",
            [3.0, d, d],
        ),
        (
            "p = box(2,0.4,0.4) | deform(\"curve\", [(0,0,0),(2,0,0)], \"x\")",
            [2.0, 0.4, 0.4],
        ),
        (
            "p = box(0.4,2,0.4) | deform(\"curve\", path=[(0,0,0),(0,2,0)], axis=y)",
            [0.4, 2.0, 0.4],
        ),
        (
            "p = box(0.4,0.4,2) | deform(\"curve\", path=[(0,0,0),(0,0,2)])",
            [0.4, 0.4, 2.0],
        ),
    ] {
        let mut s = strict_scene();
        if let Err(e) = eval_script(&mut s, Dialect::Pipe, src) {
            panic!("{src} -> {e}");
        }
        let got = sculta_core::MeshInvariants::compute(s.get_part("p").unwrap()).size;
        assert!(
            (0..3).all(|i| (got[i] - want[i]).abs() < 1e-9),
            "{src} -> size {got:?}, want {want:?}"
        );
    }
}

#[test]
fn compact_reports_stray_tokens_and_unknown_names() {
    for (src, needle) in [
        (
            "new a box 1 1 1\nmov a 1 2 3 4",
            "mov: unexpected trailing token '4'",
        ),
        (
            "new a box 1 1 1\nscl a 1 2 3 4",
            "scl: unexpected trailing token",
        ),
        (
            "new a box 1 1 1\nshl a 0.1 open extra",
            "shl: unexpected trailing token 'extra'",
        ),
        (
            "new a box 1 1 1\nshl a 0.1 opn",
            "shl: expected open or closed",
        ),
        (
            "new a box 1 1 1\nins a top 0.1 0.1 9",
            "ins: unexpected trailing token",
        ),
        (
            "new a box 1 1 1\nsubdiv a 1 2",
            "subdiv: unexpected trailing token",
        ),
        (
            "new a box 1 1 1\nsubdiv a -1",
            "subdiv: n must be a whole number",
        ),
        (
            "new a box 1 1 1\nbev a all 0.1 2.5",
            "bev: segs must be a whole number",
        ),
        ("new a box 1 1 1\nmir a xyz", "mir: invalid axis 'xyz'"),
        (
            "new a box 1 1 1\nmir a x y",
            "mir: unexpected trailing token",
        ),
        ("new a box 1 1 1\nz0 a 1 2", "z0: unexpected trailing token"),
        (
            "new a box 1 1 1\nundo now",
            "undo: unexpected trailing token",
        ),
        ("new a box 1 1 1 9", "unexpected trailing token '9'"),
        ("new a box 1 1 1\nfrob a 1", "unknown command 'frob' (accepted:"),
        ("new a bx 1 1 1", "unknown primitive 'bx'"),
    ] {
        let e = compact_err(src);
        assert!(e.contains(needle), "{src} -> {e}");
        assert_eq!(e.lines().count(), 1, "{src} -> {e}");
    }

    let mut s = strict_scene();
    eval_script(
        &mut s,
        Dialect::Compact,
        "new a box 2 2 1\nmov a 1 2 3\nshl a 0.1 closed\nmir a x",
    )
    .unwrap();
}

#[test]
fn pipe_rejects_an_axis_other_than_x_y_z() {
    // cyl/cone/pipe reject any axis but x, y or z, as mirror("q") and align("q", ...) do, instead of
    // building the part along z. A bare x, y or z that names a variable or part is that value, so
    // the message says what it got and to quote the axis.
    for (src, needle) in [
        ("p = cyl(0.5, 2, axis=\"q\")", "line 1: cyl(): invalid axis 'q' (use x, y, z)"),
        ("p = cyl(0.5, 2, axis=\"xx\")", "cyl(): invalid axis 'xx'"),
        ("p = cyl(0.5, 2, 32, \"Q\")", "cyl(): invalid axis 'Q'"),
        ("p = cyl(0.5, 2, axis=5)", "cyl(): invalid axis: got 5, not x, y or z"),
        (
            "x = 2\np = cyl(0.5, 2, axis=x)",
            "line 2: cyl(): invalid axis: got 2, not x, y or z (quote the axis if a variable or part has that name)",
        ),
        ("z = box(1)\np = cyl(0.5, 2, axis=z)", "line 2: cyl(): invalid axis: got a mesh, not x, y or z"),
        ("p = cyl(0.5, 2, axis=(1,0,0))", "cyl(): invalid axis: got a list, not x, y or z"),
        ("p = cone(0.5, 0.25, 2, axis=\"q\")", "cone(): invalid axis 'q'"),
        ("p = pipe(0.5, 0.25, 2, axis=\"q\")", "pipe(): invalid axis 'q'"),
        ("p = pipe(0.5, 0.25, 2, 32, \"q\")", "pipe(): invalid axis 'q'"),
    ] {
        let e = pipe_err(src);
        assert!(e.contains(needle), "{src} -> {e}");
        assert_eq!(e.lines().count(), 1, "{src} -> {e}");
    }
}

#[test]
fn compact_rejects_an_axis_other_than_x_y_z() {
    // `ax` takes x, y or z (any case) like the inline axis token; any other token or a missing
    // value is an error instead of a part left on z.
    for (src, needle) in [
        (
            "new a cyl 0.5 2 ax q",
            "line 1: ax: invalid axis 'q' (usage: ax x|y|z)",
        ),
        ("new a cyl 0.5 2 ax xq", "ax: invalid axis 'xq'"),
        (
            "new a box 2 2 2\nsub a cyl 0.3 3 ax q",
            "line 2: ax: invalid axis 'q'",
        ),
        ("new a cyl 0.5 2 ax", "line 1: ax requires x|y|z"),
    ] {
        let e = compact_err(src);
        assert!(e.contains(needle), "{src} -> {e}");
        assert_eq!(e.lines().count(), 1, "{src} -> {e}");
    }
}

#[test]
fn valid_primitive_axes_orient_the_part() {
    // cyl(0.5, 2) is 1 x 1 x 2 along z; axis x lays it along x and axis y along y, in any case.
    // cone's 4th positional argument is segs, not an axis.
    for (dialect, src, want) in [
        (Dialect::Pipe, "p = cyl(0.5, 2)", [1.0, 1.0, 2.0]),
        (Dialect::Pipe, "p = cyl(0.5, 2, axis=z)", [1.0, 1.0, 2.0]),
        (Dialect::Pipe, "p = cyl(0.5, 2, axis=x)", [2.0, 1.0, 1.0]),
        (
            Dialect::Pipe,
            "p = cyl(0.5, 2, axis=\"X\")",
            [2.0, 1.0, 1.0],
        ),
        (Dialect::Pipe, "p = cyl(0.5, 2, 32, \"y\")", [1.0, 2.0, 1.0]),
        (Dialect::Pipe, "p = cone(0.5, 0.25, 2, 16)", [1.0, 1.0, 2.0]),
        (
            Dialect::Pipe,
            "p = cone(0.5, 0.25, 2, axis=y)",
            [1.0, 2.0, 1.0],
        ),
        (
            Dialect::Pipe,
            "p = pipe(0.5, 0.25, 2, 32, \"x\")",
            [2.0, 1.0, 1.0],
        ),
        (Dialect::Compact, "new p cyl 0.5 2 ax x", [2.0, 1.0, 1.0]),
        (Dialect::Compact, "new p cyl 0.5 2 ax Y", [1.0, 2.0, 1.0]),
        (Dialect::Compact, "new p cyl 0.5 2 x", [2.0, 1.0, 1.0]),
    ] {
        let mut s = strict_scene();
        if let Err(e) = eval_script(&mut s, dialect, src) {
            panic!("{src} -> {e}");
        }
        let got = sculta_core::MeshInvariants::compute(s.get_part("p").unwrap()).size;
        assert!(
            (0..3).all(|i| (got[i] - want[i]).abs() < 1e-9),
            "{src} -> size {got:?}, want {want:?}"
        );
    }
}

#[test]
fn pipe_clamps_zero_loft_segments_without_enabling_exact_mode() {
    let rings = "[(0,[(0,0),(4,0),(4,4),(0,4)]),(5,[(0,0),(4,0),(2,4)])]";
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let obs = eval_script(
        &mut scene,
        Dialect::Pipe,
        &format!("p = loft({rings}, segs=0)"),
    )
    .expect("mixed rings should resample at the minimum count");
    assert!(obs
        .warnings
        .iter()
        .any(|w| w.contains("segs=0 clamped to 8")));
    assert_eq!(scene.get_part("p").expect("loft").verts.len(), 16);

    let err = pipe_err(&format!("p = loft({rings}, exact=true)"));
    assert!(err.contains("same vertex count"), "{err}");
}

#[test]
fn pipe_rejects_duplicate_loft_elevations() {
    let e = pipe_err(
        "p = loft([(0,[(-1,-1),(1,-1),(1,1),(-1,1)]),(1,[(-1,-1),(1,-1),(1,1),(-1,1)]),(1,[(-1,-1),(1,-1),(1,1),(-1,1)])])",
    );
    assert!(
        e.contains("distinct section elevations") && e.contains("z=1 is repeated"),
        "{e}"
    );
}

#[test]
fn pipe_counts_must_be_whole_and_not_negative() {
    let on_box = [
        "subsurf(-1)",
        "subsurf(1.5)",
        "array(2.5,(2,0,0))",
        "radial(-2)",
        "bevel(vertical, 0.1, segs=-3)",
        "bevel(vertical, 0.1, segs=2.5)",
    ];
    let calls = ["cyl(1,1,segs=-5)", "cyl(1,1,segs=12.5)", "cyl(1,1,12.5)"];
    let piped = on_box.iter().map(|op| format!("p = box(1,1,1) | {op}"));
    for src in piped.chain(calls.iter().map(|call| format!("p = {call}"))) {
        let e = pipe_err(&src);
        assert!(e.contains("whole numbers"), "{src} -> {e}");
    }
}

#[test]
fn pipe_spec_kwargs_extrude2d_z0_and_readable_syntax_errors() {
    let mut s = strict_scene();
    // SPEC_PIPE short kwarg aliases must evaluate cleanly.
    eval_script(
        &mut s,
        Dialect::Pipe,
        "b = thread(r0=0.3, r1=0.4, pitch=0.15, turns=4)\nsection(p=b, z=0.0)\ndel(tag=\"b\")",
    )
    .unwrap();
    assert!(s.part_names().is_empty());

    // extrude2d(z0=..., z1=...) respects extrusion bounds without double-shifting Z.
    eval_script(
        &mut s,
        Dialect::Pipe,
        "e = extrude2d([(0,0),(1,0),(1,1),(0,1)], z0=5, z1=2)",
    )
    .unwrap();
    let bb = s.get_part("e").unwrap().aabb();
    assert!(
        (bb.min.z - 2.0).abs() < 1e-9 && (bb.max.z - 5.0).abs() < 1e-9,
        "bbox={bb:?}"
    );

    // Parser syntax errors use readable token descriptions, not internal enum names.
    let err = pipe_err("a = box(1, 1");
    assert!(
        err.contains("expected ')'") && err.contains("end of input"),
        "err={err}"
    );
}

#[test]
fn pipe_nesting_limit_names_the_depth_a_script_can_write() {
    let err = pipe_err(&format!("x = {}1{}", "(".repeat(200), ")".repeat(200)));
    let deep: usize = err
        .split("about ")
        .nth(1)
        .and_then(|rest| rest.split(" deep").next())
        .and_then(|n| n.parse().ok())
        .unwrap_or_else(|| panic!("no 'about N deep' in: {err}"));
    for (open, close) in [("(", ")"), ("[", "]"), ("abs(", ")")] {
        let nested = |n: usize| format!("x = {}1{}", open.repeat(n), close.repeat(n));
        let mut s = Scene::new();
        if let Err(e) = eval_script(&mut s, Dialect::Pipe, &nested(deep)) {
            panic!("{deep} levels of {open} should evaluate: {e}");
        }
        assert!(
            pipe_err(&nested(deep + 1)).contains("nesting exceeds limit"),
            "{open} x {}",
            deep + 1
        );
    }
}

#[test]
fn pipe_rejects_non_finite_numbers_where_they_are_written() {
    // `1e999` overflows f64 to inf, and so does `deg()` of a huge value. Strict mode let that reach
    // a material colour (a bare `inf` in the GLB JSON, which no loader can parse) and only caught it
    // in vertices later, as an opaque `NaN=8` invariant failure.
    for (src, needle) in [
        ("x = 1e999", "line 1: non-finite number '1e999'"),
        (
            "p = box(1,1,1) | color(1e999, 0, 0)",
            "line 1: non-finite number '1e999'",
        ),
        (
            "p = box(1,1,1) | move(1e999, 0, 0)",
            "line 1: non-finite number '1e999'",
        ),
        (
            "p = box(1,1,1) | color(deg(1e308), 0, 0)",
            "deg: non-finite",
        ),
    ] {
        let e = pipe_err(src);
        assert!(e.contains(needle), "{src} -> {e}");
        assert_eq!(e.lines().count(), 1, "{src} -> {e}");
    }
}

#[test]
fn compact_rejects_non_finite_numbers_and_shorthand_operands() {
    // `inf`, `nan` and `1e999` all parse as f64, and `1/inf` used to become a silent 0.
    for (src, needle) in [
        (
            "new a box 1 1 1\nmov a inf 0 0",
            "line 2: non-finite number 'inf'",
        ),
        (
            "new a box 1 1 1\nmov a nan 0 0",
            "line 2: non-finite number 'nan'",
        ),
        (
            "new a box 1 1 1\nmov a 1e999 0 0",
            "line 2: non-finite number '1e999'",
        ),
        (
            "new a box 1 1 1\nmov a 1/inf 0 0",
            "line 2: non-finite number '1/inf'",
        ),
        (
            "new a box 1 1 1 @ 1/0 0 0",
            "line 1: non-finite number '1/0'",
        ),
        (
            "new a box 1 1 1 @ 0*inf 0 0",
            "line 1: non-finite number '0*inf'",
        ),
    ] {
        let e = compact_err(src);
        assert!(e.contains(needle), "{src} -> {e}");
        assert_eq!(e.lines().count(), 1, "{src} -> {e}");
    }
}

#[test]
fn finite_numbers_still_parse_in_every_notation() {
    let mut s = strict_scene();
    eval_script(
        &mut s,
        Dialect::Pipe,
        "p = box(1e0, 1.5e-1, 2E+0) | move(deg(1), 0, 0)",
    )
    .unwrap();
    let inv = sculta_core::MeshInvariants::compute(s.get_part("p").unwrap());
    assert!(
        (inv.volume - 0.3).abs() < 1e-9,
        "1 x 0.15 x 2 box, got vol={}",
        inv.volume
    );
    assert!(
        (inv.bbox_min[0] - 56.795_779_5).abs() < 1e-6,
        "moved by deg(1), got x={}",
        inv.bbox_min[0]
    );

    let mut s = strict_scene();
    eval_script(&mut s, Dialect::Compact, "new a box 1e0 2/4 3*0.5").unwrap();
    let inv = sculta_core::MeshInvariants::compute(s.get_part("a").unwrap());
    assert!(
        (inv.volume - 0.75).abs() < 1e-9,
        "1 x 0.5 x 1.5 box, got vol={}",
        inv.volume
    );
}

#[test]
fn pipe_vcolor_and_bake_color_export_glb_color0() {
    let mut s = strict_scene();
    eval_script(
        &mut s,
        Dialect::Pipe,
        "rock = sphere(1.0) | vcolor(low=(0.2,0.25,0.3), high=(0.7,0.75,0.8), sun=(0.4,-0.5,0.8), steps=3, ao=0.3)\n\
         cap = box(1,1,1) | bake_color((0.9,0.4,0.2), faces=\"top\")",
    )
    .expect("vcolor & bake_color in pipe");
    assert!(s.get_invariants("rock").expect("rock inv").watertight);
    let rock = s.get_part("rock").expect("rock");
    assert!(rock.faces.iter().all(|f| f.colors.len() == f.verts.len()));

    let err = pipe_err("p = box(1,1,1) | vcolor(low=(0.1,0.2,0.3))");
    assert!(err.contains("both low= and high="), "{err}");
    let err = pipe_err("p = box(1,1,1) | vcolor(steps=1)");
    assert!(err.contains("steps must be 0"), "{err}");
}

#[test]
fn pipe_warns_when_mat_with_only_a_name_does_not_reuse_the_material() {
    let eval = |s: &mut Scene, src: &str| {
        eval_script(s, Dialect::Pipe, src)
            .unwrap()
            .warnings
            .join(" | ")
    };
    let wood = "a = box(1,1,1) | mat(\"wood\", color=(0.6,0.4,0.2))";

    // mat("wood") with only the name makes a second, grey "wood"; the export would carry both.
    let mut s = strict_scene();
    let w = eval(
        &mut s,
        &format!("{wood}\nb = box(1,1,1, at=(2,0,0)) | mat(\"wood\")"),
    );
    assert!(w.contains("line 2: mat(\"wood\") with only a name creates a default material. To reuse the material on a"), "{w}");
    assert_eq!(
        s.part_names(),
        vec!["a".to_string(), "b".to_string()],
        "a warning, not an error"
    );

    // In either order, on one part, in the call form, and in a later eval of the same scene.
    for (setup, src, owner) in [
        ("", "b = box(1,1,1) | mat(\"wood\")\na = box(1,1,1, at=(2,0,0)) | mat(\"wood\", color=(0.6,0.4,0.2))", "on a"),
        ("", "c = box(1,1,1) | mat(\"wood\", color=(1,0,0), faces=\"top\") | mat(\"wood\", faces=\"side\")", "on c"),
        ("", "a = box(1,1,1) | mat(\"wood\", color=(0.6,0.4,0.2))\nb = mat(box(1,1,1, at=(2,0,0)), \"wood\")", "on a"),
        (wood, "b = box(1,1,1, at=(2,0,0)) | mat(\"wood\")", "on a"),
    ] {
        let mut s = Scene::new();
        if !setup.is_empty() {
            eval(&mut s, setup);
        }
        let w = eval(&mut s, src);
        assert!(w.contains("with only a name") && w.contains(owner), "{src:?} -> {w}");
    }

    let repeated =
        format!("{wood}\nb = box(1,1,1) | mat(\"wood\")\nc = box(1,1,1) | material(name=\"wood\")");
    let w = eval(&mut Scene::new(), &repeated);
    assert_eq!(w.matches("with only a name").count(), 1, "{w}");

    // Only definitions referenced by final faces count.
    for edit in [
        r#"mat("wood") | mat("steel")"#,
        r#"mat("wood", faces="missing")"#,
        "mat(\"wood\")\ndel(\"b\")",
        "mat(\"wood\")\na = box(1,1,1)",
    ] {
        let w = eval(
            &mut Scene::new(),
            &format!("{wood}\nb = box(1,1,1) | {edit}"),
        );
        assert!(!w.contains("with only a name"), "{edit:?} -> {w}");
    }

    // Repeated arguments, name-only twice, other names, a redefined part and palette
    // variants of one name (a macro taking a colour) stay quiet.
    for src in [
        "a = box(1,1,1) | mat(\"mat\", color=(1,0,0))\nb = box(1,1,1) | mat()",
        "a = box(1,1,1) | mat(\"wood\", color=(0.6,0.4,0.2))\nb = box(1,1,1, at=(2,0,0)) | mat(\"wood\", color=(0.6,0.4,0.2))",
        "a = box(1,1,1) | mat(\"wood\")\nb = box(1,1,1, at=(2,0,0)) | mat(\"wood\")",
        "a = box(1,1,1) | mat(\"wood\", color=(0.6,0.4,0.2))\nb = box(1,1,1, at=(2,0,0)) | mat(\"steel\")",
        "a = box(1,1,1) | mat(\"wood\", color=(0.6,0.4,0.2))\na = box(1,1,1) | mat(\"wood\")",
        "def book(c) = box(1,1,1) | mat(\"book\", color=c)\nb1 = book((1,0,0))\nb2 = book((0,0,1)) | move(2,0,0)",
    ] {
        let w = eval(&mut Scene::new(), src);
        assert!(!w.contains("mat("), "{src:?} -> {w}");
    }

    // A later eval that assigns no material does not repeat the warning.
    let w = eval(&mut s, "d = sphere(0.5, at=(4,0,0))");
    assert!(!w.contains("mat("), "{w}");
}

#[test]
fn one_leading_byte_order_mark_is_ignored() {
    let accepted = [
        (Dialect::Pipe, "\u{feff}p = box(1,2,3)"),
        (Dialect::Compact, "\u{feff}new p box 1 2 3"),
    ];
    for (dialect, src) in accepted {
        let mut s = strict_scene();
        eval_script(&mut s, dialect, src).unwrap_or_else(|e| panic!("{src:?} -> {e}"));
        assert_eq!(s.part_names(), vec!["p".to_string()], "{src:?}");

        let twice = refusal(dialect, &format!("\u{feff}{src}"));
        assert!(twice.contains("line 1:"), "{twice}");
    }
    let later = pipe_err("p = box(1,2,3)\n\u{feff}q = p");
    assert!(later.contains("line 2:"), "{later}");
    let later = compact_err("new p box 1 2 3\n\u{feff}del p");
    assert!(later.contains("line 2:"), "{later}");
}

#[test]
fn too_small_boxes_are_told_the_limit_everywhere() {
    let direct = strict_scene()
        .add_box("p", 1.0, 1.0, 1e-9, sculta_core::math::Vec3::ZERO)
        .expect_err("the limit itself is refused")
        .to_string();
    for err in [
        pipe_err("p = box(1e-12, 1, 1)"),
        compact_err("new p box 1 1e-9 1"),
        direct,
    ] {
        assert!(
            err.contains("box requires finite dimensions > 1e-9"),
            "{err}"
        );
        assert!(
            err.contains("sx=") && err.contains("sy=") && err.contains("sz="),
            "{err}"
        );
    }
}

#[test]
fn pipe_line_continuations_accept_lf_and_crlf_and_track_lines() {
    let lf = "p = box(1, 1, 1) \\\n  | bevel(vertical, 0.1)\n";
    let crlf = "p = box(1, 1, 1) \\\r\n  | bevel(vertical, 0.1)\r\n";

    let mut s_lf = Scene::new();
    s_lf.strict_manifold = true;
    eval_script(&mut s_lf, Dialect::Pipe, lf).expect("LF line continuation");
    let m_lf = s_lf.get_part("p").expect("LF part present");

    let mut s_crlf = Scene::new();
    s_crlf.strict_manifold = true;
    eval_script(&mut s_crlf, Dialect::Pipe, crlf).expect("CRLF line continuation");
    let m_crlf = s_crlf.get_part("p").expect("CRLF part present");

    assert_eq!(m_lf.verts.len(), m_crlf.verts.len());
    assert_eq!(m_lf.faces.len(), m_crlf.faces.len());

    let err_lf = pipe_err("p = box(1, 1, 1) \\\n  | nope()");
    let err_crlf = pipe_err("p = box(1, 1, 1) \\\r\n  | nope()");
    assert!(err_lf.contains("line 2:"), "{err_lf}");
    assert!(err_crlf.contains("line 2:"), "{err_crlf}");
}

#[test]
fn issue_819_bend_multi_shell_arrays_stay_outward_under_strict() {
    let mut s = strict_scene();
    eval_script(
        &mut s,
        Dialect::Pipe,
        r#"
# Two decks with a gap, bent about X. Deck centres are 0.665 below and 0.635 above the bend's
# neutral layer.
decks = box(4, 3, 0.1) | add(box(4, 3, 0.16, at=(0, 0, 1.3))) | deform("bend", axis=x, angle=90)
# Nine blades in a row along Z.
blades = box(0.5, 0.6, 0.06) | array(9, (0, 0, 0.4)) | deform("bend", axis=z, angle=90)
# A box with a closed cavity above its middle.
vault = box(4, 3, 3) | cut(box(2.4, 1.8, 1.6, at=(0, 0, 0.3))) | deform("bend", axis=x, angle=30)
"#,
    )
    .expect("strict multi-shell bend");

    // A layer at height h over the neutral one is bent on the radius R - h, where R = length / angle,
    // so its volume is multiplied by 1 - h / R. The bend is made of flat steps, and a full step of
    // angle a loses the factor sin(a) / a. The two bends by 90 degrees have 8 steps.
    let step_loss = (std::f64::consts::FRAC_PI_2 / 8.0).sin() / (std::f64::consts::FRAC_PI_2 / 8.0);

    let decks = s.get_part("decks").unwrap();
    let d_inv = sculta_core::invariants::MeshInvariants::compute(decks);
    assert!(d_inv.watertight && d_inv.non_manifold_edges == 0 && d_inv.boundary_edges == 0);
    let radius = 4.0 / std::f64::consts::FRAC_PI_2;
    let ideal = 12.0 * (0.1 * (1.0 + 0.665 / radius) + 0.16 * (1.0 - 0.635 / radius));
    assert!(
        d_inv.volume > 0.99 * step_loss * ideal && d_inv.volume < ideal,
        "decks vol={} ideal={ideal}",
        d_inv.volume
    );

    // The blades are centred on the neutral layer: 9 * 0.5 * 0.6 * 0.06.
    let blades = s.get_part("blades").unwrap();
    let b_inv = sculta_core::invariants::MeshInvariants::compute(blades);
    assert!(b_inv.watertight && b_inv.non_manifold_edges == 0 && b_inv.boundary_edges == 0);
    assert_eq!(b_inv.components, 9);
    assert!(
        b_inv.volume > 0.99 * step_loss * 0.162 && b_inv.volume < 0.162 * 1.001,
        "blades vol={}",
        b_inv.volume
    );

    // The box keeps 36, the cavity of 6.912 shrinks a little: its centre is 0.3 over the middle.
    let vault = s.get_part("vault").unwrap();
    let v_inv = sculta_core::invariants::MeshInvariants::compute(vault);
    let ideal = 36.0 - 6.912 * (1.0 - 0.3 * std::f64::consts::FRAC_PI_6 / 4.0);
    assert!(
        v_inv.watertight && v_inv.volume > 0.99 * ideal && v_inv.volume < 1.001 * ideal,
        "vault vol={} ideal={ideal}",
        v_inv.volume
    );
}

#[test]
fn issue_805_remesh_box_slab_cut_passes_strict_without_nudge() {
    // The ring spans z = 6.5..15.5. The cutter reaches far beyond it on every side but the lower one.
    for z in [8.7_f64, 11.1, 12.9] {
        let mut s = strict_scene();
        let code = format!(
            "hoop = torus(14, 4.5, segs=48) | move(3, -2, 11) | remesh(0.9)\n\
             lower = hoop | cut(box(90, 80, 60, at=(4, 1, {z} + 30)))"
        );
        let res = eval_script(&mut s, Dialect::Pipe, &code)
            .unwrap_or_else(|e| panic!("z={z} failed: {e}"));
        assert!(
            !res.boolean_approximate,
            "z={z} should cut exactly on the single slab plane without perturbation"
        );
        let lower = s.get_part("lower").unwrap();
        let inv = sculta_core::invariants::MeshInvariants::compute(lower);
        assert!(
            inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0 && inv.volume > 0.0,
            "z={z}: {inv:?}"
        );
    }
}

#[test]
fn issue_802_equal_radius_sphere_cut_on_cylinder_axis_passes_strict() {
    // Cylinder and ball have the same radius 0.75; the ball sits 0.5 inside one end of the axis.
    let cases = [
        "plug = cyl(0.75, 2.5) | cut(sphere(0.75), at=(0, 0, 0.75))",
        "plug = cyl(0.75, 2.5) | cut(sphere(0.75) | rot(90, 0, 0), at=(0, 0, 0.75))",
        "plug = cyl(0.75, 2.5) | cut(sphere(0.75) | rot(0, 90, 0), at=(0, 0, 0.75))",
        "plug = cyl(0.75, 2.5) | rot(90, 0, 0) | move(1.5, 0.4, -0.7) | cut(sphere(0.75) | rot(90, 0, 0) | move(1.5, -0.35, -0.7))",
    ];
    // pi R^2 H, less the ball without its cap of height c = 0.75 - 0.5 that lies outside.
    let (r, c) = (0.75_f64, 0.25_f64);
    let ball_inside = std::f64::consts::PI * (4.0 * r.powi(3) - c * c * (3.0 * r - c)) / 3.0;
    let expected = std::f64::consts::PI * r * r * 2.5 - ball_inside;
    for code in cases {
        let mut s = strict_scene();
        let res = eval_script(&mut s, Dialect::Pipe, code)
            .unwrap_or_else(|e| panic!("{code} failed: {e}"));
        assert!(
            !res.boolean_approximate,
            "{code} should pass without boolean approximation"
        );
        let mesh = s.get_part("plug").unwrap();
        let inv = sculta_core::invariants::MeshInvariants::compute(mesh);
        assert!(
            inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0,
            "{code}: {inv:?}"
        );
        assert!(
            (inv.volume - expected).abs() < 0.029 * expected,
            "{code}: unexpected vol={}, expected {expected}",
            inv.volume
        );
    }
}

#[test]
fn issue_830_similarity_transforms_carry_cached_checks_and_guard_huge_moves() {
    use sculta_core::boolean::OverlapCheck;

    // 1. Non-strict: observe populates caches; move/rot/uniform-scale preserve cached verdicts.
    let mut loose = Scene::new();
    loose.strict_manifold = false;
    eval_script(&mut loose, Dialect::Pipe, "p = box(1, 1, 1) | array(2, step=(3, 0, 0))").unwrap();
    let _ = loose.observe(0.0, None);
    eval_script(&mut loose, Dialect::Pipe, "p = p | move(1, 0, 0) | rot(0, 0, 45) | scale(2, 2, 2)").unwrap();
    let arc = loose.get_part("p").unwrap();
    let checks = loose.part_checks_for_arc("p", arc).unwrap();
    assert_eq!(checks, (Some(OverlapCheck::Clear), Some(OverlapCheck::Clear)));

    // 2. A move may close a gap by rounding alone, so a cached "no overlap" verdict cannot be kept
    //    for every distance. The two unit boxes are 3e-9 apart. Doubles near 2500 are 4.5e-13 apart
    //    and keep the gap; near 5e7 they are 7.5e-9 apart, and both faces round to 50000000.5.
    let mut s_ok = Scene::new();
    s_ok.strict_manifold = true;
    let pair = "p = box(1, 1, 1) | array(2, step=(1 + 3e-9, 0, 0))";
    eval_script(&mut s_ok, Dialect::Pipe, &format!("{pair} | move(2500, 0, 0)"))
        .expect("the gap survives a move by 2500");
    assert_eq!((5.0e7_f64 + 0.5) + 3e-9, 5.0e7 + 0.5);

    let mut s_fail = Scene::new();
    s_fail.strict_manifold = true;
    let err = eval_script(&mut s_fail, Dialect::Pipe, &format!("{pair} | move(50000000, 0, 0)"))
        .expect_err("a move by 5e7 closes the 3e-9 gap");
    assert!(err.contains("overlap"), "{err}");
}

#[test]
fn issue_764_subsurf_boolean_seam_creases_and_wrinkle_hint() {
    use sculta_core::invariants::LintOptions;
    use sculta_core::ops::count_sharp_dihedral_edges;

    // 1. Plain subsurf(1) after curved boolean emits seam-wrinkle warning + lint finding.
    let mut s_plain = Scene::new();
    s_plain.strict_manifold = true;
    let obs = eval_script(
        &mut s_plain,
        Dialect::Pipe,
        r#"
_blob = ellipsoid(1.3, 1.2, 1.1, segs=48, rings=24) | add(capsule(0.5, 1.2, segs=32) | rot(0, 40, 0), at=(1, 0.13, 0.35))
blob = _blob | subsurf(1)
"#,
    )
    .expect("plain subsurf is still manifold");
    assert!(
        obs.warnings.iter().any(|w| w.contains("crease=true") && w.contains("crease=20")),
        "expected subsurf seam wrinkle hint, got: {:?}",
        obs.warnings
    );
    let rep = s_plain.lint(LintOptions::default());
    assert!(
        rep.findings.iter().any(|f| f.code == "SUBSURF_SEAM_WRINKLE"),
        "expected SUBSURF_SEAM_WRINKLE lint finding, got: {:?}",
        rep.findings
    );

    // 2. subsurf(1, crease=true) auto-creases the boolean seam, where the bodies meet at about 55 deg (zero convex spikes).
    let mut s_creased = Scene::new();
    s_creased.strict_manifold = true;
    let obs_creased = eval_script(
        &mut s_creased,
        Dialect::Pipe,
        r#"
_blob = ellipsoid(1.3, 1.2, 1.1, segs=48, rings=24) | add(capsule(0.5, 1.2, segs=32) | rot(0, 40, 0), at=(1, 0.13, 0.35))
blob = _blob | subsurf(1, crease=true)
"#,
    )
    .expect("creased subsurf");
    let mesh = s_creased.get_part("blob").unwrap();
    let (conv, conc) = count_sharp_dihedral_edges(mesh, 15.0);
    assert_eq!(conv, 0, "crease=true should eliminate convex seam spikes (got {conv})");
    assert!(conc > 0, "seam crease loop should remain sharp");
    assert!(obs_creased.warnings.is_empty());
}

#[test]
fn issue_838_839_pipe_bevel_all_and_top_rim_hole_warning() {
    let mut s = strict_scene();
    let obs = eval_script(
        &mut s,
        Dialect::Pipe,
        r#"
_plate = extrude2d([(0, 0), (3, 0), (3, 1.25), (0, 1.25)], 0, 0.2, holes=[[(0.5, 0.375), (0.5, 0.875), (1.25, 0.875), (1.25, 0.375)]])
every = _plate | bevel(all, 0.02)
crisp = _plate | bevel(sharp, 0.02)
rim = _plate | bevel(top_rim, 0.02)
both = _plate | bevel(between(top, sides), 0.02)
"#,
    )
    .expect("eval holed plate bevels");
    let va = obs.parts["every"].volume;
    let vb = obs.parts["crisp"].volume;
    assert!((va - vb).abs() < 1e-6, "bevel(all) vol={va} must match bevel(sharp) vol={vb}");
    assert!(
        obs.warnings
            .iter()
            .any(|w| w.contains("top_rim skipped 1 hole rim") && w.contains("between(top, sides)")),
        "expected skipped-hole warning, got: {:?}",
        obs.warnings
    );
    let vc = obs.parts["rim"].volume;
    let vd = obs.parts["both"].volume;
    assert!(vd < vc, "between(top, sides) bevels both outer and hole rims");
}

#[test]
fn issue_850_851_852_pipe_facets_multi_section_and_grid_on() {
    // #851: multi-height section() with explicit list and standalone range(start, stop, step)
    let mut s = strict_scene();
    let obs = eval_script(
        &mut s,
        Dialect::Pipe,
        r#"
tower = loft([(0, [(-4,-4),(4,-4),(4,4),(-4,4)]), (10, [(-2,-2),(2,-2),(2,2),(-2,2)])])
areas = section(tower, z=[1, 5, 9])
zs = range(0, 10, 4)
section(tower, z=zs)
assert len(areas) == 3
assert areas[0] > areas[1]
assert areas[1] > areas[2]
"#,
    )
    .expect("multi-height section");
    // 3 heights from z=[1,5,9] + 3 heights from range(0,10,4) = [0,4,8]
    assert_eq!(obs.sections.len(), 6, "sections={:?}", obs.sections);
    assert_eq!(obs.text.matches("query: section(tower,").count(), 6, "{}", obs.text);
    assert!(obs.sections[0].report.area > obs.sections[1].report.area);
    let json = serde_json::to_value(&obs).expect("serialize obs");
    assert_eq!(json["sections"].as_array().unwrap().len(), 6);

    // #850: facets(points, faces, t=, tags=) mitred shell + per-face tags
    let mut s2 = Scene::new();
    s2.strict_manifold = true;
    let obs2 = eval_script(
        &mut s2,
        Dialect::Pipe,
        r#"
roof = facets(
  [(-2.4, 0, 2), (-2.4, 5.5, 2), (0, 0, 2.7), (0, 5.5, 2.7), (2.4, 0, 2), (2.4, 5.5, 2)],
  [(0, 2, 3, 1), (2, 4, 5, 3)], t=0.18, tags=["west", "east"])
  | mat("glass", color=(0.4, 0.7, 0.9), faces="west")
  | mat("metal", color=(0.5, 0.5, 0.55), faces="east")
"#,
    )
    .expect("facets roof");
    assert!(obs2.ok);
    assert!(obs2.parts["roof"].watertight);
    let roof_mesh = s2.get_part("roof").unwrap();
    assert!(roof_mesh.materials.iter().any(|m| m.name == "glass"));
    assert!(roof_mesh.materials.iter().any(|m| m.name == "metal"));

    // #852: grid_on(face, du=, dv=, w=, d=, origin=) on a vertical facade and on a roof facet
    let mut s3 = Scene::new();
    s3.strict_manifold = true;
    let obs3 = eval_script(
        &mut s3,
        Dialect::Pipe,
        r#"
facade = box(6, 0.4, 8, z0=0)
mullions = facade | grid_on(front, du=1.5, dv=2.5, w=0.07, d=0.2, origin=(0, 0, 0))
louvres = facade | grid_on(back, dv=1.0, w=0.05, d=0.15)
"#,
    )
    .expect("grid_on facade");
    assert!(obs3.ok);
    assert!(obs3.parts["mullions"].watertight);
    assert!(obs3.parts["louvres"].watertight);
}
