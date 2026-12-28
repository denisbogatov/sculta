//! Python habits that a first script brings along: `//`, list `+`, loops over lists, `for`.
use sculta_core::{MeshInvariants, Scene};
use sculta_lang::{eval_script, Dialect};
use sculta_lang::{SPEC_PIPE, SPEC_PIPE_GBNF};

fn strict_scene() -> Scene {
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    scene
}

/// Run a script in a strict scene. A refused script must leave nothing behind; if it does, that is
/// added to its error, which then matches no expectation.
fn run(script: &str) -> Result<Scene, String> {
    let mut scene = strict_scene();
    match eval_script(&mut scene, Dialect::Pipe, script) {
        Ok(_) => Ok(scene),
        Err(why) if scene.part_names().is_empty() => Err(why),
        Err(why) => Err(format!("LEFT {:?} BEHIND: {why}", scene.part_names())),
    }
}

/// The values of several expressions, all worked out in one script.
fn values<T: AsRef<str>>(expressions: &[T]) -> Vec<f64> {
    let lines = expressions.iter().enumerate().map(|(i, e)| format!("v{i} = {}\n", e.as_ref()));
    let script: String = lines.collect();
    let scene = run(&script).unwrap_or_else(|why| panic!("{why} in\n{script}"));
    (0..expressions.len()).map(|i| scene.get_scalar(&format!("v{i}")).expect("a number")).collect()
}

fn err(script: &str) -> String {
    run(script).err().unwrap_or_else(|| panic!("accepted: {script}"))
}
#[test]
fn double_slash_floors_like_python() {
    // Python's rule for floats: take off the remainder, which has the sign of the divisor, and only
    // then divide. So 1 // 0.1 is 9, for 0.1 is stored as a little more than a tenth.
    let python = |a: f64, b: f64| {
        let mut rest = a % b;
        if rest != 0.0 && (rest < 0.0) != (b < 0.0) {
            rest += b;
        }
        // Adding zero turns -0 into 0, the only zero that the language gives.
        ((a - rest) / b).round() + 0.0
    };
    let (mut quotients, mut expected) = (Vec::new(), Vec::new());
    for a in [0.0, -0.0, 0.3, 1.0, 7.0, 7.5, 100.0] {
        for b in [0.1, 0.25, 2.0, 3.0, 7.0] {
            for (a, b) in [(a, b), (-a, b), (a, -b), (-a, -b)] {
                quotients.push(format!("({a:?}) // ({b:?})"));
                expected.push(python(a, b));
            }
        }
    }
    for ((quotient, got), want) in quotients.iter().zip(values(&quotients)).zip(expected) {
        assert_eq!(got.to_bits(), want.to_bits(), "{quotient} is {got:?}, not {want:?}");
    }

    // Spot checks against a Python prompt. It binds like `*` and `/`, from left to right, and
    // closer than `+` but not as close as a sign.
    let known = ["7 // 2", "-7 // 2", "1.0 // 0.1", "-1.0 // 0.1", "1 + 7 // 2", "8 / 2 // 2", "7 // 2 * 3", "9 - 7 // -2"];
    assert_eq!(values(&known), [3.0, -4.0, 9.0, -10.0, 4.0, 2.0, 9.0, 13.0]);
}

#[test]
fn double_slash_starts_no_comment() {
    let advice = "'//' is floor division, not a comment; start comments with '#'";
    let by_zero = "arithmetic: '//' by zero";
    for (script, line, why) in [
        ("// a lid\nv = 1", 1, advice),
        ("v = 1\nw = 2\n    // a lid", 3, advice),
        ("v = 1; // a lid", 1, advice),
        ("v = 1 // 0", 1, by_zero),
        ("w = 2\nv = w // -0.0", 2, by_zero),
        ("v = // 2", 1, "unexpected '//'"),
        ("v = 2 //", 1, "unexpected end of input"),
    ] {
        assert_eq!(err(script), format!("line {line}: {why}"), "{script}");
    }
    // In a comment or a string it is only text.
    let scene = run("half = 9 // 2 # 9 // 0\nlid = box(1, 1, half) | mat(\"oak // oiled\")").expect("a box");
    assert_eq!(scene.get_scalar("half"), Some(4.0));
    assert_eq!(scene.get_part("lid").expect("lid").materials[0].name, "oak // oiled");
}

#[test]
fn plus_joins_two_lists_and_nothing_else() {
    let s = run("xs = [1, 2] + [3, 4]\n\
         u = union([box(0.5, 0.5, 0.5, at=(x * 2, 0, 0)) for x in xs])")
    .expect("valid test scene");
    let m = s.get_part("u").expect("u part");
    let inv = MeshInvariants::compute(m);
    assert!(inv.watertight && inv.components == 4, "{inv:?}");
    assert_eq!((inv.non_manifold_edges, inv.boundary_edges), (0, 0));
    let bb = m.aabb();
    assert!(
        (bb.min.x - 1.75).abs() < 1e-6 && (bb.max.x - 8.25).abs() < 1e-6,
        "bb={bb:?}"
    );

    // A joined list of meshes is one operand, piped or passed.
    let s_pipe = run("u = [box(1, 1, 1)] + [cyl(0.5, 1, at=(2, 0, 0))] | union()")
        .expect("valid test scene");
    let inv_pipe = MeshInvariants::compute(s_pipe.get_part("u").expect("u part"));
    assert!(inv_pipe.watertight && inv_pipe.components == 2, "{inv_pipe:?}");

    let s_fn =
        run("u = union([box(1, 1, 1)] + [cyl(0.5, 1, at=(2, 0, 0))])").expect("valid test scene");
    let inv_fn = MeshInvariants::compute(s_fn.get_part("u").expect("u part"));
    assert!(inv_fn.watertight && inv_fn.components == 2, "{inv_fn:?}");
    assert_eq!(
        err("v = [1] + 2"),
        "line 1: arithmetic: '+' requires two numbers or two lists"
    );
    assert_eq!(
        err("v = 2 + [1]"),
        "line 1: arithmetic: '+' requires two numbers or two lists"
    );
    assert_eq!(err("v = [1] - [2]"), "line 1: arithmetic: expected number");
    for (left, right) in [(300, 300), (512, 1)] {
        let src = format!("a = [i for i in range({left})]\nb = [i for i in range({right})]\nc = a + b");
        let e = err(&src);
        assert!(e.contains("exceeds limit (512)") && e.contains(&(left + right).to_string()), "{e}");
    }
}
#[test]
fn comprehensions_loop_over_any_list() {
    let s = run("u = union([box(1, 1, 1, at=(x, 0, 0)) for x in [-2, 0, 2]])")
        .expect("valid test scene");
    let m = s.get_part("u").expect("u part");
    let inv = MeshInvariants::compute(m);
    assert!(inv.watertight && inv.components == 3, "{inv:?}");
    assert!((inv.volume - 3.0).abs() < 1e-9, "{inv:?}");
    let s_pts = run("pts = [(0, 0, 0), (2, 0, 0)]\n\
         u = union([box(1, 1, 1, at=p) for p in pts])")
    .expect("valid test scene");
    let inv_pts = MeshInvariants::compute(s_pts.get_part("u").expect("u part"));
    assert_eq!(inv_pts.components, 2);
    let s_meshes =
        run("u = [m | move(0, 0, 2) for m in [box(1, 1, 1), cyl(0.5, 1, at=(3, 0, 0))]] | union()")
            .expect("valid test scene");
    let m_meshes = s_meshes.get_part("u").expect("u part");
    assert!((m_meshes.aabb().min.z - 1.5).abs() < 1e-9);
    assert_eq!(MeshInvariants::compute(m_meshes).components, 2);
    let s_empty = run("xs = [x * 2 for x in []]\n\
         ys = xs + [1, 3]\n\
         u = union([box(1, 1, 1, at=(y, 0, 0)) for y in ys])")
    .expect("valid test scene");
    assert_eq!(
        MeshInvariants::compute(s_empty.get_part("u").expect("u part")).components,
        2
    );

    let e = err("v = [x for x in 123]");
    assert!(e.contains("expected 'range(...)' or list after 'in'") && e.contains("123"), "{e}");

    let big_lit = format!("[{}]", vec!["0"; 2049].join(", "));
    let e_len = err(&format!("v = [x for x in {big_lit}]"));
    assert!(e_len.contains("exceeds limit (2048)"), "e_len={e_len}");
}
#[test]
fn comprehension_names_unpack_tuples() {
    let s = run("pairs = [(0, 0), (1, 0), (0, 1.1), (1, 1.1)]\n\
         panes = box(0.9, 0.03, 1.0, at=[(x, 0, z) for (x, z) in pairs])")
    .expect("valid test scene");
    let panes = s.get_part("panes").expect("panes part");
    let inv = MeshInvariants::compute(panes);
    assert_eq!(inv.components, 4);
    assert!((inv.volume - 4.0 * 0.027).abs() < 1e-9, "{inv:?}");
    let bb = panes.aabb();
    for (got, want) in [(bb.min.x, -0.45), (bb.max.x, 1.45), (bb.min.z, -0.5), (bb.max.z, 1.6)] {
        assert!((got - want).abs() < 1e-9, "{bb:?}");
    }

    let s_bare = run("u = union([box(1, 1, h, at=(x, y, 0), z0=0) \
         for x, y, h in [(0, 0, 1), (3, 0, 2), (0, 3, 4)]])")
    .expect("valid test scene");
    let u = s_bare.get_part("u").expect("u part");
    let inv = MeshInvariants::compute(u);
    assert!(inv.components == 3 && (inv.volume - 7.0).abs() < 1e-9, "{inv:?}");
    let top = u.aabb().max;
    assert!((top.z - 4.0).abs() < 1e-9 && (top.y - 3.5).abs() < 1e-9, "{top:?}");
    let s_trail =
        run("u = union([box(1, 1, 1, at=(x, 0, z)) for (\n    x,\n    z,\n) in [(0, 0), (2, 1)]])")
            .expect("valid test scene");
    let ut = s_trail.get_part("u").expect("u part");
    let top = ut.aabb().max;
    assert!((top.x - 2.5).abs() < 1e-9 && (top.z - 1.5).abs() < 1e-9, "{top:?}");
    assert_eq!(MeshInvariants::compute(ut).components, 2);
    let s_one = run("u = union([box(w, 1, 1, at=(w, 0, 0)) for (w,) in [(1,), (3,)]])")
        .expect("valid test scene");
    assert!((s_one.get_part("u").expect("u part").signed_volume() - 4.0).abs() < 1e-9);
    // The names end with the comprehension, and an outer one is only hidden inside it.
    let s_scope =
        run("x = 7\nxs = [x + w for (x, w) in [(1, 2)]]\nv = x").expect("valid test scene");
    assert_eq!(s_scope.get_scalar("v"), Some(7.0));
    let e = err("x = 7\nxs = [x + w for (x, w) in [(1, 2)]]\nv = w");
    assert!(e.contains("unknown identifier 'w'"), "{e}");

    for (src, want) in [
        ("[x for (x,) in [5]]", "element 1 of 1 is number '5', expected 1 value"),
        ("[a for (a, b) in [(1, 2), (1, 2, 3)]]", "element 2 of 2 has 3 values, expected 2"),
        ("[a for a, b in [(0, 0), 5]]", "element 2 of 2 is number '5', expected 2 values"),
        ("[a for a, b in range(3)]", "element 1 of 3 is number '0', expected 2 values"),
        ("[x for (x, x) in [(1, 2)]]", "loop variable 'x' is named twice"),
        ("[x for x, in [(1,)]]", "expected loop variable name after ',', got identifier 'in'"),
        ("[z for (1, z) in [(1, 2)]]", "expected loop variable name after '(', got number '1'"),
    ] {
        assert_eq!(err(&format!("v = {src}")), format!("line 1: list comprehension: {want}"), "{src}");
    }
}
#[test]
fn a_for_statement_is_pointed_to_the_comprehension() {
    for (src, line) in [
        ("for x in [1, 2]:\n    a = box(x, 1, 1)", "line 1:"),
        ("n = 3\nfor i in range(3):\n    a = box(1, 1, 1)", "line 2:"),
        ("for i in range(3)", "line 1:"),
    ] {
        let e = err(src);
        for needle in [line, "[expr for x in range(n)]", "[expr for x in list]", "union"] {
            assert!(e.contains(needle), "{src:?} lacks {needle:?}: {e}");
        }
    }

    // `for` is still an ordinary name elsewhere.
    let s_var = run("for = box(1, 1, 1)\nres = for | move(1, 0, 0)").expect("valid test scene");
    assert!((s_var.get_part("res").expect("res part").aabb().min.x - 0.5).abs() < 1e-6);

    // Colons outside statement-level `for` headers and slice brackets still fail cleanly.
    assert!(err("def f(a) = 1:2").contains("unexpected character ':'"));
    assert!(err("xs = [1:2 for x in [0]]").contains("unexpected ':'"));
    assert!(err("for x in [1:2]:\n    a = box(1, 1, 1)").contains("[expr for x in"));
}

#[test]
fn the_language_card_and_grammar_teach_the_same_forms() {
    for form in ["//", "[..]+[..]", "[e for i in xs]"] {
        assert!(SPEC_PIPE.contains(form), "{form}");
    }
    assert!(SPEC_PIPE_GBNF.contains("\"//\"") && SPEC_PIPE_GBNF.contains("| expr"));
}
