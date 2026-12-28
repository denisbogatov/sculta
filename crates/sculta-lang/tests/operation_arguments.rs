//! Operation arguments that the kernel refuses, and the nearby values that it accepts.
use sculta_core::ops::{bevel_edges, decimate_mesh};
use sculta_core::primitives::make_box;
use sculta_core::{EdgeSelector, Scene};
use sculta_lang::{eval_script, Dialect};

#[test]
fn out_of_range_sizes_are_errors_and_the_limits_are_not() {
    /// What has to come of a step on a block.
    enum Outcome {
        Refused(&'static str),
        /// A sound part with a number of faces in this range.
        Faces(std::ops::RangeInclusive<usize>),
    }
    use Outcome::{Faces, Refused};
    for (step, outcome) in [
        ("lod(ratio=3)", Refused("decimate: ratio")),
        ("decimate(1.25)", Refused("decimate: ratio")),
        ("remesh(size=-0.2)", Refused("remesh: voxel_size")),
        ("remesh(-4)", Refused("remesh: voxel_size")),
        ("bevel(vertical, width=0.0)", Refused("bevel: width")),
        ("bevel(all, -0.02)", Refused("bevel: width")),
        // The largest ratio keeps all, a tiny one or a target cannot open the block, and a voxel
        // size of 0 stands for one that fits the part.
        ("decimate(1.0)", Faces(6..=12)),
        ("decimate(0.02)", Faces(4..=12)),
        ("decimate(faces=8)", Faces(4..=12)),
        ("remesh(0)", Faces(100..=usize::MAX)),
    ] {
        let mut scene = Scene::new();
        // What is refused is refused in a permissive scene too, and the rest is good enough for a
        // strict one.
        scene.strict_manifold = matches!(outcome, Faces(_));
        let script = format!("block = box(2, 1.5, 1) | {step}");
        match (eval_script(&mut scene, Dialect::Pipe, &script), outcome) {
            (Err(why), Refused(reason)) => assert!(why.contains(reason), "{step}: {why}"),
            (Ok(report), Faces(range)) => {
                let faces = scene.get_part("block").expect("block").faces.len();
                assert!(report.ok && range.contains(&faces), "{step}: {faces} faces, {}", report.text);
            }
            (Ok(report), Refused(_)) => panic!("{step} was accepted: {}", report.text),
            (Err(why), Faces(_)) => panic!("{step} was refused: {why}"),
        }
    }
}

#[test]
fn non_finite_sizes_fail_in_the_kernel_itself() {
    let slab = make_box(3.0, 2.0, 0.5, 1);
    let bevel = |width: f64| bevel_edges(&slab, &EdgeSelector::All, width, 1, 2).map(drop);
    let decimate = |ratio: f64| decimate_mesh(&slab, ratio, None, 2).map(drop);
    type Operation<'a> = &'a dyn Fn(f64) -> Result<(), String>;
    for (name, operation) in [("bevel", &bevel as Operation), ("decimate", &decimate)] {
        assert_eq!(operation(0.1), Ok(()), "{name} with a size that is fine");
        let accepted: Vec<f64> =
            [f64::NAN, -f64::NAN, f64::INFINITY, f64::NEG_INFINITY].into_iter().filter(|&size| operation(size).is_ok()).collect();
        assert!(accepted.is_empty(), "{name} took {accepted:?}");
    }
}

/// Warnings of a permissive run of `script`.
fn warnings_of(script: &str) -> Vec<String> {
    eval_script(&mut Scene::new(), Dialect::Pipe, script)
        .unwrap_or_else(|e| panic!("{script}: {e}"))
        .warnings
}

#[test]
fn a_named_list_of_meshes_is_reported_as_not_exported() {
    let list = "rods = [cyl(0.2, 1, at=(k, 0, 0)) for k in range(3)]";
    let warnings = warnings_of(list);
    let hit = warnings
        .iter()
        .find(|w| w.contains("'rods' holds a list of meshes"))
        .unwrap_or_else(|| panic!("{warnings:?}"));
    assert!(hit.contains("rods = union([...])"), "{hit}");
    assert!(!hit.contains("earlier"), "{hit}");

    let warnings = warnings_of(&format!("rods = box(1, 1, 1)\n{list}"));
    let hit = warnings
        .iter()
        .find(|w| w.contains("'rods' holds a list of meshes"))
        .unwrap_or_else(|| panic!("{warnings:?}"));
    assert!(hit.contains("earlier") && hit.contains("export"), "{hit}");

    for quiet in [
        "_rods = [cyl(0.2, 1, at=(k, 0, 0)) for k in range(3)]\nrack = box(4, 1, 0.3) | add(_rods)",
        "gaps = [0.5 * k for k in range(4)]\npost = box(1, 1, sum(gaps))",
        "steps = [box(1, 1, 0.2 + 0.2 * k, at=(0.8 * k, 0, 0)) for k in range(3)] | flat()",
    ] {
        let warnings = warnings_of(quiet);
        assert!(!warnings.iter().any(|w| w.contains("list of meshes")), "{quiet}: {warnings:?}");
    }
}

#[test]
fn colours_and_material_values_out_of_range_say_what_was_used() {
    let warnings = warnings_of(
        r#"
lamp = box(1, 1, 1) | mat("hot", color=(255, 128, 0), metallic=3, roughness=-1, alpha=2, emissive=(5, 0, 0), transmission=2, ior=5, emissive_strength=-1)
sign = box(1, 1, 1, at=(3, 0, 0)) | color(255, 0, 0)
wall = box(1, 1, 1, at=(6, 0, 0)) | vcolor(color=(255, 128, 0))
"#,
    );
    let has = |context: &str, change: &str| {
        warnings.iter().any(|w| w.contains(context) && w.contains(change))
    };
    for change in [
        "color=(255, 128, 0) clamped to (1, 1, 0)",
        "metallic=3 clamped to 1",
        "roughness=-1 clamped to 0",
        "alpha=2 clamped to 1",
        "emissive=(5, 0, 0) clamped to (1, 0, 0)",
        "transmission=2 clamped to 1",
        "ior=5 clamped to 3",
        "emissive_strength=-1 clamped to 0",
    ] {
        assert!(has("mat()", change), "{change}: {warnings:?}");
    }
    assert!(has("| color()", "color=(255, 0, 0) clamped to (1, 0, 0)"), "{warnings:?}");
    assert!(has("vcolor()", "color=(255, 128, 0) clamped to (1, 1, 0)"), "{warnings:?}");

    // Name, colour, metallic, roughness and alpha can also be given by position.
    let warnings = warnings_of(r#"lamp = box(1, 1, 1) | mat("hot", (2, 0, 0), 4, -3, 7)"#);
    for change in [
        "color=(2, 0, 0) clamped to (1, 0, 0)",
        "metallic=4 clamped to 1",
        "roughness=-3 clamped to 0",
        "alpha=7 clamped to 1",
    ] {
        assert!(warnings.iter().any(|w| w.contains(change)), "{change}: {warnings:?}");
    }
    // The advice for colours on a 0-255 scale. None of the values given here is 255.
    assert!(warnings.iter().any(|w| w.contains("color=") && w.contains("255")), "{warnings:?}");

    for quiet in [
        r#"lamp = box(1, 1, 1) | mat("ok", color=(0, 1, 0.5), metallic=1, roughness=0, alpha=1, emissive=(1, 0, 0), transmission=0, ior=3, emissive_strength=2)"#,
        r#"lamp = box(1, 1, 1) | mat("ok", (0, 1, 0.5), 1, 0, 0.5)"#,
    ] {
        let warnings = warnings_of(quiet);
        assert!(warnings.is_empty(), "{quiet}: {warnings:?}");
    }
}

#[test]
fn issue_765_text3d_warns_on_lowercase_and_stays_silent_on_uppercase() {
    let mut scene = Scene::new();
    let obs = eval_script(&mut scene, Dialect::Pipe, r#"a = text3d("5 mm", 10, 2)"#).unwrap();
    assert_eq!(obs.warnings.len(), 1, "{:?}", obs.warnings);
    assert!(
        obs.warnings[0].contains("lowercase letters in \"5 mm\" are drawn as capitals"),
        "{:?}",
        obs.warnings
    );

    let mut scene = Scene::new();
    let obs = eval_script(&mut scene, Dialect::Pipe, r#"a = text3d("HELLO 5", 10, 2)"#).unwrap();
    assert!(obs.warnings.is_empty(), "{:?}", obs.warnings);
}

#[test]
fn issue_775_pipe_extrude2d_rejects_invalid_holes() {
    for (script, needle) in [
        (
            // A triangle whose square hole lies beyond its slanted side.
            "p = extrude2d([(0, 0), (6, 0), (1.5, 4)], 0, 0.8, holes=[[(5, 3), (6, 3), (6, 3.5), (5, 3.5)]])",
            "hole 0 must lie strictly inside",
        ),
        (
            // A triangular hole with one edge on the bottom side.
            "p = extrude2d([(0, 0), (6, 0), (1.5, 4)], 0, 0.8, holes=[[(1.5, 0), (3, 0), (2, 1)]])",
            "hole 0 must lie strictly inside",
        ),
        (
            // Two holes, each inside the triangle, that share the area around (2, 1).
            "p = extrude2d([(0, 0), (6, 0), (1.5, 4)], 0, 0.8, holes=[[(1.2, 0.6), (2.4, 0.6), (1.8, 1.8)], [(1.8, 0.5), (3.4, 0.5), (3.4, 1.4), (1.8, 1.4)]])",
            "holes 0 and 1 overlap",
        ),
        (
            "p = [(0, 0), (6, 0), (1.5, 4)] | extrude2d(0, 0.8, holes=[[(5, 3), (6, 3), (6, 3.5), (5, 3.5)]])",
            "hole 0 must lie strictly inside",
        ),
    ] {
        let mut scene = Scene::new();
        scene.strict_manifold = true;
        let err = eval_script(&mut scene, Dialect::Pipe, script).unwrap_err();
        assert!(err.contains(needle), "{script} -> {err}");
    }
}

#[test]
fn issue_832_thin_tilted_sheets_add_cleanly_under_strict() {
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    // A lopsided five-sided tent: triangles between neighbouring rim points and one shared apex.
    // For some layouts the union needs a shifted tool, which strict mode refuses. Not for this one.
    const THICKNESS: f64 = 0.004;
    let apex = [0.45, -0.48, 1.58];
    let rim: [[f64; 3]; 5] =
        [[2.31, -0.2, 0.02], [0.39, 2.54, -0.06], [-1.88, 1.67, -0.14], [-2.56, -1.97, -0.27], [0.37, -2.42, 0.23]];
    // plate(a, b, c) is the hull of the three corners moved by half the thickness to both sides.
    let mut script = String::from(
        "def minus(p, q) = (p[0] - q[0], p[1] - q[1], p[2] - q[2])
def cross(u, v) = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
def along(p, n, s) = (p[0] + n[0] * s, p[1] + n[1] * s, p[2] + n[2] * s)
def slab(a, b, c, n, s) = hull([along(p, n, s) for p in [a, b, c]] + [along(p, n, -s) for p in [a, b, c]])
def thick(a, b, c, n, t) = slab(a, b, c, n, t / 2 / sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2))
",
    );
    script.push_str(&format!(
        "def plate(a, b, c) = thick(a, b, c, cross(minus(b, a), minus(c, a)), {THICKNESS})\n"
    ));
    let point = |p: [f64; 3]| format!("({}, {}, {})", p[0], p[1], p[2]);
    let mut area = 0.0;
    for i in 0..rim.len() {
        let (b, c) = (rim[i], rim[(i + 1) % rim.len()]);
        script.push_str(&format!("_p{i} = plate({}, {}, {})\n", point(apex), point(b), point(c)));
        let [u, v] = [b, c].map(|p| [p[0] - apex[0], p[1] - apex[1], p[2] - apex[2]]);
        let cross = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        area += cross.iter().map(|k| k * k).sum::<f64>().sqrt() / 2.0;
    }
    script.push_str("tent = _p0 | add([_p1, _p2, _p3, _p4])\n");
    let obs = eval_script(&mut scene, Dialect::Pipe, &script).expect("strict folded thin-sheet tent");
    assert!(!obs.boolean_approximate, "tent should join without perturbation");
    assert!(obs.warnings.is_empty(), "unexpected warnings: {:?}", obs.warnings);
    let tent = scene.get_part("tent").unwrap();
    let inv = sculta_core::invariants::MeshInvariants::compute(tent);
    assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0 && inv.genus == 0, "{inv:?}");
    // Neighbours overlap in a wedge of about (t^2 / 4) tan(fold / 2) along each shared edge, so the
    // union is a little smaller than the sum of the plates.
    let plates = area * THICKNESS;
    assert!(
        inv.volume < plates && inv.volume > 0.998 * plates,
        "unexpected vol={} for plates of {plates}",
        inv.volume
    );
}
