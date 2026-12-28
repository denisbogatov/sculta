//! A scene that remembers finished operations must be indistinguishable from one that does not.
use sculta_core::{LintOptions, Scene};
use sculta_lang::{eval_script, Dialect};

/// The same scripts, run side by side without and with a cache.
struct Pair {
    plain: Scene,
    cached: Scene,
}

impl Pair {
    fn new(budget: usize) -> Self {
        let plain = Scene::new();
        let mut cached = Scene::new();
        cached.enable_op_cache(budget);
        Self { plain, cached }
    }

    fn eval(&mut self, script: &str) {
        let run = |scene: &mut Scene| {
            eval_script(scene, Dialect::Pipe, script).map(|obs| {
                // The text holds the notes. It starts with the elapsed time, in brackets.
                let text = obs.text.split_once(']').map(|(_, rest)| rest.to_string());
                (obs.parts.len(), obs.diff, obs.warnings, text)
            })
        };
        let (want, got) = (run(&mut self.plain), run(&mut self.cached));
        assert_eq!(format!("{want:?}"), format!("{got:?}"), "outcome of:\n{script}");
        self.same_state(script);
    }

    fn same_state(&self, after: &str) {
        let (want, got) = (state(&self.plain), state(&self.cached));
        // Comparing first keeps a failure from printing two whole meshes.
        assert!(want == got, "the scenes differ after:\n{after}");
    }
}

/// Everything a later operation or an export could see.
fn state(scene: &Scene) -> String {
    let mut out: String = scene
        .part_names()
        .iter()
        .map(|name| format!("{name}: {:?}\n", scene.get_part(name).expect("listed part")))
        .collect();
    out += &format!("{:?}", scene.lint(LintOptions::default()));
    out
}

fn workshop(hole: f64, knob: &str) -> String {
    format!(
        "plate = box(12, 6, 1) | bevel(vertical, 0.4, segs=2) \
           | cut(cyl({hole}, 3), at=[(2*i-4, 1.5, 0) for i in range(5)]) \
           | cut(cyl({hole}, 3), at=[(2*i-4, -1.5, 0) for i in range(5)])\n\
         {knob} = sphere(1) | smooth_add(cyl(0.5, 2), 0.3) | move(0, 0, 6)\n\
         rock = icosphere(1.5, 3) | decimate(0.5) | unwrap() | move(12, 0, 0)\n\
         lid = plate | extrude(top, 0.5) | bevel(seam, 0.05) | move(0, 12, 0)"
    )
}

#[test]
fn repeats_and_edits_match_an_uncached_scene() {
    let mut pair = Pair::new(64 << 20);
    let original = workshop(0.3, "knob");
    for script in [
        &*original,
        &original,
        &workshop(0.35, "knob"),
        &original,
        &workshop(0.3, "handle"),
        "plate = plate | cut(box(1, 1, 3))",
        &original,
    ] {
        pair.eval(script);
    }
}

#[test]
fn a_cache_that_keeps_running_full_changes_nothing() {
    let mut pair = Pair::new(300_000);
    for r in [3, 4, 3, 5, 3, 4] {
        pair.eval(&format!(
            "ball = sphere({r}) | cut(box(2, 2, 20))\nring = ball | cut(cyl(1.5, 20, axis=x))"
        ));
    }
}

#[test]
fn undo_notes_errors_and_lambdas_match_too() {
    let mut pair = Pair::new(64 << 20);
    let noted = "skin = icosphere(1, 2) | unwrap()\nfixed = box(1, 1, 1, at=(5, 0, 0)) | repair()";
    pair.eval(noted);
    for scene in [&mut pair.plain, &mut pair.cached] {
        scene.undo().expect("undo");
    }
    pair.same_state("undo");
    pair.eval(noted);
    // The report of a repair names its part, so another name is another operation.
    pair.eval("other = box(1, 1, 1, at=(5, 0, 0)) | repair()");
    for _ in 0..2 {
        pair.eval("bad = box(2, 2, 1) | inset(top, 5)");
        pair.eval("wide = box(2, 2, 1) | cut(cyl(0.4, 3), at=[(0.5, 0.5, 0), (-0.5, -0.5, 0)])");
        pair.eval("wide = box(2, 2, 1) | cut(at=[(0.5, 0.5, 0), (-0.5, -0.5, 0)], cyl(0.4, 3))");
    }
}
