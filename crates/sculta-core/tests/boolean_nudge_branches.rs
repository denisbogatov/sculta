//! #490: exercise each perturbation branch and check that exact controls stay quiet.

use sculta_core::boolean::{
    boolean_op, with_tool_nudge_report, BoolOp, ToolNudge, ToolNudgeKind, BOOLEAN_APPROXIMATE_CODE,
};
use sculta_core::math::Vec3;
use sculta_core::primitives::{make_box, make_cylinder, make_sphere};
use sculta_core::{PolyMesh, Scene};

/// Cube of side `size` turned by `turn_deg` about Z, then moved to `at`.
fn moved_box(size: f64, at: Vec3, turn_deg: f64) -> PolyMesh {
    let mut m = make_box(size, size, size, 2);
    m.rotate_deg(0.0, 0.0, turn_deg);
    m.translate(at);
    m
}

/// A finished boolean with the perturbation it needed, if any. No single boolean reports two.
struct Outcome {
    mesh: PolyMesh,
    nudge: Option<ToolNudge>,
}

impl Outcome {
    fn of(op: BoolOp, base: &PolyMesh, tool: &PolyMesh) -> Self {
        let (mesh, mut reported) =
            with_tool_nudge_report(|| boolean_op(base, tool, op, None, 3)).expect("a boolean of closed solids");
        let nudge = reported.pop();
        assert!(reported.is_empty(), "more than one report: {reported:?} and {nudge:?}");
        Self { mesh, nudge }
    }
}

/// Every way in which a shifted tool can end up in the result. Cubes that touch squarely have an
/// exact path, so the cubes here are turned by a hair and overlap by a millionth.
#[test]
fn each_kind_of_shift_is_reported_with_its_distance() {
    // A cube at the top right edge of a host cube, `y` along that edge.
    let at_the_edge = |host: f64, side: f64, y: f64| {
        let reach = 0.5 * (host + side);
        (host, make_box(host, host, host, 1), moved_box(side, Vec3::new(reach - 1e-6, y, reach), 1e-7))
    };
    // A cube in a small ball, one side a hair before the poles.
    let in_a_ball = |r: f64| (r, make_sphere(r, 24, 12, 1), moved_box(r, Vec3::new(0.49999, 0.5, 0.5) * r, 0.0));
    // A ball and its copy, moved by a millionth: no attempt leaves a clean cut.
    let twin_balls = || {
        let ball = make_sphere(1.0, 24, 12, 1);
        let mut twin = ball.clone();
        twin.translate((Vec3::X + Vec3::Z) * 1e-6);
        (2.0, ball, twin)
    };
    for (expected, op, (size, base, tool)) in [
        (ToolNudgeKind::Detached, BoolOp::Union, at_the_edge(3.0, 1.5, 2.25)),
        (ToolNudgeKind::Detached, BoolOp::Union, at_the_edge(1.0, 0.5, 0.75)),
        (ToolNudgeKind::Global, BoolOp::Union, at_the_edge(4.0, 2.0, 3.0)),
        (ToolNudgeKind::Global, BoolOp::Union, at_the_edge(1.0, 0.5, 0.5)),
        (ToolNudgeKind::Localized, BoolOp::Union, in_a_ball(2e-3)),
        (ToolNudgeKind::BestEffort, BoolOp::Difference, twin_balls()),
    ] {
        let nudge = Outcome::of(op, &base, &tool).nudge.unwrap_or_else(|| panic!("{expected:?}: nothing reported"));
        assert_eq!(nudge.kind, expected, "size {size}");
        assert!(nudge.kind.perturbs_result());
        // In model units: visible in double precision, invisible on the part.
        let relative = nudge.displacement.expect("measured displacement") / size;
        assert!((1e-7..1e-3).contains(&relative), "{expected:?}: moved by {relative} of size {size}");
    }
}

/// The edge length of a host cube at the origin, and a smaller cube whose slightly turned side
/// just grazes a side of the host.
fn grazing_cubes() -> (f64, PolyMesh) {
    let (host, tool) = (3.0, 2.0);
    (host, moved_box(tool, Vec3::new(0.0, -0.5 * (host + tool), 0.0), 1e-7))
}

/// The intersection of grazing cubes is a sliver as thin as the nudge itself. It is dropped, and
/// the empty result says so.
#[test]
fn thin_result_suppression_is_reported() {
    let (size, tool) = grazing_cubes();
    let Outcome { mesh, nudge } = Outcome::of(BoolOp::Intersect, &make_box(size, size, size, 1), &tool);
    assert!(mesh.faces.is_empty(), "{} faces left", mesh.faces.len());
    let kind = nudge.expect("an empty result with a reason").kind;
    assert_eq!(kind, ToolNudgeKind::ThinResultSuppressed);
    assert!(!kind.perturbs_result(), "an empty result is not a shifted one");
}

#[test]
fn exact_controls_report_nothing() {
    // Two cubes that share part of a face, offset along both of its sides.
    let cube = make_box(1.5, 1.5, 1.5, 1);
    let neighbour = moved_box(1.5, Vec3::new(0.375, -1.5, 0.5), 0.0);
    // A cube that cuts deep into the round side of a drum.
    let drum = make_cylinder(1.5, 2.5, 40, 1);
    let bite = moved_box(1.25, Vec3::new(0.0, 1.75, 0.25), 0.0);
    for (op, base, tool) in [
        (BoolOp::Union, &cube, &neighbour),
        (BoolOp::Difference, &cube, &neighbour),
        (BoolOp::Intersect, &cube, &neighbour),
        (BoolOp::Union, &drum, &bite),
    ] {
        assert_eq!(Outcome::of(op, base, tool).nudge, None, "{op:?}");
    }
}

#[test]
fn thin_result_suppression_is_a_note_not_an_approximation() {
    let (size, tool) = grazing_cubes();
    let scene_with_both = |strict: bool| {
        let mut scene = Scene::new();
        scene.strict_manifold = strict;
        scene.add_box("host", size, size, size, Vec3::ZERO).expect("host");
        scene.set_part("tool", tool.clone()).expect("tool");
        scene
    };

    // A permissive scene keeps the empty result, with a warning that is not the approximation code.
    let mut scene = scene_with_both(false);
    scene.boolean_parts("host", "tool", BoolOp::Intersect, false).expect("an empty intersection");
    let report = scene.observe(0.1, None);
    let mentions = |text: &str| report.warnings.iter().filter(|w| w.contains(text)).count();
    assert!(mentions("thin-result suppressions=1") > 0, "{:?}", report.warnings);
    assert_eq!(mentions(BOOLEAN_APPROXIMATE_CODE), 0, "{:?}", report.warnings);
    assert!(!report.boolean_approximate);

    // A strict scene refuses the part because it is empty, for no other reason.
    let mut scene = scene_with_both(true);
    let refusal = match scene.boolean_parts("host", "tool", BoolOp::Intersect, false) {
        Ok(kept) => panic!("strict kept an empty part: {kept:?}"),
        Err(e) => e.to_string(),
    };
    assert!(refusal.contains("empty result") && !refusal.contains(BOOLEAN_APPROXIMATE_CODE), "{refusal}");

    // The host is still there for an exact union with a block that touches it.
    let on_top = Vec3::new(0.5, -0.25, 0.5 * (size + 1.5));
    scene.add_box("block", 1.0, 2.0, 1.5, on_top).expect("block");
    let joined = scene.boolean_parts("host", "block", BoolOp::Union, false).expect("exact union");
    let expected = size.powi(3) + 3.0;
    assert!((joined.volume - expected).abs() < 1e-9, "volume {}, not {expected}", joined.volume);
    assert!(!scene.observe(0.1, None).boolean_approximate);
}
