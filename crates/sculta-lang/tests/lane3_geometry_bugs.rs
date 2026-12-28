use sculta_core::{MeshInvariants, Scene};
use sculta_lang::{eval_script_typed, Dialect};

/// Regression for #161: a dense, irregular loft cut from the edge of a box that is symmetric in X.
/// The loft (`left`), its mirror image (`right`) and the loft in a mirrored box (`right2`) must all
/// give a sound solid of the same volume.
#[test]
fn test_issue_161_reflected_loft_cut_is_watertight_and_volume_symmetric() {
    let script = r#"
# 36 sections of 64 points. The spacing of the sections varies between 0.006 and 0.4, and outline and
# centre drift with s. After the turn the tool runs along y, through the +x side and the top of the box.
def spot(i) = 7.2 * (i / 35 - 0.5) + 0.37 * sin(6 * pi * i / 35)
def outline(s) = [(1.55 + 0.12 * sin(1.3 * s) + (0.7 + 0.08 * cos(2 * a + 0.9 * s) + 0.05 * sin(3 * a - s)) * cos(a), 0.75 + 0.09 * cos(1.7 * s) + (0.7 + 0.08 * cos(2 * a + 0.9 * s) + 0.05 * sin(3 * a - s)) * sin(a)) for a in [2 * pi * k / 64 for k in range(64)]]
_tool = loft([(spot(i), outline(spot(i))) for i in range(36)], segs=96) | rot(90, 0, 0)
_slab = box(4, 6, 2)
left = _slab | cut(_tool)
right = _slab | cut(_tool | scale(-1, 1, 1))
right2 = _slab | scale(-1, 1, 1) | cut(_tool) | scale(-1, 1, 1)
"#;

    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let obs = eval_script_typed(&mut scene, Dialect::Pipe, script)
        .expect("#161 reflected loft cut must succeed in strict mode");
    assert!(obs.ok, "observation must be ok: {obs:?}");
    assert!(
        !obs.boolean_approximate,
        "#161 cut should succeed without perturbation"
    );

    let inv_left = MeshInvariants::compute(scene.get_part("left").expect("left"));
    let inv_right = MeshInvariants::compute(scene.get_part("right").expect("right"));
    let inv_right2 = MeshInvariants::compute(scene.get_part("right2").expect("right2"));

    for (name, inv) in [("left", &inv_left), ("right", &inv_right), ("right2", &inv_right2)] {
        assert!(inv.is_valid_solid(), "{name} must be watertight & manifold: {inv:?}");
        assert_eq!(inv.non_manifold_edges, 0, "{name} non-manifold edges");
        assert_eq!(inv.boundary_edges, 0, "{name} boundary edges");
    }
    assert!(
        (inv_left.volume - inv_right.volume).abs() < 1e-2,
        "left ({}) and right ({}) volumes must match",
        inv_left.volume,
        inv_right.volume
    );
    assert!(
        (inv_left.volume - inv_right2.volume).abs() < 1e-2,
        "left ({}) and right2 ({}) volumes must match",
        inv_left.volume,
        inv_right2.volume
    );
}

/// Regression for #783: strict `SCULTA_BOOLEAN_APPROXIMATE` rejections report the failing
/// operand pair and concrete fix guidance (extend/overlap, offset by a small epsilon, or split).
#[test]
fn test_issue_783_strict_boolean_approximate_reports_operands_and_fix() {
    // 1. Sculta-Pipe strict rejection names the operand pair and all three remediation hints.
    let script = r#"
_cutter = box(1, 1, 1) | rot(0, 0, 0.0000001)
body = box(2, 2, 2) | add(_cutter, at=(1.499999, 1.0, 1.5))
"#;
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let err = eval_script_typed(&mut scene, Dialect::Pipe, script)
        .expect_err("strict mode must reject shifted boolean");
    let msg = err.to_string();
    assert!(msg.contains("SCULTA_BOOLEAN_APPROXIMATE"), "msg={msg}");
    assert!(
        msg.contains("[operands: body add _cutter]"),
        "expected failing operand pair in diagnostic: {msg}"
    );
    assert!(
        msg.contains("offset the cutter by a small epsilon") && msg.contains("or split it"),
        "expected actionable fix hints in diagnostic: {msg}"
    );

    // 2. Direct `Scene::boolean_parts` strict rejection also reports the failing operand pair.
    let mut s2 = Scene::new();
    s2.strict_manifold = true;
    let a = sculta_core::primitives::make_box(2.0, 2.0, 2.0, 1);
    let mut b = sculta_core::primitives::make_box(1.0, 1.0, 1.0, 2);
    b.rotate_deg(0.0, 0.0, 1e-7);
    b.translate(sculta_core::math::Vec3::new(1.499999, 1.0, 1.5));
    s2.set_part("hull", a).expect("hull");
    s2.set_part("rib_tool", b).expect("rib_tool");
    let err2 = s2
        .boolean_parts("hull", "rib_tool", sculta_core::boolean::BoolOp::Union, false)
        .expect_err("strict boolean_parts must reject shifted tool");
    let msg2 = err2.to_string();
    assert!(msg2.contains("SCULTA_BOOLEAN_APPROXIMATE"), "msg2={msg2}");
    assert!(
        msg2.contains("[operands: hull add rib_tool]"),
        "expected operand pair in Scene::boolean_parts diagnostic: {msg2}"
    );
    assert!(
        msg2.contains("offset the cutter by a small epsilon") && msg2.contains("or split it"),
        "expected actionable fix hints in Scene::boolean_parts diagnostic: {msg2}"
    );

    // 3. Fallback when centroid & coplanar plane are absent still suggests all three fixes.
    let fallback = sculta_core::boolean::tool_nudge_warning(&[sculta_core::boolean::ToolNudge {
        op_id: 1,
        attempt: 1,
        kind: sculta_core::boolean::ToolNudgeKind::Localized,
        displacement: Some(1e-5),
        failure_centroid: None,
        coplanar_plane: None,
        suggested_delta: None,
        op: Some(sculta_core::boolean::BoolOp::Difference),
    }])
    .expect("fallback warning");
    assert!(
        fallback.contains("offset the cutter by a small epsilon")
            && fallback.contains("extend the cutter past the body")
            && fallback.contains("or split it"),
        "fallback={fallback}"
    );
}

/// Regression for #223: `decimate()` on closed watertight solids (beveled, hollow, multi-genus)
/// must preserve watertightness and zero non-manifold/boundary edges across ratios.
#[test]
fn test_issue_223_decimate_preserves_watertightness() {
    let script = r#"
flange = box(4, 2, 0.4)
  | bevel("vertical", 0.15, segs=3)
  | cut(cyl(0.5, 1.0, segs=32))
  | cut(cyl(0.2, 1.0, segs=24), at=[(-1.4, -0.5, 0), (-1.4, 0.5, 0), (1.4, -0.5, 0), (1.4, 0.5, 0)])
flange_50 = flange | decimate(0.5)
flange_25 = flange | decimate(0.25)

dome = sphere(1.2, segs=32, rings=16) | cut(box(3, 3, 2, z0=-2)) | shell(0.12, open_top=false)
dome_40 = dome | decimate(0.4)
dome_20 = dome | decimate(0.2)
"#;
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let obs = eval_script_typed(&mut scene, Dialect::Pipe, script)
        .expect("#223 decimate must preserve watertightness in strict mode");
    assert!(obs.ok);
    for name in ["flange_50", "flange_25", "dome_40", "dome_20"] {
        let inv = MeshInvariants::compute(scene.get_part(name).expect(name));
        assert!(inv.is_valid_solid(), "{name} must remain watertight: {inv:?}");
        assert_eq!(inv.boundary_edges, 0, "{name} boundary edges");
        assert_eq!(inv.non_manifold_edges, 0, "{name} non-manifold edges");
    }
}

/// Regression for #224: a closed ring profile in `revolve()` forms a hollow stadium bowl
/// whose interior seating cavity remains open (2 section loops, ring cross-section area).
#[test]
fn test_issue_224_hollow_stadium_bowl_revolve() {
    let script = r#"
bowl = revolve([
  (18, 0), (26, 0), (30, 8), (28, 8), (24, 1.5), (18, 1.5), (18, 0)
], segs=48)
assert section_loops(bowl, 4.0) == 2
assert section_area(bowl, 4.0) > 100
assert section_area(bowl, 4.0) < 900
"#;
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let obs = eval_script_typed(&mut scene, Dialect::Pipe, script)
        .expect("#224 hollow revolve bowl must stay open inside and watertight");
    assert!(obs.ok);
    let inv = MeshInvariants::compute(scene.get_part("bowl").expect("bowl"));
    assert!(inv.is_valid_solid(), "bowl must be watertight: {inv:?}");
    assert_eq!(inv.genus, 1, "hollow open ring bowl must have genus 1");
}

/// Regression for #225: unioning curved stadium parts (revolved bowl + radial buttresses + upper ring)
/// must stay watertight with zero non-manifold edges.
#[test]
fn test_issue_225_curved_stadium_assembly_union_watertight() {
    let script = r#"
bowl = revolve([
  (18, 0), (26, 0), (30, 8), (28, 8), (24, 1.5), (18, 1.5), (18, 0)
], segs=48)
_rib = box(6, 1.2, 7.5, at=(27, 0, 4.0))
_ribs = _rib | radial(16, axis=z)
_rim = pipe(30.5, 27.5, 1.2, segs=48, z0=7.4)
stadium = bowl | add(_ribs) | add(_rim)
"#;
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let obs = eval_script_typed(&mut scene, Dialect::Pipe, script)
        .expect("#225 curved stadium union must succeed in strict mode");
    assert!(obs.ok);
    let inv = MeshInvariants::compute(scene.get_part("stadium").expect("stadium"));
    assert!(inv.is_valid_solid(), "stadium must be watertight: {inv:?}");
    assert_eq!(inv.non_manifold_edges, 0, "stadium non-manifold edges");
    assert_eq!(inv.boundary_edges, 0, "stadium boundary edges");
}
