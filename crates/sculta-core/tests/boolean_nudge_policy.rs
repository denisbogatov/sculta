//! #490: every boolean entry point reports a shifted tool inside a report scope and behaves the
//! same outside one; a strict scene refuses such results without touching its state.

use sculta_core::boolean::{
    boolean_batch, boolean_op, boolean_op_certified, boolean_op_owned_certified, with_tool_nudge_report, BoolOp,
    BOOLEAN_APPROXIMATE_CODE,
};
use sculta_core::math::Vec3;
use sculta_core::primitives::make_box;
use sculta_core::{PolyMesh, Scene};

/// A cube of side 2 and a barely turned unit cube overlapping it by a millionth.
fn fixtures() -> (PolyMesh, PolyMesh) {
    let mut b = make_box(1.0, 1.0, 1.0, 2);
    b.rotate_deg(0.0, 0.0, 1e-7);
    b.translate(Vec3::new(1.499999, 1.0, 1.5));
    (make_box(2.0, 2.0, 2.0, 1), b)
}

#[test]
fn raw_owned_borrowed_batch_report_in_scope_and_keep_behaviour_outside() {
    let (a, b) = fixtures();
    let (a_before, b_before) = (a.geometry_fingerprint(), b.geometry_fingerprint());
    let outside = boolean_op(&a, &b, BoolOp::Union, None, 3).expect("unscoped");
    let (m, r) = with_tool_nudge_report(|| boolean_op(&a, &b, BoolOp::Union, None, 3)).expect("reported borrowed");
    assert_eq!(r.len(), 1);
    assert!(r[0].kind.perturbs_result());
    assert_eq!(m.geometry_fingerprint(), outside.geometry_fingerprint());
    assert!((m.signed_volume() - 9.0).abs() > 1e-9, "the shift must show in the volume");
    let (_, r) = with_tool_nudge_report(|| boolean_op_certified(&a, None, &b, BoolOp::Union, None, 3))
        .expect("reported certified");
    assert_eq!(r.len(), 1);
    let (_, r) = with_tool_nudge_report(|| boolean_op_owned_certified(a.clone(), None, &b, BoolOp::Union, None, 3))
        .expect("reported owned");
    assert_eq!(r.len(), 1);
    boolean_batch(&a, std::slice::from_ref(&b), BoolOp::Union, None, 3).expect("unscoped batch behaves as before");
    let (_, r) = with_tool_nudge_report(|| boolean_batch(&a, std::slice::from_ref(&b), BoolOp::Union, None, 3))
        .expect("reported batch");
    assert_eq!(r.len(), 1);
    assert_eq!((a.geometry_fingerprint(), b.geometry_fingerprint()), (a_before, b_before));

    let mut c = make_box(2.0, 2.0, 2.0, 2);
    c.translate(Vec3::X);
    let (exact, r) = with_tool_nudge_report(|| boolean_op(&a, &c, BoolOp::Union, None, 3)).expect("exact");
    assert!(r.is_empty(), "{r:?}");
    assert!((exact.signed_volume() - 12.0).abs() < 1e-9);
}

/// All that a refused operation has to leave alone: the revision, and the shape of every part.
fn state(scene: &Scene) -> (u64, Vec<(String, u128)>) {
    let shape = |name: String| {
        let fingerprint = scene.get_part(&name).expect("a listed part").geometry_fingerprint();
        (name, fingerprint)
    };
    (scene.revision(), scene.part_names().into_iter().map(shape).collect())
}

#[test]
fn only_a_permissive_scene_takes_a_shifted_result() {
    let (host, plug) = fixtures();
    let mut permissive = Scene::new();
    permissive.set_part("host", host).expect("host");
    permissive.set_part("plug", plug).expect("plug");
    let mut strict = permissive.clone();
    strict.strict_manifold = true;

    let before = state(&strict);
    // It makes no difference to the refusal whether the tool would have been kept.
    for keep_tool in [true, false] {
        match strict.boolean_parts("host", "plug", BoolOp::Union, keep_tool) {
            Ok(joined) => panic!("a strict scene took {joined:?}"),
            Err(refusal) => assert!(refusal.to_string().contains(BOOLEAN_APPROXIMATE_CODE), "{refusal}"),
        }
        assert_eq!(state(&strict), before);
        assert!(!strict.observe(0.1, None).boolean_approximate, "nothing approximate was stored");
    }

    permissive.boolean_parts("host", "plug", BoolOp::Union, false).expect("permissive union");
    assert_eq!(permissive.part_names(), ["host"], "the tool is consumed");
    let report = permissive.observe(0.1, None);
    let flagged = report.warnings.iter().any(|warning| warning.contains(BOOLEAN_APPROXIMATE_CODE));
    assert!(report.boolean_approximate && flagged, "{:?}", report.warnings);
}
