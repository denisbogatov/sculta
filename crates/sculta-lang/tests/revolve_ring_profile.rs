//! #535: a revolve profile that never reaches the axis (a ring's cross-section) was joined to the
//! axis and filled solid with no diagnostic. It now warns and says how to get the ring. Ending the
//! profile on its first point revolves it as a ring.

use sculta_core::invariants::MeshInvariants;
use sculta_core::Scene;
use sculta_lang::{eval_script, Dialect};

fn eval(script: &str) -> (Scene, Vec<String>) {
    let mut s = Scene::new();
    s.strict_manifold = true;
    let obs =
        eval_script(&mut s, Dialect::Pipe, script).unwrap_or_else(|e| panic!("{script}: {e}"));
    assert!(obs.ok, "{}", obs.text);
    (s, obs.warnings)
}

fn fill_warnings(w: &[String]) -> usize {
    w.iter().filter(|w| w.contains("never reaches r=0")).count()
}

#[test]
fn open_profiles_away_from_the_axis_warn() {
    for prof in [
        // A rectangle, the same the other way round, and a profile with sloped sides
        // whose ends are its lowest and highest points.
        "[(6,1),(9,1),(9,5),(6,5)]",
        "[(6,5),(9,5),(9,1),(6,1)]",
        "[(7,0),(12,1),(11,4),(6,6)]",
    ] {
        let (_, w) = eval(&format!("units(\"mm\")\nr = revolve({prof}, segs=128)"));
        assert_eq!(fill_warnings(&w), 1, "{prof}: {w:?}");
        assert!(w[0].contains("end the profile on its first point"), "{w:?}");
    }
}

#[test]
fn closing_the_profile_on_its_first_point_gives_the_ring() {
    let (s, w) = eval("units(\"mm\")\nr = revolve([(6,1),(9,1),(9,5),(6,5),(6,1)], segs=128)");
    assert_eq!(fill_warnings(&w), 0, "{w:?}");
    let inv = MeshInvariants::compute(s.get_part("r").unwrap());
    // 128-gon annulus, r 6..9, h 4: (n/2) sin(2 pi / n) (r2^2 - r1^2) h.
    let want = 0.5 * 128.0 * (2.0 * std::f64::consts::PI / 128.0).sin() * (81.0 - 36.0) * 4.0;
    assert!(inv.watertight && inv.genus == 1, "{inv:?}");
    assert!(
        (inv.volume - want).abs() < 1e-6 * want,
        "{} vs {want}",
        inv.volume
    );
}

#[test]
fn intended_fills_stay_quiet() {
    for prof in [
        // Two points: a cylinder.
        "[(4,0),(4,1)]",
        // Touches the axis.
        "[(0,0),(1,0),(1,2)]",
        // Stepped tower and spool: the straight closing edge would cut across the steps.
        "[(40,0),(40,10),(32,10),(32,20),(24,20),(24,30),(16,30),(16,40)]",
        "[(30,0),(30,5),(14,5),(14,35),(30,35),(30,40)]",
        "[(34,0),(34,3),(22,9),(22,13),(34,19),(34,22),(12,22),(12,26)]",
        // Mug: the axis fill is only the floor, between z=0 and z=0.14.
        "[(0.6,0),(0.6,1.4),(0.48,1.4),(0.48,0.14)]",
    ] {
        let (_, w) = eval(&format!("p = revolve({prof})"));
        assert_eq!(fill_warnings(&w), 0, "{prof}: {w:?}");
    }
}

#[test]
fn compact_dialect_warns_too() {
    let mut s = Scene::new();
    let obs = eval_script(&mut s, Dialect::Compact, "new r rev 32 5,0 10,0 10,5 5,5").unwrap();
    assert_eq!(fill_warnings(&obs.warnings), 1, "{:?}", obs.warnings);
    assert!(obs.warnings[0].contains("repeat 5,0 "));
    let closed = eval_script(
        &mut s,
        Dialect::Compact,
        "new ring rev 32 5,0 10,0 10,5 5,5 5,0",
    )
    .unwrap();
    assert!(closed.warnings.is_empty());
    assert_eq!(
        MeshInvariants::compute(s.get_part("ring").unwrap()).genus,
        1
    );
}

#[test]
fn scene_warns_for_translated_profile_after_removing_duplicates() {
    let mut s = Scene::new();
    let z = 10_000_000.0;
    let profile = [(5., z), (5., z), (10., z), (10., z + 5.), (5., z + 5.)];
    let inv = s
        .add_revolve("ring", &profile, 32, sculta_core::math::Vec3::ZERO)
        .unwrap();
    assert_eq!(inv.genus, 0);
    let warnings = s.take_warnings();
    assert_eq!(fill_warnings(&warnings), 1);
    assert!(warnings[0].contains("(5, 10000000)"));
}
