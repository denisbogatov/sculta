use sculta_core::Scene;
use sculta_lang::{eval_script, Dialect};

#[test]
fn strict_unions_preserve_point_and_edge_contacts() {
    let cases = [
        (
            // Two boxes that share the corner (1.5, 0.75, 1): 3 * 1.5 * 2 + 0.5 * 1 * 1.5.
            "p = box(3, 1.5, 2) | add(box(0.5, 1, 1.5), at=(1.75, 1.25, 1.75))",
            9.75,
            0,
            [2.0, 1.75, 2.5],
        ),
        (
            // The corner line of a 48-gon at x = 1.5 lies in a box face: 24 r^2 sin(2 pi / 48) h + 7.5.
            "p = cyl(1.5, 2, segs=48) | add(box(1, 2.5, 3), at=(2, 0.5, 0))",
            7.5 + 24.0 * 2.25 * (std::f64::consts::TAU / 48.0).sin() * 2.0,
            0,
            [2.5, 1.75, 1.5],
        ),
        (
            // Four edges of a square prism in the middles of a frame's inner walls:
            // (5^2 - 3^2) * 1.5 + 2 * 1.5^2 * 1.
            "p = box(5, 5, 1.5) | cut(box(3, 3, 2)) | add(cyl(1.5, 1, segs=4))",
            28.5,
            1,
            [2.5, 2.5, 0.75],
        ),
    ];
    for (src, ideal, genus, max) in cases {
        let mut scene = Scene::new();
        scene.strict_manifold = true;
        let obs = eval_script(&mut scene, Dialect::Pipe, src).unwrap();
        let part = &obs.parts["p"];
        assert!(obs.ok && part.watertight && part.consistent_winding, "{src}");
        assert_eq!(part.components, 2, "{src}");
        assert_eq!(part.genus, genus, "{src}");
        assert_eq!(part.bbox_max, max, "{src}");
        assert!((part.volume - ideal).abs() < 1e-9, "{src}: {}", part.volume);
    }
}
