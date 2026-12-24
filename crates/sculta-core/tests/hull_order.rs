use sculta_core::{math::Vec3, ops::convex_hull_points, MeshInvariants};

#[test]
fn hull_preserves_index_order_for_repeated_input() {
    let points = [
        Vec3::new(0., 0., 0.),
        Vec3::new(2., 0., 0.),
        Vec3::new(0., 2., 0.),
        Vec3::new(0., 0., 2.),
        Vec3::new(2., 2., 0.),
        Vec3::new(2., 0., 2.),
        Vec3::new(0., 2., 2.),
        Vec3::new(2., 2., 2.),
        Vec3::new(0.2, 0.2, 0.2),
    ];
    let run = || {
        let mesh = convex_hull_points(&points, 1).unwrap();
        assert!(MeshInvariants::compute(&mesh).is_valid_solid());
        assert_eq!((mesh.verts.len(), mesh.faces.len()), (8, 12));
        let loops: Vec<_> = mesh.faces.into_iter().map(|f| f.verts).collect();
        (mesh.verts, loops)
    };
    assert_eq!(run(), run());
}
