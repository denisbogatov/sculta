//! Results that depend on the order of edges or sources take that order from the input. Every
//! standard hash map gets its own seed, so repeating a call in one process is enough to notice an
//! order that comes from a map.
use sculta_core::boundary::winding_plan;
use sculta_core::import::read_dae_parts;
use sculta_core::math::Vec3;
use sculta_core::ops::{convex_hull_points, extract_mesh_imprint_segments};
use sculta_core::primitives::make_cylinder;
use sculta_core::repair::{repair_mesh, RepairOptions};
use sculta_core::PolyMesh;
use std::fmt::Debug;

const CALLS: usize = 24;

fn assert_repeats<T: PartialEq + Debug>(call: impl Fn() -> T) -> T {
    let first = call();
    for _ in 1..CALLS {
        assert_eq!(call(), first);
    }
    first
}

fn face_lists(mesh: &PolyMesh) -> Vec<Vec<usize>> {
    mesh.faces.iter().map(|f| f.verts.to_vec()).collect()
}

#[test]
fn hull_faces_keep_their_order() {
    let points: Vec<Vec3> = (0..30)
        .map(|i| {
            let (turn, z) = (f64::from(i) * 2.4, f64::from(i) / 14.5 - 1.0);
            let r = (1.05 - z * z).sqrt();
            Vec3::new(r * turn.cos(), r * turn.sin(), z)
        })
        .collect();
    let faces = assert_repeats(|| face_lists(&convex_hull_points(&points, 1).expect("hull")));
    assert_eq!(faces.len(), 2 * points.len() - 4, "every point is a corner of the hull");
}

#[test]
fn imprint_outline_keeps_its_order() {
    let disc = make_cylinder(1.0, 0.5, 24, 1);
    let outline = assert_repeats(|| extract_mesh_imprint_segments(&disc).expect("outline"));
    assert_eq!(outline.len(), 24);
}

/// A flat grid with square holes that touch only at corners, so that several ways lead on there.
#[test]
fn repair_fills_touching_holes_the_same_way() {
    const N: usize = 7;
    let mut grid = PolyMesh::new();
    for y in 0..=N {
        for x in 0..=N {
            grid.add_vert(Vec3::new(x as f64, y as f64, 0.0));
        }
    }
    for y in 0..N {
        for x in 0..N {
            let inside = (1..N - 1).contains(&x) && (1..N - 1).contains(&y);
            if inside && (x + y) % 2 == 0 {
                continue;
            }
            let v = y * (N + 1) + x;
            grid.add_face(vec![v, v + 1, v + N + 2, v + N + 1], 0, None);
        }
    }
    let repaired = assert_repeats(|| face_lists(&repair_mesh(&grid, &RepairOptions::default()).0));
    assert!(repaired.len() > grid.faces.len(), "the holes should be filled");
}

/// A strip of quads joined with a half twist has no consistent winding, so some faces must clash.
#[test]
fn one_sided_strips_get_the_same_winding_and_error() {
    let n = 12;
    let strip: Vec<Vec<usize>> = (0..n)
        .map(|i| {
            let (a, b) = (2 * i, 2 * i + 1);
            let (c, d) = if i + 1 < n { (a + 2, b + 2) } else { (1, 0) };
            vec![a, b, d, c]
        })
        .collect();
    let loops: Vec<&[usize]> = strip.iter().map(Vec::as_slice).collect();
    let error = assert_repeats(|| winding_plan(&loops).err()).expect("no consistent winding");
    assert!(error.contains("contradictory winding cycle"), "{error}");

    let mut mesh = PolyMesh::new();
    for i in 0..n {
        let turn = i as f64 / n as f64 * std::f64::consts::TAU;
        let out = Vec3::new(turn.cos(), turn.sin(), 0.0);
        let across = (out * (turn / 2.0).cos() + Vec3::Z * (turn / 2.0).sin()) * 0.3;
        mesh.add_vert(out * 2.0 - across);
        mesh.add_vert(out * 2.0 + across);
    }
    for face in &strip {
        mesh.add_face(face.clone(), 0, None);
    }
    let options = RepairOptions { fill_holes: false, ..RepairOptions::default() };
    assert_repeats(|| face_lists(&repair_mesh(&mesh, &options).0));
}

#[test]
fn dae_without_a_position_input_reads_the_first_source() {
    // Seven arrays of the same length; without <vertices> nothing says which one has positions.
    let sources: String = (1..=7)
        .map(|k| {
            format!(
                "<source id=\"s{k}\"><float_array id=\"a{k}\" count=\"12\">\
                 0 0 0 {k} 0 0 0 {k} 0 0 0 {k}</float_array></source>"
            )
        })
        .collect();
    let dae = format!(
        "<?xml version=\"1.0\"?><COLLADA version=\"1.4.1\"><library_geometries>\
         <geometry id=\"g\" name=\"tet\"><mesh>{sources}\
         <triangles count=\"4\"><p>0 2 1 0 1 3 1 2 3 2 0 3</p></triangles></mesh></geometry>\
         </library_geometries></COLLADA>"
    );
    let size = assert_repeats(|| {
        let (_, _, parts) = read_dae_parts(dae.as_bytes()).expect("read dae");
        parts[0].1.verts.iter().map(|v| v.x.max(v.y).max(v.z)).fold(0.0, f64::max)
    });
    assert_eq!(size, 1.0, "the first source has size 1");
}
