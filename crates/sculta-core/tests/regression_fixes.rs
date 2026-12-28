use sculta_core::boolean::has_overlapping_components;
use sculta_core::export::{write_glb_bytes, write_scene_glb_bytes};
use sculta_core::import::read_glb_bytes;
use sculta_core::math::Vec3;
use sculta_core::mesh::{Material, PolyMesh, Texture};
use sculta_core::primitives::{make_box, make_cylinder};
use sculta_core::render::{
    render_blueprint_svg_string, render_quad_png_bytes, render_view_png_bytes,
};
use sculta_core::uv::unwrap_lscm;
use std::sync::Arc;
use std::time::Instant;

/// Split a GLB into its JSON document and the payload of its binary chunk.
fn parse_glb(bytes: &[u8]) -> (serde_json::Value, &[u8]) {
    assert_eq!(&bytes[..4], b"glTF", "GLB magic");
    let json_len = u32::from_le_bytes(bytes[12..16].try_into().expect("4-byte json len")) as usize;
    let json: serde_json::Value =
        serde_json::from_slice(&bytes[20..20 + json_len]).expect("valid glb json");
    let bin_hdr = 20 + json_len;
    let bin_len =
        u32::from_le_bytes(bytes[bin_hdr..bin_hdr + 4].try_into().expect("4-byte bin len"))
            as usize;
    (json, &bytes[bin_hdr + 8..bin_hdr + 8 + bin_len])
}

#[test]
fn flat_normals_follow_mixed_face_offsets_and_repair_late_degeneracy() {
    let mut mesh = PolyMesh::new();
    mesh.smooth_angle_deg = None;
    mesh.verts = vec![
        Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z, Vec3::X + Vec3::Z,
        Vec3::new(2.0, 0.0, 0.5), Vec3::new(0.5, 0.0, 0.0),
    ];
    mesh.add_face(vec![0, 1, 2], 1, None);
    mesh.add_face(vec![0, 3, 4, 1], 2, None);
    mesh.add_face(vec![0, 1, 5, 4, 3], 3, None);
    let (normals, offsets) = mesh.compute_corner_normals_flat();
    assert_eq!(offsets, [0, 3, 7, 12]);
    assert_eq!(&normals[..3], &[Vec3::Z; 3]);
    assert_eq!(&normals[3..7], &[Vec3::Y; 4]);
    assert_eq!(&normals[7..], &[-Vec3::Y; 5]);

    // The final face has no normal, even though every preceding face was valid.
    mesh.add_face(vec![1, 6, 0], 4, None);
    let (repaired, offsets) = mesh.compute_corner_normals_flat();
    assert_eq!(offsets, [0, 3, 7, 12, 15]);
    assert_eq!(&repaired[..12], normals.as_slice());
    assert!(repaired[12..].iter().all(|n| n.z > 0.0 && (n.len() - 1.0).abs() < 1e-12));
}

#[test]
fn corner_normals_stay_in_face_order_across_group_cache_evictions() {
    let mut mesh = PolyMesh::new();
    mesh.smooth_angle_deg = Some(1.0);
    mesh.weighted_normals = true;
    mesh.verts = vec![Vec3::ZERO, Vec3::X];
    for i in 0..6 {
        let angle = std::f64::consts::TAU * i as f64 / 6.0;
        mesh.verts.push(Vec3::new(0.0, angle.cos(), angle.sin()));
    }
    // The first group recurs after one other group and again after five.
    // Its shared corners also move within the triangle.
    for (i, group) in [0, 1, 0, 2, 3, 4, 5, 0].into_iter().enumerate() {
        let mut indices = [0, 1, group + 2];
        indices.rotate_left(i % 3);
        mesh.add_face(indices.to_vec(), 1, None);
    }
    let (normals, offsets) = mesh.compute_corner_normals_flat();
    for fi in 0..mesh.faces.len() {
        for &n in &normals[offsets[fi]..offsets[fi + 1]] {
            assert!((n - mesh.face_normal(fi)).len() < 1e-12);
        }
    }
    assert_eq!(normals[0], normals[offsets[2] + 1]);
    assert_eq!(normals[0], normals[offsets[7] + 2]);
}

#[test]
fn identical_smoothing_masks_keep_distinct_fallbacks_when_normals_cancel() {
    let mut mesh = PolyMesh::new();
    mesh.smooth_angle_deg = Some(180.0);
    mesh.weighted_normals = true;
    mesh.verts = vec![Vec3::ZERO, Vec3::X, Vec3::Y];
    mesh.add_face(vec![0, 1, 2], 1, None);
    mesh.add_face(vec![0, 2, 1], 2, None);
    let (normals, _) = mesh.compute_corner_normals_flat();
    assert_eq!(&normals[..3], &[Vec3::Z; 3]);
    assert_eq!(&normals[3..], &[-Vec3::Z; 3]);
}

#[test]
fn short_faces_keep_fallback_normals_for_missing_vertices() {
    let mut mesh = PolyMesh::new();
    mesh.verts = vec![Vec3::ZERO, Vec3::Y, Vec3::Z];
    mesh.add_face(vec![0, 1, 2], 1, None);
    mesh.faces.push(sculta_core::Face::new(vec![0, usize::MAX], 2, 0));
    mesh.faces.push(sculta_core::Face::new(vec![99], 3, 0));
    for weighted in [true, false] {
        mesh.weighted_normals = weighted;
        for angle in [None, Some(35.0)] {
            mesh.smooth_angle_deg = angle;
            let (normals, offsets) = mesh.compute_corner_normals_flat();
            assert_eq!(offsets, [0, 3, 5, 6]);
            assert_eq!(&normals[3..], &[Vec3::X, Vec3::X, Vec3::Z]);
        }
    }
}

#[test]
fn weighted_corner_normals_distinguish_edges_from_polygon_diagonals() {
    let normals = |second: usize, tag: Option<&str>| {
        let mut mesh = PolyMesh::new();
        mesh.verts = vec![
            Vec3::ZERO,
            Vec3::X,
            Vec3::X + Vec3::Y,
            Vec3::Y,
            Vec3::new(-1.0, 0.0, 0.0005),
        ];
        // The slight tilt keeps both faces within the coplanar threshold.
        mesh.add_face(smallvec::smallvec![0, second, 4], 1, tag);
        mesh.add_face(smallvec::smallvec![0, 1, 2, 3], 2, None);
        let (normals, offsets) = mesh.compute_corner_normals_flat();
        assert_eq!(offsets, [0, 3, 7]);
        normals
    };

    // Vertex 1 belongs only to the quad. Its normal should tilt only when
    // the triangle shares the closing edge and has the same bevel status.
    let edge = normals(3, None);
    assert!(edge[4].x > 1e-5);
    assert_eq!(edge[0], edge[3]);
    assert_eq!(edge[1], edge[6]);
    assert_eq!(normals(2, None)[4], Vec3::Z);
    assert_eq!(normals(3, Some("bevel"))[4], Vec3::Z);
}

#[test]
fn coplanar_groups_compare_each_triangle_to_the_original_seed() {
    let mut mesh = PolyMesh::new();
    mesh.verts = vec![
        Vec3::ZERO,
        Vec3::X,
        Vec3::Y,
        Vec3::new(-1.0, 0.0, 0.001),
        Vec3::new(0.0, -1.0, 0.0013),
    ];
    // Each successive tilt is below the threshold, but the last face is
    // outside the first face's tolerance. Interleave a degenerate face.
    mesh.add_face(smallvec::smallvec![0, 1, 2], 1, None);
    mesh.add_face(smallvec::smallvec![0, 2, 2], 2, None);
    mesh.add_face(smallvec::smallvec![2, 3, 0], 3, None);
    mesh.add_face(smallvec::smallvec![3, 4, 0], 4, None);
    let normals = mesh.compute_corner_normals();
    // Vertices 1 and 4 each see just their own group.
    assert!((normals[0][1].x - 0.0005).abs() < 1e-9);
    assert_eq!(normals[0][1].y, 0.0);
    assert!(normals[3][1].y > 0.001);
    assert!(normals[1].iter().all(|n| n.is_finite()));
}

#[test]
fn weighted_quad_shares_coordinates_without_changing_normal_or_area() {
    let mut mesh = PolyMesh::new();
    let origin = Vec3::new(1e6, -2e6, 3e6);
    mesh.verts = vec![
        origin,
        origin + Vec3::X,
        origin + Vec3::new(1.5, 2.0, 0.5),
        origin + Vec3::Y,
        origin + Vec3::Z,
    ];
    mesh.add_face(smallvec::smallvec![0, 1, 2, 3], 1, None);
    mesh.add_face(smallvec::smallvec![1, 0, 4], 2, None);
    mesh.smooth_angle_deg = Some(180.0);
    mesh.weighted_normals = true;
    // Both angles at the shared origin are right angles, so only area
    // affects the relative weights of the nonplanar quad and triangle.
    let expected = (mesh.face_normal(0) * mesh.face_area(0)
        + mesh.face_normal(1) * mesh.face_area(1))
        .normalized();
    let (normals, offsets) = mesh.compute_corner_normals_flat();
    assert_eq!(offsets, [0, 4, 7]);
    for i in [0, 5] {
        assert!((normals[i] - expected).len() < 1e-12);
    }
}

#[test]
fn degenerate_corner_fallback_keeps_area_weights_in_all_shading_modes() {
    let mut mesh = PolyMesh::new();
    mesh.verts = vec![
        Vec3::ZERO,
        Vec3::X,
        Vec3::Y,
        Vec3::Z * 2.0,
        Vec3::X * 2.0,
        Vec3::X * 3.0,
    ];
    // The two right angles at the origin face +Z and +Y with areas 0.5 and 2.
    mesh.add_face(smallvec::smallvec![0, 1, 2], 1, None);
    mesh.add_face(smallvec::smallvec![0, 3, 4], 2, None);
    mesh.add_face(smallvec::smallvec![0, 4, 5], 3, None); // collinear
    let area_normal = (Vec3::Z + Vec3::Y * 4.0).normalized();
    for weighted in [true, false] {
        mesh.weighted_normals = weighted;
        for smooth in [None, Some(100.0)] {
            mesh.smooth_angle_deg = smooth;
            let (normals, offsets) = mesh.compute_corner_normals_flat();
            assert_eq!(offsets, [0, 3, 6, 9]);
            assert!((normals[6] - area_normal).len() < 1e-12);
            let expected = match smooth {
                None => Vec3::Z,
                Some(_) if weighted => area_normal,
                Some(_) => (Vec3::Y + Vec3::Z).normalized(),
            };
            assert!((normals[0] - expected).len() < 1e-12);
        }
    }
}

#[test]
fn corner_weights_stay_aligned_across_degenerate_faces() {
    let mut mesh = PolyMesh::new();
    mesh.verts = vec![
        Vec3::ZERO,
        Vec3::X,
        Vec3::X + Vec3::Y,
        Vec3::Z,
        Vec3::X + Vec3::Z,
        Vec3::X * 0.5,
        Vec3::Y,
    ];
    mesh.add_face(smallvec::smallvec![0, 1, 2], 1, None);
    mesh.add_face(smallvec::smallvec![0, 5, 1], 2, None); // collinear
    mesh.add_face(smallvec::smallvec![1, 0, 3, 4], 3, None);
    mesh.add_face(smallvec::smallvec![0, 3, 6], 4, None);
    mesh.smooth_angle_deg = Some(100.0);

    // The origin sees 45° of +Z, 90° of +Y and 90° of -X.
    // The quad has twice the area of either triangle.
    for weighted in [false, true] {
        mesh.weighted_normals = weighted;
        let (normals, offsets) = mesh.compute_corner_normals_flat();
        assert_eq!(offsets, [0, 3, 6, 10, 13]);
        let y = if weighted { 4.0 } else { 2.0 };
        let origin = Vec3::new(-2.0, y, 1.0).normalized();
        for i in [0, 7, 10] {
            assert!((normals[i] - origin).len() < 1e-12);
        }
        let right = Vec3::new(0.0, y, 2.0).normalized();
        for i in [1, 6] {
            assert!((normals[i] - right).len() < 1e-12);
        }
    }

    mesh.smooth_angle_deg = None;
    let (flat, _) = mesh.compute_corner_normals_flat();
    assert_eq!(flat[0], Vec3::Z);
    assert_eq!(flat[7], Vec3::Y);
    assert_eq!(flat[10], -Vec3::X);
    assert!(flat[3..6].iter().all(|n| n.is_finite()));
}

#[test]
fn weighted_normals_keep_the_last_bit_of_a_full_fan() {
    for count in [64, 65] {
        let mut mesh = PolyMesh::new();
        mesh.add_vert(Vec3::ZERO);
        // The triangles share only the center, keeping their area groups
        // separate. Only the final triangle tilts.
        for i in 1..=count {
            let z = if i == count { 0.25 } else { 0.0 };
            let a = mesh.add_vert(Vec3::X);
            let b = mesh.add_vert(Vec3::new(0.0, 1.0, z));
            mesh.add_face(smallvec::smallvec![0, a, b], 1, None);
        }
        let (normals, _) = mesh.compute_corner_normals_flat();
        assert!(normals[0].y < 0.0);

        // A disconnected bevel forces the general mask path without
        // changing any of the original faces' contributions.
        let start = mesh.verts.len();
        mesh.verts.extend([Vec3::X, Vec3::Y, Vec3::Z]);
        mesh.add_face(smallvec::smallvec![start, start + 1, start + 2], 2, Some("bevel"));
        let (general, _) = mesh.compute_corner_normals_flat();
        assert_eq!(normals, general[..normals.len()]);
    }
}

#[test]
fn weighted_normals_apply_primary_face_across_mask_boundaries() {
    let mut mesh = PolyMesh::new();
    mesh.add_vert(Vec3::ZERO);
    for y in -64..=0 {
        mesh.add_vert(Vec3::new(1.0, f64::from(y), 0.0));
    }
    for i in 1..=64 {
        mesh.add_face(smallvec::smallvec![0, i, i + 1], 1, Some("bevel"));
    }
    // The only primary face at the center is the 65th incident triangle.
    let end = mesh.add_vert(Vec3::new(1.0, 1.0, 0.2));
    let primary = mesh.add_face(smallvec::smallvec![0, end - 1, end], 2, None);
    let expected = mesh.face_normal(primary);
    let (normals, offsets) = mesh.compute_corner_normals_flat();
    for &start in &offsets[..mesh.faces.len()] {
        assert!((normals[start] - expected).len() < 1e-12);
    }
    // The outer tip sees only bevel faces.
    assert_eq!(normals[1], Vec3::Z);
}

/// The raw little-endian f32 components of one tightly packed accessor.
fn accessor_f32(json: &serde_json::Value, bin: &[u8], accessor: &serde_json::Value, comps: usize) -> Vec<f32> {
    let acc = &json["accessors"][accessor.as_u64().expect("accessor index") as usize];
    assert_eq!(acc["componentType"], 5126, "float accessor");
    let view = &json["bufferViews"][acc["bufferView"].as_u64().expect("view index") as usize];
    let start = view["byteOffset"].as_u64().unwrap_or(0) + acc["byteOffset"].as_u64().unwrap_or(0);
    let len = acc["count"].as_u64().expect("count") as usize * comps * 4;
    bin[start as usize..start as usize + len]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

#[test]
fn zero_area_slivers_still_get_unit_normals() {
    let mut mesh = make_box(1.0, 1.0, 1.0, 1);
    mesh.translate(Vec3::new(1000.0, -500.0, 250.0));
    let middle = mesh.add_vert((mesh.verts[0] + mesh.verts[1]) * 0.5);
    mesh.add_face(smallvec::smallvec![0, middle, 1], 2, None);

    for smooth in [None, Some(38.0)] {
        mesh.smooth_angle_deg = smooth;
        mesh.weighted_normals = smooth.is_some();
        for n in mesh.compute_corner_normals().iter().flatten() {
            assert!(n.is_finite() && (n.len() - 1.0).abs() <= 1e-6, "{smooth:?}: {n:?}");
        }
        let glb = write_glb_bytes(&mesh, true).expect("GLB with a sliver");
        let (json, bin) = parse_glb(&glb);
        for prim in json["meshes"][0]["primitives"].as_array().expect("primitives") {
            for n in accessor_f32(&json, bin, &prim["attributes"]["NORMAL"], 3).chunks_exact(3) {
                let len_sq: f32 = n.iter().map(|c| c * c).sum();
                assert!((len_sq - 1.0).abs() <= 1e-4, "{smooth:?}: exported normal {n:?}");
            }
        }
    }
}

#[test]
fn glb_welds_repeated_corners_but_preserves_seams() {
    let vertex_count = |mesh: &PolyMesh| {
        let bytes = write_glb_bytes(mesh, true).expect("GLB");
        let (json, _) = parse_glb(&bytes);
        let pos = &json["meshes"][0]["primitives"][0]["attributes"]["POSITION"];
        json["accessors"][pos.as_u64().unwrap() as usize]["count"].as_u64().unwrap()
    };
    let mut mesh = PolyMesh::new();
    mesh.verts = vec![Vec3::ZERO, Vec3::X, Vec3::Y];
    mesh.add_face(smallvec::smallvec![0, 1, 2], 1, None);
    mesh.add_face(smallvec::smallvec![0, 1, 2], 2, None);
    assert_eq!(vertex_count(&mesh), 3);

    mesh.faces[1].verts.reverse();
    assert_eq!(vertex_count(&mesh), 6);
    mesh.faces[1].verts.reverse();
    for f in &mut mesh.faces {
        f.uvs = vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    }
    mesh.faces[1].uvs[0][0] = 0.25;
    assert_eq!(vertex_count(&mesh), 4);
    for f in &mut mesh.faces {
        f.uvs.clear();
        f.colors = vec![[1.0; 4]; 3];
    }
    mesh.faces[1].colors[1][0] = 0.5;
    assert_eq!(vertex_count(&mesh), 4);
}

/// Both primitives of `mesh_i` use their own vertices, 16-bit indices and fewer vertices than indices.
fn assert_two_welded_u16_primitives(json: &serde_json::Value, mesh_i: usize) {
    let prims = json["meshes"][mesh_i]["primitives"].as_array().expect("primitives");
    assert_eq!(prims.len(), 2, "one primitive per material");
    let accessor = |v: &serde_json::Value| &json["accessors"][v.as_u64().expect("accessor") as usize];
    for prim in prims {
        let indices = accessor(&prim["indices"]);
        assert_eq!(indices["componentType"], 5123, "small primitives use u16 indices");
        let verts = accessor(&prim["attributes"]["POSITION"])["count"].as_u64().expect("vertices");
        assert!(verts < indices["count"].as_u64().expect("indices"), "corners are welded");
    }
    assert_ne!(prims[0]["attributes"]["POSITION"], prims[1]["attributes"]["POSITION"]);
}

#[test]
fn glb_welds_flat_meshes_into_compact_u16_primitives_per_material() {
    let painted = |mut mesh: PolyMesh, name: &str, color: [f32; 4]| {
        mesh.assign_material(Material { name: name.into(), color, ..Default::default() }, None);
        mesh
    };
    let mut a = painted(make_cylinder(0.1, 1.0, 16, 1), "steel", [0.6, 0.6, 0.7, 1.0]);
    a.append_mesh(&painted(make_box(0.4, 0.4, 0.1, 2), "wood", [0.5, 0.3, 0.1, 1.0]));
    // Explicitly test flat raw mesh (smooth_angle_deg = None, no UVs)
    a.smooth_angle_deg = None;
    a.weighted_normals = false;
    let glb = write_glb_bytes(&a, true).expect("GLB of two materials");
    assert_two_welded_u16_primitives(&parse_glb(&glb).0, 0);

    let arc_a = Arc::new(a);
    let scene_glb = write_scene_glb_bytes(&[("post", &arc_a, [0.0; 3])], true).expect("scene GLB");
    assert_two_welded_u16_primitives(&parse_glb(&scene_glb).0, 0);

    // Round-trip import succeeds with u16 indices and reconstructs 4-gon quads via `quad_tris`
    let rt = read_glb_bytes(&glb).expect("re-import");
    assert!(rt.faces.iter().any(|f| f.verts.len() == 4));
    assert_eq!(rt.triangulated().faces.len(), arc_a.triangulated().faces.len());
}

#[test]
fn unwrapping_long_tubes_is_repeatable_fold_free_and_fills_the_atlas() {
    use sculta_core::boolean::{boolean_op, BoolOp};
    use sculta_core::primitives::make_tube;

    let tube = |path: &[(f64, f64)]| {
        let path: Vec<Vec3> = path.iter().map(|&(x, z)| Vec3::new(x, 0.0, z)).collect();
        make_tube(&path, 0.045, 16, false, 1).expect("tube")
    };
    let unite = |body: PolyMesh, mut part: PolyMesh, at: Vec3| {
        part.translate(at);
        boolean_op(&body, &part, BoolOp::Union, None, 9).expect("union")
    };

    // A handrail on two posts.
    let mut base = tube(&[(-4.0, 0.85), (-1.5, 0.85), (1.5, 0.35), (4.0, 0.35)]);
    base = unite(base, make_cylinder(0.032, 0.85, 12, 2), Vec3::new(-3.4, 0.0, 0.445));
    base = unite(base, make_cylinder(0.032, 0.35, 12, 3), Vec3::new(3.4, 0.0, 0.195));
    let mut run1 = base.clone();
    let mut run2 = base;
    let first = unwrap_lscm(&mut run1, 45.0, 0.01).expect("first unwrap");
    let second = unwrap_lscm(&mut run2, 45.0, 0.01).expect("second unwrap");
    assert_eq!(first.charts, second.charts);
    assert!((first.utilization - second.utilization).abs() <= 1e-12);
    assert_eq!((first.inverted_tris, second.inverted_tris), (0, 0));
    assert!(first.utilization >= 0.25, "utilization {:.3}", first.utilization);
    assert_eq!(write_glb_bytes(&run1, true).expect("GLB"), write_glb_bytes(&run2, true).expect("GLB"));

    // The same rail with more bends, over four separate foot plates.
    let mut rail = tube(&[(-4.0, 0.85), (-2.5, 0.85), (-1.0, 0.85), (0.5, 0.60), (2.0, 0.35), (4.0, 0.35)]);
    for (i, x) in [-3.4, -1.5, 1.5, 3.4].into_iter().enumerate() {
        rail = unite(rail, make_box(0.32, 0.42, 0.03, 10 + i as u32), Vec3::new(x, 0.0, 0.015));
    }
    let stats = unwrap_lscm(&mut rail, 45.0, 0.01).expect("unwrap rail with plates");
    assert_eq!(stats.inverted_tris, 0);
    assert!(stats.utilization >= 0.45, "utilization {:.3}", stats.utilization);
}

#[test]
fn every_view_frames_an_elongated_beam() {
    const PNG_SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";
    let beam = make_box(8.0, 0.4, 0.4, 1);
    assert!(render_quad_png_bytes(&beam, 256).expect("quad call").starts_with(PNG_SIGNATURE));

    let mut rendered: Vec<Vec<u8>> = Vec::new();
    for view in ["quad", "front", "back", "right", "left", "top", "iso"] {
        let bytes = render_view_png_bytes(&beam, 256, view).expect("named view");
        assert!(bytes.starts_with(PNG_SIGNATURE), "view '{view}'");
        assert!(bytes.len() > 1500, "view '{view}' PNG too small ({} bytes)", bytes.len());
        rendered.push(bytes);
    }
    assert_ne!(rendered[1], rendered[3], "front and right views of 20:1 beam must differ");
    assert_ne!(rendered[1], rendered[6], "front and iso views of 20:1 beam must differ");

    let svg = render_blueprint_svg_string(&beam, "beam").expect("blueprint");
    for label in ["8.000 m", "0.400 m"] {
        assert!(svg.contains(label), "blueprint lacks the {label} dimension");
    }
}

#[test]
fn a_thousand_disjoint_shells_are_checked_quickly_and_exactly() {
    let cube_at = |size: f64, x: f64, y: f64, z: f64| {
        let mut cube = make_box(size, size, size, 1);
        cube.translate(Vec3::new(x, y, z));
        cube
    };
    // 25 x 8 x 5 cubes of size 0.4 with gaps of 0.3.
    let mut crowd = PolyMesh::new();
    for (x, y, z) in (0..25).flat_map(|x| (0..8).flat_map(move |y| (0..5).map(move |z| (x, y, z)))) {
        crowd.append_mesh(&cube_at(0.4, 0.7 * f64::from(x), 0.7 * f64::from(y), 0.7 * f64::from(z)));
    }
    let clock = Instant::now();
    let overlap = has_overlapping_components(&crowd);
    let spent = clock.elapsed().as_millis();
    assert!(!overlap, "no two of the 1000 cubes meet");
    let allowed = if cfg!(debug_assertions) { 2000 } else { 250 };
    assert!(spent < allowed, "{spent} ms for 1000 shells, {allowed} ms allowed");

    // The same answer turns around when one more cube reaches 0.05 into the cube at (8.4, 2.8, 1.4).
    crowd.append_mesh(&cube_at(0.2, 8.65, 2.85, 1.45));
    assert!(has_overlapping_components(&crowd), "one pair of 1001 overlaps");

    // An inward shell well inside another one bounds a void and is no overlap.
    let mut void = cube_at(0.8, 0.3, -0.2, 0.1);
    void.flip_winding();
    let mut casting = cube_at(3.0, 0.0, 0.0, 0.0);
    casting.append_mesh(&void);
    assert!(!has_overlapping_components(&casting), "the void lies inside the casting");
}

/// Number of different (position, normal) pairs among the triangle corners of `mesh`, rounded as
/// finely as the GLB writer does: micrometres for positions, 1e-4 for normals.
fn distinct_smooth_corners(mesh: &PolyMesh) -> usize {
    let rounded = |v: Vec3, steps: f64| {
        [v.x, v.y, v.z].map(|c| (f64::from(c as f32) * steps).round() as i64)
    };
    let normals = mesh.compute_corner_normals();
    let mut corners = std::collections::HashSet::new();
    for (face, normals) in mesh.faces.iter().zip(&normals) {
        for (&vert, normal) in face.verts.iter().zip(normals) {
            assert!((normal.len_sq() - 1.0).abs() < 1e-9, "unit normal, got {normal:?}");
            corners.insert((rounded(mesh.verts[vert], 1e6), rounded(*normal, 1e4)));
        }
    }
    corners.len()
}

/// Attributes of the first primitive of mesh `index`.
fn primitive_attributes(json: &serde_json::Value, index: usize) -> &serde_json::Value {
    &json["meshes"][index]["primitives"][0]["attributes"]
}

/// Number of entries in the accessor of attribute `name`, or `None` without that attribute.
fn attribute_count(json: &serde_json::Value, mesh: usize, name: &str) -> Option<usize> {
    let accessor = primitive_attributes(json, mesh).get(name)?.as_u64().expect("accessor index");
    Some(json["accessors"][accessor as usize]["count"].as_u64().expect("count") as usize)
}

#[test]
fn test_glb_omits_unused_texcoord0_and_welds_smooth_vertices_without_45deg_splits() {
    use sculta_core::primitives::{make_sphere, make_thread};

    // The normals of both shapes turn through every octant, so a weld that depended on the
    // dominant axis of a normal would split some of their vertices.
    let mut ball = make_sphere(1.75, 40, 22, 1);
    ball.smooth_angle_deg = Some(75.0);
    let mut screw = make_thread(0.3, 0.42, 0.2, 4.0, 28, 2).expect("thread");
    screw.smooth_angle_deg = Some(180.0);
    for mesh in [&mut ball, &mut screw] {
        mesh.weighted_normals = true;
        let glb = write_glb_bytes(mesh, true).expect("smooth GLB");
        let (json, _) = parse_glb(&glb);
        assert_eq!(attribute_count(&json, 0, "TEXCOORD_0"), None, "no face has UVs");
        let written = attribute_count(&json, 0, "POSITION").expect("positions");
        assert_eq!(attribute_count(&json, 0, "NORMAL"), Some(written));
        assert_eq!(written, distinct_smooth_corners(mesh), "one vertex per position and normal");

        // Triangles and quads come back whole, larger faces as triangles.
        let back = read_glb_bytes(&glb).expect("import smooth GLB");
        let pieces = |sides: usize| if sides > 4 { sides - 2 } else { 1 };
        let faces: usize = mesh.faces.iter().map(|f| pieces(f.verts.len())).sum();
        assert_eq!(back.faces.len(), faces);
        assert_eq!(back.triangulated().faces.len(), mesh.triangulated().faces.len());
    }

    // In a scene each mesh decides for itself.
    let mut crate_box = make_box(1.2, 0.8, 0.6, 3);
    unwrap_lscm(&mut crate_box, 45.0, 0.01).expect("unwrap");
    let (crate_box, ball) = (Arc::new(crate_box), Arc::new(ball));
    let placed = [("crate", &crate_box, [0.0, 4.0, 0.0]), ("ball", &ball, [0.0; 3])];
    let scene = write_scene_glb_bytes(&placed, true).expect("scene GLB");
    let (json, _) = parse_glb(&scene);
    assert!(attribute_count(&json, 0, "TEXCOORD_0").is_some(), "the crate keeps its UVs");
    assert_eq!(attribute_count(&json, 1, "TEXCOORD_0"), None, "the ball has none");

    // UVs on one face only: the whole primitive gets an entry per vertex.
    let mut partly = make_box(0.5, 1.5, 1.0, 4);
    partly.faces[3].uvs = vec![[0.2, 0.1], [0.9, 0.1], [0.9, 0.7], [0.2, 0.7]];
    let glb = write_glb_bytes(&partly, true).expect("partly unwrapped GLB");
    let (json, _) = parse_glb(&glb);
    let uvs = attribute_count(&json, 0, "TEXCOORD_0").expect("UVs of the one face");
    assert_eq!(Some(uvs), attribute_count(&json, 0, "POSITION"));
}

/// Every (POSITION, TEXCOORD_0) pair of the first primitive, rounded so welding order does not matter.
fn position_uv_pairs(glb: &[u8]) -> Vec<[i64; 5]> {
    let (json, bin) = parse_glb(glb);
    let attrs = &json["meshes"][0]["primitives"][0]["attributes"];
    let read = |acc_i: &serde_json::Value, comps: usize| -> Vec<f32> {
        let acc = &json["accessors"][acc_i.as_u64().expect("accessor index") as usize];
        let bv = &json["bufferViews"][acc["bufferView"].as_u64().expect("bufferView") as usize];
        let off = (bv["byteOffset"].as_u64().unwrap_or(0) + acc["byteOffset"].as_u64().unwrap_or(0)) as usize;
        let n = acc["count"].as_u64().expect("count") as usize * comps;
        (0..n)
            .map(|i| f32::from_le_bytes(bin[off + 4 * i..off + 4 * i + 4].try_into().expect("4-byte float")))
            .collect()
    };
    let pos = read(&attrs["POSITION"], 3);
    let uv = read(&attrs["TEXCOORD_0"], 2);
    let mut pairs: Vec<[i64; 5]> = pos
        .chunks_exact(3)
        .zip(uv.chunks_exact(2))
        .map(|(p, t)| [p[0], p[1], p[2], t[0], t[1]].map(|x| (x as f64 * 1e4).round() as i64))
        .collect();
    pairs.sort_unstable();
    pairs.dedup();
    pairs
}

/// A GLB from a glTF JSON document and its binary chunk.
fn assemble_glb(json: &serde_json::Value, bin: &[u8]) -> Vec<u8> {
    let mut json_bytes = serde_json::to_vec(json).expect("json");
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let total = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&u32::try_from(total).expect("GLB size").to_le_bytes());
    glb.extend_from_slice(&u32::try_from(json_bytes.len()).expect("JSON size").to_le_bytes());
    glb.extend_from_slice(b"JSON");
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&u32::try_from(bin.len()).expect("BIN size").to_le_bytes());
    glb.extend_from_slice(b"BIN\0");
    glb.extend_from_slice(bin);
    glb
}

#[test]
fn test_glb_import_keeps_texcoord0_through_a_round_trip() {
    // glTF 2.0 "Vertex Attributes": TEXCOORD_n is VEC2 float32, unorm8 or unorm16. An imported UV
    // layout is the artist's: it has to come back out unchanged, not be dropped or regenerated.
    let mut uv_box = make_box(1.0, 1.0, 1.0, 3);
    unwrap_lscm(&mut uv_box, 45.0, 0.01).expect("unwrap box");
    let glb = write_glb_bytes(&uv_box, true).expect("export unwrapped box");
    let imported = read_glb_bytes(&glb).expect("import unwrapped box");
    assert!(
        imported.faces.iter().all(|f| f.uvs.len() == f.verts.len()),
        "every imported face keeps one UV per corner"
    );
    let again = write_glb_bytes(&imported, true).expect("re-export imported box");
    let (json, _) = parse_glb(&again);
    assert!(
        json["meshes"][0]["primitives"][0]["attributes"].get("TEXCOORD_0").is_some(),
        "re-export writes TEXCOORD_0"
    );
    assert_eq!(position_uv_pairs(&glb), position_uv_pairs(&again), "UVs survive the round trip");

    // unorm16 texture coordinates (normalized UNSIGNED_SHORT) decode to value / 65535.
    let (mut json, bin) = parse_glb(&glb);
    let uv_acc_i = json["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"].as_u64().expect("uv accessor") as usize;
    let bin_bytes = bin.to_vec();
    let floats_acc = json["accessors"][uv_acc_i].clone();
    let bv = &json["bufferViews"][floats_acc["bufferView"].as_u64().expect("uv bufferView") as usize];
    let off = (bv["byteOffset"].as_u64().unwrap_or(0) + floats_acc["byteOffset"].as_u64().unwrap_or(0)) as usize;
    let count = floats_acc["count"].as_u64().expect("uv count") as usize;
    let mut unorm = Vec::with_capacity(count * 4);
    for i in 0..count * 2 {
        let f = f32::from_le_bytes(bin_bytes[off + 4 * i..off + 4 * i + 4].try_into().expect("uv float"));
        unorm.extend_from_slice(&((f.clamp(0.0, 1.0) * 65535.0).round() as u16).to_le_bytes());
    }
    let mut new_bin = bin_bytes;
    let unorm_off = new_bin.len();
    new_bin.extend_from_slice(&unorm);
    while new_bin.len() % 4 != 0 {
        new_bin.push(0);
    }
    let bv_count = json["bufferViews"].as_array().expect("bufferViews").len();
    json["bufferViews"].as_array_mut().expect("bufferViews").push(serde_json::json!({
        "buffer": 0, "byteOffset": unorm_off, "byteLength": unorm.len()
    }));
    json["buffers"][0]["byteLength"] = serde_json::json!(new_bin.len());
    json["accessors"][uv_acc_i] = serde_json::json!({
        "bufferView": bv_count, "componentType": 5123, "normalized": true, "count": count, "type": "VEC2"
    });
    let unorm_glb = assemble_glb(&json, &new_bin);
    let from_unorm = read_glb_bytes(&unorm_glb).expect("import unorm16 UVs");
    let unorm_again = write_glb_bytes(&from_unorm, true).expect("re-export unorm16 import");
    let a = position_uv_pairs(&glb);
    let b = position_uv_pairs(&unorm_again);
    assert_eq!(a.len(), b.len(), "same welded vertices");
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x[..3], y[..3], "same positions");
        assert!((x[3] - y[3]).abs() <= 1 && (x[4] - y[4]).abs() <= 1, "unorm16 UV within one step: {x:?} {y:?}");
    }

    // An accessor without a bufferView holds zeros or sparse data: the mesh loads, without UVs.
    json["accessors"][uv_acc_i].as_object_mut().expect("uv accessor object").remove("bufferView");
    let no_view = read_glb_bytes(&assemble_glb(&json, &new_bin)).expect("import UVs without a bufferView");
    assert!(no_view.faces.iter().all(|f| f.uvs.is_empty()), "no bufferView: no UVs, no error");
}

/// A 2 x 2 RGB PNG: red, green, blue and yellow.
const TINY_PNG: [u8; 79] = [
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x08, 0x02, 0x00, 0x00, 0x00, 0xfd, 0xd4, 0x9a,
    0x73, 0x00, 0x00, 0x00, 0x16, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0xb8, 0xa3, 0xa1, 0xa1,
    0x71, 0xc2, 0x86, 0x41, 0xce, 0xe6, 0xd2, 0x87, 0x3b, 0x46, 0x00, 0x23, 0x2c, 0x05, 0x83, 0x89,
    0x2c, 0x74, 0xf2, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
];
/// Only the signature of a JPEG matters here: nothing decodes it.
const JPEG_STUB: [u8; 10] = [0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, b'J', b'F', b'I', b'F'];

/// An unwrapped block whose only material, "label", has a base-colour and an emissive image.
fn textured_box() -> PolyMesh {
    let image = |name: &str, mime, bytes: &[u8], sampler| {
        Some(Texture { name: name.to_owned(), mime, data: Arc::from(bytes), sampler })
    };
    let mut block = make_box(1.5, 1.0, 0.5, 1);
    unwrap_lscm(&mut block, 45.0, 0.01).expect("a block can be unwrapped");
    block.faces.iter_mut().for_each(|face| face.mat_id = 0);
    let mut label = Material { name: "label".to_owned(), ..Material::default() };
    label.color = [1.0; 4];
    label.emissive = [1.0; 3];
    // Nearest-pixel filters and clamped edges for one image, nothing stated for the other.
    label.base_color_tex = image("albedo", "image/png", &TINY_PNG, [9728, 9728, 33071, 33071]);
    label.emissive_tex = image("", "image/jpeg", &JPEG_STUB, [0; 4]);
    block.materials = vec![label];
    block
}

/// An image of a GLB: its MIME type and the encoded bytes.
type StoredImage = (String, Vec<u8>);

/// Every image in a GLB, in document order.
fn images_in(glb: &[u8]) -> Vec<StoredImage> {
    let (doc, bin) = parse_glb(glb);
    let number = |object: &serde_json::Value, key: &str| object[key].as_u64().map(|n| n as usize);
    let mut found = Vec::new();
    for image in doc["images"].as_array().into_iter().flatten() {
        let view = &doc["bufferViews"][number(image, "bufferView").expect("an embedded image")];
        let from = number(view, "byteOffset").unwrap_or_default();
        let (_, rest) = bin.split_at(from);
        let mime = image["mimeType"].as_str().expect("an embedded image has a type");
        found.push((mime.to_owned(), rest[..number(view, "byteLength").expect("a length")].to_vec()));
    }
    found
}

/// The two images of [`textured_box`] as a file stores them.
fn label_images() -> [StoredImage; 2] {
    [("image/png".to_owned(), TINY_PNG.to_vec()), ("image/jpeg".to_owned(), JPEG_STUB.to_vec())]
}

fn label_material(mesh: &PolyMesh) -> &Material {
    mesh.materials.iter().find(|m| m.name == "label").expect("label material")
}

#[test]
fn a_glb_leads_from_each_material_slot_to_its_image_and_sampler() {
    let block = textured_box();
    let glb = write_glb_bytes(&block, true).expect("export textured box");
    assert_eq!(images_in(&glb), label_images());
    let (doc, _) = parse_glb(&glb);
    let at = |path: String| doc.pointer(&path).unwrap_or_else(|| panic!("no {path} in {doc}"));
    at("/meshes/0/primitives/0/attributes/TEXCOORD_0".into());

    let label = label_material(&block);
    for (slot, source) in [
        ("pbrMetallicRoughness/baseColorTexture", &label.base_color_tex),
        ("emissiveTexture", &label.emissive_tex),
    ] {
        let source = source.as_ref().expect("the block has both images");
        let texture = at(format!("/textures/{}", at(format!("/materials/0/{slot}/index"))));
        let image = at(format!("/images/{}", texture["source"]));
        assert_eq!(image["mimeType"], source.mime, "{slot}");
        assert_eq!(image["name"].as_str().unwrap_or_default(), source.name, "{slot}");
        // Four zeros mean that nothing was stated, and then the file states nothing either.
        let sampler = texture.get("sampler").map(|index| at(format!("/samplers/{index}")));
        let stated = ["magFilter", "minFilter", "wrapS", "wrapT"].map(|key| {
            sampler.map_or(0, |sampler| sampler[key].as_u64().unwrap_or_else(|| panic!("{slot}: no {key}")))
        });
        assert_eq!(stated, source.sampler.map(u64::from), "{slot}");
    }
    assert_eq!(doc["samplers"].as_array().map(Vec::len), Some(1), "only one image states how it is sampled");
}

#[test]
fn imported_images_equal_the_originals_and_scenes_share_them() {
    let slots = |mesh: &PolyMesh| {
        let label = label_material(mesh);
        [&label.base_color_tex, &label.emissive_tex].map(|image| image.clone().expect("both images"))
    };
    let original = textured_box();
    let mut current = original.clone();
    let mut files = Vec::new();
    // What the second trip writes was read by the first.
    for trip in 1..=2 {
        let glb = write_glb_bytes(&current, true).expect("export");
        assert_eq!(images_in(&glb), label_images(), "trip {trip}");
        current = read_glb_bytes(&glb).expect("import");
        assert_eq!(slots(&current), slots(&original), "trip {trip}");
        files.push(parse_glb(&glb).0["samplers"].clone());
    }
    assert_eq!(files[0], files[1], "the samplers changed on the way");

    let part = Arc::new(current);
    let copies = ["near", "middle", "far"].map(|name| (name, &part, [0.0, 2.0 * name.len() as f64, 0.0]));
    let scene = write_scene_glb_bytes(&copies, true).expect("scene of three copies");
    assert_eq!(images_in(&scene), label_images(), "each image is written once");
    let (doc, _) = parse_glb(&scene);
    let materials = doc["materials"].as_array().expect("materials");
    let textured = materials.iter().filter(|m| m.pointer("/pbrMetallicRoughness/baseColorTexture").is_some());
    assert!(textured.count() > 0, "no material uses the image");
}

#[test]
fn scene_preserves_distinct_texture_samplers() {
    let a = Arc::new(textured_box());
    let mut b = (*a).clone();
    b.materials[0].base_color_tex.as_mut().expect("albedo").sampler = [9729, 9729, 10497, 10497];
    let b = Arc::new(b);
    let glb = write_scene_glb_bytes(&[("a", &a, [0.0; 3]), ("b", &b, [3.0, 0.0, 0.0])], true)
        .expect("export differently sampled boxes");
    let (doc, _) = parse_glb(&glb);
    assert_eq!(doc["images"].as_array().expect("images").len(), 2);
    let filters: Vec<_> = doc["nodes"].as_array().expect("nodes").iter().map(|node| {
        let mesh = node["mesh"].as_u64().expect("mesh") as usize;
        let mat = doc["meshes"][mesh]["primitives"][0]["material"].as_u64().expect("material") as usize;
        let tex = doc["materials"][mat]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
            .as_u64().expect("base texture") as usize;
        let sampler = doc["textures"][tex]["sampler"].as_u64().expect("sampler") as usize;
        doc["samplers"][sampler]["magFilter"].as_u64().expect("filter")
    }).collect();
    assert_eq!(filters, [9728, 9729]);
}

#[test]
fn images_need_uvs_on_export_and_a_usable_format_and_uv_set_on_import() {
    let mut bare = textured_box();
    for face in &mut bare.faces {
        face.uvs.clear();
    }
    let single = write_glb_bytes(&bare, true).expect("single");
    let scene = write_scene_glb_bytes(&[("bare", &Arc::new(bare), [0.0; 3])], true).expect("scene");
    for glb in [&single, &scene] {
        let (json, _) = parse_glb(glb);
        assert!(json.get("images").is_none() && json.get("textures").is_none());
        let text = json.to_string();
        for word in ["TEXCOORD_0", "baseColorTexture", "emissiveTexture"] {
            assert!(!text.contains(word), "{word} without UVs");
        }
    }

    // The base image now samples TEXCOORD_1, and the "JPEG" is really a RIFF file.
    let glb = write_glb_bytes(&textured_box(), true).expect("textured");
    let (mut json, bin) = parse_glb(&glb);
    json["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["texCoord"] = 1.into();
    let mut bin = bin.to_vec();
    let jpeg_view = json["images"][1]["bufferView"].as_u64().expect("view") as usize;
    let jpeg_at = json["bufferViews"][jpeg_view]["byteOffset"].as_u64().expect("offset") as usize;
    bin[jpeg_at..jpeg_at + 4].copy_from_slice(b"RIFF");
    let mesh = read_glb_bytes(&assemble_glb(&json, &bin)).expect("unusable images are not an error");
    let label = label_material(&mesh);
    assert!(label.base_color_tex.is_none() && label.emissive_tex.is_none());
    assert!(label.color.iter().all(|c| (c - 1.0).abs() < 1e-4), "{:?}", label.color);
}

#[test]
fn test_glb_import_applies_khr_texture_transform_to_texcoord0() {
    // gltfpack writes TEXCOORD_0 as unorm16 and scales it back with KHR_texture_transform on each
    // textureInfo. Faces hold plain UVs, so the import applies offset * rotation * scale to them.
    let glb = write_glb_bytes(&textured_box(), true).expect("export textured box");
    let (json, bin) = parse_glb(&glb);
    let plain = read_glb_bytes(&glb).expect("import");
    let import = |base: serde_json::Value, emissive: serde_json::Value| {
        let mut json = json.clone();
        json["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["extensions"]["KHR_texture_transform"] = base;
        json["materials"][0]["emissiveTexture"]["extensions"]["KHR_texture_transform"] = emissive;
        read_glb_bytes(&assemble_glb(&json, bin)).expect("import with KHR_texture_transform")
    };
    let label = |m: &PolyMesh| m.materials.iter().find(|m| m.name == "label").expect("label material").clone();
    // Each corner's UV as the file has it (V down), next to the same corner of the plain import.
    let file_uvs = |m: &PolyMesh| -> Vec<([f64; 2], [f64; 2])> {
        assert_eq!(m.faces.len(), plain.faces.len());
        let uv = |f: &sculta_core::mesh::Face| f.uvs.iter().map(|t| [f64::from(t[0]), 1.0 - f64::from(t[1])]).collect::<Vec<_>>();
        m.faces.iter().zip(&plain.faces).flat_map(|(a, b)| uv(a).into_iter().zip(uv(b))).collect()
    };

    let xf = serde_json::json!({ "offset": [0.25, -0.5], "rotation": 0.3, "scale": [2.0, 0.5] });
    let moved = import(xf.clone(), xf);
    let (sin, cos) = 0.3f64.sin_cos();
    for (got, [u, v]) in file_uvs(&moved) {
        let want = [cos * 2.0 * u + sin * 0.5 * v + 0.25, -sin * 2.0 * u + cos * 0.5 * v - 0.5];
        assert!((got[0] - want[0]).abs() < 1e-5 && (got[1] - want[1]).abs() < 1e-5, "{got:?} != {want:?}");
    }
    assert!(label(&moved).base_color_tex.is_some() && label(&moved).emissive_tex.is_some(), "one transform serves both images");

    // The extension's own example: "only the lower left quadrant of the source image".
    let quadrant = serde_json::json!({ "offset": [0, 1], "rotation": std::f64::consts::FRAC_PI_2, "scale": [0.5, 0.5] });
    for (got, [u, v]) in file_uvs(&import(quadrant.clone(), quadrant)) {
        assert!((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v), "unwrap() packs into the unit square");
        assert!(got[0] > -1e-5 && got[0] < 0.5 + 1e-5 && got[1] > 0.5 - 1e-5 && got[1] < 1.0 + 1e-5, "{got:?}");
    }

    // An image that samples a different UV set cannot change TEXCOORD_0.
    let other = serde_json::json!({ "texCoord": 1, "offset": [2.0, 3.0] });
    let skipped = import(other.clone(), other);
    assert!(label(&skipped).base_color_tex.is_none() && label(&skipped).emissive_tex.is_none());
    assert!(file_uvs(&skipped).iter().all(|(got, original)| got == original));

    // Faces hold one UV set: it follows the base-colour image, and an emissive image that needs
    // another transform, or that the extension points at TEXCOORD_1, is dropped.
    let scale2 = serde_json::json!({ "scale": [2.0, 2.0] });
    for emissive in [serde_json::json!({ "scale": [3.0, 3.0] }), serde_json::json!({ "scale": [2.0, 2.0], "texCoord": 1 })] {
        let m = import(scale2.clone(), emissive);
        assert!(label(&m).base_color_tex.is_some() && label(&m).emissive_tex.is_none());
        assert!(file_uvs(&m).iter().all(|(got, [u, v])| (got[0] - 2.0 * u).abs() < 1e-5 && (got[1] - 2.0 * v).abs() < 1e-5));
    }
}

#[test]
fn aliased_images_cannot_make_the_import_copy_more_than_the_file_holds() {
    use serde_json::{json, Value};
    let glb = write_glb_bytes(&textured_box(), true).expect("textured");
    let (original, bin) = parse_glb(&glb);
    let push_all = |doc: &mut Value, list: &str, items: Vec<Value>| {
        let list = doc.pointer_mut(list).and_then(Value::as_array_mut).expect("a list");
        let first = list.len();
        list.extend(items);
        first
    };
    // From a few extra images, which fit, to many more than the file has room for.
    for aliases in [1, 4, 100, 400] {
        let mut doc = original.clone();
        // Every new image names the bytes of the first one, and has a triangle list that shows it.
        let image = json!({ "mimeType": "image/png", "bufferView": original["images"][0]["bufferView"] });
        let images = push_all(&mut doc, "/images", vec![image; aliases]);
        let textures = (0..aliases).map(|i| json!({ "source": images + i })).collect();
        let textures = push_all(&mut doc, "/textures", textures);
        let look = |i| json!({ "name": format!("look {i}"), "pbrMetallicRoughness": { "baseColorTexture": { "index": textures + i } } });
        let materials = push_all(&mut doc, "/materials", (0..aliases).map(look).collect());
        let show = |i| {
            let mut primitive = original["meshes"][0]["primitives"][0].clone();
            primitive["material"] = json!(materials + i);
            primitive
        };
        push_all(&mut doc, "/meshes/0/primitives", (0..aliases).map(show).collect());

        let mesh = read_glb_bytes(&assemble_glb(&doc, bin)).expect("import");
        let copies: Vec<usize> = mesh
            .materials
            .iter()
            .flat_map(|m| [&m.base_color_tex, &m.emissive_tex])
            .flatten()
            .map(|image| image.data.len())
            .collect();
        let copied: usize = copies.iter().sum();
        assert!(copied <= bin.len(), "{aliases} aliases: {copied} bytes from a file of {}", bin.len());
        // Images are only left out once there is no room for another one.
        let all = aliases + 2;
        assert!(copies.len() == all || copied + TINY_PNG.len() > bin.len(), "{aliases} aliases: {} images", copies.len());
        assert_eq!(copies.len() == all, all * TINY_PNG.len() < bin.len(), "{aliases} aliases");
    }
}

#[test]
fn test_auto_smooth_default_propagation_and_smooth_render() {
    use sculta_core::boolean::{boolean_op, BoolOp};
    use sculta_core::mesh::DEFAULT_SMOOTH_ANGLE_DEG;
    use sculta_core::ops::{decimate_mesh, subsurf_catmull_clark_creased};
    use sculta_core::primitives::make_sphere;
    use sculta_core::render::render_view_png_bytes;

    // 1. Primitives default to 35° weighted auto-smooth
    let sphere = make_sphere(1.0, 24, 16, 1);
    assert_eq!(sphere.smooth_angle_deg, Some(DEFAULT_SMOOTH_ANGLE_DEG));
    assert!(sphere.weighted_normals);

    let mut flat_sphere = sphere.clone();
    flat_sphere.smooth_angle_deg = None;
    flat_sphere.weighted_normals = false;

    let smooth_glb = write_glb_bytes(&sphere, true).expect("smooth glb");
    let flat_glb = write_glb_bytes(&flat_sphere, true).expect("flat glb");
    let (sjson, _) = parse_glb(&smooth_glb);
    let (fjson, _) = parse_glb(&flat_glb);
    let smooth_v = sjson["accessors"][sjson["meshes"][0]["primitives"][0]["attributes"]["POSITION"].as_u64().unwrap() as usize]["count"]
        .as_u64()
        .unwrap();
    let flat_v = fjson["accessors"][fjson["meshes"][0]["primitives"][0]["attributes"]["POSITION"].as_u64().unwrap() as usize]["count"]
        .as_u64()
        .unwrap();
    assert!(
        smooth_v * 2 < flat_v,
        "default auto-smooth sphere should weld far fewer GLB vertices than flat ({smooth_v} vs {flat_v})"
    );
    assert!(smooth_glb.len() < flat_glb.len());

    // 2. Sharp 90° box and 60° hex prism remain razor-sharp flat under 35° auto-smooth
    for sharp_mesh in [make_box(2.0, 2.0, 2.0, 2), make_cylinder(1.0, 2.0, 6, 3)] {
        let cn = sharp_mesh.compute_corner_normals();
        for (fi, face_cn) in cn.iter().enumerate() {
            let fnrm = sharp_mesh.face_normal(fi).normalized();
            for &n in face_cn {
                assert!(n.dot(fnrm) > 0.9999);
            }
        }
    }

    // 3. Smooth settings propagate across boolean, subsurf, and decimate
    let hole = make_cylinder(0.4, 3.0, 24, 4);
    let cut_res = boolean_op(&sphere, &hole, BoolOp::Difference, Some("hole"), 5).unwrap();
    assert_eq!(cut_res.smooth_angle_deg, Some(DEFAULT_SMOOTH_ANGLE_DEG));
    assert!(cut_res.weighted_normals);

    let sub = subsurf_catmull_clark_creased(&make_box(1.0, 1.0, 1.0, 6), 1, Some(35.0), 7);
    assert_eq!(sub.smooth_angle_deg, Some(DEFAULT_SMOOTH_ANGLE_DEG));
    assert!(sub.weighted_normals);

    let dec = decimate_mesh(&sphere, 0.6, None, 8).unwrap();
    assert_eq!(dec.smooth_angle_deg, Some(DEFAULT_SMOOTH_ANGLE_DEG));
    assert!(dec.weighted_normals);

    let flat_cut = boolean_op(&flat_sphere, &hole, BoolOp::Difference, Some("hole"), 9).unwrap();
    assert!(flat_cut.smooth_angle_deg.is_none());

    // 4. Studio renderer visibly distinguishes smooth Gouraud shading from flat shading
    let smooth_png = render_view_png_bytes(&sphere, 256, "iso").expect("smooth png");
    let flat_png = render_view_png_bytes(&flat_sphere, 256, "iso").expect("flat png");
    assert!(smooth_png.starts_with(b"\x89PNG\r\n\x1a\n"));
    assert_ne!(smooth_png, flat_png);
}

#[test]
fn test_concave_loft_alignment_hollow_loft_and_3d_sheet() {
    use sculta_core::boolean::has_self_intersections;
    use sculta_core::invariants::MeshInvariants;
    use sculta_core::primitives::{make_loft_ext, make_sheet};

    let c_profile = |dx: f64, dy: f64, scale: f64, rot_idx: usize| -> Vec<(f64, f64)> {
        let mut pts = vec![
            (1.0, 0.2),
            (1.0, 1.0),
            (-1.0, 1.0),
            (-1.0, -1.0),
            (1.0, -1.0),
            (1.0, -0.2),
            (0.4, -0.2),
            (0.4, -0.6),
            (-0.4, -0.6),
            (-0.4, 0.6),
            (0.4, 0.6),
            (0.4, 0.2),
        ];
        for p in &mut pts {
            p.0 = p.0 * scale + dx;
            p.1 = p.1 * scale + dy;
        }
        let len = pts.len();
        pts.rotate_left(rot_idx % len);
        pts
    };

    let secs = vec![
        (0.0, c_profile(0.0, 0.0, 1.0, 0)),
        (1.0, c_profile(0.35, -0.2, 0.9, 5)),
        (2.0, c_profile(0.7, -0.4, 0.8, 9)),
    ];
    let solid_c = make_loft_ext(&secs, 48, 0.0, true, 1).expect("concave solid loft");
    let inv_c = MeshInvariants::compute(&solid_c);
    assert!(inv_c.watertight && inv_c.non_manifold_edges == 0 && inv_c.boundary_edges == 0);
    assert_eq!(inv_c.genus, 0);
    assert!(inv_c.signed_volume > 2.0);
    assert!(!has_self_intersections(&solid_c));

    let pleated_ring = |r_base: f64, amp: f64, n: usize| -> Vec<(f64, f64)> {
        (0..n)
            .map(|i| {
                let a = 2.0 * std::f64::consts::PI * (i as f64) / (n as f64);
                let r = r_base + amp * (6.0 * a).sin();
                (r * a.cos(), r * a.sin())
            })
            .collect()
    };
    let mantle_secs = vec![
        (0.0, pleated_ring(0.75, 0.07, 48)),
        (0.5, pleated_ring(0.52, 0.04, 48)),
        (1.0, pleated_ring(0.28, 0.01, 48)),
    ];
    let mantle = make_loft_ext(&mantle_secs, 48, 0.035, true, 2).expect("hollow loft mantle");
    let inv_m = MeshInvariants::compute(&mantle);
    assert!(inv_m.watertight && inv_m.non_manifold_edges == 0 && inv_m.boundary_edges == 0);
    assert_eq!(inv_m.genus, 1);
    assert!(inv_m.signed_volume > 0.0);
    assert!(!has_self_intersections(&mantle));

    let open_grid: Vec<Vec<Vec3>> = (0..10)
        .map(|r| {
            let v = (r as f64) / 9.0 * 2.0 - 1.0;
            (0..12)
                .map(|c| {
                    let u = (c as f64) / 11.0 * 2.0 - 1.0;
                    let z = 0.25 * (u * u - v * v) + 0.08 * (3.0 * u).sin();
                    Vec3::new(u, v, z)
                })
                .collect()
        })
        .collect();
    let canopy = make_sheet(&open_grid, 0.03, false, 3).expect("open 3D sheet");
    let inv_canopy = MeshInvariants::compute(&canopy);
    assert!(inv_canopy.watertight && inv_canopy.non_manifold_edges == 0 && inv_canopy.boundary_edges == 0);
    assert_eq!(inv_canopy.genus, 0);
    assert!(inv_canopy.signed_volume > 0.0);
    assert!(!has_self_intersections(&canopy));

    let poncho_grid: Vec<Vec<Vec3>> = (0..9)
        .map(|r| {
            let t = (r as f64) / 8.0;
            let r_base = 0.65 * (1.0 - t) + 0.20 * t;
            let z_base = 0.72 * t;
            (0..28)
                .map(|c| {
                    let a = 2.0 * std::f64::consts::PI * (c as f64) / 28.0;
                    let pleat = (1.0 - t) * 0.045 * (5.0 * a).sin();
                    let dip = (1.0 - t) * (-0.14 * a.cos().abs());
                    let rad = r_base + pleat;
                    Vec3::new(rad * a.cos(), rad * a.sin(), z_base + dip)
                })
                .collect()
        })
        .collect();
    let poncho = make_sheet(&poncho_grid, 0.025, true, 4).expect("wrapped 3D poncho sheet");
    let inv_p = MeshInvariants::compute(&poncho);
    assert!(inv_p.watertight && inv_p.non_manifold_edges == 0 && inv_p.boundary_edges == 0);
    assert_eq!(inv_p.genus, 1);
    assert!(inv_p.signed_volume > 0.0);
    assert!(!has_self_intersections(&poncho));
}

#[test]
fn remeshing_a_distant_box_preserves_its_volume_and_winding() {
    let mut mesh = make_box(1.0, 1.0, 1.0, 0);
    let reference = sculta_core::remesh::remesh_voxel(&mesh, 0.15, 1).unwrap();
    mesh.translate(Vec3::splat(1e6));
    let translated = sculta_core::remesh::remesh_voxel(&mesh, 0.15, 1).unwrap();
    let reference_volume = sculta_core::MeshInvariants::compute(&reference).signed_volume;
    let translated_volume = sculta_core::MeshInvariants::compute(&translated).signed_volume;
    assert!((translated_volume - reference_volume).abs() < 1e-6, "{translated_volume} vs {reference_volume}");

    mesh.translate(Vec3::splat(1e8));
    assert!((mesh.signed_volume() - 1.0).abs() < 1e-9);
    mesh.flip_winding();
    assert!((mesh.signed_volume() + 1.0).abs() < 1e-9);
}

/// A 2 x 4 x 6 box whose KHR_mesh_quantization positions sit in 8-byte strides; the node
/// transform maps the integer or normalized grid back to metres (gltfpack and
/// gltf-transform `quantize` both write this layout).
fn quantized_box_glb(component_type: u32, normalized: bool, corner: [f64; 2]) -> Vec<u8> {
    let faces: [[u16; 3]; 12] = [[0,2,1],[1,2,3],[4,5,6],[5,7,6],[0,1,4],[1,5,4],[2,6,3],[3,6,7],[0,4,2],[2,4,6],[1,3,5],[3,7,5]];
    let mut bin: Vec<u8> = Vec::new();
    for x in corner { for y in corner { for z in corner {
        for c in [x, y, z] {
            match component_type {
                5120 => bin.push(c as i8 as u8),
                5121 => bin.push(c as u8),
                5122 => bin.extend_from_slice(&(c as i16).to_le_bytes()),
                _ => bin.extend_from_slice(&(c as u16).to_le_bytes()),
            }
        }
        bin.resize(bin.len().next_multiple_of(4), 0);
    }}}
    let stride = bin.len() / 8;
    let istart = bin.len();
    for f in faces { for i in f { bin.extend_from_slice(&i.to_le_bytes()); } }
    // The node scale maps the decoded span onto (2, 4, 6) metres, centred on the origin.
    let unit = match (normalized, component_type) {
        (false, _) => 1.0,
        (true, 5120) => 127.0,
        (true, 5121) => 255.0,
        (true, 5122) => 32767.0,
        (true, _) => 65535.0,
    };
    let span = (corner[1] - corner[0]) / unit;
    let mid = 0.5 * (corner[0] + corner[1]) / unit;
    let scale = [2.0 / span, 4.0 / span, 6.0 / span];
    let j = serde_json::json!({"asset":{"version":"2.0"},
        "extensionsUsed":["KHR_mesh_quantization"],"extensionsRequired":["KHR_mesh_quantization"],
        "scene":0,"scenes":[{"nodes":[0]}],
        "nodes":[{"mesh":0,"scale":scale,"translation":[-mid*scale[0],-mid*scale[1],-mid*scale[2]]}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],
        "accessors":[
            {"bufferView":0,"componentType":component_type,"normalized":normalized,"count":8,"type":"VEC3",
             "min":[corner[0], corner[0], corner[0]],"max":[corner[1], corner[1], corner[1]]},
            {"bufferView":1,"componentType":5123,"count":36,"type":"SCALAR"}],
        "bufferViews":[
            {"buffer":0,"byteOffset":0,"byteLength":istart,"byteStride":stride,"target":34962},
            {"buffer":0,"byteOffset":istart,"byteLength":72,"target":34963}],
        "buffers":[{"byteLength":bin.len()}]});
    let mut js = j.to_string().into_bytes();
    while js.len() % 4 != 0 { js.push(b' '); }
    while bin.len() % 4 != 0 { bin.push(0); }
    let mut out = Vec::new();
    for v in [0x4654_6C67u32, 2, (12 + 8 + js.len() + 8 + bin.len()) as u32, js.len() as u32, 0x4E4F_534A] { out.extend_from_slice(&v.to_le_bytes()); }
    out.extend_from_slice(&js);
    for v in [bin.len() as u32, 0x004E_4942] { out.extend_from_slice(&v.to_le_bytes()); }
    out.extend_from_slice(&bin);
    out
}

#[test]
fn glb_import_reads_quantized_positions() {
    for (ctype, normalized, corner) in [
        (5123, false, [0.0, 65535.0]),  // gltfpack: unsigned short
        (5122, true, [-32767.0, 32767.0]), // gltf-transform: normalized short
        (5120, true, [-127.0, 127.0]),  // normalized byte
        (5121, false, [0.0, 255.0]),    // unsigned byte
    ] {
        let glb = quantized_box_glb(ctype, normalized, corner);
        let mesh = read_glb_bytes(&glb)
            .unwrap_or_else(|e| panic!("componentType {ctype} normalized={normalized}: {e}"));
        let inv = sculta_core::invariants::MeshInvariants::compute(&mesh);
        // glTF Y-up (2, 4, 6) becomes Sculta Z-up (2, 6, 4).
        for (got, want) in inv.size.iter().zip([2.0, 6.0, 4.0]) {
            assert!((got - want).abs() < 1e-9, "componentType {ctype}: size {:?}", inv.size);
        }
        assert!(inv.watertight && (inv.volume - 48.0).abs() < 1e-9, "componentType {ctype}: {inv:?}");
    }
}

#[test]
fn glb_import_names_a_required_compression_extension() {
    let plain = quantized_box_glb(5123, false, [0.0, 65535.0]);
    let recompress = "gltf-transform copy in.glb out.glb";
    for (ext, command) in [
        ("KHR_draco_mesh_compression", recompress),
        ("EXT_meshopt_compression", recompress),
        ("KHR_meshopt_compression", "gltfpack -i in.glb -o out.glb -noq"),
    ] {
        let (mut doc, bin) = parse_glb(&plain);
        doc["extensionsUsed"] = serde_json::json!(["KHR_mesh_quantization", ext]);
        doc["extensionsRequired"] = doc["extensionsUsed"].clone();
        match read_glb_bytes(&assemble_glb(&doc, bin)) {
            Ok(_) => panic!("{ext} is required but the import went ahead"),
            Err(e) => assert!(
                e.contains(&format!("'{ext}'")) && e.contains("uncompressed") && e.contains(command),
                "{ext}: {e}"
            ),
        }
        // Only used: the uncompressed data is there for loaders without a decoder, so the import goes ahead.
        doc["extensionsRequired"] = serde_json::json!(["KHR_mesh_quantization"]);
        let mesh = read_glb_bytes(&assemble_glb(&doc, bin))
            .unwrap_or_else(|e| panic!("{ext} listed only in extensionsUsed: {e}"));
        assert!((sculta_core::invariants::MeshInvariants::compute(&mesh).volume - 48.0).abs() < 1e-9, "{ext}");
    }
}

#[test]
fn summary_reports_non_finite_vertices() {
    let mut mesh = make_box(1.0, 1.0, 1.0, 1);
    mesh.verts[0].x = f64::NAN;
    let line = sculta_core::MeshInvariants::compute(&mesh).summary_line("box");
    assert!(line.contains("WT=BAD") && line.contains(" NaN=1 "), "{line}");
}

#[test]
fn test_uv_unwrap_analytic_developable_cyl_cone_crosspipe_sphere_and_torus() {
    use sculta_core::boolean::{boolean_op, BoolOp};
    use sculta_core::primitives::{make_cone, make_icosphere, make_torus};

    // 1. 360° Cylinder (`segs = 32 >= 16`) -> 3 charts (1 isometric band + 2 caps), ~1.000 stretch
    let mut cyl = make_cylinder(1.0, 2.5, 32, 1);
    let st_cyl = unwrap_lscm(&mut cyl, 45.0, 0.01).expect("unwrap cylinder");
    assert_eq!(st_cyl.inverted_tris, 0);
    assert_eq!(
        st_cyl.charts, 3,
        "expected 3 charts (1 360° band + 2 caps) on cylinder, got {}",
        st_cyl.charts
    );
    assert!(
        st_cyl.mean_stretch <= 1.005,
        "expected near-zero isometric stretch on cylinder, got {:.4}",
        st_cyl.mean_stretch
    );

    // 2. Pointed Cone (`r_top = 0`, `segs = 32`) -> 2 charts (1 single-sector polar mantle + 1 base disc)
    let mut cone = make_cone(1.2, 0.0, 2.4, 32, 2);
    let st_cone = unwrap_lscm(&mut cone, 45.0, 0.01).expect("unwrap pointed cone");
    assert_eq!(st_cone.inverted_tris, 0);
    assert_eq!(
        st_cone.charts, 2,
        "expected 2 charts (1 polar paper-cone sector + 1 base cap) on pointed cone, got {}",
        st_cone.charts
    );
    assert!(
        st_cone.mean_stretch <= 1.01,
        "expected near-zero isometric stretch on pointed cone, got {:.4}",
        st_cone.mean_stretch
    );

    // 3. Steinmetz Cross-Drilled Pipe (`cyl | cut(transverse cyl)`) -> <= 6 developable half-shell + cap charts!
    let host = make_cylinder(1.0, 4.0, 32, 3);
    let mut bore = make_cylinder(0.45, 3.0, 24, 4);
    bore.rotate_deg(90.0, 0.0, 0.0);
    let mut cross_pipe =
        boolean_op(&host, &bore, BoolOp::Difference, None, 5).expect("cross_pipe diff");
    let st_cp = unwrap_lscm(&mut cross_pipe, 45.0, 0.01).expect("unwrap cross_pipe");
    assert_eq!(st_cp.inverted_tris, 0);
    assert!(
        st_cp.charts <= 8,
        "expected <= 8 developable charts on cross-drilled pipe, got {}",
        st_cp.charts
    );
    assert!(
        st_cp.mean_stretch <= 1.015,
        "expected isometric developable stretch on cross-drilled pipe, got {:.4}",
        st_cp.mean_stretch
    );

    // 4. Analytic Icosphere (`subdiv = 2`) -> 6 Cube-Sphere charts
    let mut sph = make_icosphere(1.5, 2, 6);
    let st_sph = unwrap_lscm(&mut sph, 45.0, 0.01).expect("unwrap icosphere");
    assert_eq!(st_sph.inverted_tris, 0);
    assert_eq!(
        st_sph.charts, 6,
        "expected 6 Cube-Sphere UV charts on analytic icosphere, got {}",
        st_sph.charts
    );

    // 5. Analytic Torus (`segs = 32 x 20`) -> 4 quadrant strip charts
    let mut tor = make_torus(2.0, 0.55, 32, 20, 7);
    let st_tor = unwrap_lscm(&mut tor, 45.0, 0.01).expect("unwrap torus");
    assert_eq!(st_tor.inverted_tris, 0);
    assert_eq!(
        st_tor.charts, 4,
        "expected 4 quadrant UV charts on analytic torus, got {}",
        st_tor.charts
    );

    // 6. Revolved Spherical Dome + Toroidal Fillet + Cylindrical Stem + Planar Base:
    //    verifies `make_revolve` lifts circular-arc runs to `Sphere` & `Torus` and coalesces collinear segments!
    use sculta_core::analytic::AnalyticSurface;
    use sculta_core::curves::eval_bezier_3d;
    use sculta_core::primitives::{make_loft, make_revolve, make_sheet, make_sweep};

    let mut rev_pts: Vec<(f64, f64)> = vec![
        (0.0, 0.0),
        (0.5, 0.0),
        (1.0, 0.0), // 2 collinear base plane segments -> 1 Plane
        (1.0, 0.6),
        (1.0, 1.2), // 2 collinear vertical segments -> 1 Cylinder
    ];
    // Quarter-circle toroidal fillet centered at `(rc = 1.4, zc = 1.2)` with `r_arc = 0.4` (`rc > r_arc`)
    for k in 1..=6 {
        let a = std::f64::consts::PI - (std::f64::consts::FRAC_PI_2 * (k as f64) / 6.0);
        rev_pts.push((1.4 + 0.4 * a.cos(), 1.2 + 0.4 * a.sin()));
    }
    // Spherical dome cap centered on Z axis `(rc = 0.0, zc = 1.6)` with `R = 1.4`
    for k in 1..=8 {
        let a = std::f64::consts::FRAC_PI_2 * (k as f64) / 8.0;
        rev_pts.push((1.4 * a.cos(), 1.6 + 1.4 * a.sin()));
    }
    let mut goblet = make_revolve(&rev_pts, 28, 8).expect("revolve dome+fillet");
    assert!(
        goblet
            .surfaces
            .iter()
            .any(|s| matches!(s, AnalyticSurface::Sphere { .. })),
        "make_revolve must lift Z-axis circular-arc profile runs to AnalyticSurface::Sphere"
    );
    assert!(
        goblet
            .surfaces
            .iter()
            .any(|s| matches!(s, AnalyticSurface::Torus { .. })),
        "make_revolve must lift off-axis circular-arc fillet runs to AnalyticSurface::Torus"
    );
    assert_eq!(
        goblet.surfaces.len(),
        4,
        "expected exact 4 coalesced B-Rep surfaces (Plane + Cylinder + Torus + Sphere), got {:?}",
        goblet.surfaces
    );
    let st_gob = unwrap_lscm(&mut goblet, 45.0, 0.01).expect("unwrap revolved dome+fillet");
    assert_eq!(st_gob.inverted_tris, 0);

    // 7. Curved 3D Bezier Sweep (`16`-gon smooth profile) -> 2 planar end-cap surfaces +
    //    `3` charts on proportioned tubes (`<= 4` when Pass-2 bisects >2.4:1 elongated ribbons for 2x atlas fill)!
    let path = eval_bezier_3d(
        &[
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.2, 0.8, 0.5),
            Vec3::new(2.4, -0.6, 1.4),
            Vec3::new(3.6, 0.2, 2.0),
        ],
        18,
    )
    .expect("bezier path");
    let prof16: Vec<(f64, f64)> = (0..16)
        .map(|k| {
            let a = std::f64::consts::TAU * (k as f64) / 16.0;
            (0.48 * a.cos(), 0.36 * a.sin())
        })
        .collect();
    let mut swept = make_sweep(&prof16, &path, false, 9).expect("make_sweep");
    assert_eq!(
        swept.surfaces.len(),
        2,
        "curved smooth sweep must tag exact 2 planar end-caps without fragmenting the smooth quad mantle"
    );
    let st_sw = unwrap_lscm(&mut swept, 45.0, 0.01).expect("unwrap curved sweep");
    assert_eq!(st_sw.inverted_tris, 0);
    assert_eq!(
        st_sw.charts, 3,
        "expected 3 UV charts (1 structured R x C sweep mantle + 2 end-caps), got {}",
        st_sw.charts
    );

    // 8. Smooth Multi-Section Loft -> 2 planar end-caps + 3 UV charts (`1` structured mantle + `2` caps)
    let mut sections = Vec::new();
    for s in 0..6 {
        let u = (s as f64) / 5.0;
        let z = 2.5 * u;
        let rx = 0.8 - 0.25 * u;
        let ry = 0.55 + 0.2 * (u * std::f64::consts::PI).sin();
        let ring: Vec<(f64, f64)> = (0..16)
            .map(|k| {
                let a = std::f64::consts::TAU * (k as f64) / 16.0;
                (rx * a.cos(), ry * a.sin())
            })
            .collect();
        sections.push((z, ring));
    }
    let mut lofted = make_loft(&sections, 16, 10).expect("make_loft");
    assert_eq!(lofted.surfaces.len(), 2);
    let st_lf = unwrap_lscm(&mut lofted, 45.0, 0.01).expect("unwrap loft");
    assert_eq!(st_lf.inverted_tris, 0);
    assert_eq!(
        st_lf.charts, 3,
        "expected 3 UV charts (1 structured R x C loft mantle + 2 end-caps), got {}",
        st_lf.charts
    );

    // 9. Thickened Open Curved Parametric Sheet (`8 x 10` grid) -> 0 UV inversions, <= 6 charts (top + bottom + 4 rims)
    let grid_pts: Vec<Vec<Vec3>> = (0..8)
        .map(|r| {
            let v = (r as f64) / 7.0;
            (0..10)
                .map(|c| {
                    let u = (c as f64) / 9.0;
                    Vec3::new(
                        3.0 * (u - 0.5),
                        2.2 * (v - 0.5),
                        0.45 * (u * std::f64::consts::PI).sin() * (v * std::f64::consts::PI).sin(),
                    )
                })
                .collect()
        })
        .collect();
    let mut canopy = make_sheet(&grid_pts, 0.08, false, 11).expect("make_sheet");
    let st_sh = unwrap_lscm(&mut canopy, 45.0, 0.01).expect("unwrap sheet");
    assert_eq!(st_sh.inverted_tris, 0);
    assert!(
        st_sh.charts <= 6,
        "expected <= 6 structured UV charts (top + bottom + 4 rims) on curved sheet, got {}",
        st_sh.charts
    );
}
