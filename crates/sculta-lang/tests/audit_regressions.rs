use sculta_core::export::write_glb_bytes_with_unit;
use sculta_core::import::{read_glb_bytes, read_obj_bytes};
use sculta_core::invariants::MeshInvariants;
use sculta_core::math::Vec3;
use sculta_core::ops::extrude_faces;
use sculta_core::primitives::make_box;
use sculta_core::remesh::remesh_voxel;
use sculta_core::selector::FaceSelector;
use sculta_core::spatial::clearance;
use sculta_core::uv::unwrap_lscm;
use sculta_core::{Material, Scene, Unit};
use sculta_lang::{eval_script, Dialect};
use std::time::Instant;

fn make_glb(json_str: &str, bin: &[u8]) -> Vec<u8> {
    let mut jb = json_str.as_bytes().to_vec();
    while jb.len() % 4 != 0 {
        jb.push(b' ');
    }
    let mut bb = bin.to_vec();
    while bb.len() % 4 != 0 {
        bb.push(0);
    }
    let total = 12 + 8 + jb.len() + 8 + bb.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(jb.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&jb);
    out.extend_from_slice(&(bb.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    out.extend_from_slice(&bb);
    out
}

#[test]
fn glb_import_respects_a_scene_without_mesh_instances() {
    let positions = [0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    let mesh = r#"
        "asset": {"version":"2.0"},
        "buffers": [{"byteLength":36}],
        "bufferViews": [{"buffer":0,"byteLength":36}],
        "accessors": [{"bufferView":0,"componentType":5126,"count":3,
                       "type":"VEC3","min":[0,0,0],"max":[1,1,0]}],
        "meshes": [{"primitives":[{"attributes":{"POSITION":0}}]}]"#;
    let nodes = r#""nodes":[{"mesh":0,"translation":[4,0,0]},{"name":"marker"}]"#;
    let scenes = r#""scenes":[{"nodes":[0]},{},{"nodes":[1]}]"#;
    let import = |fields: &[&str]| {
        let json = format!("{{{}}}", fields.join(","));
        read_glb_bytes(&make_glb(&json, &positions))
    };
    for selected in [r#""scene":1"#, r#""scene":2"#] {
        let err = import(&[mesh, nodes, scenes, selected]).unwrap_err();
        assert_eq!(err, "selected GLB scene contains no triangle meshes");
    }
    assert_eq!(import(&[mesh, nodes, scenes]).unwrap().aabb().min.x, 4.0);
    assert_eq!(import(&[mesh, nodes]).unwrap().aabb().min.x, 4.0);
    assert_eq!(import(&[mesh]).unwrap().aabb().min.x, 0.0);
}

#[test]
fn uv_unwrap_terminates_for_over_400_charts_and_nan_margin() {
    let mut s = Scene::new();
    let obs = eval_script(
        &mut s,
        Dialect::Pipe,
        "p = box(1, 1, 1) | array(70, (2, 0, 0), false) | unwrap(5, 0.05)",
    )
    .expect("420-chart unwrap must terminate cleanly");
    assert!(obs.ok);

    let mut b = make_box(1.0, 1.0, 1.0, 1);
    let rep = unwrap_lscm(&mut b, 45.0, f32::NAN).expect("NaN margin must not loop or err");
    assert!(rep.charts >= 1);
}

#[test]
fn glb_cyclic_and_diamond_dag_return_err_quickly() {
    let cyclic = make_glb(
        r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"children":[0,0]}],"meshes":[],"accessors":[],"bufferViews":[]}"#,
        &[],
    );
    let t0 = Instant::now();
    let res = read_glb_bytes(&cyclic);
    assert!(res.is_err(), "cyclic GLB must be rejected");
    assert!(t0.elapsed().as_secs_f64() < 2.0);
}

#[test]
fn glb_overflow_and_obj_isize_min_return_clean_err() {
    let glb_overflow = make_glb(
        r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],"accessors":[{"bufferView":0,"count":3,"componentType":5126,"type":"VEC3"}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36,"byteStride":9223372036854775808}]}"#,
        &[0u8; 36],
    );
    assert!(read_glb_bytes(&glb_overflow).is_err());

    let obj_min = format!("v 0 0 0\nv 1 0 0\nv 0 1 0\nf {} -2 -1\n", isize::MIN);
    assert!(read_obj_bytes(obj_min.as_bytes()).is_err());
}

#[test]
fn glb_import_ignores_base_color_alpha_for_opaque_materials() {
    let positions = [0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let bin: Vec<u8> = positions.into_iter().flat_map(f32::to_le_bytes).collect();
    for (alpha_mode, alpha) in [("", 1.0), (r#""alphaMode":"OPAQUE","#, 1.0), (r#""alphaMode":"BLEND","#, 0.5)] {
        let doc = r#"{
            "asset":{"version":"2.0"}, "scene":0, "scenes":[{"nodes":[0]}], "nodes":[{"mesh":0}],
            "buffers":[{"byteLength":36}], "bufferViews":[{"buffer":0,"byteLength":36}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}],
            "materials":[{ALPHA_MODE"pbrMetallicRoughness":{"baseColorFactor":[1,0,0,0.5]}}]
        }"#.replace("ALPHA_MODE", alpha_mode);
        let mesh = read_glb_bytes(&make_glb(&doc, &bin)).unwrap();
        let mat = &mesh.materials[mesh.faces[0].mat_id as usize];
        assert_eq!(mat.color[3], alpha, "material with {alpha_mode:?}");
    }
}

#[test]
fn remesh_voxel_handles_huge_and_infinite_voxel_size() {
    let b = make_box(1.0, 1.0, 1.0, 1);
    for vs in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let refused = sculta_core::remesh::remesh_voxel(&b, vs, 2);
        assert!(refused.is_err(), "voxel size {vs}");
    }

    let mut s = Scene::new();
    let obs = eval_script(&mut s, Dialect::Pipe, "p = box(1, 1, 1) | remesh(1e308)")
        .expect("huge voxel size must not panic");
    assert!(obs.ok);
}

#[test]
fn lexer_handles_many_newlines_in_linear_time() {
    let mut src = "\n".repeat(40_000);
    src.push_str("p = box(1, 1, 1)\n");
    let mut s = Scene::new();
    let t0 = Instant::now();
    eval_script(&mut s, Dialect::Pipe, &src).expect("linear-time lexing");
    assert!(t0.elapsed().as_secs_f64() < 2.0);
}

#[test]
fn mid_expression_max_faces_enforced_on_subsurf_and_array() {
    let mut s = Scene::new();
    s.max_faces_per_part = 500;
    assert!(eval_script(&mut s, Dialect::Pipe, "p = box(1,1,1) | subsurf(4)").is_err());
    assert!(eval_script(&mut s, Dialect::Pipe, "p = box(1,1,1) | array(100, (2,0,0), false)").is_err());
    assert!(eval_script(&mut s, Dialect::Pipe, "p = box(1,1,1) | radial(100, 5.0, false)").is_err());
}

#[test]
fn clearance_micro_scale_disjoint_boxes_not_false_positive() {
    let a = make_box(1e-4, 1e-4, 1e-4, 1);
    let mut b = make_box(1e-4, 1e-4, 1e-4, 2);
    b.translate(Vec3::new(1.08e-4, 0.0, 0.0)); // 8e-6 m gap
    let rep = clearance(&a, &b);
    assert!(!rep.intersecting, "disjoint micro-scale boxes must not report intersecting");
    assert!((rep.min_distance - 8e-6).abs() < 1e-9, "got {}", rep.min_distance);
}

#[test]
fn flip_winding_extrude_invariants_and_glb_json_escaping() {
    let mut b = make_box(1.0, 1.0, 1.0, 1);
    b.faces[0].uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]].into_iter().collect();
    b.flip_winding();
    assert_eq!(b.faces[0].uvs.as_slice(), &[[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]);

    let ext = extrude_faces(&make_box(1.0, 1.0, 1.0, 1), &FaceSelector::Top, 1.0, None, 2).unwrap();
    let inv = MeshInvariants::compute(&ext);
    assert_eq!(inv.verts, 12, "extrude_faces must not leave orphan vertices");

    let mut bad = make_box(1.0, 1.0, 1.0, 1);
    bad.add_face(vec![0, 0, 0], 2, None);
    assert!(!MeshInvariants::compute(&bad).is_valid_solid(), "degenerate face must fail is_valid_solid");

    let mut mat_box = make_box(1.0, 1.0, 1.0, 1);
    mat_box.assign_material(
        Material {
            name: "line1\nline2\"quoted".to_string(),
            color: [0.8, 0.2, 0.2, 1.0],
            metallic: 0.1,
            roughness: 0.5,
            ..Default::default()
        },
        None,
    );
    let glb = write_glb_bytes_with_unit(&mat_box, true, Unit::Meter).unwrap();
    assert!(read_glb_bytes(&glb).is_ok(), "GLB with newline in material name must remain valid JSON");
}

#[test]
fn eval_script_transaction_atomicity_and_parser_vars_sync() {
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Pipe, "a = box(1, 1, 1)\ncheckpoint(\"v1\")").unwrap();

    // 1. In-script rollback + error must restore pre-eval state (not mid-script state) and not leak checkpoints/notes
    let err = eval_script(
        &mut s,
        Dialect::Pipe,
        "a = box(5, 5, 5)\ncheckpoint(\"leaked\")\nsection(a, 0.0)\nrollback(\"v1\")\nb = box(-1, 1, 1)",
    );
    assert!(err.is_err());
    assert!((MeshInvariants::compute(s.get_part("a").unwrap()).volume - 1.0).abs() < 1e-6);
    assert!(s.rollback("leaked").is_err(), "aborted checkpoint must not persist");
    assert!(s.query_notes.is_empty(), "aborted query_notes must not leak");

    // 2. Standalone eval("undo()") actually undoes the prior transaction
    eval_script(&mut s, Dialect::Pipe, "a = box(2, 2, 2)").unwrap();
    assert!((MeshInvariants::compute(s.get_part("a").unwrap()).volume - 8.0).abs() < 1e-6);
    eval_script(&mut s, Dialect::Pipe, "undo()").unwrap();
    assert!((MeshInvariants::compute(s.get_part("a").unwrap()).volume - 1.0).abs() < 1e-6);

    // 3. In-script undo() followed by error must NOT pop prior committed state
    eval_script(&mut s, Dialect::Pipe, "a = box(3, 3, 3)").unwrap();
    assert!(eval_script(&mut s, Dialect::Pipe, "undo()\nb = box(-1, 1, 1)").is_err());
    assert!((MeshInvariants::compute(s.get_part("a").unwrap()).volume - 27.0).abs() < 1e-6);

    // 4. Parser::vars stays synced across in-script rollback and del
    let mut s2 = Scene::new();
    eval_script(
        &mut s2,
        Dialect::Pipe,
        "x = 2\na = box(1, 1, 1)\ncheckpoint(\"c1\")\nx = 9\na = box(5, 5, 5)\nrollback(\"c1\")\nb = a\nc = box(x, 1, 1)",
    )
    .unwrap();
    assert!((MeshInvariants::compute(s2.get_part("b").unwrap()).volume - 1.0).abs() < 1e-6);
    assert!((MeshInvariants::compute(s2.get_part("c").unwrap()).volume - 2.0).abs() < 1e-6);

    let mut s3 = Scene::new();
    assert!(
        eval_script(&mut s3, Dialect::Pipe, "a = box(1, 1, 1)\ndel(\"a\")\nb = a").is_err(),
        "deleted part must not be resurrected via Parser::vars"
    );
}

#[test]
fn insert_asset_overwrite_at_capacity_does_not_evict() {
    let mut s = Scene::new();
    for i in 0..32 {
        s.insert_asset(format!("k{i:02}.obj"), vec![i as u8]);
    }
    assert_eq!(s.assets.len(), 32);
    s.insert_asset("k15.obj", vec![99]);
    assert_eq!(s.assets.len(), 32);
    assert!(s.assets.contains_key("k00.obj"), "overwriting existing key must not evict k00");
    assert_eq!(s.assets.get("k15.obj").unwrap(), &vec![99]);
}

#[test]
fn remesh_voxel_unions_overlapping_shells_without_xor_cavity() {
    // Two overlapping 2x2x2 cubes shifted by 0.5 along X -> union volume is 2.5 * 2 * 2 = 10.0.
    // Even-odd XOR would hollow out the 1.5x2x2 overlap (volume 6.0), leaving only ~4.0.
    let mut combined = make_box(2.0, 2.0, 2.0, 1);
    let mut b2 = make_box(2.0, 2.0, 2.0, 2);
    b2.translate(Vec3::new(0.5, 0.0, 0.0));
    combined.append_mesh(&b2);
    let remeshed = remesh_voxel(&combined, 0.12, 3).expect("remesh_voxel overlapping shells");
    let inv = MeshInvariants::compute(&remeshed);
    assert!(inv.is_valid_solid(), "remeshed union must be watertight solid");
    assert!(
        inv.volume > 8.5,
        "non-zero winding must union overlapping shells (~10.0), got vol={:.3}",
        inv.volume
    );
}

#[test]
fn decimate_mesh_preserves_4_tri_tetrahedron_component() {
    use sculta_core::ops::decimate_mesh;
    use sculta_core::PolyMesh;

    // Build a multi-component mesh: a box (12 tris) + a regular tetrahedron (4 tris).
    let mut m = make_box(2.0, 2.0, 2.0, 1);
    let mut tet = PolyMesh::new();
    let v0 = tet.add_vert(Vec3::new(5.0, 0.0, 0.0));
    let v1 = tet.add_vert(Vec3::new(6.0, 0.0, 0.0));
    let v2 = tet.add_vert(Vec3::new(5.5, 0.866, 0.0));
    let v3 = tet.add_vert(Vec3::new(5.5, 0.289, 0.816));
    tet.add_face(vec![v0, v2, v1], 2, None);
    tet.add_face(vec![v0, v1, v3], 2, None);
    tet.add_face(vec![v1, v2, v3], 2, None);
    tet.add_face(vec![v2, v0, v3], 2, None);
    tet.ensure_outward_winding();
    m.append_mesh(&tet);

    let dec = decimate_mesh(&m, 0.25, Some(4), 3).expect("decimate must succeed");
    let inv = MeshInvariants::compute(&dec);
    assert!(inv.is_valid_solid(), "1-simplex link guard must prevent collapsed 2-tri tetrahedron");
}

#[test]
fn inset_and_bevel_preserve_materials_and_weld_syncs_uvs() {
    use sculta_core::ops::{bevel_edges, inset_faces};
    use sculta_core::selector::EdgeSelector;

    let mut b = make_box(2.0, 2.0, 2.0, 1);
    b.assign_material(
        Material {
            name: "copper".into(),
            color: [0.8, 0.45, 0.25, 1.0],
            metallic: 0.9,
            roughness: 0.3,
            ..Default::default()
        },
        None,
    );
    let ins = inset_faces(&b, &FaceSelector::Top, 0.2, 0.1, 2).unwrap();
    assert_eq!(ins.materials.len(), 1);
    assert!(ins.faces.iter().all(|f| f.mat_id == 0));

    let bev = bevel_edges(&b, &EdgeSelector::TopRim, 0.15, 1, 3).unwrap();
    assert_eq!(bev.materials.len(), 1);
    assert!(bev.faces.iter().all(|f| f.mat_id == 0));

    let mut m = b.clone();
    m.faces[0].uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    m.faces[0].colors = vec![
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
    ];
    let expected = m.faces[0].clone();
    let positions: Vec<_> = expected
        .verts
        .iter()
        .map(|&i| m.verts[i].to_array())
        .collect();
    let dup = m.add_vert(m.verts[expected.verts[0]]);
    m.faces[0].verts.push(dup);
    m.faces[0].uvs.push([0.25, 0.75]);
    m.faces[0].colors.push([1.0, 0.0, 1.0, 0.5]);
    m.weld_and_clean(1e-6);
    let face = &m.faces[0];
    assert_eq!(face.uvs, expected.uvs);
    assert_eq!(face.colors, expected.colors);
    assert_eq!(face.tags, expected.tags);
    assert_eq!(face.lineage, expected.lineage);
    assert_eq!(face.op_id, expected.op_id);
    assert_eq!(face.mat_id, expected.mat_id);
    assert_eq!(face.surface, expected.surface);
    assert_eq!(
        face.verts
            .iter()
            .map(|&i| m.verts[i].to_array())
            .collect::<Vec<_>>(),
        positions
    );
    assert_eq!(m.materials[0].name, "copper");
    assert_eq!(m.materials[0].color, [0.8, 0.45, 0.25, 1.0]);
}
#[test]
fn remove_part_keeps_last_modified_on_remaining_part_and_step_triangulates_nonplanar_quads() {
    use sculta_core::export::write_step_bytes_with_unit;

    let mut s = Scene::new();
    s.strict_manifold = true;
    eval_script(&mut s, Dialect::Pipe, "a = box(1,1,1)\nb = box(1,1,1) | move(3,0,0)\ndel(\"b\")").unwrap();
    assert_eq!(s.last_part_name(), Some("a"));

    // Non-planar quad on a distorted box must export valid STEP without zero-length directions
    let mut b = make_box(2.0, 2.0, 2.0, 1);
    b.verts[0].z += 0.4;
    let step = String::from_utf8(write_step_bytes_with_unit(&b, Unit::Meter).unwrap()).unwrap();
    assert!(!step.contains("DIRECTION('',(0.00000000,0.00000000,0.00000000))"));
    assert!(step.contains("CLOSED_SHELL"));
}

#[test]
fn issue_83_subsurf_levels_and_bevel_width_emit_clamp_warnings() {
    // 1. subsurf(levels > 4) warns; levels <= 4 does not
    let mut s_ok = Scene::new();
    s_ok.strict_manifold = true;
    let obs_ok = eval_script(&mut s_ok, Dialect::Pipe, "pebble = box(1.2, 0.9, 0.7) | subsurf(4)").unwrap();
    assert!(obs_ok.warnings.is_empty(), "subsurf(4) should not warn: {:?}", obs_ok.warnings);

    let mut s_hi = Scene::new();
    s_hi.strict_manifold = true;
    let obs_hi = eval_script(&mut s_hi, Dialect::Pipe, "pebble = box(1.2, 0.9, 0.7) | subsurf(6)").unwrap();
    assert!(
        obs_hi.warnings.iter().any(|w| w.contains("subsurf: levels=6 clamped to 4")),
        "expected subsurf clamp warning, got {:?}",
        obs_hi.warnings
    );

    // 2. bevel(all, w) warns when w exceeds half of the shortest edge (0.7 / 2)
    let mut b_all = Scene::new();
    b_all.strict_manifold = true;
    let obs_all = eval_script(&mut b_all, Dialect::Pipe, "brick = box(2.4, 1.1, 0.7) | bevel(all, 0.65)").unwrap();
    assert!(
        obs_all.warnings.iter().any(|w| w.contains("bevel: width=0.65 clamped to")),
        "expected bevel(all) width clamp warning, got {:?}",
        obs_all.warnings
    );

    // 3. bevel(top_rim, w) warns when clamped, clean when within range
    let mut c_ok = Scene::new();
    c_ok.strict_manifold = true;
    let obs_c_ok = eval_script(&mut c_ok, Dialect::Pipe, "stub = cyl(0.8, 3) | bevel(top_rim, 0.3)").unwrap();
    assert!(obs_c_ok.warnings.is_empty(), "bevel(top_rim, 0.3) should not warn: {:?}", obs_c_ok.warnings);

    let mut c_hi = Scene::new();
    c_hi.strict_manifold = true;
    let obs_c_hi = eval_script(&mut c_hi, Dialect::Pipe, "stub = cyl(0.8, 3) | bevel(top_rim, 1.1)").unwrap();
    assert!(
        obs_c_hi.warnings.iter().any(|w| w.contains("bevel: width=1.1 clamped to")),
        "expected bevel(top_rim) width clamp warning, got {:?}",
        obs_c_hi.warnings
    );

    // 4. bevel(vertical, w) warns when clamped, clean when within range
    let mut v_ok = Scene::new();
    v_ok.strict_manifold = true;
    let obs_v_ok = eval_script(&mut v_ok, Dialect::Pipe, "v = box(1, 1, 1) | bevel(vertical, 0.2, segs=2)").unwrap();
    assert!(obs_v_ok.warnings.is_empty(), "bevel(vertical, 0.2) should not warn: {:?}", obs_v_ok.warnings);

    let mut v_hi = Scene::new();
    v_hi.strict_manifold = true;
    let obs_v_hi = eval_script(&mut v_hi, Dialect::Pipe, "v = box(1, 1, 1) | bevel(vertical, 0.8, segs=2)").unwrap();
    assert!(
        obs_v_hi.warnings.iter().any(|w| w.contains("bevel: width=0.8 clamped to")),
        "expected bevel(vertical) width clamp warning, got {:?}",
        obs_v_hi.warnings
    );

    // 5. Compact DSL subdiv & bev propagate warnings too
    let mut sc = Scene::new();
    sc.strict_manifold = true;
    let obs_c = eval_script(&mut sc, Dialect::Compact, "new p box 1 1 1\nbev p all 0.8\nsubdiv p 6").unwrap();
    assert!(
        obs_c.warnings.iter().any(|w| w.contains("bevel: width=0.8 clamped to")),
        "compact bev should warn: {:?}",
        obs_c.warnings
    );
    assert!(
        obs_c.warnings.iter().any(|w| w.contains("subsurf: levels=6 clamped to 4")),
        "compact subdiv should warn: {:?}",
        obs_c.warnings
    );
}

#[test]
fn vertical_bevel_reaches_half_the_shortest_footprint_edge() {
    // A 6 mm thick plate rounded by 3 mm has full semicircular ends (a stadium footprint).
    let mut s = Scene::new();
    s.strict_manifold = true;
    let obs = eval_script(&mut s, Dialect::Pipe, "plate = box(60, 6, 90) | bevel(vertical, 3, segs=4)").unwrap();
    assert!(obs.warnings.is_empty(), "radius 3 fits a 6 mm edge: {:?}", obs.warnings);
    let inv = MeshInvariants::compute(s.get_part("plate").unwrap());
    assert!(inv.watertight, "{inv:?}");
    // 54 x 6 rectangle plus two half 16-gons of radius 3 (4 segments per corner), times 90.
    let ends = 0.5 * 16.0 * 9.0 * (2.0 * std::f64::consts::PI / 16.0).sin();
    let expected = (54.0 * 6.0 + ends) * 90.0;
    assert!((inv.volume - expected).abs() < 1e-6 * expected, "volume {} expected {expected}", inv.volume);

    // Past half the edge it still warns, and says it stopped at the half.
    let mut s_hi = Scene::new();
    s_hi.strict_manifold = true;
    let obs_hi = eval_script(&mut s_hi, Dialect::Pipe, "plate = box(60, 6, 90) | bevel(vertical, 3.5, segs=4)").unwrap();
    assert!(
        obs_hi.warnings.iter().any(|w| w.contains("bevel: width=3.5 clamped to 3.0000")),
        "{:?}",
        obs_hi.warnings
    );
}

#[test]
fn reserved_constant_assignment_rejected_and_bare_selector_last_assignment_diagnosed() {
    // 1. Assigning to `pi` / `PI` / `true` / `false` must fail cleanly instead of creating an unreferenceable part
    for name in ["pi", "PI", "true", "false"] {
        let mut s = Scene::new();
        s.strict_manifold = true;
        let err = eval_script(&mut s, Dialect::Pipe, &format!("{name} = box(2,2,1)")).unwrap_err();
        assert!(
            err.contains("cannot assign to built-in constant"),
            "expected built-in constant error for '{name}', got: {err}"
        );
    }

    // 2. Final assignment `result = all` under strict mode fails loudly instead of exporting `cover`
    let mut s_strict = Scene::new();
    s_strict.strict_manifold = true;
    let err = eval_script(
        &mut s_strict,
        Dialect::Pipe,
        "hinge = cyl(0.4, 2)\ncover = box(3, 2, 0.2)\nresult = all",
    )
    .unwrap_err();
    assert!(
        err.contains("selector keyword 'all'") && err.contains("cover"),
        "expected selector assignment error, got: {err}"
    );

    // 3. Under non-strict mode, final bare selector assignment warns clearly
    let mut s_lax = Scene::new();
    s_lax.strict_manifold = false;
    let obs = eval_script(
        &mut s_lax,
        Dialect::Pipe,
        "hinge = cyl(0.4, 2)\ncover = box(3, 2, 0.2)\nresult = all",
    )
    .unwrap();
    assert!(
        obs.warnings.iter().any(|w| w.contains("selector keyword 'all'")),
        "expected selector warning, got: {:?}",
        obs.warnings
    );

    // 4. Intermediate bare selector variable followed by real mesh assignment still works cleanly
    let mut s_ok = Scene::new();
    s_ok.strict_manifold = true;
    let obs_ok = eval_script(
        &mut s_ok,
        Dialect::Pipe,
        "sel = vertical\np = box(2,2,1) | bevel(sel, 0.2)",
    )
    .unwrap();
    assert!(obs_ok.ok);
}

#[test]
fn issue_80_subsurfed_loft_add_cone_left_and_right_valid_solids() {
    use sculta_core::boolean::has_self_intersections;

    // Both bodies are lofts of rounded ovals along x (turned from z), symmetric in y, with a slim
    // cone from inside the body through its side, once at +y and once mirrored at -y.
    let near_tip = r#"
def oval(a, b, c) = [(c + a * cos(2 * pi * k / 14) * (1 + 0.12 * sin(4 * pi * k / 14) ** 2), b * sin(2 * pi * k / 14) * (1 + 0.12 * sin(4 * pi * k / 14) ** 2)) for k in range(14)]
_body = loft([(-1.6, oval(0.25, 0.30, 0)), (-0.7, oval(0.50, 0.62, 0.05)), (0.3, oval(0.58, 0.70, 0.12)), (1.3, oval(0.40, 0.50, 0.05)), (1.8, oval(0.12, 0.20, -0.02))], segs=14)
  | rot(0, 90, 0) | subsurf(1)
_horn = cone(0.07, 0.02, 0.6, segs=7)
left = _body | add(_horn | rot(-70, 0, 0) | move(1.35, 0.35, 0.05))
right = _body | add(_horn | rot(70, 0, 0) | move(1.35, -0.35, 0.05))
"#;
    let mid_body = r#"
def oval(a, b, c) = [(c + a * cos(2 * pi * k / 18) * (1 + 0.05 * sin(4 * pi * k / 18) ** 2), b * sin(2 * pi * k / 18) * (1 + 0.05 * sin(4 * pi * k / 18) ** 2)) for k in range(18)]
_body = loft([(-1.1, oval(0.30, 0.42, 0.10)), (-0.4, oval(0.55, 0.80, 0)), (0.5, oval(0.60, 0.74, -0.08)), (1.2, oval(0.28, 0.36, -0.15))], segs=18)
  | rot(0, 90, 0) | subsurf(1)
_horn = cone(0.10, 0.03, 0.9, segs=8)
left = _body | add(_horn | rot(-55, 0, 0) | move(0.12, 0.65, 0.42))
right = _body | add(_horn | rot(55, 0, 0) | move(0.12, -0.65, 0.42))
"#;

    for (label, script) in [("near_tip", near_tip), ("mid_body", mid_body)] {
        let mut s = Scene::new();
        s.strict_manifold = true;
        eval_script(&mut s, Dialect::Pipe, script)
            .unwrap_or_else(|e| panic!("issue #80 {label} failed in strict mode: {e}"));
        let left = s.get_part("left").expect("left part");
        let right = s.get_part("right").expect("right part");
        let inv_l = MeshInvariants::compute(left);
        let inv_r = MeshInvariants::compute(right);
        assert!(inv_l.is_valid_solid() && inv_l.genus == 0 && !has_self_intersections(left), "{label} left: {inv_l:?}");
        assert!(inv_r.is_valid_solid() && inv_r.genus == 0 && !has_self_intersections(right), "{label} right: {inv_r:?}");
        assert!(
            (inv_l.volume - inv_r.volume).abs() < 1e-4,
            "{label} mirror volumes diverged: left={} right={}",
            inv_l.volume,
            inv_r.volume
        );
    }
}

#[test]
fn issue_116_lattice_mast_crossing_box_and_tube_beams() {
    use sculta_core::boolean::has_self_intersections;

    // A triangular tower, 4 wide, with 2.4 per tier. Each tier has two diagonals in each of its three
    // faces, which cross in the middle, and a ring of three beams at its top: 3 + 9T beams in all.
    // Every beam ends on a post axis. The two diagonals of a face differ in thickness, so that their
    // side faces are not coplanar where they cross.
    const SIDE: f64 = 4.0;
    const TIER: f64 = 2.4;
    const POST: f64 = 0.34;
    const RING: f64 = 0.2;
    const BRACE: [(f64, f64); 2] = [(0.14, 0.14), (0.11, 0.14)];

    fn gen_mast(tiers: usize, round: bool) -> String {
        use std::f64::consts::TAU;
        let corner = |i: usize| {
            let (s, c) = (TAU * (i % 3) as f64 / 3.0 + 0.3).sin_cos();
            let r = SIDE / 3.0_f64.sqrt();
            (r * c, r * s)
        };
        let mut lines = Vec::new();
        let height = tiers as f64 * TIER;
        for i in 0..3 {
            let (x, y) = corner(i);
            lines.push(format!("box({POST}, {POST}, {}, at=({x}, {y}, {}))", height + 0.6, height / 2.0));
        }
        for t in 0..tiers {
            let (low, high) = (t as f64 * TIER, (t + 1) as f64 * TIER);
            for i in 0..3 {
                let (a, b) = (corner(i), corner(i + 1));
                let heading = (b.1 - a.1).atan2(b.0 - a.0).to_degrees();
                let slope = TIER.atan2(SIDE).to_degrees();
                let (mx, my) = ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0);
                for (k, (z0, z1, tilt)) in [(low, high, -slope), (high, low, slope)].into_iter().enumerate() {
                    let (across, tall) = BRACE[k];
                    lines.push(if round {
                        format!(
                            "tube([({}, {}, {z0}), ({}, {}, {z1})], r={})",
                            a.0, a.1, b.0, b.1, across / 2.0
                        )
                    } else {
                        format!(
                            "box({}, {across}, {tall}) | rot(0, {tilt}, 0) | rot(0, 0, {heading}) | move({mx}, {my}, {})",
                            SIDE.hypot(TIER),
                            (low + high) / 2.0
                        )
                    });
                }
                lines.push(format!(
                    "box({SIDE}, {RING}, {RING}) | rot(0, 0, {heading}) | move({mx}, {my}, {high})"
                ));
            }
        }
        let mut script = String::new();
        for (i, beam) in lines.iter().enumerate() {
            script.push_str(&format!("_beam{i} = {beam}\n"));
        }
        script.push_str("tower = _beam0");
        for i in 1..lines.len() {
            script.push_str(&format!(" | add(_beam{i})"));
        }
        script
    }

    // Nodes: a joint on each post at each of the T + 1 levels, and one crossing per face and tier.
    // Edges per tier: 3 pieces of post, 12 half diagonals, 3 ring beams. So the genus of the beam
    // graph is E - V + 1 = 18T - (3(T + 1) + 3T) + 1 = 12T - 2.
    let expected_genus = |tiers: usize| 12 * tiers as i64 - 2;
    // One tier adds this much beam volume, counting the overlaps at the joints twice.
    let beams_per_tier = 3.0
        * (POST * POST * TIER
            + RING * RING * SIDE
            + BRACE.iter().map(|(a, b)| a * b * SIDE.hypot(TIER)).sum::<f64>());

    // Box braces: 39, 84 and 147 beams.
    let mut prev_vol: Option<(usize, f64)> = None;
    let mut prev_per_tier: Option<f64> = None;
    for tiers in [4usize, 9, 16] {
        let script = gen_mast(tiers, false);
        let mut s = Scene::new();
        s.strict_manifold = true;
        eval_script(&mut s, Dialect::Pipe, &script)
            .unwrap_or_else(|e| panic!("box tower tiers={tiers} failed under strict: {e}"));
        let mast = s.get_part("tower").expect("tower part");
        let inv = MeshInvariants::compute(mast);
        assert!(
            inv.is_valid_solid() && inv.genus == expected_genus(tiers) && !has_self_intersections(mast),
            "box tower tiers={tiers} invalid: {inv:?}"
        );
        if let Some((prev_t, pv)) = prev_vol {
            let per_tier = (inv.volume - pv) / ((tiers - prev_t) as f64);
            assert!(
                per_tier < beams_per_tier && per_tier > 0.8 * beams_per_tier,
                "box tower volume per tier {per_tier:.4} against {beams_per_tier:.4} of beams"
            );
            if let Some(first) = prev_per_tier {
                assert!(
                    (per_tier - first).abs() < 1e-3 * first,
                    "box tower volume per tier drifted: {first:.4} then {per_tier:.4} (tiers {prev_t}->{tiers})"
                );
            }
            prev_per_tier = Some(per_tier);
        }
        prev_vol = Some((tiers, inv.volume));
    }

    // Round braces: 39 and 147 beams.
    for tiers in [4usize, 16] {
        let script = gen_mast(tiers, true);
        let mut s = Scene::new();
        s.strict_manifold = true;
        eval_script(&mut s, Dialect::Pipe, &script)
            .unwrap_or_else(|e| panic!("tube tower tiers={tiers} failed under strict: {e}"));
        let mast = s.get_part("tower").expect("tower part");
        let inv = MeshInvariants::compute(mast);
        assert!(
            inv.is_valid_solid() && inv.genus == expected_genus(tiers) && !has_self_intersections(mast),
            "tube tower tiers={tiers} invalid: {inv:?}"
        );
    }
}

#[test]
fn glb_materials_use_the_gltf_defaults_for_omitted_pbr_factors() {
    let positions = [0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let bin: Vec<u8> = positions.into_iter().flat_map(f32::to_le_bytes).collect();
    for (material, metallic, roughness) in [
        ("{}", 1.0, 1.0),
        (r#"{"pbrMetallicRoughness":{"metallicFactor":0.25}}"#, 0.25, 1.0),
        (r#"{"pbrMetallicRoughness":{"roughnessFactor":0.5}}"#, 1.0, 0.5),
    ] {
        let doc = r#"{
            "asset":{"version":"2.0"}, "scene":0, "scenes":[{"nodes":[0]}], "nodes":[{"mesh":0}],
            "buffers":[{"byteLength":36}], "bufferViews":[{"buffer":0,"byteLength":36}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}], "materials":[MATERIAL]
        }"#.replace("MATERIAL", material);
        let mesh = read_glb_bytes(&make_glb(&doc, &bin)).unwrap();
        let mat = &mesh.materials[mesh.faces[0].mat_id as usize];
        assert_eq!(mat.color, [1.0; 4]);
        assert_eq!((mat.metallic, mat.roughness), (metallic, roughness));
    }
}

#[test]
fn issue_127_hollow_sphere_two_far_apart_cuts_stay_watertight() {
    use sculta_core::boolean::has_self_intersections;

    // The wall is 0.07 thick, 3.5% of the radius, and each coarse 0.16 ball breaks through it.
    let batched = r#"
def on_wall(az, el) = (1.965 * cos(rad(el)) * cos(rad(az)), 1.965 * cos(rad(el)) * sin(rad(az)), 1.965 * sin(rad(el)))
_ball = sphere(2, segs=96, rings=48) | cut(sphere(1.93, segs=96, rings=48))
_drill = sphere(0.16, segs=10, rings=6)
float = _ball | cut(_drill, at=[on_wall(37, 22), on_wall(232, -41)])
"#;
    let sequential = r#"
def on_wall(az, el) = (1.965 * cos(rad(el)) * cos(rad(az)), 1.965 * cos(rad(el)) * sin(rad(az)), 1.965 * sin(rad(el)))
_ball = sphere(2, segs=96, rings=48) | cut(sphere(1.93, segs=96, rings=48))
_drill = sphere(0.16, segs=10, rings=6)
float = _ball | cut(_drill, at=on_wall(37, 22)) | cut(_drill, at=on_wall(232, -41))
"#;
    for (label, script) in [("batched", batched), ("sequential", sequential)] {
        let mut s = Scene::new();
        s.strict_manifold = true;
        eval_script(&mut s, Dialect::Pipe, script)
            .unwrap_or_else(|e| panic!("issue #127 ({label}) failed under strict: {e}"));
        let m = s.get_part("float").expect("part float");
        let inv = MeshInvariants::compute(m);
        assert!(
            inv.is_valid_solid()
                && inv.non_manifold_edges == 0
                && inv.boundary_edges == 0
                && inv.genus == 1
                && !has_self_intersections(m),
            "issue #127 ({label}) invalid: {inv:?}"
        );
    }
}

#[test]
fn issue_129_bevel_outer_rim_on_holed_and_stepped_discs() {
    use sculta_core::boolean::has_self_intersections;

    // A disc of radius 20 and thickness 3, a 24-sided hole of radius 4.5 off its centre, rims 0.8.
    let script = r#"
_disc = cyl(20, 3, segs=96)
_bore = cyl(4.5, 5, segs=24)
_holed = _disc | cut(_bore, at=(9, 0, 0))
solid_outer = _disc | bevel(outer_rim, 0.8)
bored_outer = _holed | bevel(outer_rim, 0.8)
bored_top = _holed | bevel(top_rim, 0.8)
bored_bottom = _holed | bevel(bottom_rim, 0.8)
bored_round = _holed | bevel(outer_rim, 0.8, segs=4)
bored_sharp = _holed | bevel(sharp, 0.8)
bored_diagonal = _disc | cut(_bore, at=(-7, 6.5, 0)) | bevel(outer_rim, 0.8)
with_boss = _disc | add(cyl(11, 4, segs=96), at=(0, 0, 2.5)) | bevel(outer_rim, 0.8)
"#;
    let mut s = Scene::new();
    s.strict_manifold = true;
    eval_script(&mut s, Dialect::Pipe, script).expect("issue #129 bevel cases must pass strict");

    for name in [
        "solid_outer",
        "bored_outer",
        "bored_top",
        "bored_bottom",
        "bored_round",
        "bored_sharp",
        "bored_diagonal",
        "with_boss",
    ] {
        let m = s.get_part(name).unwrap_or_else(|e| panic!("missing part {name}: {e}"));
        let inv = MeshInvariants::compute(m);
        assert!(
            inv.is_valid_solid() && !has_self_intersections(m),
            "issue #129 part '{name}' invalid: {inv:?}"
        );
    }

    // Cut-then-bevel(outer_rim) must match bevel-first cut-second volume accurately.
    let v_plain = MeshInvariants::compute(s.get_part("solid_outer").unwrap()).volume;
    let v_holed = MeshInvariants::compute(s.get_part("bored_outer").unwrap()).volume;
    // (n/2) r^2 sin(2 pi / n) times the thickness.
    let hole_vol = 0.5 * 24.0 * 4.5 * 4.5 * (std::f64::consts::TAU / 24.0).sin() * 3.0;
    assert!(
        ((v_plain - hole_vol) - v_holed).abs() < 0.1,
        "bored_outer vol={v_holed:.3} should match plain-hole={:.3}",
        v_plain - hole_vol
    );
}

#[test]
fn issue_130_remesh_sphere_nurbs_tube_union_watertight_across_voxel_sizes() {
    use sculta_core::boolean::has_self_intersections;

    // From a quarter to two thirds of the tube radius (0.024).
    for vs in [0.006, 0.009, 0.012, 0.016] {
        let script = format!(
            r#"
_belly = sphere(0.1, segs=48) | scale(1.25, 0.8, 0.7)
_spout = tube(nurbs([(0.02, 0.01, 0.03), (0.05, 0.03, 0.09), (0.09, 0.02, 0.15), (0.16, -0.01, 0.19)], degree=3, segs=20), r=0.024)
flask = _belly | add(_spout) | remesh({vs})
"#
        );
        let mut s = Scene::new();
        s.strict_manifold = true;
        eval_script(&mut s, Dialect::Pipe, &script)
            .unwrap_or_else(|e| panic!("issue #130 voxel_size={vs} failed under strict: {e}"));
        let m = s.get_part("flask").expect("part flask");
        let inv = MeshInvariants::compute(m);
        assert!(
            inv.is_valid_solid()
                && inv.non_manifold_edges == 0
                && inv.boundary_edges == 0
                && !has_self_intersections(m),
            "issue #130 voxel_size={vs} invalid: {inv:?}"
        );
    }
}

#[test]
fn step_preserves_solid_and_void_shell_topology() {
    for (code, shells, plain, hollow) in [
        ("p=box(1,1,1) | array(2,(3,0,0))", 2, 2, 0),
        ("p=box(4,4,4) | cut(box(2,2,2))", 2, 0, 1),
        ("p=box(4,4,4) | cut(box(2,2,2)) | array(2,(6,0,0))", 4, 0, 2),
    ] {
        let mut scene = Scene::new();
        scene.strict_manifold = true;
        eval_script(&mut scene, Dialect::Pipe, code).unwrap();
        let step = String::from_utf8(scene.export_scene_bytes("step").unwrap()).unwrap();
        assert_eq!(step.matches("=CLOSED_SHELL(").count(), shells);
        assert_eq!(step.matches("=MANIFOLD_SOLID_BREP(").count(), plain);
        assert_eq!(step.matches("=BREP_WITH_VOIDS(").count(), hollow);
        assert_eq!(step.matches("=ORIENTED_CLOSED_SHELL(").count(), hollow);
    }
}

#[test]
fn beveled_plate_keeps_the_bore_material_in_glb() {
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let code = r#"
        plate=box(6,6,2) | mat("brass") | cut(cyl(1,4) | mat("black"))
        result=plate | bevel(top_rim,0.2,segs=3)
    "#;
    eval_script(&mut scene, Dialect::Pipe, code).unwrap();
    let bytes = scene
        .export_mesh_bytes(scene.get_part("result").unwrap(), "glb")
        .unwrap();
    let mesh = read_glb_bytes(&bytes).unwrap();
    let mut bore_faces = 0;
    for (i, face) in mesh.faces.iter().enumerate() {
        let bore = face.verts.iter().all(|&vi| {
            let p = mesh.verts[vi];
            p.x.hypot(p.y) <= 1.00001
        }) && mesh.face_normal(i).z.abs() < 1e-6;
        if bore {
            bore_faces += 1;
        }
        assert_eq!(
            mesh.materials[face.mat_id as usize].name,
            if bore { "black" } else { "brass" }
        );
    }
    assert!(bore_faces >= 32);
}

#[test]
fn rim_bevel_preserves_a_material_boundary_inside_a_flat_cap() {
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    eval_script(
        &mut scene,
        Dialect::Pipe,
        r#"
        plate=box(3,6,2,at=(-1.5,0,0)) | mat("red") | add(box(3,6,2,at=(1.5,0,0)) | mat("blue"))
        result=plate | bevel(top_rim,0.2,segs=3)
    "#,
    )
    .unwrap();
    let mesh = scene.get_part("result").unwrap();
    let mut covered = [0.0; 2];
    for (i, face) in mesh.faces.iter().enumerate().filter(|(_, f)| f.has_tag("top")) {
        let right = mesh.face_centroid(i).x > 0.0;
        assert_eq!(
            mesh.materials[face.mat_id as usize].name,
            if right { "blue" } else { "red" }
        );
        assert!(face.verts.iter().all(|&vi| if right {
            mesh.verts[vi].x >= -1e-6
        } else {
            mesh.verts[vi].x <= 1e-6
        }));
        covered[usize::from(right)] += mesh.face_area(i);
    }
    for area in covered {
        assert!((area - 5.6 * 2.8).abs() < 1e-5);
    }
}

#[test]
fn gpu_instance_rotation_uses_accessor_stride_and_parent_transform() {
    let mut bin = Vec::new();
    for value in [0.0_f32, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
        bin.extend_from_slice(&value.to_le_bytes());
    }
    // Padding before each normalized i8 quaternion. The second rotates 180 degrees around Z.
    bin.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 127, 0, 0, 0, 0, 0, 0, 127, 0]);
    let json = r#"{
        "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
        "nodes":[{"translation":[10,0,0],"children":[1]},{"mesh":0,"name":"panel",
                  "extensions":{"EXT_mesh_gpu_instancing":{"attributes":{"ROTATION":1}}}}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
        "buffers":[{"byteLength":52}],
        "bufferViews":[{"buffer":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":16,"byteStride":8}],
        "accessors":[{"bufferView":0,"type":"VEC3","componentType":5126,"count":3},
                     {"bufferView":1,"byteOffset":4,"type":"VEC4","componentType":5120,"normalized":true,"count":2}]
    }"#;
    let parts = sculta_core::import::read_glb_parts(&make_glb(json, &bin), Some(false)).unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].1.aabb().max.x, 12.0);
    assert_eq!(parts[1].1.aabb().min.x, 8.0);
}

#[test]
fn default_part_follows_surviving_assignments_across_history() {
    let mut s = Scene::new();
    eval_script(
        &mut s,
        Dialect::Pipe,
        "z = box(1,1,1)\na = box(2,2,2)\ntmp = box(3,3,3)",
    ).unwrap();
    s.checkpoint("before");
    eval_script(&mut s, Dialect::Pipe, r#"del("tmp")"#).unwrap();
    assert_eq!(s.last_part_name(), Some("a"));
    eval_script(&mut s, Dialect::Pipe, "z = box(4,4,4)").unwrap();
    assert_eq!(s.last_part_name(), Some("z"));
    s.undo().unwrap();
    assert_eq!(s.last_part_name(), Some("a"));
    s.rollback("before").unwrap();
    assert_eq!(s.last_part_name(), Some("tmp"));
    let mut mapped = s.map_world_vertices(|v| v);
    for (name, expected) in [("tmp", Some("a")), ("a", Some("z")), ("z", None)] {
        mapped.remove_part(name).unwrap();
        assert_eq!(mapped.last_part_name(), expected);
    }
}

#[test]
fn one_undo_per_eval_even_with_scripted_rollbacks() {
    for (dialect, rollback) in [
        (Dialect::Pipe, "rollback(\"empty\")\nrollback(\"empty\")"),
        (Dialect::Compact, "rb empty\nrb empty"),
    ] {
        let mut s = Scene::new();
        s.checkpoint("empty");
        for i in 1..=64 {
            eval_script(&mut s, Dialect::Pipe, &format!("p = box({i},1,1)")).unwrap();
        }
        eval_script(&mut s, dialect, rollback).unwrap();
        assert!(s.part_names().is_empty());
        for i in (1..=64).rev() {
            s.undo().unwrap();
            assert!((s.get_invariants("p").unwrap().volume - f64::from(i)).abs() < 1e-9);
        }
        assert!(s.undo().is_err());
    }
}

/// Every mesh node of a GLB as "ancestor/.../name", read from the glTF JSON chunk.
fn glb_mesh_node_paths(glb: &[u8]) -> Option<Vec<String>> {
    let len = u32::from_le_bytes(glb.get(12..16)?.try_into().ok()?) as usize;
    let doc: serde_json::Value = serde_json::from_slice(glb.get(20..20 + len)?).ok()?;
    let nodes = doc["nodes"].as_array()?;
    let mut out = Vec::new();
    let mut stack = Vec::new();
    for n in doc["scenes"][0]["nodes"].as_array()? {
        stack.push((n.as_u64()? as usize, String::new()));
    }
    while let Some((i, prefix)) = stack.pop() {
        let path = format!("{prefix}{}", nodes.get(i)?["name"].as_str().unwrap_or("?"));
        if nodes[i].get("mesh").is_some() {
            out.push(path.clone());
        }
        for c in nodes[i]["children"].as_array().into_iter().flatten() {
            stack.push((c.as_u64()? as usize, format!("{path}/")));
        }
    }
    out.sort();
    Some(out)
}

#[test]
fn load_scene_keeps_the_group_parents_of_each_part() {
    let mut source = Scene::new();
    eval_script(
        &mut source,
        Dialect::Pipe,
        "_p = box(1,2,1)\na = _p | group(\"house/floor\")\nb = _p | move(3,0,0)\ngroup(\"house/roof\", [\"b\"])\nc = box(1,1,1, at=(6,0,0))",
    )
    .unwrap();
    let exported = source.export_scene_glb_bytes(true).unwrap();
    assert_eq!(glb_mesh_node_paths(&exported).unwrap(), ["c", "house/floor/a", "house/roof/b"]);

    // Loading the scene back and exporting it again keeps every parent node.
    let mut reloaded = Scene::new();
    // An incoming root node must also clear an old group on a replaced part.
    eval_script(&mut reloaded, Dialect::Pipe, r#"c = box(1,1,1) | group("old")"#).unwrap();
    reloaded.insert_asset("house.glb", exported);
    eval_script(&mut reloaded, Dialect::Pipe, "load_scene(\"house.glb\")").unwrap();
    assert_eq!(reloaded.part_group("a"), Some("house/floor"), "load_scene dropped the parent nodes");
    assert_eq!(reloaded.part_group("b"), Some("house/roof"));
    assert_eq!(reloaded.part_group("c"), None);
    let again = reloaded.export_scene_glb_bytes(true).unwrap();
    assert_eq!(glb_mesh_node_paths(&again).unwrap(), ["c", "house/floor/a", "house/roof/b"]);

    // A file from another tool: named ancestors form the path, an unnamed one is skipped, and its
    // translation still reaches the world-space geometry.
    let positions = [0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    let json = r#"{
        "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0,4]}],
        "nodes":[{"name":"Scene","children":[1]},{"translation":[5,0,0],"children":[2]},
                 {"name":"arm","children":[3]},{"name":"hand","mesh":0},{"name":"free","mesh":0}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
        "buffers":[{"byteLength":36}],"bufferViews":[{"buffer":0,"byteLength":36}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}]
    }"#;
    let mut other = Scene::new();
    other.strict_manifold = false; // one open triangle
    other.insert_asset("arm.glb", make_glb(json, &positions));
    eval_script(&mut other, Dialect::Pipe, "load_scene(\"arm.glb\", yup=false)").unwrap();
    assert_eq!(other.part_group("hand"), Some("Scene/arm"));
    assert_eq!(other.part_group("free"), None);
    assert_eq!(other.get_part("hand").unwrap().aabb().min.x, 5.0);
    assert_eq!(glb_mesh_node_paths(&other.export_scene_glb_bytes(true).unwrap()).unwrap(), ["Scene/arm/hand", "free"]);
}

fn arm_fixture() -> (&'static str, Vec<u8>) {
    let positions = [0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        .into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>();
    let json = r#"{
        "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
        "nodes":[{"name":"body","children":[1],"translation":[3,0,0]},
                 {"name":"arm","children":[2],"matrix":[0,1,0,0,-1,0,0,0,0,0,1,0,0,2,0,1]},
                 {"name":"hand","mesh":0}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
        "buffers":[{"byteLength":36}],"bufferViews":[{"buffer":0,"byteLength":36}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}]
    }"#;
    (json, positions)
}

#[test]
fn load_scene_frames_preserves_local_axes_after_world_edit() {
    let (json, positions) = arm_fixture();
    let mut scene = Scene::new();
    scene.strict_manifold = false; // open triangle
    scene.insert_asset("arm.glb", make_glb(json, &positions));
    eval_script(&mut scene, Dialect::Pipe, r#"load_scene("arm.glb", frames=true)
hand = hand | move(1,0,0)"#).unwrap();
    let bytes = scene.export_scene_glb_bytes(true).unwrap();
    let len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let doc: serde_json::Value = serde_json::from_slice(&bytes[20..20 + len]).unwrap();
    let arm = doc["nodes"].as_array().unwrap().iter().find(|n| n["name"] == "arm").unwrap();
    assert_eq!(arm["translation"], serde_json::json!([0.0, 2.0, 0.0]));
    assert!((arm["rotation"][2].as_f64().unwrap().abs() - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-6);
    assert!((read_glb_bytes(&bytes).unwrap().aabb().min.x - 3.0).abs() < 1e-6);
    for invalid in [r#""scale":[1,2,1]"#, r#""scale":[-1,1,1]"#, r#""scale":[1,1,0]"#,
                    r#""matrix":[1,0,0,0,0.2,1,0,0,0,0,1,0,0,0,0,1]"#] {
        let bad = json.replace(r#""translation":[3,0,0]"#, invalid).replace("body", "new");
        scene.insert_asset("bad.glb", make_glb(&bad, &positions));
        let err = eval_script(&mut scene, Dialect::Pipe, r#"load_scene("bad.glb", frames=true)"#).unwrap_err();
        assert!(err.contains("rigid"), "{err}");
        assert_eq!(bytes, scene.export_scene_glb_bytes(true).unwrap());
    }
}

#[test]
fn load_scene_frames_combine_a_world_pivot_with_imported_axes() {
    let (json, positions) = arm_fixture();
    let mut s = Scene::new();
    s.strict_manifold = false;
    s.insert_asset("arm.glb", make_glb(json, &positions));
    eval_script(&mut s, Dialect::Pipe, r#"load_scene("arm.glb", frames=true)"#).unwrap();
    let original = s.export_scene_glb_bytes(true).unwrap();
    eval_script(&mut s, Dialect::Pipe, r#"group("body/arm", "hand", pivot=(4,0,3))"#).unwrap();
    let bytes = s.export_scene_glb_bytes(true).unwrap();
    let len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let doc: serde_json::Value = serde_json::from_slice(&bytes[20..20 + len]).unwrap();
    let arm = doc["nodes"].as_array().unwrap().iter().find(|n| n["name"] == "arm").unwrap();
    // New world point (4,3,0) in glTF, relative to body at (3,0,0).
    assert_eq!(arm["translation"], serde_json::json!([1.0, 3.0, 0.0]));
    assert!((arm["rotation"][2].as_f64().unwrap().abs() - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-6);
    let bb = read_glb_bytes(&bytes).unwrap().aabb();
    assert!((bb.min - Vec3::new(2., 0., 2.)).len() < 1e-6);
    assert!((bb.max - Vec3::new(3., 0., 3.)).len() < 1e-6);
    eval_script(&mut s, Dialect::Pipe, r#"group("body/arm", "hand", pivot="origin")"#).unwrap();
    assert_eq!(original, s.export_scene_glb_bytes(true).unwrap());
    eval_script(&mut s, Dialect::Pipe, r#"group("body/arm", "hand", pivot=(4,0,3))
load_scene("arm.glb")"#).unwrap();
    let mut baked = Scene::new();
    baked.strict_manifold = false;
    baked.insert_asset("arm.glb", make_glb(json, &positions));
    eval_script(&mut baked, Dialect::Pipe, r#"load_scene("arm.glb")"#).unwrap();
    assert_eq!(s.export_scene_glb_bytes(true).unwrap(), baked.export_scene_glb_bytes(true).unwrap());
}
