use sculta_core::{
    boolean::{boolean_op_with_corner_map, boolean_op_with_uvs, BoolOp, BooleanSource},
    export::{write_glb_bytes, write_step_bytes},
    export_opts::{
        patch_glb_json, write_glb_nodes, write_glb_nodes_by_corner, GlbNode, GlbOptions,
    },
    import::{read_glb_parts, read_glb_triangle_parts},
    invariants::MeshInvariants,
    math::Vec3,
    mesh::PolyMesh,
    primitives::{make_box, make_cylinder, make_sphere},
    render::{write_blueprint_svg_with_options, BlueprintOptions},
    units::Unit,
};

const UNIT_SQUARE: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];

fn moved(mut mesh: PolyMesh, by: [f64; 3]) -> PolyMesh {
    mesh.translate(Vec3::from_array(by));
    mesh
}

/// Give every corner the UV `(x + shift, z)` of its position.
fn project_uvs(mesh: &mut PolyMesh, shift: f64) {
    for face in &mut mesh.faces {
        face.uvs = face
            .verts
            .iter()
            .map(|&v| [(mesh.verts[v].x + shift) as f32, mesh.verts[v].z as f32])
            .collect();
    }
}

/// `make_box(2, 2, 2)` with every face divided into four triangles about its centre.
fn fanned_box() -> PolyMesh {
    let plain = make_box(2.0, 2.0, 2.0, 1);
    let mut mesh = PolyMesh::new();
    mesh.verts = plain.verts.clone();
    for (fi, face) in plain.faces.iter().enumerate() {
        let centre = mesh.add_vert(plain.face_centroid(fi));
        for i in 0..4 {
            mesh.add_face(vec![face.verts[i], face.verts[(i + 1) % 4], centre], 1, None);
        }
    }
    mesh
}

const ALL_OPS: [BoolOp; 3] = [BoolOp::Difference, BoolOp::Union, BoolOp::Intersect];

#[test]
fn scaled_normal_stays_perpendicular() {
    let diagonal = Vec3::new(1.0, 1.0, 0.0).normalized();
    let n = diagonal.scaled_normal(Vec3::new(2.0, 1.0, 3.0));
    assert!((n.len() - 1.0).abs() < 1e-14);
    assert!((n - Vec3::new(1.0, 2.0, 0.0).normalized()).len() < 1e-12);
    // The tangent (1, -1, 0) scales to (2, -1, 0).
    assert!(n.dot(Vec3::new(2.0, -1.0, 0.0)).abs() < 1e-12);

    let mirrored = diagonal.scaled_normal(Vec3::new(-1.0, 1.0, 1.0));
    assert!((mirrored - Vec3::new(-diagonal.x, diagonal.y, 0.0)).len() < 1e-14);
    assert_eq!(Vec3::Z.scaled_normal(Vec3::new(1.0, 1.0, 0.0)), Vec3::Z);
}

#[test]
fn glb_triangles_keep_file_order_and_corner_uvs() {
    // Each panel of the box has its own tile of a 1/8 grid as its UVs, and each panel becomes two
    // triangles. So the tile of a corner names its panel, and the place in the tile its position.
    let mut crate_box = make_box(2.0, 3.0, 5.0, 1);
    for (panel, face) in crate_box.faces.iter_mut().enumerate() {
        face.uvs = UNIT_SQUARE.map(|[u, v]| [(panel as f32 + 0.5 * u) / 8.0, 0.5 * v]).to_vec();
    }
    let glb = write_glb_bytes(&crate_box, true).expect("GLB export");

    let count = |parts: &[(String, PolyMesh)]| parts.iter().map(|(_, part)| part.faces.len()).sum::<usize>();
    assert_eq!(count(&read_glb_parts(&glb, Some(true)).expect("import of polygons")), 6);
    let parts = read_glb_triangle_parts(&glb, Some(true)).expect("import of triangles");
    assert_eq!(count(&parts), 12);

    let mut area = 0.0;
    for (i, (part, face)) in parts.iter().flat_map(|(_, part)| part.faces.iter().map(move |f| (part, f))).enumerate() {
        let panel = &crate_box.faces[i / 2];
        let corners = [0, 1, 2].map(|c| {
            let [u, v] = face.uvs[c];
            let tile = [(u * 8.0 - (i / 2) as f32) * 2.0, v * 2.0];
            let near = |want: &[f32; 2]| (tile[0] - want[0]).abs() < 1e-4 && (tile[1] - want[1]).abs() < 1e-4;
            let source = UNIT_SQUARE.iter().position(near);
            let source = source.unwrap_or_else(|| panic!("triangle {i}: {:?} is not in its panel's tile", face.uvs[c]));
            let position = part.verts[face.verts[c]];
            let expected = crate_box.verts[panel.verts[source]];
            assert!((position - expected).len() < 1e-5, "triangle {i}: {position:?} is not {expected:?}");
            position
        });
        assert_eq!((face.verts.len(), face.uvs.len()), (3, 3));
        let twice = (corners[1] - corners[0]).cross(corners[2] - corners[0]);
        assert!(twice.dot(crate_box.face_normal(i / 2)) > 0.0, "triangle {i} is turned over");
        area += 0.5 * twice.len();
    }
    assert!((area - 2.0 * (6.0 + 10.0 + 15.0)).abs() < 1e-4, "the triangles cover {area}");

    for broken in [&glb[..0], &glb[..12], &glb[1..]] {
        assert!(read_glb_triangle_parts(broken, Some(true)).is_err(), "{} bytes", broken.len());
    }
}

/// Entry counts of the POSITION and, if present, COLOR_0 accessors of a one-node file.
fn accessor_counts(glb: &[u8]) -> (u64, Option<u64>) {
    let mut counts = (0, None);
    patch_glb_json(glb, |root| {
        let attributes = &root["meshes"][0]["primitives"][0]["attributes"];
        let count = |name: &str| {
            let accessor = attributes[name].as_u64()? as usize;
            root["accessors"][accessor]["count"].as_u64()
        };
        counts = (count("POSITION").expect("positions"), count("COLOR_0"));
    })
    .expect("a valid GLB");
    counts
}

#[test]
fn glb_by_corner_never_shares_vertices_between_faces() {
    let options = GlbOptions::new(true, Unit::Meter);
    let node = |mesh| [GlbNode { name: "part", mesh, translation: [0.0; 3], extras: None }];

    let mut square = PolyMesh::new();
    square.verts = vec![Vec3::ZERO, Vec3::X, Vec3::X + Vec3::Y, Vec3::Y];
    // The two reds differ in memory but not once written.
    for (corners, red) in [(vec![0, 1, 2], 0.5f32), (vec![0, 2, 3], 0.500_000_06)] {
        let face = square.add_face(corners, 1, None);
        square.faces[face].colors = vec![[red, 0.0, 0.0, 1.0]; 3];
    }
    let shared = write_glb_nodes(&node(&square), &options).expect("GLB export");
    assert_eq!(accessor_counts(&shared), (4, Some(4)));
    let separate = write_glb_nodes_by_corner(&node(&square), &options).expect("GLB export");
    assert_eq!(accessor_counts(&separate), (6, Some(6)));

    let cube = make_box(1.0, 1.0, 1.0, 1);
    let cube_file = write_glb_nodes_by_corner(&node(&cube), &options).expect("GLB export");
    assert_eq!(accessor_counts(&cube_file).0, 24);
}

#[test]
fn boolean_carries_uvs_and_corner_samples() {
    let mut ball = make_sphere(1.0, 32, 16, 1);
    let mut cube = moved(make_box(0.8, 0.8, 0.8, 2), [0.2, 0.1, 0.9]);
    project_uvs(&mut ball, 0.0);
    project_uvs(&mut cube, 2.0);
    // Source mesh, face and UV shift.
    let origin = |source: BooleanSource| match source {
        BooleanSource::Base(f) => (&ball, f, 0.0),
        BooleanSource::Tool(f) => (&cube, f, 2.0),
    };

    for op in ALL_OPS {
        let (out, sources) = boolean_op_with_uvs(&ball, &cube, op, None, 3).expect("boolean");
        let mut samples = Vec::new();
        let (mapped, mapped_sources) =
            boolean_op_with_corner_map(&ball, &cube, op, None, 3, |source, sample| {
                samples.push((source, sample));
            })
            .expect("boolean");
        assert_eq!(sources.len(), out.faces.len());
        assert_eq!((mapped.faces.len(), &mapped_sources), (out.faces.len(), &sources));
        assert!(sources.iter().any(|s| matches!(s, BooleanSource::Tool(_))));

        for (face, &source) in out.faces.iter().zip(&sources) {
            let (mesh, source_face, shift) = origin(source);
            assert_eq!(face.lineage, mesh.faces[source_face].lineage);
            assert_eq!(face.uvs.len(), face.verts.len());
            for (&v, uv) in face.verts.iter().zip(&face.uvs) {
                let p = out.verts[v];
                assert!((f64::from(uv[0]) - p.x - shift).abs() < 2e-6);
                assert!((f64::from(uv[1]) - p.z).abs() < 2e-6);
            }
        }

        let corners: Vec<(BooleanSource, Vec3)> = mapped
            .faces
            .iter()
            .zip(&mapped_sources)
            .flat_map(|(face, &source)| face.verts.iter().map(move |&v| (source, v)))
            .map(|(source, v)| (source, mapped.verts[v]))
            .collect();
        assert_eq!(samples.len(), corners.len());
        for ((source, sample), (expected_source, position)) in samples.iter().zip(&corners) {
            assert_eq!(source, expected_source);
            let (mesh, source_face, _) = origin(*source);
            let blend = (0..3).fold(Vec3::ZERO, |sum, k| {
                let v = mesh.faces[source_face].verts[sample.indices[k]];
                sum + mesh.verts[v] * sample.weights[k]
            });
            assert!((blend - *position).len() < 2e-6, "{blend:?} is not {position:?}");
        }
    }

    let mut torn = ball.clone();
    torn.faces[5].uvs.pop();
    let mut calls = 0;
    let failed =
        boolean_op_with_corner_map(&torn, &cube, BoolOp::Union, None, 3, |_, _| calls += 1);
    assert!(failed.is_err());
    assert_eq!(calls, 0);
}

#[test]
fn boolean_with_uvs_accepts_fanned_faces() {
    let mut base = fanned_box();
    let mut tool = moved(make_box(0.8, 0.8, 0.8, 2), [0.2, 0.1, 0.9]);
    project_uvs(&mut base, 0.0);
    project_uvs(&mut tool, 2.0);
    for op in ALL_OPS {
        let (out, sources) = boolean_op_with_uvs(&base, &tool, op, None, 3).expect("boolean");
        assert_eq!(sources.len(), out.faces.len());
        assert!(sources.iter().any(|s| matches!(s, BooleanSource::Tool(_))));
    }
}

#[test]
fn boolean_returns_untouched_quads_whole() {
    let tool = moved(make_box(0.7, 0.6, 0.8, 2), [0.13, 0.17, 0.9]);
    let cut_raised = |raise: f64| {
        let mut base = make_box(2.0, 2.0, 2.0, 1);
        base.verts[0].z += raise;
        for face in &mut base.faces {
            face.uvs = UNIT_SQUARE.to_vec();
        }
        let (out, sources) =
            boolean_op_with_uvs(&base, &tool, BoolOp::Difference, None, 3).expect("boolean");
        let pieces = |face: usize| {
            let own = BooleanSource::Base(face);
            let of_face = out.faces.iter().zip(&sources).filter(|(_, &s)| s == own);
            of_face.map(|(f, _)| (f.verts.len(), f.uvs.clone())).collect::<Vec<_>>()
        };
        (0..6).map(pieces).collect::<Vec<_>>()
    };

    // Vertex 0 bends the bottom, face 1. The tool cuts the top, face 0, which is not checked.
    let nearly_flat = cut_raised(0.000_002);
    for pieces in &nearly_flat[1..] {
        assert_eq!(pieces, &[(4, UNIT_SQUARE.to_vec())]);
    }
    let bent = cut_raised(0.15);
    assert_eq!(bent[1].iter().map(|(n, _)| *n).collect::<Vec<_>>(), [3, 3]);
}

#[test]
fn issue_836_hlr_step_and_inplace_boolean_smoke() {
    let mut plate = make_box(12.0, 12.0, 1.0, 1);
    let mut op_id = 2u32;
    for ix in 0..4 {
        for iy in 0..4 {
            let mut hole = make_cylinder(0.4, 2.0, 16, op_id);
            hole.translate(Vec3::new(-4.5 + 3.0 * ix as f64, -4.5 + 3.0 * iy as f64, 0.0));
            plate = sculta_core::boolean::boolean_op(&plate, &hole, BoolOp::Difference, None, op_id)
                .expect("plate hole cut");
            op_id += 1;
        }
    }
    assert!(MeshInvariants::compute(&plate).is_valid_solid());
    let step = String::from_utf8(write_step_bytes(&plate).expect("STEP export")).expect("utf8");
    assert!(step.contains("CLOSED_SHELL"));
    assert!(step.contains("ADVANCED_FACE"));

    let svg_path = std::env::temp_dir().join("sculta_issue_836_smoke.svg");
    write_blueprint_svg_with_options(
        &plate,
        "plate",
        &svg_path,
        Unit::Millimeter,
        &BlueprintOptions::default(),
    )
    .expect("SVG export");
    let svg = std::fs::read_to_string(&svg_path).expect("read svg");
    let _ = std::fs::remove_file(&svg_path);
    assert!(svg.contains("<svg"));
    assert!(svg.contains("</svg>"));
}
